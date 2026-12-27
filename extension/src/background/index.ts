import { WebSocketRecoveryManager } from './websocket-recovery'

const BACKEND_HOST = 'localhost:8000'
const signWsUrl = `ws://${BACKEND_HOST}/ws/sign`
const speechWsUrl = `ws://${BACKEND_HOST}/ws/speech`

let signWs: WebSocketRecoveryManager<Record<string, unknown>> | null = null
let speechWs: WebSocketRecoveryManager<Record<string, unknown>> | null = null
let activeMeetTabId: number | null = null

function broadcastToActiveTab(type: string, payload: Record<string, unknown>) {
  if (typeof activeMeetTabId === 'number') {
    chrome.tabs.sendMessage(activeMeetTabId, { type, payload }).catch(() => {
      // If cached tabId is stale/closed, query for the active Google Meet tab
      chrome.tabs.query({ url: '*://meet.google.com/*' }, (tabs) => {
        const activeTab = tabs.find((t) => t.active) || tabs[0]
        if (activeTab?.id !== undefined) {
          activeMeetTabId = activeTab.id
          chrome.tabs.sendMessage(activeTab.id, { type, payload }).catch(() => undefined)
        }
      })
    })
  } else {
    chrome.tabs.query({ url: '*://meet.google.com/*' }, (tabs) => {
      const activeTab = tabs.find((t) => t.active) || tabs[0]
      if (activeTab?.id !== undefined) {
        activeMeetTabId = activeTab.id
        chrome.tabs.sendMessage(activeTab.id, { type, payload }).catch(() => undefined)
      }
    })
  }
}

function initWebSockets(tabId?: number) {
  if (typeof tabId === 'number') {
    activeMeetTabId = tabId
  }
  if (!signWs) {
    signWs = new WebSocketRecoveryManager<Record<string, unknown>>(signWsUrl)
  }
  signWs.ensureConnected((prediction: Record<string, unknown>) => {
    const msgType = prediction['type'] === 'debug' ? 'SIGN_DEBUG' : 'SIGN_RECOGNIZED'
    broadcastToActiveTab(msgType, prediction)
  })
  if (!speechWs) {
    speechWs = new WebSocketRecoveryManager<Record<string, unknown>>(speechWsUrl)
  }
  speechWs.ensureConnected((transcript: Record<string, unknown>) => {
    broadcastToActiveTab('SPEECH_TRANSCRIBED', transcript)
  })
}

function connectSessionSockets(tabId: number) {
  activeMeetTabId = tabId
  initWebSockets(tabId)
}

// Register the alarm listener at module load so Chrome can wake this worker for it.
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name !== 'ws-recovery') return

  chrome.storage.local.get(['session_active', 'session_tab_id'], (stored) => {
    const tabId = stored['session_tab_id']
    if (stored['session_active'] === true && typeof tabId === 'number') {
      connectSessionSockets(tabId)
    }
  })
})

function scheduleRecoveryAlarm() {
  chrome.alarms.create('ws-recovery', { periodInMinutes: 0.5 })
}

// ─── Offscreen Document Management ──────────────────────────────────────────

async function createOffscreenDocument() {
  const offscreenUrl = chrome.runtime.getURL('src/offscreen/index.html')
  const contexts = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
  })
  if (contexts.length > 0) {
    return
  }
  try {
    await chrome.offscreen.createDocument({
      url: offscreenUrl,
      reasons: [chrome.offscreen.Reason.AUDIO_PLAYBACK, chrome.offscreen.Reason.USER_MEDIA],
      justification: 'Play TTS audio and capture tab audio for speech transcription.',
    })
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : 'Unknown offscreen error'
    console.error('Failed to create offscreen document:', error)
    throw new Error(`Could not create offscreen document: ${message}`, { cause: error })
  }
}

async function destroyOffscreenDocument() {
  try {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
    })
    if (contexts.length === 0) {
      return
    }
    await chrome.offscreen.closeDocument()
  } catch (e) {
    console.error('Failed to destroy offscreen document:', e)
  }
}

// ─── Lifecycle ───────────────────────────────────────────────────────────────

chrome.runtime.onInstalled.addListener(() => {
  console.log('TruVision service worker installed.')
  scheduleRecoveryAlarm()
  initWebSockets()
})

chrome.runtime.onStartup.addListener(() => {
  console.log('TruVision service worker starting up.')
  scheduleRecoveryAlarm()
  initWebSockets()
})

// ─── TTS and Sentence Correction Orchestration ─────────────────────────────

async function playTtsAudio(audioBase64: string): Promise<Record<string, string>> {
  await createOffscreenDocument()
  let lastError: Error | null = null
  for (let attempt = 0; attempt < 10; attempt++) {
    try {
      const response = (await chrome.runtime.sendMessage({
        type: 'PLAY_AUDIO_SRC',
        payload: { audioBase64 },
      })) as Record<string, string> | undefined
      if (response) {
        return response
      }
    } catch (err: unknown) {
      lastError = err instanceof Error ? err : new Error(String(err))
    }
    await new Promise((resolve) => setTimeout(resolve, 80))
  }
  return {
    status: 'playback_failed',
    error: lastError ? lastError.message : 'No response from offscreen document.',
  }
}

async function handleSpeakPhrase(
  phrase: string,
  options: { voice?: string; speed?: number; ttsEnabled?: boolean; tabId?: number } = {}
): Promise<{ status: string; original: string; corrected: string; error?: string }> {
  const { voice = 'en-IN-Wavenet-B', speed = 1.0, ttsEnabled = true, tabId } = options
  let correctedText = phrase

  try {
    const correctRes = await fetch(`http://${BACKEND_HOST}/api/v1/correct`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: phrase }),
    })
    if (correctRes.ok) {
      const data = (await correctRes.json()) as { corrected?: string }
      if (data.corrected) {
        correctedText = data.corrected
      }
    } else {
      console.warn(`Correction endpoint returned HTTP ${correctRes.status}`)
    }
  } catch (error) {
    console.warn('Failed to contact correction endpoint, using raw phrase:', error)
  }

  if (typeof tabId === 'number') {
    chrome.tabs
      .sendMessage(tabId, {
        type: 'PHRASE_SPOKEN',
        payload: { original: phrase, corrected: correctedText },
      })
      .catch(() => undefined)
  }

  if (ttsEnabled) {
    try {
      const synthRes = await fetch(`http://${BACKEND_HOST}/api/v1/synthesize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: correctedText, voice, speed }),
      })
      if (synthRes.ok) {
        const synthData = (await synthRes.json()) as { audio_base64?: string }
        if (synthData.audio_base64) {
          await playTtsAudio(synthData.audio_base64)
        }
      } else {
        console.warn(`Synthesis endpoint returned HTTP ${synthRes.status}`)
      }
    } catch (error) {
      console.warn('Failed to synthesize speech audio:', error)
    }
  }

  return { status: 'spoken', original: phrase, corrected: correctedText }
}

// ─── Message Handler ─────────────────────────────────────────────────────────

type IncomingMessage = {
  type: string
  payload?: Record<string, unknown>
}

chrome.runtime.onMessage.addListener(
  (
    message: IncomingMessage,
    sender: chrome.runtime.MessageSender,
    sendResponse: (response: Record<string, string>) => void
  ) => {
    const { type, payload } = message
    initWebSockets()

    switch (type) {
      case 'START_SESSION':
        if (sender.tab?.id !== undefined) {
          chrome.storage.local.set({ session_active: true, session_tab_id: sender.tab.id })
        }
        createOffscreenDocument()
          .then(() => {
            if (sender.tab?.id !== undefined) connectSessionSockets(sender.tab.id)
            sendResponse({ status: 'session_initialized' })
          })
          .catch((error: unknown) => {
            console.error('Failed to initialize TruVision session:', error)
            sendResponse({
              status: 'session_initialization_failed',
              error: error instanceof Error ? error.message : 'Unknown initialization error',
            })
          })
        return true

      case 'STOP_SESSION':
        chrome.storage.local.set({ session_active: false, session_tab_id: null })
        chrome.storage.local.set({ tab_audio_capture_status: 'stopped' })
        chrome.runtime
          .sendMessage({ type: 'STOP_TAB_CAPTURE' })
          .catch(() => undefined)
          .then(() => destroyOffscreenDocument())
          .then(() => {
            signWs?.disconnect()
            speechWs?.disconnect()
            sendResponse({ status: 'session_stopped' })
          })
          .catch((error: unknown) => {
            console.error('Failed to stop TruVision session:', error)
            sendResponse({
              status: 'session_stop_failed',
              error: error instanceof Error ? error.message : 'Unknown shutdown error',
            })
          })
        return true

      case 'START_TAB_AUDIO_CAPTURE': {
        const tabId = payload?.tabId
        const streamId = payload?.streamId
        if (typeof tabId !== 'number' || typeof streamId !== 'string') {
          sendResponse({ status: 'capture_failed', error: 'Missing tab or stream identifier.' })
          return false
        }
        chrome.tabs
          .get(tabId)
          .then(async (tab) => {
            if (!tab.url?.startsWith('https://meet.google.com/')) {
              sendResponse({
                status: 'capture_failed',
                error: 'Audio capture is limited to Google Meet.',
              })
              return
            }
            await createOffscreenDocument()
            let response: Record<string, string> | null = null
            let lastError: Error | null = null
            for (let attempt = 0; attempt < 10; attempt++) {
              try {
                const res = (await chrome.runtime.sendMessage({
                  type: 'START_TAB_CAPTURE',
                  payload: { streamId },
                })) as Record<string, string> | undefined
                if (res?.status === 'capture_started') {
                  response = res
                  break
                }
              } catch (err: unknown) {
                lastError = err instanceof Error ? err : new Error(String(err))
              }
              await new Promise((resolve) => setTimeout(resolve, 80))
            }
            if (response?.status === 'capture_started') {
              await chrome.storage.local.set({ tab_audio_capture_status: 'active' })
              sendResponse(response)
            } else {
              sendResponse({
                status: 'capture_failed',
                error: lastError ? lastError.message : 'Could not start tab audio capture in offscreen document.',
              })
            }
          })
          .catch((error: unknown) => {
            sendResponse({
              status: 'capture_failed',
              error: error instanceof Error ? error.message : 'Could not access this Meet tab.',
            })
          })
        return true
      }

      case 'STOP_TAB_AUDIO_CAPTURE':
        chrome.runtime
          .sendMessage({ type: 'STOP_TAB_CAPTURE' })
          .then(async () => {
            await chrome.storage.local.set({ tab_audio_capture_status: 'stopped' })
            sendResponse({ status: 'capture_stopped' })
          })
          .catch((error: unknown) => {
            sendResponse({
              status: 'capture_stop_failed',
              error: error instanceof Error ? error.message : 'Could not stop tab capture.',
            })
          })
        return true

      case 'STREAM_LANDMARKS':
        if (sender.tab?.id !== undefined) {
          activeMeetTabId = sender.tab.id
        }
        initWebSockets(sender.tab?.id)
        signWs?.send(
          JSON.stringify({
            landmarks: payload?.landmarks,
            timestamp: Date.now(),
            mode: typeof payload?.mode === 'string' ? payload.mode : 'transformer_only',
            debug: Boolean(payload?.debug),
            isolated_capture: Boolean(payload?.isolated_capture),
            transformer_only: Boolean(payload?.transformer_only),
          })
        )
        sendResponse({ status: 'landmarks_forwarded' })
        return false

      case 'STREAM_AUDIO_CHUNK':
        if (payload?.chunk) {
          speechWs?.send(payload.chunk as ArrayBuffer)
        }
        sendResponse({ status: 'audio_forwarded' })
        return false

      case 'PLAY_TTS_AUDIO':
        if (typeof payload?.audioBase64 === 'string' && payload.audioBase64.length > 0) {
          playTtsAudio(payload.audioBase64)
            .then((result) => sendResponse(result))
            .catch((error: unknown) => {
              sendResponse({
                status: 'playback_failed',
                error: error instanceof Error ? error.message : 'Could not start offscreen playback.',
              })
            })
        } else {
          sendResponse({ status: 'playback_failed', error: 'Missing or empty audioBase64 payload.' })
        }
        return true

      case 'SPEAK_PHRASE': {
        const phrase = typeof payload?.phrase === 'string' ? payload.phrase : ''
        if (!phrase.trim()) {
          sendResponse({ status: 'empty_phrase', original: '', corrected: '' })
          return false
        }
        const voice = typeof payload?.voice === 'string' ? payload.voice : undefined
        const speed = typeof payload?.speed === 'number' ? payload.speed : undefined
        const ttsEnabled = payload?.tts_enabled !== false
        const tabId = sender.tab?.id

        handleSpeakPhrase(phrase, { voice, speed, ttsEnabled, tabId })
          .then((result) => sendResponse(result))
          .catch((error: unknown) => {
            sendResponse({
              status: 'speech_failed',
              original: phrase,
              corrected: phrase,
              error: error instanceof Error ? error.message : String(error),
            })
          })
        return true
      }

      case 'PLAY_AUDIO_SRC':
        // This is an internal message for the offscreen document. The service
        // worker must not answer it, otherwise it can win the response race.
        return false

      default:
        sendResponse({ status: 'unsupported_message' })
        return false
    }
  }
)
