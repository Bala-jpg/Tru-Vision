import { WebSocketRecoveryManager } from './websocket-recovery'

const BACKEND_HOST = 'localhost:8000'
const signWsUrl = `ws://${BACKEND_HOST}/ws/sign`
const speechWsUrl = `ws://${BACKEND_HOST}/ws/speech`

let signWs: WebSocketRecoveryManager<Record<string, unknown>> | null = null
let speechWs: WebSocketRecoveryManager<Record<string, unknown>> | null = null

function initWebSockets() {
  if (!signWs) {
    signWs = new WebSocketRecoveryManager<Record<string, unknown>>(signWsUrl)
    signWs.connect(() => {})
  }
  if (!speechWs) {
    speechWs = new WebSocketRecoveryManager<Record<string, unknown>>(speechWsUrl)
    speechWs.connect(() => {})
  }
}

function connectSessionSockets(tabId: number) {
  initWebSockets()
  signWs?.connect((prediction: Record<string, unknown>) => {
    chrome.tabs.sendMessage(tabId, { type: 'SIGN_RECOGNIZED', payload: prediction })
  })
  speechWs?.connect((transcript: Record<string, unknown>) => {
    chrome.tabs.sendMessage(tabId, { type: 'SPEECH_TRANSCRIBED', payload: transcript })
  })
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
        signWs?.send(JSON.stringify({ landmarks: payload?.landmarks, timestamp: Date.now() }))
        sendResponse({ status: 'landmarks_forwarded' })
        return false

      case 'STREAM_AUDIO_CHUNK':
        if (payload?.chunk) {
          speechWs?.send(payload.chunk as ArrayBuffer)
        }
        sendResponse({ status: 'audio_forwarded' })
        return false

      case 'PLAY_TTS_AUDIO':
        createOffscreenDocument()
          .then(async () => {
            // Retry sending to offscreen document up to 10 times with small delays
            // to allow offscreen DOM script to load and register message listeners.
            let lastError: Error | null = null
            for (let attempt = 0; attempt < 10; attempt++) {
              try {
                const response = await chrome.runtime.sendMessage({
                  type: 'PLAY_AUDIO_SRC',
                  payload,
                })
                if (response) {
                  sendResponse(response as Record<string, string>)
                  return
                }
              } catch (err: unknown) {
                lastError = err instanceof Error ? err : new Error(String(err))
              }
              await new Promise((resolve) => setTimeout(resolve, 80))
            }
            sendResponse({
              status: 'playback_failed',
              error: lastError ? lastError.message : 'No response from offscreen document.',
            })
          })
          .catch((error: unknown) => {
            sendResponse({
              status: 'playback_failed',
              error: error instanceof Error ? error.message : 'Could not start offscreen playback.',
            })
          })
        return true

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
