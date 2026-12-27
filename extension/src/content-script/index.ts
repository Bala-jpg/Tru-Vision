import { MeetDOMAdapter } from './meet-dom-adapter'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import ModuleFactory from '@mediapipe/tasks-vision/vision_wasm_module_internal.js'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import { normalizeHandLandmarks } from './landmarks'
import { PhraseAccumulator } from './phrase-accumulator'

console.log('[TruVision] Content script initialized on Google Meet.')

const domAdapter = MeetDOMAdapter.getInstance()

let isSessionActive = false
let webcamStream: MediaStream | null = null
let webcamVideo: HTMLVideoElement | null = null
let handLandmarker: HandLandmarker | null = null
let captureFrameId: number | null = null
let preferencesLoaded = false
let webcamInitGeneration = 0
let wsConnectionStatus = 'disconnected'
let preferences = {
  tts_enabled: true,
  tts_voice: 'en-IN-Wavenet-B',
  tts_speed: 1.0,
  captions_enabled: true,
  sign_detection_enabled: true,
}

function getOverlayShadow(): ShadowRoot | null {
  const anchor = document.getElementById('truvision-overlay-root')
  return anchor?.shadowRoot ?? null
}

function updateSignsUI(sign?: string, confidence?: number, phraseWords?: string[]) {
  const shadow = getOverlayShadow()
  if (!shadow) return

  if (sign !== undefined) {
    const signsPanel = shadow.getElementById('truvision-signs-panel')
    if (signsPanel) {
      const confText =
        confidence !== undefined ? ` <span style="color:#888;">(${Math.round(confidence * 100)}%)</span>` : ''
      signsPanel.innerHTML = `Sign: <strong style="color:#64B5F6;">${sign}</strong>${confText}`
    }
  }

  if (phraseWords !== undefined) {
    const phrasePanel = shadow.getElementById('truvision-phrase-panel')
    if (phrasePanel) {
      if (phraseWords.length > 0) {
        phrasePanel.innerHTML = `Phrase: <span style="color:#fff;">${phraseWords.join(' ')}</span>`
      } else {
        phrasePanel.innerHTML = ''
      }
    }
  }
}

function getStatusDotColor(status: string): string {
  if (status === 'connected') return '#4CAF50'
  if (status === 'connecting') return '#FFB74D'
  return '#EF5350'
}

function updateConnectionDot(status: string) {
  wsConnectionStatus = status
  const dot = getOverlayShadow()?.getElementById('truvision-status-dot')
  if (dot) {
    dot.style.background = getStatusDotColor(status)
    dot.title = `Backend: ${status}`
  }
}

function updateSpokenUI(sentence: string) {
  const shadow = getOverlayShadow()
  if (!shadow) return
  const spokenPanel = shadow.getElementById('truvision-spoken-panel')
  if (spokenPanel) {
    spokenPanel.innerHTML = `Spoken: <span style="color:#81C784;">"${sentence}"</span>`
  }
}

const phraseAccumulator = new PhraseAccumulator({
  duplicateDebounceMs: 1200,
  pauseThresholdMs: 1500,
  onSignAdded: (sign, phrase) => {
    updateSignsUI(sign, undefined, phrase)
  },
  onPhraseComplete: (phrase) => {
    if (!phrase.trim()) return
    chrome.runtime
      .sendMessage({
        type: 'SPEAK_PHRASE',
        payload: {
          phrase,
          voice: preferences.tts_voice,
          speed: preferences.tts_speed,
          tts_enabled: preferences.tts_enabled,
        },
      })
      .catch((error: unknown) => {
        console.warn('Failed to forward phrase for speech synthesis:', error)
      })
  },
})

// ─── Session Lifecycle ──────────────────────────────────────────────────────

function checkSession() {
  if (!preferencesLoaded) return
  const insideCall = domAdapter.isInsideCall()
  if (insideCall && !isSessionActive) {
    console.log('Google Meet call detected. Initializing TruVision session...')
    startSession()
  } else if (!insideCall && isSessionActive) {
    console.log('Left Google Meet call. Stopping TruVision session.')
    stopSession()
  }
}

function startSession() {
  isSessionActive = true

  // Inject overlay if not already present
  if (!document.getElementById('truvision-overlay-root')) {
    const parent = domAdapter.getOverlayAnchor()
    if (parent) {
      const anchor = document.createElement('div')
      anchor.id = 'truvision-overlay-root'

      // Shadow DOM isolates our CSS from Google Meet's stylesheet
      const shadow = anchor.attachShadow({ mode: 'open' })
      const container = document.createElement('div')
      container.id = 'truvision-container'
      container.innerHTML = `
        <div style="
          position: fixed;
          bottom: 80px;
          right: 20px;
          background: rgba(18, 18, 18, 0.96);
          color: #e8e8e8;
          padding: 16px 20px;
          border-radius: 14px;
          font-family: 'Outfit', 'Inter', sans-serif;
          font-size: 13px;
          box-shadow: 0 8px 32px rgba(0,0,0,0.5);
          border: 1px solid rgba(255,255,255,0.08);
          z-index: 9999;
          width: 300px;
          backdrop-filter: blur(12px);
        ">
          <div style="display:flex; align-items:center; gap:8px; margin-bottom:10px;">
            <span id="truvision-status-dot" title="Backend: ${wsConnectionStatus}" style="width:8px;height:8px;background:${getStatusDotColor(wsConnectionStatus)};border-radius:50%;display:inline-block;"></span>
            <strong style="font-size:14px; color:#64B5F6;">TruVision</strong>
          </div>
          <div id="truvision-signs-panel" style="color:#ccc; margin-bottom:4px;">
            Sign: <strong style="color:#64B5F6;">—</strong>
          </div>
          <div id="truvision-phrase-panel" style="color:#aaa; font-size:12px; margin-bottom:4px; min-height:16px;"></div>
          <div id="truvision-spoken-panel" style="color:#81C784; font-size:12px; margin-bottom:8px; min-height:16px;"></div>
          <div id="truvision-captions-panel" style="color:#ccc; font-style:italic;">
            Waiting for audio...
          </div>
        </div>
      `
      shadow.appendChild(container)
      parent.appendChild(anchor)
    }
  }

  // Signal background worker to start WS connections + offscreen document
  chrome.runtime.sendMessage({ type: 'START_SESSION' }, (response: unknown) => {
    console.log('Session init response:', response)
  })

  startWebcamCapture()
}

function stopSession() {
  isSessionActive = false
  phraseAccumulator.reset()
  document.getElementById('truvision-overlay-root')?.remove()
  chrome.runtime.sendMessage({ type: 'STOP_SESSION' })
  stopWebcamCapture()
}

// ─── Webcam Capture (Landmark stub — MediaPipe wired in later) ───────────────

function setVisionStatus(html: string) {
  const signsPanel = getOverlayShadow()?.getElementById('truvision-signs-panel')
  if (signsPanel) {
    signsPanel.innerHTML = html
  }
}

async function startWebcamCapture() {
  if (!preferences.sign_detection_enabled) {
    setVisionStatus(`Sign: <span style="color:#888;">Disabled in popup</span>`)
    return
  }
  if (webcamStream) return
  const generation = ++webcamInitGeneration
  console.log('[TruVision] Initializing webcam capture (generation ' + generation + ')...')
  setVisionStatus(`Sign: <span style="color:#FFB74D;">Requesting camera...</span>`)
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
      audio: false,
    })
    console.log('[TruVision] Webcam access granted.')
    if (
      !isSessionActive ||
      !preferences.sign_detection_enabled ||
      generation !== webcamInitGeneration
    ) {
      stream.getTracks().forEach((track) => track.stop())
      return
    }
    webcamStream = stream

    const video = document.createElement('video')
    video.autoplay = true
    video.muted = true
    video.playsInline = true
    video.srcObject = stream
    video.style.cssText = 'position:fixed;width:1px;height:1px;opacity:0;pointer-events:none;'
    document.documentElement.appendChild(video)
    webcamVideo = video
    await video.play()
    if (generation !== webcamInitGeneration || !preferences.sign_detection_enabled) return

    // Import the ESM glue as trusted extension code. MediaPipe's default loader
    // injects a classic script into the host page, which cannot populate the
    // content script's isolated global. The factory is already registered by
    // the static import, so suppress the runtime script-loader URL.
    const isolatedGlobal = globalThis as typeof globalThis & {
      ModuleFactory: typeof ModuleFactory
    }
    isolatedGlobal.ModuleFactory = ModuleFactory
    const wasmUrl = chrome.runtime.getURL('mediapipe/wasm')
    setVisionStatus(`Sign: <span style="color:#FFB74D;">Loading hand model...</span>`)
    console.log('[TruVision] Resolving MediaPipe WASM from:', wasmUrl)
    const wasm = await FilesetResolver.forVisionTasks(wasmUrl, true)
    wasm.wasmLoaderPath = ''
    if (generation !== webcamInitGeneration || !preferences.sign_detection_enabled) return
    const modelAssetPath = chrome.runtime.getURL('mediapipe/hand_landmarker.task')
    console.log('[TruVision] Loading MediaPipe HandLandmarker model:', modelAssetPath)
    handLandmarker = await HandLandmarker.createFromOptions(wasm, {
      baseOptions: {
        modelAssetPath,
      },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.4,
      minHandPresenceConfidence: 0.4,
      minTrackingConfidence: 0.4,
    })
    console.log('[TruVision] MediaPipe HandLandmarker ready. Tracking hands...')
    setVisionStatus(`Sign: <span style="color:#90CAF9;">Ready (show hand)</span>`)
    if (generation !== webcamInitGeneration || !preferences.sign_detection_enabled) {
      handLandmarker.close()
      handLandmarker = null
      return
    }

    let lastInferenceTime = 0
    let lastVideoTime = -1
    let lastTimestampMs = 0
    let sawFirstFrame = false
    const captureStartedAt = performance.now()
    const frames: number[][] = []
    let framesSinceSend = 0
    let consecutiveNoHandFrames = 0
    const frameCanvas = document.createElement('canvas')
    const frameCtx = frameCanvas.getContext('2d', { willReadFrequently: true })
    let usingMeetVideo = false

    const getSampleBrightness = (ctx: CanvasRenderingContext2D, w: number, h: number): number => {
      try {
        const data = ctx.getImageData(0, 0, Math.min(w, 64), Math.min(h, 48)).data
        let sum = 0
        let count = 0
        for (let i = 0; i < data.length; i += 16) {
          sum += data[i] + data[i + 1] + data[i + 2]
          count += 3
        }
        return count > 0 ? Math.round(sum / count) : 0
      } catch {
        return 128
      }
    }

    const findMeetVideo = (): HTMLVideoElement | null => {
      const videos = Array.from(document.querySelectorAll('video'))
      return (
        videos.find(
          (v) => v !== webcamVideo && v.readyState >= 2 && v.videoWidth >= 160 && v.videoHeight >= 120
        ) ?? null
      )
    }

    const capture = (now: number) => {
      captureFrameId = requestAnimationFrame(capture)
      if (!preferences.sign_detection_enabled || !handLandmarker || !webcamVideo || !frameCtx) return

      let sourceVideo: HTMLVideoElement = webcamVideo
      if (webcamVideo.readyState < 2 || webcamVideo.videoWidth === 0 || usingMeetVideo) {
        const meetVideo = findMeetVideo()
        if (meetVideo) {
          sourceVideo = meetVideo
          usingMeetVideo = true
        } else if (!sawFirstFrame && now - captureStartedAt > 3000) {
          setVisionStatus(`Sign: <span style="color:#ef5350;">No camera frames (check cam)</span>`)
          return
        } else {
          return
        }
      }

      if (now - lastInferenceTime < 100) return
      if (!usingMeetVideo && sourceVideo.currentTime === lastVideoTime) return

      const w = Math.min(sourceVideo.videoWidth, 640)
      const h = Math.round((sourceVideo.videoHeight / sourceVideo.videoWidth) * w)
      if (w <= 0 || h <= 0) return
      if (frameCanvas.width !== w || frameCanvas.height !== h) {
        frameCanvas.width = w
        frameCanvas.height = h
      }

      frameCtx.drawImage(sourceVideo, 0, 0, w, h)
      const brightness = getSampleBrightness(frameCtx, w, h)
      if (!usingMeetVideo && brightness < 3) {
        const meetVideo = findMeetVideo()
        if (meetVideo) {
          usingMeetVideo = true
          sourceVideo = meetVideo
          frameCtx.drawImage(sourceVideo, 0, 0, w, h)
        }
      }

      sawFirstFrame = true
      lastInferenceTime = now
      lastVideoTime = sourceVideo.currentTime
      const ts = Math.max(Math.round(now), lastTimestampMs + 1)
      lastTimestampMs = ts

      const result = handLandmarker.detectForVideo(frameCanvas, ts)
      const hands = result.landmarks.map((points, index) => {
        const rawSide = result.handednesses[index]?.[0]?.categoryName
        const side: 'Left' | 'Right' =
          rawSide === 'Left' || rawSide === 'Right'
            ? rawSide
            : index === 0
              ? 'Right'
              : 'Left'
        return { side, points: points as NormalizedLandmark[] }
      })

      if (hands.length === 0) {
        consecutiveNoHandFrames++
        // If user dropped their hands for 1+ seconds, clear stale window and finalize ongoing phrase
        if (consecutiveNoHandFrames >= 10) {
          if (frames.length > 0) {
            frames.length = 0
          }
          phraseAccumulator.finalizePhrase()
          const srcLabel = usingMeetVideo ? 'meet' : 'cam'
          setVisionStatus(
            `Sign: <span style="color:#90CAF9;">Ready (show hand · ${srcLabel} ${w}x${h})</span>`
          )
        }
      } else {
        consecutiveNoHandFrames = 0
        const signsPanel = getOverlayShadow()?.getElementById('truvision-signs-panel')
        const currentText = signsPanel?.textContent ?? ''
        if (!currentText.includes('%')) {
          setVisionStatus(
            `Sign: <span style="color:#FFB74D;">Tracking ${hands.length} hand${hands.length > 1 ? 's' : ''} (${frames.length}/30)...</span>`
          )
        }
      }

      frames.push(normalizeHandLandmarks(hands))
      if (frames.length > 30) frames.shift()
      framesSinceSend += 1

      // Hand Activity Gate: require at least 15 frames in the 30-frame window to contain active hands
      if (frames.length === 30 && framesSinceSend >= 5) {
        framesSinceSend = 0
        const activeHandFrames = frames.filter((frame) => frame.some((v) => v !== 0)).length
        if (activeHandFrames >= 15) {
          void chrome.runtime
            .sendMessage({
              type: 'STREAM_LANDMARKS',
              payload: { landmarks: frames, frame_count: frames.length, timestamp: Date.now() },
            })
            .catch((error: unknown) => {
              console.warn('Failed to forward MediaPipe landmarks:', error)
            })
        }
      }
    }
    captureFrameId = requestAnimationFrame(capture)
  } catch (error) {
    const errorMsg = error instanceof Error ? error.message : String(error)
    console.error('[TruVision] Failed to initialize webcam or MediaPipe hand landmarks:', error)
    const shadow = getOverlayShadow()
    const signsPanel = shadow?.getElementById('truvision-signs-panel')
    if (signsPanel) {
      signsPanel.innerHTML = `<span style="color:#ef5350;">Vision error: ${errorMsg}</span>`
    }
    stopWebcamCapture()
  }
}

function stopWebcamCapture() {
  webcamInitGeneration += 1
  phraseAccumulator.reset()
  if (captureFrameId !== null) {
    cancelAnimationFrame(captureFrameId)
    captureFrameId = null
  }
  handLandmarker?.close()
  handLandmarker = null
  webcamVideo?.pause()
  webcamVideo?.remove()
  webcamVideo = null
  webcamStream?.getTracks().forEach((t) => t.stop())
  webcamStream = null
}

// ─── Message Receiver ────────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener(
  (message: { type: string; payload: Record<string, unknown> }) => {
    const { type, payload } = message
    const anchor = document.getElementById('truvision-overlay-root')
    if (!anchor?.shadowRoot) return

    const shadow = anchor.shadowRoot

    if (type === 'SIGN_RECOGNIZED') {
      if (!preferences.sign_detection_enabled) return
      const sign = typeof payload.sign === 'string' ? payload.sign : ''
      const confidence = typeof payload.confidence === 'number' ? payload.confidence : 0
      console.log(`[TruVision] Sign recognized: ${sign} (${Math.round(confidence * 100)}%)`)
      if (sign) {
        updateSignsUI(sign, confidence)
        phraseAccumulator.addSign(sign, confidence)
      }
    } else if (type === 'PHRASE_SPOKEN') {
      const corrected =
        (typeof payload.corrected === 'string' && payload.corrected) ||
        (typeof payload.original === 'string' && payload.original) ||
        ''
      if (corrected) {
        updateSpokenUI(corrected)
        updateSignsUI(undefined, undefined, [])
      }
    } else if (type === 'SPEECH_TRANSCRIBED') {
      if (!preferences.captions_enabled) return
      const panel = shadow.getElementById('truvision-captions-panel')
      if (panel) {
        panel.innerHTML = `<span style="font-style:normal; color:#e8e8e8;">${payload.text as string}</span>`
      }
    }
  }
)

// ─── Bootstrap ───────────────────────────────────────────────────────────────

setInterval(checkSession, 2000)

chrome.storage.local.get(['user_preferences', 'ws_connection_status'], (result) => {
  const storedPreferences = result['user_preferences']
  if (storedPreferences && typeof storedPreferences === 'object') {
    preferences = { ...preferences, ...storedPreferences }
  }
  if (typeof result['ws_connection_status'] === 'string') {
    updateConnectionDot(result['ws_connection_status'])
  }
  preferencesLoaded = true
})

chrome.storage.onChanged.addListener((changes) => {
  const updatedStatus = changes['ws_connection_status']?.newValue
  if (typeof updatedStatus === 'string') {
    updateConnectionDot(updatedStatus)
  }
  const updatedPreferences = changes['user_preferences']?.newValue
  if (updatedPreferences && typeof updatedPreferences === 'object') {
    const wasSignDetectionEnabled = preferences.sign_detection_enabled
    preferences = { ...preferences, ...updatedPreferences }
    if (isSessionActive && wasSignDetectionEnabled !== preferences.sign_detection_enabled) {
      if (preferences.sign_detection_enabled) {
        void startWebcamCapture()
      } else {
        stopWebcamCapture()
      }
    }
  }
})

domAdapter.onMuteChange((muted: boolean) => {
  console.log(`Mic state: ${muted ? 'MUTED' : 'LIVE'}`)
})
