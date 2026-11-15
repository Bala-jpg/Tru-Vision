import { MeetDOMAdapter } from './meet-dom-adapter'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import { normalizeHandLandmarks } from './landmarks'

console.log('TruVision content script initialized.')

const domAdapter = MeetDOMAdapter.getInstance()

let isSessionActive = false
let webcamStream: MediaStream | null = null
let webcamVideo: HTMLVideoElement | null = null
let handLandmarker: HandLandmarker | null = null
let captureFrameId: number | null = null
let preferencesLoaded = false
let webcamInitGeneration = 0
let preferences = {
  tts_enabled: true,
  captions_enabled: true,
  sign_detection_enabled: true,
}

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
            <span style="width:8px;height:8px;background:#4CAF50;border-radius:50%;display:inline-block;"></span>
            <strong style="font-size:14px; color:#64B5F6;">TruVision</strong>
          </div>
          <div id="truvision-signs-panel" style="color:#ccc; margin-bottom:6px;">
            Sign: <strong style="color:#64B5F6;">—</strong>
          </div>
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
  document.getElementById('truvision-overlay-root')?.remove()
  chrome.runtime.sendMessage({ type: 'STOP_SESSION' })
  stopWebcamCapture()
}

// ─── Webcam Capture (Landmark stub — MediaPipe wired in later) ───────────────

async function startWebcamCapture() {
  if (!preferences.sign_detection_enabled || webcamStream) return
  const generation = ++webcamInitGeneration
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
      audio: false,
    })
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

    const wasm = await FilesetResolver.forVisionTasks(chrome.runtime.getURL('mediapipe/wasm'))
    if (generation !== webcamInitGeneration || !preferences.sign_detection_enabled) return
    handLandmarker = await HandLandmarker.createFromOptions(wasm, {
      baseOptions: {
        modelAssetPath: chrome.runtime.getURL('mediapipe/hand_landmarker.task'),
      },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    })
    if (generation !== webcamInitGeneration || !preferences.sign_detection_enabled) {
      handLandmarker.close()
      handLandmarker = null
      return
    }

    let lastInferenceTime = 0
    let lastVideoTime = -1
    const frames: number[][] = []
    let framesSinceSend = 0
    const capture = (now: number) => {
      captureFrameId = requestAnimationFrame(capture)
      if (!preferences.sign_detection_enabled || !handLandmarker || !webcamVideo) return
      if (now - lastInferenceTime < 100 || webcamVideo.currentTime === lastVideoTime) return

      lastInferenceTime = now
      lastVideoTime = webcamVideo.currentTime
      const result = handLandmarker.detectForVideo(webcamVideo, Math.round(now))
      const hands = result.landmarks.flatMap((points, index) => {
        const side = result.handednesses[index]?.[0]?.categoryName
        return side === 'Left' || side === 'Right'
          ? [{ side: side as 'Left' | 'Right', points: points as NormalizedLandmark[] }]
          : []
      })
      frames.push(normalizeHandLandmarks(hands))
      if (frames.length > 30) frames.shift()
      framesSinceSend += 1

      if (frames.length === 30 && framesSinceSend >= 5) {
        framesSinceSend = 0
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
    captureFrameId = requestAnimationFrame(capture)
  } catch (error) {
    console.warn('Failed to initialize webcam or MediaPipe hand landmarks:', error)
    stopWebcamCapture()
  }
}

function stopWebcamCapture() {
  webcamInitGeneration += 1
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
      const panel = shadow.getElementById('truvision-signs-panel')
      if (panel) {
        const sign = payload.sign as string
        const confidence = Math.round((payload.confidence as number) * 100)
        panel.innerHTML = `Sign: <strong style="color:#64B5F6;">${sign}</strong> <span style="color:#888;">(${confidence}%)</span>`

        // TTS playback starts here once the backend supplies synthesized audio.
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

chrome.storage.local.get('user_preferences', (result) => {
  const storedPreferences = result['user_preferences']
  if (storedPreferences && typeof storedPreferences === 'object') {
    preferences = { ...preferences, ...storedPreferences }
  }
  preferencesLoaded = true
})

chrome.storage.onChanged.addListener((changes) => {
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
