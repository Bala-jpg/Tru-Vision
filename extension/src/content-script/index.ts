import { MeetDOMAdapter } from './meet-dom-adapter'
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import ModuleFactory from '@mediapipe/tasks-vision/vision_wasm_module_internal.js'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import { normalizeHandLandmarks } from './landmarks'
import { PhraseAccumulator } from './phrase-accumulator'
import { PredictionStabilizer } from './prediction-stabilizer'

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
let debugPanelOpen = false
let recognitionMode: 'transformer_only' | 'static_only' | 'debug' | 'hybrid' = 'transformer_only'
let isIsolatedCapturing = false
let isolatedFrames: number[][] = []
let captureFps = 0
const frameTickTimes: number[] = []
let latestDebugSnapshot: {
  handCount: number
  handedness: string
  thumbSpread: string
  activeFrames: number
  source: string
  resolution: string
} = {
  handCount: 0,
  handedness: '—',
  thumbSpread: '—',
  activeFrames: 0,
  source: '—',
  resolution: '—',
}
let latestServerDebug: Record<string, unknown> | null = null
let latestFramesRef: number[][] = []

type RecordedSample = {
  label: string
  timestamp: number
  feature_schema: string
  mode: string
  capture_fps: number
  resolution: string
  frame_source: string
  handedness: string
  landmarks: number[][]
  prediction_source?: string
  rejection_reason?: string | null
  top5?: Array<{ label: string; confidence: number }>
  static_pose?: { label: string; confidence: number } | null
  motion_energy?: number
}
const recordedSamples: RecordedSample[] = []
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

function renderDebugStats() {
  if (!debugPanelOpen) return
  const statsEl = getOverlayShadow()?.getElementById('truvision-debug-stats')
  if (!statsEl) return
  const energy =
    typeof latestServerDebug?.['motion_energy'] === 'number'
      ? latestServerDebug['motion_energy'].toFixed(3)
      : '—'
  const latency =
    typeof latestServerDebug?.['inference_ms'] === 'number'
      ? `${latestServerDebug['inference_ms'].toFixed(1)}ms`
      : '—'
  const margin =
    typeof latestServerDebug?.['margin'] === 'number'
      ? `${Math.round(latestServerDebug['margin'] * 100)}%`
      : '—'
  const state =
    isIsolatedCapturing
      ? `CAPTURING (${isolatedFrames.length}f)`
      : typeof latestServerDebug?.['state'] === 'string'
        ? latestServerDebug['state']
        : latestDebugSnapshot.handCount > 0
          ? 'TRACKING'
          : 'NO_HAND'
  const rejectReason =
    typeof latestServerDebug?.['rejection_reason'] === 'string'
      ? latestServerDebug['rejection_reason']
      : 'none'
  const engine =
    typeof latestServerDebug?.['engine'] === 'string' ? latestServerDebug['engine'] : '—'
  const modelVersion =
    typeof latestServerDebug?.['model_version'] === 'string'
      ? latestServerDebug['model_version']
      : 'v1-136c-cnn-transformer'
  const schema =
    typeof latestServerDebug?.['feature_schema'] === 'string'
      ? latestServerDebug['feature_schema']
      : 'v1_hand_only_126'
  const featDim =
    typeof latestServerDebug?.['feature_dim'] === 'number'
      ? latestServerDebug['feature_dim']
      : 126
  const src =
    typeof latestServerDebug?.['source'] === 'string' ? latestServerDebug['source'] : '—'
  const disagreement = latestServerDebug?.['disagreement'] === true ? ' [DIFF]' : ''
  const staticPose = latestServerDebug?.['static_pose'] as
    | { label: string; confidence: number }
    | null
    | undefined
  const staticText = staticPose
    ? `${staticPose.label} (${Math.round(staticPose.confidence * 100)}%)`
    : 'none'
  const top5Raw = Array.isArray(latestServerDebug?.['top5'])
    ? latestServerDebug['top5']
    : Array.isArray(latestServerDebug?.['top3'])
      ? latestServerDebug['top3']
      : []
  const top5 =
    top5Raw.length > 0
      ? (top5Raw as Array<{ label: string; confidence: number }>)
          .map((t) => `${t.label}:${Math.round(t.confidence * 100)}%`)
          .join(' | ')
      : '—'
  const lines = [
    `State: ${state} · Mode: ${recognitionMode}`,
    `Cam: ${latestDebugSnapshot.source} ${latestDebugSnapshot.resolution} · ${captureFps.toFixed(1)} FPS`,
    `Hands: ${latestDebugSnapshot.handCount} (${latestDebugSnapshot.handedness})`,
    `ThumbX-PinkyX: ${latestDebugSnapshot.thumbSpread} · Active: ${latestDebugSnapshot.activeFrames}/30`,
    `Engine: ${engine} (${modelVersion})`,
    `Schema: ${schema} (${featDim}d)`,
    `Energy: ${energy} · Margin: ${margin} · Latency: ${latency}`,
    `Source: ${src}${disagreement} · Reject: ${rejectReason}`,
    `Static: ${staticText}`,
    `Top-5: ${top5}`,
  ]
  statsEl.textContent = lines.join('\n')
}

function updateSpokenUI(sentence: string) {
  const shadow = getOverlayShadow()
  if (!shadow) return
  const spokenPanel = shadow.getElementById('truvision-spoken-panel')
  if (spokenPanel) {
    spokenPanel.innerHTML = `Spoken: <span style="color:#81C784;">"${sentence}"</span>`
  }
}

const predictionStabilizer = new PredictionStabilizer({ windowSize: 3, minVotes: 2 })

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
          <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:10px;">
            <div style="display:flex; align-items:center; gap:8px;">
              <span id="truvision-status-dot" title="Backend: ${wsConnectionStatus}" style="width:8px;height:8px;background:${getStatusDotColor(wsConnectionStatus)};border-radius:50%;display:inline-block;"></span>
              <strong style="font-size:14px; color:#64B5F6;">TruVision</strong>
            </div>
            <button id="truvision-debug-toggle" type="button" style="
              background: rgba(255,255,255,0.08);
              color: #ccc;
              border: 1px solid rgba(255,255,255,0.14);
              border-radius: 6px;
              font-size: 11px;
              padding: 2px 8px;
              cursor: pointer;
            ">Debug</button>
          </div>
          <div id="truvision-signs-panel" style="color:#ccc; margin-bottom:4px;">
            Sign: <strong style="color:#64B5F6;">—</strong>
          </div>
          <div id="truvision-phrase-panel" style="color:#aaa; font-size:12px; margin-bottom:4px; min-height:16px;"></div>
          <div id="truvision-spoken-panel" style="color:#81C784; font-size:12px; margin-bottom:8px; min-height:16px;"></div>
          <div id="truvision-captions-panel" style="color:#ccc; font-style:italic;">
            Waiting for audio...
          </div>
          <div id="truvision-debug-panel" style="
            display: none;
            margin-top: 10px;
            padding-top: 10px;
            border-top: 1px solid rgba(255,255,255,0.12);
            font-size: 11px;
            line-height: 1.45;
            color: #bdbdbd;
          ">
            <div id="truvision-debug-stats" style="font-family:monospace; white-space:pre-line; margin-bottom:8px;">Waiting for telemetry...</div>
            <div style="display:flex; align-items:center; gap:6px; margin-bottom:6px;">
              <span style="color:#aaa;">Mode:</span>
              <select id="truvision-mode-select" style="
                flex: 1;
                background: #222;
                color: #fff;
                border: 1px solid rgba(255,255,255,0.18);
                border-radius: 5px;
                font-size: 11px;
                padding: 2px 4px;
              ">
                <option value="transformer_only" selected>transformer_only</option>
                <option value="debug">debug (both)</option>
                <option value="static_only">static_only</option>
                <option value="hybrid">hybrid (legacy)</option>
              </select>
            </div>
            <div style="display:flex; gap:4px; margin-bottom:6px;">
              <button id="truvision-isolated-btn" type="button" style="
                flex: 1;
                background: #2e7d32;
                color: #fff;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                padding: 4px 6px;
                cursor: pointer;
              ">Start Cap</button>
              <button id="truvision-reset-btn" type="button" style="
                background: rgba(255,255,255,0.12);
                color: #fff;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                padding: 4px 8px;
                cursor: pointer;
              ">Reset</button>
            </div>
            <div style="display:flex; gap:4px; margin-bottom:6px;">
              <input id="truvision-record-label" type="text" placeholder="Label (e.g. thankyou)" style="
                flex: 1;
                min-width: 0;
                background: rgba(255,255,255,0.08);
                border: 1px solid rgba(255,255,255,0.16);
                border-radius: 5px;
                color: #fff;
                font-size: 11px;
                padding: 3px 6px;
              " />
              <button id="truvision-record-btn" type="button" style="
                background: #1e88e5;
                color: #fff;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                padding: 3px 8px;
                cursor: pointer;
              ">Rec</button>
              <button id="truvision-export-btn" type="button" style="
                background: rgba(255,255,255,0.12);
                color: #fff;
                border: none;
                border-radius: 5px;
                font-size: 11px;
                padding: 3px 8px;
                cursor: pointer;
              ">Export (0)</button>
            </div>
          </div>
        </div>
      `
      shadow.appendChild(container)
      parent.appendChild(anchor)

      const debugToggle = shadow.getElementById('truvision-debug-toggle')
      const debugPanel = shadow.getElementById('truvision-debug-panel')
      const modeSelect = shadow.getElementById('truvision-mode-select') as HTMLSelectElement | null
      const isolatedBtn = shadow.getElementById('truvision-isolated-btn')
      const resetBtn = shadow.getElementById('truvision-reset-btn')
      const recordBtn = shadow.getElementById('truvision-record-btn')
      const exportBtn = shadow.getElementById('truvision-export-btn')
      const labelInput = shadow.getElementById('truvision-record-label') as HTMLInputElement | null

      debugToggle?.addEventListener('click', () => {
        debugPanelOpen = !debugPanelOpen
        if (debugPanel) debugPanel.style.display = debugPanelOpen ? 'block' : 'none'
        renderDebugStats()
      })
      modeSelect?.addEventListener('change', () => {
        const val = modeSelect.value
        if (
          val === 'transformer_only' ||
          val === 'static_only' ||
          val === 'debug' ||
          val === 'hybrid'
        ) {
          recognitionMode = val
        }
        renderDebugStats()
      })
      isolatedBtn?.addEventListener('click', () => {
        if (!isIsolatedCapturing) {
          isIsolatedCapturing = true
          isolatedFrames = []
          isolatedBtn.textContent = 'Stop & Classify'
          isolatedBtn.style.background = '#c62828'
          setVisionStatus(`Sign: <span style="color:#81C784;">Capturing isolated sign...</span>`)
        } else {
          isIsolatedCapturing = false
          isolatedBtn.textContent = 'Start Cap'
          isolatedBtn.style.background = '#2e7d32'
          if (isolatedFrames.length >= 5) {
            const payloadFrames = isolatedFrames.map((f) => [...f])
            latestFramesRef = payloadFrames
            void chrome.runtime
              .sendMessage({
                type: 'STREAM_LANDMARKS',
                payload: {
                  landmarks: payloadFrames,
                  frame_count: payloadFrames.length,
                  timestamp: Date.now(),
                  mode: recognitionMode,
                  debug: true,
                  isolated_capture: true,
                  transformer_only: recognitionMode === 'transformer_only',
                },
              })
              .catch((error: unknown) => {
                console.warn('Failed to send isolated capture:', error)
              })
          }
          setVisionStatus(`Sign: <span style="color:#90CAF9;">Processing...</span>`)
        }
        renderDebugStats()
      })
      resetBtn?.addEventListener('click', () => {
        isIsolatedCapturing = false
        isolatedFrames = []
        latestFramesRef = []
        latestServerDebug = null
        phraseAccumulator.reset()
        predictionStabilizer.reset()
        if (isolatedBtn) {
          isolatedBtn.textContent = 'Start Cap'
          isolatedBtn.style.background = '#2e7d32'
        }
        setVisionStatus(`Sign: <span style="color:#90CAF9;">Ready</span>`)
        renderDebugStats()
      })
      recordBtn?.addEventListener('click', () => {
        const label = (labelInput?.value ?? '').trim().toLowerCase()
        const seqToSave = isolatedFrames.length >= 5 ? isolatedFrames : latestFramesRef
        if (!label || seqToSave.length < 5) return
        const top5Raw = latestServerDebug?.['top5'] ?? latestServerDebug?.['top3']
        const staticRaw = latestServerDebug?.['static_pose']
        recordedSamples.push({
          label,
          timestamp: Date.now(),
          feature_schema: 'v1_hand_only_126',
          mode: recognitionMode,
          capture_fps: Number(captureFps.toFixed(1)),
          resolution: latestDebugSnapshot.resolution,
          frame_source: latestDebugSnapshot.source,
          handedness: latestDebugSnapshot.handedness,
          landmarks: seqToSave.map((f) => [...f]),
          prediction_source:
            typeof latestServerDebug?.['source'] === 'string'
              ? latestServerDebug['source']
              : undefined,
          rejection_reason:
            typeof latestServerDebug?.['rejection_reason'] === 'string'
              ? latestServerDebug['rejection_reason']
              : null,
          top5: Array.isArray(top5Raw)
            ? (top5Raw as Array<{ label: string; confidence: number }>)
            : undefined,
          static_pose:
            staticRaw && typeof staticRaw === 'object'
              ? (staticRaw as { label: string; confidence: number })
              : null,
          motion_energy:
            typeof latestServerDebug?.['motion_energy'] === 'number'
              ? latestServerDebug['motion_energy']
              : undefined,
        })
        if (exportBtn) exportBtn.textContent = `Export (${recordedSamples.length})`
      })
      exportBtn?.addEventListener('click', () => {
        if (recordedSamples.length === 0) return
        const blob = new Blob([JSON.stringify(recordedSamples, null, 2)], {
          type: 'application/json',
        })
        const url = URL.createObjectURL(blob)
        const a = document.createElement('a')
        a.href = url
        a.download = `truvision_recorded_sequences_${Date.now()}.json`
        a.click()
        URL.revokeObjectURL(url)
      })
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
    setVisionStatus(`Sign: <span style="color:#90CAF9;">Ready</span>`)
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
          predictionStabilizer.reset()
          setVisionStatus(`Sign: <span style="color:#90CAF9;">Ready</span>`)
        }
      } else {
        consecutiveNoHandFrames = 0
        const signsPanel = getOverlayShadow()?.getElementById('truvision-signs-panel')
        const currentText = signsPanel?.textContent ?? ''
        if (!currentText.includes('%')) {
          setVisionStatus(`Sign: <span style="color:#FFB74D;">Tracking hand...</span>`)
        }
      }

      const normFrame = normalizeHandLandmarks(hands)
      frameTickTimes.push(now)
      if (frameTickTimes.length > 15) frameTickTimes.shift()
      if (frameTickTimes.length >= 2) {
        const span = frameTickTimes[frameTickTimes.length - 1] - frameTickTimes[0]
        if (span > 0) captureFps = ((frameTickTimes.length - 1) * 1000) / span
      }

      if (isIsolatedCapturing) {
        isolatedFrames.push(normFrame)
      }
      frames.push(normFrame)
      if (frames.length > 30) frames.shift()
      framesSinceSend += 1
      if (!isIsolatedCapturing) {
        latestFramesRef = frames
      }

      const activeHandFrames = frames.filter((frame) => frame.some((v) => v !== 0)).length
      const handednessSummary =
        hands.length > 0
          ? hands.map((h) => `${h.side}->${h.side === 'Left' ? 'RH' : 'LH'}`).join(',')
          : '—'
      const spreadSummary =
        hands.length > 0
          ? hands
              .map((h) => `${(h.points[4].x - h.points[17].x).toFixed(2)}`)
              .join(',')
          : '—'
      latestDebugSnapshot = {
        handCount: hands.length,
        handedness: handednessSummary,
        thumbSpread: spreadSummary,
        activeFrames: activeHandFrames,
        source: usingMeetVideo ? 'meet' : 'cam',
        resolution: `${w}x${h}`,
      }
      renderDebugStats()

      // Hand Activity Gate: skip continuous streaming during manual isolated capture
      if (!isIsolatedCapturing && frames.length === 30 && framesSinceSend >= 5) {
        framesSinceSend = 0
        if (activeHandFrames >= 15) {
          void chrome.runtime
            .sendMessage({
              type: 'STREAM_LANDMARKS',
              payload: {
                landmarks: frames,
                frame_count: frames.length,
                timestamp: Date.now(),
                mode: recognitionMode,
                debug: debugPanelOpen || recognitionMode === 'debug',
                isolated_capture: false,
                transformer_only: recognitionMode === 'transformer_only',
              },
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
  predictionStabilizer.reset()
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

    if (type === 'SIGN_DEBUG') {
      latestServerDebug = payload
      const state = typeof payload.state === 'string' ? payload.state : ''
      if (state === 'NO_HAND' || state === 'IDLE') {
        predictionStabilizer.reset()
      }
      if (state === 'UNKNOWN' && !isIsolatedCapturing) {
        setVisionStatus(`Sign: <span style="color:#9e9e9e;">Unknown (rejected)</span>`)
      }
      renderDebugStats()
    } else if (type === 'SIGN_RECOGNIZED') {
      if (!preferences.sign_detection_enabled) return
      const state = typeof payload.state === 'string' ? payload.state : 'RECOGNIZED'
      if (state !== 'RECOGNIZED') return
      const sign = typeof payload.sign === 'string' ? payload.sign : ''
      const confidence = typeof payload.confidence === 'number' ? payload.confidence : 0
      const isolated = payload.isolated_capture === true
      const stableSign = predictionStabilizer.push(sign, isolated)
      console.log(
        `[TruVision] Sign recognized: ${sign} (${Math.round(confidence * 100)}%) stable=${stableSign ?? 'pending'}`
      )
      if (stableSign) {
        updateSignsUI(stableSign, confidence)
        phraseAccumulator.addSign(stableSign, confidence)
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
