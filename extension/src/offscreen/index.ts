import { AudioPlayer } from './audio-player'

const player = new AudioPlayer()
let capturedTabStream: MediaStream | null = null
let captureAudioContext: AudioContext | null = null
let captureProcessor: ScriptProcessorNode | null = null

type IncomingMessage = {
  type: string
  payload?: Record<string, unknown>
}

chrome.runtime.onMessage.addListener(
  (
    message: IncomingMessage,
    _sender: chrome.runtime.MessageSender,
    sendResponse: (r: unknown) => void
  ) => {
    const { type, payload } = message

    switch (type) {
      case 'PLAY_AUDIO_SRC':
        if (typeof payload?.audioBase64 !== 'string' || payload.audioBase64.length === 0) {
          sendResponse({ status: 'playback_failed', error: 'Audio payload is empty.' })
          return false
        }
        player
          .playBase64Audio(payload.audioBase64)
          .then(() => {
            sendResponse({ status: 'playing' })
          })
          .catch((error: unknown) => {
            sendResponse({
              status: 'playback_failed',
              error:
                error instanceof Error ? error.message : 'Audio decoding or playback failed.',
            })
          })
        return true

      case 'START_TAB_CAPTURE':
        if (payload?.streamId) {
          startAudioCapture(payload.streamId as string)
            .then(() => {
              sendResponse({ status: 'capture_started' })
            })
            .catch((error: unknown) => {
              sendResponse({
                status: 'capture_failed',
                error: error instanceof Error ? error.message : 'Tab audio capture failed.',
              })
            })
          return true
        }
        break

      case 'STOP_TAB_CAPTURE':
        stopAudioCapture()
        sendResponse({ status: 'capture_stopped' })
        return false

      default:
        sendResponse({ status: 'unsupported_message' })
        return false
    }
  }
)

async function startAudioCapture(streamId: string) {
  stopAudioCapture()
  const stream = await (
    navigator.mediaDevices as MediaDevices & {
      getUserMedia(constraints: Record<string, unknown>): Promise<MediaStream>
    }
  ).getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: 'tab',
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  })
  capturedTabStream = stream
  const audioCtx = new AudioContext({ sampleRate: 16000 })
  captureAudioContext = audioCtx
  const source = audioCtx.createMediaStreamSource(stream)
  // ScriptProcessor is deprecated but remains the broadly supported offscreen option.
  const processor = audioCtx.createScriptProcessor(4096, 1, 1)
  captureProcessor = processor

  source.connect(processor)
  // tabCapture silences the tab's normal output; pass it through to preserve local audio.
  processor.connect(audioCtx.destination)

  processor.onaudioprocess = (event: AudioProcessingEvent) => {
    const inputData = event.inputBuffer.getChannelData(0)
    event.outputBuffer.getChannelData(0).set(inputData)
    const buffer = new Int16Array(inputData.length)
    for (let i = 0; i < inputData.length; i++) {
      const sample = Math.max(-1, Math.min(1, inputData[i]))
      buffer[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
    }
    void chrome.runtime
      .sendMessage({
        type: 'STREAM_AUDIO_CHUNK',
        payload: { chunk: buffer.buffer },
      })
      .catch((error: unknown) => {
        console.warn('Could not forward captured audio:', error)
      })
  }
}

function stopAudioCapture() {
  if (captureProcessor) {
    captureProcessor.onaudioprocess = null
    captureProcessor.disconnect()
    captureProcessor = null
  }
  capturedTabStream?.getTracks().forEach((track) => track.stop())
  capturedTabStream = null
  if (captureAudioContext && captureAudioContext.state !== 'closed') {
    void captureAudioContext.close()
  }
  captureAudioContext = null
}
