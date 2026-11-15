import { useState, useEffect } from 'react'

type Preferences = {
  tts_enabled: boolean
  tts_voice: string
  tts_speed: number
  captions_enabled: boolean
  caption_font_size: string
  sign_detection_enabled: boolean
  overlay_position: string
  overlay_opacity: number
}

const defaultPrefs: Preferences = {
  tts_enabled: true,
  tts_voice: 'en-IN-Wavenet-B',
  tts_speed: 1.0,
  captions_enabled: true,
  caption_font_size: 'medium',
  sign_detection_enabled: true,
  overlay_position: 'bottom-right',
  overlay_opacity: 0.9,
}

const statusColors: Record<string, string> = {
  connected: '#4CAF50',
  connecting: '#FFC107',
  disconnected: '#F44336',
  failed: '#F44336',
}

export function Popup() {
  const [prefs, setPrefs] = useState<Preferences>(defaultPrefs)
  const [wsStatus, setWsStatus] = useState('disconnected')
  const [captureStatus, setCaptureStatus] = useState('stopped')
  const [captureError, setCaptureError] = useState('')
  const [playbackStatus, setPlaybackStatus] = useState('')

  useEffect(() => {
    if (typeof chrome === 'undefined' || !chrome.storage?.local) return

    chrome.storage.local.get(
      ['user_preferences', 'ws_connection_status', 'tab_audio_capture_status'],
      (res) => {
        if (res['user_preferences']) setPrefs(res['user_preferences'] as Preferences)
        if (res['ws_connection_status']) setWsStatus(res['ws_connection_status'] as string)
        if (res['tab_audio_capture_status']) {
          setCaptureStatus(res['tab_audio_capture_status'] as string)
        }
      }
    )

    const listener = (changes: Record<string, chrome.storage.StorageChange>) => {
      if (changes['ws_connection_status']?.newValue) {
        setWsStatus(changes['ws_connection_status'].newValue as string)
      }
      if (changes['tab_audio_capture_status']?.newValue) {
        const nextStatus = changes['tab_audio_capture_status'].newValue as string
        setCaptureStatus(nextStatus)
        if (nextStatus === 'active') {
          setCaptureError('')
        }
      }
    }
    chrome.storage.onChanged.addListener(listener)
    return () => chrome.storage.onChanged.removeListener(listener)
  }, [])

  const togglePref = (key: keyof Preferences) => {
    const updated = { ...prefs, [key]: !prefs[key] }
    setPrefs(updated)
    if (typeof chrome !== 'undefined' && chrome.storage?.local) {
      chrome.storage.local.set({ user_preferences: updated })
    }
    if (
      key === 'captions_enabled' &&
      ((updated.captions_enabled && captureStatus !== 'active') ||
        (!updated.captions_enabled && captureStatus === 'active'))
    ) {
      void toggleTabCapture()
    }
  }

  const toggleTabCapture = async () => {
    if (typeof chrome === 'undefined' || !chrome.tabCapture) return
    setCaptureError('')
    setCaptureStatus('starting')
    try {
      if (captureStatus === 'active') {
        await chrome.runtime.sendMessage({ type: 'STOP_TAB_AUDIO_CAPTURE' })
        setCaptureStatus('stopped')
        return
      }

      const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true })
      if (activeTab.id === undefined || !activeTab.url?.startsWith('https://meet.google.com/')) {
        throw new Error('Open this popup on an active Google Meet tab to start captions.')
      }

      // This API call must follow an extension action; this button provides that user gesture.
      const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: activeTab.id })
      const response = await chrome.runtime.sendMessage({
        type: 'START_TAB_AUDIO_CAPTURE',
        payload: { streamId, tabId: activeTab.id },
      })
      if (response?.status !== 'capture_started') {
        throw new Error(response?.error ?? 'Could not start tab audio capture.')
      }
      setCaptureStatus('active')
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Tab audio capture failed.'
      setCaptureError(message)
      setCaptureStatus('error')
    }
  }

  const testAudioPlayback = async () => {
    setPlaybackStatus('playing')
    try {
      const response = await chrome.runtime.sendMessage({
        type: 'PLAY_TTS_AUDIO',
        payload: { audioBase64: createTestToneBase64() },
      })
      setPlaybackStatus(response?.status === 'playing' ? 'Test tone played' : 'Playback failed')
    } catch {
      setPlaybackStatus('Playback failed')
    }
  }

  return (
    <div className="w-80 bg-[#0f0f0f] text-[#e8e8e8] font-sans p-4 select-none">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-white/10 pb-3 mb-4">
        <div className="flex items-center gap-2">
          <span className="text-lg font-semibold text-[#64B5F6]">TruVision</span>
          <span className="text-xs text-[#888] uppercase tracking-widest">v0.1</span>
        </div>
        <div className="flex items-center gap-2">
          <span
            className="w-2 h-2 rounded-full inline-block transition-all"
            style={{ background: statusColors[wsStatus] ?? '#F44336' }}
          />
          <span className="text-xs text-[#888] capitalize">{wsStatus}</span>
        </div>
      </header>

      {/* Toggle Controls */}
      <div className="flex flex-col gap-3">
        <ToggleRow
          label="Sign Recognition"
          description="Real-time ISL gesture detection"
          checked={prefs.sign_detection_enabled}
          onToggle={() => togglePref('sign_detection_enabled')}
          id="toggle-sign"
        />
        <ToggleRow
          label="Speech Synthesizer"
          description="TTS voice for recognized signs"
          checked={prefs.tts_enabled}
          onToggle={() => togglePref('tts_enabled')}
          id="toggle-tts"
        />
        <ToggleRow
          label="Live Captions"
          description="Transcribe participant speech"
          checked={prefs.captions_enabled}
          onToggle={() => togglePref('captions_enabled')}
          id="toggle-captions"
        />
      </div>

      <button
        type="button"
        onClick={toggleTabCapture}
        disabled={captureStatus === 'starting'}
        className="mt-4 w-full rounded-lg bg-[#64B5F6] px-3 py-2 text-xs font-semibold text-[#0f0f0f] hover:bg-[#90CAF9]"
      >
        {captureStatus === 'active'
          ? 'Stop tab audio capture'
          : captureStatus === 'starting'
            ? 'Starting live captions…'
            : 'Start live captions'}
      </button>
      <p className="mt-1 text-center text-[11px] text-[#888] capitalize">
        Audio capture: {captureStatus}
      </p>
      {captureError && (
        <p role="alert" className="mt-2 text-[11px] text-[#ff8a80]">
          {captureError}
        </p>
      )}

      <button
        type="button"
        onClick={() => void testAudioPlayback()}
        className="mt-2 w-full rounded-lg border border-white/15 px-3 py-2 text-xs font-medium text-[#e8e8e8] hover:bg-white/10"
      >
        Test audio playback
      </button>
      {playbackStatus && (
        <p role="status" className="mt-1 text-center text-[11px] text-[#888]">
          {playbackStatus}
        </p>
      )}

      {/* Notice */}
      <p className="mt-4 text-[11px] text-[#666] bg-white/5 rounded-lg p-2.5 border border-white/[0.06] leading-relaxed">
        <strong className="text-[#888]">Audio tip:</strong> Share your Chrome tab audio so other
        participants can hear synthesized speech.
      </p>
    </div>
  )
}

function createTestToneBase64() {
  const sampleRate = 16_000
  const sampleCount = sampleRate / 3
  const bytes = new Uint8Array(44 + sampleCount * 2)
  const view = new DataView(bytes.buffer)
  const writeChunk = (offset: number, value: string) => {
    for (let index = 0; index < value.length; index++) {
      view.setUint8(offset + index, value.charCodeAt(index))
    }
  }

  writeChunk(0, 'RIFF')
  view.setUint32(4, 36 + sampleCount * 2, true)
  writeChunk(8, 'WAVE')
  writeChunk(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeChunk(36, 'data')
  view.setUint32(40, sampleCount * 2, true)

  for (let index = 0; index < sampleCount; index++) {
    const fade = Math.min(1, index / 500, (sampleCount - index) / 500)
    const sample = Math.sin((2 * Math.PI * 440 * index) / sampleRate) * 0.2 * fade
    view.setInt16(44 + index * 2, sample * 0x7fff, true)
  }

  let binary = ''
  for (const byte of bytes) binary += String.fromCharCode(byte)
  return btoa(binary)
}

type ToggleRowProps = {
  label: string
  description: string
  checked: boolean
  onToggle: () => void
  id: string
}

function ToggleRow({ label, description, checked, onToggle, id }: ToggleRowProps) {
  return (
    <div className="flex items-center justify-between gap-3">
      <label htmlFor={id} className="flex flex-col cursor-pointer">
        <span className="text-sm font-medium text-[#e8e8e8]">{label}</span>
        <span className="text-[11px] text-[#666]">{description}</span>
      </label>
      <button
        id={id}
        role="switch"
        aria-checked={checked}
        onClick={onToggle}
        className={`relative w-10 h-5 rounded-full transition-colors duration-200 flex-shrink-0 ${
          checked ? 'bg-[#64B5F6]' : 'bg-white/20'
        }`}
      >
        <span
          className={`absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-white shadow transition-transform duration-200 ${
            checked ? 'translate-x-5' : 'translate-x-0'
          }`}
        />
      </button>
    </div>
  )
}
