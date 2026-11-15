# Try loading faster-whisper gracefully
try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None


class SpeechService:
    def __init__(self):
        self.model: object | None = None
        self.model_size = "base"
        self.load_model()

    def load_model(self):
        if WhisperModel is None:
            print("faster-whisper not installed. Running in speech recognition mock mode.")
            return

        try:
            # Load whisper model in CPU mode, int8 compute type for speed
            self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            print(f"Loaded faster-whisper '{self.model_size}' model successfully.")
        except Exception as e:
            print(f"Failed to load faster-whisper model: {e}")

    @staticmethod
    def has_voice_activity(audio_data: bytes, rms_threshold: float = 0.01) -> bool:
        """Return whether 16-bit PCM contains enough energy to justify Whisper work."""
        if len(audio_data) < 2:
            return False
        import numpy as np

        usable_length = len(audio_data) - (len(audio_data) % 2)
        samples = np.frombuffer(audio_data[:usable_length], dtype=np.int16).astype(np.float32)
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(samples / 32768.0))))
        return rms >= rms_threshold

    async def transcribe_chunk(self, audio_data: bytes) -> str:
        """
        Transcribes incoming PCM raw audio bytes (expected 16kHz mono).
        Returns string transcription.
        """
        if not audio_data:
            return ""

        if self.model is None:
            # Mock return for testing websocket flow
            return "[Transcribing audio chunk...]"

        try:
            # Convert raw PCM bytes to numpy float32 normalized audio array
            import numpy as np

            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

            # Run transcription (run in executor for async compatibility)
            import asyncio

            loop = asyncio.get_event_loop()

            def run_whisper():
                segments, _info = self.model.transcribe(
                    audio_np,
                    beam_size=1,
                    vad_filter=True,
                )
                text = " ".join([segment.text for segment in segments])
                return text.strip()

            text = await loop.run_in_executor(None, run_whisper)
            return text
        except Exception as e:
            print(f"Speech transcription error: {e}")
            return ""
