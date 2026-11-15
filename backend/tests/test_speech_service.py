import numpy as np

from app.services.speech_service import SpeechService


def test_energy_gate_skips_silence_and_accepts_speech_level_pcm() -> None:
    silence = np.zeros(16_000, dtype=np.int16).tobytes()
    tone = np.full(16_000, 1_500, dtype=np.int16).tobytes()

    assert SpeechService.has_voice_activity(silence) is False
    assert SpeechService.has_voice_activity(tone) is True


def test_energy_gate_handles_short_or_odd_sized_chunks() -> None:
    assert SpeechService.has_voice_activity(b"") is False
    assert SpeechService.has_voice_activity(b"\xff\x7f\x00") is True
