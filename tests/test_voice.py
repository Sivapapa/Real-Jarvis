"""Tests for pure-Python Voice Activity Detector (VAD) and STT fallback."""

from __future__ import annotations

import math
import struct
import unittest

from jarvis.voice.stt import create_stt_backend
from jarvis.voice.vad import VoiceActivityDetector, compute_rms_and_zcr


def _make_sine_pcm(freq: float, amplitude: float, duration_ms: int, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    samples = [
        int(max(-32767, min(32767, amplitude * 32767 * math.sin(2.0 * math.pi * freq * i / sample_rate))))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


def _make_silence_pcm(duration_ms: int, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    return b"\x00\x00" * n


class TestVoice(unittest.TestCase):
    def test_vad_segments_speech_utterance(self) -> None:
        vad = VoiceActivityDetector(
            sample_rate=16000,
            chunk_ms=30,
            energy_threshold=0.02,
            silence_ms=150,
            min_speech_ms=90,
        )
        silence = _make_silence_pcm(30)
        tone = _make_sine_pcm(440.0, 0.25, 30)  # realistic voice-band energy & ZCR

        # Ambient silence produces no speech
        for _ in range(5):
            ev = vad.process_chunk(silence)
            self.assertFalse(ev.is_speech)
            self.assertIsNone(ev.utterance_pcm)

        # Speech bursts trigger speech state
        for _ in range(6):
            ev = vad.process_chunk(tone)
            self.assertTrue(ev.is_speech)

        # Trailing silence closes utterance
        utterance = None
        for _ in range(8):
            ev = vad.process_chunk(silence)
            if ev.utterance_pcm is not None:
                utterance = ev.utterance_pcm
                break
        self.assertIsNotNone(utterance)
        assert utterance is not None
        self.assertGreater(len(utterance), len(tone) * 4)

    def test_rms_and_zcr_values(self) -> None:
        rms_sil, zcr_sil = compute_rms_and_zcr(_make_silence_pcm(30))
        self.assertEqual(rms_sil, 0.0)
        self.assertEqual(zcr_sil, 0.0)
        rms_hi, zcr_hi = compute_rms_and_zcr(_make_sine_pcm(300.0, 0.5, 30))
        self.assertGreater(rms_hi, 0.3)
        self.assertGreater(zcr_hi, 0.01)

    def test_stt_none_fallback(self) -> None:
        stt = create_stt_backend("none")
        self.assertFalse(stt.available)
        self.assertEqual(stt.transcribe_pcm(b"\x00\x00"), "")


if __name__ == "__main__":
    unittest.main()
