"""Pure-Python Voice Activity Detector (VAD) using RMS energy + zero-crossing rate.

Segments continuous 16-bit PCM microphone frames into utterances without
needing C extensions or cloud audio APIs.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import List, Optional


def compute_rms_and_zcr(pcm_bytes: bytes) -> tuple[float, float]:
    """Compute normalized RMS amplitude [0..1] and zero-crossing rate [0..1]."""
    n_samples = len(pcm_bytes) // 2
    if n_samples == 0:
        return 0.0, 0.0
    samples = struct.unpack(f"<{n_samples}h", pcm_bytes[: n_samples * 2])
    sum_sq = 0.0
    crossings = 0
    prev = samples[0]
    for s in samples:
        norm = s / 32768.0
        sum_sq += norm * norm
        if (s >= 0 > prev) or (s < 0 <= prev):
            crossings += 1
        prev = s
    rms = math.sqrt(sum_sq / n_samples)
    zcr = crossings / max(n_samples - 1, 1)
    return rms, zcr


@dataclass
class VADEvent:
    rms: float
    is_speech: bool
    utterance_pcm: Optional[bytes] = None  # Non-None when a full utterance ends


class VoiceActivityDetector:
    """Adaptive energy+ZCR endpoint detector with hangover and max duration cap."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_ms: int = 30,
        energy_threshold: float = 0.018,
        silence_ms: int = 750,
        min_speech_ms: int = 180,
        max_utterance_sec: float = 15.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.energy_threshold = energy_threshold
        self.noise_floor = energy_threshold * 0.35
        self.silence_chunks = max(1, silence_ms // chunk_ms)
        self.min_speech_chunks = max(1, min_speech_ms // chunk_ms)
        self.max_chunks = max(1, int((max_utterance_sec * 1000) // chunk_ms))

        self._in_speech = False
        self._buffer: List[bytes] = []
        self._pre_roll: List[bytes] = []
        self._speech_count = 0
        self._trailing_silence = 0

    def reset(self) -> None:
        self._in_speech = False
        self._buffer.clear()
        self._pre_roll.clear()
        self._speech_count = 0
        self._trailing_silence = 0

    def process_chunk(self, pcm_bytes: bytes) -> VADEvent:
        rms, zcr = compute_rms_and_zcr(pcm_bytes)

        # Adaptive threshold sits above background noise floor
        dyn_threshold = max(self.energy_threshold, self.noise_floor * 2.4)
        # Human speech typically has ZCR between 0.01 and 0.45 (rejects DC hum / pure clicks)
        is_speech = rms >= dyn_threshold and (0.005 <= zcr <= 0.55)

        if not self._in_speech:
            if not is_speech:
                # Slowly track room noise floor
                self.noise_floor = 0.96 * self.noise_floor + 0.04 * rms
                self._pre_roll.append(pcm_bytes)
                if len(self._pre_roll) > 6:
                    self._pre_roll.pop(0)
                return VADEvent(rms=rms, is_speech=False)

            self._in_speech = True
            self._buffer = list(self._pre_roll) + [pcm_bytes]
            self._pre_roll.clear()
            self._speech_count = 1
            self._trailing_silence = 0
            return VADEvent(rms=rms, is_speech=True)

        # Already inside an utterance
        self._buffer.append(pcm_bytes)
        if is_speech:
            self._speech_count += 1
            self._trailing_silence = 0
        else:
            self._trailing_silence += 1

        ended = self._trailing_silence >= self.silence_chunks or len(self._buffer) >= self.max_chunks
        if ended:
            utterance = b"".join(self._buffer) if self._speech_count >= self.min_speech_chunks else None
            self.reset()
            return VADEvent(rms=rms, is_speech=False, utterance_pcm=utterance)

        return VADEvent(rms=rms, is_speech=is_speech)
