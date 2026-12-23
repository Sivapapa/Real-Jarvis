"""Real-time background microphone loop: VAD -> Owner Voice Lock -> offline STT -> JARVIS."""

from __future__ import annotations

import threading
from typing import Callable, Optional

from ..config import AssistantConfig
from .speaker_id import OwnerVoiceLock, SpeakerVerification
from .stt import STTBackend, create_stt_backend
from .vad import VoiceActivityDetector


class VoicePipeline:
    """Streams mic PCM, enforces owner-only speaker verification BEFORE STT, and emits transcripts."""

    def __init__(
        self,
        config: AssistantConfig,
        on_transcript: Callable[[str, SpeakerVerification], None],
        voice_lock: Optional[OwnerVoiceLock] = None,
        on_voice_rejected: Callable[[SpeakerVerification], None] = lambda v: None,
        on_level: Callable[[float, bool], None] = lambda rms, speaking: None,
        on_status: Callable[[str], None] = lambda msg: None,
        stt_backend: Optional[STTBackend] = None,
    ) -> None:
        self.config = config
        self.on_transcript = on_transcript
        self.voice_lock = voice_lock
        self.on_voice_rejected = on_voice_rejected
        self.on_level = on_level
        self.on_status = on_status
        self.stt = stt_backend or create_stt_backend(
            config.stt_backend,
            config.vosk_model_path,
            config.whisper_model_size,
            config.stt_language_hint,
        )
        self.vad = VoiceActivityDetector(
            sample_rate=config.sample_rate,
            chunk_ms=config.chunk_ms,
            energy_threshold=config.vad_threshold,
            silence_ms=config.vad_silence_ms,
            max_utterance_sec=config.max_utterance_sec,
        )
        self._stop_event = threading.Event()
        self._muted = False
        self._stream = None
        self.running = False

    @property
    def muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.vad.reset()
            self.on_level(0.0, False)

    @property
    def stt_name(self) -> str:
        return self.stt.name if self.stt.available else "none"

    def process_utterance_pcm(self, pcm_bytes: bytes, sample_rate: Optional[int] = None) -> Optional[str]:
        """Verify speaker identity first; transcribe and dispatch only if owner matches."""
        sr = sample_rate or self.config.sample_rate
        if self.voice_lock is not None:
            verdict = self.voice_lock.verify_pcm(pcm_bytes, sample_rate=sr)
            if not verdict.allowed:
                self.on_voice_rejected(verdict)
                return None
        else:
            verdict = SpeakerVerification(
                allowed=True,
                similarity=1.0,
                threshold=0.0,
                reason="Voice lock not attached.",
                owner_name=self.config.owner_name,
                is_enrolled=False,
            )

        text = self.stt.transcribe_pcm(pcm_bytes, sr)
        if text:
            self.on_transcript(text, verdict)
            return text
        return None

    def record_clip(self, duration_sec: float = 3.0) -> Optional[bytes]:
        """Record a short mono 16-bit PCM clip for owner voice enrollment."""
        try:
            import sounddevice as sd  # type: ignore
        except Exception:
            self.on_status("Install `sounddevice` to record voice enrollment clips from your mic.")
            return None
        frames = int(self.config.sample_rate * duration_sec)
        data = sd.rec(frames, samplerate=self.config.sample_rate, channels=1, dtype="int16")
        sd.wait()
        return data.tobytes()

    def start(self) -> bool:
        if self.running:
            return True
        if not self.stt.available:
            self.on_status(
                "No offline STT model loaded yet — install Vosk Indian-English (vosk-model-en-in) or faster-whisper."
            )
            return False
        try:
            import sounddevice as sd  # type: ignore
        except Exception:
            self.on_status("Install `sounddevice` for live microphone capture.")
            return False

        self._stop_event.clear()
        blocksize = int(self.config.sample_rate * self.config.chunk_ms / 1000)

        def _callback(indata, frames, time_info, status):
            if self._stop_event.is_set() or self._muted:
                return
            pcm = bytes(indata)
            ev = self.vad.process_chunk(pcm)
            self.on_level(ev.rms, ev.is_speech)
            if ev.utterance_pcm is not None:
                threading.Thread(
                    target=self.process_utterance_pcm,
                    args=(ev.utterance_pcm, self.config.sample_rate),
                    daemon=True,
                ).start()

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.config.sample_rate,
                blocksize=blocksize,
                dtype="int16",
                channels=1,
                callback=_callback,
            )
            self._stream.start()
            self.running = True
            lock_note = (
                f"owner lock ON ({self.voice_lock.owner_name})"
                if (self.voice_lock and self.voice_lock.enabled and self.voice_lock.is_enrolled)
                else "enroll voice to lock"
            )
            self.on_status(f"Live voice ready ({self.stt.name}, {lock_note}).")
            return True
        except Exception as exc:
            self.on_status(f"Microphone unavailable: {exc}")
            self._stream = None
            return False

    def stop(self) -> None:
        self._stop_event.set()
        self.running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.vad.reset()
        self.on_level(0.0, False)
