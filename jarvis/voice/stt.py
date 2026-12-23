"""Pluggable offline Speech-to-Text backends with Indian-English (en-IN) support."""

from __future__ import annotations

import json
import os
import tempfile
import wave
from pathlib import Path
from typing import Optional

INDIAN_ENGLISH_PROMPT = (
    "Indian English voice command for personal assistant JARVIS. "
    "Common phrases: open chrome, do one thing, kindly remind me, check my schedule, "
    "rupees, lakh, crore, whatsapp, gmail, downloads folder, run tests, search internet."
)


class STTBackend:
    name: str = "none"

    @property
    def available(self) -> bool:
        return False

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        return ""


class VoskSTT(STTBackend):
    name = "vosk"

    def __init__(self, model_path: str) -> None:
        self._model = None
        self.model_path = Path(model_path)
        try:
            if self.model_path.exists():
                import vosk  # type: ignore
                vosk.SetLogLevel(-1)
                self._model = vosk.Model(str(self.model_path))
                if "en-in" in str(self.model_path).lower():
                    self.name = "vosk-en-in"
        except Exception:
            self._model = None

    @property
    def available(self) -> bool:
        return self._model is not None

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if self._model is None or not pcm_bytes:
            return ""
        import vosk  # type: ignore
        rec = vosk.KaldiRecognizer(self._model, sample_rate)
        rec.AcceptWaveform(pcm_bytes)
        res = json.loads(rec.FinalResult())
        return str(res.get("text", "")).strip()


class FasterWhisperSTT(STTBackend):
    name = "faster_whisper"

    def __init__(self, model_size: str = "base", language_hint: str = "en-IN") -> None:
        self._model = None
        self.language_hint = language_hint
        try:
            from faster_whisper import WhisperModel  # type: ignore
            self._model = WhisperModel(model_size, device="cpu", compute_type="int8")
        except Exception:
            self._model = None

    @property
    def available(self) -> bool:
        return self._model is not None

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if self._model is None or not pcm_bytes:
            return ""
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)
            prompt = INDIAN_ENGLISH_PROMPT if "in" in self.language_hint.lower() else None
            segments, _ = self._model.transcribe(
                tmp_path,
                language="en",
                initial_prompt=prompt,
                vad_filter=True,
            )
            return " ".join(s.text.strip() for s in segments).strip()
        except Exception:
            return ""
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass


def create_stt_backend(
    backend: str = "auto",
    vosk_model_path: str = "",
    whisper_model_size: str = "base",
    language_hint: str = "en-IN",
) -> STTBackend:
    choice = backend.lower().strip()
    if choice == "none":
        return STTBackend()
    if choice in ("vosk", "auto"):
        v = VoskSTT(vosk_model_path)
        if v.available:
            return v
        if choice == "vosk":
            return STTBackend()
    if choice in ("faster_whisper", "auto"):
        fw = FasterWhisperSTT(whisper_model_size, language_hint=language_hint)
        if fw.available:
            return fw
    return STTBackend()
