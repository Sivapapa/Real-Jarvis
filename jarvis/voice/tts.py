"""Cross-platform local Text-to-Speech with pluggable TTSProvider for a future custom voice."""

from __future__ import annotations

import shutil
import subprocess
import threading
from typing import Optional

from ..config import SYSTEM_OS


class TTSProvider:
    """Extension interface for dropping in a custom locally trained voice model later."""
    name: str = "base"

    def synthesize_and_play(self, text: str) -> Optional[subprocess.Popen]:
        return None


class LocalTTS:
    """Speaks responses locally via custom provider, macOS `say`, Windows SAPI, pyttsx3, or `espeak`."""

    def __init__(self, enabled: bool = True, provider: Optional[TTSProvider] = None) -> None:
        self.enabled = enabled
        self.provider = provider
        self._lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def set_provider(self, provider: TTSProvider) -> None:
        self.provider = provider

    def stop(self) -> None:
        with self._lock:
            proc = self._active_proc
            self._active_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        self._speaking = False

    def speak(self, text: str) -> None:
        if not self.enabled or not text.strip():
            return
        clean = text.strip()
        if len(clean) > 280:
            clean = clean[:277] + "..."
        self.stop()
        t = threading.Thread(target=self._speak_sync, args=(clean,), daemon=True)
        t.start()

    def _speak_sync(self, text: str) -> None:
        self._speaking = True
        try:
            if self.provider is not None:
                proc = self.provider.synthesize_and_play(text)
                if proc is not None:
                    with self._lock:
                        self._active_proc = proc
                    proc.wait()
                return

            if SYSTEM_OS == "darwin" and shutil.which("say"):
                proc = subprocess.Popen(["say", text])
                with self._lock:
                    self._active_proc = proc
                proc.wait()
                return

            if SYSTEM_OS == "windows":
                safe = text.replace("'", "''")
                ps = (
                    "Add-Type -AssemblyName System.Speech; "
                    f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{safe}')"
                )
                proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", ps])
                with self._lock:
                    self._active_proc = proc
                proc.wait()
                return

            try:
                import pyttsx3  # type: ignore
                engine = pyttsx3.init()
                engine.say(text)
                engine.runAndWait()
                return
            except Exception:
                pass

            if shutil.which("espeak"):
                proc = subprocess.Popen(["espeak", text], stderr=subprocess.DEVNULL)
                with self._lock:
                    self._active_proc = proc
                proc.wait()
        except Exception:
            pass
        finally:
            self._speaking = False
            with self._lock:
                self._active_proc = None
