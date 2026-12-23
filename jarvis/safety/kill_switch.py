"""Thread-safe AbortToken, Double-Esc emergency stop detector, and optional global hotkeys."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional


class ActionAborted(Exception):
    """Raised inside long-running actions when the emergency stop triggers."""


class AbortToken:
    """Cooperative cancellation token checked by actions, voice, and TTS."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason = ""
        self._lock = threading.Lock()

    def trigger(self, reason: str = "Emergency stop triggered (Esc Esc)") -> None:
        with self._lock:
            self._reason = reason
            self._event.set()

    def reset(self) -> None:
        with self._lock:
            self._reason = ""
            self._event.clear()

    @property
    def is_triggered(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def check(self) -> None:
        if self._event.is_set():
            raise ActionAborted(self.reason or "Action aborted")

    def wait(self, timeout: float) -> bool:
        """Sleep up to `timeout` seconds, returning True immediately if aborted."""
        return self._event.wait(timeout=timeout)


class DoubleEscDetector:
    """Detects two Escape presses within `window_sec`, ignoring key-repeat jitter."""

    def __init__(
        self,
        window_sec: float = 0.85,
        debounce_sec: float = 0.04,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_sec = window_sec
        self.debounce_sec = debounce_sec
        self._clock = clock
        self._last_esc_time: Optional[float] = None
        self._lock = threading.Lock()

    def record_escape(self) -> bool:
        """Call on each Escape key press. Returns True on a confirmed double-Esc."""
        now = self._clock()
        with self._lock:
            if self._last_esc_time is None:
                self._last_esc_time = now
                return False
            elapsed = now - self._last_esc_time
            if elapsed < self.debounce_sec:
                # Ignore accidental OS key-repeat / contact bounce
                return False
            if elapsed <= self.window_sec:
                self._last_esc_time = None
                return True
            # First press of a new pair
            self._last_esc_time = now
            return False

    def reset(self) -> None:
        with self._lock:
            self._last_esc_time = None


class GlobalHotkeyListener:
    """Optional pynput global hotkey watcher for double-Esc, Ctrl+Space, Ctrl+D.

    Degrades silently when `pynput` isn't installed or no display server exists.
    """

    def __init__(
        self,
        on_kill: Callable[[], None],
        on_summon: Optional[Callable[[], None]] = None,
        on_toggle_input: Optional[Callable[[], None]] = None,
        window_sec: float = 0.85,
    ) -> None:
        self.detector = DoubleEscDetector(window_sec=window_sec)
        self.on_kill = on_kill
        self.on_summon = on_summon
        self.on_toggle_input = on_toggle_input
        self._esc_listener = None
        self._hotkeys = None
        self.active = False

    def start(self) -> bool:
        try:
            from pynput import keyboard  # type: ignore
        except Exception:
            return False

        try:
            def _on_press(key):
                if key == keyboard.Key.esc:
                    if self.detector.record_escape():
                        self.on_kill()

            self._esc_listener = keyboard.Listener(on_press=_on_press)
            self._esc_listener.daemon = True
            self._esc_listener.start()

            mapping = {}
            if self.on_summon is not None:
                mapping["<ctrl>+<space>"] = self.on_summon
            if self.on_toggle_input is not None:
                mapping["<ctrl>+d"] = self.on_toggle_input

            if mapping:
                self._hotkeys = keyboard.GlobalHotKeys(mapping)
                self._hotkeys.daemon = True
                self._hotkeys.start()

            self.active = True
            return True
        except Exception:
            self.stop()
            return False

    def stop(self) -> None:
        self.active = False
        if self._esc_listener is not None:
            try:
                self._esc_listener.stop()
            except Exception:
                pass
            self._esc_listener = None
        if self._hotkeys is not None:
            try:
                self._hotkeys.stop()
            except Exception:
                pass
            self._hotkeys = None
