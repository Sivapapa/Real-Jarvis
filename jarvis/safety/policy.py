"""Risk assessment policy for every JARVIS action before execution.

Levels:
    SAFE    - Executes immediately (still respects the double-Esc kill switch).
    CONFIRM - Pauses and shows an inline confirmation card (voice/UI yes or no).
    BLOCKED - Refused outright with no override (destructive/dangerous patterns).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict


class RiskLevel(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


@dataclass
class RiskAssessment:
    level: RiskLevel
    reason: str
    summary: str


_BLOCKED_SHELL_PATTERNS = [
    (re.compile(r"\brm\s+-[a-z]*r[a-z]*f?\s+(/|~|\*|\$HOME)(?:\s|$|/)", re.IGNORECASE), "Recursive delete on root or home directory is blocked."),
    (re.compile(r"\brm\s+-[a-z]*f[a-z]*r\s+(/|~|\*|\$HOME)(?:\s|$|/)", re.IGNORECASE), "Recursive forced delete on root or home directory is blocked."),
    (re.compile(r"\b(mkfs|fdisk|parted|wipefs|format\s+[a-z]:)", re.IGNORECASE), "Disk formatting or partitioning commands are blocked."),
    (re.compile(r"\bdd\s+.*\bof=/dev/", re.IGNORECASE), "Raw device writes with dd are blocked."),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;"), "Fork bomb pattern detected and blocked."),
    (re.compile(r"\b(curl|wget)\b.*\|\s*(sh|bash|zsh|python|powershell|iex)\b", re.IGNORECASE), "Piping remote scripts directly into a shell is blocked."),
    (re.compile(r"\bchmod\s+-R\s+777\s+/(?:\s|$)", re.IGNORECASE), "Recursive chmod 777 on root is blocked."),
    (re.compile(r"\brm\s+-[a-z]*r[a-z]*\s+-[a-z]*f[a-z]*\s+(/|~|\*|\$HOME)(?:\s|$|/)", re.IGNORECASE), "Recursive forced delete on root or home directory is blocked."),
    (re.compile(r"\b(Invoke-Expression|iex)\b.*\b(DownloadString|iwr)\b", re.IGNORECASE), "Remote PowerShell execution is blocked."),
    (re.compile(r"\breg\s+delete\s+HKLM", re.IGNORECASE), "Deleting Windows system registry keys is blocked."),
    (re.compile(r"(/etc/shadow|\.ssh/id_(?:rsa|ed25519|ecdsa)|/System/|C:\\Windows\\System32)", re.IGNORECASE), "Accessing protected OS credentials or system paths is blocked."),
]

_SENSITIVE_PATH_PATTERNS = [
    re.compile(r"(^|[\\/])\.ssh([\\/]|$)", re.IGNORECASE),
    re.compile(r"(^|[\\/])\.aws([\\/]|$)", re.IGNORECASE),
    re.compile(r"(^|[\\/])\.gnupg([\\/]|$)", re.IGNORECASE),
    re.compile(r"(^|[\\/])\.env(\.|$)", re.IGNORECASE),
    re.compile(r"^/etc/(shadow|passwd|sudoers)", re.IGNORECASE),
    re.compile(r"^/(System|usr|bin|sbin|boot|dev|proc)(/|$)"),
    re.compile(r"^C:\\Windows(\\|$)", re.IGNORECASE),
]

_DESTRUCTIVE_HOTKEYS = {
    "alt+f4",
    "ctrl+w",
    "cmd+q",
    "cmd+w",
    "ctrl+q",
    "ctrl+alt+del",
    "ctrl+alt+delete",
    "cmd+option+esc",
    "ctrl+shift+q",
}

_BLOCKED_URL_SCHEMES = ("javascript:", "data:", "vbscript:", "file:")


def _format_summary(intent: str, entities: Dict[str, Any]) -> str:
    if intent == "run_shell":
        return f"Run shell command: `{entities.get('command', '')}`"
    if intent == "delete_file":
        return f"Delete file: `{entities.get('path', '')}`"
    if intent == "power_control":
        return f"Power action: {entities.get('mode', 'lock')}"
    if intent == "press_hotkey":
        return f"Press hotkey: `{entities.get('hotkey', '')}`"
    if intent == "open_url":
        return f"Open URL: {entities.get('url', '')}"
    if intent == "create_file":
        return f"Create/write file: `{entities.get('path', '')}`"
    if intent == "type_text":
        preview = str(entities.get("text", ""))
        if len(preview) > 60:
            preview = preview[:57] + "..."
        return f"Type text: \"{preview}\""
    return f"Execute {intent} ({entities})"


class SafetyPolicy:
    """Evaluates risk level of every parsed command prior to execution."""

    def __init__(self, require_confirmation: bool = True) -> None:
        self.require_confirmation = require_confirmation

    def _is_sensitive_path(self, raw_path: str) -> bool:
        if not raw_path:
            return False
        for pat in _SENSITIVE_PATH_PATTERNS:
            if pat.search(raw_path):
                return True
        try:
            resolved = str(Path(raw_path).expanduser().resolve())
        except Exception:
            resolved = raw_path
        for pat in _SENSITIVE_PATH_PATTERNS:
            if pat.search(resolved):
                return True
        return False

    def evaluate(self, intent: str, entities: Dict[str, Any]) -> RiskAssessment:
        summary = _format_summary(intent, entities)

        if intent == "run_shell":
            cmd = str(entities.get("command", "")).strip()
            if not cmd:
                return RiskAssessment(RiskLevel.SAFE, "No command provided.", summary)
            for pat, reason in _BLOCKED_SHELL_PATTERNS:
                if pat.search(cmd):
                    return RiskAssessment(RiskLevel.BLOCKED, reason, summary)
            return RiskAssessment(
                RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                "Running terminal commands can modify files or system state.",
                summary,
            )

        if intent == "delete_file":
            target = str(entities.get("path", "")).strip()
            if target in ("/", "~", ".", "..", "*"):
                return RiskAssessment(RiskLevel.BLOCKED, "Refusing to delete a root, home, or wildcard path.", summary)
            if self._is_sensitive_path(target):
                return RiskAssessment(RiskLevel.BLOCKED, "Deleting protected system or credential paths is blocked.", summary)
            return RiskAssessment(
                RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                "Deleting files cannot be undone automatically.",
                summary,
            )

        if intent in ("create_file", "read_file"):
            target = str(entities.get("path", "")).strip()
            if target and self._is_sensitive_path(target):
                return RiskAssessment(RiskLevel.BLOCKED, "Accessing protected system or credential files is blocked.", summary)
            return RiskAssessment(RiskLevel.SAFE, "Standard file operation within user space.", summary)

        if intent == "power_control":
            mode = str(entities.get("mode", "lock")).lower()
            reason = (
                "Shutting down, restarting, or signing out will close running apps and unsaved work."
                if mode in ("shutdown", "restart", "logout")
                else f"This will {mode} your computer."
            )
            return RiskAssessment(
                RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                reason,
                summary,
            )

        if intent in ("open_url", "summarize_url", "download_file", "browser_task"):
            url = str(entities.get("url", "")).strip().lower()
            if url and url.startswith(_BLOCKED_URL_SCHEMES):
                return RiskAssessment(RiskLevel.BLOCKED, "Unsupported or unsafe URL scheme blocked.", summary)
            if intent == "download_file":
                return RiskAssessment(
                    RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                    f"Downloading a file from {url or 'remote URL'} writes external data to disk.",
                    summary,
                )
            return RiskAssessment(RiskLevel.SAFE, "Standard web/URL operation.", summary)

        if intent == "run_tests":
            return RiskAssessment(
                RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                "Running build/test suites executes project code locally.",
                summary,
            )

        if intent == "organize_downloads":
            return RiskAssessment(
                RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                "Organizing Downloads moves files into category subfolders.",
                summary,
            )

        if intent == "press_hotkey":
            combo = str(entities.get("hotkey", "")).strip().lower().replace(" ", "")
            if combo in _DESTRUCTIVE_HOTKEYS:
                return RiskAssessment(
                    RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                    f"Shortcut `{combo}` may close active windows or discard unsaved work.",
                    summary,
                )
            return RiskAssessment(RiskLevel.SAFE, "Standard keyboard shortcut.", summary)

        if intent == "type_text":
            txt = str(entities.get("text", ""))
            if len(txt) > 300:
                return RiskAssessment(
                    RiskLevel.CONFIRM if self.require_confirmation else RiskLevel.SAFE,
                    f"Typing a long block of text ({len(txt)} characters) into the active window.",
                    summary,
                )
            return RiskAssessment(RiskLevel.SAFE, "Typing dictated text.", summary)

        return RiskAssessment(RiskLevel.SAFE, "Low-risk local action.", summary)
