"""Short-term conversation context and persistent user voice macros."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class ConversationTurn:
    role: str  # "user" | "assistant" | "system"
    text: str
    intent: str = ""
    timestamp: float = field(default_factory=time.time)


class AssistantMemory:
    """Tracks recent session context plus persistent taught phrases/macros."""

    def __init__(self, path: Path, max_turns: int = 40) -> None:
        self.path = path
        self.max_turns = max_turns
        self.turns: List[ConversationTurn] = []
        self.last_file: Optional[str] = None
        self.last_url: Optional[str] = None
        self.last_app: Optional[str] = None
        self.last_query: Optional[str] = None
        self.macros: Dict[str, str] = {}
        self.load()

    def add_turn(self, role: str, text: str, intent: str = "") -> None:
        self.turns.append(ConversationTurn(role=role, text=text, intent=intent))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]

    def set_macro(self, phrase: str, target_command: str) -> None:
        key = phrase.strip().lower()
        if key:
            self.macros[key] = target_command.strip()
            self.save()

    def get_macro(self, phrase: str) -> Optional[str]:
        return self.macros.get(phrase.strip().lower())

    def remove_macro(self, phrase: str) -> bool:
        key = phrase.strip().lower()
        if key in self.macros:
            del self.macros[key]
            self.save()
            return True
        return False

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.macros = {str(k).lower(): str(v) for k, v in data.get("macros", {}).items()}
            self.last_file = data.get("last_file")
            self.last_url = data.get("last_url")
            self.last_app = data.get("last_app")
        except Exception:
            self.macros = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "macros": self.macros,
            "last_file": self.last_file,
            "last_url": self.last_url,
            "last_app": self.last_app,
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
