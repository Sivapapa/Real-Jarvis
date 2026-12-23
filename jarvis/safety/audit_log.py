"""Append-only local JSONL audit log for complete transparency over assistant actions."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List


class AuditLog:
    """Thread-safe local JSONL logger for every command, decision, and outcome."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        *,
        raw_text: str,
        intent: str,
        confidence: float,
        entities: Dict[str, Any],
        risk: str,
        status: str,
        message: str,
        source: str = "neural",
    ) -> Dict[str, Any]:
        entry = {
            "ts": round(time.time(), 3),
            "iso": time.strftime("%Y-%m-%d %H:%M:%S"),
            "raw_text": raw_text,
            "intent": intent,
            "confidence": round(confidence, 4),
            "source": source,
            "entities": entities,
            "risk": risk,
            "status": status,
            "message": message,
        }
        line = json.dumps(entry, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return entry

    def read_recent(self, limit: int = 25) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        out: List[Dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
        return list(reversed(out))
