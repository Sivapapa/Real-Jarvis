"""SQLite-backed long-term memory, semantic recall, tasks, goals, and schedules.

100% local & offline — zero cloud databases or external embedding APIs.
Uses pure-Python TF-IDF cosine similarity for semantic recall over saved
facts, preferences, important dates, and past conversation turns.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "my", "me", "i", "you", "it", "this", "that", "what", "when",
    "who", "where", "do", "does", "did", "please", "jarvis", "about", "remember",
}


def _tokens(text: str) -> List[str]:
    words = _WORD_RE.findall(text.lower())
    return [w for w in words if w not in _STOP] or words


def _tfidf_sim(query: str, docs: List[str]) -> List[float]:
    if not docs:
        return []
    q_toks = _tokens(query)
    if not q_toks:
        return [0.0] * len(docs)
    d_toks = [_tokens(d) for d in docs]
    n_docs = len(docs) + 1
    df: Counter[str] = Counter()
    for toks in d_toks:
        df.update(set(toks))
    df.update(set(q_toks))

    def _vec(toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        v: Dict[str, float] = {}
        norm_sq = 0.0
        for w, c in tf.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[w])) + 1.0
            val = (1.0 + math.log(c)) * idf
            v[w] = val
            norm_sq += val * val
        norm = math.sqrt(norm_sq) or 1.0
        return {w: val / norm for w, val in v.items()}

    qv = _vec(q_toks)
    scores: List[float] = []
    for toks in d_toks:
        dv = _vec(toks)
        scores.append(sum(qv[w] * dv.get(w, 0.0) for w in qv))
    return scores


@dataclass
class MemoryItem:
    id: int
    content: str
    category: str
    importance: int
    created_at: float
    score: float = 0.0


class LongTermMemoryDB:
    """Thread-safe local SQLite personal database for JARVIS."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    category TEXT DEFAULT 'fact',
                    importance INTEGER DEFAULT 3,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    intent TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    project TEXT DEFAULT 'general',
                    priority TEXT DEFAULT 'normal',
                    status TEXT DEFAULT 'open',
                    due_date TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS goals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    progress INTEGER DEFAULT 0,
                    target_date TEXT DEFAULT '',
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS schedule (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    when_text TEXT NOT NULL,
                    kind TEXT DEFAULT 'event',
                    created_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Long-term memories ---
    def remember(self, content: str, category: str = "fact", importance: int = 3) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memories (content, category, importance, created_at) VALUES (?, ?, ?, ?)",
                (content.strip(), category, max(1, min(5, importance)), now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def recall(self, query: str, limit: int = 5, min_score: float = 0.08) -> List[MemoryItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, content, category, importance, created_at FROM memories ORDER BY created_at DESC LIMIT 500"
            ).fetchall()
        if not rows:
            return []
        if not query.strip():
            return [
                MemoryItem(r["id"], r["content"], r["category"], r["importance"], r["created_at"], 1.0)
                for r in rows[:limit]
            ]
        docs = [r["content"] for r in rows]
        sims = _tfidf_sim(query, docs)
        items: List[MemoryItem] = []
        for r, sim in zip(rows, sims):
            boosted = sim + 0.02 * (r["importance"] - 3)
            if sim >= min_score:
                items.append(
                    MemoryItem(r["id"], r["content"], r["category"], r["importance"], r["created_at"], round(boosted, 4))
                )
        items.sort(key=lambda x: x.score, reverse=True)
        return items[:limit]

    # --- Conversation archive ---
    def log_turn(self, role: str, text: str, intent: str = "") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversations (role, text, intent, created_at) VALUES (?, ?, ?, ?)",
                (role, text, intent, time.time()),
            )
            self._conn.commit()

    def recent_turns(self, limit: int = 12) -> List[Dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, text, intent, created_at FROM conversations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    # --- Tasks & Projects ---
    def add_task(self, title: str, project: str = "general", priority: str = "normal", due_date: str = "") -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO tasks (title, project, priority, status, due_date, created_at) VALUES (?, ?, ?, 'open', ?, ?)",
                (title.strip(), project, priority, due_date, time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_tasks(self, status: Optional[str] = "open") -> List[Dict]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC", (status,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def complete_task(self, query_or_id: str) -> bool:
        with self._lock:
            if query_or_id.strip().isdigit():
                cur = self._conn.execute(
                    "UPDATE tasks SET status = 'done' WHERE id = ?", (int(query_or_id.strip()),)
                )
            else:
                cur = self._conn.execute(
                    "UPDATE tasks SET status = 'done' WHERE lower(title) LIKE ? AND status = 'open'",
                    (f"%{query_or_id.strip().lower()}%",),
                )
            self._conn.commit()
            return cur.rowcount > 0

    # --- Goals ---
    def upsert_goal(self, title: str, progress: int = 0, target_date: str = "") -> int:
        progress = max(0, min(100, progress))
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM goals WHERE lower(title) = ?", (title.strip().lower(),)
            ).fetchone()
            if row:
                self._conn.execute(
                    "UPDATE goals SET progress = ?, target_date = COALESCE(NULLIF(?, ''), target_date), updated_at = ? WHERE id = ?",
                    (progress, target_date, now, row["id"]),
                )
                self._conn.commit()
                return int(row["id"])
            cur = self._conn.execute(
                "INSERT INTO goals (title, progress, target_date, updated_at) VALUES (?, ?, ?, ?)",
                (title.strip(), progress, target_date, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_goals(self) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM goals ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    # --- Schedule & Important Dates ---
    def add_event(self, title: str, when_text: str, kind: str = "event") -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO schedule (title, when_text, kind, created_at) VALUES (?, ?, ?, ?)",
                (title.strip(), when_text.strip(), kind, time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_events(self, limit: int = 20) -> List[Dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM schedule ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def summary_stats(self) -> Tuple[int, int, int, int]:
        with self._lock:
            m = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            t = self._conn.execute("SELECT COUNT(*) FROM tasks WHERE status='open'").fetchone()[0]
            g = self._conn.execute("SELECT COUNT(*) FROM goals").fetchone()[0]
            e = self._conn.execute("SELECT COUNT(*) FROM schedule").fetchone()[0]
        return int(m), int(t), int(g), int(e)
