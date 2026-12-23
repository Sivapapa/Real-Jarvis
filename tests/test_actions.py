"""Tests for action execution (file ops, safe math, notes, shell abort, dry-run)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.actions import ActionContext, build_default_registry
from jarvis.actions.utility_actions import safe_eval_math
from jarvis.brain.memory import AssistantMemory
from jarvis.config import AssistantConfig
from jarvis.safety.kill_switch import AbortToken


class TestActions(unittest.TestCase):
    def _make_ctx(self, tmp: str, dry_run: bool = False) -> ActionContext:
        cfg = AssistantConfig(
            workspace_root=Path(tmp),
            notes_path=Path(tmp) / "notes.json",
            memory_path=Path(tmp) / "memory.json",
            audit_log_path=Path(tmp) / "audit.jsonl",
            dry_run=dry_run,
        )
        return ActionContext(config=cfg, memory=AssistantMemory(cfg.memory_path), abort_token=AbortToken())

    def test_safe_eval_math_blocks_code_execution(self) -> None:
        self.assertEqual(safe_eval_math("25 * 4"), 100.0)
        self.assertEqual(safe_eval_math("sqrt(144)"), 12.0)
        with self.assertRaises(ValueError):
            safe_eval_math("__import__('os').system('echo hacked')")

    def test_file_lifecycle_and_notes(self) -> None:
        reg = build_default_registry()
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._make_ctx(tmp)
            c = reg.execute("create_file", {"path": "demo.txt", "content": "hello jarvis"}, ctx)
            self.assertTrue(c.ok)
            r = reg.execute("read_file", {"use_last": True}, ctx)
            self.assertTrue(r.ok)
            self.assertIn("hello jarvis", r.message)
            lst = reg.execute("list_files", {"folder": "."}, ctx)
            self.assertIn("demo.txt", lst.message)
            fnd = reg.execute("find_files", {"pattern": "demo"}, ctx)
            self.assertEqual(len(fnd.data["matches"]), 1)
            dl = reg.execute("delete_file", {"path": "demo.txt"}, ctx)
            self.assertTrue(dl.ok)
            self.assertFalse((Path(tmp) / "demo.txt").exists())

            n1 = reg.execute("manage_notes", {"mode": "add", "text": "ship v1"}, ctx)
            self.assertTrue(n1.ok)
            nl = reg.execute("manage_notes", {"mode": "list"}, ctx)
            self.assertIn("ship v1", nl.message)

    def test_abort_token_stops_action(self) -> None:
        reg = build_default_registry()
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._make_ctx(tmp)
            ctx.abort_token.trigger("double esc")
            res = reg.execute("calculate", {"expression": "2+2"}, ctx)
            self.assertFalse(res.ok)
            self.assertTrue(res.data.get("aborted"))


if __name__ == "__main__":
    unittest.main()
