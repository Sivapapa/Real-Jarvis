"""End-to-end orchestration tests for JARVISAssistant."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.config import AssistantConfig
from jarvis.core.assistant import JARVISAssistant, AssistantState
from jarvis.voice.tts import LocalTTS


class TestAssistantE2E(unittest.TestCase):
    def _make_assistant(self, tmp: str) -> JARVISAssistant:
        cfg = AssistantConfig(
            workspace_root=Path(tmp),
            memory_path=Path(tmp) / "memory.json",
            memory_db_path=Path(tmp) / "ltm.db",
            voiceprint_path=Path(tmp) / "vp.json",
            notes_path=Path(tmp) / "notes.json",
            audit_log_path=Path(tmp) / "audit.jsonl",
            user_intents_path=Path(tmp) / "user_intents.json",
            dry_run=True,
            tts_enabled=False,
        )
        return JARVISAssistant(cfg, tts=LocalTTS(enabled=False))

    def test_confirm_flow_allow_and_deny(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = self._make_assistant(tmp)
            # Risky delete triggers confirmation state
            res = a.handle_input("delete file secret_draft.txt")
            self.assertEqual(a.state, AssistantState.CONFIRMING)
            self.assertTrue(res[0].data.get("pending"))

            # Voice/text "no" cancels safely
            res_no = a.handle_input("no")
            self.assertEqual(a.state, AssistantState.IDLE)
            self.assertTrue(res_no[0].data.get("denied"))

            # Try again and confirm with "yes"
            a.handle_input("delete file secret_draft.txt")
            self.assertEqual(a.state, AssistantState.CONFIRMING)
            res_yes = a.handle_input("yes")
            self.assertEqual(a.state, AssistantState.IDLE)
            self.assertTrue(res_yes[0].ok)
            self.assertIn("dry-run", res_yes[0].message)

    def test_blocked_shell_command_never_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = self._make_assistant(tmp)
            res = a.handle_input("run command rm -rf /")
            self.assertFalse(res[0].ok)
            self.assertTrue(res[0].data.get("blocked"))
            self.assertEqual(a.audit.read_recent(1)[0]["status"], "blocked")

    def test_emergency_stop_cancels_pending_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = self._make_assistant(tmp)
            a.handle_input("execute git status")
            self.assertEqual(a.state, AssistantState.CONFIRMING)
            a.emergency_stop("Esc Esc")
            self.assertEqual(a.state, AssistantState.STOPPED)
            self.assertIsNone(a.pending)
            self.assertTrue(a.abort_token.is_triggered)

    def test_teach_macro_works_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a = self._make_assistant(tmp)
            teach_res = a.teach_phrase("morning dashboard", "open gmail", retrain=False)
            self.assertTrue(teach_res.ok)
            run_res = a.handle_input("morning dashboard")
            self.assertTrue(run_res[0].ok)
            self.assertIn("mail.google.com", run_res[0].message)


if __name__ == "__main__":
    unittest.main()
