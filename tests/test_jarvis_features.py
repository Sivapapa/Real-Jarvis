"""Comprehensive tests for JARVIS v1.0 features:
- Owner-only pure-Python MFCC/pitch speaker verification (accepts owner, rejects impostor)
- Passphrase fallback lock
- SQLite long-term semantic memory, tasks, goals, schedule
- Local TextRank summarizer, comparator, Q&A reasoner, follow-up resolver
- Pure-Python DOCX & XLSX extraction, download organizer, CSV/JSON/MD/HTML converter
- Coding project scaffold & local error debugger
- FastAPI Desktop <-> Android authenticated sync API
"""

from __future__ import annotations

import base64
import math
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from jarvis.actions import ActionContext, build_default_registry
from jarvis.actions.doc_actions import read_docx_text, read_xlsx_text
from jarvis.actions.research_actions import strip_html
from jarvis.brain.long_term_memory import LongTermMemoryDB
from jarvis.brain.memory import AssistantMemory
from jarvis.brain.reasoner import answer_question, compare_texts, resolve_followup, summarize_text
from jarvis.config import AssistantConfig
from jarvis.core.assistant import JarvisAssistant
from jarvis.safety.kill_switch import AbortToken
from jarvis.voice.pipeline import VoicePipeline
from jarvis.voice.speaker_id import OwnerVoiceLock, extract_voiceprint
from jarvis.voice.stt import STTBackend
from jarvis.voice.tts import LocalTTS


def _synth_voice(f0: float, harmonics: list[float], dur_sec: float = 0.8, sr: int = 16000) -> bytes:
    """Synthesize distinct harmonic voice-like PCM16 clips for testing speaker verification."""
    n = int(sr * dur_sec)
    out = []
    for i in range(n):
        t = i / sr
        env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 3.5 * t)  # natural syllable modulation
        val = sum(amp * math.sin(2.0 * math.pi * (f0 * (idx + 1)) * t) for idx, amp in enumerate(harmonics))
        sample = max(-32767, min(32767, int(val * env * 12000)))
        out.append(sample)
    return struct.pack(f"<{n}h", *out)


class _DummySTT(STTBackend):
    name = "dummy"

    @property
    def available(self) -> bool:
        return True

    def transcribe_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        return "open chrome"


class TestJarvisFeatures(unittest.TestCase):
    def test_owner_voice_lock_accepts_owner_and_rejects_impostor(self) -> None:
        owner_a = _synth_voice(125.0, [1.0, 0.7, 0.45, 0.2, 0.1], dur_sec=0.9)
        owner_b = _synth_voice(128.0, [0.98, 0.68, 0.43, 0.22, 0.09], dur_sec=0.9)
        owner_test = _synth_voice(126.0, [0.95, 0.72, 0.44, 0.21, 0.11], dur_sec=0.9)
        impostor = _synth_voice(265.0, [0.4, 1.0, 0.85, 0.65, 0.45], dur_sec=0.9)

        with tempfile.TemporaryDirectory() as tmp:
            vp = OwnerVoiceLock(Path(tmp) / "vp.json", owner_name="Rahul", mode="balanced", enabled=True)
            # Before enrollment -> rejected
            self.assertFalse(vp.verify_pcm(owner_test).allowed)

            ok, msg = vp.enroll_pcm_samples([owner_a, owner_b], owner_name="Rahul")
            self.assertTrue(ok, msg)
            self.assertTrue(vp.is_enrolled)

            # Owner passes
            v_owner = vp.verify_pcm(owner_test)
            self.assertTrue(v_owner.allowed, v_owner.reason)

            # Impostor rejected!
            v_imp = vp.verify_pcm(impostor)
            self.assertFalse(v_imp.allowed, f"Impostor wrongly accepted: {v_imp}")

            # Passphrase verification works
            vp.set_passphrase("jarvis-secret")
            self.assertTrue(vp.verify_passphrase("jarvis-secret"))
            self.assertFalse(vp.verify_passphrase("wrong-pass"))

            # Voiceprint persists to disk
            vp2 = OwnerVoiceLock(Path(tmp) / "vp.json")
            self.assertTrue(vp2.is_enrolled)
            self.assertEqual(vp2.owner_name, "Rahul")

    def test_voice_pipeline_blocks_non_owner_before_stt(self) -> None:
        owner = _synth_voice(120.0, [1.0, 0.7, 0.4, 0.2], dur_sec=0.8)
        impostor = _synth_voice(270.0, [0.3, 1.0, 0.9, 0.6], dur_sec=0.8)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AssistantConfig(voiceprint_path=Path(tmp) / "vp.json")
            vl = OwnerVoiceLock(cfg.voiceprint_path, mode="balanced", enabled=True)
            vl.enroll_pcm_samples([owner])
            heard = []
            rejected = []
            pipe = VoicePipeline(
                config=cfg,
                on_transcript=lambda txt, v: heard.append(txt),
                voice_lock=vl,
                on_voice_rejected=lambda v: rejected.append(v),
                stt_backend=_DummySTT(),
            )
            self.assertIsNone(pipe.process_utterance_pcm(impostor))
            self.assertEqual(len(rejected), 1)
            self.assertEqual(len(heard), 0)
            self.assertEqual(pipe.process_utterance_pcm(owner), "open chrome")
            self.assertEqual(len(heard), 1)

    def test_long_term_memory_and_personal_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = LongTermMemoryDB(Path(tmp) / "ltm.db")
            db.remember("I live in Bengaluru India and love filter coffee.", category="personal", importance=5)
            db.remember("My project deadline is 15 January.", category="work", importance=4)
            hits = db.recall("where do I live")
            self.assertTrue(hits and "Bengaluru" in hits[0].content)

            tid = db.add_task("Ship JARVIS Android companion")
            self.assertEqual(len(db.list_tasks("open")), 1)
            self.assertTrue(db.complete_task(str(tid)))
            self.assertEqual(len(db.list_tasks("open")), 0)

            db.upsert_goal("Learn Rust", 45)
            self.assertEqual(db.list_goals()[0]["progress"], 45)
            db.add_event("Team standup", "tomorrow 10am")
            self.assertEqual(len(db.list_events()), 1)
            db.close()

    def test_reasoner_summarize_compare_qa_followup(self) -> None:
        doc = (
            "Python is a high-level programming language favored for AI and rapid automation. "
            "FastAPI builds fast asynchronous web APIs with automatic documentation. "
            "JARVIS runs its own pure-Python neural models completely offline without cloud APIs. "
            "Local voice verification protects personal workflows from unauthorized speakers."
        )
        s = summarize_text(doc, max_sentences=2)
        self.assertTrue(len(s) > 20)
        cmp_out = compare_texts("Python", "Python is great for AI automation scripting and web backends.", "Kotlin", "Kotlin powers Android apps with coroutines and Jetpack Compose.")
        self.assertIn("Comparison: Python vs Kotlin", cmp_out)
        ans = answer_question("How does JARVIS protect workflows?", doc)
        self.assertIn("verification", ans.lower())
        self.assertIn("notes.md", resolve_followup("summarize that file", last_file="notes.md"))
        self.assertEqual(strip_html("<html><script>bad()</script><body><h1>Hello</h1> world</body></html>"), "Hello world")

    def test_docx_xlsx_convert_and_organize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Minimal valid DOCX
            docx_path = root / "sample.docx"
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello from JARVIS DOCX</w:t></w:r></w:p></w:body></w:document>',
                )
            self.assertIn("Hello from JARVIS DOCX", read_docx_text(docx_path))

            # Minimal valid XLSX
            xlsx_path = root / "sheet.xlsx"
            with zipfile.ZipFile(xlsx_path, "w") as zf:
                zf.writestr(
                    "xl/sharedStrings.xml",
                    '<?xml version="1.0"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Item</t></si><si><t>Price</t></si></sst>',
                )
                zf.writestr(
                    "xl/worksheets/sheet1.xml",
                    '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row><row r="2"><c r="A2"><v>42</v></c></row></sheetData></worksheet>',
                )
            self.assertIn("Item | Price", read_xlsx_text(xlsx_path))

            # CSV -> JSON & organize downloads
            cfg = AssistantConfig(workspace_root=root, memory_path=root / "mem.json", memory_db_path=root / "ltm.db")
            ctx = ActionContext(config=cfg, memory=AssistantMemory(cfg.memory_path), abort_token=AbortToken())
            reg = build_default_registry()

            csv_file = root / "data.csv"
            csv_file.write_text("name,score\nA,10\nB,20\n", encoding="utf-8")
            res = reg.execute("convert_file", {"source": "data.csv", "target_format": "json"}, ctx)
            self.assertTrue(res.ok)
            self.assertTrue((root / "data.json").exists())

            dl = root / "Downloads"
            dl.mkdir()
            (dl / "photo.png").write_text("x", encoding="utf-8")
            (dl / "notes.pdf").write_text("x", encoding="utf-8")
            org = reg.execute("organize_downloads", {}, ctx)
            self.assertTrue(org.ok)
            self.assertTrue((dl / "Images" / "photo.png").exists())
            self.assertTrue((dl / "Documents" / "notes.pdf").exists())

    def test_scaffold_and_debugger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AssistantConfig(workspace_root=root, memory_path=root / "mem.json")
            ctx = ActionContext(config=cfg, memory=AssistantMemory(cfg.memory_path), abort_token=AbortToken())
            reg = build_default_registry()
            sc = reg.execute("scaffold_project", {"template": "fastapi", "name": "demo_api"}, ctx)
            self.assertTrue(sc.ok)
            self.assertTrue((root / "demo_api" / "main.py").exists())
            dbg = reg.execute("debug_error", {"error": "ModuleNotFoundError: foo"}, ctx)
            self.assertIn("pip install", dbg.message)

    def test_sync_api_auth_and_endpoints(self) -> None:
        try:
            from fastapi.testclient import TestClient  # type: ignore
            from jarvis.sync.server import create_sync_app, get_or_create_sync_token
        except Exception:
            self.skipTest("fastapi/httpx TestClient not available")
            return

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = AssistantConfig(
                workspace_root=root,
                memory_path=root / "mem.json",
                memory_db_path=root / "ltm.db",
                voiceprint_path=root / "vp.json",
                sync_token_path=root / "token.txt",
                audit_log_path=root / "audit.jsonl",
                dry_run=True,
                tts_enabled=False,
            )
            assistant = JarvisAssistant(cfg, tts=LocalTTS(enabled=False))
            owner = _synth_voice(125.0, [1.0, 0.7, 0.45, 0.2], dur_sec=0.8)
            impostor = _synth_voice(275.0, [0.3, 1.0, 0.9, 0.6], dur_sec=0.8)
            assistant.voice_lock.enroll_pcm_samples([owner])

            app = create_sync_app(assistant)
            tok = get_or_create_sync_token(cfg.sync_token_path)
            client = TestClient(app)

            self.assertEqual(client.get("/api/status").status_code, 401)
            hdr = {"X-JARVIS-Token": tok}
            self.assertEqual(client.get("/api/status", headers=hdr).status_code, 200)

            r_cmd = client.post("/api/command", headers=hdr, json={"text": "what is 12 * 12"})
            self.assertEqual(r_cmd.status_code, 200)
            self.assertIn("144", r_cmd.json()["results"][0]["message"])

            # Impostor voice rejected by API
            r_bad = client.post(
                "/api/voice/verify-and-run",
                headers=hdr,
                json={"pcm_base64": base64.b64encode(impostor).decode(), "sample_rate": 16000, "transcript": "open chrome"},
            )
            self.assertFalse(r_bad.json()["allowed"])

            # Owner voice accepted by API
            r_ok = client.post(
                "/api/voice/verify-and-run",
                headers=hdr,
                json={"pcm_base64": base64.b64encode(owner).decode(), "sample_rate": 16000, "transcript": "what is 2 + 3"},
            )
            self.assertTrue(r_ok.json()["allowed"])
            assistant.ltm.close()


if __name__ == "__main__":
    unittest.main()
