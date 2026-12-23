"""Authenticated Desktop <-> Android LAN sync API server (no cloud required).

Uses FastAPI (optional dependency) protected by a locally generated pairing token
stored in `data/sync_token.txt`. The Android JARVIS app sends text or owner-recorded
PCM/WAV audio over local Wi-Fi, syncs tasks/goals/schedule/memory, and triggers
emergency stop remotely.
"""

from __future__ import annotations

import base64
import secrets
from pathlib import Path
from typing import Optional

from ..core.assistant import JarvisAssistant


def get_or_create_sync_token(token_path: Path) -> str:
    token_path.parent.mkdir(parents=True, exist_ok=True)
    if token_path.exists():
        tok = token_path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = secrets.token_urlsafe(24)
    token_path.write_text(tok, encoding="utf-8")
    return tok


def create_sync_app(assistant: JarvisAssistant):
    """Build a FastAPI application exposing authenticated JARVIS endpoints."""
    from fastapi import Depends, FastAPI, Header, HTTPException  # type: ignore
    from pydantic import BaseModel  # type: ignore

    token = get_or_create_sync_token(assistant.config.sync_token_path)
    app = FastAPI(title="JARVIS Desktop-Android Sync API", version="1.0.0")

    def _auth(x_jarvis_token: Optional[str] = Header(default=None)) -> None:
        if not x_jarvis_token or not secrets.compare_digest(x_jarvis_token, token):
            raise HTTPException(status_code=401, detail="Invalid or missing X-JARVIS-Token pairing key.")

    class CommandRequest(BaseModel):
        text: str
        from_voice: bool = False

    class VoiceVerifyRequest(BaseModel):
        pcm_base64: str
        sample_rate: int = 16000
        transcript: str = ""

    class ConfirmRequest(BaseModel):
        approved: bool
        confirm_id: Optional[str] = None

    @app.get("/api/health")
    def health():
        return {"ok": True, "name": "JARVIS", "owner": assistant.config.owner_name}

    @app.get("/api/status", dependencies=[Depends(_auth)])
    def status():
        m, t, g, e = assistant.ltm.summary_stats()
        return {
            "state": assistant.state.value,
            "owner": assistant.config.owner_name,
            "offline_mode": assistant.config.offline_mode,
            "voice_lock_enabled": assistant.voice_lock.enabled,
            "voiceprint_enrolled": assistant.voice_lock.is_enrolled,
            "threshold": round(assistant.voice_lock.current_threshold(), 3),
            "counts": {"memories": m, "open_tasks": t, "goals": g, "events": e},
            "pending_confirm": (
                {
                    "id": assistant.pending.id,
                    "summary": assistant.pending.risk.summary,
                    "reason": assistant.pending.risk.reason,
                }
                if assistant.pending
                else None
            ),
        }

    @app.post("/api/command", dependencies=[Depends(_auth)])
    def run_command(req: CommandRequest):
        results = assistant.handle_input(req.text, from_voice=req.from_voice, owner_verified=True)
        return {
            "results": [{"ok": r.ok, "message": r.message, "data": r.data} for r in results],
            "state": assistant.state.value,
        }

    @app.post("/api/voice/verify-and-run", dependencies=[Depends(_auth)])
    def verify_and_run(req: VoiceVerifyRequest):
        try:
            pcm = base64.b64decode(req.pcm_base64)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 PCM audio.")
        verdict = assistant.voice_lock.verify_pcm(pcm, sample_rate=req.sample_rate)
        if not verdict.allowed:
            assistant.handle_voice_rejected(verdict)
            return {"allowed": False, "similarity": verdict.similarity, "threshold": verdict.threshold, "reason": verdict.reason}
        results = []
        if req.transcript.strip():
            results = assistant.handle_verified_voice(req.transcript.strip(), verdict)
        return {
            "allowed": True,
            "similarity": verdict.similarity,
            "threshold": verdict.threshold,
            "reason": verdict.reason,
            "results": [{"ok": r.ok, "message": r.message} for r in results],
        }

    @app.post("/api/confirm", dependencies=[Depends(_auth)])
    def confirm(req: ConfirmRequest):
        res = assistant.resolve_confirmation(approved=req.approved, confirm_id=req.confirm_id)
        if res is None:
            return {"ok": False, "message": "No matching pending confirmation."}
        return {"ok": res.ok, "message": res.message}

    @app.post("/api/stop", dependencies=[Depends(_auth)])
    def stop():
        assistant.emergency_stop("Stopped from Android companion")
        return {"ok": True, "state": assistant.state.value}

    @app.get("/api/tasks", dependencies=[Depends(_auth)])
    def tasks():
        return {"tasks": assistant.ltm.list_tasks("open")}

    @app.get("/api/goals", dependencies=[Depends(_auth)])
    def goals():
        return {"goals": assistant.ltm.list_goals()}

    @app.get("/api/schedule", dependencies=[Depends(_auth)])
    def schedule():
        return {"events": assistant.ltm.list_events(25)}

    @app.get("/api/memory", dependencies=[Depends(_auth)])
    def memory(q: str = ""):
        items = assistant.ltm.recall(q, limit=15)
        return {"items": [{"id": i.id, "content": i.content, "category": i.category, "score": i.score} for i in items]}

    @app.get("/api/audit", dependencies=[Depends(_auth)])
    def audit():
        return {"entries": assistant.audit.read_recent(25)}

    return app


def run_sync_server(assistant: JarvisAssistant) -> None:
    import uvicorn  # type: ignore

    token = get_or_create_sync_token(assistant.config.sync_token_path)
    app = create_sync_app(assistant)
    print(f"JARVIS Android Sync Server listening on http://{assistant.config.sync_host}:{assistant.config.sync_port}")
    print(f"Pairing token saved at: {assistant.config.sync_token_path}")
    print(f"X-JARVIS-Token: {token}")
    uvicorn.run(app, host=assistant.config.sync_host, port=assistant.config.sync_port)
