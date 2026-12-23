"""JARVIS entry point — Floating HUD, CLI, Android Sync Server, Model Trainer, and Owner Voice ID."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jarvis.config import AssistantConfig
from jarvis.core.assistant import AssistantEvent, JarvisAssistant


def run_cli(assistant: JarvisAssistant) -> None:
    def _printer(ev: AssistantEvent) -> None:
        if ev.kind == "message":
            role = ev.payload.get("role", "")
            text = ev.payload.get("text", "")
            intent = ev.payload.get("intent", "")
            conf = ev.payload.get("confidence", 0.0)
            if role == "assistant":
                print(f"JARVIS> {text}")
            elif role == "system":
                print(f"[system] {text}")
            elif role == "user" and intent:
                print(f"  (intent={intent}, conf={conf * 100:.0f}%)")
        elif ev.kind == "confirm_request":
            print("\n[CONFIRMATION REQUIRED]")
            print(f"  Action: {ev.payload.get('summary')}")
            print(f"  Reason: {ev.payload.get('reason')}")
            print("  Type 'yes' to allow once or 'no' to cancel.")

    assistant.add_listener(_printer)
    lock_state = "ENROLLED" if assistant.voice_lock.is_enrolled else "NOT ENROLLED"
    mode_state = "OFFLINE" if assistant.config.offline_mode else "ONLINE"
    print(f"J.A.R.V.I.S. CLI ({mode_state} • Owner Voice Lock: {lock_state})")
    if assistant.config.dry_run:
        print("Mode: DRY-RUN (actions simulated safely)")
    print("Type 'exit' to quit, 'esc esc' to emergency stop.")
    print("-" * 60)

    while True:
        try:
            text = input(f"{assistant.config.owner_name}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if text.lower() in ("exit", "quit"):
            break
        if text.lower() == "esc esc":
            assistant.emergency_stop("Manual emergency stop")
            continue
        if not text:
            continue
        assistant.handle_input(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JARVIS — Owner-locked personal AI assistant (no external LLM APIs)")
    parser.add_argument("--cli", action="store_true", help="Run interactive text CLI")
    parser.add_argument("--train", action="store_true", help="Train the independent pure-Python neural model")
    parser.add_argument("--sync", action="store_true", help="Start Desktop <-> Android authenticated LAN sync server")
    parser.add_argument("--enroll-wav", nargs="+", metavar="WAV", help="Enroll owner voiceprint from 1+ WAV files")
    parser.add_argument("--verify-wav", metavar="WAV", help="Test speaker verification against enrolled owner voiceprint")
    parser.add_argument("--owner", default=None, help="Owner display name")
    parser.add_argument("--voice-mode", choices=["strict", "balanced", "lenient"], default="balanced")
    parser.add_argument("--offline", action="store_true", help="Run strictly offline (local AI & memory only)")
    parser.add_argument("--dry-run", action="store_true", help="Simulate actions without modifying the system")
    parser.add_argument("--no-voice", action="store_true", help="Disable live microphone capture")
    parser.add_argument("--no-tts", action="store_true", help="Disable spoken TTS responses")
    parser.add_argument("--stt", choices=["auto", "vosk", "faster_whisper", "none"], default="auto")
    args = parser.parse_args(argv)

    if args.train:
        from train import main as train_main
        train_main()
        return 0

    cfg = AssistantConfig(
        dry_run=args.dry_run,
        offline_mode=args.offline,
        voice_enabled=not args.no_voice,
        tts_enabled=not args.no_tts,
        stt_backend=args.stt,
        voice_lock_mode=args.voice_mode,
    )
    if args.owner:
        cfg.owner_name = args.owner

    assistant = JarvisAssistant(cfg)

    if args.enroll_wav:
        ok, msg = assistant.voice_lock.enroll_wav_files([Path(p) for p in args.enroll_wav], owner_name=args.owner)
        print(msg)
        return 0 if ok else 1

    if args.verify_wav:
        verdict = assistant.voice_lock.verify_wav_file(Path(args.verify_wav))
        print(f"Allowed: {verdict.allowed} | {verdict.reason}")
        return 0 if verdict.allowed else 2

    if args.sync:
        from jarvis.sync.server import run_sync_server
        run_sync_server(assistant)
        return 0

    if args.cli:
        run_cli(assistant)
        return 0

    try:
        from jarvis.ui.hud import JarvisHUD
        hud = JarvisHUD(assistant, enable_voice=cfg.voice_enabled)
        hud.run()
    except Exception as exc:
        print(f"HUD unavailable ({exc}). Falling back to CLI mode.", file=sys.stderr)
        run_cli(assistant)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
