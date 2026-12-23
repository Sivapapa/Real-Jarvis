"""Central JarvisAssistant orchestrator tying Brain, Long-Term Memory, Owner Voice Lock, Safety, Actions, Plugins, and HUD."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional

from ..actions import ActionContext, ActionRegistry, ActionResult, build_default_registry
from ..brain.intent_engine import IntentEngine, ParsedCommand
from ..brain.long_term_memory import LongTermMemoryDB
from ..brain.memory import AssistantMemory
from ..brain.reasoner import resolve_followup
from ..config import AssistantConfig
from ..plugins import PluginManager
from ..safety.audit_log import AuditLog
from ..safety.kill_switch import AbortToken
from ..safety.policy import RiskAssessment, RiskLevel, SafetyPolicy
from ..voice.speaker_id import OwnerVoiceLock, SpeakerVerification
from ..voice.tts import LocalTTS


class AssistantState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    CONFIRMING = "confirming"
    ACTING = "acting"
    LOCKED = "locked"
    STOPPED = "stopped"


@dataclass
class PendingConfirmation:
    id: str
    command: ParsedCommand
    risk: RiskAssessment
    created_at: float = field(default_factory=time.time)


@dataclass
class AssistantEvent:
    kind: str
    payload: dict = field(default_factory=dict)


_CONFIRM_YES = {"yes", "yeah", "yep", "sure", "confirm", "allow", "go ahead", "do it", "proceed", "ok", "okay", "approve", "haan"}
_CONFIRM_NO = {"no", "nope", "cancel", "deny", "stop", "abort", "dont", "don't", "never mind", "nevermind", "nahi"}


class JarvisAssistant:
    """Thread-safe owner-locked personal AI orchestrator."""

    def __init__(
        self,
        config: Optional[AssistantConfig] = None,
        registry: Optional[ActionRegistry] = None,
        tts: Optional[LocalTTS] = None,
        on_event: Optional[Callable[[AssistantEvent], None]] = None,
    ) -> None:
        self.config = config or AssistantConfig()
        self.config.ensure_dirs()

        self.memory = AssistantMemory(self.config.memory_path)
        self.ltm = LongTermMemoryDB(self.config.memory_db_path)
        self.voice_lock = OwnerVoiceLock(
            path=self.config.voiceprint_path,
            owner_name=self.config.owner_name,
            mode=self.config.voice_lock_mode,
            enabled=self.config.owner_voice_lock_enabled,
            require_enrollment=self.config.require_enrollment_for_voice,
        )
        self.engine = IntentEngine(self.config, memory=self.memory)
        self.policy = SafetyPolicy(require_confirmation=self.config.require_confirmation)
        self.audit = AuditLog(self.config.audit_log_path)
        self.registry = registry or build_default_registry()
        self.plugins = PluginManager()
        self.abort_token = AbortToken()
        self.tts = tts if tts is not None else LocalTTS(enabled=self.config.tts_enabled)

        self.state = AssistantState.IDLE
        self.pending: Optional[PendingConfirmation] = None
        self._lock = threading.Lock()
        self._listeners: List[Callable[[AssistantEvent], None]] = []
        if on_event is not None:
            self._listeners.append(on_event)

    def add_listener(self, cb: Callable[[AssistantEvent], None]) -> None:
        self._listeners.append(cb)

    def _emit(self, kind: str, **payload) -> None:
        ev = AssistantEvent(kind=kind, payload=payload)
        for cb in list(self._listeners):
            try:
                cb(ev)
            except Exception:
                pass

    def _set_state(self, state: AssistantState, detail: str = "") -> None:
        self.state = state
        self._emit("state", state=state.value, detail=detail)

    def _say_and_post(self, role: str, text: str, intent: str = "", confidence: float = 0.0, risk: str = "safe", speak: bool = False) -> None:
        self.memory.add_turn(role=role, text=text, intent=intent)
        self.ltm.log_turn(role=role, text=text, intent=intent)
        self._emit("message", role=role, text=text, intent=intent, confidence=confidence, risk=risk)
        if speak and role == "assistant":
            self.tts.speak(text)

    def handle_voice_rejected(self, verdict: SpeakerVerification) -> None:
        """Called whenever non-owner voice attempts to command JARVIS."""
        self.audit.record(
            raw_text="[unverified audio rejected before STT]",
            intent="voice_lock",
            confidence=verdict.similarity,
            entities={"threshold": round(verdict.threshold, 3), "is_enrolled": verdict.is_enrolled},
            risk="blocked",
            status="speaker_rejected",
            message=verdict.reason,
            source="voice_lock",
        )
        self._emit("voice_rejected", similarity=verdict.similarity, threshold=verdict.threshold, reason=verdict.reason)
        self._set_state(AssistantState.LOCKED, "Unknown voice blocked")
        self._say_and_post("system", f"LOCKED — {verdict.reason}", intent="voice_lock", risk="blocked", speak=False)

    def handle_verified_voice(self, text: str, verdict: SpeakerVerification) -> List[ActionResult]:
        if not verdict.allowed:
            self.handle_voice_rejected(verdict)
            return [ActionResult(ok=False, message=verdict.reason, data={"voice_rejected": True})]
        return self.handle_input(text, from_voice=True, owner_verified=True)

    def emergency_stop(self, reason: str = "Emergency stop (Esc Esc)") -> None:
        self.abort_token.trigger(reason)
        self.tts.stop()
        with self._lock:
            cancelled_pending = self.pending
            self.pending = None
        if cancelled_pending is not None:
            self.audit.record(
                raw_text=cancelled_pending.command.raw_text,
                intent=cancelled_pending.command.intent,
                confidence=cancelled_pending.command.confidence,
                entities=cancelled_pending.command.entities,
                risk=cancelled_pending.risk.level.value,
                status="aborted",
                message=reason,
                source=cancelled_pending.command.source,
            )
            self._emit("confirm_clear", id=cancelled_pending.id)
        self._set_state(AssistantState.STOPPED, reason)
        self._say_and_post("system", f"STOPPED — {reason}", intent="stop_cancel", risk="blocked", speak=False)
        self._emit("emergency_stop", reason=reason)

    def resume_from_stop(self) -> None:
        self.abort_token.reset()
        if self.state in (AssistantState.STOPPED, AssistantState.LOCKED):
            self._set_state(AssistantState.IDLE, "Ready")

    def teach_phrase(self, phrase: str, target_command: str, retrain: bool = False) -> ActionResult:
        phrase = phrase.strip()
        target_command = target_command.strip()
        if not phrase or not target_command:
            return ActionResult(ok=False, message="Both phrase and target command are required.")

        self.memory.set_macro(phrase, target_command)
        target_parsed = self.engine.parse_single(target_command)
        note = ""
        if target_parsed.intent != "unknown" and retrain:
            metrics = self.engine.add_training_example(target_parsed.intent, phrase, retrain=True)
            if metrics:
                note = f" (retrained local neural brain: val acc {metrics.val_accuracy * 100:.1f}%)"
        elif target_parsed.intent != "unknown":
            self.engine.add_training_example(target_parsed.intent, phrase, retrain=False)

        msg = f"Learned! When you say \"{phrase}\", I'll run \"{target_command}\"{note}."
        return ActionResult(ok=True, message=msg, data={"phrase": phrase, "target": target_command, "intent": target_parsed.intent})

    def _build_action_ctx(self) -> ActionContext:
        def _notify(msg: str) -> None:
            self._emit("notify", text=msg)
            self._say_and_post("assistant", msg, intent="notification", speak=True)

        return ActionContext(
            config=self.config,
            memory=self.memory,
            ltm=self.ltm,
            voice_lock=self.voice_lock,
            abort_token=self.abort_token,
            notify=_notify,
            teach_callback=lambda p, t: self.teach_phrase(p, t, retrain=True),
        )

    def _execute_parsed(self, cmd: ParsedCommand, risk: RiskAssessment, confirmed: bool = False) -> ActionResult:
        self._set_state(AssistantState.ACTING, f"Running {cmd.intent}...")
        ctx = self._build_action_ctx()
        res = self.registry.execute(cmd.intent, cmd.entities, ctx)

        status = "ok" if res.ok else ("aborted" if res.data.get("aborted") else "error")
        if confirmed and res.ok:
            status = "confirmed_ok"

        self.audit.record(
            raw_text=cmd.raw_text,
            intent=cmd.intent,
            confidence=cmd.confidence,
            entities=cmd.entities,
            risk=risk.level.value,
            status=status,
            message=res.message,
            source=cmd.source,
        )
        self._say_and_post(
            "assistant",
            res.message,
            intent=cmd.intent,
            confidence=cmd.confidence,
            risk=risk.level.value,
            speak=True,
        )
        if cmd.intent == "stop_cancel":
            self._set_state(AssistantState.STOPPED, "Stopped")
        else:
            self._set_state(AssistantState.IDLE, "Ready")
        return res

    def resolve_confirmation(self, approved: bool, confirm_id: Optional[str] = None) -> Optional[ActionResult]:
        with self._lock:
            pending = self.pending
            if pending is None:
                return None
            if confirm_id is not None and pending.id != confirm_id:
                return None
            self.pending = None

        self._emit("confirm_clear", id=pending.id)

        if not approved:
            msg = f"Cancelled: {pending.risk.summary}"
            self.audit.record(
                raw_text=pending.command.raw_text,
                intent=pending.command.intent,
                confidence=pending.command.confidence,
                entities=pending.command.entities,
                risk=pending.risk.level.value,
                status="denied",
                message=msg,
                source=pending.command.source,
            )
            self._say_and_post("assistant", msg, intent=pending.command.intent, risk=pending.risk.level.value, speak=True)
            self._set_state(AssistantState.IDLE, "Cancelled")
            return ActionResult(ok=False, message=msg, data={"denied": True})

        if self.abort_token.is_triggered:
            self.abort_token.reset()
        return self._execute_parsed(pending.command, pending.risk, confirmed=True)

    def handle_input(self, text: str, from_voice: bool = False, owner_verified: bool = True) -> List[ActionResult]:
        raw = text.strip()
        if not raw:
            return []

        if from_voice and not owner_verified:
            verdict = SpeakerVerification(
                allowed=False,
                similarity=0.0,
                threshold=self.voice_lock.current_threshold(),
                reason="Voice input was not verified as owner.",
                owner_name=self.config.owner_name,
                is_enrolled=self.voice_lock.is_enrolled,
            )
            self.handle_voice_rejected(verdict)
            return [ActionResult(ok=False, message=verdict.reason, data={"voice_rejected": True})]

        low = raw.lower().strip(" .!?")

        with self._lock:
            has_pending = self.pending is not None
        if has_pending:
            if low in _CONFIRM_YES:
                self._say_and_post("user", raw, intent="confirm_yes")
                res = self.resolve_confirmation(approved=True)
                return [res] if res else []
            if low in _CONFIRM_NO:
                self._say_and_post("user", raw, intent="confirm_no")
                res = self.resolve_confirmation(approved=False)
                return [res] if res else []

        if self.state in (AssistantState.STOPPED, AssistantState.LOCKED):
            self.abort_token.reset()
        if self.abort_token.is_triggered and low not in ("stop", "cancel", "abort"):
            self.abort_token.reset()

        self.tts.stop()
        self._set_state(AssistantState.THINKING, "Thinking...")

        # Expand lightweight context pronouns using recent session memory
        expanded = resolve_followup(raw, last_file=self.memory.last_file, last_url=self.memory.last_url)
        commands = self.engine.parse(expanded)
        if not commands:
            self._set_state(AssistantState.IDLE, "Ready")
            return []

        total_steps = len(commands)
        results: List[ActionResult] = []
        for idx, cmd in enumerate(commands, start=1):
            if self.abort_token.is_triggered and cmd.intent != "stop_cancel":
                break

            if total_steps > 1:
                self._emit("plan_progress", step=idx, total=total_steps, label=cmd.raw_text)

            self._say_and_post("user", cmd.raw_text, intent=cmd.intent, confidence=cmd.confidence)

            if cmd.intent == "unknown":
                # Before giving up, check long-term semantic memory for a helpful answer!
                mem_hits = self.ltm.recall(cmd.raw_text, limit=2, min_score=0.28)
                if mem_hits:
                    msg = "From my long-term memory:\n" + "\n".join(f"• {h.content}" for h in mem_hits)
                    self._say_and_post("assistant", msg, intent="recall_memory", confidence=mem_hits[0].score, speak=True)
                    self._set_state(AssistantState.IDLE, "Ready")
                    results.append(ActionResult(ok=True, message=msg, data={"from_memory": True}))
                    continue

                top_hint = ""
                if cmd.prediction and cmd.prediction.probabilities:
                    best_i, best_p = cmd.prediction.probabilities[0]
                    top_hint = f" (closest: {best_i} at {best_p * 100:.0f}%)"
                msg = (
                    f"I wasn't confident enough to act on \"{cmd.raw_text}\"{top_hint}. "
                    "Try rephrasing, type 'help', or teach me with: \"when I say <phrase> do <command>\"."
                )
                self.audit.record(
                    raw_text=cmd.raw_text,
                    intent="unknown",
                    confidence=cmd.confidence,
                    entities={},
                    risk="safe",
                    status="unknown",
                    message=msg,
                    source=cmd.source,
                )
                self._say_and_post("assistant", msg, intent="unknown", confidence=cmd.confidence, speak=True)
                self._set_state(AssistantState.IDLE, "Ready")
                results.append(ActionResult(ok=False, message=msg, data={"unknown": True}))
                continue

            risk = self.policy.evaluate(cmd.intent, cmd.entities)

            if risk.level == RiskLevel.BLOCKED:
                msg = f"BLOCKED for safety: {risk.reason}"
                self.audit.record(
                    raw_text=cmd.raw_text,
                    intent=cmd.intent,
                    confidence=cmd.confidence,
                    entities=cmd.entities,
                    risk="blocked",
                    status="blocked",
                    message=msg,
                    source=cmd.source,
                )
                self._say_and_post("assistant", msg, intent=cmd.intent, confidence=cmd.confidence, risk="blocked", speak=True)
                self._set_state(AssistantState.IDLE, "Blocked")
                results.append(ActionResult(ok=False, message=msg, data={"blocked": True}))
                continue

            if risk.level == RiskLevel.CONFIRM:
                pending = PendingConfirmation(id=uuid.uuid4().hex[:8], command=cmd, risk=risk)
                with self._lock:
                    self.pending = pending
                self._set_state(AssistantState.CONFIRMING, "Awaiting confirmation")
                self._emit(
                    "confirm_request",
                    id=pending.id,
                    intent=cmd.intent,
                    confidence=cmd.confidence,
                    summary=risk.summary,
                    reason=risk.reason,
                    raw_text=cmd.raw_text,
                )
                self.tts.speak(f"Please confirm: {risk.summary}. Say yes to allow or no to cancel.")
                results.append(ActionResult(ok=False, message=f"Awaiting confirmation: {risk.summary}", data={"pending": True, "id": pending.id}))
                break

            results.append(self._execute_parsed(cmd, risk, confirmed=False))

        return results


# Backwards-compatible alias
JARVISAssistant = JarvisAssistant
