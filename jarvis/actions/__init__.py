"""Action registry and execution context for JARVIS."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from ..brain.long_term_memory import LongTermMemoryDB
from ..brain.memory import AssistantMemory
from ..config import AssistantConfig
from ..safety.kill_switch import AbortToken, ActionAborted
from ..voice.speaker_id import OwnerVoiceLock


@dataclass
class ActionResult:
    ok: bool
    message: str
    data: Dict[str, Any] = field(default_factory=dict)
    spoken: Optional[str] = None


@dataclass
class ActionContext:
    config: AssistantConfig
    memory: AssistantMemory
    abort_token: AbortToken
    ltm: Optional[LongTermMemoryDB] = None
    voice_lock: Optional[OwnerVoiceLock] = None
    notify: Callable[[str], None] = lambda msg: None
    teach_callback: Optional[Callable[[str, str], ActionResult]] = None


ActionHandler = Callable[[Dict[str, Any], ActionContext], ActionResult]


class ActionRegistry:
    """Maps intent names to cross-platform execution handlers."""

    def __init__(self) -> None:
        self._handlers: Dict[str, ActionHandler] = {}

    def register(self, intent: str, handler: ActionHandler) -> None:
        self._handlers[intent] = handler

    def has(self, intent: str) -> bool:
        return intent in self._handlers

    def list_intents(self) -> list[str]:
        return sorted(self._handlers.keys())

    def execute(self, intent: str, entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
        handler = self._handlers.get(intent)
        if handler is None:
            return ActionResult(ok=False, message=f"No handler registered for intent '{intent}'.")
        try:
            ctx.abort_token.check()
            return handler(entities, ctx)
        except ActionAborted as exc:
            return ActionResult(ok=False, message=f"Aborted: {exc}", data={"aborted": True})
        except Exception as exc:
            return ActionResult(ok=False, message=f"Action '{intent}' failed: {exc}")


def build_default_registry() -> ActionRegistry:
    from .browser_actions import register_browser_actions
    from .dev_actions import register_dev_actions
    from .doc_actions import register_doc_actions
    from .file_actions import register_file_actions
    from .input_actions import register_input_actions
    from .os_actions import register_os_actions
    from .personal_actions import register_personal_actions
    from .research_actions import register_research_actions
    from .utility_actions import register_utility_actions
    from .web_actions import register_web_actions

    reg = ActionRegistry()
    register_os_actions(reg)
    register_web_actions(reg)
    register_file_actions(reg)
    register_input_actions(reg)
    register_utility_actions(reg)
    register_research_actions(reg)
    register_browser_actions(reg)
    register_dev_actions(reg)
    register_doc_actions(reg)
    register_personal_actions(reg)
    return reg
