"""Optional keyboard input actions (type_text, press_hotkey) powered by pyautogui."""

from __future__ import annotations

from typing import Any, Dict

from ..config import SYSTEM_OS
from . import ActionContext, ActionRegistry, ActionResult


def _type_text(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    text = str(entities.get("text", ""))
    if not text:
        return ActionResult(ok=False, message="What text would you like me to type?")
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would type: {text}")
    try:
        import pyautogui  # type: ignore
        pyautogui.write(text, interval=0.015)
        return ActionResult(ok=True, message=f"Typed {len(text)} characters.")
    except Exception:
        return ActionResult(
            ok=False,
            message="Keyboard typing requires `pyautogui` and desktop accessibility permission.",
        )


def _press_hotkey(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    combo = str(entities.get("hotkey", "")).strip().lower()
    if not combo:
        return ActionResult(ok=False, message="Which shortcut should I press?")
    keys = [k.strip() for k in combo.split("+") if k.strip()]
    # Map ctrl -> command on macOS when user says copy/paste/save generically
    if SYSTEM_OS == "darwin":
        keys = ["command" if k == "cmd" else k for k in keys]
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would press hotkey: {'+'.join(keys)}")
    try:
        import pyautogui  # type: ignore
        if len(keys) == 1:
            pyautogui.press(keys[0])
        else:
            pyautogui.hotkey(*keys)
        return ActionResult(ok=True, message=f"Pressed {' + '.join(keys)}.")
    except Exception:
        return ActionResult(
            ok=False,
            message="Hotkey simulation requires `pyautogui` and desktop accessibility permission.",
        )


def register_input_actions(reg: ActionRegistry) -> None:
    reg.register("type_text", _type_text)
    reg.register("press_hotkey", _press_hotkey)
