"""Utility actions: safe AST math, abortable timers, notes, time, shell (confirmed), teach mode."""

from __future__ import annotations

import ast
import json
import math
import operator
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Dict, List

from . import ActionContext, ActionRegistry, ActionResult

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log10,
}


def safe_eval_math(expr: str) -> float:
    """Safely evaluate arithmetic expressions via Python's AST (no eval)."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large.")
            return float(_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return float(_UNARY_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    return _eval(tree)


def _calculate(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    expr = str(entities.get("expression", "")).strip()
    if not expr:
        return ActionResult(ok=False, message="Give me a math expression to calculate.")
    try:
        val = safe_eval_math(expr)
        formatted = str(int(val)) if val.is_integer() else f"{val:.6g}"
        return ActionResult(ok=True, message=f"{expr} = {formatted}", data={"result": val})
    except Exception as exc:
        return ActionResult(ok=False, message=f"Could not evaluate '{expr}': {exc}")


def _set_timer(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    seconds = int(entities.get("seconds", 60))
    label = str(entities.get("label", "Timer"))
    if seconds <= 0:
        return ActionResult(ok=False, message="Timer duration must be positive.")

    def _run_timer() -> None:
        aborted = ctx.abort_token.wait(timeout=float(seconds))
        if not aborted:
            ctx.notify(f"Timer finished ({seconds}s): {label}")

    if not ctx.config.dry_run:
        t = threading.Thread(target=_run_timer, daemon=True)
        t.start()

    if seconds >= 3600:
        human = f"{seconds // 3600}h {(seconds % 3600) // 60}m"
    elif seconds >= 60:
        human = f"{seconds // 60}m {seconds % 60}s" if seconds % 60 else f"{seconds // 60} min"
    else:
        human = f"{seconds}s"
    prefix = "[dry-run] " if ctx.config.dry_run else ""
    return ActionResult(ok=True, message=f"{prefix}Timer set for {human} ({label}).", data={"seconds": seconds})


def _manage_notes(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    mode = str(entities.get("mode", "list"))
    path = ctx.config.notes_path
    path.parent.mkdir(parents=True, exist_ok=True)
    notes: List[Dict[str, str]] = []
    if path.exists():
        try:
            notes = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            notes = []

    if mode == "clear":
        if not ctx.config.dry_run:
            path.write_text("[]", encoding="utf-8")
        return ActionResult(ok=True, message="Cleared all saved notes.")

    if mode == "add":
        text = str(entities.get("text", "")).strip()
        if not text:
            return ActionResult(ok=False, message="What should I write in the note?")
        notes.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "text": text})
        if not ctx.config.dry_run:
            path.write_text(json.dumps(notes, indent=2), encoding="utf-8")
        return ActionResult(ok=True, message=f"Saved note: \"{text}\" (total: {len(notes)}).", data={"count": len(notes)})

    if not notes:
        return ActionResult(ok=True, message="You have no saved notes yet.")
    lines = [f"{i + 1}. {n['text']}" for i, n in enumerate(notes[-10:])]
    return ActionResult(ok=True, message="Notes:\n" + "\n".join(lines), data={"notes": notes})


def _get_time(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    now = datetime.now()
    msg = now.strftime("%A, %B %d, %Y — %I:%M %p")
    return ActionResult(ok=True, message=msg)


def _run_shell(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    cmd = str(entities.get("command", "")).strip()
    if not cmd:
        return ActionResult(ok=False, message="No shell command provided.")
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would execute shell command: {cmd}")

    # Run with timeout and periodic abort-token polling
    proc = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(ctx.config.workspace_root),
    )
    deadline = time.monotonic() + 20.0
    while proc.poll() is None:
        if ctx.abort_token.is_triggered:
            proc.kill()
            return ActionResult(ok=False, message="Shell command killed by emergency stop.", data={"aborted": True})
        if time.monotonic() > deadline:
            proc.kill()
            return ActionResult(ok=False, message="Shell command timed out after 20s.")
        time.sleep(0.05)

    out = (proc.stdout.read() if proc.stdout else "").strip()
    err = (proc.stderr.read() if proc.stderr else "").strip()
    combined = out or err or f"(exit code {proc.returncode})"
    if len(combined) > 600:
        combined = combined[:597] + "..."
    return ActionResult(
        ok=(proc.returncode == 0),
        message=combined,
        data={"returncode": proc.returncode},
    )


def _teach_command(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    phrase = str(entities.get("phrase", "")).strip()
    target = str(entities.get("target", "")).strip()
    if not phrase or not target:
        return ActionResult(
            ok=False,
            message="Say: \"when I say <phrase> do <command>\" or use the Teach button in the HUD.",
        )
    if ctx.teach_callback is not None:
        return ctx.teach_callback(phrase, target)
    ctx.memory.set_macro(phrase, target)
    return ActionResult(ok=True, message=f"Learned! '{phrase}' → '{target}'.")


def _greeting_help(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    msg = (
        "Hi! I'm JARVIS — your local AI voice & text assistant. "
        "Try: 'open chrome', 'search for python tutorials', 'create a file called todo.txt', "
        "'calculate 25 times 4', 'set a timer for 5 minutes', 'take a note buy milk', "
        "'run command git status' (asks first), or 'when I say check mail do open gmail'. "
        "Press Esc twice anytime to emergency stop."
    )
    return ActionResult(ok=True, message=msg)


def _stop_cancel(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    ctx.abort_token.trigger("Stopped by voice/text command")
    return ActionResult(ok=True, message="Stopped.")


def register_utility_actions(reg: ActionRegistry) -> None:
    reg.register("calculate", _calculate)
    reg.register("set_timer", _set_timer)
    reg.register("manage_notes", _manage_notes)
    reg.register("get_time", _get_time)
    reg.register("run_shell", _run_shell)
    reg.register("teach_command", _teach_command)
    reg.register("greeting_help", _greeting_help)
    reg.register("stop_cancel", _stop_cancel)
