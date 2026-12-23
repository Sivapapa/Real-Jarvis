"""Personal assistant & memory actions: tasks, goals, schedules, daily report, remember/recall, voice lock."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

from . import ActionContext, ActionRegistry, ActionResult


def _manage_tasks(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.ltm is None:
        return ActionResult(ok=False, message="Long-term memory DB not initialized.")
    mode = str(entities.get("mode", "list"))
    if mode == "add":
        title = str(entities.get("title", "")).strip()
        if not title:
            return ActionResult(ok=False, message="What task should I add?")
        tid = ctx.ltm.add_task(title)
        return ActionResult(ok=True, message=f"Added task #{tid}: {title}", data={"id": tid})
    if mode == "complete":
        title = str(entities.get("title", "")).strip()
        ok = ctx.ltm.complete_task(title)
        return ActionResult(ok=ok, message=f"Marked '{title}' done." if ok else f"No open task matching '{title}'.")
    tasks = ctx.ltm.list_tasks("open")
    if not tasks:
        return ActionResult(ok=True, message="No open tasks! You're all caught up.")
    lines = [f"#{t['id']} • {t['title']}" for t in tasks[:12]]
    return ActionResult(ok=True, message="Open tasks:\n" + "\n".join(lines), data={"tasks": tasks})


def _manage_goals(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.ltm is None:
        return ActionResult(ok=False, message="Long-term memory DB not initialized.")
    mode = str(entities.get("mode", "list"))
    if mode == "upsert":
        title = str(entities.get("title", "")).strip()
        pct = int(entities.get("progress", 0))
        if not title:
            return ActionResult(ok=False, message="Which goal should I track?")
        ctx.ltm.upsert_goal(title, progress=pct)
        return ActionResult(ok=True, message=f"Goal updated: {title} — {pct}% complete.")
    goals = ctx.ltm.list_goals()
    if not goals:
        return ActionResult(ok=True, message="No goals tracked yet. Say 'add goal <name> 20 percent'.")
    lines = [f"• {g['title']}: {g['progress']}%" for g in goals[:10]]
    return ActionResult(ok=True, message="Goals:\n" + "\n".join(lines), data={"goals": goals})


def _manage_schedule(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.ltm is None:
        return ActionResult(ok=False, message="Long-term memory DB not initialized.")
    mode = str(entities.get("mode", "list"))
    if mode == "add":
        title = str(entities.get("title", "")).strip()
        when = str(entities.get("when", "unscheduled")).strip()
        if not title:
            return ActionResult(ok=False, message="What event or date should I save?")
        ctx.ltm.add_event(title, when)
        ctx.ltm.remember(f"Schedule/date: {title} ({when})", category="event", importance=4)
        return ActionResult(ok=True, message=f"Saved to schedule: {title} — {when}.")
    events = ctx.ltm.list_events(12)
    if not events:
        return ActionResult(ok=True, message="Your schedule is clear.")
    lines = [f"• {e['title']} ({e['when_text']})" for e in events]
    return ActionResult(ok=True, message="Schedule & important dates:\n" + "\n".join(lines), data={"events": events})


def _daily_report(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.ltm is None:
        return ActionResult(ok=False, message="Long-term memory DB not initialized.")
    m, t, g, e = ctx.ltm.summary_stats()
    tasks = ctx.ltm.list_tasks("open")[:5]
    goals = ctx.ltm.list_goals()[:5]
    events = ctx.ltm.list_events(5)
    now = datetime.now().strftime("%A, %B %d %Y — %I:%M %p")
    lines = [
        f"JARVIS Daily Briefing ({now})",
        f"Owner: {ctx.config.owner_name} • Memories: {m} • Open tasks: {t} • Goals: {g} • Events: {e}",
    ]
    if tasks:
        lines.append("Tasks: " + "; ".join(x["title"] for x in tasks))
    if goals:
        lines.append("Goals: " + "; ".join(f"{x['title']} ({x['progress']}%)" for x in goals))
    if events:
        lines.append("Schedule: " + "; ".join(f"{x['title']} ({x['when_text']})" for x in events))
    return ActionResult(ok=True, message="\n".join(lines))


def _remember_fact(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.ltm is None:
        return ActionResult(ok=False, message="Long-term memory DB not initialized.")
    fact = str(entities.get("fact", "")).strip()
    if not fact:
        return ActionResult(ok=False, message="What should I remember?")
    mid = ctx.ltm.remember(fact, category="personal", importance=4)
    return ActionResult(ok=True, message=f"Remembered (#{mid}): {fact}")


def _recall_memory(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.ltm is None:
        return ActionResult(ok=False, message="Long-term memory DB not initialized.")
    query = str(entities.get("query", "")).strip()
    items = ctx.ltm.recall(query, limit=5)
    if not items:
        return ActionResult(ok=True, message=f"I don't have anything saved about '{query}' yet." if query else "Long-term memory is empty.")
    lines = [f"• {it.content}" for it in items]
    return ActionResult(ok=True, message="From long-term memory:\n" + "\n".join(lines), data={"count": len(items)})


def _voice_lock_control(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if ctx.voice_lock is None:
        return ActionResult(ok=True, message="Owner voice lock module not attached.")
    vl = ctx.voice_lock
    if entities.get("mode") == "enroll_hint":
        return ActionResult(
            ok=True,
            message="Click 'Voice ID' in the JARVIS HUD or run `python3 main.py --enroll-wav sample1.wav sample2.wav` to enroll your voiceprint.",
        )
    status = "ENROLLED & LOCKED" if (vl.enabled and vl.is_enrolled) else ("ENABLED (awaiting enrollment)" if vl.enabled else "DISABLED")
    return ActionResult(
        ok=True,
        message=(
            f"Owner Voice Lock: {status}\n"
            f"• Owner: {vl.owner_name} | Mode: {vl.mode} | Threshold: {vl.current_threshold() * 100:.1f}%\n"
            f"• Samples: {vl.profile.sample_count if vl.profile else 0} | Passphrase set: {'Yes' if vl.has_passphrase else 'No'}"
        ),
    )


def register_personal_actions(reg: ActionRegistry) -> None:
    reg.register("manage_tasks", _manage_tasks)
    reg.register("manage_goals", _manage_goals)
    reg.register("manage_schedule", _manage_schedule)
    reg.register("daily_report", _daily_report)
    reg.register("remember_fact", _remember_fact)
    reg.register("recall_memory", _recall_memory)
    reg.register("voice_lock_control", _voice_lock_control)
