"""Local file and folder actions scoped to the user's configured workspace root."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Dict

from ..config import SYSTEM_OS
from . import ActionContext, ActionRegistry, ActionResult


def _resolve_target(raw_path: str, ctx: ActionContext, folder_hint: str = "") -> Path:
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return p
    if folder_hint:
        return (ctx.config.workspace_root / folder_hint / p).resolve()
    return (ctx.config.workspace_root / p).resolve()


def _create_file(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    raw = str(entities.get("path", "")).strip()
    content = str(entities.get("content", ""))
    folder_hint = str(entities.get("folder", ""))
    if not raw:
        return ActionResult(ok=False, message="Please specify a filename to create.")
    target = _resolve_target(raw, ctx, folder_hint=folder_hint)
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would write {target}", data={"path": str(target)})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    ctx.memory.last_file = str(target)
    return ActionResult(
        ok=True,
        message=f"Created {target.name} ({len(content)} chars) at {target}.",
        data={"path": str(target)},
    )


def _read_file(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    if entities.get("use_last") and ctx.memory.last_file:
        target = Path(ctx.memory.last_file)
    else:
        raw = str(entities.get("path", "")).strip()
        if not raw:
            return ActionResult(ok=False, message="Which file should I read?")
        target = _resolve_target(raw, ctx)
    if not target.exists():
        return ActionResult(ok=False, message=f"File not found: {target}")
    if target.is_dir():
        return ActionResult(ok=False, message=f"'{target}' is a directory, not a file.")
    text = target.read_text(encoding="utf-8", errors="replace")
    ctx.memory.last_file = str(target)
    preview = text[:500] + ("..." if len(text) > 500 else "")
    return ActionResult(
        ok=True,
        message=f"{target.name}:\n{preview or '(empty file)'}",
        data={"path": str(target), "content": text},
    )


def _list_files(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    folder = str(entities.get("folder", ".")).strip()
    target = _resolve_target(folder, ctx)
    if not target.exists() or not target.is_dir():
        return ActionResult(ok=False, message=f"Folder not found: {target}")
    entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    names = [f"{p.name}/" if p.is_dir() else p.name for p in entries[:25]]
    more = f" (+{len(entries) - 25} more)" if len(entries) > 25 else ""
    listing = ", ".join(names) if names else "(empty)"
    return ActionResult(
        ok=True,
        message=f"{target.name}: {listing}{more}",
        data={"folder": str(target), "count": len(entries), "items": names},
    )


def _find_files(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    pattern = str(entities.get("pattern", "*")).strip().lower()
    folder_hint = str(entities.get("folder", "")).strip()
    root = _resolve_target(folder_hint or ".", ctx)
    if not root.exists():
        return ActionResult(ok=False, message=f"Search root not found: {root}")

    matches: list[str] = []
    max_depth = 3
    root_parts = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        ctx.abort_token.check()
        cur = Path(dirpath)
        if len(cur.parts) - root_parts >= max_depth:
            dirnames[:] = []
        # Skip noisy hidden/system folders
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("node_modules", "__pycache__", ".venv")]
        for fn in filenames:
            low = fn.lower()
            matched = (
                low.endswith(pattern[1:]) if pattern.startswith("*.") else (pattern in low or pattern == "*")
            )
            if matched:
                matches.append(str(cur / fn))
                if len(matches) >= 15:
                    break
        if len(matches) >= 15:
            break

    if not matches:
        return ActionResult(ok=True, message=f"No files matching '{pattern}' found in {root}.", data={"matches": []})
    shown = "\n".join(matches[:8])
    return ActionResult(
        ok=True,
        message=f"Found {len(matches)} match(es):\n{shown}",
        data={"matches": matches},
    )


def _delete_file(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    raw = str(entities.get("path", "")).strip()
    if not raw:
        return ActionResult(ok=False, message="Which file should I delete?")
    target = _resolve_target(raw, ctx)
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would delete {target}", data={"path": str(target)})
    if not target.exists():
        return ActionResult(ok=False, message=f"File not found: {target}")
    if target.is_dir():
        return ActionResult(ok=False, message="Refusing to delete a whole directory automatically for safety.")
    target.unlink()
    return ActionResult(ok=True, message=f"Deleted {target}.", data={"path": str(target)})


def _open_folder(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    folder = str(entities.get("folder", ".")).strip()
    target = _resolve_target(folder, ctx)
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would open folder: {target}")
    if not target.exists():
        return ActionResult(ok=False, message=f"Folder not found: {target}")
    if SYSTEM_OS == "darwin":
        subprocess.Popen(["open", str(target)])
    elif SYSTEM_OS == "windows":
        os.startfile(str(target))  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return ActionResult(ok=True, message=f"Opened folder {target}.")


def register_file_actions(reg: ActionRegistry) -> None:
    reg.register("create_file", _create_file)
    reg.register("read_file", _read_file)
    reg.register("list_files", _list_files)
    reg.register("find_files", _find_files)
    reg.register("delete_file", _delete_file)
    reg.register("open_folder", _open_folder)
