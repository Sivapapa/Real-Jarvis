"""Cross-platform OS actions (macOS, Windows, Linux): apps, volume, screenshot, clipboard, system info, power."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

from ..config import SYSTEM_OS
from . import ActionContext, ActionRegistry, ActionResult

MAC_APP_ALIASES: Dict[str, str] = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "settings": "System Settings",
    "file explorer": "Finder",
    "notepad": "TextEdit",
    "task manager": "Activity Monitor",
    "powershell": "Terminal",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
}

WIN_APP_ALIASES: Dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "file explorer": "explorer",
    "finder": "explorer",
    "terminal": "wt",
    "powershell": "powershell",
    "calculator": "calc",
    "notepad": "notepad",
    "textedit": "notepad",
    "paint": "mspaint",
    "settings": "ms-settings:",
    "task manager": "taskmgr",
    "activity monitor": "taskmgr",
    "word": "winword",
    "excel": "excel",
}


def _open_app(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    app = str(entities.get("app", "")).strip()
    if not app:
        return ActionResult(ok=False, message="Which application should I open?")

    ctx.memory.last_app = app
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would open application: {app}")

    low = app.lower()
    if SYSTEM_OS == "darwin":
        target = MAC_APP_ALIASES.get(low, app)
        proc = subprocess.run(["open", "-a", target], capture_output=True, text=True)
        if proc.returncode != 0:
            return ActionResult(ok=False, message=f"Could not open '{target}': {proc.stderr.strip()}")
        return ActionResult(ok=True, message=f"Opened {target}.")

    if SYSTEM_OS == "windows":
        target = WIN_APP_ALIASES.get(low, app)
        if target.endswith(":"):
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["cmd", "/c", "start", "", target], shell=False)
        return ActionResult(ok=True, message=f"Launched {target}.")

    # Linux fallback
    exe = shutil.which(low) or shutil.which(low.replace(" ", "-"))
    if exe:
        subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return ActionResult(ok=True, message=f"Launched {exe}.")
    return ActionResult(ok=False, message=f"Application '{app}' not found on PATH.")


def _set_volume(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    mode = str(entities.get("mode", "up"))
    level = entities.get("level")
    delta = int(entities.get("delta", 10))

    if ctx.config.dry_run:
        desc = f"set volume to {level}%" if mode == "set" else f"volume {mode}"
        return ActionResult(ok=True, message=f"[dry-run] Would adjust audio: {desc}")

    if SYSTEM_OS == "darwin":
        if mode == "mute":
            script = "set volume output muted true"
        elif mode == "unmute":
            script = "set volume output muted false"
        elif mode == "set":
            script = f"set volume output volume {int(level)}"
        else:
            sign = "+" if delta >= 0 else "-"
            script = f"set volume output volume ((output volume of (get volume settings)) {sign} {abs(delta)})"
        subprocess.run(["osascript", "-e", script], check=False)
        return ActionResult(ok=True, message=f"Volume updated ({mode}{' ' + str(level) + '%' if level is not None else ''}).")

    if SYSTEM_OS == "windows":
        # Uses PowerShell WScript.Shell SendKeys for zero-dependency volume control
        if mode == "mute" or mode == "unmute":
            key_code = 173
        elif mode == "up":
            key_code = 175
        elif mode == "down":
            key_code = 174
        else:
            return ActionResult(
                ok=True,
                message=f"Exact volume ({level}%) requires pycaw on Windows; try volume up/down/mute.",
            )
        repeats = 1 if mode in ("mute", "unmute") else 5
        ps = (
            f"$w = New-Object -ComObject WScript.Shell; "
            f"1..{repeats} | ForEach-Object {{ $w.SendKeys([char]{key_code}) }}"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=False)
        return ActionResult(ok=True, message=f"Volume adjusted ({mode}).")

    if shutil.which("pactl"):
        if mode == "mute":
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1"], check=False)
        elif mode == "unmute":
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], check=False)
        elif mode == "set":
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{int(level)}%"], check=False)
        else:
            sign = "+" if delta >= 0 else "-"
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{sign}{abs(delta)}%"], check=False)
        return ActionResult(ok=True, message=f"Volume updated ({mode}).")
    return ActionResult(ok=False, message="No audio controller (pactl/osascript/PowerShell) available.")


def _take_screenshot(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    out_dir = ctx.config.workspace_root / "Pictures" / "JARVIS"
    out_file = out_dir / f"screenshot_{int(time.time())}.png"
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would capture screenshot to {out_file}")

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import ImageGrab  # type: ignore
        img = ImageGrab.grab()
        img.save(out_file)
        ctx.memory.last_file = str(out_file)
        return ActionResult(ok=True, message=f"Saved screenshot to {out_file}", data={"path": str(out_file)})
    except Exception:
        pass

    if SYSTEM_OS == "darwin":
        subprocess.run(["screencapture", "-x", str(out_file)], check=False)
        if out_file.exists():
            ctx.memory.last_file = str(out_file)
            return ActionResult(ok=True, message=f"Saved screenshot to {out_file}", data={"path": str(out_file)})
    return ActionResult(
        ok=False,
        message="Screenshot unavailable in this environment (install Pillow on Windows/macOS).",
    )


def _clipboard_action(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    mode = str(entities.get("mode", "get"))
    text = str(entities.get("text", ""))
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Clipboard {mode} ({text[:40]})")

    if mode == "set":
        if SYSTEM_OS == "darwin":
            subprocess.run(["pbcopy"], input=text, text=True, check=False)
        elif SYSTEM_OS == "windows":
            subprocess.run(["clip"], input=text, text=True, check=False)
        elif shutil.which("xclip"):
            subprocess.run(["xclip", "-selection", "clipboard"], input=text, text=True, check=False)
        else:
            return ActionResult(ok=False, message="No clipboard utility found.")
        return ActionResult(ok=True, message=f"Copied to clipboard: {text[:60]}")

    if mode == "clear":
        return _clipboard_action({"mode": "set", "text": ""}, ctx)

    if SYSTEM_OS == "darwin":
        res = subprocess.run(["pbpaste"], capture_output=True, text=True)
        return ActionResult(ok=True, message=f"Clipboard: {res.stdout[:200] or '(empty)'}")
    if SYSTEM_OS == "windows":
        res = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Clipboard"], capture_output=True, text=True)
        return ActionResult(ok=True, message=f"Clipboard: {res.stdout.strip()[:200] or '(empty)'}")
    if shutil.which("xclip"):
        res = subprocess.run(["xclip", "-selection", "clipboard", "-o"], capture_output=True, text=True)
        return ActionResult(ok=True, message=f"Clipboard: {res.stdout[:200] or '(empty)'}")
    return ActionResult(ok=False, message="No clipboard utility found.")


def _system_info(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    usage = shutil.disk_usage(Path.home())
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    os_label = f"{platform.system()} {platform.release()}"
    cpus = os.cpu_count() or 1
    msg = f"{os_label} • {cpus} CPU cores • Disk free: {free_gb:.1f} GB / {total_gb:.1f} GB"
    return ActionResult(
        ok=True,
        message=msg,
        data={"os": os_label, "cpus": cpus, "disk_free_gb": round(free_gb, 1), "disk_total_gb": round(total_gb, 1)},
    )


def _power_control(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    mode = str(entities.get("mode", "lock")).lower()
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would execute power action: {mode}")

    if SYSTEM_OS == "darwin":
        cmds = {
            "lock": ["pmset", "displaysleepnow"],
            "sleep": ["pmset", "sleepnow"],
            "restart": ["osascript", "-e", 'tell app "System Events" to restart'],
            "shutdown": ["osascript", "-e", 'tell app "System Events" to shut down'],
            "logout": ["osascript", "-e", 'tell app "System Events" to log out'],
        }
    elif SYSTEM_OS == "windows":
        cmds = {
            "lock": ["rundll32.exe", "user32.dll,LockWorkStation"],
            "sleep": ["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"],
            "restart": ["shutdown", "/r", "/t", "5"],
            "shutdown": ["shutdown", "/s", "/t", "5"],
            "logout": ["shutdown", "/l"],
        }
    else:
        return ActionResult(ok=False, message=f"Power control '{mode}' is configured for macOS and Windows.")

    cmd = cmds.get(mode)
    if not cmd:
        return ActionResult(ok=False, message=f"Unsupported power action: {mode}")
    subprocess.Popen(cmd)
    return ActionResult(ok=True, message=f"Executing power action: {mode}.")


def register_os_actions(reg: ActionRegistry) -> None:
    reg.register("open_app", _open_app)
    reg.register("set_volume", _set_volume)
    reg.register("take_screenshot", _take_screenshot)
    reg.register("clipboard_action", _clipboard_action)
    reg.register("system_info", _system_info)
    reg.register("power_control", _power_control)
