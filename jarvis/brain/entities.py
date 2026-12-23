"""Deterministic slot & entity extractor paired with the neural intent classifier.

Extracts structured parameters (app name, URL, search query, file path,
content, hotkey combo, volume target/delta, math expression, timer duration,
note text, shell command, power action, teach phrase/command) from natural
voice or typed utterances.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

KNOWN_SITES: Dict[str, str] = {
    "gmail": "https://mail.google.com",
    "mail": "https://mail.google.com",
    "inbox": "https://mail.google.com",
    "youtube": "https://www.youtube.com",
    "github": "https://github.com",
    "google": "https://www.google.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://www.wikipedia.org",
    "linkedin": "https://www.linkedin.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "notion": "https://www.notion.so",
    "figma": "https://www.figma.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.com",
    "hacker news": "https://news.ycombinator.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "openai": "https://openai.com",
    "maps": "https://maps.google.com",
}

NAMED_HOTKEYS: Dict[str, str] = {
    "copy": "ctrl+c",
    "paste": "ctrl+v",
    "cut": "ctrl+x",
    "undo": "ctrl+z",
    "redo": "ctrl+y",
    "select all": "ctrl+a",
    "save": "ctrl+s",
    "find": "ctrl+f",
    "new tab": "ctrl+t",
    "close tab": "ctrl+w",
    "close this tab": "ctrl+w",
    "close the tab": "ctrl+w",
    "close window": "alt+f4",
    "close this window": "alt+f4",
    "close the window": "alt+f4",
    "switch window": "alt+tab",
    "refresh": "ctrl+r",
    "reload": "ctrl+r",
    "zoom in": "ctrl+=",
    "zoom out": "ctrl+-",
    "enter": "enter",
    "return": "enter",
    "spacebar": "space",
    "space": "space",
    "tab": "tab",
    "escape": "esc",
    "backspace": "backspace",
}

WORD_NUMBERS: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

KNOWN_FOLDERS: Dict[str, str] = {
    "downloads": "Downloads",
    "download": "Downloads",
    "desktop": "Desktop",
    "documents": "Documents",
    "document": "Documents",
    "docs": "Documents",
    "pictures": "Pictures",
    "photos": "Pictures",
    "music": "Music",
    "videos": "Videos",
    "home": ".",
}

_URL_RE = re.compile(
    r"(https?://[^\s]+|localhost:\d+(?:/[^\s]*)?|\b[a-z0-9\-]+(?:\.[a-z0-9\-]+)+(?:/[^\s]*)?)",
    re.IGNORECASE,
)
_FILE_NAME_RE = re.compile(r"([a-zA-Z0-9_\-\./\\]+\.[a-zA-Z0-9]{1,8})")


def _strip_prefix(text: str, patterns: list[str]) -> str:
    s = text.strip()
    for pat in patterns:
        m = re.match(pat, s, flags=re.IGNORECASE)
        if m:
            s = s[m.end() :].strip()
            break
    return s.strip(" .,!?\"'")


def _replace_number_words(text: str) -> str:
    """Convert simple spoken numbers ('twenty five') to digits ('25')."""
    tokens = text.lower().split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        w = tokens[i]
        if w in WORD_NUMBERS:
            val = WORD_NUMBERS[w]
            if i + 1 < len(tokens) and tokens[i + 1] in WORD_NUMBERS and val >= 20 and WORD_NUMBERS[tokens[i + 1]] < 10:
                val += WORD_NUMBERS[tokens[i + 1]]
                i += 1
            out.append(str(val))
        else:
            out.append(w)
        i += 1
    return " ".join(out)


def extract_entities(intent: str, text: str) -> Dict[str, Any]:
    """Extract structured arguments for the predicted intent."""
    raw = text.strip()
    low = raw.lower()
    slots: Dict[str, Any] = {}

    if intent == "open_app":
        app = _strip_prefix(
            raw,
            [
                r"^(?:hey\s+jarvis[,\s]+)?(?:can\s+you\s+|please\s+)?",
                r"^(?:open|launch|start|run|bring\s+up|fire\s+up)\s+(?:the\s+|my\s+)?",
            ],
        )
        # Apply second strip if polite prefix was matched first
        app = _strip_prefix(
            app,
            [r"^(?:open|launch|start|run|bring\s+up|fire\s+up)\s+(?:the\s+|my\s+)?"],
        )
        app = re.sub(r"\s+app(?:lication)?$", "", app, flags=re.IGNORECASE).strip()
        slots["app"] = app

    elif intent == "open_url":
        m = _URL_RE.search(raw)
        if m:
            url = m.group(1)
            if not url.startswith(("http://", "https://")):
                url = "https://" + url if not url.startswith("localhost") else "http://" + url
            slots["url"] = url
        else:
            for name, url in KNOWN_SITES.items():
                if name in low:
                    slots["url"] = url
                    break
            if "url" not in slots:
                cleaned = _strip_prefix(
                    raw,
                    [r"^(?:please\s+)?(?:open|go\s+to|visit|navigate\s+to|take\s+me\s+to|browse\s+to|pull\s+up|load|check|launch)\s+(?:my\s+|the\s+)?"],
                )
                slots["url"] = cleaned

    elif intent == "web_search":
        q = _strip_prefix(
            raw,
            [r"^(?:can\s+you\s+|please\s+)?(?:search\s+(?:the\s+web\s+|online\s+)?(?:for|about)?|google|look\s+up|find\s+(?:out|information\s+about)|query\s+(?:the\s+web\s+)?for)\s+"],
        )
        slots["query"] = q or raw

    elif intent == "youtube_search":
        q = raw
        q = re.sub(r"^(?:please\s+)?(?:open\s+youtube\s+and\s+)?", "", q, flags=re.IGNORECASE)
        q = re.sub(r"\b(?:on|from|in)\s+youtube\b", "", q, flags=re.IGNORECASE)
        q = _strip_prefix(
            q,
            [r"^(?:search\s+(?:youtube|videos)\s+(?:for)?|youtube\s+(?:search|tutorials?)\s*(?:for)?|play|find(?:\s+a\s+video\s+(?:on|about))?|watch|show\s+me\s+videos\s+(?:about|for)|look\s+up)\s+"],
        )
        slots["query"] = q.strip() or raw

    elif intent == "create_file":
        content = ""
        m_content = re.search(r"\b(?:with|saying|containing)\s+(.+)$", raw, flags=re.IGNORECASE)
        if m_content:
            content = m_content.group(1).strip()
        m_into = re.search(r"\bwrite\s+(.+?)\s+into\s+([^\s]+)$", raw, flags=re.IGNORECASE)
        if m_into:
            content = m_into.group(1).strip()
            slots["path"] = m_into.group(2).strip()
        else:
            m_file = _FILE_NAME_RE.search(raw)
            if m_file:
                slots["path"] = m_file.group(1)
            else:
                m_named = re.search(r"\b(?:called|named)\s+([a-zA-Z0-9_\-\.]+)", raw, flags=re.IGNORECASE)
                if m_named:
                    slots["path"] = m_named.group(1)
        if "desktop" in low and "path" in slots and "/" not in slots["path"] and "\\" not in slots["path"]:
            slots["folder"] = "Desktop"
        slots["content"] = content

    elif intent in ("read_file", "delete_file"):
        m_file = _FILE_NAME_RE.search(raw)
        if m_file:
            slots["path"] = m_file.group(1)
        elif "last file" in low:
            slots["use_last"] = True
        else:
            target = _strip_prefix(
                raw,
                [r"^(?:please\s+)?(?:read|open\s+and\s+read|display|show|cat|print|preview|inspect|view|delete|remove|erase|trash|clear\s+out|get\s+rid\s+of)\s+(?:contents?\s+of\s+|the\s+file\s+|file\s+|my\s+)?"],
            )
            slots["path"] = target

    elif intent == "list_files":
        folder = "."
        for key, val in KNOWN_FOLDERS.items():
            if key in low:
                folder = val
                break
        m_in = re.search(r"\b(?:in|inside|of)\s+([a-zA-Z0-9_\-/\\\.~]+)", raw, flags=re.IGNORECASE)
        if folder == "." and m_in:
            candidate = m_in.group(1).strip()
            if candidate.lower() not in ("this", "current", "the", "my"):
                folder = candidate
        slots["folder"] = folder

    elif intent == "find_files":
        q = _strip_prefix(
            raw,
            [r"^(?:please\s+)?(?:find|search(?:\s+my\s+computer|\s+downloads|\s+desktop)?\s+(?:for)?|locate|where\s+is|where\s+did\s+i\s+save|look\s+for)\s+(?:all\s+|every\s+|my\s+|files?\s+(?:named|matching|called)\s+|file\s+)?"],
        )
        for ext in ("pdf", "python", "py", "markdown", "md", "zip", "png", "jpg", "txt", "json", "csv"):
            if q.lower().startswith(ext + " file"):
                ext_map = {"python": ".py", "markdown": ".md"}
                slots["pattern"] = "*" + ext_map.get(ext, f".{ext}")
                break
        if "pattern" not in slots:
            slots["pattern"] = q.strip() or "*"
        if "downloads" in low:
            slots["folder"] = "Downloads"
        elif "desktop" in low:
            slots["folder"] = "Desktop"

    elif intent == "open_folder":
        folder = "."
        for key, val in KNOWN_FOLDERS.items():
            if key in low:
                folder = val
                break
        if folder == "." and "workspace" in low:
            folder = "."
        elif folder == "." and "project" in low:
            folder = "."
        slots["folder"] = folder

    elif intent == "type_text":
        txt = _strip_prefix(
            raw,
            [r"^(?:please\s+)?(?:type(?:\s+out|\s+this)?|dictate|write(?:\s+the\s+text|\s+out)?|enter(?:\s+text)?|insert(?:\s+text)?)\s+"],
        )
        slots["text"] = txt

    elif intent == "press_hotkey":
        combo = None
        for name, keys in sorted(NAMED_HOTKEYS.items(), key=lambda x: len(x[0]), reverse=True):
            if name in low:
                combo = keys
                break
        if not combo:
            m_combo = re.search(
                r"(?:press|hit)\s+((?:ctrl|control|cmd|command|alt|option|shift|super|win)[\s\+\-]+[a-z0-9]+(?:\s*[\+\-]\s*[a-z0-9]+)*)",
                low,
            )
            if m_combo:
                combo = m_combo.group(1)
                combo = (
                    combo.replace("control", "ctrl")
                    .replace("command", "cmd")
                    .replace("option", "alt")
                    .replace("-", "+")
                )
                combo = re.sub(r"\s+", "+", combo.strip())
                combo = re.sub(r"\++", "+", combo)
        slots["hotkey"] = combo or _strip_prefix(raw, [r"^(?:press|hit)\s+"])

    elif intent == "set_volume":
        if "unmute" in low or "sound back on" in low:
            slots["mode"] = "unmute"
        elif "mute" in low or "silence" in low or "sound off" in low:
            slots["mode"] = "mute"
        elif any(k in low for k in ("up", "increase", "louder", "raise")):
            slots["mode"] = "up"
            slots["delta"] = 10
        elif any(k in low for k in ("down", "decrease", "lower", "quieter")):
            slots["mode"] = "down"
            slots["delta"] = -10
        elif "max" in low or "full" in low:
            slots["mode"] = "set"
            slots["level"] = 100
        else:
            m_num = re.search(r"\b(\d{1,3})\b", _replace_number_words(low))
            if m_num:
                slots["mode"] = "set"
                slots["level"] = max(0, min(100, int(m_num.group(1))))
            else:
                slots["mode"] = "up"
                slots["delta"] = 10

    elif intent == "clipboard_action":
        if "clear" in low or "empty" in low:
            slots["mode"] = "clear"
        elif "copy" in low or "put" in low or "save" in low:
            m_copy = re.search(r"\b(?:copy|put|save)\s+(.+?)\s+(?:to|on|into)\s+(?:the\s+|my\s+)?clipboard\b", raw, flags=re.IGNORECASE)
            slots["mode"] = "set"
            slots["text"] = m_copy.group(1).strip() if m_copy else ""
        else:
            slots["mode"] = "get"

    elif intent == "run_shell":
        cmd = _strip_prefix(
            raw,
            [r"^(?:please\s+)?(?:run|execute|shell|terminal)\s+(?:(?:terminal|bash|shell)\s+)?(?:command\s+)?"],
        )
        cmd = re.sub(r"\s+in\s+(?:the\s+)?terminal$", "", cmd, flags=re.IGNORECASE).strip()
        slots["command"] = cmd

    elif intent == "calculate":
        expr = _strip_prefix(
            raw,
            [r"^(?:calculate|compute|what\s+is|how\s+much\s+is|math|solve|evaluate)\s+"],
        )
        expr = _replace_number_words(expr)
        # Natural language math conversions
        expr = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:percent|%)\s+(?:of|tip\s+on)\s+(\d+(?:\.\d+)?)", r"((\1/100)*\2)", expr)
        expr = re.sub(r"\bsquare\s+root\s+of\s+(\d+(?:\.\d+)?)", r"sqrt(\1)", expr)
        expr = re.sub(r"\bsubtract\s+(\d+(?:\.\d+)?)\s+from\s+(\d+(?:\.\d+)?)", r"(\2-\1)", expr)
        expr = re.sub(r"\badd\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)", r"(\1+\2)", expr)
        expr = re.sub(r"\bmultiply\s+(\d+(?:\.\d+)?)\s+(?:by|and)\s+(\d+(?:\.\d+)?)", r"(\1*\2)", expr)
        expr = re.sub(r"\bdivide\s+(\d+(?:\.\d+)?)\s+by\s+(\d+(?:\.\d+)?)", r"(\1/\2)", expr)
        expr = expr.replace("to the power of", "**").replace("power of", "**")
        expr = expr.replace("times", "*").replace("multiplied by", "*")
        expr = expr.replace("divided by", "/").replace("over", "/")
        expr = expr.replace("plus", "+").replace("minus", "-")
        expr = expr.replace("x", "*") if re.search(r"\d\s*x\s*\d", expr) else expr
        slots["expression"] = expr.strip(" ?.!")

    elif intent == "set_timer":
        norm = _replace_number_words(low)
        total_sec = 0
        for m in re.finditer(r"(\d+)\s*(hour|hr|h|minute|min|m|second|sec|s)s?\b", norm):
            val = int(m.group(1))
            unit = m.group(2)
            if unit.startswith("h"):
                total_sec += val * 3600
            elif unit.startswith("m"):
                total_sec += val * 60
            else:
                total_sec += val
        m_label = re.search(r"\bto\s+(.+)$", raw, flags=re.IGNORECASE)
        slots["seconds"] = total_sec if total_sec > 0 else 60
        slots["label"] = m_label.group(1).strip() if m_label else "Timer"

    elif intent == "manage_notes":
        if any(k in low for k in ("clear", "delete all", "erase all")):
            slots["mode"] = "clear"
        elif any(k in low for k in ("show", "list", "read", "what are", "display")):
            slots["mode"] = "list"
        else:
            note = _strip_prefix(
                raw,
                [r"^(?:please\s+)?(?:take\s+a\s+note|save\s+(?:a\s+)?(?:note|reminder)|add\s+note|remember\s+to|jot\s+down|make\s+a\s+quick\s+note|note\s+down)\s+"],
            )
            slots["mode"] = "add"
            slots["text"] = note

    elif intent == "power_control":
        if any(k in low for k in ("shutdown", "shut down", "power off", "turn off")):
            slots["mode"] = "shutdown"
        elif any(k in low for k in ("restart", "reboot")):
            slots["mode"] = "restart"
        elif any(k in low for k in ("sign out", "log out", "logout")):
            slots["mode"] = "logout"
        elif any(k in low for k in ("sleep", "suspend")):
            slots["mode"] = "sleep"
        else:
            slots["mode"] = "lock"

    elif intent == "teach_command":
        m = re.search(
            r"(?:when\s+i\s+say|teach(?:\s+command)?|remember\s+command)\s+['\"]?(.+?)['\"]?\s+(?:do|means|->|=>)\s+['\"]?(.+?)['\"]?$",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            slots["phrase"] = m.group(1).strip()
            slots["target"] = m.group(2).strip()

    elif intent == "research_topic":
        topic = _strip_prefix(
            raw,
            [r"^(?:please\s+)?(?:do\s+|deep\s+)?(?:research|investigate|verify\s+facts\s+about|find\s+latest\s+(?:information|updates)\s+on|check\s+latest\s+updates\s+on|tell\s+me\s+everything\s+about)\s+(?:on|about)?\s*"],
        )
        topic = re.sub(r"\s+from\s+(?:the\s+)?internet$", "", topic, flags=re.IGNORECASE).strip()
        slots["topic"] = topic or raw

    elif intent in ("summarize_url", "download_file", "browser_task"):
        m = _URL_RE.search(raw)
        if m:
            url = m.group(1)
            if not url.startswith(("http://", "https://")):
                url = "https://" + url if not url.startswith("localhost") else "http://" + url
            slots["url"] = url
        if intent == "browser_task":
            if "screenshot" in low:
                slots["mode"] = "screenshot"
            elif "heading" in low:
                slots["mode"] = "headings"
            else:
                slots["mode"] = "extract"

    elif intent == "compare_topics":
        m = re.search(
            r"(?:compare|difference\s+between|which\s+is\s+better)\s+(.+?)\s+(?:vs\.?|versus|and)\s+(.+?)(?:\?|$)",
            raw,
            flags=re.IGNORECASE,
        )
        if m:
            slots["topic_a"] = m.group(1).strip()
            slots["topic_b"] = m.group(2).strip()

    elif intent == "monitor_topic":
        if any(k in low for k in ("show", "list")):
            slots["mode"] = "list"
        elif any(k in low for k in ("stop", "remove", "unwatch")):
            slots["mode"] = "remove"
            slots["topic"] = _strip_prefix(raw, [r"^(?:stop\s+monitoring|remove|unwatch)\s+"])
        else:
            slots["mode"] = "add"
            slots["topic"] = _strip_prefix(
                raw,
                [r"^(?:please\s+)?(?:monitor|watch\s+updates\s+for|track|keep\s+an\s+eye\s+on|alert\s+me\s+on)\s+(?:topic\s+)?"],
            )

    elif intent == "read_document":
        m_file = _FILE_NAME_RE.search(raw)
        if m_file:
            slots["path"] = m_file.group(1)
        slots["summarize"] = "summar" in low or "analyz" in low

    elif intent == "convert_file":
        m = re.search(r"([a-zA-Z0-9_\-\./\\]+\.[a-zA-Z0-9]{1,6})\s+(?:to|as|into)\s+([a-zA-Z0-9]+)", raw, flags=re.IGNORECASE)
        if m:
            slots["source"] = m.group(1).strip()
            slots["target_format"] = m.group(2).strip().lower().lstrip(".")

    elif intent == "scaffold_project":
        if "android" in low:
            slots["template"] = "android"
        elif "fastapi" in low or "api" in low:
            slots["template"] = "fastapi"
        elif "web" in low or "site" in low or "html" in low:
            slots["template"] = "web"
        else:
            slots["template"] = "python"
        m_name = re.search(r"\b(?:called|named)\s+([a-zA-Z0-9_\-]+)", raw, flags=re.IGNORECASE)
        slots["name"] = m_name.group(1) if m_name else raw.split()[-1]

    elif intent == "git_action":
        if "log" in low or "commit" in low:
            slots["mode"] = "log"
        elif "diff" in low:
            slots["mode"] = "diff"
        elif "branch" in low:
            slots["mode"] = "branches"
        else:
            slots["mode"] = "status"

    elif intent == "debug_error":
        slots["error"] = _strip_prefix(
            raw,
            [r"^(?:please\s+)?(?:debug(?:\s+this\s+error)?|help\s+fix|explain|troubleshoot|why\s+am\s+i\s+getting)\s+"],
        )

    elif intent == "manage_tasks":
        if any(k in low for k in ("complete", "mark task done", "finish")):
            slots["mode"] = "complete"
            slots["title"] = _strip_prefix(raw, [r"^(?:complete\s+task|mark\s+task\s+done|finish\s+task)\s+"])
        elif any(k in low for k in ("show", "list", "what are", "pending")):
            slots["mode"] = "list"
        else:
            slots["mode"] = "add"
            slots["title"] = _strip_prefix(raw, [r"^(?:add\s+task|new\s+task|create\s+task)\s+"])

    elif intent == "manage_goals":
        if any(k in low for k in ("show", "list")):
            slots["mode"] = "list"
        else:
            slots["mode"] = "upsert"
            m_pct = re.search(r"(\d{1,3})\s*(?:percent|%)", low)
            slots["progress"] = int(m_pct.group(1)) if m_pct else 0
            title = _strip_prefix(raw, [r"^(?:add\s+goal|update\s+goal|track\s+goal)\s+"])
            title = re.sub(r"\s+(?:to\s+)?\d{1,3}\s*(?:percent|%).*$", "", title, flags=re.IGNORECASE).strip()
            slots["title"] = title

    elif intent == "manage_schedule":
        if any(k in low for k in ("show", "list", "what are", "upcoming")):
            slots["mode"] = "list"
        else:
            slots["mode"] = "add"
            body = _strip_prefix(raw, [r"^(?:add\s+event|schedule\s+(?:meeting\s+with|event)?|remember\s+important\s+date)\s+"])
            m_when = re.search(r"\b(on\s+[^,]+|tomorrow[^,]*|today[^,]*|next\s+[^,]+|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)$", body, flags=re.IGNORECASE)
            if m_when:
                slots["when"] = m_when.group(1).strip()
                slots["title"] = body[: m_when.start()].strip() or body
            else:
                slots["title"] = body
                slots["when"] = "unscheduled"

    elif intent == "remember_fact":
        slots["fact"] = _strip_prefix(
            raw,
            [r"^(?:please\s+)?(?:remember(?:\s+that)?|save\s+to\s+memory|keep\s+in\s+mind|memorize(?:\s+that)?)\s+"],
        )

    elif intent == "recall_memory":
        q = _strip_prefix(
            raw,
            [r"^(?:what\s+do\s+you\s+remember\s+about|recall|search\s+memory\s+for|check\s+your\s+memory\s+about|what\s+did\s+i\s+tell\s+you)\s*"],
        )
        slots["query"] = q if q.lower() not in ("me", "earlier", "") else ""

    elif intent == "voice_lock_control":
        slots["mode"] = "enroll_hint" if "enroll" in low else "status"

    return slots
