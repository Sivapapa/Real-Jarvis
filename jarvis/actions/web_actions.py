"""Web & browser actions: open_url, web_search, youtube_search."""

from __future__ import annotations

import urllib.parse
import webbrowser
from typing import Any, Dict

from . import ActionContext, ActionRegistry, ActionResult


def _open_url(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    url = str(entities.get("url", "")).strip()
    if not url:
        return ActionResult(ok=False, message="Which website should I open?")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    ctx.memory.last_url = url
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would open URL: {url}", data={"url": url})
    webbrowser.open(url)
    return ActionResult(ok=True, message=f"Opened {url}", data={"url": url})


def _web_search(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    query = str(entities.get("query", "")).strip()
    if not query:
        return ActionResult(ok=False, message="What should I search for?")
    url = f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
    ctx.memory.last_query = query
    ctx.memory.last_url = url
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would search web for: {query}", data={"url": url, "query": query})
    webbrowser.open(url)
    return ActionResult(ok=True, message=f"Searching Google for '{query}'.", data={"url": url, "query": query})


def _youtube_search(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    query = str(entities.get("query", "")).strip()
    if not query:
        return ActionResult(ok=False, message="What should I search on YouTube?")
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}"
    ctx.memory.last_query = query
    ctx.memory.last_url = url
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would search YouTube for: {query}", data={"url": url, "query": query})
    webbrowser.open(url)
    return ActionResult(ok=True, message=f"Searching YouTube for '{query}'.", data={"url": url, "query": query})


def register_web_actions(reg: ActionRegistry) -> None:
    reg.register("open_url", _open_url)
    reg.register("web_search", _web_search)
    reg.register("youtube_search", _youtube_search)
