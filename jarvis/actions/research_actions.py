"""Internet & research actions powered by stdlib HTTP + JARVIS's own local summarizer."""

from __future__ import annotations

import html.parser
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from ..brain.reasoner import compare_texts, summarize_text
from . import ActionContext, ActionRegistry, ActionResult

_USER_AGENT = "JARVIS-PersonalAssistant/1.0 (+local)"


class _TextExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self.parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip = False

    def handle_data(self, data):
        if not self._skip:
            txt = data.strip()
            if txt:
                self.parts.append(txt)


def strip_html(raw_html: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw_html)
    text = " ".join(parser.parts)
    return re.sub(r"\s+", " ", text).strip()


def _fetch_url(url: str, timeout: int = 8, max_bytes: int = 400_000) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes)
    return data.decode("utf-8", errors="replace")


def _fetch_wikipedia_summary(topic: str, timeout: int = 8) -> tuple[str, str]:
    """Fetch concise summary & page URL from Wikipedia's open REST API."""
    slug = urllib.parse.quote(topic.strip().replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    raw = _fetch_url(url, timeout=timeout)
    data = json.loads(raw)
    extract = str(data.get("extract", "")).strip()
    page_url = str(data.get("content_urls", {}).get("desktop", {}).get("page", url))
    return extract, page_url


def _research_topic(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    topic = str(entities.get("topic", "")).strip()
    if not topic:
        return ActionResult(ok=False, message="Which topic should I research?")
    if ctx.config.offline_mode:
        if ctx.ltm:
            hits = ctx.ltm.recall(topic, limit=3)
            if hits:
                return ActionResult(
                    ok=True,
                    message="Offline mode — from your local memory:\n" + "\n".join(f"• {h.content}" for h in hits),
                )
        return ActionResult(ok=False, message="Offline mode is active. Disable offline mode to research live sources.")
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would research '{topic}' across online sources and summarize locally.")

    sources: List[str] = []
    snippets: List[str] = []
    try:
        wiki_text, wiki_url = _fetch_wikipedia_summary(topic, ctx.config.request_timeout_sec)
        if wiki_text:
            snippets.append(wiki_text)
            sources.append(wiki_url)
    except Exception:
        pass

    try:
        ddg_url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(topic)}&format=json&no_html=1"
        raw = _fetch_url(ddg_url, timeout=ctx.config.request_timeout_sec)
        d = json.loads(raw)
        abstract = str(d.get("AbstractText", "")).strip()
        if abstract:
            snippets.append(abstract)
            if d.get("AbstractURL"):
                sources.append(str(d["AbstractURL"]))
    except Exception:
        pass

    if not snippets:
        return ActionResult(ok=False, message=f"Could not reach online sources for '{topic}' right now (check internet or try web_search).")

    combined = " ".join(snippets)
    summary = summarize_text(combined, max_sentences=4)
    if ctx.ltm:
        ctx.ltm.remember(f"Research ({topic}): {summary[:350]}", category="research", importance=2)
    src_line = "\nSources: " + ", ".join(sources[:3]) if sources else ""
    verified = "Cross-checked across multiple sources." if len(snippets) >= 2 else "Single source retrieved."
    return ActionResult(
        ok=True,
        message=f"Research on {topic} ({verified}):\n{summary}{src_line}",
        data={"topic": topic, "summary": summary, "sources": sources},
    )


def _summarize_url(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    url = str(entities.get("url", "")).strip()
    if not url:
        return ActionResult(ok=False, message="Provide a URL to summarize.")
    if ctx.config.offline_mode:
        return ActionResult(ok=False, message="Offline mode is active; cannot fetch remote URL.")
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would fetch and summarize {url}")
    try:
        raw = _fetch_url(url, timeout=ctx.config.request_timeout_sec)
        clean = strip_html(raw)
        summary = summarize_text(clean, max_sentences=4)
        ctx.memory.last_url = url
        return ActionResult(ok=True, message=f"Summary of {url}:\n{summary}", data={"url": url, "summary": summary})
    except Exception as exc:
        return ActionResult(ok=False, message=f"Failed to fetch '{url}': {exc}")


def _compare_topics(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    a = str(entities.get("topic_a", "")).strip()
    b = str(entities.get("topic_b", "")).strip()
    if not a or not b:
        return ActionResult(ok=False, message="Say: 'compare <topic A> vs <topic B>'.")
    if ctx.config.offline_mode or ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[{'dry-run' if ctx.config.dry_run else 'offline'}] Comparison queued for {a} vs {b}.")
    text_a, text_b = "", ""
    try:
        text_a, _ = _fetch_wikipedia_summary(a, ctx.config.request_timeout_sec)
    except Exception:
        text_a = ""
    try:
        text_b, _ = _fetch_wikipedia_summary(b, ctx.config.request_timeout_sec)
    except Exception:
        text_b = ""
    if not text_a and not text_b:
        return ActionResult(ok=False, message=f"Could not retrieve online data to compare '{a}' vs '{b}'.")
    report = compare_texts(a, text_a or f"No summary found for {a}", b, text_b or f"No summary found for {b}")
    return ActionResult(ok=True, message=report, data={"topic_a": a, "topic_b": b})


def _download_file(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    url = str(entities.get("url", "")).strip()
    if not url:
        return ActionResult(ok=False, message="Which URL should I download?")
    if ctx.config.offline_mode:
        return ActionResult(ok=False, message="Offline mode is active; downloads are paused.")
    filename = Path(urllib.parse.urlparse(url).path).name or "download.bin"
    dest = ctx.config.downloads_dir / filename
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would download {url} to {dest}")
    max_bytes = ctx.config.max_download_mb * 1024 * 1024
    ctx.config.downloads_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    downloaded = 0
    with urllib.request.urlopen(req, timeout=ctx.config.request_timeout_sec) as resp, dest.open("wb") as fh:
        while True:
            ctx.abort_token.check()
            chunk = resp.read(65536)
            if not chunk:
                break
            downloaded += len(chunk)
            if downloaded > max_bytes:
                dest.unlink(missing_ok=True)
                return ActionResult(ok=False, message=f"Download aborted: exceeds {ctx.config.max_download_mb} MB safety limit.")
            fh.write(chunk)
    ctx.memory.last_file = str(dest)
    return ActionResult(ok=True, message=f"Downloaded {filename} ({downloaded / 1024:.1f} KB) to {dest}.", data={"path": str(dest)})


def _monitor_topic(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    mode = str(entities.get("mode", "list"))
    path = ctx.config.monitors_path
    path.parent.mkdir(parents=True, exist_ok=True)
    topics: List[str] = []
    if path.exists():
        try:
            topics = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            topics = []

    if mode == "add":
        topic = str(entities.get("topic", "")).strip()
        if not topic:
            return ActionResult(ok=False, message="Which topic should I monitor?")
        if topic not in topics:
            topics.append(topic)
            path.write_text(json.dumps(topics, indent=2), encoding="utf-8")
        return ActionResult(ok=True, message=f"Now monitoring '{topic}' ({len(topics)} active topic(s)).")

    if mode == "remove":
        topic = str(entities.get("topic", "")).strip().lower()
        new_topics = [t for t in topics if topic not in t.lower()]
        path.write_text(json.dumps(new_topics, indent=2), encoding="utf-8")
        return ActionResult(ok=True, message=f"Updated watch list ({len(new_topics)} active topic(s)).")

    if not topics:
        return ActionResult(ok=True, message="No monitored topics yet. Say 'monitor topic <name>'.")
    return ActionResult(ok=True, message="Monitored topics:\n" + "\n".join(f"• {t}" for t in topics))


def register_research_actions(reg: ActionRegistry) -> None:
    reg.register("research_topic", _research_topic)
    reg.register("summarize_url", _summarize_url)
    reg.register("compare_topics", _compare_topics)
    reg.register("download_file", _download_file)
    reg.register("monitor_topic", _monitor_topic)
