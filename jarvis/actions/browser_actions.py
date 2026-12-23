"""Browser automation via optional Playwright (with graceful fallback)."""

from __future__ import annotations

import time
from typing import Any, Dict

from ..brain.reasoner import summarize_text
from . import ActionContext, ActionRegistry, ActionResult


def _browser_task(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    url = str(entities.get("url", "")).strip()
    mode = str(entities.get("mode", "extract"))
    if not url:
        return ActionResult(ok=False, message="Which URL should I automate in the browser?")
    if ctx.config.offline_mode:
        return ActionResult(ok=False, message="Offline mode is active; browser automation is paused.")
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would run Playwright '{mode}' on {url}")

    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception:
        return ActionResult(
            ok=False,
            message="Browser automation requires `playwright` (`pip install playwright && playwright install chromium`).",
        )

    ctx.abort_token.check()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(url, timeout=15000, wait_until="domcontentloaded")
            ctx.abort_token.check()
            ctx.memory.last_url = url
            title = page.title()

            if mode == "screenshot":
                out = ctx.config.downloads_dir / f"webpage_{int(time.time())}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(out))
                ctx.memory.last_file = str(out)
                return ActionResult(ok=True, message=f"Captured '{title}' to {out}", data={"path": str(out)})

            if mode == "headings":
                headings = page.eval_on_selector_all("h1, h2, h3", "els => els.map(e => e.innerText.trim()).filter(Boolean).slice(0, 12)")
                body = "\n".join(f"• {h}" for h in headings) or "(no headings found)"
                return ActionResult(ok=True, message=f"Headings from {title}:\n{body}", data={"headings": headings})

            text = page.inner_text("body")[:12000]
            summary = summarize_text(text, max_sentences=4)
            return ActionResult(ok=True, message=f"{title}:\n{summary}", data={"title": title, "summary": summary})
        finally:
            browser.close()


def register_browser_actions(reg: ActionRegistry) -> None:
    reg.register("browser_task", _browser_task)
