"""File & Document Intelligence: pure-Python DOCX/XLSX/CSV/MD/TXT reading, optional PDF, download organizer, format converter."""

from __future__ import annotations

import csv
import html
import json
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from ..brain.reasoner import summarize_text
from . import ActionContext, ActionRegistry, ActionResult

_CATEGORY_MAP = {
    "Documents": {".pdf", ".doc", ".docx", ".txt", ".md", ".rtf", ".odt", ".xlsx", ".xls", ".csv", ".pptx"},
    "Images": {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"},
    "Media": {".mp3", ".wav", ".flac", ".m4a", ".mp4", ".mkv", ".mov", ".avi"},
    "Archives": {".zip", ".tar", ".gz", ".rar", ".7z"},
    "Code": {".py", ".js", ".ts", ".kt", ".java", ".html", ".css", ".json", ".yaml", ".yml", ".sql"},
    "Installers": {".exe", ".msi", ".dmg", ".pkg", ".deb", ".apk"},
}


def read_docx_text(path: Path) -> str:
    """Extract plain text from a Word .docx file using pure Python stdlib."""
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: List[str] = []
    for p in root.iter():
        if p.tag.endswith("}p"):
            texts = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
            if texts:
                paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def read_xlsx_text(path: Path, max_rows: int = 40) -> str:
    """Extract cell text from an Excel .xlsx file using pure Python stdlib."""
    with zipfile.ZipFile(path, "r") as zf:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if si.tag.endswith("}si"):
                    shared.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
        sheet_names = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        if not sheet_names:
            return "(no worksheets found)"
        root = ET.fromstring(zf.read(sheet_names[0]))
        rows_out: List[str] = []
        for row in root.iter():
            if row.tag.endswith("}row"):
                cells: List[str] = []
                for c in row:
                    ctype = c.attrib.get("t", "")
                    val = ""
                    for child in c:
                        if child.tag.endswith("}v") and child.text:
                            val = shared[int(child.text)] if (ctype == "s" and child.text.isdigit() and int(child.text) < len(shared)) else child.text
                    cells.append(val)
                if any(cells):
                    rows_out.append(" | ".join(cells))
                if len(rows_out) >= max_rows:
                    break
        return "\n".join(rows_out)


def _read_document(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    raw = str(entities.get("path", "")).strip()
    if not raw and ctx.memory.last_file:
        raw = ctx.memory.last_file
    if not raw:
        return ActionResult(ok=False, message="Which document should I read?")
    p = Path(raw).expanduser()
    target = p if p.is_absolute() else (ctx.config.workspace_root / p).resolve()
    if not target.exists():
        return ActionResult(ok=False, message=f"Document not found: {target}")

    ext = target.suffix.lower()
    try:
        if ext == ".docx":
            text = read_docx_text(target)
        elif ext == ".xlsx":
            text = read_xlsx_text(target)
        elif ext == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore
                reader = PdfReader(str(target))
                text = "\n".join(page.extract_text() or "" for page in reader.pages[:25])
            except Exception:
                return ActionResult(ok=False, message="PDF extraction requires `pypdf` (`pip install pypdf`).")
        else:
            text = target.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return ActionResult(ok=False, message=f"Could not read '{target.name}': {exc}")

    ctx.memory.last_file = str(target)
    if entities.get("summarize") and len(text) > 220:
        out = f"Summary of {target.name}:\n{summarize_text(text, max_sentences=4)}"
    else:
        out = f"{target.name} ({len(text)} chars):\n{text[:700]}{'...' if len(text) > 700 else ''}"
    return ActionResult(ok=True, message=out, data={"path": str(target), "chars": len(text)})


def _organize_downloads(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    folder = ctx.config.workspace_root / "Downloads"
    if not folder.exists():
        folder = ctx.config.downloads_dir
    if not folder.exists():
        return ActionResult(ok=False, message="Downloads folder not found.")

    moved = 0
    plan: List[str] = []
    for item in list(folder.iterdir()):
        if not item.is_file() or item.name.startswith("."):
            continue
        ext = item.suffix.lower()
        category = "Other"
        for cat, exts in _CATEGORY_MAP.items():
            if ext in exts:
                category = cat
                break
        dest_dir = folder / category
        dest = dest_dir / item.name
        plan.append(f"{item.name} -> {category}/")
        if not ctx.config.dry_run:
            dest_dir.mkdir(exist_ok=True)
            shutil.move(str(item), str(dest))
        moved += 1

    if moved == 0:
        return ActionResult(ok=True, message=f"{folder} is already tidy (no loose files to sort).")
    prefix = "[dry-run] Would organize" if ctx.config.dry_run else "Organized"
    return ActionResult(ok=True, message=f"{prefix} {moved} file(s) in {folder.name}:\n" + "\n".join(plan[:10]), data={"moved": moved})


def _convert_file(entities: Dict[str, Any], ctx: ActionContext) -> ActionResult:
    src_raw = str(entities.get("source", "")).strip()
    target_fmt = str(entities.get("target_format", "")).strip().lower()
    if not src_raw or not target_fmt:
        return ActionResult(ok=False, message="Say: 'convert data.csv to json' or 'convert notes.md to html'.")
    src = Path(src_raw).expanduser()
    src = src if src.is_absolute() else (ctx.config.workspace_root / src).resolve()
    if not src.exists():
        return ActionResult(ok=False, message=f"Source file not found: {src}")

    dest = src.with_suffix(f".{target_fmt}")
    src_fmt = src.suffix.lower().lstrip(".")
    if ctx.config.dry_run:
        return ActionResult(ok=True, message=f"[dry-run] Would convert {src.name} -> {dest.name}")

    try:
        if src_fmt == "csv" and target_fmt == "json":
            with src.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            dest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        elif src_fmt == "json" and target_fmt == "csv":
            rows = json.loads(src.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not rows:
                return ActionResult(ok=False, message="JSON must be a non-empty list of objects to convert to CSV.")
            keys = list(rows[0].keys())
            with dest.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
        elif src_fmt in ("md", "txt") and target_fmt == "html":
            lines = src.read_text(encoding="utf-8").splitlines()
            body = []
            for ln in lines:
                esc = html.escape(ln)
                if ln.startswith("# "):
                    body.append(f"<h1>{html.escape(ln[2:])}</h1>")
                elif ln.startswith("## "):
                    body.append(f"<h2>{html.escape(ln[3:])}</h2>")
                elif esc.strip():
                    body.append(f"<p>{esc}</p>")
            dest.write_text(f"<!doctype html><html><body>{''.join(body)}</body></html>\n", encoding="utf-8")
        elif src_fmt == "txt" and target_fmt == "json":
            lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
            dest.write_text(json.dumps({"lines": lines}, indent=2), encoding="utf-8")
        else:
            return ActionResult(ok=False, message=f"Conversion {src_fmt} -> {target_fmt} not supported yet.")
    except Exception as exc:
        return ActionResult(ok=False, message=f"Conversion failed: {exc}")

    ctx.memory.last_file = str(dest)
    return ActionResult(ok=True, message=f"Converted {src.name} -> {dest.name}.", data={"path": str(dest)})


def register_doc_actions(reg: ActionRegistry) -> None:
    reg.register("read_document", _read_document)
    reg.register("organize_downloads", _organize_downloads)
    reg.register("convert_file", _convert_file)
