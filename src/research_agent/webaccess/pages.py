"""Reading one page or PDF as text."""

from __future__ import annotations

import io
import logging
import math
import re
import time
from urllib.parse import urljoin

from research_agent.dataagent import fetch
from research_agent.mail.messages import html_to_text

MAX_BYTES = 15_000_000
MAX_PDF_PAGES = 80
PDF_SECONDS = 40            # a long scan on the Pi must not hold a worker for minutes
MAX_TEXT = 1_500_000        # kept in the cache (a 10-K runs past 400,000); the model gets a window of it
WINDOW = 6000
SNIPPET = 500
MAX_LINKS = 25

LINK = re.compile(r"""<a\b[^>]*?href\s*=\s*["']([^"'#]+)[^>]*>(.*?)</a>""", re.I | re.S)
USEFUL = re.compile(r"\.pdf(\?|$)|annual|quarter|result|earning|investor|presentation|transcript|press|filing|"
                    r"announce|circular|release|report", re.I)
logging.getLogger("pypdf").setLevel(logging.ERROR)     # it warns about every slightly odd PDF


def read(url: str, check_host) -> dict:
    """Download and extract. Returns {url, title, text, links, format}; raises fetch.FetchError."""
    try:
        raw, ctype, final = fetch.get(url, max_bytes=MAX_BYTES, check_host=check_host)
    except fetch.FetchError as e:
        if "MB" in str(e):
            raise fetch.FetchError(f"{e}; open the main document instead (for SEC, the .htm file in the filing's "
                                   "folder, not the full-submission .txt)") from None
        raise
    if raw[:1024].lstrip().startswith(b"%PDF"):
        text, note = pdf_text(raw)
        return {"url": final, "title": "", "text": text[:MAX_TEXT], "links": [], "format": "pdf", "note": note}
    if b"\x00" in raw[:1000] or not re.search(r"html|text|xml|json|^$", ctype):
        raise fetch.FetchError(f"not a page or PDF ({ctype or 'unknown type'})")
    m = re.search(r"charset=([\w-]+)", ctype)
    try:
        body = raw.decode(m.group(1) if m else "utf-8", errors="replace")
    except LookupError:
        body = raw.decode("utf-8", errors="replace")
    if "html" not in ctype and not re.search(r"<html|<!doctype html", body[:2000], re.I):
        return {"url": final, "title": "", "text": body[:MAX_TEXT], "links": [], "format": "text", "note": ""}
    body = _no_xbrl_header(body)
    t = re.search(r"<title[^>]*>(.*?)</title>", body, re.I | re.S)
    return {"url": final, "title": html_to_text(t.group(1))[:200] if t else "", "text": html_to_text(body)[:MAX_TEXT],
            "links": _links(body, final), "format": "html", "note": ""}


def _no_xbrl_header(body: str) -> str:
    """Inline XBRL filings start with a long block of hidden tag values."""
    return re.sub(r"(?is)<ix:header\b.*?</ix:header>", "", body)


def html_text(body: str) -> str:
    return html_to_text(_no_xbrl_header(body))[:MAX_TEXT]


def _links(body: str, base: str) -> list[dict]:
    out: dict[str, str] = {}
    for href, label in LINK.findall(body):
        label = html_to_text(label)[:100]
        u = urljoin(base, href.strip().replace("&amp;", "&"))
        if u.startswith("http") and u not in out and USEFUL.search(f"{u} {label}"):
            out[u] = label
            if len(out) >= MAX_LINKS:
                break
    return [{"url": u, "label": t} for u, t in out.items()]


def pdf_text(raw: bytes) -> tuple[str, str]:
    from pypdf import PdfReader

    try:
        pages = PdfReader(io.BytesIO(raw)).pages
        n, t0, parts, size = len(pages), time.monotonic(), [], 0
        for i in range(min(n, MAX_PDF_PAGES)):
            if time.monotonic() - t0 > PDF_SECONDS or size > MAX_TEXT:
                break
            t = pages[i].extract_text() or ""
            parts.append(f"[page {i + 1}]\n{t}")
            size += len(t)
    except Exception as e:  # noqa: BLE001 - pypdf raises many types on damaged or locked files
        raise fetch.FetchError(f"can't read this PDF: {e.__class__.__name__}: {e}"[:200]) from None
    if size < 40 * max(1, len(parts)) and size < 400:
        raise fetch.FetchError(f"this PDF has no text layer (a scan of {n} pages)")
    return "\n".join(parts), "" if len(parts) == n else f"read the first {len(parts)} of {n} pages"


def _near(text: str, find: str) -> list[dict]:
    """Passages with most of the words of `find`, in any order, best first."""
    words = {w for w in re.findall(r"[a-z0-9]{3,}", find.lower()) if w not in ("the", "and", "for", "from", "with")}
    if len(words) < 2:
        return []
    low, need, scored = text.lower(), max(2, math.ceil(len(words) * 0.6)), []
    for at in range(0, len(low), SNIPPET):              # windows overlap, so a passage isn't cut in two
        w = low[at:at + SNIPPET * 3 // 2]
        n = sum(x in w for x in words)
        if n >= need:
            scored.append((-n, at))
    return [{"offset": at, "text": text[at:at + SNIPPET * 3 // 2]} for _, at in sorted(scored)[:5]]


def view(page: dict, find: str = "", offset: int = 0) -> dict:
    """The part of a page the model asked for: passages around `find`, or a window from offset."""
    text = page["text"]
    out = {"url": page["url"], "title": page["title"], "format": page["format"], "total_chars": len(text)}
    if page.get("note"):
        out["note"] = page["note"]
    if find.strip():
        hits, last = [], -SNIPPET
        pat = re.compile(r"\s+".join(re.escape(w) for w in find.split()), re.I)
        for m in pat.finditer(text):
            if m.start() < last + SNIPPET:
                continue
            last = m.start()
            hits.append({"offset": m.start(), "text": text[max(0, m.start() - SNIPPET // 2):m.start() + SNIPPET]})
            if len(hits) >= 8:
                break
        if not hits:
            hits = _near(text, find)
            if hits:
                out["note"] = f"{find!r} isn't there word for word; these passages have most of its words"
        out["untrusted_text"] = hits
        if not hits:
            out["note"] = f"{find!r} isn't on this page; try other words, or read it from offset 0"
        return out
    offset = max(0, min(offset, len(text)))
    out["offset"], out["untrusted_text"] = offset, text[offset:offset + WINDOW]
    if offset + WINDOW < len(text):
        out["next_offset"] = offset + WINDOW
    if page["links"] and offset == 0:
        out["links"] = page["links"][:12]
    return out
