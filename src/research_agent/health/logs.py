"""Read the job logs (data/logs/*.log) and telemetry traces for the dashboard's log viewer.

Read-only, from the end of each file, with secrets masked before anything is shown.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from research_agent.engine import telemetry
from research_agent.health.redact import redact, secret_values

TAIL_BYTES = 2_000_000
LEVELS = {"all": None,
          "warning": re.compile(r"\b(WARNING|ERROR|CRITICAL)\b|Traceback|\berror\b|\bfailed\b", re.I),
          "error": re.compile(r"\b(ERROR|CRITICAL)\b|Traceback|\berror:|\bfailed\b", re.I)}


def log_dir() -> Path:
    return Path(os.environ.get("RA_LOG_DIR", "data/logs"))


def sources() -> list[dict]:
    d = log_dir()
    files = sorted(d.glob("*.log")) if d.exists() else []
    out = [{"name": f.name, "size": f.stat().st_size,
            "mtime": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).replace(tzinfo=None)} for f in files]
    out.append({"name": "traces", "size": None, "mtime": None})
    return out


def _safe_file(name: str) -> Path | None:
    """Only plain *.log names inside the log folder (no paths)."""
    if not re.fullmatch(r"[\w.\-]+\.log", name or ""):
        return None
    p = log_dir() / name
    return p if p.is_file() else None


def tail(path: Path, max_lines: int) -> list[str]:
    size = path.stat().st_size
    with open(path, "rb") as f:
        if size > TAIL_BYTES:
            f.seek(size - TAIL_BYTES)
            f.readline()   # drop the partial first line
        data = f.read()
    return data.decode("utf-8", "replace").splitlines()[-max_lines:]


def _matchers(q: str, topic: str, drop: str, service: str) -> list[re.Pattern]:
    ms = []
    if q:
        ms.append(re.compile(re.escape(q), re.I))
    if topic.isdigit():
        ms.append(re.compile(rf"\btopic[ _]?(?:id=)?{topic}\b", re.I))
    if drop.isdigit():
        ms.append(re.compile(rf"\bdrop[ _]?(?:id=)?{drop}\b", re.I))
    if service:
        from research_agent.health import apis

        ms.append(re.compile("|".join(re.escape(x) for x in {service, apis.label(service)}), re.I))
    return ms


def read_file(name: str, *, q: str = "", level: str = "all", topic: str = "", drop: str = "", service: str = "",
              n: int = 300) -> list[str] | None:
    p = _safe_file(name)
    if p is None:
        return None
    lv = LEVELS.get(level)
    ms = _matchers(q, topic, drop, service)
    secrets = secret_values()
    lines = tail(p, 50_000 if (ms or lv) else n)
    out = [ln for ln in lines if (lv is None or lv.search(ln)) and all(m.search(ln) for m in ms)]
    return [redact(ln, secrets) for ln in out[-n:]]


def read_traces(*, q: str = "", level: str = "all", topic: str = "", drop: str = "", service: str = "",
                n: int = 300, days: int = 7) -> list[dict]:
    rows = telemetry.read(days)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    secrets = secret_values()
    out = []
    for r in rows:
        if r.get("ts", "") < cutoff:
            continue
        if level != "all" and r.get("ok", True):
            continue
        if topic.isdigit() and str(r.get("topic_id")) != topic:
            continue
        if drop.isdigit() and str(r.get("drop_id")) != drop:
            continue
        if service and service not in (r.get("provider"), r.get("service")):
            continue
        text = redact(" ".join(f"{k}={v}" for k, v in r.items() if k not in ("ts", "kind")), secrets)
        if q and q.lower() not in text.lower():
            continue
        out.append({"ts": r.get("ts", ""), "kind": r.get("kind", ""), "ok": r.get("ok", True), "text": text})
    return out[-n:]
