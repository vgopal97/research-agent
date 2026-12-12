"""Traces of every model and tool call (design doc: telemetry through one wrapper each).

Written as JSON lines to data/traces/YYYY-MM-DD.jsonl (RA_TRACE_DIR to move, RA_NO_TRACE=1
to switch off), tagged with topic_id, drop_id, worker and role. `ra metrics` reads them.
Kept local and dependency-free; a Langfuse exporter can be added behind the same calls.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

_lock = threading.Lock()


def trace_dir() -> Path | None:
    if os.environ.get("RA_NO_TRACE"):
        return None
    return Path(os.environ.get("RA_TRACE_DIR", "data/traces"))


def emit(kind: str, **fields) -> None:
    d = trace_dir()
    if d is None:
        return
    now = datetime.now(timezone.utc)
    rec = {"ts": now.isoformat(timespec="milliseconds"), "kind": kind, **fields}
    line = json.dumps(rec, default=str) + "\n"
    try:
        d.mkdir(parents=True, exist_ok=True)
        with _lock, open(d / f"{now:%Y-%m-%d}.jsonl", "a") as f:
            f.write(line)
    except OSError:
        pass  # tracing must never break a drop


class Timer:
    def __enter__(self):
        self.t0 = time.monotonic()
        return self

    def __exit__(self, *exc):
        self.ms = int((time.monotonic() - self.t0) * 1000)
        return False


def read(days: int = 30) -> list[dict]:
    d = trace_dir()
    if d is None or not d.exists():
        return []
    files = sorted(d.glob("*.jsonl"))[-days:]
    out = []
    for f in files:
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out
