"""Mask secrets in text shown on the dashboard (log lines, error messages)."""

from __future__ import annotations

import os
import re

_SECRET_NAME = re.compile(r"(KEY|PASSWORD|SECRET|TOKEN|PASS)\b|_KEY|_TOKEN|_SECRET|_PASSWORD", re.I)
# key=value in URLs and log lines, Authorization headers, well-known key shapes
_PATTERNS = [
    re.compile(r"(?i)((?:api[_-]?key|apikey|access[_-]?token|token|key|password|secret)=)[^&\s\"'<>]+"),
    re.compile(r"(?i)(authorization:\s*(?:bearer|basic)\s+)\S+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),
    re.compile(r"()\bsk-[A-Za-z0-9_\-]{12,}"),
]


def secret_values() -> list[str]:
    """Values of environment variables whose names look like secrets (6+ characters)."""
    vals = [v for k, v in os.environ.items() if _SECRET_NAME.search(k) and v and len(v) >= 6]
    return sorted(set(vals), key=len, reverse=True)


def redact(text: str, values: list[str] | None = None) -> str:
    if not text:
        return text
    for v in secret_values() if values is None else values:
        text = text.replace(v, "***")
    for p in _PATTERNS:
        text = p.sub(lambda m: m.group(1) + "***", text)
    return text
