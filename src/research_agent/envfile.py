"""Project settings file: a gitignored `.env` in the project folder, loaded when the package
is imported, so `ra` needs nothing in ~/.zshrc. See `.env.example` for every key.

Lookup: $RA_ENV_FILE if set, else `.env` in the current folder, else `.env` in the project
root. Variables already set in the shell win over the file. RA_NO_DOTENV=1 turns it off
(the tests do this).
"""

from __future__ import annotations

import os
import re
import stat
import sys
from pathlib import Path

LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse(text: str) -> dict[str, str]:
    out = {}
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        m = LINE.match(raw)
        if not m:
            continue
        key, val = m.group(1), m.group(2)
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
            if raw.strip().split("=", 1)[1].strip()[0] == '"':
                val = val.replace("\\n", "\n").replace('\\"', '"')
        else:
            val = "" if val.startswith("#") else re.sub(r"\s+#.*$", "", val)  # comments on unquoted values
        if val != "":
            out[key] = val  # empty placeholders are skipped
    return out


def find() -> Path | None:
    if os.environ.get("RA_ENV_FILE"):
        p = Path(os.environ["RA_ENV_FILE"]).expanduser()
        return p if p.is_file() else None
    for p in (Path.cwd() / ".env", PROJECT_ROOT / ".env"):
        if p.is_file():
            return p
    return None


def load() -> Path | None:
    if os.environ.get("RA_NO_DOTENV"):
        return None
    p = find()
    if p is None:
        return None
    try:
        values = parse(p.read_text())
    except OSError:
        return None
    for k, v in values.items():
        os.environ.setdefault(k, v)
    try:
        if os.name == "posix" and p.stat().st_mode & (stat.S_IRGRP | stat.S_IROTH):
            print(f"warning: {p} is readable by other users; run `chmod 600 {p}`", file=sys.stderr)
    except OSError:
        pass
    return p
