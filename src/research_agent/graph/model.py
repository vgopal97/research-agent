"""Vocabulary of the knowledge graph: node types, link types and what they may connect, name
normalisation, and the near-duplicate test. Pure code, no database."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

NODE_TYPES = ("theme", "driver", "indicator", "company", "source", "industry", "place", "policy")
# Research proposes meaning; the data agent adds data series and sources. Companies, industries and
# places only come from the seeding job, so a made-up company can't enter the graph.
RESEARCH_TYPES = ("theme", "driver", "indicator", "policy")
IDEAS = ("theme", "driver")

# link -> (allowed source types, allowed target types)
RELS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "drives": (("theme", "driver", "indicator", "policy", "industry", "company"),
               ("theme", "driver", "industry", "company")),
    "measures": (("indicator",), ("theme", "driver", "industry", "place", "company", "policy")),
    "exposed_to": (("company", "industry"), ("theme", "driver", "industry", "place", "policy", "company")),
    "evidenced_by": (("theme", "driver", "indicator", "company", "industry", "policy"), ("source",)),
    "supplier_of": (("company",), ("company",)),
    "competitor_of": (("company",), ("company",)),
    "part_of": (("company", "industry", "policy"), ("industry", "place")),       # backbone only
}
RESEARCH_RELS = ("drives", "measures", "exposed_to", "supplier_of", "customer_of", "competitor_of")
FACT_RELS = ("supplier_of", "customer_of", "competitor_of", "exposed_to")
DIRECTIONS = {"same": 1, "opposite": -1, "unclear": 0}
SCREENS = ("prices", "filings")        # origins of links code suggested: graph/screen.py, graph/pool.py
STRENGTHS = ("weak", "medium", "strong")
STATUSES = ("proposed", "tested", "confirmed", "archived")
RANK = {"archived": -1, "proposed": 0, "tested": 1, "confirmed": 2}

NEAR = 0.80            # flag as a possible duplicate
SAME = 0.92            # treat as the same idea when research proposes it

_SUFFIX = re.compile(
    r"\b(limited|ltd|incorporated|inc|corporation|corp|company|co|plc|nv|sa|ag|se|lp|llc|holdings?|"
    r"common stock|ordinary shares?|class [a-c]|american depositary (?:shares?|receipts?)|ads|adr)\b")
_STOP = {"the", "a", "an", "of", "in", "for", "and", "on", "level", "levels"}
_PLACES = {"us", "usa", "india", "indian", "american", "china", "chinese", "europe", "european", "eu", "uk",
           "japan", "japanese", "global", "domestic", "foreign", "rural", "urban"}
_OPPOSITES = [("import", "export"), ("rise", "fall"), ("rising", "falling"), ("high", "low"), ("higher", "lower"),
              ("hike", "cut"), ("up", "down"), ("inflow", "outflow"), ("supply", "demand"), ("buy", "sell"),
              ("long", "short"), ("growth", "decline"), ("tightening", "easing"), ("inflation", "deflation"),
              ("public", "private"), ("large", "small"), ("retail", "wholesale"), ("input", "output"),
              ("strong", "weak"), ("cost", "price"), ("price", "volume")]
_ORDER_WORDS = {"to", "from", "vs", "versus", "over", "against", "by", "per"}


def _ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9%]+", " ", s.replace("&", " and ").replace("'", "")).strip()


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def company_key(name: str) -> str:
    """'HDFC Bank Ltd.' and 'HDFC BANK LIMITED' -> 'hdfc bank'."""
    base = _ascii(name)
    out = re.sub(r"\s+", " ", _SUFFIX.sub(" ", base)).strip()
    return out or base


def direction_word(d: int) -> str:
    return {1: "same", -1: "opposite"}.get(d, "unclear")


def norm(name: str, type_: str = "") -> str:
    """The key two spellings of the same thing share. Word order is kept: 'US exports to India'
    and 'India exports to US' are different things."""
    if type_ == "company":
        return company_key(name)
    words = [_stem(w) for w in _ascii(name).split()]
    return " ".join(w for w in words if w not in _STOP) or _ascii(name)


def conflict(a: str, b: str) -> bool:
    """Keys that look alike but mean different things: other numbers, places or opposites."""
    x, y = set(a.split()), set(b.split())
    only_x, only_y = x - y, y - x
    diff = only_x | only_y
    if any(re.search(r"\d", w) for w in diff) or diff & _PLACES:
        return True
    return any((p in only_x and q in only_y) or (q in only_x and p in only_y) for p, q in _OPPOSITES)


def similarity(a: str, b: str) -> float:
    """0-1 for two normalised keys; 0 when they conflict."""
    if a == b:
        return 1.0
    if conflict(a, b):
        return 0.0
    x, y = a.split(), b.split()
    if sorted(x) == sorted(y):
        return NEAR if set(x) & _ORDER_WORDS else 1.0
    jac = len(set(x) & set(y)) / len(set(x) | set(y))
    return max(SequenceMatcher(None, a, b).ratio() if jac >= 0.3 else 0.0, jac)


def check_rel(rel: str, src_type: str, dst_type: str) -> str | None:
    """None if the link type may connect these node types, else why not."""
    if rel not in RELS:
        return f"unknown link type {rel!r}; use one of {', '.join(RELS)}"
    a, b = RELS[rel]
    if src_type not in a or dst_type not in b:
        return f"{rel} links {'/'.join(a)} to {'/'.join(b)}, not {src_type} to {dst_type}"
    return None
