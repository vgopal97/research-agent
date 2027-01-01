"""Findings ledger arithmetic (design doc: convergence and quality). Pure code, no LLM.

A model only picks the strength bucket; code maps it to a likelihood ratio, enforces the
sample-size rules, counts each origin once, and caps the move per drop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# bucket -> likelihood ratio (midpoints of the design doc's ranges)
LR = {"strong": 3.5, "moderate_strong": 2.5, "moderate": 1.5, "weak": 1.2, "anecdotal": 1.0}
BUCKETS = tuple(LR)
MAX_MOVE_PER_DROP = 1.5
SETTLED_HIGH, SETTLED_LOW = 0.85, 0.15
SETTLED_MAX_MOVE, SETTLED_DROPS = 0.2, 2


def prob(log_odds: float) -> float:
    return 1 / (1 + math.exp(-log_odds))


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass
class Evidence:
    """One worker result as it bears on one claim."""
    direction: str          # supports | contradicts | inconclusive | blocked
    bucket: str
    origin: str             # same origin counts once (e.g. "price_stats:SBIN:2025" or a URL)
    kind: str               # quant | filings | news | sentiment | ...
    n_cases: int | None = None
    out_of_sample: bool = False
    evidence_ids: tuple[int, ...] = ()
    unverified: bool = False  # rests on web pages only: no database result or filing behind it
    stand_in: bool = False    # rests on something that only stands in for what the claim is about


UNVERIFIED_KIND = "web"       # ledger kind for such evidence; it never helps to settle a claim


def effective_bucket(e: Evidence) -> tuple[str, str | None]:
    """Apply the rubric's hard rules. Returns (bucket, reason if downgraded)."""
    why = None
    b = e.bucket if e.bucket in LR else "anecdotal"
    if e.n_cases is not None and e.n_cases < 20 and b in ("strong", "moderate_strong") and e.kind == "quant":
        return "anecdotal", f"only {e.n_cases} cases (<20)"
    if b == "strong" and not (e.n_cases is not None and e.n_cases >= 30 and e.out_of_sample):
        b, why = "moderate", "strong needs n >= 30 and an out-of-sample check"
    if e.stand_in and LR[b] > LR["moderate"]:
        b, why = "moderate", "rests on a stand-in, not on the thing itself"
    if e.unverified and LR[b] > LR["weak"]:
        return "weak", "unverified web claim: no database result or filing confirms it"
    return b, why


@dataclass
class Update:
    before: float
    after: float
    raw_move: float
    capped: bool
    counted: list[dict]
    ignored: list[dict]


def update(log_odds: float, evidence: list[Evidence], seen_origins: set[str] = frozenset()) -> Update:
    """Log-odds update for one claim in one drop."""
    move, counted, ignored = 0.0, [], []
    seen = set(seen_origins)
    for e in evidence:
        if e.direction not in ("supports", "contradicts"):
            ignored.append({"origin": e.origin, "why": e.direction})
            continue
        if e.origin in seen:
            ignored.append({"origin": e.origin, "why": "same origin already counted"})
            continue
        seen.add(e.origin)
        b, why = effective_bucket(e)
        step = math.log(LR[b]) * (1 if e.direction == "supports" else -1)
        move += step
        counted.append({"origin": e.origin, "kind": e.kind, "bucket": b, "downgraded": why,
                        "direction": e.direction, "step": round(step, 4)})
    capped = abs(move) > MAX_MOVE_PER_DROP
    applied = max(-MAX_MOVE_PER_DROP, min(MAX_MOVE_PER_DROP, move))
    return Update(log_odds, log_odds + applied, move, capped, counted, ignored)


def is_settled(log_odds: float, history: list[float], kinds: set[str]) -> bool:
    """Above 0.85 or below 0.15, moved < 0.2 (probability) over the last 2 drops, 2+ kinds of evidence.
    `history` is the claim's log-odds after each drop, oldest first, including the current one."""
    p = prob(log_odds)
    kinds = kinds - {UNVERIFIED_KIND}
    if SETTLED_LOW <= p <= SETTLED_HIGH or len(kinds) < 2 or len(history) < SETTLED_DROPS + 1:
        return False
    recent = [prob(x) for x in history[-(SETTLED_DROPS + 1):]]
    return max(recent) - min(recent) < SETTLED_MAX_MOVE


def uncertainty(log_odds: float) -> float:
    """Binary entropy in bits: 1 at 50/50, 0 at certainty."""
    p = prob(log_odds)
    return -sum(x * math.log2(x) for x in (p, 1 - p) if x > 0)
