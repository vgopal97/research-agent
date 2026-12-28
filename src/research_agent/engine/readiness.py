"""Send when ready: after each research round, code decides whether the drop goes out.

Models judge the evidence; this module only reads the ledger and the clock. A round is sent
when at least one of these holds (and the minimum gap since the last drop has passed):
  - a claim moved `confidence_move_pts` or more since the last sent drop, or crossed 70% / 30%
  - a new claim starts at 70%+ or 30%-
  - a stakeholder question was covered by this round's research
  - first drop: every hypothesis was tested (none waiting on data) and at least one moved the ledger
It is also sent when the admin asked for it ("Run drop now"), when the topic has been silent
for `max_silent_days` (a short "nothing changed yet" drop), and for a first drop once
`first_drop_max_days` have passed since the topic started.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from research_agent.engine.ledger import UNVERIFIED_KIND, prob

HIGH, LOW = 0.7, 0.3
FORCED = ("admin", "max_silence", "first_drop_deadline")


def standing(p: float, kinds=()) -> str:
    """How far the write-up may take a claim. One that rests on web pages alone stays open."""
    if set(kinds) == {UNVERIFIED_KIND}:
        return "open"
    return "proven" if p >= HIGH else "disproved" if p <= LOW else "open"


@dataclass
class Decision:
    send: bool
    why: str                                  # one line, shown on the dashboard and in the audit log
    rule: str                                 # admin | material | question | first_drop | max_silence | ...
    material: list[dict] = field(default_factory=list)   # the claims that moved enough
    quiet: bool = False                       # sent only because of the silence limit


def last_sent_at(drops: list[dict]) -> datetime | None:
    return max((d["finished_at"] for d in drops if d["status"] == "done" and d["finished_at"]), default=None)


def changes_since(store, topic_id: int, since: datetime | None) -> list[dict]:
    """Each claim updated since the last sent drop: confidence then and now (code, from the ledger)."""
    history = store.ledger_history(topic_id)
    findings = {f["finding_id"]: f for f in store.findings(topic_id)}
    out = []
    for fid, f in findings.items():
        past = [h for h in history if h.get("finding_id") == fid]
        if not past or f["status"] == "dropped":
            continue
        before = [h for h in past if since is not None and h["at"] <= since]
        after = [h for h in past if since is None or h["at"] > since]
        if not after:
            continue
        base = before[-1]["log_odds"] if before else None
        out.append({"finding_id": fid, "claim": f["claim"], "status": f["status"],
                    "before": prob(base) if base is not None else None, "after": prob(f["log_odds"]),
                    "new": base is None})
    return out


def is_material(c: dict, move_pts: int) -> bool:
    a, b = c["after"], c["before"]
    if b is None:  # new claim: only a confident start is news
        return a >= HIGH or a <= LOW
    if abs(a - b) * 100 >= move_pts - 1e-9:
        return True
    return (b < HIGH <= a) or (b > LOW >= a) or (b >= HIGH > a) or (b <= LOW < a)


def decide(cfg: dict, *, trigger: str, now: datetime, topic_started: datetime, last_sent: datetime | None,
           changes: list[dict], questions_covered: list[int], untested: list[str], waiting_on_data: list[str],
           moved_this_round: int) -> Decision:
    if trigger == "admin":
        return Decision(True, "the admin asked for a drop", "admin")
    material = [c for c in changes if is_material(c, cfg["confidence_move_pts"])]
    if last_sent is None:
        age = (now - topic_started).total_seconds() / 86400
        if not untested and not waiting_on_data and moved_this_round:
            return Decision(True, "first drop: every planned hypothesis was tested", "first_drop", material)
        if age >= cfg["first_drop_max_days"]:
            return Decision(True, f"first drop: {age:.0f} day(s) since the topic started", "first_drop_deadline",
                            material)
        waits = waiting_on_data + untested
        return Decision(False, "first drop waits: " + (f"{', '.join(waits)} not tested yet" if waits else
                                                       "no claim moved yet"), "first_drop_wait")
    gap = (now - last_sent).total_seconds() / 86400
    if gap >= cfg["max_silent_days"]:
        return Decision(True, f"{gap:.0f} days since the last drop (limit {cfg['max_silent_days']})", "max_silence",
                        material, quiet=not material and not questions_covered)
    if gap < cfg["min_days_between_drops"]:
        if material or questions_covered:
            return Decision(False, f"ready, but the last drop was {gap:.1f} day(s) ago (minimum gap "
                                   f"{cfg['min_days_between_drops']:g}); it goes out after that", "min_gap", material)
        return Decision(False, "no material change", "nothing")
    if material:
        return Decision(True, "; ".join(_describe(c) for c in material[:3]), "material", material)
    if questions_covered:
        return Decision(True, "stakeholder question(s) covered: " + ", ".join(f"#{i}" for i in questions_covered),
                        "question")
    return Decision(False, "no material change", "nothing")


def _describe(c: dict) -> str:
    if c["before"] is None:
        return f"new claim F{c['finding_id']} starts at {c['after']:.0%}"
    return f"F{c['finding_id']} {c['before']:.0%} -> {c['after']:.0%}"
