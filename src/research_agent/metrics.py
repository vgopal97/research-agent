"""`ra metrics`: what drops cost and how good they were (design doc: telemetry).

Reads the state DB (drops, spend, quality records written at the end of each drop) and the
local traces (engine/telemetry.py) for per-call detail: latency, cache use, errors."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import timedelta

from research_agent.engine import telemetry
from research_agent.state.store import Store, utcnow


def report(store: Store, days: int = 30) -> dict:
    since = utcnow() - timedelta(days=days)
    topics = {t["topic_id"]: t for t in store.list_topics(include_archived=True)}
    drops = [d for tid in topics for d in store.drops(tid) if d["requested_at"] >= since]
    quality = {}
    for tid in topics:
        for e in store.activity(tid, limit=1000):
            if e["action"] == "drop_quality" and e["at"] >= since:
                q = json.loads(e["detail"])
                quality[q["drop_id"]] = q

    by_status = defaultdict(int)
    for d in drops:
        by_status[d["status"]] += 1
    done = [d for d in drops if d["status"] == "done"]
    moved = sum(quality.get(d["drop_id"], {}).get("findings_moved", 0) for d in done)
    spend_done = sum(d["cost_usd"] for d in done)
    per_topic = []
    for tid, t in topics.items():
        ds = [d for d in drops if d["topic_id"] == tid]
        if not ds:
            continue
        budget = t["config"]["drop_token_budget"]
        dn = [d for d in ds if d["status"] == "done"]
        per_topic.append({
            "topic_id": tid, "title": t["title"], "drops": len(ds), "done": len(dn),
            "cost_usd": round(sum(d["cost_usd"] for d in ds), 4),
            "cost_per_drop": round(sum(d["cost_usd"] for d in dn) / len(dn), 4) if dn else None,
            "tokens_vs_budget_pct": round(100 * max(d["tokens"] for d in dn) / budget, 1) if dn else None,
            "monthly_budget_usd": t["config"]["monthly_budget_usd"],
        })
    gate_fail = defaultdict(int)
    untraced = 0
    for q in quality.values():
        untraced += q.get("untraced", 0)
        for g, ok in q.get("gates", {}).items():
            if not ok:
                gate_fail[g] += 1

    tr = [r for r in telemetry.read(days) if r.get("ts", "") >= since.isoformat()]
    llm = [r for r in tr if r["kind"] == "llm"]
    tools = [r for r in tr if r["kind"] == "tool"]
    roles = defaultdict(lambda: {"calls": 0, "errors": 0, "cost_usd": 0.0, "tokens": 0, "ms": 0,
                                 "input": 0, "cache_read": 0})
    for r in llm:
        x = roles[f"{r.get('role')} ({r.get('provider')}:{r.get('model')})"]
        x["calls"] += 1
        x["errors"] += 0 if r.get("ok") else 1
        x["cost_usd"] += r.get("cost") or 0
        x["tokens"] += r.get("tokens") or 0
        x["ms"] += r.get("ms") or 0
        x["input"] += (r.get("input") or 0) + (r.get("cache_read") or 0)
        x["cache_read"] += r.get("cache_read") or 0
    model_rows = [{"role_model": k, "calls": v["calls"], "errors": v["errors"], "cost_usd": round(v["cost_usd"], 4),
                   "tokens": v["tokens"], "avg_ms": v["ms"] // max(v["calls"], 1),
                   "prompt_cache_hit_pct": round(100 * v["cache_read"] / v["input"], 1) if v["input"] else None}
                  for k, v in sorted(roles.items())]
    tool_stats = defaultdict(lambda: {"calls": 0, "errors": 0, "cached": 0, "ms": 0})
    for r in tools:
        x = tool_stats[r["tool"]]
        x["calls"] += 1
        x["errors"] += 0 if r.get("ok") else 1
        x["cached"] += 1 if r.get("cached") else 0
        x["ms"] += r.get("ms") or 0
    tool_rows = [{"tool": k, "calls": v["calls"], "errors": v["errors"],
                  "cache_hit_pct": round(100 * v["cached"] / v["calls"], 1), "avg_ms": v["ms"] // v["calls"]}
                 for k, v in sorted(tool_stats.items())]
    return {
        "days": days,
        "spend": {k: round(v, 4) for k, v in store.spend().items()},
        "drops": dict(by_status),
        "cost_per_done_drop": round(spend_done / len(done), 4) if done else None,
        "cost_per_finding_moved": round(spend_done / moved, 4) if moved else None,
        "findings_moved": moved,
        "untraced_numbers": untraced,
        "quality_gate_failures": dict(gate_fail),
        "topics": per_topic,
        "models": model_rows,
        "tools": tool_rows,
        "traced_calls": len(tr),
    }


def as_text(r: dict) -> str:
    out = [f"Last {r['days']} days",
           f"Spend: today ${r['spend']['today']:.2f}, 7 days ${r['spend']['last_7d']:.2f}, "
           f"this month ${r['spend']['month']:.2f}",
           "Drops: " + (", ".join(f"{n} {s}" for s, n in sorted(r["drops"].items())) or "none"),
           f"Cost per finished drop: {_usd(r['cost_per_done_drop'])}; per finding moved: "
           f"{_usd(r['cost_per_finding_moved'])} ({r['findings_moved']} moved)",
           f"Numbers the verifier couldn't trace: {r['untraced_numbers']}",
           "Quality gates failed: " + (", ".join(f"{g} x{n}" for g, n in r["quality_gate_failures"].items())
                                       or "none")]
    if r["topics"]:
        out += ["", "Topics"]
        out += [f"  {t['topic_id']:>3} {t['title'][:40]:<40} {t['done']}/{t['drops']} done  "
                f"{_usd(t['cost_usd'])} (budget ${t['monthly_budget_usd']:.0f}/mo)  per drop {_usd(t['cost_per_drop'])}"
                f"  peak tokens {t['tokens_vs_budget_pct']}% of drop budget" for t in r["topics"]]
    if r["models"]:
        out += ["", "Model calls"]
        out += [f"  {m['role_model']:<48} {m['calls']:>5} calls  {m['errors']} err  {_usd(m['cost_usd'])}  "
                f"avg {m['avg_ms'] / 1000:.1f}s  cache {m['prompt_cache_hit_pct']}%" for m in r["models"]]
    if r["tools"]:
        out += ["", "Tool calls"]
        out += [f"  {t['tool']:<20} {t['calls']:>5} calls  {t['errors']} err  cache {t['cache_hit_pct']}%  "
                f"avg {t['avg_ms']}ms" for t in r["tools"]]
    if not r["traced_calls"]:
        out += ["", "No traces yet (data/traces/); they start with the next drop."]
    return "\n".join(out)


def _usd(x) -> str:
    return "n/a" if x is None else f"${x:.2f}"
