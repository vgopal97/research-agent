"""Step 1, code only: brief, ledger, open backlog and what changed since the last drop."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from research_agent.dataagent.service import data_notes
from research_agent.engine import datamap
from research_agent.engine.ledger import prob
from research_agent.engine.toolbox import Toolbox
from research_agent.graph.agents import topic_slice
from research_agent.state.store import Store

MAX_STOCKS = 15
IST = ZoneInfo("Asia/Kolkata")
FIRST_DROP_LOOKBACK_DAYS = 90


def latest_trade_date(con, exchange: str) -> date | None:
    rows = con.cursor().execute("SELECT max(trade_date) FROM prices_daily WHERE exchange = ?", [exchange]).fetchall()
    return rows[0][0] if rows and rows[0][0] else None


def gather(store: Store, tb: Toolbox, topic: dict, drop_id: int) -> dict:
    tid = topic["topic_id"]
    needs = datamap.sync(store, tid) if topic["config"].get("any_data") else []
    named = {(s["exchange"], s["symbol"]) for s in topic["stocks"]}
    mapped = [x for x in datamap.listings(needs) if (x["exchange"], x["symbol"]) not in named]
    drops = store.drops(tid)
    done = [d for d in drops if d["status"] == "done" and d["finished_at"]]      # sent drops
    rounds = [d for d in drops if d["status"] in ("done", "held") and d["finished_at"]]
    last_drop = max((d["finished_at"] for d in done), default=None)
    last_round = max((d["finished_at"] for d in rounds), default=None)
    ledger = [f for f in store.findings(tid) if f["status"] != "dropped"]
    backlog = [b for b in store.backlog(tid) if b["status"] in ("open", "planned")]  # planned: owed an answer
    data_dates = {m: latest_trade_date(tb.con, m) for m in dict.fromkeys(
        [*topic["markets"], *(x["exchange"] for x in mapped)])}
    triggers = store.claim_triggers(tid, drop_id)
    woke = store.claim_wakeups(tid, drop_id)

    moves = []
    for s in [*topic["stocks"], *mapped][:MAX_STOCKS]:
        end = data_dates.get(s["exchange"])
        if s["security_id"] is None or end is None:
            moves.append({"symbol": s["symbol"], "exchange": s["exchange"], "error": "not in the market database"})
            continue
        start = (last_drop.date() if last_drop else end - timedelta(days=FIRST_DROP_LOOKBACK_DAYS))
        if start >= end:
            start = end - timedelta(days=7)
        text, eid, err = tb.call("price_stats", {"symbol": s["symbol"], "exchange": s["exchange"],
                                                 "start": str(start), "end": str(end)}, caller="context")
        if err:
            moves.append({"symbol": s["symbol"], "exchange": s["exchange"], "error": text})
            continue
        o = json.loads(text.split("\n", 1)[1])
        moves.append({"symbol": s["symbol"], "exchange": s["exchange"], "evidence_id": eid,
                      "window": f"{o['window']['start']} to {o['window']['end']}",
                      "total_return": o.get("total_return"),
                      "benchmark": (o.get("benchmark") or {}).get("name"),
                      "excess_return": (o.get("benchmark") or {}).get("excess_return"),
                      "annualised_volatility": o.get("annualised_volatility"),
                      "max_drawdown": o.get("max_drawdown")})
    return {
        "topic_id": tid,
        "drop_id": drop_id,
        "drop_number": len(done) + 1,                 # as the stakeholders count them (sent drops)
        "round_number": len(rounds) + 1,              # research rounds, sent or held
        "last_round": str(last_round.date()) if last_round else None,
        "title": topic["title"],
        "question": topic["question"],
        "markets": topic["markets"],
        "horizon": topic.get("horizon") or "",
        "out_of_scope": topic.get("out_of_scope") or "",
        "scope_width": topic["config"]["scope_width"],
        "stocks": [{"symbol": s["symbol"], "exchange": s["exchange"], "name": s.get("name"),
                    "in_database": s["security_id"] is not None} for s in topic["stocks"]],
        "last_drop": str(last_drop.date()) if last_drop else None,
        "data_as_of": {m: str(d) if d else None for m, d in data_dates.items()},
        "ledger": [{"finding_id": f["finding_id"], "claim": f["claim"], "confidence": round(prob(f["log_odds"]), 3),
                    "status": f["status"], "as_of": str(f["as_of"].date())} for f in ledger],
        "backlog": [{"item_id": b["item_id"], "question": b["question"], "source": b["source"]} for b in backlog],
        "recent_moves": moves,
        # Why this drop ran early (unusual moves, filings), if it did. Evidence ids are citable.
        "event_triggers": [{"evidence_id": e["evidence_id"], **json.loads(e["content"])} for e in triggers],
        # Hypotheses that waited for data that has now landed, and the lead's own wake-ups that fired.
        "resumed_hypotheses": [{k: w["hypothesis"].get(k) for k in ("statement", "finding_id", "test", "disproof",
                                                                    "kind", "backlog_item_ids")}
                               for w in woke if w["kind"] == "data" and w["hypothesis"]],
        "woke_for": [w["reason"] for w in woke if w["kind"] == "timer" or not w["hypothesis"]],
        # Data the data agent added since the last drop; one-off fetches are unvalidated.
        "data_notes": data_notes(store, tid, last_drop),
        # What the team links to these stocks: a map for planning, not evidence.
        "knowledge_graph": topic_slice(store, {**topic, "stocks": [*topic["stocks"], *mapped]}),
        # Only for topics about any subject: what the question needs, and what we have of it.
        **({"data_map": datamap.view(needs)} if needs else {}),
        **({"dates_ahead": datamap.dates_ahead(store, tb, tid, datetime.now(IST).date())}
           if needs and tb.as_of is None else {}),
    }


def as_text(ctx: dict) -> str:
    return json.dumps({k: v for k, v in ctx.items() if k not in ("topic_id",)}, indent=1, default=str)
