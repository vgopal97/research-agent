"""Weekly upkeep of the graph, and the scheduler's graph step.

`prune` (code only, no model):
  1. re-reads every research link's status from the ledger, so confidence that has aged out drops a
     link from confirmed back to tested
  2. archives links nobody tested within the proposal window (75 days by default), and tested links
     whose evidence went stale; then ideas left with no live link
  3. merges duplicates whose names hold the same words. Merely similar names are listed for the admin
Archived rows stay in the database; one comes back only when a new result supports it. The backbone is
never touched. The result is the pruning report on the health dashboard (Health > Graph).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta

from sqlalchemy import delete, insert, or_, select, update

from research_agent.graph import seed as SEED
from research_agent.graph.core import E, N, Graph, decayed, log_change
from research_agent.health import apis
from research_agent.state import schema as S
from research_agent.state.store import Store, utcnow

log = logging.getLogger(__name__)

REPORT_KEY = "graph:last_prune"
EVERY = timedelta(days=7)
RETRY = timedelta(hours=6)
CLASSIFY_EVERY = timedelta(hours=20)
CLASSIFY_BATCH = 300
STALE_CONFIDENCE = 0.60        # a tested link this close to a coin toss, with old evidence, is archived


def prune(store: Store, now: datetime | None = None) -> dict:
    now = now or utcnow()
    g = Graph(store)
    days = store.get_settings().graph_proposal_days
    cutoff = now - timedelta(days=days)
    rep = {"at": now.isoformat(), "days": days, "archived_links": [], "archived_nodes": [], "merged": []}
    g.one_way()
    changes = g.refresh(now=now)
    for score, dup, keep in g.duplicates():
        if score < 1.0 or dup["backbone"]:
            continue
        if (g.node(dup["node_id"]) or {}).get("merged_into") or (g.node(keep["node_id"]) or {}).get("merged_into"):
            continue
        rep["merged"].append(g.merge(dup["node_id"], keep["node_id"]))
    with g.eng.begin() as c:
        rows = [dict(r) for r in c.execute(select(E).where(
            E.c.backbone.is_(False), E.c.status.in_(("proposed", "tested")),
            or_(E.c.basis.is_(None), E.c.basis == "ledger"))).mappings()]
        ids = {x for e in rows for x in (e["src"], e["dst"])}
        changed = {x["edge_id"] for x in changes}
        nodes = g._nodes(c, ids | {x for (s, d) in c.execute(select(E.c.src, E.c.dst).where(
            E.c.edge_id.in_(changed))) for x in (s, d)})
        for e in rows:
            if e["status"] == "proposed" and e["created_at"] < cutoff:
                why = f"not tested within {days} days"
            elif e["status"] == "tested" and e["evidence_at"] and e["evidence_at"] < cutoff and \
                    decayed(e["confidence"], e["evidence_at"], now) < STALE_CONFIDENCE:
                why = f"no new evidence for {days} days and weak confidence"
            else:
                continue
            c.execute(update(E).where(E.c.edge_id == e["edge_id"]).values(status="archived", archived_why=why,
                                                                          updated_at=now))
            text = g.describe(e, nodes, now)
            log_change(c, "code", "link_archived", edge_id=e["edge_id"], topic_id=e["topic_id"], detail=f"{text}: {why}")
            rep["archived_links"].append({"link": text, "why": why})
        live = select(E.c.edge_id).where(E.c.status != "archived", or_(E.c.src == N.c.node_id, E.c.dst == N.c.node_id))
        for n in c.execute(select(N).where(N.c.backbone.is_(False), N.c.status != "archived", N.c.created_at < cutoff,
                                           ~live.exists())).mappings().all():
            if (n["attrs"] or {}).get("series"):
                continue                         # an indicator with data behind it stays useful
            c.execute(update(N).where(N.c.node_id == n["node_id"]).values(status="archived", updated_at=now))
            log_change(c, "code", "node_archived", node_id=n["node_id"], detail=f"{n['type']} {n['name']}: no live links")
            rep["archived_nodes"].append(f"{n['type']} {n['name']}")
        edges = {r["edge_id"]: dict(r) for r in c.execute(select(E).where(E.c.edge_id.in_(changed))).mappings()}
        g._sync_nodes(c, ids, now)
        rep["status_changes"] = [{"link": g.describe(edges[x["edge_id"]], nodes, now), "from": x["from"], "to": x["to"]}
                                 for x in changes if x["edge_id"] in edges]
        summary = (f"{len(rep['archived_links'])} links and {len(rep['archived_nodes'])} ideas archived, "
                   f"{len(rep['merged'])} merged, {len(changes)} changed status")
        rep["summary"] = summary
        log_change(c, "code", "prune", detail=summary)
        c.execute(delete(S.settings).where(S.settings.c.key == REPORT_KEY))
        c.execute(insert(S.settings).values(key=REPORT_KEY, value=rep, updated_at=now))
    return rep


def last_report(store: Store) -> dict | None:
    with store.eng.connect() as c:
        return c.execute(select(S.settings.c.value).where(S.settings.c.key == REPORT_KEY)).scalar()


def last_run(g: Graph, action: str) -> datetime | None:
    r = g.changes(1, (action,))
    return r[0]["at"] if r else None


def step(store: Store, con, now: datetime, say) -> None:
    """Scheduler step: refresh the backbone weekly, place US companies in sectors daily, prune weekly."""
    g = Graph(store)
    last = last_run(g, "seed")
    tried = store.last_log("graph_seed")
    if (last is None or now - last >= EVERY) and (tried is None or now - tried >= RETRY):
        store.log(None, "scheduler", "graph_seed", "started")
        r = SEED.seed(store, con)
        say(f"graph backbone: {r['companies']} companies, {r['nodes_added']} nodes and {r['links_added']} links added"
            + ("; " + "; ".join(r["notes"]) if r["notes"] else ""))
    done = last_run(g, "classify")
    if os.environ.get("SEC_USER_AGENT") and not apis.blocked("edgar") and (done is None or now - done >= CLASSIFY_EVERY):
        r = SEED.classify_us(store, limit=CLASSIFY_BATCH)
        if r["classified"] or r["left"]:
            say(f"graph sectors: {r['classified']} US companies placed, {r['left']} left")
    last = last_run(g, "prune")
    if last is None or now - last >= EVERY:
        say("graph pruning: " + prune(store, now)["summary"])
