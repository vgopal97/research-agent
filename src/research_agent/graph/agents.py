"""How the agents reach the graph: tool definitions and handlers, and the links a plan declares.

The research agent reads its topic's slice in the planning context, declares which links each
hypothesis tests, and its workers may look things up and propose links they come across. The data
agent links indicators to data and records relationships. Nothing here writes tables directly."""

from __future__ import annotations

import json
import logging

from research_agent.graph import model as M
from research_agent.graph.core import Graph, GraphError
from research_agent.state.store import Store

log = logging.getLogger(__name__)

_S = {"type": "string"}
_ENDS = {
    "src_type": {"type": "string", "enum": ["theme", "driver", "indicator", "company", "industry", "policy"]},
    "src": {"type": "string", "description": "Name. Companies as EXCHANGE:SYMBOL, e.g. NSE:HDFCBANK or US:IREN"},
    "rel": {"type": "string", "enum": list(M.RESEARCH_RELS)},
    "dst_type": {"type": "string", "enum": ["theme", "driver", "company", "industry", "place", "policy"]},
    "dst": _S,
    "direction": {"type": "string", "enum": list(M.DIRECTIONS),
                  "description": "same: they rise and fall together; opposite: one rises as the other falls"},
    "strength": {"type": "string", "enum": list(M.STRENGTHS)},
}

# On each hypothesis of the plan (engine/prompts.py). if_true: what the hypothesis holding would mean.
LINKS_SCHEMA = {
    "type": "array",
    "description": "Knowledge graph links this hypothesis tests (0-3); empty if it tests none",
    "items": {"type": "object", "additionalProperties": False,
              "properties": {**_ENDS, "if_true": {"type": "string", "enum": ["supports", "contradicts"],
                                                  "description": "what the hypothesis being true says about the link"},
                             "if_false": {"type": "string", "enum": ["supports", "contradicts", "nothing"], "description":
                                          "what the hypothesis being false says about the link. nothing if it covers "
                                          "less than the link does: one contract, one week, one cost threshold"}},
              "required": [*_ENDS, "if_true", "if_false"]},
}

LOOKUP = {
    "name": "graph_lookup",
    "description": "Look up a theme, driver, indicator, company (EXCHANGE:SYMBOL), industry or policy in the "
                   "knowledge graph: its links and, for indicators, where its data is. The graph is a map of what "
                   "to test, not evidence: never cite it.",
    "input_schema": {"type": "object", "properties": {"name": _S}, "required": ["name"], "additionalProperties": False},
}
PROPOSE = {
    "name": "propose_link",
    "description": "Suggest a link you came across that is worth testing in a later round (not the one your "
                   "hypothesis already tests). It enters the graph as proposed. Use existing names where there are any.",
    "input_schema": {"type": "object", "properties": {**_ENDS, "why": {"type": "string", "description": "One line: "
                     "what suggests it, with evidence ids if you have them"}},
                     "required": [*_ENDS, "why"], "additionalProperties": False},
}
RESEARCH_TOOLS = [LOOKUP, PROPOSE]
RESEARCH_NAMES = {t["name"] for t in RESEARCH_TOOLS}

LINK_SERIES = {
    "name": "link_series",
    "description": "Tell the knowledge graph which dataset holds an indicator. Use the indicator's existing name if "
                   "graph_lookup finds it. The dataset may be ds_<name> of the feed you are about to submit.",
    "input_schema": {"type": "object", "properties": {
        "indicator": _S, "dataset": _S, "column": _S,
        "where": {"type": "object", "description": "column = value filters that pick the series, if the table holds several"}},
        "required": ["indicator", "dataset", "column"]},
}
ADD_RELATION = {
    "name": "add_relation",
    "description": "Record a relationship between listed companies, or a company's revenue exposure, that a source "
                   "states. source is an SEC accession number from the filings table, or the page's URL.",
    "input_schema": {"type": "object", "properties": {
        "src": {"type": "string", "description": "company as EXCHANGE:SYMBOL"},
        "rel": {"type": "string", "enum": list(M.FACT_RELS)},
        "dst_type": {"type": "string", "enum": ["company", "industry", "place", "theme", "driver"]},
        "dst": _S, "source": _S,
        "share": {"type": "number", "description": "exposed_to: fraction of revenue (0-1), only if the source states it"},
        "note": {"type": "string", "description": "the source's words, short"}},
        "required": ["src", "rel", "dst_type", "dst", "source", "note"]},
}
DATA_TOOLS = [LOOKUP, LINK_SERIES, ADD_RELATION]


def topic_slice(store: Store, topic: dict) -> dict:
    """The topic's part of the graph for the planner; empty before the first seeding or on any error."""
    try:
        g = Graph(store)
        return {} if g.empty() else g.slice(topic)
    except Exception:  # noqa: BLE001 - the graph helps planning; it must not stop a round
        log.exception("could not read the graph slice")
        return {}


def lookup(store: Store, args: dict) -> tuple[str, bool]:
    out = Graph(store).lookup(str(args.get("name", "")))
    return json.dumps(out, default=str), "error" in out


def propose(store: Store, args: dict, *, topic_id: int, drop_id: int, actor: str) -> tuple[str, bool]:
    try:
        p = Graph(store).propose_link(**{k: str(args.get(k, "")) for k in _ENDS}, note=str(args.get("why", "")),
                                      topic_id=topic_id, drop_id=drop_id, actor=actor or "research")
        return p.text, False
    except GraphError as e:
        return f"not added: {e}", True


def _same_link(x: dict) -> tuple:
    return tuple(M.norm(str(x.get(k, ""))) for k in ("src", "rel", "dst"))


def suggested_tested(plan: dict, graph_slice: dict) -> int:
    """How many hypotheses test a link that code suggested."""
    ideas = {_same_link(x) for x in graph_slice.get("suggested_links", [])}
    return sum(any(_same_link(x) in ideas for x in h.get("links") or []) for h in plan.get("hypotheses", []))


def narrow_links(plan: dict, hypothesis_ids, reviewed: dict | None = None) -> int:
    """The reviewer found these hypotheses narrower than the links they declare: their failure says
    nothing about the link. `reviewed` is the plan the reviewer saw, if it was revised since."""
    said = {str(i) for i in hypothesis_ids}
    links = {(h["id"], _same_link(x)) for h in (reviewed or plan).get("hypotheses", []) if h["id"] in said
             for x in h.get("links") or []}
    n = 0
    for h in plan.get("hypotheses", []):
        for x in h.get("links") or []:
            if (h["id"], _same_link(x)) in links and x.get("if_false") != "nothing":
                x["if_false"], n = "nothing", n + 1
    return n


def record_plan(store: Store, plan: dict, *, topic_id: int, drop_id: int) -> dict[str, list[tuple[int, int, bool]]]:
    """Write the links an accepted plan tests. Returns hypothesis id -> [(edge, stance, one-sided)]; bad ones
    are logged."""
    out: dict[str, list[tuple[int, int, bool]]] = {}
    g = Graph(store)
    for h in plan.get("hypotheses", []):
        for x in (h.get("links") or [])[:3]:
            both = {x.get("if_true"), x.get("if_false")} == {"supports", "contradicts"}
            try:
                p = g.propose_link(**{k: x[k] for k in _ENDS}, note=h["statement"], topic_id=topic_id, drop_id=drop_id)
            except (GraphError, KeyError) as e:
                store.log(topic_id, "engine", "graph_refused", f"drop {drop_id} {h['id']}: {x.get('src')} "
                                                               f"{x.get('rel')} {x.get('dst')}: {e}"[:1000])
                continue
            out.setdefault(h["id"], []).append((p.edge_id, p.flip * (1 if x.get("if_true") != "contradicts" else -1),
                                                not both))
    return out


def record_results(store: Store, plan: dict, links: dict[str, list[tuple[int, int, bool]]], *, topic_id: int,
                   drop_id: int) -> list[dict]:
    """After the ledger update: tie links to the claims that test them, then recompute their status."""
    g = Graph(store)
    edges = set()
    for h in plan.get("hypotheses", []):
        if h.get("finding_id") is None:
            continue                            # blocked or stopped: nothing learned about the link yet
        for eid, stance, one_sided in links.get(h["id"], []):
            g.attach(eid, h["finding_id"], stance, one_sided=one_sided)
            edges.add(eid)
    return g.refresh(edges, topic_id=topic_id, drop_id=drop_id) if edges else []


def apply_facts(store: Store, con, facts: list[dict], known_hosts, topic_id: int | None) -> tuple[list[str], list[str]]:
    """Write what the data agent queued, once its data is in place. Returns (recorded, refused)."""
    g, ok, bad = Graph(store), [], []
    for f in facts:
        try:
            if f["tool"] == "link_series":
                ok.append(g.link_series(con, indicator=f["indicator"], dataset=f["dataset"], column=f["column"],
                                        where=f.get("where") or {}, topic_id=topic_id))
            else:
                ok.append(g.add_fact(con, src=f["src"], rel=f["rel"], dst_type=f["dst_type"], dst=f["dst"],
                                     source=f["source"], share=f.get("share"), note=f.get("note", ""),
                                     known_hosts=known_hosts, topic_id=topic_id))
        except GraphError as e:
            bad.append(str(e))
    return ok, bad
