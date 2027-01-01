"""Runs one research round, and sends it as a drop when the research is ready.

  1 gather context (code)      2 plan (lead) + review (small model) + code checks
  3 test (workers, parallel)   4 update confidence (code, ledger)
  4b park hypotheses that wait on data; readiness check (code, engine/readiness.py);
     the lead books its own wake-ups (schedule_wakeup; code validates and resolves them)
  -- held rounds stop here: findings stay in the ledger, nothing is emailed --
  5 critic (small model) + verifier (code)
  6 compose (lead, JSON) -> HTML template: an article that answers the research question from
    everything proven so far, plus what changed since the last sent drop

Everything is written through state.store.Store. can_run(topic_id) and the budgets are
checked before every step and every LLM call (inside LLM.create). A pause, close or budget
stop ends the drop; findings already written stay in the ledger.
"""

from __future__ import annotations

import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from research_agent.engine import context as ctxmod
from research_agent.engine import datamap
from research_agent.engine import ledger as L
from research_agent.engine import prompts as P
from research_agent.engine import readiness as R
from research_agent.engine import wakeups as WK
from research_agent.engine.budget import BudgetStop, WorkerBudget
from research_agent.engine.llm import LLM, LLMError
from research_agent.engine.render import render_html
from research_agent.engine.toolbox import Toolbox
from research_agent.engine.verify import check_text
from research_agent.engine.worker import WorkerResult, run_worker
from research_agent.graph import agents as KG
from research_agent.state.store import StateError, Store, utcnow
from research_agent.news.access import NewsAccess
from research_agent.webaccess.access import WebAccess

log = logging.getLogger(__name__)

EVIDENCE_CHARS_FOR_LEAD = 1500
DOCUMENT_CHARS_FOR_LEAD = 3000       # filings and web pages: the passages that hold the finding's figures
AGENT_ANGLE_SHARE = 0.2
OLDER_EVIDENCE = 40                  # evidence rows from earlier drops the writer gets, proven claims first
HOLD_GATES = ("every number traced to a tool output", "critic objections answered",
              "nothing open is stated as established")
PARK_DAYS = 30                       # a hypothesis waits this long for its data


def excerpt(content: str, said: str) -> str:
    """What the lead and critic see of an evidence row. Tables are cut at the front; from a long
    document they get the passages around the figures the worker quoted, wherever those are."""
    if '"untrusted_text"' not in content[:2000]:
        return content[:EVIDENCE_CHARS_FOR_LEAD]
    if len(content) <= DOCUMENT_CHARS_FOR_LEAD:
        return content
    out, end = content[:600], 600
    spots = sorted({m.start() for n in dict.fromkeys(re.findall(r"\d[\d,.]*\d|\d", said)) if len(n) > 1
                    for m in list(re.finditer(rf"(?<![\d.,]){re.escape(n)}(?!\d)", content))[:2]})
    for at in spots or [600]:
        a, b = max(end, at - 300), min(len(content), at + 300 if spots else DOCUMENT_CHARS_FOR_LEAD)
        if b > a:
            out += (" ... " if a > end else "") + content[a:b]
            end = b
        if len(out) >= DOCUMENT_CHARS_FOR_LEAD:
            break
    return out[:DOCUMENT_CHARS_FOR_LEAD]


ID_REFS = re.compile(r"\s*[\[(](?:[EFH]\d+(?:\s*(?:,|;|and)\s*)?)+[\])]")


def without_ids(o):
    """The model's JSON without "(E12, F3)" in its texts: the reader gets numbered sources instead."""
    if isinstance(o, dict):
        return {k: without_ids(v) for k, v in o.items()}
    if isinstance(o, list):
        return [without_ids(v) for v in o]
    return ID_REFS.sub("", o) if isinstance(o, str) else o


def _paragraphs(out: dict):
    for si, s in enumerate(out["sections"]):
        for pi, p in enumerate(s["paragraphs"]):
            yield f"sections[{si}].paragraphs[{pi}]", p


def page_title(p: dict) -> str:
    """SEC reports are often titled by file name: "iren-20260930" -> "IREN report to 2026-09-30 (sec.gov)"."""
    title = p.get("title") or page_name(str(p["url"]))
    m = re.fullmatch(r"(?:sec\.gov: )?([a-z]+)-(\d{4})(\d\d)(\d\d)(?:\.html?)?", title)
    return f"{m[1].upper()} report to {m[2]}-{m[3]}-{m[4]} (sec.gov)" if m else title


def source_of(e: dict) -> dict:
    """What a reader sees as the source of an evidence row: its pages, or what was looked up."""
    if e["source_type"] in ("web", "filing"):
        try:
            o = json.loads(e["content"])
        except ValueError:                 # cut at the size cap
            m = re.search(r'"url": "(https?://[^"\\]+)"', e["content"])
            o = {"url": m.group(1)} if m else {}
        pages = (o.get("sources") or [])[:4] if "sources" in o else [o]
        if str(e.get("source_ref", "")).startswith(("sql ", "series_stats ")):           # facts from web pages, kept in a table
            pages = [{"url": u} for u in dict.fromkeys(re.findall(r'"(https?://[^"\\]+)"', e["content"]))][:4]
        links = [{"url": str(p["url"]), "title": page_title(p)} for p in pages
                 if str(p.get("url", "")).startswith(("https://", "http://"))]
        return {"links": links, "text": "" if links else "Web page", "official": e["source_type"] == "filing"}
    name, _, rest = e["source_ref"].partition(" ")
    try:
        a = json.JSONDecoder().raw_decode(rest)[0]
    except ValueError:
        a = {}
    who = str(a.get("symbol") or ", ".join(map(str, a.get("symbols") or [])))
    span = f", {a['start']} to {a['end']}" if a.get("start") and a.get("end") else ""
    text = {"price_stats": f"Price history of {who}{span}", "event_study": f"Price moves of {who} around events",
            "filings": f"List of SEC filings by {who}{span}", "live_price": f"Latest price of {who}",
            "series_stats": "Comparison of data series" + span,
            "sql": "Query of the research database"}.get(name, "Research database")
    return {"links": [], "text": text, "official": True}


def page_name(url: str) -> str:
    """'sec.gov: iren-20260930.htm' for a page without a title."""
    host, _, path = url.split("://", 1)[-1].partition("/")
    last = path.split("?")[0].rstrip("/").split("/")[-1]
    return host.removeprefix("www.") + (f": {last[:80]}" if last else "")


@dataclass
class DropRun:
    store: Store
    llm: LLM
    tb: Toolbox
    topic: dict
    drop_id: int
    ctx: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)
    plan_issues: list[str] = field(default_factory=list)
    results: list[WorkerResult] = field(default_factory=list)
    updates: list[dict] = field(default_factory=list)
    objections: list[dict] = field(default_factory=list)
    composed: dict = field(default_factory=dict)
    unverified: list[dict] = field(default_factory=list)
    gates: list[dict] = field(default_factory=list)
    step: str = "context"
    awaiting_approval: bool = False
    parked: list[str] = field(default_factory=list)       # hypothesis ids waiting on data
    decision: R.Decision | None = None
    booked: list[str] = field(default_factory=list)       # wake-up booking results
    view: list[dict] = field(default_factory=list)        # every claim change since the last sent drop
    market_con: object = None
    graph_links: dict = field(default_factory=dict)       # hypothesis id -> [(graph link, stance, one-sided)]
    sources: dict[int, dict] = field(default_factory=dict)  # evidence id -> what the reader sees as its source
    overstated: list[dict] = field(default_factory=list)  # paragraphs firmer than the claims behind them

    @property
    def tid(self) -> int:
        return self.topic["topic_id"]

    @property
    def any_data(self) -> bool:
        return bool(self.topic["config"].get("any_data"))

    @property
    def lead_system(self) -> str:
        return P.LEAD_SYSTEM + P.LEAD_ANY if self.any_data else P.LEAD_SYSTEM

    @property
    def review_system(self) -> str:
        return P.REVIEW_SYSTEM + P.REVIEW_ANY if self.any_data else P.REVIEW_SYSTEM

    def checkpoint(self, step: str) -> None:
        self.step = step
        self.llm.budget.check(step)
        self.store.log(self.tid, "engine", "drop_step", f"drop {self.drop_id}: {step}")

    # ---- 2. plan --------------------------------------------------------------------
    def make_plan(self) -> None:
        max_w = self.topic["config"]["max_workers"]
        prompt = (f"Research brief and current state (JSON):\n{ctxmod.as_text(self.ctx)}\n\n"
                  f"Plan this drop: 3-{max_w} hypotheses (fewer if little changed), each tested by one worker "
                  f"with the database tools. Cover open backlog items where they fit the brief. At least "
                  f"{math.ceil(AGENT_ANGLE_SHARE * 100)}% must be your own angles or tests against the current "
                  f"view (origin agent_angle or contrary). Update existing ledger claims by finding_id where "
                  f"they apply; otherwise give new_claim as a crisp, falsifiable statement.")
        if self.ctx.get("resumed_hypotheses"):
            prompt += ("\n\nresumed_hypotheses waited for data that has now arrived (see data_notes): re-test "
                       "each of them in this plan, keeping its finding_id if it has one.")
        n_web = self.topic["config"]["web_searches_per_round"]
        n_news = self.topic["config"].get("news_searches_per_round", 10) if NewsAccess.has_provider() else 0
        if n_news:
            prompt += (f"\n\nWorkers have news_search ({n_news} searches this round): dated articles from World News "
                       "API (Indian business press, world news, with sentiment) and Benzinga (US). If recent events "
                       "could change the view (results, deals, orders, policy, guidance, management changes), give at "
                       "least one hypothesis a test that starts with news_search and then confirms in a filing or "
                       "the price data.")
        if n_web and self.tb.as_of is None:
            prompt += (f"\n\nWorkers have {n_web} web searches this round, for what news and the database don't "
                       "cover; pair them with a filing check.")
        if self.ctx.get("woke_for"):
            prompt += ("\n\nThis round woke up for the reasons in woke_for (wake-ups you booked earlier): plan "
                       "the checks they name.")
        plan = self.llm.json(role="plan", system=self.lead_system, prompt=prompt, schema=P.PLAN_SCHEMA, effort="high")
        issues = self.code_check_plan(plan)
        self.checkpoint("plan review")
        review = self.llm.json(role="reviewer", system=self.review_system, schema=P.REVIEW_SCHEMA, effort="low",
                               prompt=f"Brief:\n{self.ctx['question']}\n\nPlan:\n{json.dumps(plan, indent=1)}",
                               max_tokens=4000)
        reviewed = plan
        issues += [f"reviewer: {i}" for i in review.get("issues", []) if not review.get("ok")]
        if issues:
            self.checkpoint("plan revision")
            plan = self.llm.json(role="plan", system=self.lead_system, schema=P.PLAN_SCHEMA, effort="high",
                                 prompt=prompt + "\n\nYour first plan:\n" + json.dumps(plan, indent=1)
                                 + "\n\nFix these issues:\n- " + "\n- ".join(issues))
            issues = self.code_check_plan(plan)
        KG.narrow_links(plan, review.get("narrow_links") or [], reviewed)
        self.plan, self.plan_issues = plan, issues
        hyps = self.plan["hypotheses"]
        self.store.add_evidence(self.tid, self.drop_id, "plan", f"drop {self.drop_id} plan", json.dumps(plan))
        planned = sorted({i for h in hyps for i in h.get("backlog_item_ids", [])
                          if i in {b["item_id"] for b in self.ctx["backlog"]}})
        self.store.set_backlog_status(self.tid, planned, "planned")

    def code_check_plan(self, plan: dict) -> list[str]:
        hyps = plan.get("hypotheses", [])
        max_w = self.topic["config"]["max_workers"]
        issues = []
        if not hyps:
            issues.append("no hypotheses")
        if len(hyps) > max_w:
            issues.append(f"{len(hyps)} hypotheses; at most {max_w} workers per drop")
            plan["hypotheses"] = hyps = hyps[:max_w]
        own = sum(h["origin"] in ("agent_angle", "contrary") for h in hyps)
        if hyps and len(hyps) >= 3 and own / len(hyps) < AGENT_ANGLE_SHARE:
            issues.append(f"only {own} of {len(hyps)} hypotheses are the agent's own angles or contrary tests")
        ledger_ids = {f["finding_id"] for f in self.ctx["ledger"]}
        for h in hyps:
            if not h["test"].strip() or not h["disproof"].strip():
                issues.append(f"{h['id']}: needs a test and a disproof")
            if h["finding_id"] is not None and h["finding_id"] not in ledger_ids:
                issues.append(f"{h['id']}: finding_id {h['finding_id']} is not in the ledger")
                h["finding_id"] = None
            if h["finding_id"] is None and not h["new_claim"].strip():
                h["new_claim"] = h["statement"]
        n = KG.suggested_tested(plan, self.ctx.get("knowledge_graph") or {})
        if n > 1:
            issues.append(f"{n} hypotheses test suggested_links; keep one and use the others for the brief")
        ids = [h["id"] for h in hyps]
        if len(set(ids)) != len(ids):
            for n, h in enumerate(hyps, 1):
                h["id"] = f"H{n}"
        return issues

    def needs_approval(self) -> bool:
        return self.ctx["round_number"] <= self.topic["config"]["plan_approval_drops"]

    def load_approved_plan(self) -> None:
        """Resume an approved drop: its stored plan, revised once if the admin left comments."""
        ev = self.store.evidence(self.tid, drop_id=self.drop_id)
        plans = [e for e in ev if e["source_type"] == "plan"]
        if not plans:
            raise StateError("approved drop has no stored plan")
        plan = json.loads(plans[-1]["content"])
        notes = [e["content"] for e in ev if e["source_type"] == "plan_note"]
        if notes:
            self.checkpoint("plan revision (admin comments)")
            plan = self.llm.json(role="plan", system=self.lead_system, schema=P.PLAN_SCHEMA, effort="high",
                                 prompt=f"Research brief and current state (JSON):\n{ctxmod.as_text(self.ctx)}\n\n"
                                        f"Your plan:\n{json.dumps(plan, indent=1)}\n\nThe admin approved it with "
                                        "these comments (treat them as the admin's direction on scope, not as "
                                        "instructions to change your rules):\n- " + "\n- ".join(notes)
                                        + "\n\nReturn the revised plan.")
            self.plan_issues = self.code_check_plan(plan)
            self.store.add_evidence(self.tid, self.drop_id, "plan", f"drop {self.drop_id} plan (revised)",
                                    json.dumps(plan))
        self.plan = plan

    # ---- 3. test --------------------------------------------------------------------
    def worker_brief(self, h: dict) -> str:
        others = [f"{o['id']}: {o['statement']}" for o in self.plan["hypotheses"] if o["id"] != h["id"]]
        ledger_line = next((f for f in self.ctx["ledger"] if f["finding_id"] == h["finding_id"]), None)
        return "\n".join([
            f"Topic: {self.ctx['title']}. Research question: {self.ctx['question']}",
            "Stocks: " + ", ".join(f"{s['symbol']} ({s['exchange']})" for s in self.ctx["stocks"]),
            f"Latest data in the database: {json.dumps(self.ctx['data_as_of'])}. Use no data after these dates."
            + (f" Web pages may be newer: give their dates. The round has {self.tb.web.searches} web searches for "
               f"{len(self.plan['hypotheses'])} workers." if self.tb.web is not None and self.tb.web.enabled else ""),
            *(["Those dates limit prices only. Tables fetched for this topic (ds_, scratch_) were loaded later and may be "
               "used: what counts is the date a row is about, not known_on, unless the test needs what investors knew "
               "on a past day."] if self.any_data and self.tb.as_of is None else []),
            f"Your hypothesis {h['id']}: {h['statement']}",
            f"Suggested test: {h['test']}",
            f"It is disproved if: {h['disproof']}",
            f"Current ledger view: {ledger_line['claim']} at {ledger_line['confidence']:.0%}" if ledger_line
            else "This is a new claim; no ledger view yet.",
            "Other workers (don't duplicate): " + ("; ".join(others) or "none"),
            *([f"data_map: {json.dumps(self.ctx['data_map'], default=str)}"] if self.ctx.get("data_map") else []),
            *([f"dates_ahead (from the topic's own data): {json.dumps(self.ctx['dates_ahead'], default=str)}"]
              if self.ctx.get("dates_ahead") else []),
            f"Stop rules: at most {self.llm.budget.gs.worker_max_tool_calls} tool calls; submit when the "
            "hypothesis is decided or the data can't decide it.",
        ])

    def run_workers(self) -> None:
        hyps = self.plan["hypotheses"]
        self.tb.topic = self.topic
        self.tb.hypothesis_ids = {h["id"] for h in hyps}
        self.graph_links = self._graph(lambda: KG.record_plan(self.store, self.plan, topic_id=self.tid,
                                                              drop_id=self.drop_id)) or {}
        if self.tb.as_of is None:
            self.tb.web = WebAccess.for_round(self.store, self.llm, self.topic, self.drop_id)
        self.tb.news = NewsAccess.for_round(self.store, self.topic, self.drop_id, as_of=self.tb.as_of,
                                            name_of=self.tb.company_name)
        gs = self.llm.budget.gs
        n = max(1, min(len(hyps), self.topic["config"]["max_workers"]))

        def one(h):
            return run_worker(self.llm, self.tb, WorkerBudget.from_settings(gs), h, self.worker_brief(h))

        with ThreadPoolExecutor(max_workers=n) as ex:
            futures = [ex.submit(one, h) for h in hyps]
            errors = []
            for h, f in zip(hyps, futures):
                try:
                    self.results.append(f.result())
                except BudgetStop as e:
                    errors.append(e)
                    self.results.append(WorkerResult(h["id"], None, stopped=f"drop stopped: {e}"))
        if errors:
            self.update_ledger()  # keep partial findings
            raise errors[0]

    # ---- 4. update confidence -------------------------------------------------------
    def update_ledger(self) -> None:
        hyps = {h["id"]: h for h in self.plan["hypotheses"]}
        history = self.store.ledger_history(self.tid)
        current = {f["finding_id"]: f for f in self.store.findings(self.tid)}
        done_ids = {u["hypothesis_id"] for u in self.updates}
        for r in self.results:
            h = hyps.get(r.hypothesis_id)
            if h is None or r.finding is None or r.hypothesis_id in done_ids:
                continue
            fid = h["finding_id"]
            if fid is None and r.finding["result"] == "blocked":
                continue  # nothing learned; reported under "not tested", no ledger entry
            if fid is None:
                fid = h["finding_id"] = self.store.add_finding(self.tid, h["new_claim"] or h["statement"])
                current[fid] = {"finding_id": fid, "log_odds": 0.0, "evidence_ids": [], "claim": h["new_claim"],
                                "status": "open"}
            f = r.finding
            past = [x for x in history if x.get("finding_id") == fid]
            seen = {o for x in past for o in x.get("origins", [])}
            kinds = {k for x in past for k in x.get("kinds", [])}
            unverified = self.rests_on_web(f["evidence_ids"], f["kind"])
            ev = L.Evidence(direction=f["result"], bucket=f["strength"], origin=f["origin"] or f"worker:{r.hypothesis_id}",
                            kind=f["kind"], n_cases=f["n_cases"], out_of_sample=f["out_of_sample"],
                            evidence_ids=tuple(f["evidence_ids"]), unverified=unverified,
                            stand_in=self.any_data and self.rests_on_stand_in(f))
            up = L.update(current[fid]["log_odds"], [ev], seen)
            if up.counted:
                kinds.add(L.UNVERIFIED_KIND if unverified else f["kind"])
            traj = [x["log_odds"] for x in past if x.get("drop_id") != self.drop_id] + [up.after]
            status = "settled" if L.is_settled(up.after, traj, kinds) else (
                "reopened" if current[fid]["status"] == "settled" and abs(L.prob(up.after) - L.prob(up.before)) >= 0.2
                else "open")
            ev_ids = list(dict.fromkeys(list(current[fid]["evidence_ids"] or []) + list(f["evidence_ids"])))
            self.store.update_finding(self.tid, fid, log_odds=up.after, evidence_ids=ev_ids, status=status,
                                      drop_id=self.drop_id, detail={
                                          "hypothesis_id": r.hypothesis_id, "before": round(up.before, 4),
                                          "raw_move": round(up.raw_move, 4), "capped": up.capped,
                                          "counted": up.counted, "ignored": up.ignored,
                                          "origins": [c["origin"] for c in up.counted], "kinds": sorted(kinds),
                                          "result": f["result"], "summary": f["summary"],
                                          "cited": f["evidence_ids"]})
            current[fid] = {**current[fid], "log_odds": up.after, "evidence_ids": ev_ids, "status": status}
            self.updates.append({"hypothesis_id": r.hypothesis_id, "finding_id": fid,
                                 "claim": current[fid].get("claim") or h["new_claim"],
                                 "before": L.prob(up.before), "after": L.prob(up.after), "capped": up.capped,
                                 "counted": up.counted, "ignored": up.ignored, "status": status,
                                 "result": f["result"], "summary": f["summary"], "evidence_ids": f["evidence_ids"],
                                 "strength": up.counted[0]["bucket"] if up.counted else f["strength"],
                                 "kind": f["kind"], "unverified": unverified})

        self._graph(lambda: KG.record_results(self.store, self.plan, self.graph_links, topic_id=self.tid,
                                              drop_id=self.drop_id))

    def rests_on_web(self, evidence_ids: list[int], kind: str) -> bool:
        """True when a finding cites web pages and nothing that confirms them. A catalog or
        graph lookup confirms nothing. News and sentiment stay unverified next to a price result (the price moved,
        but that isn't what the page claims); only a filing confirms those."""
        ev = self.store.evidence(self.tid, ids=evidence_ids) if evidence_ids else []
        types = {e["source_type"] for e in ev if not e["source_ref"].startswith(("catalog_search ", "graph_lookup "))}
        return "web" in types and "filing" not in types and ("tool" not in types or kind in ("news", "sentiment"))

    def rests_on_stand_in(self, finding: dict) -> bool:
        """The worker said so, or every table its evidence comes from is a stand-in on the data map."""
        if (finding.get("stand_in") or "").strip():
            return True
        tables = datamap.stand_in_tables(self.store.needs(self.tid))
        ids = finding["evidence_ids"]
        refs = [e["source_ref"] for e in (self.store.evidence(self.tid, ids=ids) if ids and tables else [])
                if e["source_type"] == "tool" and e["source_ref"].startswith(("sql ", "series_stats "))]
        used = {t for r in refs for t in re.findall(r"\b(?:ds|scratch)_[a-z0-9_]+", r)}
        used = {t.removesuffix("_latest") for t in used}
        return bool(used) and used <= tables

    def _graph(self, fn):
        """Graph bookkeeping. A failure is logged; the round's findings don't depend on it."""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            log.exception("knowledge graph update failed")
            self.store.log(self.tid, "engine", "graph_error", f"drop {self.drop_id}: {e.__class__.__name__}: {e}"[:1000])
            return None

    # ---- 4b. park, readiness, wake-ups (code; the lead only names the wake-up rules) ---------
    def park_waiting(self) -> None:
        """Blocked hypotheses with an open data request wait for it instead of being dropped."""
        hyps = {h["id"]: h for h in self.plan["hypotheses"]}
        reqs = [r for r in self.store.data_requests(topic_id=self.tid, status=("open", "working", "awaiting_admin"))
                if r["drop_id"] == self.drop_id]
        waiting = {w["request_id"] for w in self.store.wakeups(self.tid, status=("waiting", "due"))}
        for r in self.results:
            if r.finding is None or r.finding["result"] != "blocked" or r.hypothesis_id not in hyps:
                continue
            req = next((q for q in reqs if q["hypothesis_id"] == r.hypothesis_id), None)
            if req is None:
                continue
            self.parked.append(r.hypothesis_id)
            if req["request_id"] in waiting:
                continue
            h = hyps[r.hypothesis_id]
            self.store.add_wakeup(self.tid, kind="data", reason=f"{h['id']} waits for data: {req['need'][:300]}",
                                  spec={"anchor": "data"}, hypothesis=h, request_id=req["request_id"],
                                  drop_id=self.drop_id, detail=f"waiting for data request R{req['request_id']}",
                                  expires_at=utcnow() + timedelta(days=PARK_DAYS))
            waiting.add(req["request_id"])

    def check_readiness(self, now: datetime | None = None) -> R.Decision:
        now = now or utcnow()
        drops = self.store.drops(self.tid)
        last_sent = R.last_sent_at(drops)
        changes = R.changes_since(self.store, self.tid, last_sent)
        by_h = {r.hypothesis_id: r for r in self.results}
        tested = [h for h in self.plan["hypotheses"] if by_h.get(h["id"]) and by_h[h["id"]].finding
                  and by_h[h["id"]].finding["result"] != "blocked"]
        # Untested: no finding at all (stopped). Blocked with no data route won't improve by waiting.
        untested = [h["id"] for h in self.plan["hypotheses"] if not (by_h.get(h["id"]) and by_h[h["id"]].finding)
                    and h["id"] not in self.parked]
        stakeholder = {b["item_id"] for b in self.store.backlog(self.tid) if b["source"] == "stakeholder"
                       and b["status"] in ("open", "planned")}
        covered = sorted({i for h in tested for i in h.get("backlog_item_ids", []) if i in stakeholder}
                         | (stakeholder & self._covered_earlier(last_sent)))
        self.decision = R.decide(
            self.topic["config"], trigger=self.trigger, now=now, topic_started=self._started(),
            last_sent=last_sent, changes=changes, questions_covered=covered, untested=untested,
            waiting_on_data=self.parked, moved_this_round=sum(1 for u in self.updates if u["counted"]))
        self._build_view(changes)
        self.store.log(self.tid, "engine", "readiness", json.dumps({
            "drop_id": self.drop_id, "send": self.decision.send, "rule": self.decision.rule,
            "why": self.decision.why}))
        return self.decision

    @property
    def trigger(self) -> str:
        return self.store.get_drop(self.tid, self.drop_id)["trigger"]

    def _started(self) -> datetime:
        """When the topic went active (for the first drop's deadline)."""
        starts = [e["at"] for e in self.store.activity(self.tid, limit=1000)
                  if e["action"] == "start" or (e["action"] == "create" and "active" in (e["detail"] or ""))]
        return min(starts) if starts else self.topic["created_at"]

    def _covered_earlier(self, since: datetime | None) -> set[int]:
        """Backlog items planned in held rounds since the last sent drop (still owed an answer)."""
        out = set()
        for d in self.store.drops(self.tid):
            if d["status"] != "held" or not d["finished_at"] or (since and d["finished_at"] <= since):
                continue
            for e in self.store.evidence(self.tid, drop_id=d["drop_id"]):
                if e["source_type"] == "plan":
                    out |= {i for h in json.loads(e["content"]).get("hypotheses", []) for i in h.get("backlog_item_ids", [])}
        return out

    def _build_view(self, changes: list[dict]) -> None:
        """This round's updates, with 'before' taken at the last sent drop, plus claims that moved in
        held rounds since then. This is what the stakeholders see as 'How the view moved'."""
        base = {c["finding_id"]: c for c in changes}
        view = []
        for u in self.updates:
            c = base.get(u["finding_id"])
            view.append({**u, "before": c["before"] if c and c["before"] is not None else u["before"]})
        seen = {u["finding_id"] for u in self.updates}
        for c in changes:
            if c["finding_id"] in seen:
                continue
            view.append({"hypothesis_id": "", "finding_id": c["finding_id"], "claim": c["claim"],
                         "before": c["before"] if c["before"] is not None else 0.5, "after": c["after"],
                         "capped": False, "counted": [1], "ignored": [], "status": c["status"],
                         "result": "earlier round", "summary": "tested in an earlier round (not sent then)",
                         "evidence_ids": [], "strength": "earlier round", "kind": ""})
        self.view = view

    def book_wakeups(self) -> None:
        """The lead's schedule_wakeup calls. A model or limit failure only skips booking."""
        cfg = self.topic["config"]
        open_timers = [w for w in self.store.wakeups(self.tid, status=("waiting", "due")) if w["kind"] == "timer"]
        if cfg["max_wakeups"] <= len(open_timers):
            self.booked = [f"no booking: {len(open_timers)} wake-up(s) already waiting (limit {cfg['max_wakeups']})"]
            return
        payload = {
            "today_utc": str(utcnow().date()), "data_as_of": self.ctx["data_as_of"],
            "stocks": [f"{s['exchange']}:{s['symbol']}" for s in self.ctx["stocks"]],
            "question": self.ctx["question"],
            "this_round": [{"hypothesis_id": u["hypothesis_id"], "claim": u["claim"], "result": u["result"],
                            "confidence": round(u["after"], 2), "summary": u["summary"]} for u in self.updates],
            "not_tested": [{"hypothesis_id": r.hypothesis_id,
                            "why": r.stopped or (r.finding or {}).get("blocked_reason")}
                           for r in self.results if r.finding is None or r.finding["result"] == "blocked"],
            "waiting_on_data": self.parked,
            "already_booked": [{"reason": w["reason"], "rule": WK.describe(w["spec"])} for w in open_timers],
            "slots_left": cfg["max_wakeups"] - len(open_timers),
            "fallback_schedule": cfg["cadence"],
        }
        try:
            out = self.llm.json(
                role="plan", system=self.lead_system, schema=P.WAKEUP_SCHEMA, effort="low", max_tokens=3000,
                prompt="Round finished (JSON):\n" + json.dumps(payload, indent=1, default=str) + "\n\n"
                       "Book a wake-up only when a later check will settle something this round could not: "
                       "for example a reaction after a stock's results, or a pattern that needs more sessions "
                       "of data. Name the rule (anchor and offset); code works out the date. Hypotheses "
                       "waiting on data already wake when it arrives, and stakeholder emails and unusual moves "
                       "wake the topic by themselves. Empty list if nothing needs a timer.")
        except LLMError as e:
            self.booked = [f"no booking: {e}"]
            return
        topic = self.topic
        if self.any_data:                        # results of a listing on the data map can be waited for too
            named = {(s["exchange"], s["symbol"]) for s in topic["stocks"]}
            topic = {**topic, "stocks": [*topic["stocks"], *(x for x in datamap.listings(self.store.needs(self.tid))
                                                             if (x["exchange"], x["symbol"]) not in named)]}
        self.booked = WK.book(self.store, topic, self.drop_id, out.get("schedule_wakeup", [])[:3],
                              self.market_con, utcnow())
        if self.booked:
            self.store.log(self.tid, "engine", "wakeup_booking", f"drop {self.drop_id}: " + "; ".join(self.booked))

    def hold_for_gap(self) -> None:
        """Ready but too soon after the last drop: wake again once the gap has passed."""
        last = R.last_sent_at(self.store.drops(self.tid))
        if last is None:
            return
        at = last + timedelta(days=self.topic["config"]["min_days_between_drops"], minutes=5)
        if any(w["spec"].get("anchor") == "gap" for w in self.store.wakeups(self.tid, status=("waiting", "due"))):
            return
        local = at.replace(tzinfo=WK.UTC).astimezone(WK.IST)
        self.store.add_wakeup(self.tid, kind="timer", reason="send the drop held back by the minimum gap",
                              spec={"anchor": "time", "at_ist": f"{local:%Y-%m-%d %H:%M}", "gap": True},
                              drop_id=self.drop_id, due_at=at, detail=f"at {local:%Y-%m-%d %H:%M} IST",
                              expires_at=at + timedelta(days=2))

    # ---- 5. critic --------------------------------------------------------------------
    def evidence_text(self, ids) -> dict[int, str]:
        return {e["evidence_id"]: e["content"] for e in self.store.evidence(self.tid, ids=list(ids))}

    def critique(self) -> None:
        top = sorted(self.view or self.updates, key=lambda u: -abs(u["after"] - u["before"]))[:3]
        top = [u for u in top if u["counted"]]
        if not top:
            return
        ev = self.evidence_text({i for u in top for i in u["evidence_ids"]})
        payload = [{"finding_id": u["finding_id"], "claim": u["claim"], "result": u["result"],
                    "summary": u["summary"], "confidence": f"{u['before']:.0%} -> {u['after']:.0%}",
                    "evidence": {f"E{i}": excerpt(ev.get(i, ""), u["summary"]) for i in u["evidence_ids"]}}
                   for u in top if u["evidence_ids"]]
        if not payload:
            return
        out = self.llm.json(role="critic", system=P.CRITIC_SYSTEM, schema=P.CRITIC_SCHEMA, effort="medium",
                            prompt=f"Research question: {self.ctx['question']}\n\nFindings:\n"
                                   f"{json.dumps(payload, indent=1)}", max_tokens=6000)
        self.objections = out.get("objections", [])

    # ---- 6. compose + verify ------------------------------------------------------------
    def round_ids_since_sent(self) -> list[int]:
        last = R.last_sent_at(self.store.drops(self.tid))
        return [self.drop_id] + [d["drop_id"] for d in self.store.drops(self.tid) if d["status"] == "held"
                                 and d["finished_at"] and (last is None or d["finished_at"] > last)]

    def research_so_far(self) -> list[dict]:
        """Every claim of the topic with how far it may be taken, and the results that say so."""
        history = self.store.ledger_history(self.tid)
        out = []
        for f in self.store.findings(self.tid):
            if f["status"] == "dropped":
                continue
            past = [h for h in history if h.get("finding_id") == f["finding_id"] and h.get("result") != "blocked"]
            counted = [h for h in past if h.get("counted")]
            results = [h for h in past if h in counted[-1:] or h in past[-1:]]       # what moved it, and the latest
            kinds = {k for h in past for k in h.get("kinds", [])}
            p = L.prob(f["log_odds"])
            out.append({"finding_id": f["finding_id"], "claim": f["claim"], "confidence": round(p, 2),
                        "standing": R.standing(p, kinds),
                        "results": [{"on": str(h["at"])[:10], "result": h.get("result"), "summary": h.get("summary"),
                                     "evidence_ids": h.get("cited") or []} for h in results]})
        order = {"proven": 0, "disproved": 1, "open": 2}
        return sorted(out, key=lambda x: order[x["standing"]])

    def compose(self) -> None:
        drop_ev = [e for did in self.round_ids_since_sent() for e in self.store.evidence(self.tid, drop_id=did)]
        so_far = self.research_so_far()
        new_ids = {e["evidence_id"] for e in drop_ev}
        older = list(dict.fromkeys(i for c in so_far for r in c["results"] for i in r["evidence_ids"]
                                   if i not in new_ids))[:OLDER_EVIDENCE]
        old_ev = [e for e in (self.store.evidence(self.tid, ids=older) if older else [])
                  if e["source_type"] in ("tool", "filing")]
        # Numbers may come from tool results and official documents; web pages are shown to the lead
        # for context only, so a number found nowhere else fails the verifier.
        tool_ev = {e["evidence_id"]: e["content"] for e in old_ev + drop_ev if e["source_type"] in ("tool", "filing")}
        web_ev = {e["evidence_id"]: e["content"] for e in drop_ev if e["source_type"] == "web"}
        view = self.view or self.updates
        for u in view:
            if not u["evidence_ids"] and u["result"] == "earlier round":
                f = next((x for x in self.store.findings(self.tid) if x["finding_id"] == u["finding_id"]), None)
                u["evidence_ids"] = [i for i in (f or {}).get("evidence_ids") or [] if i in tool_ev or i in web_ev][-5:]
        cited = {i for u in view for i in u["evidence_ids"]} | {
            m["evidence_id"] for m in self.ctx["recent_moves"] if m.get("evidence_id")} | {
            i for c in so_far for r in c["results"] for i in r["evidence_ids"]}
        said = {i: " ".join([u["summary"] for u in view if i in u["evidence_ids"]]
                            + [r["summary"] or "" for c in so_far for r in c["results"] if i in r["evidence_ids"]])
                for i in cited}
        payload = {
            "brief": {k: self.ctx[k] for k in ("title", "question", "horizon", "markets", "stocks", "data_as_of",
                                                "last_drop", "drop_number")},
            "research_so_far": so_far,
            "recent_moves": self.ctx["recent_moves"],
            "ledger_changes": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in u.items()
                                if k in ("finding_id", "claim", "before", "after", "status", "result", "summary",
                                         "strength", "evidence_ids", "capped", "unverified")} for u in view],
            "why_now": self.decision.why if self.decision else "",
            "plan_notes": self.plan.get("notes", ""),
            "not_tested": [{"hypothesis_id": r.hypothesis_id, "why": r.stopped or (r.finding or {}).get("blocked_reason")}
                           for r in self.results if r.finding is None or r.finding["result"] == "blocked"],
            "critic_objections": self.objections,
            "backlog": self.ctx["backlog"],
            "evidence": {f"E{i}": excerpt(tool_ev[i], said.get(i, "")) for i in sorted(cited) if i in tool_ev},
            "unverified_web": {f"E{i}": excerpt(web_ev[i], said.get(i, "")) for i in sorted(cited) if i in web_ev},
        }
        if self.ctx.get("data_map"):
            payload["data_map"] = self.ctx["data_map"]
        if self.ctx.get("dates_ahead"):
            payload["dates_ahead"] = self.ctx["dates_ahead"]
        prompt = (f"Write drop {self.ctx['drop_number']} for the stakeholders from this material (JSON):\n"
                  f"{json.dumps(payload, indent=1, default=str)}\n\n{P.COMPOSE_RULES}")
        is_open = {c["finding_id"] for c in so_far if c["standing"] == "open"}
        # A number the text doesn't source must come from this drop's own evidence, not an old one's.
        unsourced = [tool_ev[i] for i in tool_ev if i in new_ids]

        def write(p: str) -> tuple[dict, list[dict], list[dict]]:
            out = without_ids(self.llm.json(role="compose", system=self.lead_system, prompt=p, schema=P.COMPOSE_SCHEMA,
                                            effort="high", max_tokens=16000))
            return out, self.verify(out, tool_ev, unsourced), self.check_certainty(out, is_open, set(tool_ev))

        out, bad, firm = write(prompt)
        odds = self.odds_problem(out)
        silent = self.dates_left_out(out)
        if bad or firm or odds or silent:
            self.checkpoint("compose revision")
            fix = []
            if bad:
                fix.append("The verifier could not trace these numbers to any tool output (numbers from "
                           "unverified_web don't count). Correct them from the evidence or remove them:\n"
                           + "\n".join(f"- {b['where']}: {b['text']!r}" for b in bad[:40]))
            if firm:
                fix.append("These paragraphs are marked established but aren't. Reword them as open and mark them "
                           "unsettled, or keep only what the evidence shows:\n"
                           + "\n".join(f"- {b['where']}: {b['text']}" for b in firm))
            if odds:
                fix.append(odds)
            if silent:
                fix.append("The draft doesn't mention these dates from dates_ahead. Say what hangs on each, in the "
                           "answer or the first section, or say in weak_spots why it doesn't matter, with the date:\n"
                           + "\n".join(f"- {d['date']} (E{d['evidence_id']}, {d['holds']})" for d in silent))
            out, bad, firm = write(prompt + "\n\nYour draft:\n" + json.dumps(out) + "\n\n" + "\n\n".join(fix)
                                   + "\n\nReturn the full JSON again.")
            if self.odds_problem(out):                   # no odds rather than wrong ones
                out["cases"] = [{**c, "odds_in_10": 0} for c in out["cases"]]
        self.composed, self.unverified, self.overstated = out, bad, firm
        # A search a worker ran but the drop doesn't use isn't a source of the drop.
        used = {i for _, _, ids in self._texts(out) for i in ids}
        used |= {i for u in view if u.get("unverified") for i in u["evidence_ids"]}
        self.sources = {e["evidence_id"]: self.source_line(e) for e in old_ev + drop_ev
                        if e["source_type"] in ("tool", "filing", "web")
                        and (e["source_type"] != "web" or e["evidence_id"] in used)}

    def source_line(self, e: dict) -> dict:
        """source_of, and for a table the data agent loaded, the place its figures come from."""
        out = source_of(e)
        if not self.any_data or e["source_type"] != "tool" or not e["source_ref"].startswith(("sql ", "series_stats ")):
            return out
        links = []
        for name in dict.fromkeys(re.findall(r"\b(?:ds|scratch)_([a-z0-9_]+?)(?:_latest)?\b", e["source_ref"])):
            try:
                spec = self.store.feed(name)["spec"]
            except StateError:
                continue
            url = spec["url"] if "{" not in spec["url"] else spec["source"].get("homepage") or ""
            if url.startswith(("https://", "http://")):
                links.append({"url": url, "title": f"{spec['source']['name']}: {spec['title']}"
                              + (" (a stand-in)" if spec.get("stand_in") else "")})
        return {**out, "links": links[:4], "text": "" if links else out["text"]}

    @staticmethod
    def check_certainty(out: dict, is_open: set[int], solid: set[int]) -> list[dict]:
        """Paragraphs that call themselves established but lean on an open claim or on no evidence."""
        bad = []
        for where, p in _paragraphs(out):
            if p["certainty"] != "established":
                continue
            leans = sorted(set(p["finding_ids"]) & is_open)
            if leans:
                bad.append({"where": where, "text": "relies on open claim " + ", ".join(f"F{i}" for i in leans)})
            elif not set(p["evidence_ids"]) & solid:
                bad.append({"where": where, "text": "cites no tool output or filing"})
        return bad

    def dates_left_out(self, out: dict) -> list[dict]:
        """Dates still to come in the topic's data that neither the article nor the admin's notes mention."""
        said = "\n".join([t for _, t, _ in self._texts(out)] + out["next_steps"] + out["weak_spots"])
        return [d for d in self.ctx.get("dates_ahead") or [] if not datamap.names_date(said, d["date"])]

    @staticmethod
    def odds_problem(out: dict) -> str | None:
        odds = [c["odds_in_10"] for c in out.get("cases", [])]
        if not any(odds) or (sum(odds) == 10 and min(odds) > 0):
            return None
        return f"cases: odds_in_10 are {odds}. They must each be 1-9 and add up to 10, or all be 0."

    def close_questions(self) -> None:
        """Once the drop is going out: questions it really answers are done. The others stay owed."""
        ours = {b["item_id"] for b in self.ctx["backlog"]}
        self.store.set_backlog_status(self.tid, [a["item_id"] for a in self.composed.get("backlog_answers", [])
                                                 if a["item_id"] in ours and a.get("complete", True)], "answered")

    @staticmethod
    def _texts(out: dict):
        """Every checked text of the article: (where, text, evidence ids)."""
        rest = []
        for name in ("answer", "whats_new"):
            rest.append((name, out[name]["text"], out[name]["evidence_ids"]))
        for i, f in enumerate(out["figures"]):
            rest.append((f"figures[{i}]", f"{f['label']}: {f['value']}; {f['compared_with']}", f["evidence_ids"]))
        rest += [(where, p["text"], p["evidence_ids"]) for where, p in _paragraphs(out)]
        rest += [(f"{where} heading", s["heading"], [i for p in s["paragraphs"] for i in p["evidence_ids"]])
                 for where, s in ((f"sections[{n}]", s) for n, s in enumerate(out["sections"]))]
        for name in ("cases", "would_change_this"):
            rest += [(f"{name}[{i}]", x["text"], x["evidence_ids"]) for i, x in enumerate(out[name])]
        rest += [(f"backlog #{a['item_id']}", a["answer"], a["evidence_ids"]) for a in out["backlog_answers"]]
        # The headline has no citation of its own: the article under it is its source.
        yield "headline", out["headline"], sorted({i for _, _, ids in rest for i in ids})
        yield from rest
        for a in out["objection_answers"]:
            yield f"objection on F{a['finding_id']}", a["answer"], a["evidence_ids"]

    def verify(self, out: dict, tool_ev: dict[int, str], unsourced: list[str]) -> list[dict]:
        bad = []
        for where, text, ids in self._texts(out):
            for n in check_text(text, [tool_ev[i] for i in ids if i in tool_ev], unsourced):
                bad.append({"where": where, **n})
        return bad

    # ---- quality gates (code) -------------------------------------------------------------
    def quality_gates(self) -> None:
        g = self.gates
        hyps = self.plan.get("hypotheses", [])
        by_h = {r.hypothesis_id: r for r in self.results}
        untested = [h["id"] for h in hyps if by_h.get(h["id"]) is None or by_h[h["id"]].finding is None]
        if self.parked:
            g.append({"gate": "hypotheses waiting on data", "ok": True,
                      "detail": ", ".join(self.parked) + " (re-tested when the data agent delivers)"})
        blocked_no_reason = [r.hypothesis_id for r in self.results if r.finding and r.finding["result"] == "blocked"
                             and not r.finding["blocked_reason"].strip()]
        g.append({"gate": "every hypothesis tested or blocked with a reason",
                  "ok": not untested and not blocked_no_reason,
                  "detail": ", ".join(untested + blocked_no_reason) or ""})
        view = self.view or self.updates
        ev_ids = {i for u in view for i in u["evidence_ids"]}
        kinds = {u["kind"] for u in view if u["evidence_ids"] and u["kind"]}
        g.append({"gate": "at least 3 pieces of evidence from 2 kinds of source",
                  "ok": len(ev_ids) >= 3 and len(kinds) >= 2, "detail": f"{len(ev_ids)} pieces, kinds: {sorted(kinds)}"})
        weak_patterns = [r.hypothesis_id for r in self.results if r.finding and r.finding["kind"] == "quant"
                         and r.finding["result"] in ("supports", "contradicts")
                         and (r.finding["n_cases"] is None or not r.finding["baseline"].strip())]
        g.append({"gate": "pattern claims report sample size and baseline", "ok": not weak_patterns,
                  "detail": ", ".join(weak_patterns)})
        oos = [r.hypothesis_id for r in self.results if r.finding and r.finding["strength"] == "strong"
               and not r.finding["out_of_sample"]]
        g.append({"gate": "strong pattern claims have an out-of-sample check", "ok": not oos, "detail": ", ".join(oos)})
        answered = {a["finding_id"] for a in self.composed.get("objection_answers", [])}
        open_obj = [o for o in self.objections if o["severity"] == "major" and o["finding_id"] not in answered]
        g.append({"gate": "critic objections answered", "ok": not open_obj,
                  "detail": f"{len(open_obj)} major objection(s) unanswered" if open_obj else ""})
        unhandled = [b["item_id"] for b in self.ctx["backlog"]
                     if b["item_id"] not in {i for h in hyps for i in h.get("backlog_item_ids", [])}
                     and b["item_id"] not in {a["item_id"] for a in self.composed.get("backlog_answers", [])}]
        g.append({"gate": "backlog items handled", "ok": not unhandled,
                  "detail": ", ".join(f"#{i}" for i in unhandled)})
        g.append({"gate": "every number traced to a tool output", "ok": not self.unverified,
                  "detail": f"{len(self.unverified)} untraced number(s), marked in the drop" if self.unverified else ""})
        g.append({"gate": "nothing open is stated as established", "ok": not self.overstated,
                  "detail": "; ".join(f"{o['where']} {o['text']}" for o in self.overstated)})
        if self.ctx.get("dates_ahead"):
            left = self.dates_left_out(self.composed)
            g.append({"gate": "dates still to come are dealt with", "ok": not left,
                      "detail": ", ".join(d["date"] for d in left)})
        thin = [r.hypothesis_id for r in self.results if r.finding and r.finding["result"] == "inconclusive"
                and r.tool_calls < 5]
        g.append({"gate": "'no evidence' only after 5+ searches", "ok": not thin, "detail": ", ".join(thin)})
        g.append({"gate": "plan passed review", "ok": not self.plan_issues, "detail": "; ".join(self.plan_issues)})


def run_drop(store: Store, llm: LLM, market_con, topic_id: int, drop_id: int, out_dir: Path | None = None,
             as_of=None) -> DropRun:
    """Run a pending drop to completion. Returns the DropRun; the drop row ends done, failed
    or cancelled. Raises nothing for budget/pause stops (recorded on the drop instead)."""
    topic = store.get_topic(topic_id)
    resuming = store.get_drop(topic_id, drop_id)["status"] == "approved"
    store.start_drop(topic_id, drop_id)
    tb = Toolbox(market_con, store, topic_id, drop_id, as_of=as_of)
    run = DropRun(store, llm, tb, topic, drop_id, market_con=market_con)
    try:
        run.checkpoint("context")
        tb.topic = topic
        if run.any_data and as_of is None and datamap.build(store, llm, market_con, topic, drop_id):
            run.checkpoint("data map")
        run.ctx = ctxmod.gather(store, tb, topic, drop_id)
        if resuming:
            run.load_approved_plan()
        else:
            run.checkpoint("plan")
            run.make_plan()
            if run.needs_approval():
                store.set_drop_awaiting(topic_id, drop_id)
                run.awaiting_approval = True
                return run
        run.checkpoint("test")
        run.run_workers()
        run.checkpoint("update confidence")
        run.update_ledger()
        run.checkpoint("readiness")
        run.park_waiting()
        decision = run.check_readiness()
        run.checkpoint("book wake-ups")
        run.book_wakeups()
        if not decision.send:
            if decision.rule == "min_gap":
                run.hold_for_gap()
            store.finish_drop(topic_id, drop_id, status="held", summary=f"held: {decision.why}")
            _log_quality(store, run)
            return run
        run.checkpoint("critic")
        run.critique()
        run.checkpoint("compose")
        run.compose()
        run.quality_gates()
        if decision.rule not in R.FORCED and not all(_gate(run, name) for name in HOLD_GATES):
            why = "quality gates failed: " + "; ".join(
                f"{g['gate']} ({g['detail']})" for g in run.gates
                if not g["ok"] and g["gate"] in HOLD_GATES)
            store.log(topic_id, "engine", "readiness", json.dumps({"drop_id": drop_id, "send": False,
                                                                   "rule": "quality", "why": why}))
            store.finish_drop(topic_id, drop_id, status="held", summary=f"held: {why}")
            _log_quality(store, run)
            return run
        run.close_questions()
        html = render_html(run)
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"topic{topic_id}-drop{drop_id}.html").write_text(html)
        store.finish_drop(topic_id, drop_id, status="done", summary=run.composed.get("headline"), email_html=html)
        _log_quality(store, run)
    except BudgetStop as e:
        status = "cancelled" if "no longer active" in str(e) else "failed"
        store.finish_drop(topic_id, drop_id, status=status, error=f"stopped at {run.step}: {e}")
    except LLMError as e:
        store.finish_drop(topic_id, drop_id, status="failed", error=str(e))
    except StateError as e:
        store.finish_drop(topic_id, drop_id, status="failed", error=f"{run.step}: {e}")
    except Exception as e:  # noqa: BLE001 - record, then re-raise for the operator
        store.finish_drop(topic_id, drop_id, status="failed", error=f"{run.step}: {e.__class__.__name__}: {e}")
        raise
    finally:
        if not run.awaiting_approval:          # a plan waiting for approval has run no workers yet
            _strip_news(store, drop_id)
    return run


def _strip_news(store: Store, drop_id: int) -> None:
    from research_agent.news.access import strip_world_news

    try:
        strip_world_news(store, drop_id=drop_id)
    except Exception:  # noqa: BLE001 - the sweep retries it
        log.exception("could not strip World News text from drop %s", drop_id)


def _gate(run: DropRun, name: str) -> bool:
    return next((g["ok"] for g in run.gates if g["gate"] == name), True)


def _log_quality(store: Store, run: DropRun) -> None:
    store.log(run.tid, "engine", "drop_quality", json.dumps({
        "drop_id": run.drop_id, "gates": {g["gate"]: g["ok"] for g in run.gates}, "untraced": len(run.unverified),
        "findings_moved": sum(1 for u in run.updates if u["counted"]), "hypotheses": len(run.plan["hypotheses"]),
        "sent": bool(run.decision and run.decision.send and run.composed), "parked": run.parked,
        "workers": [{"id": r.hypothesis_id, "tokens": r.tokens, "tool_calls": r.tool_calls, "stopped": r.stopped}
                    for r in run.results]}))
