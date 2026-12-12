"""Runs one research drop end to end (design doc: research engine, six steps).

  1 gather context (code)      2 plan (lead) + review (small model) + code checks
  3 test (workers, parallel)   4 update confidence (code, ledger)
  5 critic (small model) + verifier (code)
  6 compose (lead, JSON) -> HTML template

Everything is written through state.store.Store. can_run(topic_id) and the budgets are
checked before every step and every LLM call (inside LLM.create). A pause, close or budget
stop ends the drop; findings already written stay in the ledger.
"""

from __future__ import annotations

import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from research_agent.engine import context as ctxmod
from research_agent.engine import ledger as L
from research_agent.engine import prompts as P
from research_agent.engine.budget import BudgetStop, WorkerBudget
from research_agent.engine.llm import LLM, LLMError
from research_agent.engine.render import render_html
from research_agent.engine.toolbox import Toolbox
from research_agent.engine.verify import check_text
from research_agent.engine.worker import WorkerResult, run_worker
from research_agent.state.store import StateError, Store

log = logging.getLogger(__name__)

EVIDENCE_CHARS_FOR_LEAD = 1500
AGENT_ANGLE_SHARE = 0.2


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

    @property
    def tid(self) -> int:
        return self.topic["topic_id"]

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
        plan = self.llm.json(role="plan", system=P.LEAD_SYSTEM, prompt=prompt, schema=P.PLAN_SCHEMA, effort="high")
        issues = self.code_check_plan(plan)
        self.checkpoint("plan review")
        review = self.llm.json(role="reviewer", system=P.REVIEW_SYSTEM, schema=P.REVIEW_SCHEMA, effort="low",
                               prompt=f"Brief:\n{self.ctx['question']}\n\nPlan:\n{json.dumps(plan, indent=1)}",
                               max_tokens=4000)
        issues += [f"reviewer: {i}" for i in review.get("issues", []) if not review.get("ok")]
        if issues:
            self.checkpoint("plan revision")
            plan = self.llm.json(role="plan", system=P.LEAD_SYSTEM, schema=P.PLAN_SCHEMA, effort="high",
                                 prompt=prompt + "\n\nYour first plan:\n" + json.dumps(plan, indent=1)
                                 + "\n\nFix these issues:\n- " + "\n- ".join(issues))
            issues = self.code_check_plan(plan)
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
        ids = [h["id"] for h in hyps]
        if len(set(ids)) != len(ids):
            for n, h in enumerate(hyps, 1):
                h["id"] = f"H{n}"
        return issues

    def needs_approval(self) -> bool:
        return self.ctx["drop_number"] <= self.topic["config"]["plan_approval_drops"]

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
            plan = self.llm.json(role="plan", system=P.LEAD_SYSTEM, schema=P.PLAN_SCHEMA, effort="high",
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
            f"Latest data in the database: {json.dumps(self.ctx['data_as_of'])}. Use no data after these dates.",
            f"Your hypothesis {h['id']}: {h['statement']}",
            f"Suggested test: {h['test']}",
            f"It is disproved if: {h['disproof']}",
            f"Current ledger view: {ledger_line['claim']} at {ledger_line['confidence']:.0%}" if ledger_line
            else "This is a new claim; no ledger view yet.",
            "Other workers (don't duplicate): " + ("; ".join(others) or "none"),
            f"Stop rules: at most {self.llm.budget.gs.worker_max_tool_calls} tool calls; submit when the "
            "hypothesis is decided or the data can't decide it.",
        ])

    def run_workers(self) -> None:
        hyps = self.plan["hypotheses"]
        self.tb.topic = self.topic
        self.tb.hypothesis_ids = {h["id"] for h in hyps}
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
            ev = L.Evidence(direction=f["result"], bucket=f["strength"], origin=f["origin"] or f"worker:{r.hypothesis_id}",
                            kind=f["kind"], n_cases=f["n_cases"], out_of_sample=f["out_of_sample"],
                            evidence_ids=tuple(f["evidence_ids"]))
            up = L.update(current[fid]["log_odds"], [ev], seen)
            if up.counted:
                kinds.add(f["kind"])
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
                                          "origins": [c["origin"] for c in up.counted], "kinds": sorted(kinds)})
            current[fid] = {**current[fid], "log_odds": up.after, "evidence_ids": ev_ids, "status": status}
            self.updates.append({"hypothesis_id": r.hypothesis_id, "finding_id": fid,
                                 "claim": current[fid].get("claim") or h["new_claim"],
                                 "before": L.prob(up.before), "after": L.prob(up.after), "capped": up.capped,
                                 "counted": up.counted, "ignored": up.ignored, "status": status,
                                 "result": f["result"], "summary": f["summary"], "evidence_ids": f["evidence_ids"],
                                 "strength": up.counted[0]["bucket"] if up.counted else f["strength"],
                                 "kind": f["kind"]})

    # ---- 5. critic --------------------------------------------------------------------
    def evidence_text(self, ids) -> dict[int, str]:
        return {e["evidence_id"]: e["content"] for e in self.store.evidence(self.tid, ids=list(ids))}

    def critique(self) -> None:
        top = sorted(self.updates, key=lambda u: -abs(u["after"] - u["before"]))[:3]
        top = [u for u in top if u["counted"]]
        if not top:
            return
        ev = self.evidence_text({i for u in top for i in u["evidence_ids"]})
        payload = [{"finding_id": u["finding_id"], "claim": u["claim"], "result": u["result"],
                    "summary": u["summary"], "confidence": f"{u['before']:.0%} -> {u['after']:.0%}",
                    "evidence": {f"E{i}": ev.get(i, "")[:EVIDENCE_CHARS_FOR_LEAD] for i in u["evidence_ids"]}}
                   for u in top]
        out = self.llm.json(role="critic", system=P.CRITIC_SYSTEM, schema=P.CRITIC_SCHEMA, effort="medium",
                            prompt=f"Research question: {self.ctx['question']}\n\nFindings:\n"
                                   f"{json.dumps(payload, indent=1)}", max_tokens=6000)
        self.objections = out.get("objections", [])

    # ---- 6. compose + verify ------------------------------------------------------------
    def compose(self) -> None:
        drop_ev = self.store.evidence(self.tid, drop_id=self.drop_id)
        tool_ev = {e["evidence_id"]: e["content"] for e in drop_ev if e["source_type"] == "tool"}
        cited = {i for u in self.updates for i in u["evidence_ids"]} | {
            m["evidence_id"] for m in self.ctx["recent_moves"] if m.get("evidence_id")}
        payload = {
            "brief": {k: self.ctx[k] for k in ("title", "question", "horizon", "markets", "stocks", "data_as_of",
                                                "last_drop", "drop_number")},
            "recent_moves": self.ctx["recent_moves"],
            "ledger_changes": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in u.items()
                                if k in ("finding_id", "claim", "before", "after", "status", "result", "summary",
                                         "strength", "evidence_ids", "capped")} for u in self.updates],
            "not_tested": [{"hypothesis_id": r.hypothesis_id, "why": r.stopped or (r.finding or {}).get("blocked_reason")}
                           for r in self.results if r.finding is None or r.finding["result"] == "blocked"],
            "critic_objections": self.objections,
            "backlog": self.ctx["backlog"],
            "evidence": {f"E{i}": tool_ev[i][:EVIDENCE_CHARS_FOR_LEAD] for i in sorted(cited) if i in tool_ev},
        }
        prompt = (f"Write drop {self.ctx['drop_number']} for the stakeholders from this material (JSON):\n"
                  f"{json.dumps(payload, indent=1, default=str)}\n\n"
                  "Rules: every number must be copied from the evidence and cite its evidence ID in "
                  "evidence_ids. Percentages may be written from fractions (0.042 -> 4.2%). Don't restate "
                  "the ledger table (code renders it); explain what moved the view and why. Answer each "
                  "critic objection. Answer backlog questions the material covers; never name who asked. "
                  "If little changed, set no_material_change and keep it short. Use INR for NSE and USD "
                  "for US figures. weak_spots lists what is thin or untested.")
        out = self.llm.json(role="compose", system=P.LEAD_SYSTEM, prompt=prompt, schema=P.COMPOSE_SCHEMA,
                            effort="high", max_tokens=16000)
        bad = self.verify(out, tool_ev)
        if bad:
            self.checkpoint("compose revision")
            fix = "\n".join(f"- {b['where']}: {b['text']!r}" for b in bad[:40])
            out = self.llm.json(role="compose", system=P.LEAD_SYSTEM, schema=P.COMPOSE_SCHEMA, effort="high",
                                prompt=prompt + "\n\nYour draft:\n" + json.dumps(out) + "\n\nThe verifier could not "
                                "trace these numbers to any tool output. Correct them from the evidence or remove "
                                "them, and return the full JSON again:\n" + fix)
            bad = self.verify(out, tool_ev)
        self.composed, self.unverified = out, bad
        answered = [a["item_id"] for a in out.get("backlog_answers", [])
                    if a["item_id"] in {b["item_id"] for b in self.ctx["backlog"]}]
        self.store.set_backlog_status(self.tid, answered, "answered")

    @staticmethod
    def _texts(out: dict):
        yield "headline", out.get("headline", ""), []
        yield "summary", out.get("summary", ""), []
        for si, s in enumerate(out.get("sections", [])):
            for ii, it in enumerate(s.get("items", [])):
                yield f"sections[{si}].items[{ii}]", it["text"], it["evidence_ids"]
        for a in out.get("backlog_answers", []):
            yield f"backlog #{a['item_id']}", a["answer"], a["evidence_ids"]
        for a in out.get("objection_answers", []):
            yield f"objection on F{a['finding_id']}", a["answer"], a["evidence_ids"]

    def verify(self, out: dict, tool_ev: dict[int, str]) -> list[dict]:
        allv = list(tool_ev.values())
        bad = []
        for where, text, ids in self._texts(out):
            for n in check_text(text, [tool_ev[i] for i in ids if i in tool_ev], allv):
                bad.append({"where": where, **n})
        return bad

    # ---- quality gates (code) -------------------------------------------------------------
    def quality_gates(self) -> None:
        g = self.gates
        hyps = self.plan.get("hypotheses", [])
        by_h = {r.hypothesis_id: r for r in self.results}
        untested = [h["id"] for h in hyps if by_h.get(h["id"]) is None or by_h[h["id"]].finding is None]
        blocked_no_reason = [r.hypothesis_id for r in self.results if r.finding and r.finding["result"] == "blocked"
                             and not r.finding["blocked_reason"].strip()]
        g.append({"gate": "every hypothesis tested or blocked with a reason",
                  "ok": not untested and not blocked_no_reason,
                  "detail": ", ".join(untested + blocked_no_reason) or ""})
        ev_ids = {i for u in self.updates for i in u["evidence_ids"]}
        kinds = {u["kind"] for u in self.updates if u["evidence_ids"]}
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
    run = DropRun(store, llm, tb, topic, drop_id)
    try:
        run.checkpoint("context")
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
        run.checkpoint("critic")
        run.critique()
        run.checkpoint("compose")
        run.compose()
        run.quality_gates()
        html = render_html(run)
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"topic{topic_id}-drop{drop_id}.html").write_text(html)
        store.finish_drop(topic_id, drop_id, status="done", summary=run.composed.get("headline"), email_html=html)
        store.log(topic_id, "engine", "drop_quality", json.dumps({
            "drop_id": drop_id, "gates": {g["gate"]: g["ok"] for g in run.gates}, "untraced": len(run.unverified),
            "findings_moved": sum(1 for u in run.updates if u["counted"]), "hypotheses": len(run.plan["hypotheses"]),
            "workers": [{"id": r.hypothesis_id, "tokens": r.tokens, "tool_calls": r.tool_calls, "stopped": r.stopped}
                        for r in run.results]}))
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
    return run
