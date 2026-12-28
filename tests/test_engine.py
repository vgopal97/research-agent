"""Research engine (milestone 2) with a scripted fake model: no network, no API key."""

import json
import math
import re
from types import SimpleNamespace as NS

import pytest

from research_agent import db
from research_agent.engine import ledger as L
from research_agent.engine import prompts as P
from research_agent.engine import worker as W
from research_agent.engine.budget import DropBudget, call_cost
from research_agent.engine.drop import run_drop
from research_agent.engine.llm import LLM
from research_agent.engine.providers import ModelSpec, Reply, ToolCall, Usage
from research_agent.engine.verify import check_text, numbers_in_text
from research_agent.market import ingest
from research_agent.state.config import GlobalSettings, TopicConfig
from research_agent.state.store import Store, make_engine, resolve_stocks
from synth import FakeClient, build_market


# ---------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def mkt():
    return build_market()


@pytest.fixture(scope="module")
def market_db(tmp_path_factory, mkt):
    path = tmp_path_factory.mktemp("db") / "m.duckdb"
    con = db.connect(path)
    client = FakeClient(mkt)
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[-1], client)
    ingest.ingest_nse_indices(con, mkt.days[0], mkt.days[-1], client)
    con.close()
    return path


@pytest.fixture
def store(tmp_path):
    return Store(make_engine(tmp_path / "state.sqlite"))


def make_topic(store, market_db, **cfg):
    refs, warn = resolve_stocks([("NSE", "ALPHA"), ("NSE", "BETA")], market_db)
    assert not warn
    tid = store.create_topic(title="Alpha vs Beta", question="Does ALPHA keep beating BETA after results?",
                             markets=["NSE"], stocks=refs, stakeholders=[("Asha", "asha@example.com")],
                             config=TopicConfig(**{"plan_approval_drops": 0, **cfg}), start=True)
    store.add_backlog(tid, "How volatile is ALPHA lately?", source="stakeholder")
    return tid


# ---------------------------------------------------------------- fake model

def text(t):
    return ("text", t)


def tool_use(i, name, inp):
    return ("tool", ToolCall(f"tu{i}", name, inp))


def resp(content, stop="end_turn", usage=None):
    u = usage or {"input_tokens": 1000, "output_tokens": 200}
    return Reply(text="".join(c[1] for c in content if c[0] == "text"),
                 tool_calls=[c[1] for c in content if c[0] == "tool"],
                 stop={"end_turn": "end", "tool_use": "tool_use"}.get(stop, stop),
                 usage=Usage(u["input_tokens"], u["output_tokens"]), model="fake", provider="fake")


FAKE_MODELS = {r: ModelSpec("fake", f"fake-{r}") for r in ("lead", "worker", "reviewer", "critic", "router")}


class FakeModel:
    """A provider that routes on the system prompt / schema, like a model playing each role."""
    name = "fake"

    def __init__(self, mkt, on_worker=None, worker_script=None):
        self.mkt, self.n = mkt, 0
        self.log: list[str] = []
        self.on_worker = on_worker
        self.worker_script = worker_script
        self.compose_calls = 0
        self.seen_models: set[str] = set()
        self.wakeups: list[dict] = []
        self.narrow_links: list[str] = []

    def complete(self, *, model, system, messages, tools=None, schema=None, effort=None, max_tokens=16000):
        self.n += 1
        self.seen_models.add(model)
        sysmsg = system
        if sysmsg == P.LEAD_SYSTEM and schema is P.PLAN_SCHEMA:
            self.log.append("plan")
            return resp([text(json.dumps(self.plan()))])
        if sysmsg == P.REVIEW_SYSTEM:
            self.log.append("review")
            return resp([text(json.dumps({"ok": True, "issues": [], "narrow_links": self.narrow_links}))])
        if sysmsg == P.CRITIC_SYSTEM:
            self.log.append("critic")
            prompt = messages[0]["content"]
            fid = int(re.search(r'"finding_id": (\d+)', prompt).group(1))
            return resp([text(json.dumps({"objections": [
                {"finding_id": fid, "objection": "One window only.", "severity": "major"}]}))])
        if sysmsg == P.LEAD_SYSTEM and schema is P.WAKEUP_SCHEMA:
            self.log.append("wakeup")
            return resp([text(json.dumps({"schedule_wakeup": self.wakeups}))])
        if sysmsg == P.LEAD_SYSTEM and schema is P.COMPOSE_SCHEMA:
            self.log.append("compose")
            self.compose_calls += 1
            return resp([text(json.dumps(self.compose(messages[0]["content"])))])
        if sysmsg == W.SYSTEM:
            self.log.append("worker")
            if self.on_worker:
                self.on_worker()
            return self.worker(messages)
        if hasattr(self, "router") and messages and "<stakeholder_message>" in str(messages[0]["content"]):
            self.log.append("router")
            return resp([text(json.dumps(self.router(messages[0]["content"])))])
        raise AssertionError("unexpected call")

    def plan(self):
        start, end = str(self.mkt.days[150]), str(self.mkt.days[-1])
        h = lambda i, st, origin, kind, bl=(): {  # noqa: E731
            "id": f"H{i}", "statement": st, "finding_id": None, "new_claim": st, "why_it_matters": "core",
            "test": f"price_stats {start}..{end}", "disproof": "ALPHA lags", "origin": origin,
            "backlog_item_ids": list(bl), "kind": kind}
        return {"hypotheses": [h(1, "ALPHA outperformed the Nifty 50 recently", "brief", "quant", [1]),
                               h(2, "BETA is less volatile than ALPHA", "agent_angle", "quant"),
                               h(3, "Promoter selling explains BETA's lag", "contrary", "filings")],
                "notes": "test"}

    def worker(self, messages):
        brief = messages[0]["content"]
        hid = re.search(r"Your hypothesis (H\d)", brief).group(1)
        last = messages[-1]["content"]
        if self.worker_script:
            return self.worker_script(hid, messages)
        start, end = str(self.mkt.days[150]), str(self.mkt.days[-1])
        if isinstance(last, str):
            if hid == "H3":
                return resp([tool_use(30, "sql", {"query": "SELECT count(*) AS n FROM corporate_actions"})],
                            stop="tool_use")
            sym = "ALPHA" if hid == "H1" else "BETA"
            return resp([text("Checking."), tool_use(int(hid[1]) * 10, "price_stats",
                                                     {"symbol": sym, "exchange": "NSE", "start": start, "end": end})],
                        stop="tool_use")
        if isinstance(last, list) and last and last[0].get("type") == "tool_result":
            eid = int(re.search(r"evidence_id: E(\d+)", last[0]["content"]).group(1))
            f = {"H1": dict(result="supports", strength="strong", kind="quant", n_cases=40, out_of_sample=False),
                 "H2": dict(result="contradicts", strength="moderate_strong", kind="quant", n_cases=170,
                            out_of_sample=True),
                 "H3": dict(result="blocked", strength="anecdotal", kind="filings", n_cases=None,
                            out_of_sample=False)}[hid]
            return resp([tool_use(99, "submit_finding", {
                **f, "summary": f"{hid} done", "baseline": "Nifty 50", "evidence_ids": [eid, 999999],
                "origin": f"prices:{hid}", "searches": ["price_stats"],
                "blocked_reason": "no promoter holding data" if hid == "H3" else ""})], stop="tool_use")
        return resp([text("ok")])

    def compose(self, prompt):
        ev = json.loads(prompt[prompt.index("{"):prompt.index("\n\nRules:")])
        alpha = next(m for m in ev["recent_moves"] if m["symbol"] == "ALPHA")
        pct = f"{alpha['total_return'] * 100:.1f}%"
        wrong = "" if self.compose_calls > 1 else " It also rose 12.34% on one day."
        objs = ev["critic_objections"]
        return {
            "headline": "ALPHA still ahead", "no_material_change": False,
            "answer": {"text": f"ALPHA returned {pct} over the window.", "evidence_ids": []},
            "whats_new": {"text": "", "evidence_ids": []}, "cases": [], "would_change_this": [],
            "figures": [{"label": "ALPHA return", "value": pct, "compared_with": "",
                         "evidence_ids": [alpha["evidence_id"]]}],
            "sections": [{"heading": "ALPHA leads", "paragraphs": [
                {"text": f"ALPHA moved {pct} from 2025-01-02 to 2025-06-30 (E{alpha['evidence_id']}).{wrong}",
                 "evidence_ids": [alpha["evidence_id"]], "finding_ids": [], "certainty": "established"}]}],
            "backlog_answers": [{"item_id": 1, "answer": "See the volatility figures.", "evidence_ids": []}],
            "objection_answers": [{"finding_id": o["finding_id"], "objection": o["objection"],
                                   "answer": "Next drop tests two more windows.", "evidence_ids": []} for o in objs],
            "next_steps": ["Test results-day reactions."], "weak_spots": ["No ownership data."]}


def run(store, market_db, fake, tid, **budget_kw):
    did = store.request_drop(tid)
    t = store.get_topic(tid)
    gs = GlobalSettings(**budget_kw)
    llm = LLM(DropBudget(store, tid, did, TopicConfig.model_validate(t["config"]), gs), models=FAKE_MODELS,
              providers={"fake": fake})
    con = db.connect_readonly(market_db)
    try:
        return did, run_drop(store, llm, con, tid, did)
    finally:
        con.close()


# ---------------------------------------------------------------- ledger + verifier

def test_ledger_update_rules():
    up = L.update(0.0, [L.Evidence("supports", "strong", "a", "quant", n_cases=40, out_of_sample=True)])
    assert math.isclose(up.after, math.log(3.5))
    # strong without out-of-sample -> moderate; fewer than 20 cases -> anecdotal (no move)
    assert L.effective_bucket(L.Evidence("supports", "strong", "a", "quant", n_cases=40))[0] == "moderate"
    assert L.update(0.0, [L.Evidence("supports", "strong", "a", "quant", n_cases=12)]).after == 0.0
    # same origin counts once; cap at 1.5 per drop
    ev = [L.Evidence("supports", "moderate_strong", o, "filings") for o in ("x", "x", "y", "z")]
    up = L.update(0.0, ev)
    assert up.capped and up.after == 1.5 and len(up.counted) == 3 and up.ignored[0]["why"].startswith("same")
    up = L.update(0.0, [L.Evidence("supports", "weak", "x", "news")], seen_origins={"x"})
    assert up.after == 0.0
    assert L.update(1.0, [L.Evidence("contradicts", "moderate", "q", "news")]).after < 1.0
    assert L.update(0.0, [L.Evidence("inconclusive", "strong", "q", "quant")]).after == 0.0
    # settled: >0.85, moved <0.2 over 2 drops, 2+ kinds
    assert L.is_settled(2.2, [2.0, 2.1, 2.2], {"quant", "filings"})
    assert not L.is_settled(2.2, [2.0, 2.1, 2.2], {"quant"})
    assert not L.is_settled(2.2, [-1.0, 2.1, 2.2], {"quant", "filings"})
    assert not L.is_settled(0.5, [0.5, 0.5, 0.5], {"quant", "filings"})


def test_verifier():
    ev = [json.dumps({"total_return": 0.0391, "volatility": 0.2153, "turnover": 123456789.0,
                      "close": 1523.4, "n": 42})]
    assert check_text("Up 3.9% with 21.5% volatility, close 1,523.4, n = 42.", ev, ev) == []
    assert check_text("Turnover was ₹12.3 crore a day; fell 3.91%", ev, ev) == []
    bad = check_text("It rose 4.5% and closed at 1,600.", ev, ev)
    assert [b["text"] for b in bad] == ["4.5%", "1,600"]
    # dates, years, IDs, small counts are not checked
    assert numbers_in_text("On 2025-06-30, in 2024, see E12 and F3; 3 of 5 workers, 12 Mar") == []


def test_cost():
    assert math.isclose(call_cost("claude-opus-5-5", Usage(1_000_000, 100_000)), 6.0)
    assert math.isclose(call_cost("claude-haiku-5-5-20261201", Usage(0, 1_000_000)), 0.5)  # prefix match


# ---------------------------------------------------------------- end to end

def test_drop_end_to_end(store, market_db, mkt, tmp_path):
    tid = make_topic(store, market_db)
    fake = FakeModel(mkt)
    did, r = run(store, market_db, fake, tid)
    d = store.get_drop(tid, did)
    assert d["status"] == "done", d["error"]
    assert fake.seen_models == {"fake-lead", "fake-worker", "fake-reviewer", "fake-critic"}  # no router in a drop
    assert fake.log[:2] == ["plan", "review"] and fake.log.count("compose") == 2  # verifier forced one revision
    assert r.unverified == []
    html = d["email_html"]
    assert "ALPHA still ahead" in html and "How the view moved" in html and "Admin notes" in html
    assert "12.34" not in html and "not investment advice" in html
    assert d["cost_usd"] > 0 and d["tokens"] > 0

    findings = {f["claim"]: f for f in store.findings(tid)}
    h1 = findings["ALPHA outperformed the Nifty 50 recently"]
    assert math.isclose(h1["log_odds"], math.log(1.5))       # strong downgraded: no out-of-sample check
    assert 999999 not in h1["evidence_ids"]                   # invented evidence IDs are dropped
    h2 = findings["BETA is less volatile than ALPHA"]
    assert math.isclose(h2["log_odds"], -math.log(2.5))
    assert "Promoter selling explains BETA's lag" not in findings  # blocked: no ledger entry
    assert store.backlog(tid)[0]["status"] == "answered"
    gates = {g["gate"]: g["ok"] for g in r.gates}
    assert gates["every number traced to a tool output"] and gates["critic objections answered"]
    assert not gates["strong pattern claims have an out-of-sample check"]
    hist = store.ledger_history(tid)
    assert {h["drop_id"] for h in hist} == {did}

    # second drop updates the same claims by finding_id, and same origin counts once
    fake2 = FakeModel(mkt)
    plan = fake2.plan
    fake2.plan = lambda: {**plan(), "hypotheses": [
        {**h, "finding_id": h1["finding_id"] if h["id"] == "H1" else h2["finding_id"] if h["id"] == "H2" else None}
        for h in plan()["hypotheses"]]}
    did2, r2 = run(store, market_db, fake2, tid)
    assert store.get_drop(tid, did2)["status"] == "done"
    f2 = {f["finding_id"]: f for f in store.findings(tid)}
    assert math.isclose(f2[h1["finding_id"]]["log_odds"], math.log(1.5))  # origin prices:H1 already counted


def test_pause_mid_drop_cancels(store, market_db, mkt):
    tid = make_topic(store, market_db)
    def pause():  # parallel workers: only the first one pauses
        if store.get_topic(tid)["status"] == "active":
            try:
                store.transition(tid, "pause")
            except Exception:
                pass
    fake = FakeModel(mkt, on_worker=pause)
    did, r = run(store, market_db, fake, tid)
    d = store.get_drop(tid, did)
    assert d["status"] == "cancelled" and "no longer active" in d["error"], d["error"]
    assert "compose" not in fake.log
    assert fake.log.count("worker") <= 3   # each worker stops at its next check


def test_drop_token_budget_stops(store, market_db, mkt):
    tid = make_topic(store, market_db, drop_token_budget=10_000)
    fake = FakeModel(mkt)
    big = fake.complete

    def complete(**kw):
        r = big(**kw)
        r.usage = Usage(9_000, 2_000)
        return r
    fake.complete = complete
    did, _ = run(store, market_db, fake, tid)
    d = store.get_drop(tid, did)
    assert d["status"] == "failed" and "token budget" in d["error"]
    assert fake.log == ["plan"]


def test_worker_loop_detection_keeps_partial(store, market_db, mkt):
    tid = make_topic(store, market_db)
    start, end = str(mkt.days[150]), str(mkt.days[-1])

    def script(hid, messages):
        last = messages[-1]["content"]
        if isinstance(last, list) and any(b.get("type") == "text" and b["text"].startswith("Stop:") for b in last):
            eids = [int(x) for m in messages if m["role"] == "user" and isinstance(m["content"], list)
                    for b in m["content"] if b.get("type") == "tool_result"
                    for x in re.findall(r"evidence_id: E(\d+)", b["content"])]
            return resp([tool_use(9, "submit_finding", {
                "result": "inconclusive", "summary": "partial", "strength": "weak", "kind": "quant",
                "n_cases": None, "out_of_sample": False, "baseline": "", "evidence_ids": eids[:1],
                "origin": f"loop:{hid}", "searches": ["price_stats x3"], "blocked_reason": ""})], stop="tool_use")
        return resp([tool_use(len(messages), "price_stats",
                              {"symbol": "ALPHA", "exchange": "NSE", "start": start, "end": end})], stop="tool_use")

    fake = FakeModel(mkt, worker_script=script)
    did, r = run(store, market_db, fake, tid)
    assert store.get_drop(tid, did)["status"] == "done"
    stops = {x.stopped for x in r.results}
    assert stops <= {"same tool call 3 times", "4 calls with no new evidence"}
    assert all(x.finding and x.finding["summary"] == "partial" for x in r.results)
    # the shared query cache ran the identical price_stats once for the whole drop (plus context)
    tool_rows = [e for e in store.evidence(tid, drop_id=did) if e["source_type"] == "tool"]
    assert len(tool_rows) == 3  # 2 from context (different window) + 1 shared by 3 workers
