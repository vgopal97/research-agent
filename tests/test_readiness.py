"""Send when ready: readiness rules, held rounds, parked hypotheses, wake-ups and their scheduler steps."""

from __future__ import annotations

import re
import shutil
from datetime import date, datetime, timedelta


from research_agent import db
from research_agent import scheduler as SC
from research_agent.engine import readiness as R
from research_agent.engine import wakeups as WK
from research_agent.state.config import TopicConfig
from research_agent.state.store import utcnow
from test_engine import FakeModel, make_topic, market_db, mkt, resp, run, store, tool_use  # noqa: F401 (fixtures)

CFG = TopicConfig().model_dump()
NOW = datetime(2026, 12, 20, 6, 0)


def decide(**kw):
    base = dict(trigger="event", now=NOW, topic_started=NOW - timedelta(days=1), last_sent=NOW - timedelta(days=5),
                changes=[], questions_covered=[], untested=[], waiting_on_data=[], moved_this_round=1)
    return R.decide(CFG, **{**base, **kw})


def ch(before, after, fid=1):
    return {"finding_id": fid, "claim": "c", "status": "open", "before": before, "after": after, "new": before is None}


# ---------------------------------------------------------------- rules (pure code)

def test_rules():
    assert decide(trigger="admin", last_sent=NOW).send                                  # Run drop now
    assert not decide().send and decide().why == "no material change"
    d = decide(changes=[ch(0.5, 0.66)])
    assert d.send and d.rule == "material"                                               # 16 points
    assert not decide(changes=[ch(0.5, 0.6)]).send                                       # 10 points
    assert decide(changes=[ch(0.62, 0.71)]).send                                         # crossed 70%
    assert decide(changes=[ch(0.35, 0.29)]).send                                         # crossed 30%
    assert decide(changes=[ch(None, 0.75)]).send and not decide(changes=[ch(None, 0.6)]).send   # new claims
    assert decide(questions_covered=[4]).rule == "question"
    g = decide(changes=[ch(0.5, 0.9)], last_sent=NOW - timedelta(days=1))
    assert not g.send and g.rule == "min_gap"                                            # 2-day gap
    q = decide(last_sent=NOW - timedelta(days=14))
    assert q.send and q.rule == "max_silence" and q.quiet                                # short note


def test_first_drop_rules():
    first = dict(last_sent=None)
    assert decide(**first).rule == "first_drop"
    w = decide(**first, waiting_on_data=["H2"])
    assert not w.send and "H2" in w.why
    assert not decide(**first, moved_this_round=0).send
    late = decide(**first, waiting_on_data=["H2"], topic_started=NOW - timedelta(days=3))
    assert late.send and late.rule == "first_drop_deadline"


# ---------------------------------------------------------------- engine: held rounds

def test_round_held_when_nothing_moved(store, market_db, mkt):
    tid = make_topic(store, market_db)
    did1, _ = run(store, market_db, FakeModel(mkt), tid)          # admin run: sent
    assert store.get_drop(tid, did1)["status"] == "done"
    h = {f["claim"]: f["finding_id"] for f in store.findings(tid)}

    fake = FakeModel(mkt)
    plan = fake.plan
    fake.plan = lambda: {**plan(), "hypotheses": [{**x, "finding_id": h.get(x["new_claim"])} for x in plan()["hypotheses"]]}
    did2 = store.request_drop(tid, trigger="event", actor="scheduler")
    r2 = _run_existing(store, market_db, fake, tid, did2)
    d2 = store.get_drop(tid, did2)
    assert d2["status"] == "held" and d2["email_html"] is None, d2["error"]
    assert d2["summary"].startswith("held: ") and r2.decision.rule in ("nothing", "min_gap")
    assert "compose" not in fake.log and "critic" not in fake.log and "wakeup" in fake.log
    assert any(e["action"] == "readiness" for e in store.activity(tid))


def _run_existing(store, market_db, fake, tid, did):
    from research_agent.engine.budget import DropBudget
    from research_agent.engine.drop import run_drop
    from research_agent.engine.llm import LLM
    from research_agent.state.config import GlobalSettings
    from test_engine import FAKE_MODELS

    t = store.get_topic(tid)
    llm = LLM(DropBudget(store, tid, did, TopicConfig.model_validate(t["config"]), GlobalSettings()),
              models=FAKE_MODELS, providers={"fake": fake})
    con = db.connect_readonly(market_db)
    try:
        return run_drop(store, llm, con, tid, did)
    finally:
        con.close()


def h3_requests_data(fake):
    """H3 asks the data agent for promoter holdings, then reports blocked."""
    base = fake.worker

    def worker(messages):
        brief = messages[0]["content"]
        hid = re.search(r"Your hypothesis (H\d)", brief).group(1)
        if hid != "H3":
            return base(messages)
        last = messages[-1]["content"]
        if isinstance(last, str):
            return resp([tool_use(31, "request_data", {
                "need": "Quarterly promoter shareholding for BETA on NSE",
                "link": "Promoter selling at BETA is the hypothesis"})], stop="tool_use")
        return resp([tool_use(99, "submit_finding", {
            "result": "blocked", "strength": "anecdotal", "kind": "filings", "n_cases": None, "out_of_sample": False,
            "summary": "no holdings data", "baseline": "", "evidence_ids": [], "origin": "filings:H3",
            "searches": ["catalog_search"], "blocked_reason": "no promoter holding data"})], stop="tool_use")
    fake.worker = worker
    return fake


def test_parked_hypothesis_wakes_when_data_lands(store, market_db, mkt):
    tid = make_topic(store, market_db)
    did = store.request_drop(tid, trigger="start", actor="scheduler")
    r = _run_existing(store, market_db, h3_requests_data(FakeModel(mkt)), tid, did)
    assert r.parked == ["H3"]
    d = store.get_drop(tid, did)
    assert d["status"] == "held" and "H3" in d["summary"]                # first drop waits for the data
    [w] = store.wakeups(tid)
    assert w["kind"] == "data" and w["status"] == "waiting" and w["hypothesis"]["id"] == "H3"

    con = db.connect_readonly(market_db)
    try:
        WK.refresh_all(store, con, utcnow())
        assert store.wakeups(tid)[0]["status"] == "waiting"
        store.update_data_request(w["request_id"], status="done", detail="feed loaded")
        WK.refresh_all(store, con, utcnow())
    finally:
        con.close()
    assert store.wakeups(tid)[0]["status"] == "due"
    rep = SC.TickReport()
    SC.request_wake_rounds(store, utcnow(), rep)
    nxt = max(store.drops(tid), key=lambda x: x["drop_id"])
    assert nxt["trigger"] == "wakeup" and nxt["status"] == "pending"

    fake = FakeModel(mkt)
    seen = {}
    plan = fake.plan
    fake.plan = lambda: plan()
    orig = fake.complete

    def spy(**kw):
        if kw.get("schema") is not None and "resumed_hypotheses" in str(kw["messages"][0]["content"]):
            seen["prompt"] = kw["messages"][0]["content"]
        return orig(**kw)
    fake.complete = spy
    _run_existing(store, market_db, fake, tid, nxt["drop_id"])
    assert "Promoter selling explains BETA's lag" in seen["prompt"] and "re-test" in seen["prompt"]
    assert store.wakeups(tid)[0]["status"] == "claimed"


# ---------------------------------------------------------------- the lead's timers

def test_timer_booking_limits_and_resolution(store, market_db, mkt, tmp_path):
    tid = make_topic(store, market_db)
    t = store.get_topic(tid)
    now = utcnow()
    soon = (now + timedelta(minutes=10)).replace(tzinfo=WK.UTC).astimezone(WK.IST)
    later = (now + timedelta(days=2)).replace(tzinfo=WK.UTC).astimezone(WK.IST)
    con = db.connect_readonly(market_db)
    try:
        lines = WK.book(store, t, None, [
            {"anchor": "time", "at_ist": f"{soon:%Y-%m-%d %H:%M}", "reason": "too soon to be useful"},
            {"anchor": "results", "symbol": "ZETA", "offset_sessions": 2, "reason": "not a topic stock here"},
            {"anchor": "sessions", "exchange": "NSE", "offset_sessions": 40, "reason": "too many sessions ahead"},
            {"anchor": "time", "at_ist": f"{later:%Y-%m-%d %H:%M}", "reason": "check the follow-through"},
            {"anchor": "sessions", "exchange": "NSE", "offset_sessions": 5, "reason": "five more sessions of data"},
            {"anchor": "results", "symbol": "ALPHA", "offset_sessions": 2, "reason": "post-results drift on ALPHA"},
            {"anchor": "sessions", "exchange": "NSE", "offset_sessions": 3, "reason": "over the limit of three"},
        ], con, now)
    finally:
        con.close()
    assert [x.split(" ")[0] for x in lines] == ["not", "not", "not", "booked", "booked", "booked", "not"]
    assert "limit" in lines[-1]
    ws = {w["spec"]["anchor"]: w for w in store.wakeups(tid)}
    assert ws["time"]["due_at"] is not None and ws["time"]["status"] == "waiting"
    s = ws["sessions"]
    assert s["status"] == "waiting" and s["due_at"] is not None and "expected after" in s["detail"]
    r = ws["results"]
    assert r["status"] == "waiting" and "waiting for ALPHA results date" in r["detail"]
    assert r["spec"]["request_id"]                                       # asked the data agent for a calendar
    req = store.data_request(r["spec"]["request_id"])
    assert "results_date" in req["need"] and req["status"] == "open"

    # the sessions rule counts sessions that are in the data: move its start back 5 sessions
    last = date.fromisoformat(s["spec"]["from_date"])
    con = db.connect_readonly(market_db)
    try:
        start = con.execute("SELECT DISTINCT trade_date FROM prices_daily WHERE exchange='NSE' AND trade_date < ? "
                            "ORDER BY trade_date DESC LIMIT 1 OFFSET 4", [last]).fetchall()[0][0]
        store.update_wakeup(s["wakeup_id"], spec={**s["spec"], "from_date": str(start)})
        WK.refresh_all(store, con, now)
    finally:
        con.close()
    assert next(w for w in store.wakeups(tid) if w["wakeup_id"] == s["wakeup_id"])["status"] == "due"


def test_results_date_from_a_feed_and_moves(store, market_db, mkt, tmp_path):
    tid = make_topic(store, market_db)
    path = tmp_path / "m.duckdb"
    shutil.copy(market_db, path)
    con = db.connect(path)
    last = con.execute("SELECT max(trade_date) FROM prices_daily WHERE exchange='NSE'").fetchall()[0][0]
    sessions = [r[0] for r in con.execute("SELECT DISTINCT trade_date FROM prices_daily WHERE exchange='NSE' "
                                          "ORDER BY trade_date DESC LIMIT 6").fetchall()][::-1]
    con.execute("CREATE TABLE ds_board_meetings (nse_symbol VARCHAR, results_date DATE)")
    con.execute("INSERT INTO ds_board_meetings VALUES ('ALPHA', ?)", [last + timedelta(days=10)])
    store.save_feed("board_meetings", {"name": "board_meetings", "symbol_map": {"column": "nse_symbol", "id_type": "NSE"},
                                       "columns": [{"name": "nse_symbol", "type": "str"},
                                                   {"name": "results_date", "type": "date"}]}, status="active")
    booked_on = sessions[0]
    now = datetime.combine(booked_on, datetime.min.time())
    t = store.get_topic(tid)
    WK.book(store, t, None, [{"anchor": "results", "symbol": "ALPHA", "offset_sessions": 2,
                              "reason": "post-results drift on ALPHA"}], con, now)
    [w] = store.wakeups(tid)
    assert w["status"] == "waiting" and str(last + timedelta(days=10)) in w["detail"]   # future date: estimate
    # the company moves results earlier, to a day already in the data: 2 sessions after it are loaded
    con.execute("UPDATE ds_board_meetings SET results_date = ?", [sessions[1]])
    WK.refresh(store, con, store.wakeups(tid)[0], now)
    con.close()
    w = store.wakeups(tid)[0]
    assert w["status"] == "due" and str(sessions[3]) in w["detail"]


# ---------------------------------------------------------------- scheduler wakes and limits

def test_scheduler_wakes(store, market_db):
    tid = make_topic(store, market_db, event_triggers=False)
    rep = SC.TickReport()
    SC.request_wake_rounds(store, utcnow(), rep)
    [d] = store.drops(tid)
    assert d["trigger"] == "start"                                     # a new topic starts at once
    store.start_drop(tid, d["drop_id"])
    store.finish_drop(tid, d["drop_id"], status="held", summary="held: x")
    SC.request_wake_rounds(store, utcnow(), rep)
    assert len(store.drops(tid)) == 1                                   # nothing new
    store.add_backlog(tid, "Did BETA's margins improve?", source="stakeholder")
    SC.request_wake_rounds(store, utcnow(), rep)
    assert max(store.drops(tid), key=lambda x: x["drop_id"])["trigger"] == "question"

    manual = make_topic(store, market_db, cadence="manual")
    SC.request_wake_rounds(store, utcnow(), rep)
    assert store.drops(manual) == []                                    # manual: only the admin runs rounds


def test_weekly_round_budget_and_fallback_skip(store, market_db, monkeypatch):
    monkeypatch.setitem(SC.FALLBACK_QUIET, "daily", timedelta(days=2))   # the slot may be up to a day away
    tid = make_topic(store, market_db, cadence="daily", event_triggers=False, weekly_round_budget_usd=1.0)
    t = next(x for x in store.list_topics() if x["topic_id"] == tid)
    did = store.request_drop(tid, trigger="start", actor="scheduler")
    store.start_drop(tid, did)
    store.record_drop_usage(did, 1.5, 1000)
    store.finish_drop(tid, did, status="held", summary="held: x")
    assert "weekly round budget" in SC.round_blocked(store, t, utcnow() + timedelta(hours=1))
    store.add_backlog(tid, "Any news on ALPHA?", source="stakeholder")
    SC.request_wake_rounds(store, utcnow() + timedelta(hours=1), SC.TickReport())
    assert len(store.drops(tid)) == 1                                   # capped
    assert store.request_drop(tid)                                      # the admin can still run one

    tid2 = make_topic(store, market_db, cadence="daily", event_triggers=False)
    slot = SC.next_scheduled_drop(next(x for x in store.list_topics() if x["topic_id"] == tid2),
                                  store.get_topic(tid2)["created_at"])
    d0 = store.request_drop(tid2, trigger="question", actor="scheduler")
    store.start_drop(tid2, d0)
    store.finish_drop(tid2, d0, status="held", summary="held: x")
    SC.request_scheduled_drops(store, slot + timedelta(minutes=1), SC.TickReport())
    assert len(store.drops(tid2)) == 1                                  # a round ran lately: slot skipped
    SC.request_scheduled_drops(store, slot + timedelta(days=3, minutes=1), SC.TickReport())
    assert len(store.drops(tid2)) == 2                                  # quiet for long enough: fallback runs


def test_min_gap_books_a_send_wakeup(store, market_db, mkt):
    tid = make_topic(store, market_db)
    did1, _ = run(store, market_db, FakeModel(mkt), tid)               # sent just now
    fake = FakeModel(mkt)
    plan = fake.plan
    fake.plan = lambda: {**plan(), "hypotheses": [{**h, "new_claim": h["new_claim"] + " (v2)",
                                                   "statement": h["statement"] + " (v2)"} for h in plan()["hypotheses"]]}
    fake.worker_script = None
    did2 = store.request_drop(tid, trigger="event", actor="scheduler")
    r = _run_existing(store, market_db, _strong(fake), tid, did2)
    assert store.get_drop(tid, did2)["status"] == "held" and r.decision.rule == "min_gap"
    gap = [w for w in store.wakeups(tid) if w["spec"].get("gap")]
    assert gap and gap[0]["due_at"] > utcnow() + timedelta(days=1)


def _strong(fake):
    """Workers report strong, out-of-sample support, so new claims start above 70%."""
    base = fake.worker

    def worker(messages):
        out = base(messages)
        for c in out.tool_calls:
            if c.name == "submit_finding":
                c.input.update(result="supports", strength="strong", out_of_sample=True, n_cases=60, kind="quant",
                               blocked_reason="")
        return out
    fake.worker = worker
    return fake


def test_dashboard_shows_wakeups_and_new_rules(store, market_db, tmp_path):
    from fastapi.testclient import TestClient

    from research_agent.web.app import create_app

    tid = make_topic(store, market_db)
    later = (utcnow() + timedelta(days=2)).replace(tzinfo=WK.UTC).astimezone(WK.IST)
    WK.book(store, store.get_topic(tid), None, [{"anchor": "time", "at_ist": f"{later:%Y-%m-%d %H:%M}",
                                                 "reason": "check the follow-through"}], None, utcnow())
    c = TestClient(create_app(store, "pw", market_db=market_db), follow_redirects=False)
    page = c.get(f"/topics/{tid}", auth=("admin", "pw")).text
    assert "Wake-ups" in page and "check the follow-through" in page and "Next wake-up" in page
    assert "when ready" in page and "Rounds held back" in page
    form = c.get(f"/topics/{tid}/edit", auth=("admin", "pw")).text
    assert 'name="confidence_move_pts"' in form and 'name="max_wakeups"' in form


def test_research_now_button_runs_a_round_readiness_decides(store, market_db):
    from fastapi.testclient import TestClient

    from research_agent.web.app import create_app

    tid = make_topic(store, market_db)
    c = TestClient(create_app(store, "pw", market_db=market_db), follow_redirects=False)
    assert "Research now" in c.get(f"/topics/{tid}", auth=("admin", "pw")).text
    r = c.post(f"/topics/{tid}/research", auth=("admin", "pw"))
    assert r.status_code in (302, 303)
    [d] = store.drops(tid)
    assert d["trigger"] == "research" and d["status"] == "pending"
    assert not decide(trigger="research").send          # not forced, unlike "admin" (Run drop now)
