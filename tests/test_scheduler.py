"""Milestone 4: scheduler tick, event triggers, retries, budget alerts, telemetry, launchd."""

from __future__ import annotations

import json
import os
import plistlib
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import pytest

from research_agent import db, metrics
from research_agent import scheduler as SC
from research_agent.engine import context as ctxmod
from research_agent.engine.toolbox import Toolbox
from research_agent.mail.config import MailConfig
from research_agent.mail.transport import MemoryTransport
from research_agent.market import ingest
from research_agent.state.store import utcnow
from synth import FakeClient
from test_engine import FAKE_MODELS, FakeModel, make_topic, market_db, mkt, store  # noqa: F401 (fixtures)

CFG = MailConfig(address="agent.research@gmail.com", password="x", admin="boss@example.com")


@pytest.fixture(scope="module")
def event_db(tmp_path_factory, mkt):
    """Market data up to ALPHA's +5% event on day 300, so the latest day is an unusual move."""
    path = tmp_path_factory.mktemp("ev") / "m.duckdb"
    con = db.connect(path)
    client = FakeClient(mkt)
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[300], client)
    ingest.ingest_nse_indices(con, mkt.days[0], mkt.days[300], client)
    con.close()
    return path


def slot_after_creation(store, tid):
    t = next(x for x in store.list_topics() if x["topic_id"] == tid)
    return SC.next_scheduled_drop(t, t["created_at"])


# ---------------------------------------------------------------- scheduled drops + cap

def test_scheduled_drop_fires_once_per_slot(store, market_db):
    tid = make_topic(store, market_db, cadence="daily", event_triggers=False)
    slot = slot_after_creation(store, tid)
    rep = SC.TickReport()
    SC.request_scheduled_drops(store, slot - timedelta(minutes=1), rep)
    assert store.drops(tid) == []
    SC.request_scheduled_drops(store, slot + timedelta(minutes=1), rep)
    SC.request_scheduled_drops(store, slot + timedelta(minutes=2), rep)   # open drop: nothing new
    ds = store.drops(tid)
    assert [(d["trigger"], d["status"]) for d in ds] == [("schedule", "pending")]
    store.start_drop(tid, ds[0]["drop_id"])
    store.finish_drop(tid, ds[0]["drop_id"], status="done", summary="x")
    SC.request_scheduled_drops(store, slot + timedelta(hours=1), rep)      # same slot: already done
    assert len(store.drops(tid)) == 1
    SC.request_scheduled_drops(store, slot + timedelta(days=1, minutes=1), rep)  # next day's slot
    assert len(store.drops(tid)) == 2


def test_manual_topic_never_scheduled(store, market_db):
    tid = make_topic(store, market_db, cadence="manual")
    SC.request_scheduled_drops(store, utcnow() + timedelta(days=30), SC.TickReport())
    assert store.drops(tid) == []


# ---------------------------------------------------------------- event triggers

def test_unusual_move_trigger_merges_and_respects_cap(store, event_db, mkt, monkeypatch):
    # "today" spans the whole test, even when +3h crosses midnight IST
    monkeypatch.setattr(SC, "ist_day_start", lambda now: utcnow() - timedelta(hours=12))
    tid = make_topic(store, event_db, cadence="manual", event_merge_hours=2, max_drops_per_day=1)
    when = datetime.combine(mkt.days[300], datetime.min.time()) + timedelta(days=1)
    con = db.connect_readonly(event_db)
    try:
        mv = SC.unusual_move(con, store.get_topic(tid)["stocks"][0]["security_id"], "NSE", when)
        rep = SC.TickReport()
        SC.find_triggers(store, con, when, rep)
        SC.find_triggers(store, con, when, rep)                      # deduped
    finally:
        con.close()
    assert mv and mv["date"] == str(mkt.days[300]) and mv["sigmas"] > 3
    trig = store.unclaimed_triggers(tid)
    assert [json.loads(t["content"])["symbol"] for t in trig] == ["ALPHA"]
    assert trig[0]["source_ref"] == f"move:NSE:ALPHA:{mkt.days[300]}"

    SC.request_event_drops(store, utcnow(), rep)                    # still inside the merge window
    assert store.drops(tid) == []
    SC.request_event_drops(store, utcnow() + timedelta(hours=3), rep)
    [d] = store.drops(tid)
    assert d["trigger"] == "event"

    # the drop's context claims the trigger; if the drop fails, the retry gets it again
    t = store.get_topic(tid)
    con = db.connect_readonly(event_db)
    try:
        ctx = ctxmod.gather(store, Toolbox(con, store, tid, d["drop_id"]), t, d["drop_id"])
    finally:
        con.close()
    assert ctx["event_triggers"][0]["symbol"] == "ALPHA" and ctx["event_triggers"][0]["evidence_id"]
    assert store.unclaimed_triggers(tid) == []
    store.start_drop(tid, d["drop_id"])
    store.finish_drop(tid, d["drop_id"], status="failed", error="plan: provider timeout")
    assert len(store.unclaimed_triggers(tid)) == 1

    # daily cap of 1 already used today: no second event drop
    SC.request_event_drops(store, utcnow() + timedelta(hours=3), rep)
    assert len(store.drops(tid)) == 1


def test_event_triggers_off(store, event_db, mkt):
    tid = make_topic(store, event_db, event_triggers=False)
    con = db.connect_readonly(event_db)
    try:
        SC.find_triggers(store, con, datetime.combine(mkt.days[300], datetime.min.time()), SC.TickReport())
    finally:
        con.close()
    assert store.unclaimed_triggers(tid) == []


# ---------------------------------------------------------------- retries

def _fail(store, tid, did, err):
    store.start_drop(tid, did)
    store.finish_drop(tid, did, status="failed", error=err)


def test_retries_twice_then_stops(store, market_db):
    tid = make_topic(store, market_db, cadence="manual")
    _fail(store, tid, store.request_drop(tid), "worker: provider error 529")
    rep = SC.TickReport()
    SC.request_retries(store, utcnow() + timedelta(minutes=5), rep)     # backoff
    assert len(store.drops(tid)) == 1
    later = utcnow() + timedelta(hours=2)
    SC.request_retries(store, later, rep)
    d2 = max(store.drops(tid), key=lambda d: d["drop_id"])
    assert d2["trigger"] == "retry1"
    _fail(store, tid, d2["drop_id"], "worker: provider error 529")
    SC.request_retries(store, later, rep)
    d3 = max(store.drops(tid), key=lambda d: d["drop_id"])
    assert d3["trigger"] == "retry2"
    _fail(store, tid, d3["drop_id"], "worker: provider error 529")
    SC.request_retries(store, later, rep)
    assert len(store.drops(tid)) == 3
    assert any(e["action"] == "drop_retry" for e in store.activity(tid))


def test_no_retry_after_budget_stop(store, market_db):
    tid = make_topic(store, market_db, cadence="manual")
    _fail(store, tid, store.request_drop(tid), "stopped at test: drop token budget reached")
    SC.request_retries(store, utcnow() + timedelta(hours=5), SC.TickReport())
    assert len(store.drops(tid)) == 1


# ---------------------------------------------------------------- alerts

def test_budget_alerts_once_and_emailed(store, market_db):
    tid = make_topic(store, market_db, monthly_budget_usd=1.0)
    store.record_llm_usage(tid, "router", "fake", 1000, 0.85)
    tr, rep = MemoryTransport(), SC.TickReport()
    SC.send_alerts(store, utcnow(), CFG, tr, rep)
    keys = [m["Subject"] for m in tr.sent]
    texts = [m.get_body(("plain",)).get_content() for m in tr.sent]
    assert keys == ["[ADMIN_ONLY] Budget alert"]
    assert "80%+" in texts[0] and "$0.85 of $1.00" in texts[0]
    assert tr.sent[0]["To"] == "boss@example.com"
    SC.send_alerts(store, utcnow(), CFG, tr, rep)
    assert len(tr.sent) == 1                                            # deduped
    store.record_llm_usage(tid, "router", "fake", 1000, 0.30)
    SC.send_alerts(store, utcnow(), CFG, tr, rep)
    texts = [m.get_body(("plain",)).get_content() for m in tr.sent]
    assert any("100%+" in t and "New drops will stop" in t for t in texts)
    assert any("Spend spike" in t for t in texts)                       # $1.15 in an hour, nothing before


# ---------------------------------------------------------------- data loads

def test_due_loads_and_backoff(store, market_db, mkt, monkeypatch):
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    con = db.connect_readonly(market_db)
    try:
        now = datetime.combine(mkt.days[-1] + timedelta(days=3), datetime.min.time()) + timedelta(hours=14)
        [(m, start, end)] = SC.due_loads(store, con, now)
        assert m == "NSE" and start == mkt.days[-1] + timedelta(days=1) and end <= now.date()
        store.log(None, "scheduler", "data_load", f"NSE {start}..{end}: ok")
        assert SC.due_loads(store, con, utcnow()) == []                 # tried within 2 hours
    finally:
        con.close()


def test_run_loads_calls_ingest(store, tmp_path, mkt):
    path = tmp_path / "m.duckdb"
    con = db.connect(path)
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[5], FakeClient(mkt))
    con.close()
    calls = []
    res = NS(summary=lambda: "ok")
    fake = NS(ingest_nse_equities=lambda c, s, e: calls.append(("eq", s, e)) or res,
              ingest_nse_indices=lambda c, s, e: calls.append(("ix", s, e)) or res)
    now = datetime.combine(mkt.days[8], datetime.min.time()) + timedelta(hours=14)   # 19:30 IST
    rep = SC.TickReport()
    SC.run_loads(store, path, now, rep, ingest_mod=fake)
    assert [c[0] for c in calls] == ["eq", "ix"] and calls[0][1] == mkt.days[5] + timedelta(days=1)
    assert store.last_log("data_load", "NSE ") is not None


# ---------------------------------------------------------------- the whole tick + telemetry

def test_tick_runs_due_drop_and_traces(store, market_db, mkt, tmp_path, monkeypatch):
    monkeypatch.delenv("RA_NO_TRACE", raising=False)
    monkeypatch.setenv("RA_TRACE_DIR", str(tmp_path / "traces"))
    tid = make_topic(store, market_db, cadence="daily", event_triggers=False)
    now = slot_after_creation(store, tid) + timedelta(minutes=3)
    fake, tr = FakeModel(mkt), MemoryTransport()
    rep = SC.tick(store, market_db, now_utc=now, models=FAKE_MODELS, providers={"fake": fake}, mcfg=CFG, tr=tr,
                  out_dir=tmp_path / "drops", load_data=False)
    assert rep.errors == []
    [d] = store.drops(tid)
    assert d["trigger"] == "start" and d["status"] == "done", d["error"]   # a new topic starts at once
    assert (tmp_path / "drops" / f"topic{tid}-drop{d['drop_id']}.html").exists()
    assert {m["To"] for m in tr.sent} >= {"asha@example.com", "boss@example.com"}

    lines = [json.loads(x) for f in (tmp_path / "traces").glob("*.jsonl") for x in f.read_text().splitlines()]
    llm = [r for r in lines if r["kind"] == "llm"]
    tools = [r for r in lines if r["kind"] == "tool"]
    assert llm and all(r["topic_id"] == tid and r["drop_id"] == d["drop_id"] for r in llm)
    assert {r["role"] for r in llm} >= {"plan", "worker", "critic", "compose"}
    assert any(r["worker"] for r in llm if r["role"] == "worker")
    assert tools and all("ms" in r for r in tools)

    r = metrics.report(store)
    assert r["drops"] == {"done": 1} and r["cost_per_done_drop"] > 0 and r["findings_moved"] >= 1
    assert r["models"] and r["tools"] and r["topics"][0]["tokens_vs_budget_pct"] > 0
    text = metrics.as_text(r)
    assert "Model calls" in text and "Cost per finished drop" in text


def test_tick_without_models_still_requests(store, market_db):
    tid = make_topic(store, market_db, cadence="daily", event_triggers=False)
    now = slot_after_creation(store, tid) + timedelta(minutes=3)
    rep = SC.tick(store, market_db, now_utc=now, models=None, load_data=False)
    assert rep.errors == [] and [d["status"] for d in store.drops(tid)] == ["pending"]


def test_tick_step_errors_are_contained(store, market_db, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("bad")
    monkeypatch.setattr(SC, "request_scheduled_drops", boom)
    rep = SC.tick(store, market_db, now_utc=utcnow(), load_data=False)
    assert rep.errors == ["scheduled drops: RuntimeError: bad"]
    assert any(e["action"] == "tick_error" for e in store.activity())


def test_tick_lock(tmp_path):
    with SC.TickLock(tmp_path / "tick.lock"):
        with pytest.raises(SC.TickLocked):
            with SC.TickLock(tmp_path / "tick.lock"):
                pass
    with SC.TickLock(tmp_path / "tick.lock"):
        pass


def test_service_files_mac_and_linux(tmp_path):
    from research_agent import service as SV

    proj = tmp_path / "proj & co"
    tick, maint, web = SV.jobs(every_min=10)
    assert maint.name == "maintain" and maint.every_min == 60
    p = plistlib.loads(SV.launchd_plist(tick, proj, python="/x/python").encode())
    assert p["Label"] == "com.research-agent.tick" and p["StartInterval"] == 600
    assert p["ProgramArguments"] == ["/x/python", "-m", "research_agent.cli", "tick"]
    assert p["EnvironmentVariables"]["PYTHONPATH"].endswith("proj & co/src")
    assert p["WorkingDirectory"].endswith("proj & co")
    assert not any("KEY" in k or "PASSWORD" in k for k in p["EnvironmentVariables"])
    assert os.path.basename(p["StandardOutPath"]) == "tick.log"
    w = plistlib.loads(SV.launchd_plist(web, proj, python="/x/python").encode())
    assert w["KeepAlive"] is True and "StartInterval" not in w and w["ProgramArguments"][-1] == "web"

    u = SV.systemd_units(tick, proj, python="/x/python")
    svc, tmr = u["research-agent-tick.service"], u["research-agent-tick.timer"]
    assert "ExecStart=/x/python -m research_agent.cli tick" in svc and "Type=oneshot" in svc
    assert f"WorkingDirectory={proj}" in svc and f"PYTHONPATH={proj / 'src'}" in svc
    assert "OnUnitActiveSec=10min" in tmr and "Persistent=true" in tmr
    assert "OnActiveSec=1min" in tmr   # a reinstalled timer must fire again, not wait for a reboot
    uw = SV.systemd_units(web, proj, python="/x/python")
    assert list(uw) == ["research-agent-web.service"]
    assert "Restart=always" in uw["research-agent-web.service"] and "WantedBy=default.target" in uw["research-agent-web.service"]
    cron = SV.cron_lines([tick, maint, web], proj, python="/x/python")
    assert cron[0].startswith("*/10 * * * * ") and cron[1].startswith("7 * * * * ") and cron[2].startswith("@reboot ")
    assert [j.name for j in SV.jobs(web=False)] == ["tick", "maintain"]


def test_web_urls():
    from research_agent import service as SV

    assert SV.web_urls("127.0.0.1", 8765) == ["http://127.0.0.1:8765"]
    urls = SV.web_urls("0.0.0.0", 8765)
    assert urls[-1] == "http://localhost:8765" and any(u.endswith(".local:8765") for u in urls)


def test_web_refuses_network_without_password(monkeypatch, capsys):
    from research_agent import cli

    monkeypatch.delenv("RA_ADMIN_PASSWORD", raising=False)
    assert cli.main(["web", "--host", "0.0.0.0"]) == 2
    assert "RA_ADMIN_PASSWORD is required" in capsys.readouterr().err
    monkeypatch.setenv("RA_ADMIN_PASSWORD", "short")
    assert cli.main(["web", "--host", "0.0.0.0"]) == 2
