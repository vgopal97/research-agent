"""Topic state store and admin dashboard."""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from research_agent.state import schema as S
from research_agent.state.config import TopicConfig
from research_agent.state.store import StateError, StockRef, Store, make_engine, utcnow
from research_agent.web.app import create_app, next_scheduled_drop, parse_stocks

AUTH = ("admin", "pw")


@pytest.fixture
def store(tmp_path):
    return Store(make_engine(tmp_path / "state.sqlite"))


@pytest.fixture
def client(store, tmp_path):
    app = create_app(store, "pw", market_db=tmp_path / "missing.duckdb")
    c = TestClient(app, follow_redirects=False)
    c.auth = AUTH
    return c


def _topic(store, **kw):
    args = dict(title="Banks", question="Do PSU banks re-rate?", markets=["NSE"],
                stocks=[StockRef("NSE", "SBIN")], stakeholders=[("Asha", "Asha@Example.com")])
    args.update(kw)
    return store.create_topic(**args)


# ---- store ---------------------------------------------------------------------------

def test_lifecycle_and_can_run(store):
    tid = _topic(store)
    assert store.get_topic(tid)["status"] == S.DRAFT and not store.can_run(tid)
    store.transition(tid, "start")
    assert store.can_run(tid)
    did = store.request_drop(tid)
    with pytest.raises(StateError):
        store.request_drop(tid)  # one pending at a time
    store.transition(tid, "pause")
    assert not store.can_run(tid)
    assert store.get_drop(tid, did)["status"] == "cancelled"  # pausing cancels queued drops
    with pytest.raises(StateError):
        store.request_drop(tid)
    with pytest.raises(StateError):
        store.transition(tid, "pause")  # already paused
    store.transition(tid, "resume")
    store.transition(tid, "close", reason="answered")
    assert store.get_topic(tid)["closed_reason"] == "answered"
    actions = [e["action"] for e in store.activity(tid)]
    assert actions[0] == "close" and "create" in actions


def test_delete_is_archive_then_purge(store):
    tid = _topic(store)
    with pytest.raises(StateError):
        store.purge_topic(tid, "Banks")  # must archive first
    store.transition(tid, "archive")
    assert tid not in [t["topic_id"] for t in store.list_topics()]
    assert tid in [t["topic_id"] for t in store.list_topics(include_archived=True)]
    with pytest.raises(StateError):
        store.purge_topic(tid, "wrong title")
    store.purge_topic(tid, "Banks")
    with pytest.raises(StateError):
        store.get_topic(tid)


def test_validation(store):
    with pytest.raises(StateError):
        _topic(store, markets=["LSE"])
    with pytest.raises(StateError):
        _topic(store, stocks=[StockRef("US", "NVDA")])  # US stock in an NSE-only topic
    with pytest.raises(StateError):
        _topic(store, stakeholders=[("x", "not-an-email")])
    tid = _topic(store)
    t = store.get_topic(tid)
    assert t["stakeholders"][0]["email"] == "asha@example.com"
    assert t["config"] == TopicConfig().model_dump()


def test_market_db_resolves_security_id(tmp_path):
    from research_agent import db
    from research_agent.state.store import resolve_stocks

    path = tmp_path / "m.duckdb"
    con = db.connect(path)
    con.execute("INSERT INTO securities VALUES (7, 'State Bank of India', now())")
    con.execute("INSERT INTO security_ids VALUES (7, 'NSE', 'SBIN', DATE '2000-01-01', DATE '2099-01-01')")
    con.close()
    refs, warnings = resolve_stocks([("NSE", "sbin"), ("NSE", "NOPE")], path)
    assert (refs[0].security_id, refs[0].name) == (7, "State Bank of India")
    assert refs[1].security_id is None and "NOPE" in warnings[0]


def test_next_scheduled_drop():
    cfg = TopicConfig(cadence="weekly", drop_weekday="Mon", drop_time_ist="08:00").model_dump()
    # Tue 2026-12-08 19:37 UTC -> next Monday 2026-12-14 08:00 IST = 02:30 UTC
    t = {"status": S.ACTIVE, "config": cfg, "last_drop": None}
    assert next_scheduled_drop(t, datetime(2026, 12, 8, 19, 37)) == datetime(2026, 12, 14, 2, 30)
    t["config"] = {**cfg, "cadence": "daily"}
    assert next_scheduled_drop(t, datetime(2026, 12, 8, 19, 37)) == datetime(2026, 12, 9, 2, 30)
    t["config"] = {**cfg, "cadence": "fortnightly"}
    t["last_drop"] = datetime(2026, 12, 7, 2, 30)
    assert next_scheduled_drop(t, datetime(2026, 12, 8, 19, 37)) == datetime(2026, 12, 21, 2, 30)
    assert next_scheduled_drop({**t, "status": S.PAUSED}, datetime(2026, 12, 8)) is None


def test_parse_stocks():
    assert parse_stocks("sbin, hdfcbank", ["NSE"]) == [("NSE", "SBIN"), ("NSE", "HDFCBANK")]
    assert parse_stocks("NSE:INFY\nUS:nvda", ["NSE", "US"]) == [("NSE", "INFY"), ("US", "NVDA")]
    with pytest.raises(StateError):
        parse_stocks("INFY", ["NSE", "US"])


# ---- web -----------------------------------------------------------------------------

def test_requires_password(store):
    c = TestClient(create_app(store, "pw"))
    assert c.get("/").status_code == 401
    assert c.get("/", auth=("admin", "nope")).status_code == 401
    assert c.get("/", auth=AUTH).status_code == 200
    for _ in range(10):
        c.get("/", auth=("admin", "nope"))
    assert c.get("/", auth=AUTH).status_code == 429     # locked out after 10 wrong tries


def test_create_pause_delete_via_web(client, store):
    form = {"title": "AI capex", "question": "Who benefits from AI capex?", "markets": ["NSE", "US"],
            "stocks": "NSE:TATAELXSI, US:NVDA", "stakeholders": "Ravi <ravi@example.com>",
            "cadence": "weekly", "drop_weekday": "Fri", "drop_time_ist": "07:30", "event_triggers": "on",
            "monthly_budget_usd": "25", "approved_sources": ["edgar", "massive", "bogus"], "start_now": "on"}
    r = client.post("/topics", data=form)
    assert r.status_code == 303
    tid = int(r.headers["location"].split("?")[0].rsplit("/", 1)[1])
    t = store.get_topic(tid)
    assert t["status"] == S.ACTIVE and t["config"]["monthly_budget_usd"] == 25
    assert t["config"]["approved_sources"] == ["edgar", "massive"]
    assert {(s["exchange"], s["symbol"]) for s in t["stocks"]} == {("NSE", "TATAELXSI"), ("US", "NVDA")}

    page = client.get(f"/topics/{tid}").text
    assert "AI capex" in page and "Fri at 07:30 IST" in page and "Pause" in page
    assert "AI capex" in client.get("/").text

    assert client.post(f"/topics/{tid}/drops").status_code == 303
    assert store.drops(tid)[0]["status"] == "pending"
    client.post(f"/topics/{tid}/action/pause")
    assert store.get_topic(tid)["status"] == S.PAUSED
    assert "Resume" in client.get(f"/topics/{tid}").text

    client.post(f"/topics/{tid}/action/archive")
    assert "AI capex" not in client.get("/").text
    r = client.post(f"/topics/{tid}/purge", data={"confirm_title": "AI capex"})
    assert r.status_code == 303 and store.list_topics(include_archived=True) == []


def test_form_errors_keep_input(client):
    r = client.post("/topics", data={"title": "X", "question": "Q?", "markets": ["NSE", "US"],
                                     "stocks": "INFY", "monthly_budget_usd": "10"})
    assert r.status_code == 400
    assert "say which market" in r.text and 'value="X"' in r.text
    r = client.post("/topics", data={"title": "X", "question": "Q?", "markets": ["NSE"],
                                     "drop_time_ist": "25:00"})
    assert r.status_code == 400 and "drop_time_ist" in r.text


def test_edit_settings_backlog_stakeholders(client, store):
    tid = _topic(store)
    r = client.post(f"/topics/{tid}/edit", data={"title": "Banks v2", "question": "Q", "markets": ["NSE"],
                                                 "stocks": "SBIN, PNB", "cadence": "manual",
                                                 "monthly_budget_usd": "5"})
    assert r.status_code == 303
    t = store.get_topic(tid)
    assert t["title"] == "Banks v2" and t["config"]["cadence"] == "manual" and len(t["stocks"]) == 2
    assert "changed:" in store.activity(tid)[0]["detail"]

    client.post(f"/topics/{tid}/backlog", data={"question": "What about NPAs?"})
    assert store.backlog(tid)[0]["question"] == "What about NPAs?"

    client.post(f"/topics/{tid}/stakeholders", data={"stakeholders": "b@example.com"})
    sh = store.get_topic(tid)["stakeholders"]
    assert len(sh) == 2
    client.post(f"/topics/{tid}/stakeholders/{sh[0]['stakeholder_id']}/off")
    assert not store.get_topic(tid)["stakeholders"][0]["active"]

    r = client.post("/settings", data={"global_daily_budget_usd": "7", "cadence": "daily",
                                       "monthly_budget_usd": "15", "approved_sources": ["fred"]})
    assert r.status_code == 303
    gs = store.get_settings()
    assert gs.global_daily_budget_usd == 7 and gs.default_topic.cadence == "daily"
    assert "15" in client.get("/topics/new").text  # new topics start from the defaults


def test_cross_origin_post_refused(client, store):
    tid = _topic(store)
    store.transition(tid, "start")
    r = client.post(f"/topics/{tid}/action/pause", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and store.get_topic(tid)["status"] == S.ACTIVE


def test_drop_page_sandboxes_email(client, store):
    tid = _topic(store)
    store.transition(tid, "start")
    did = store.request_drop(tid)
    with store.eng.begin() as c:
        c.execute(S.drops.update().where(S.drops.c.drop_id == did).values(
            status="done", finished_at=utcnow(), cost_usd=1.25,
            email_html='<p>Hi</p><script>alert(1)</script>', summary="First drop"))
        c.execute(S.findings.insert().values(topic_id=tid, claim="SBIN beats on NIM", log_odds=1.1,
                                             as_of=utcnow() - timedelta(days=1), evidence_ids=[1, 2],
                                             status="open", updated_at=utcnow()))
    page = client.get(f"/topics/{tid}/drops/{did}").text
    assert 'sandbox=""' in page and "<script>alert" not in page
    detail = client.get(f"/topics/{tid}").text
    assert "SBIN beats on NIM" in detail and "75%" in detail and "$1.25" in detail
