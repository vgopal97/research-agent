"""Milestone 5: data requests, scope, the scout's tools, the data agent, feeds, repairs."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from datetime import datetime, timedelta

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from research_agent import db
from research_agent import scheduler as SC
from research_agent.dataagent import agent as A
from research_agent.dataagent import fetch, pipeline, scope, scout
from research_agent.dataagent import service as DS
from research_agent.dataagent import spec as S
from research_agent.engine.budget import UsageBudget
from research_agent.engine.llm import LLM
from research_agent.engine.providers import ModelSpec, Reply, ToolCall, Usage
from research_agent.engine.providers.anthropic_provider import AnthropicProvider
from research_agent.engine.toolbox import Toolbox
from research_agent.state.store import utcnow
from research_agent.web.app import create_app
from test_engine import make_topic, market_db, mkt, store  # noqa: F401 (fixtures)

MODELS = {r: ModelSpec("fake", f"fake-{r}") for r in
          ("lead", "worker", "reviewer", "critic", "router", "data", "scout", "scope", "judge")}

MEETINGS_CSV = (b"SYMBOL,PURPOSE,MEETING DATE\n"
                b"ALPHA,Financial Results,15-Jan-2025\n"
                b"BETA,Dividend,20-Jan-2025\n"
                b"ALPHA,Fund raising,02-Feb-2025\n")

SPEC = {
    "name": "nse_board_meetings", "title": "NSE board meetings",
    "description": "Board meeting dates and purposes for NSE companies, as announced.",
    "synonyms": "results date board meeting announcement",
    "source": {"name": "NSE", "homepage": "https://data.example.org", "kind": "official"},
    "url": "https://data.example.org/board_meetings.csv", "mode": "snapshot", "format": "csv",
    "columns": [{"name": "symbol", "source": "SYMBOL", "type": "str", "required": True},
                {"name": "purpose", "source": "PURPOSE", "type": "str"},
                {"name": "meeting_date", "source": "MEETING DATE", "type": "date", "required": True,
                 "date_format": "%d-%b-%Y"}],
    "key": ["symbol", "meeting_date"], "date_column": "meeting_date",
    "symbol": {"column": "symbol", "id_type": "NSE"}, "exchange": "NSE",
}

FINDINGS = {"summary": "NSE publishes board meetings as CSV.", "stopped": "", "sources": [
    {"name": "NSE", "homepage": "https://data.example.org", "kind": "official",
     "file_urls": ["https://data.example.org/board_meetings.csv"], "url_pattern": "", "format": "csv",
     "columns": ["SYMBOL", "PURPOSE", "MEETING DATE"], "coverage": "all NSE", "update_frequency": "daily",
     "license_note": "", "needs_key": False, "verified": True}]}


# ---------------------------------------------------------------- fake web + fake model

class Web:
    """Serves files by URL; hosts ending .internal resolve to a private address."""

    def __init__(self):
        self.files: dict[str, tuple[int, bytes, dict]] = {}

    def set(self, url, body, status=200, headers=None):
        self.files[url] = (status, body, headers or {})

    def handler(self, request: httpx.Request):
        url = str(request.url).split("?")[0]
        status, body, headers = self.files.get(url, (404, b"not found", {}))
        return httpx.Response(status, content=body, headers=headers)


@pytest.fixture
def web(monkeypatch):
    w = Web()
    monkeypatch.setattr(fetch, "TRANSPORT", httpx.MockTransport(w.handler))
    monkeypatch.setattr(fetch, "RESOLVE", lambda h: ["10.0.0.5"] if h.endswith(".internal") else ["93.184.216.34"])
    w.set("https://data.example.org/board_meetings.csv", MEETINGS_CSV, headers={"content-type": "text/csv"})
    return w


@pytest.fixture
def mdb(tmp_path, market_db):
    p = tmp_path / "m.duckdb"
    shutil.copy(market_db, p)
    return p


def reply(calls=(), text="", stop=None):
    tcs = [ToolCall(f"c{i}", n, inp) for i, (n, inp) in enumerate(calls)]
    return Reply(text, tcs, stop or ("tool_use" if tcs else "end"), Usage(500, 100), "fake", "fake")


class Script:
    """A provider that plays back replies per model (role)."""
    name = "fake"

    def __init__(self, **queues):
        self.q = {k: list(v) for k, v in queues.items()}
        self.seen: list[tuple[str, list]] = []

    def complete(self, *, model, system, messages, tools=None, schema=None, effort=None, max_tokens=16000):
        role = model.removeprefix("fake-")
        self.seen.append((role, messages))
        nxt = self.q[role].pop(0)
        return nxt(messages) if callable(nxt) else nxt


def make_llm_factory(store, prov):
    gs = store.get_settings()
    return lambda tid: LLM(UsageBudget(store, tid, gs, limit_usd=5), models=MODELS, providers={"fake": prov})


def agent_script(spec=SPEC, decision="feed"):
    return [
        reply([("catalog_search", {"query": "board meetings results dates"})]),
        reply([("ask_scout", {"question": "NSE board meeting dates file"})]),
        reply([("test_spec", {"spec": spec})]),
        reply([("submit", {"decision": decision, "spec": spec, "note": "NSE board meetings CSV"})]),
    ]


# ---------------------------------------------------------------- specs, fetch, pipeline

def test_spec_rules():
    S.FeedSpec.model_validate(SPEC)
    with pytest.raises(ValueError, match="secrets never go in a spec"):
        S.FeedSpec.model_validate({**SPEC, "headers": {"Authorization": "x"}})
    with pytest.raises(ValueError, match="date placeholder"):
        S.FeedSpec.model_validate({**SPEC, "mode": "daily"})
    with pytest.raises(ValueError, match="key column"):
        S.FeedSpec.model_validate({**SPEC, "key": ["nope"]})
    with pytest.raises(ValueError, match="pattern"):
        S.FeedSpec.model_validate({**SPEC, "name": "Bad Name!"})
    daily = S.FeedSpec.model_validate({**SPEC, "mode": "daily", "url": "https://data.example.org/bm_{d:%d%m%Y}.csv"})
    urls = S.urls_for(daily, start=datetime(2025, 1, 10).date(), end=datetime(2025, 1, 14).date())
    assert [u for u, _ in urls] == ["https://data.example.org/bm_10012025.csv", "https://data.example.org/bm_13012025.csv",
                                    "https://data.example.org/bm_14012025.csv"]
    assert not S.FeedSpec.model_validate({**SPEC, "source": {**SPEC["source"], "kind": "paid"}}).auto_approve


def test_fetch_refuses_private_hosts(web):
    with pytest.raises(fetch.FetchError, match="not a public address"):
        fetch.get("http://router.internal/admin")
    web.set("https://data.example.org/go", b"", 302, {"location": "http://nas.internal/files"})
    with pytest.raises(fetch.FetchError, match="not a public address"):
        fetch.get("https://data.example.org/go")
    with pytest.raises(fetch.FetchError, match="only http"):
        fetch.get("file:///etc/passwd")
    with pytest.raises(fetch.FetchError, match="not one of this feed's hosts"):
        fetch.get("https://other.example.com/x.csv", allowed_hosts={"data.example.org"})
    body, _, _ = fetch.get("https://data.example.org/board_meetings.csv")
    assert body == MEETINGS_CSV


def test_parse_formats(web):
    spec = S.FeedSpec.model_validate(SPEC)
    df, st = S.parse(spec, MEETINGS_CSV)
    assert list(df.columns) == ["symbol", "purpose", "meeting_date"] and len(df) == 3 and st["rows_rejected"] == 0
    assert str(df.meeting_date[0]) == "2025-01-15"
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("readme.txt", "x")
        f.writestr("bm.csv", MEETINGS_CSV)
    dz, _ = S.parse(S.FeedSpec.model_validate({**SPEC, "format": "zip_csv", "zip_member": r"\.csv$"}), z.getvalue())
    assert len(dz) == 3
    js = json.dumps({"data": {"rows": [{"SYMBOL": "ALPHA", "PURPOSE": "Results", "MEETING DATE": "15-Jan-2025"}]}})
    dj, _ = S.parse(S.FeedSpec.model_validate({**SPEC, "format": "json", "json_path": "data.rows"}), js.encode())
    assert dj.symbol.tolist() == ["ALPHA"]
    with pytest.raises(ValueError, match="columns not in the file"):
        S.parse(S.FeedSpec.model_validate({**SPEC, "columns": [{"name": "symbol", "source": "TICKER"}],
                                           "key": ["symbol"], "date_column": "", "symbol": None}), MEETINGS_CSV)


def test_promote_versions_and_catalog(web, mdb):
    spec = S.FeedSpec.model_validate(SPEC)
    con = db.connect(mdb)
    try:
        df, st = S.run(spec)
        df = pipeline.map_symbols(con, spec, df)
        assert df.security_id.notna().all()
        assert pipeline.validate(spec, df, st) == ([], [])
        assert pipeline.promote(con, spec, df)["new_or_changed"] == 3
        assert pipeline.promote(con, spec, df)["new_or_changed"] == 0          # same rows: no new version
        df2 = df.copy()
        df2.loc[1, "purpose"] = "Dividend and bonus"
        assert pipeline.promote(con, spec, df2)["new_or_changed"] == 1         # a correction is a new version
        assert con.execute("SELECT count(*) FROM ds_nse_board_meetings").fetchone()[0] == 4
        latest = con.execute("SELECT purpose FROM ds_nse_board_meetings_latest WHERE symbol = 'BETA'").fetchall()
        assert latest == [("Dividend and bonus",)]
        cat = con.execute("SELECT description, source FROM catalog WHERE dataset = 'ds_nse_board_meetings'").fetchone()
        assert "_latest" in cat[0] and "official" in cat[1]
        dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        assert any("share a key" in i for i in pipeline.validate(spec, dup, st)[0])
        unknown = df.assign(security_id=None)
        assert any("matched a known security" in i for i in pipeline.validate(spec, unknown, st)[0])
    finally:
        con.close()


# ---------------------------------------------------------------- requests and scope

def test_request_data_tool_and_code_checks(store, market_db):
    tid = make_topic(store, market_db)
    t = store.get_topic(tid)
    did = store.request_drop(tid)
    con = db.connect_readonly(market_db)
    try:
        tb = Toolbox(con, store, tid, did, topic=t, hypothesis_ids={"H1", "H2"})
        text, eid, err = tb.call("request_data", {"need": "NSE board meeting dates for results",
                                                  "link": "dates of ALPHA results announcements"}, caller="worker H1")
        assert not err and eid is None and "logged as data request R" in text
        text, _, err = tb.call("request_data", {"need": "NSE board meeting dates for results",
                                                "link": "dates of ALPHA results announcements"}, caller="worker H2")
        assert "already requested" in text
        text, _, err = tb.call("request_data", {"need": "global shipping rates by route",
                                                "link": "freight costs matter for exporters"}, caller="worker H1")
        assert err and "must name the stock" in text
    finally:
        con.close()
    rs = store.data_requests(topic_id=tid)
    assert {r["status"] for r in rs} == {"open", "rejected"} and rs[-1]["hypothesis_id"] == "H1"
    assert scope.code_check(t, {"H1"}, "H9", "board meeting dates", "ALPHA results") .startswith("cite a hypothesis")


def test_scope_classifier_and_second_opinion(store, market_db):
    tid = make_topic(store, market_db)
    t = store.get_topic(tid)
    v = lambda s, c: reply(text=json.dumps({"scope": s, "confidence": c, "reason": "r"}))  # noqa: E731
    prov = Script(scope=[v("in_scope", 0.9), v("adjacent", 0.5), v("out_of_scope", 0.95)],
                  reviewer=[v("in_scope", 0.8)])
    mk = make_llm_factory(store, prov)
    ids = [DS.submit_request(store, t, None, set(), "admin", f"data item {i} for the stocks", "for ALPHA and BETA")[1]
           for i in range(3)]
    notes = DS.Notes()
    DS.classify_open(store, mk, notes)
    got = {r["request_id"]: (r["scope"], r["status"]) for r in store.data_requests()}
    assert got[ids[0]] == ("in_scope", "open")
    assert got[ids[1]] == ("adjacent", "awaiting_admin")       # unclear, and the reviewer disagreed
    assert got[ids[2]] == ("out_of_scope", "rejected")
    assert any("disagree" in a for a in notes.admin)
    DS.decide_scope(store, ids[1], accept=True)
    assert store.data_request(ids[1])["status"] == "open"


# ---------------------------------------------------------------- the data agent

def test_data_agent_builds_feed_and_reports(store, market_db, mdb, web):
    tid = make_topic(store, market_db)
    t = store.get_topic(tid)
    _, rid = DS.submit_request(store, t, None, set(), "admin", "NSE board meeting dates (results days)",
                               "results days for ALPHA and BETA")
    store.update_data_request(rid, scope="in_scope")
    prov = Script(data=agent_script())
    notes = DS.Notes()
    DS.process_requests(store, mdb, make_llm_factory(store, prov), notes, scout_fn=lambda llm, q: dict(FINDINGS))
    r = store.data_request(rid)
    assert r["status"] == "done", r["detail"]
    f = store.feed(r["feed_id"])
    assert f["status"] == "active" and f["last_ok"] is not None
    assert any("new feed nse_board_meetings" in a for a in notes.admin)
    con = db.connect_readonly(mdb)
    try:
        assert con.execute("SELECT count(*) FROM ds_nse_board_meetings_latest").fetchone()[0] == 3
    finally:
        con.close()
    # the agent saw only structured findings and parsed sample rows, never raw pages
    test_result = [m for role, msgs in prov.seen for m in msgs if role == "data"][-1]
    assert "board_meetings.csv" in json.dumps(test_result["content"], default=str)
    assert DS.data_notes(store, tid, None) == [f"R{rid}: new dataset ds_nse_board_meetings (NSE board meetings)"]


def test_data_agent_rejects_unreported_host_and_failing_spec(store, market_db, mdb, web):
    con = db.connect_readonly(mdb)
    try:
        ag = A.DataAgent(None, con)
        text, err = ag.t_test({"spec": SPEC})
        assert err and "not a source the scout reported" in text
        ag.res.findings.append(dict(FINDINGS))
        bad = {**SPEC, "columns": [{**SPEC["columns"][0], "source": "TICKER"}], "key": ["symbol"],
               "date_column": ""}
        text, err = ag.t_test({"spec": bad})
        assert err and "columns not in the file" in text
        text, err = ag.t_test({"spec": {**SPEC, "source": {**SPEC["source"], "kind": "official"}}})
        assert not err and json.loads(text)["ok"] and json.loads(text)["matched_securities"] == 3
        paid = {**FINDINGS, "sources": [{**FINDINGS["sources"][0], "kind": "paid"}]}
        ag2 = A.DataAgent(None, con)
        ag2.res.findings.append(paid)
        text, err = ag2.t_test({"spec": SPEC})                                # claims official, scout said paid
        assert err and "source.kind must be paid" in text
    finally:
        con.close()


def test_paid_source_waits_for_admin_then_dashboard_approves(store, market_db, mdb, web):
    tid = make_topic(store, market_db)
    _, rid = DS.submit_request(store, store.get_topic(tid), None, set(), "admin", "NSE board meeting dates feed",
                               "results days for ALPHA and BETA")
    store.update_data_request(rid, scope="in_scope")
    paid_spec = {**SPEC, "source": {**SPEC["source"], "kind": "paid"}}
    paid = {**FINDINGS, "sources": [{**FINDINGS["sources"][0], "kind": "paid"}]}
    notes = DS.Notes()
    DS.process_requests(store, mdb, make_llm_factory(store, Script(data=agent_script(paid_spec))), notes,
                        scout_fn=lambda llm, q: dict(paid))
    r = store.data_request(rid)
    f = store.feed(r["feed_id"])
    assert r["status"] == "awaiting_admin" and f["status"] == "awaiting_approval"
    assert notes.approvals == [f["feed_id"]]
    c = TestClient(create_app(store, "pw"))
    page = c.get("/data", auth=("admin", "pw"))
    assert page.status_code == 200 and "nse_board_meetings" in page.text and "Approve" in page.text
    assert c.post(f"/data/feeds/{f['feed_id']}/approve", auth=("admin", "pw"), follow_redirects=False).status_code == 303
    assert store.feed(f["feed_id"])["status"] == "active"
    assert [x["name"] for x in DS.due_feeds(store, utcnow())] == ["nse_board_meetings"]


def test_adjacent_request_is_a_one_off_unvalidated_fetch(store, market_db, mdb, web):
    tid = make_topic(store, market_db)
    _, rid = DS.submit_request(store, store.get_topic(tid), None, set(), "admin", "peer board meeting dates",
                               "peers of ALPHA in the sector")
    store.update_data_request(rid, scope="adjacent")
    DS.process_requests(store, mdb, make_llm_factory(store, Script(data=agent_script())), DS.Notes(),
                        scout_fn=lambda llm, q: dict(FINDINGS))
    r = store.data_request(rid)
    assert r["status"] == "one_off" and store.feed(r["feed_id"])["status"] == "one_off"
    con = db.connect_readonly(mdb)
    try:
        assert con.execute("SELECT count(*) FROM scratch_nse_board_meetings").fetchone()[0] == 3
        desc = con.execute("SELECT description FROM catalog WHERE dataset = 'scratch_nse_board_meetings'").fetchone()[0]
        assert desc.startswith("[UNVALIDATED")
        assert con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = "
                           "'ds_nse_board_meetings'").fetchone()[0] == 0
    finally:
        con.close()
    assert "unvalidated" in DS.data_notes(store, tid, None)[0]


def test_broken_feed_is_repaired_at_most_three_times_a_day(store, market_db, mdb, web):
    make_topic(store, market_db)
    fid = store.save_feed("nse_board_meetings", S.FeedSpec.model_validate(SPEC).model_dump(), "active")
    ok, _ = DS.run_feed(store, mdb, store.feed(fid))
    assert ok
    web.set("https://data.example.org/board_meetings.csv", MEETINGS_CSV.replace(b"MEETING DATE", b"BM_DATE"))
    fixed = {**SPEC, "columns": [SPEC["columns"][0], SPEC["columns"][1],
                                 {**SPEC["columns"][2], "source": "BM_DATE"}]}
    prov = Script(data=[reply([("test_spec", {"spec": fixed})]),
                        reply([("submit", {"decision": "feed", "spec": fixed, "note": "column renamed"})])])
    notes = DS.Notes()
    store.update_feed(fid, last_ok=utcnow() - timedelta(days=2), last_run=utcnow() - timedelta(hours=3))
    DS.run_due_feeds(store, mdb, utcnow(), make_llm_factory(store, prov), notes)
    f = store.feed(fid)
    assert f["status"] == "active" and f["spec"]["columns"][2]["source"] == "BM_DATE" and f["repairs_today"] == 1
    assert any("repaired" in a for a in notes.admin)

    # a source that stays broken: three repair attempts, then the admin hears about it
    web.set("https://data.example.org/board_meetings.csv", b"", 500)
    give_up = lambda m: reply([("submit", {"decision": "not_feasible", "note": "source down"})])  # noqa: E731
    prov2 = Script(data=[give_up] * 5)
    notes = DS.Notes()
    for _ in range(4):
        store.update_feed(fid, last_run=utcnow() - timedelta(hours=3), last_ok=utcnow() - timedelta(days=2))
        DS.run_due_feeds(store, mdb, utcnow(), make_llm_factory(store, prov2), notes)
    assert store.feed(fid)["status"] == "broken" and store.feed(fid)["repairs_today"] == 3
    assert len(prov2.seen) == 2                                             # 3rd of 3 attempts used above
    assert any("couldn't fix it" in a for a in notes.admin)


def test_tick_runs_data_step_and_emails_admin(store, market_db, mdb, web, monkeypatch):
    from research_agent.mail.config import MailConfig
    from research_agent.mail.transport import MemoryTransport

    tid = make_topic(store, market_db, cadence="manual")
    _, rid = DS.submit_request(store, store.get_topic(tid), None, set(), "admin", "NSE board meeting dates",
                               "results days for ALPHA and BETA")
    v = reply(text=json.dumps({"scope": "in_scope", "confidence": 0.9, "reason": "results days"}))
    prov = Script(scope=[v], data=agent_script())
    tr = MemoryTransport()
    cfg = MailConfig(address="agent.research@gmail.com", password="x", admin="boss@example.com")
    monkeypatch.setattr(SC, "find_triggers", lambda *a, **k: None)
    rep = SC.tick(store, mdb, now_utc=utcnow(), models=MODELS, providers={"fake": prov}, mcfg=cfg, tr=tr,
                  load_data=False, run=False, scout_fn=lambda llm, q: dict(FINDINGS))
    assert rep.errors == [] and store.data_request(rid)["status"] == "done"
    [m] = [m for m in tr.sent if m["Subject"] == "[ADMIN_ONLY] Data updates"]
    assert "nse_board_meetings" in m.get_body(("plain",)).get_content()


# ---------------------------------------------------------------- scout tools + providers

def test_scout_tools(web, store):
    page = (b"<html><body><h1>Board meetings</h1><script>evil()</script>"
            b"<a href='/board_meetings.csv'>Download CSV</a><a href='/about'>About</a></body></html>")
    web.set("https://data.example.org/page", page, headers={"content-type": "text/html"})
    text, err = scout.fetch_page("https://data.example.org/page")
    out = json.loads(text)
    assert not err and out["data_links"] == ["https://data.example.org/board_meetings.csv"]
    assert "evil" not in out["text"] and "Board meetings" in out["text"]
    text, err = scout.probe_file("https://data.example.org/board_meetings.csv")
    assert json.loads(text)["first_lines"][0] == "SYMBOL,PURPOSE,MEETING DATE"
    text, err = scout._wrap(scout.fetch_page)({"url": "http://cam.internal/"})
    assert err and "not a public address" in text


def test_web_search_maps_to_each_vendor():
    tools = [{"name": "web_search", "server": True, "max_uses": 4},
             {"name": "fetch_page", "description": "d", "input_schema": {"type": "object"}}]
    a = AnthropicProvider.to_tools(tools)
    assert a[0] == {"type": "web_search_20260318", "name": "web_search", "max_uses": 4} and a[1]["name"] == "fetch_page"
    from research_agent.engine.providers.openai_provider import OpenAIProvider

    p = OpenAIProvider.__new__(OpenAIProvider)
    kw = p.responses_request(model="gpt-6-luna", system="s", messages=[{"role": "user", "content": "x"}], tools=tools)
    assert kw["tools"][0] == {"type": "web_search"} and kw["tools"][1]["type"] == "function"


def test_scout_loop_returns_findings(web, store):
    sub = {k: v for k, v in FINDINGS.items() if k != "stopped"}
    prov = Script(scout=[reply([("probe_file", {"url": "https://data.example.org/board_meetings.csv"})]),
                         reply(stop="pause"),                       # server-side search ran long
                         reply([("submit_findings", sub)])])
    r = scout.scout(make_llm_factory(store, prov)(None), "board meeting dates")
    assert r["sources"][0]["name"] == "NSE" and r["stopped"] == ""
    probe_result = [m for role, msgs in prov.seen for m in msgs if m["role"] == "user"][-1]
    assert "SYMBOL,PURPOSE" in json.dumps(probe_result["content"], default=str)
    assert [n for n in scout.TOOLS if n.get("server")][0]["name"] == "web_search"


def test_paid_source_emails_admin_with_cost_and_reply_ok_approves(store, market_db, mdb, web, monkeypatch):
    from research_agent.mail.config import MailConfig
    from research_agent.mail.service import poll
    from research_agent.mail.transport import MemoryTransport
    from test_mail import inbound

    monkeypatch.delenv("BM_API_KEY", raising=False)
    monkeypatch.setenv("RA_WEB_URL", "http://192.168.1.20:8765")
    tid = make_topic(store, market_db, cadence="manual")
    _, rid = DS.submit_request(store, store.get_topic(tid), None, {"H1"}, "H1", "NSE board meeting dates feed",
                               "results days for ALPHA and BETA")
    store.update_data_request(rid, scope="in_scope")
    paid_spec = {**SPEC, "api_key_env": "BM_API_KEY", "api_key_param": "apikey",
                 "source": {**SPEC["source"], "kind": "paid", "price_note": "Basic plan $29/month",
                            "license_note": "internal use only"}}
    paid = {**FINDINGS, "sources": [{**FINDINGS["sources"][0], "kind": "paid", "price_note": "Basic plan $29/month"}]}
    cfg = MailConfig(address="agent.research@gmail.com", password="x", admin="boss@example.com")
    tr = MemoryTransport()
    monkeypatch.setattr(SC, "find_triggers", lambda *a, **k: None)
    SC.tick(store, mdb, now_utc=utcnow(), models=MODELS, providers={"fake": Script(data=agent_script(paid_spec))},
            mcfg=cfg, tr=tr, load_data=False, run=False, scout_fn=lambda llm, q: dict(paid))
    [ask] = [m for m in tr.sent if m["Subject"].startswith("[ADMIN_ONLY] [REPLY NEEDED] Approve data source")]
    body = ask.get_body(("plain",)).get_content()
    assert ask["To"] == "boss@example.com" and "+f" in ask["Reply-To"]
    for want in ("NSE board meeting dates feed", "Cost: Basic plan $29/month", "Licence: internal use only",
                 "BM_API_KEY=your-key", "Reply OK to approve", "http://192.168.1.20:8765/data",
                 "Nothing is bought or signed up for automatically"):
        assert want in body, want
    fid = store.data_request(rid)["feed_id"]
    assert store.feed(fid)["status"] == "awaiting_approval"

    tr.deliver(inbound(cfg.admin, "OK", reply_to=ask, to=ask["Reply-To"]))
    res = poll(store, tr, cfg, lambda t: None)
    assert [h["status"] for h in res.handled] == ["approval"]
    assert store.feed(fid)["status"] == "active"
    ack = tr.sent[-1].get_body(("plain",)).get_content()
    assert "starts once BM_API_KEY is in .env" in ack

    # approved but no key yet: the scheduler waits (no failed runs, no repairs) and says so once a day
    notes = DS.Notes()
    for _ in range(2):
        DS.run_due_feeds(store, mdb, utcnow(), None, notes)
    assert store.feed(fid)["status"] == "active" and store.feed(fid)["last_run"] is None
    assert sum("waits for its key" in a for a in notes.admin) == 1

    # a second OK changes nothing
    tr.deliver(inbound(cfg.admin, "OK", reply_to=ask))
    poll(store, tr, cfg, lambda t: None)
    assert "Nothing changed" in tr.sent[-1].get_body(("plain",)).get_content()


# ---------------------------------------------------------------- feedback loop + arbitration

def _built_feed(store, market_db, mdb, **topic_kw):
    tid = make_topic(store, market_db, **topic_kw)
    _, rid = DS.submit_request(store, store.get_topic(tid), None, set(), "admin", "NSE board meeting dates (results)",
                               "results days for ALPHA and BETA")
    store.update_data_request(rid, scope="in_scope")
    DS.process_requests(store, mdb, make_llm_factory(store, Script(data=agent_script())), DS.Notes(),
                        scout_fn=lambda llm, q: dict(FINDINGS))
    assert store.data_request(rid)["status"] == "done"
    return tid, rid


def _dispute(store, tid, problem="coverage", detail="Only 3 meetings in 2025; ALPHA had 4 results days per "
                                                     "year in prices_daily volume spikes"):
    t = store.get_topic(tid)
    did = store.request_drop(tid, trigger="admin")
    store.cancel_drop(tid, did)
    con = db.connect_readonly(store._mdb)
    try:
        tb = Toolbox(con, store, tid, did, topic=t, hypothesis_ids={"H1"})
        return tb.call("dispute_data", {"dataset": "ds_nse_board_meetings_latest", "problem": problem,
                                        "detail": detail}, caller="worker H1")
    finally:
        con.close()


def _judge(verdict, conf=0.9, limitation="covers only announced meetings"):
    return reply(text=json.dumps({"verdict": verdict, "confidence": conf, "reason": "the record shows it",
                                  "limitation": limitation if verdict == "accept_data" else ""}))


def test_feedback_rounds_then_judge_accepts(store, market_db, mdb, web):
    store._mdb = mdb
    tid, rid = _built_feed(store, market_db, mdb)
    text, _, err = _dispute(store, tid)
    assert not err and "round 1 of 2" in text
    assert store.data_request(rid)["status"] == "open"
    text, _, err = _dispute(store, tid)
    assert "already under review" in text                                  # one open round at a time

    # round 1: the data agent stands by the data
    seen = []
    defend = [lambda m: seen.append(m[0]["content"]) or reply([("describe_dataset", {"name": "ds_nse_board_meetings"})]),
              reply([("submit", {"decision": "already_have", "dataset": "ds_nse_board_meetings",
                                 "note": "NSE lists every board meeting; the 4th was a postal ballot"})])]
    notes = DS.Notes()
    DS.process_requests(store, mdb, make_llm_factory(store, Script(data=defend)), notes)
    prompt = json.loads(seen[0])
    assert prompt["feedback"][0]["problem"] == "coverage" and prompt["current_table"] == "ds_nse_board_meetings"
    assert store.feedback(rid)[0]["outcome"] == "defended" and store.data_request(rid)["status"] == "done"

    # round 2: the data agent tries a fix
    assert "round 2 of 2" in _dispute(store, tid, "gaps", "Still missing the Q3 meeting for BETA in Oct 2025")[0]
    DS.process_requests(store, mdb, make_llm_factory(store, Script(data=agent_script()[2:])), DS.Notes(),
                        scout_fn=lambda llm, q: dict(FINDINGS))
    assert [f["outcome"] for f in store.feedback(rid)] == ["defended", "retried"]

    # round 3: out of rounds, so an arbiter decides
    text = _dispute(store, tid, "gaps", "BETA Oct 2025 meeting is still not there after the fix")[0]
    assert "an arbiter decides" in text and store.data_request(rid)["status"] == "arbitration"
    notes = DS.Notes()
    DS.arbitrate(store, mdb, make_llm_factory(store, Script(judge=[_judge("accept_data")])), notes)
    r = store.data_request(rid)
    assert r["status"] == "done" and r["detail"].startswith("arbitrated (judge)") and "announced meetings" in r["detail"]
    assert any("accepted the data as is" in a for a in notes.admin)
    assert any("arbitrated" in n for n in DS.data_notes(store, tid, None))

    # research can't reopen it: told to use the data and state the limit
    text, _, err = _dispute(store, tid, "gaps", "BETA Oct 2025 meeting still missing, one more time please")
    assert not err and "already decided" in text and "accepted the data" in text
    assert store.feedback(rid)[-1]["outcome"] == "closed" and store.data_request(rid)["status"] == "done"
    acts = [e["action"] for e in store.activity(tid)]
    assert acts.count("data_feedback") == 4 and "data_arbitration" in acts


def test_unsure_judge_goes_to_admin_and_dashboard_decides(store, market_db, mdb, web, monkeypatch):
    monkeypatch.setenv("RA_WEB_URL", "http://192.168.1.20:8765")
    store._mdb = mdb
    s = store.get_settings()
    store.save_settings(s.model_copy(update={"data_feedback_rounds": 1}))
    tid, rid = _built_feed(store, market_db, mdb)
    assert "round 1 of 1" in _dispute(store, tid)[0]
    DS.process_requests(store, mdb, make_llm_factory(store, Script(data=[reply([("submit", {
        "decision": "already_have", "dataset": "ds_nse_board_meetings", "note": "it is complete"})])])), DS.Notes())
    assert "arbiter decides" in _dispute(store, tid)[0]
    notes = DS.Notes()
    DS.arbitrate(store, mdb, make_llm_factory(store, Script(judge=[_judge("not_feasible", conf=0.4)])), notes)
    r = store.data_request(rid)
    assert r["status"] == "awaiting_admin" and r["detail"].startswith("arbiter unsure")
    assert any("http://192.168.1.20:8765/data" in a and "Accept the data as is" in a for a in notes.admin)
    c = TestClient(create_app(store, "pw"))
    page = c.get("/data", auth=("admin", "pw")).text
    assert "Accept data as is" in page and "Round 1" in page
    c.post(f"/data/requests/{rid}/end", auth=("admin", "pw"))
    r = store.data_request(rid)
    assert r["status"] == "not_feasible" and "admin" in r["detail"]
    assert "already decided" in _dispute(store, tid)[0]


def test_judge_can_end_request_and_bad_disputes_are_refused(store, market_db, mdb, web):
    store._mdb = mdb
    tid, rid = _built_feed(store, market_db, mdb)
    text, _, err = _dispute(store, tid, "coverage", "too few")
    assert err and "say exactly what is wrong" in text
    t = store.get_topic(tid)
    from research_agent.dataagent import feedback as FB

    assert FB.dispute(store, t, None, "H1", "prices_daily", "gaps", "x" * 30)[1]          # not a data-agent table
    assert FB.feed_name("scratch_nse_board_meetings_latest") == "nse_board_meetings"
    for _ in range(2):
        _dispute(store, tid)
        DS.process_requests(store, mdb, make_llm_factory(store, Script(data=[reply([("submit", {
            "decision": "not_feasible", "note": "no source has more"})])])), DS.Notes())
        if store.data_request(rid)["status"] == "not_feasible":
            store.update_data_request(rid, status="done")
    _dispute(store, tid)
    DS.arbitrate(store, mdb, make_llm_factory(store, Script(judge=[_judge("not_feasible")])), DS.Notes())
    assert store.data_request(rid)["status"] == "not_feasible"
    assert [f["outcome"] for f in store.feedback(rid)] == ["conceded", "conceded", "not_feasible"]
