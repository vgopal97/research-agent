"""Driver links code suggests: the daily driver series, the price screen, and the keyword pool from filings."""

import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from research_agent import db
from research_agent import scheduler as SC
from research_agent.adapters import fred
from research_agent.graph import agents as KG
from research_agent.graph import pool as P
from research_agent.graph import screen as SCR
from research_agent.graph.core import E, Graph
from research_agent.market import ingest
from research_agent.state.config import GlobalSettings
from research_agent.state.store import utcnow
from test_graph import do_seed, edge, g, link, mdb, store, tid  # noqa: F401 (fixtures)

DAYS = pd.bdate_range("2025-06-02", "2026-12-18")
NOW = datetime(2026, 12, 20)


def prices(mdb, beta_btc=0.5, flip_half=False):  # noqa: F811
    """IREN = 1.5 x market + beta x bitcoin + noise; oil and yields are unrelated. Bitcoin trades at weekends too."""
    rng = np.random.default_rng(5)
    cal = pd.date_range(DAYS[0] - pd.Timedelta(days=5), DAYS[-1])
    btc = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, len(cal)))), index=cal)
    con = db.connect(mdb)
    n = len(DAYS)
    m = rng.normal(0, 0.01, n)
    x = np.log(btc.loc[DAYS]).diff().fillna(0).to_numpy()
    b = np.where(np.arange(n) < n // 2, beta_btc, -beta_btc) if flip_half else beta_btc
    y = 1.5 * m + b * x + rng.normal(0, 0.03, n)
    for sid, tick, r in ((10, "QQQ", m), (11, "IREN", y)):
        con.execute("INSERT INTO securities VALUES (?, ?, ?)", [sid, tick, NOW]).fetchall()
        con.execute("INSERT INTO security_ids VALUES (?, 'US', ?, ?, ?)", [sid, tick, DAYS[0].date(), DAYS[-1].date()]).fetchall()
        close = 50 * np.exp(np.cumsum(r))
        con.executemany("INSERT INTO prices_daily (security_id, exchange, trade_date, close, currency, known_on, load_id) "
                        "VALUES (?, 'US', ?, ?, 'USD', ?, 'x')",
                        [(sid, d.date(), float(c), d.to_pydatetime()) for d, c in zip(DAYS, close)]).fetchall()
    walks = {"DCOILWTICO": 70 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), "DGS10": 4 + np.cumsum(rng.normal(0, 0.05, n))}
    rows = [("CBBTCUSD", d.date(), float(v)) for d, v in btc.items()]
    rows += [(s, d.date(), float(v)) for s, vals in walks.items() for d, v in zip(DAYS, vals)]
    con.executemany("INSERT INTO driver_series VALUES (?, ?, ?, 'FRED', ?)", [(*r, NOW - timedelta(days=9)) for r in rows]).fetchall()
    con.close()


# ---------------------------------------------------------------- data

def test_driver_series_load_once_and_keep_revisions(tmp_path, monkeypatch):
    con = db.connect(tmp_path / "m.duckdb")
    vals = {"v": "80000"}

    def fetch(sid):
        if sid == "DGS2":
            raise OSError("down")
        return f"observation_date,{sid}\n2014-12-31,1\n2026-12-17,{vals['v']}\n2026-12-18,.\n".encode()

    monkeypatch.setattr(fred, "fetch_series", fetch)
    r = ingest.ingest_driver_series(con)
    assert r.rows_new == len(fred.DRIVER_SERIES) - 1 and "DGS2 failed" in " ".join(r.messages)
    assert ingest.ingest_driver_series(con).rows_new == 0
    vals["v"] = "81000"
    assert ingest.ingest_driver_series(con).rows_changed == len(fred.DRIVER_SERIES) - 1
    assert con.execute("SELECT value FROM driver_series_latest WHERE series_id = 'CBBTCUSD'").fetchall() == [(81000.0,)]
    con.close()


def test_scheduler_loads_drivers_once_a_day(store, mdb):  # noqa: F811
    calls = []

    class Ingest:
        @staticmethod
        def ingest_driver_series(con):
            calls.append(1)
            return type("R", (), {"summary": lambda self: "ok"})()

    rep = SC.TickReport()
    for h in (0, 1, 21):
        SC.load_drivers(store, mdb, utcnow() + timedelta(hours=h), rep, Ingest)
    assert len(calls) == 2


# ---------------------------------------------------------------- price screen

def test_screen_finds_the_real_driver_only(store, mdb, tid):  # noqa: F811
    prices(mdb)
    do_seed(store, mdb)
    con = db.connect_readonly(mdb)
    try:
        r = SCR.suggest(store, con, "US", "IREN", tid, today=DAYS[-1].date())
        assert [p["driver"] for p in r["passed"]] == ["Bitcoin price"] and r["passed"][0]["direction"] == 1
        assert {x["series"] for x in r["tested"]} == {"CBBTCUSD", "DCOILWTICO", "DGS10"} and len(r["added"]) == 1
        gr = Graph(store)
        s = gr.slice(store.get_topic(tid))["suggested_links"]
        assert s[0]["src"] == "Bitcoin price" and s[0]["dst"] == "US:IREN" and s[0]["found_in"] == "prices"
        assert "both halves agree" in s[0]["why"]
        plan = {"hypotheses": [{"id": "H1", "links": [{"src": "bitcoin prices", "rel": "drives", "dst": "US:IREN"}]},
                               {"id": "H2", "links": [{"src": "Crude oil price", "rel": "drives", "dst": "US:IREN"}]}]}
        assert KG.suggested_tested(plan, {"suggested_links": s}) == 1
        assert SCR.suggest(store, con, "US", "IREN", tid, today=DAYS[-1].date())["added"] == []      # already there
        said = []
        SCR.step(store, con, utcnow(), said.append)                                                   # not again this week
        assert said == []
    finally:
        con.close()


def test_screen_rejects_a_pattern_that_turns_around(mdb, store):  # noqa: F811
    prices(mdb, flip_half=True)
    con = db.connect_readonly(mdb)
    try:
        r = SCR.screen(con, "US", "IREN", today=DAYS[-1].date())
        assert r["passed"] == [] and all(x["why"] for x in r["tested"])
    finally:
        con.close()


def test_moves_skip_days_without_a_new_value():
    s = pd.Series([1.0, 2.0, 4.0], index=pd.to_datetime(["2026-12-14", "2026-12-15", "2026-12-17"]))
    days = pd.DatetimeIndex(["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"])
    d = SCR._moves(s, days, "diff", 0)
    assert np.isnan(d.iloc[0]) and d.iloc[1] == 1 and np.isnan(d.iloc[2]) and d.iloc[3] == 2
    late = SCR._moves(s, days, "diff", 1)                      # an NSE day sees the US value of the day before
    assert np.isnan(late.iloc[1]) and late.iloc[2] == 1


# ---------------------------------------------------------------- keyword pool

PLAIN = "Market conditions and competition could harm our results. Our employees are important. "
MINING = ("Our revenue depends on the network hash rate, and an increase in the network hash rate reduces the bitcoin we earn. "
          "Higher electricity costs at Childress increase our cost of revenue. We depend on GPU supply. ")


class Edgar:
    def __init__(self):
        self.docs = 0

    def submissions(self, cik):
        return {"cik": cik, "filings": {"recent": {"accessionNumber": [f"{cik}-26-1"], "form": ["10-K"],
                "filingDate": ["2026-03-01"], "acceptanceDateTime": [None], "reportDate": [""], "items": [""],
                "primaryDocument": ["a.htm"]}}}

    def document(self, cik, accession, doc):
        self.docs += 1
        if cik == "0001878848":
            body = PLAIN * 40 + MINING * 10 + ("Our Sweetwater campus is large. " * 9 if accession.endswith("1") else "")
        else:
            body = PLAIN * 700 + "Electricity costs matter. "
        return f"<html><ix:header>junk hash rate</ix:header><p>{body}</p></html>"


class Judge:
    """Keeps terms about hash rate, power and GPU supply; one quote is made up."""
    def __init__(self):
        self.seen = []

    def json(self, *, prompt, **kw):
        p, out = json.loads(prompt), []
        if "entries" in p:                          # the second pass
            assert all(e["quotes"] for e in p["entries"])
            names = {"Bitcoin network hash rate": ("Bitcoin network hash rate", "opposite", True),
                     "Electricity price": ("Power price", "opposite", True), "Weather": ("Weather", "unclear", False)}
            return {"groups": [dict(entries=[e["n"], 99], name=names[e["driver"]][0], direction=names[e["driver"]][1],
                                    keep=names[e["driver"]][2], if_it_rises="Costs go up.", importance=1)
                               for e in p["entries"]]}
        for t in p["terms"]:
            self.seen.append(t["term"])
            text = " ".join(x["text"] for x in t["passages"])
            base = dict(n=t["n"], is_driver=True, reject_reason="", existing="", affects="revenue", direction="opposite")
            if t["term"] == "network hash rate":
                q = "an increase in the network hash rate reduces the bitcoin we earn"
                assert q in text
                out.append({**base, "driver": "Bitcoin network hash rate", "quote": q})
            elif t["term"] == "electricity costs":
                out.append({**base, "driver": "Electricity price", "affects": "costs",
                            "quote": "Higher electricity costs at Childress increase our cost of revenue"})
            elif t["term"] == "childress":
                out.append({**base, "driver": "Weather", "quote": "Higher electricity costs at Childress increase our cost of revenue"})
            elif t["term"] == "gpu supply":
                out.append({**base, "driver": "GPU supply", "quote": "GPU supply is the largest risk we have ever seen"})
            else:
                out.append({**base, "is_driver": False, "reject_reason": "not outside its control", "driver": "", "quote": ""})
        return {"terms": out}


@pytest.fixture
def pooled(store, mdb, tid, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("RA_FILINGS_DIR", str(tmp_path / "filings"))
    monkeypatch.setattr(P, "MIN_BASELINE", 6)
    con = db.connect(mdb)
    sics = ("3674", "2834", "6022", "1311", "4911", "3711", "5812", "7372")
    for i, _ in enumerate(sics):
        con.execute("INSERT INTO us_tickers (ticker, name, type, cik, active, known_on) VALUES (?, ?, 'CS', ?, true, ?)",
                    [f"C{i}", f"Comp{i} Inc", str(2000 + i).zfill(10), NOW]).fetchall()
    con.execute("DELETE FROM filings").fetchall()
    for n, form, d in ((1, "10-K", "2026-08-28"), (2, "10-Q", "2026-11-05"), (3, "8-K", "2026-11-06")):
        con.execute("INSERT INTO filings (accession, cik, form, filing_date, primary_doc, known_on, load_id) "
                    "VALUES (?, '0001878848', ?, ?, 'x.htm', ?, 'x')", [f"0001-26-{n}", form, d, NOW]).fetchall()
    con.close()
    do_seed(store, mdb)
    gr = Graph(store)
    from sqlalchemy import update

    from research_agent.graph.core import N
    with gr.eng.begin() as c:
        for i, sic in enumerate(sics):
            n = c.execute(select(N).where(N.c.key == f"us:cik{str(2000 + i).zfill(10)}")).mappings().one()
            c.execute(update(N).where(N.c.node_id == n["node_id"]).values(attrs={**n["attrs"], "sic": sic}))
    ro = db.connect_readonly(mdb)
    yield store, ro, tid
    ro.close()


def test_pool_filters_terms_and_suggests_links(pooled):
    store, con, tid = pooled  # noqa: F811
    edgar, llm = Edgar(), Judge()
    r = P.build(store, con, llm, "IREN", topic_id=tid, client=edgar, now=NOW)
    assert r["reports"] == ["10-K 2026-08-28", "10-Q 2026-11-05"]
    assert {k["term"] for k in r["kept"]} == {"network hash rate", "electricity costs"}
    why = {x["term"]: x["why"] for x in r["rejected"]}
    assert why["sweetwater campus"] == "in only one report"
    assert why["market conditions"].startswith("not distinctive")
    assert why.get("childress", "a passing detail: Costs go up.") == "a passing detail: Costs go up."
    assert why["gpu supply"] == "the quote isn't in the filings"
    assert "market conditions" not in llm.seen and "hash rate" not in why        # part of the longer term
    assert not any("iren" in t for t in llm.seen)
    gr = Graph(store)
    links = {x["src"]: x for x in gr.slice(store.get_topic(tid))["suggested_links"]}
    assert set(links) == {"Bitcoin network hash rate", "Power price"}
    assert links["Power price"]["direction"] == "opposite" and links["Power price"]["why"].startswith("If it rises: Costs go up. 10-")
    from fastapi.testclient import TestClient
    from research_agent.web.app import create_app
    c = TestClient(create_app(store, "a-long-password"))
    c.auth = ("admin", "a-long-password")
    page = c.get("/health/graph").text
    assert "Keywords from filings" in page and "in only one report" in page and "reduces the bitcoin we earn" in page
    # again: nothing is fetched or added twice, and terms keep their first date
    n = edgar.docs
    again = P.build(store, con, Judge(), "IREN", topic_id=tid, client=edgar, now=NOW + timedelta(days=100))
    assert edgar.docs == n and again["links"] == []
    rows = {t["term"]: t for t in P.terms(store)}
    assert rows["network hash rate"]["status"] == "kept" and rows["network hash rate"]["first_at"] == NOW
    assert rows["network hash rate"]["edge_id"] and rows["market conditions"]["status"] == "rejected"


def test_only_steady_drivers_become_links():
    def rows(**said):
        out = []
        for k in ("bitcoin", "bitcoin price", "power", "digital assets", "hash rate", "spare"):
            d, way, imp = said.get(k.replace(" ", "_")) or (None, None, None)
            out.append({"key": k, "score": 1.0, **({"driver": d, "direction": way, "importance": imp} if d else {"why": "not a driver: x"})})
        return out
    btc, coin, power = ("Bitcoin price", "same", 1), ("Value of mined coins", "same", 1), ("Power price", "opposite", 2)
    got = {r["key"]: r for r in P.agree([
        rows(bitcoin=btc, bitcoin_price=btc, power=power, digital_assets=("Mining regulation", "opposite", 1), hash_rate=("Hash rate", "opposite", 1)),
        rows(bitcoin=coin, bitcoin_price=coin, power=power, digital_assets=btc, hash_rate=("Hash rate", "same", 3), spare=power),
        rows(bitcoin=btc, bitcoin_price=btc, power=("Power price", "opposite", 1), digital_assets=("Mining regulation", "opposite", 1),
             hash_rate=("Hash rate", "opposite", 3))])}
    steady = {k for k, r in got.items() if r.get("steady")}
    assert steady == {"bitcoin", "bitcoin price", "power"}                     # another name for the same terms is fine
    assert got["bitcoin"]["direction"] == "same" and got["power"]["importance"] == 2
    assert not got["digital assets"].get("why") and got["hash rate"]["direction"] == "opposite"     # kept, but not linked
    assert got["hash rate"]["importance"] == 3 and got["spare"]["why"] == "only 1 of 3 readings called it a driver"


def test_unused_terms_are_archived(pooled, monkeypatch):
    store, con, tid = pooled  # noqa: F811
    monkeypatch.setattr(P, "LINKS_PER_RUN", 1)
    P.build(store, con, Judge(), "IREN", topic_id=tid, client=Edgar(), now=NOW)
    monkeypatch.setattr(P, "LINKS_PER_RUN", 0)
    P.build(store, con, Judge(), "IREN", topic_id=tid, client=Edgar(), now=NOW + timedelta(days=91))
    got = sorted((t["status"], bool(t["edge_id"])) for t in P.terms(store) if t["status"] != "rejected")
    assert got == [("archived", False), ("kept", True)]


def test_step_reads_only_the_named_stocks(pooled, monkeypatch):
    store, con, tid = pooled  # noqa: F811
    monkeypatch.setenv("SEC_USER_AGENT", "app a@example.com")
    monkeypatch.setattr("research_agent.adapters.edgar.EdgarClient", Edgar)
    said = []
    store.save_settings(GlobalSettings(graph_pool_stocks="US:MARA"))
    P.step(store, con, utcnow(), lambda t: Judge(), said.append)
    assert said == []
    store.save_settings(GlobalSettings())
    P.step(store, con, utcnow(), lambda t: Judge(), said.append)
    assert "2 kept, 2 link(s)" in said[-1]
    said.clear()
    P.step(store, con, utcnow(), lambda t: Judge(), said.append)                  # no new report
    assert said == []
    assert P.allowed("IREN, us:mara") == {"US:IREN", "US:MARA"} and P.allowed("all") is None and P.allowed("") == set()


# ---------------------------------------------------------------- the map

def test_map_and_link_details(store, g, tid):  # noqa: F811
    from fastapi.testclient import TestClient
    from research_agent.web.app import create_app
    from test_graph import evidence

    p, shut = link(g, tid, note="<b>why</b>"), link(g, tid, src="Hash rate")
    fid = store.add_finding(tid, "IREN follows bitcoin")
    g.attach(p.edge_id, fid, 1, one_sided=True)
    evidence(store, tid, fid, 0.9)
    bad = store.add_finding(tid, "Hash rate matters")
    g.attach(shut.edge_id, bad, 1)
    evidence(store, tid, bad, -3.0, step=-0.9)
    g.refresh()
    c = TestClient(create_app(store, "a-long-password"))
    assert c.get("/health/graph/map?at=US:IREN").status_code == 401
    c.auth = ("admin", "a-long-password")
    d = c.get("/health/graph/map?at=US:IREN").json()
    assert d["center"]["ticker"] == "US:IREN" and [x["node"]["name"] for x in d["links"]] == ["Bitcoin price"]
    assert d["links"][0]["confidence"] == 0.71 and d["links"][0]["side"] == "in" and d["links"][0]["direction"] == 1
    assert len(c.get("/health/graph/map?at=US:IREN&archived=1").json()["links"]) == 2
    back = c.get(f"/health/graph/map?at={d['links'][0]['node']['id']}").json()
    assert {x["node"]["name"] for x in back["links"]} == {"IREN Limited", "Bitcoin in US dollars"}
    assert "similar" in c.get("/health/graph/map?at=bitcoinz").json()
    x = c.get(f"/health/graph/link/{p.edge_id}").json()
    assert x["claims"][0]["only_if_true"] and x["claims"][0]["confidence"] == 0.71 and x["topic"] == "IREN"
    assert [h["what"] for h in x["history"]] == ["add", "tested"] and c.get("/health/graph/link/999999").status_code == 404
    page = c.get("/health/graph")
    assert page.status_code == 200 and 'data-at="US:IREN"' in page.text and "&lt;b&gt;" not in page.text.split("gm-canvas")[0]


def test_topic_page_opens_its_own_map_and_telemetry(store, g, tid):
    from fastapi.testclient import TestClient
    from research_agent.health import apis
    from research_agent.web.app import create_app

    link(g, tid)
    other = store.create_topic(title="Other topic", question="q", markets=["US"])
    apis.bind(store.eng)
    for t, model in ((tid, "model-mine"), (other, "model-other")):
        apis.record("openai", ok=True, info={"model": model, "topic_id": t, "tokens": 5, "input": 3, "output": 2, "stop": "end"})
    apis.record("nse", ok=True, endpoint="nse.example/file")
    apis.flush()
    c = TestClient(create_app(store, "a-long-password"))
    c.auth = ("admin", "a-long-password")
    page = c.get(f"/topics/{tid}").text
    for want in (f"/health/graph?topic={tid}#gmap", f"/health/telemetry?topic={tid}&hours=168", f"/health/graph?topic={tid}&at=US%3AIREN#gmap"):
        assert want in page, want
    assert 'data-at="US:IREN"' in c.get(f"/health/graph?topic={tid}").text
    mine = c.get(f"/health/telemetry?topic={tid}").text
    assert "model-mine" in mine and "model-other" not in mine and "nse.example" not in mine
    everything = c.get("/health/telemetry").text
    assert "model-other" in everything and "nse.example" in everything
    assert c.get("/health/telemetry?topic=9999").status_code == 404 and c.get("/health/graph?topic=9999").status_code == 404
