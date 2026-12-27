"""Knowledge graph: seeding, validation, duplicates, promotion on ledger evidence, pruning, agents, dashboard."""

import json
import math
from datetime import date, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from research_agent import db
from research_agent.dataagent import service as DS
from research_agent.graph import agents as KG
from research_agent.graph import model as M
from research_agent.graph import sectors as SEC
from research_agent.graph import seed as SEED
from research_agent.graph import upkeep as UP
from research_agent.graph.core import A, E, Graph, GraphError, N, decayed
from research_agent.state import schema as S
from research_agent.state.config import GlobalSettings, TopicConfig
from research_agent.state.store import StockRef, Store, make_engine, utcnow
from research_agent.web.app import create_app
from synth import build_market
from test_dataagent import FINDINGS, Script, make_llm_factory, reply
from test_engine import FakeModel, market_db, mkt, resp, run, text, tool_use  # noqa: F401 (fixtures)

NOW = db.utcnow()
D = date(2026, 12, 18)
MEMBERS = pd.DataFrame([("INE040A01034", "HDFCBANK", "HDFC Bank Ltd.", "Financial Services"),
                        ("INE002A01018", "RELIANCE", "Reliance Industries Ltd.", "Oil Gas & Consumable Fuels")],
                       columns=["isin", "symbol", "name", "industry"])
BSE = pd.DataFrame([("INE040A01034", "500180", "HDFCBANK", "HDFC BANK LTD"),
                    ("INE999Z01011", "511111", "TINYCO", "TINY CO LTD"),
                    ("INE999Z07018", "911111", "TINYBOND", "TINY CO 9% NCD")], columns=["isin", "code", "symbol", "name"])


class FakeNse:
    def total_market(self):
        return ("Company Name,Industry,Symbol,Series,ISIN Code\n" + "\n".join(
            f"{r.name},{r.industry},{r.symbol},EQ,{r.isin}" for r in MEMBERS.itertuples(index=False))).encode()


class FakeEdgar:
    def __init__(self):
        self.calls = 0

    def submissions(self, cik):
        self.calls += 1
        return {"0001878848": {"sic": "6199", "sicDescription": "Finance Services"},
                "0001045810": {"sic": "3674", "sicDescription": "Semiconductors & Related Devices"}}.get(cik, {})


@pytest.fixture
def mdb(tmp_path):
    path = tmp_path / "kg.duckdb"
    con = db.connect(path)
    for sid, name, ids in ((1, "HDFC BANK", [("ISIN", "INE040A01034"), ("NSE", "HDFCBANK")]),
                           (2, "RELIANCE INDUSTRIES", [("ISIN", "INE002A01018"), ("NSE", "RELIANCE")]),
                           (3, "GOLD ETF", [("ISIN", "INF000000001"), ("NSE", "GOLDBEES")]),
                           (4, "Financial Select Sector SPDR", [("US", "XLF")])):
        con.execute("INSERT INTO securities VALUES (?, ?, ?)", [sid, name, NOW]).fetchall()
        for t, v in ids:
            con.execute("INSERT INTO security_ids VALUES (?, ?, ?, ?, ?)", [sid, t, v, D, D]).fetchall()
    for t, name, typ, cik, active in (("IREN", "IREN Limited Ordinary Shares", "CS", "0001878848", True),
                                      ("NVDA", "NVIDIA Corporation Common Stock", "CS", "0001045810", True),
                                      ("HDB", "HDFC Bank Limited American Depositary Shares", "ADRC", "0001144967", True),
                                      ("XLF", "Financial Select Sector SPDR", "ETF", None, True),
                                      ("OLD", "Old Corp", "CS", "0000000001", False)):
        con.execute("INSERT INTO us_tickers (ticker, name, type, cik, active, known_on) VALUES (?, ?, ?, ?, ?, ?)",
                    [t, name, typ, cik, active, NOW]).fetchall()
    con.execute("INSERT INTO index_levels (index_name, exchange, trade_date, close, known_on, load_id) "
                "VALUES ('Nifty Bank', 'NSE', ?, 50000, ?, 'x')", [D, NOW]).fetchall()
    con.execute("INSERT INTO fx_rates VALUES ('USDINR', ?, 92.3, 'FRED', ?)", [D, NOW]).fetchall()
    con.execute("INSERT INTO filings (accession, cik, form, filing_date, known_on, load_id) "
                "VALUES ('0001-26-1', '0001878848', '10-K', ?, ?, 'x')", [D, NOW]).fetchall()
    con.close()
    return path


@pytest.fixture
def store(tmp_path):
    return Store(make_engine(tmp_path / "state.sqlite"))


def do_seed(store, mdb, bse=BSE):
    con = db.connect_readonly(mdb)
    try:
        return SEED.seed(store, con, nse_client=FakeNse(), bse_fetch=lambda d: bse)
    finally:
        con.close()


@pytest.fixture
def g(store, mdb):
    do_seed(store, mdb)
    return Graph(store)


@pytest.fixture
def tid(store):
    # IREN has no security_id on the real machine either; the graph finds it by symbol
    return store.create_topic(title="IREN", question="q?", markets=["US"], stocks=[StockRef("US", "IREN")],
                              config=TopicConfig(plan_approval_drops=0), start=True)


def edge(g, eid):
    with g.eng.connect() as c:
        return dict(c.execute(select(E).where(E.c.edge_id == eid)).mappings().one())


def link(g, tid=None, src="Bitcoin price", dst="US:IREN", direction="same", **kw):
    return g.propose_link(**{**dict(src_type="driver", src=src, rel="drives", dst_type="company", dst=dst,
                                    direction=direction, topic_id=tid), **kw})


def evidence(store, tid, fid, lo, bucket="moderate_strong", step=0.9, status="open", origin=None):
    store.update_finding(tid, fid, log_odds=lo, evidence_ids=[], status=status,
                         detail={"counted": [{"bucket": bucket, "step": step, "kind": "quant",
                                               **({"origin": origin} if origin else {})}]})


# ---------------------------------------------------------------- names

def test_names_and_near_duplicates():
    assert M.company_key("HDFC Bank Ltd.") == M.company_key("HDFC BANK LIMITED") == "hdfc bank"
    assert M.norm("Crude oil prices") == M.norm("The crude oil price")
    s = lambda a, b: M.similarity(M.norm(a), M.norm(b))  # noqa: E731
    assert s("Price of crude oil", "Crude oil price") == 1.0
    assert s("AI data center demand", "AI data centre demand") >= M.SAME
    # look alike, mean different things
    for a, b in (("US 10-year yield", "US 2-year yield"), ("US inflation", "India inflation"),
                 ("Pharma exports", "Pharma imports"), ("RBI rate cuts", "RBI rate hikes")):
        assert s(a, b) == 0.0, (a, b)
    assert s("US exports to India", "India exports to US") < M.SAME


def test_sic_codes_land_in_nse_sectors():
    for sic, sector in ((3674, "Information Technology"), (7372, "Information Technology"), (2834, "Healthcare"),
                        (6022, "Financial Services"), (1311, "Oil Gas & Consumable Fuels"), (4911, "Power"),
                        (3711, "Automobile and Auto Components"), (6798, "Realty"), (5812, "Consumer Services")):
        assert SEC.sic_sector(sic) == sector, sic
    assert SEC.sic_sector("") is None
    assert {s for *_, s in SEC._SIC} <= set(SEC.SECTORS)


# ---------------------------------------------------------------- seeding

def test_seed_builds_backbone_once(store, mdb, g):
    out = g.lookup("NSE:HDFCBANK")
    assert out["nodes"][0]["name"] == "HDFC Bank Ltd. (NSE:HDFCBANK)"
    assert any("part_of industry Financial Services" in x for x in out["links"])
    assert g.lookup("BSE:500180")["nodes"] == out["nodes"]                  # one node per issuer, not per exchange
    assert g.lookup("BSE:TINYCO")["nodes"][0]["type"] == "company"
    assert "error" in g.lookup("NSE:GOLDBEES") and "error" in g.lookup("US:XLF") and "error" in g.lookup("US:OLD")
    assert g.lookup("Nifty Bank")["nodes"][0]["data_series"]["where"] == {"index_name": "Nifty Bank"}
    assert "could be" in g.lookup("HDFC Bank")["error"]                       # the ADR is another listing
    before = g.counts()
    again = do_seed(store, mdb)
    assert (again["nodes_added"], again["links_added"], again["aliases_added"], again["nodes_changed"]) == (0, 0, 0, 0)
    assert g.counts() == before


def test_seed_survives_missing_lists_and_marks_unlisted(store, mdb, g):
    def boom(d):
        raise OSError("blocked")

    con = db.connect_readonly(mdb)
    r = SEED.seed(store, con, nse_client=FakeNse(), bse_fetch=boom)
    con.close()
    assert "BSE listing not read" in r["notes"][0] and r["unlisted"] == 0     # a failed list delists nobody
    assert do_seed(store, mdb, BSE.iloc[:1])["unlisted"] == 1
    assert g.search("tiny")[0]["attrs"]["unlisted"]
    do_seed(store, mdb)
    assert "unlisted" not in g.search("tiny")[0]["attrs"]


def test_classify_us_topic_stocks_first(store, g, tid):
    fake = FakeEdgar()
    assert SEED.classify_us(store, limit=1, client=fake) == {"classified": 1, "left": 2, "failed": 0}
    iren = g.lookup("US:IREN")
    assert any("part_of industry Finance Services" in x for x in iren["links"])
    assert any("Finance Services part_of industry Financial Services" in x for x in g.lookup("Finance Services")["links"])
    SEED.classify_us(store, limit=10, client=fake)
    assert fake.calls == 3 and not SEED.unclassified_us(g)                   # no code found is remembered too


# ---------------------------------------------------------------- proposals

def test_proposals_are_validated(g, tid):
    p = link(g, tid)
    assert p.created and edge(g, p.edge_id)["status"] == "proposed"
    again = link(g, tid, src="bitcoin prices", direction="opposite")
    assert not again.created and again.edge_id == p.edge_id and again.flip == -1
    for kw, msg in ((dict(dst="US:MADEUP"), "no company called"), (dict(rel="part_of"), "unknown link type"),
                    (dict(rel="supplier_of"), "supplier_of links company"), (dict(src="x" * 200), "2 to 120"),
                    (dict(src_type="source", src="FRED"), "drives links"), (dict(dst="HDFC Bank"), "could be")):
        with pytest.raises(GraphError, match=msg):
            link(g, tid, **kw)
    assert g.search("madeup") == []
    # customers are stored as suppliers, competitors one way round
    a = g.propose_link(src_type="company", src="US:NVDA", rel="supplier_of", dst_type="company", dst="US:IREN")
    b = g.propose_link(src_type="company", src="US:IREN", rel="customer_of", dst_type="company", dst="US:NVDA")
    assert a.edge_id == b.edge_id and not b.created
    # a theme and a driver with the same name are one idea
    link(g, tid, src_type="theme", src="Bitcoin price", dst="US:NVDA")
    with g.eng.connect() as c:
        assert len(c.execute(select(N).where(N.c.key == "bitcoin price")).all()) == 1


def test_refused_link_leaves_no_new_node(g, tid):
    with pytest.raises(GraphError):
        link(g, tid, src="Some new driver", dst="US:MADEUP")
    assert g.search("some new driver") == []


def test_exposed_to_a_driver_is_the_same_link(g, tid):
    p = link(g, tid)
    q = g.propose_link(src_type="company", src="US:IREN", rel="exposed_to", dst_type="driver", dst="Bitcoin price",
                       direction="same", topic_id=tid)
    assert q.edge_id == p.edge_id and not q.created


def test_links_from_before_that_rule_are_folded(store, g, tid):
    def old_style(p):
        with g.eng.begin() as c:
            e = dict(c.execute(select(E).where(E.c.edge_id == p.edge_id)).mappings().one())
            c.execute(update(E).where(E.c.edge_id == p.edge_id).values(src=e["dst"], rel="exposed_to", dst=e["src"]))
    a, b = link(g, tid), link(g, tid, src="Hash rate")
    old_style(a), old_style(b)
    assert link(g, tid).edge_id == a.edge_id                                  # found, not doubled
    with g.eng.begin() as c:
        e = edge(g, a.edge_id)
        twin = c.execute(E.insert().values(**{**{k: v for k, v in e.items() if k != "edge_id"}, "src": e["dst"],
                                              "rel": "drives", "dst": e["src"]})).inserted_primary_key[0]
    fid = store.add_finding(tid, "c")
    g.attach(a.edge_id, fid, 1, one_sided=True)
    evidence(store, tid, fid, 0.9)
    assert g.one_way() == 2 and g.one_way() == 0
    assert edge(g, a.edge_id)["status"] == "archived" and edge(g, b.edge_id)["rel"] == "drives"
    assert [x["edge_id"] for x in g.refresh()] == [twin]                      # its evidence moved along


def test_caps(store, g, tid):
    store.save_settings(GlobalSettings(graph_links_per_round=2, graph_open_links_per_topic=3))
    did = store.request_drop(tid)
    for s in ("Power cost", "Hash rate"):
        link(g, tid, src=s, drop_id=did)
    with pytest.raises(GraphError, match="this round already"):
        link(g, tid, src="GPU supply", drop_id=did)
    link(g, tid, src="GPU supply", drop_id=did + 1)
    with pytest.raises(GraphError, match="untested links waiting"):
        link(g, tid, src="Interest cost", drop_id=did + 1)


# ---------------------------------------------------------------- promotion

def test_links_move_on_ledger_evidence(store, g, tid):
    p = link(g, tid)
    fid = store.add_finding(tid, "IREN follows bitcoin")
    g.attach(p.edge_id, fid, 1)
    evidence(store, tid, fid, 0.0, bucket="anecdotal", step=0.0)
    assert g.refresh([p.edge_id]) == []                                       # anecdotes move nothing
    evidence(store, tid, fid, 0.9)
    assert g.refresh([p.edge_id])[0]["to"] == "tested"
    assert edge(g, p.edge_id)["basis"] == "ledger"
    evidence(store, tid, fid, 2.5, status="settled")
    assert g.refresh([p.edge_id]) == []                                       # settled, but no strong test yet
    evidence(store, tid, fid, 2.6, bucket="strong", step=1.25, status="settled")
    assert g.refresh([p.edge_id])[0]["to"] == "confirmed"
    assert "driver Bitcoin price drives company IREN" in g.lookup("Bitcoin price")["links"][0]
    # evidence ages: 90 days on, 93% has decayed to 72%; after 150 it needs testing again
    assert g.refresh(now=utcnow() + timedelta(days=90)) == []
    assert g.refresh(now=utcnow() + timedelta(days=150))[0]["to"] == "tested"


def test_archived_link_needs_new_support_to_come_back(store, g, tid):
    p = link(g, tid)
    old = store.add_finding(tid, "IREN follows bitcoin")
    g.attach(p.edge_id, old, 1)
    evidence(store, tid, old, -2.0, step=-0.9, origin="prices")
    assert g.refresh([p.edge_id])[0]["to"] == "archived"
    again = link(g, tid)                                                      # proposing it changes nothing
    assert not again.created and again.edge_id == p.edge_id and "stays archived (the evidence contradicts" in again.text
    topic = store.get_topic(tid)
    assert "the evidence contradicts it" in g.slice(topic)["archived_links"][0] and not any(
        "Bitcoin price" in x for x in g.slice(topic)["links"])
    assert g.refresh([p.edge_id]) == []                                       # the old result again
    # the same evidence under a reworded claim, even when read the other way
    new = store.add_finding(tid, "Bitcoin moves IREN")
    g.attach(p.edge_id, new, 1)
    evidence(store, tid, new, 3.0, origin="prices")
    assert g.refresh([p.edge_id]) == []
    # new support, but the evidence as a whole is still against it (18%)
    store.update_finding(tid, new, log_odds=0.5, evidence_ids=[], status="open",
                         detail={"counted": [{"bucket": "moderate", "step": 0.5, "kind": "quant", "origin": "filing"}]})
    assert g.refresh([p.edge_id]) == [] and edge(g, p.edge_id)["confidence"] == pytest.approx(0.18, abs=0.01)
    evidence(store, tid, new, 1.6, origin="another filing")
    assert g.refresh([p.edge_id])[0]["to"] == "tested"
    assert [x["action"] for x in g.changes(4)][0] == "link_tested"


def test_narrow_claim_counts_only_when_it_holds(store, g, tid):
    p = link(g, tid)
    fid = store.add_finding(tid, "IREN signed a new contract this week")
    g.attach(p.edge_id, fid, 1, one_sided=True)
    evidence(store, tid, fid, -2.0, step=-0.9)
    assert g.refresh([p.edge_id]) == [] and edge(g, p.edge_id)["status"] == "proposed"
    g.attach(p.edge_id, fid, 1)                                               # a later plan can't widen it
    assert g.refresh([p.edge_id]) == []
    evidence(store, tid, fid, 0.9, origin="x")
    assert g.refresh([p.edge_id])[0]["to"] == "tested"


def test_restore_puts_a_misjudged_link_back(store, g, tid):
    p = link(g, tid)
    fid = store.add_finding(tid, "narrow")
    g.attach(p.edge_id, fid, 1)
    evidence(store, tid, fid, -3.0, step=-0.9)
    g.refresh()
    assert g.archived_links()[0]["edge_id"] == p.edge_id
    assert "Bitcoin price drives" in g.restore(p.edge_id, "claims were narrower")
    assert g.refresh() == [] and edge(g, p.edge_id)["status"] == "proposed" and g.archived_links() == []
    with pytest.raises(GraphError, match="not an archived"):
        g.restore(p.edge_id, "again")


def test_purged_topic_keeps_the_link_without_its_evidence(store, g, tid):
    p = link(g, tid)
    fid = store.add_finding(tid, "c")
    g.attach(p.edge_id, fid, 1)
    evidence(store, tid, fid, 0.9)
    g.refresh()
    store.transition(tid, "archive")
    store.purge_topic(tid, "IREN")
    assert g.refresh()[0]["to"] == "proposed" and edge(g, p.edge_id)["topic_id"] is None


# ---------------------------------------------------------------- facts from the data agent

def test_data_agent_facts(store, mdb, g, tid):
    con = db.connect_readonly(mdb)
    try:
        assert "1 rows" in g.link_series(con, indicator="INR per dollar rate", dataset="fx_rates_latest", column="rate",
                                         where={"pair": "USDINR"})
        for kw, msg in ((dict(dataset="nope"), "no dataset"), (dict(column="nope"), "no column"),
                        (dict(where={"pair": "EURINR"}), "no rows"), (dict(where={'x" OR 1=1 --': 1}), "no column")):
            with pytest.raises(GraphError, match=msg):
                g.link_series(con, **{**dict(indicator="X rate", dataset="fx_rates_latest", column="rate"), **kw})
        base = dict(src="US:NVDA", rel="supplier_of", dst_type="company", dst="US:IREN", known_hosts={"nvidia.com"})
        assert g.add_fact(con, source="https://nvidia.com/pr", **base).endswith("(proposed)")
        assert g.add_fact(con, source="0001-26-1", **base).endswith("(confirmed)")     # a filing and a second source
        assert g.add_fact(con, source="0001-26-1", **{**base, "rel": "competitor_of"}).endswith("(tested)")
        for kw, msg in ((dict(source="https://blog.example/x"), "not a source"), (dict(source="123"), "accession"),
                        (dict(source="0001-26-1", dst="US:HDB"), "not made by either")):
            with pytest.raises(GraphError, match=msg):
                g.add_fact(con, **{**base, **kw})
        with pytest.raises(GraphError, match="between 0 and 1"):
            g.add_fact(con, share=40, source="0001-26-1", **{**base, "rel": "exposed_to"})
    finally:
        con.close()
    assert g.refresh() == []                                                  # source-backed facts don't need the ledger


def test_data_agent_answers_a_relationship_request(store, mdb, g, tid):
    _, rid = DS.submit_request(store, store.get_topic(tid), None, set(), "admin", "Who supplies GPUs to IREN",
                               "suppliers of IREN, the topic's stock")
    store.update_data_request(rid, scope="in_scope")
    rel = {"src": "US:IREN", "rel": "customer_of", "dst_type": "company", "dst": "US:NVDA", "source": "0001-26-1",
           "note": "buys GPUs from NVIDIA"}
    prov = Script(data=[reply([("add_relation", {**rel, "dst": "US:MADEUP"})]), reply([("add_relation", rel)]),
                        reply([("submit", {"decision": "graph", "note": "from the 10-K"})])])
    notes = DS.Notes()
    DS.process_requests(store, mdb, make_llm_factory(store, prov), notes, scout_fn=lambda llm, q: dict(FINDINGS))
    r = store.data_request(rid)
    assert r["status"] == "done" and "supplier_of" in r["detail"]
    assert "supplier_of" in DS.data_notes(store, tid, None)[0]
    assert "not in the graph" in json.dumps(prov.seen[1][1], default=str)


# ---------------------------------------------------------------- slice, merge, prune

def test_slice_is_small_and_skips_sector_peers(store, g, tid):
    SEED.classify_us(store, limit=10, client=FakeEdgar())
    link(g, tid)
    s = g.slice(store.get_topic(tid))
    assert s["links"][0].startswith("driver Bitcoin price drives company IREN Limited (US:IREN) [proposed, same direction")
    assert any("Finance Services part_of" in x for x in s["links"])
    assert not any("HDFC" in x for x in s["links"]) and len(s["links"]) < 20
    assert "Crude oil price" in s["known_themes_and_drivers"]


def test_merge_moves_links_and_evidence(store, g, tid):
    a, b = link(g, tid, src="GPU rental demand"), link(g, tid, src="Demand for rented GPUs in clouds")
    c2 = link(g, tid, src="Demand for rented GPUs in clouds", dst="US:NVDA")
    fid = store.add_finding(tid, "c")
    g.attach(b.edge_id, fid, 1)
    evidence(store, tid, fid, 0.9)
    g.refresh()
    dup, keep = g.search("rented")[0]["node_id"], g.search("gpu rental")[0]["node_id"]
    g.merge(dup, keep, actor="admin")
    assert edge(g, b.edge_id)["status"] == "archived" and edge(g, a.edge_id)["status"] == "tested"
    assert edge(g, c2.edge_id)["src"] == keep
    assert g.refresh() == []                                                  # the evidence moved too
    assert link(g, tid, src="Demand for rented GPUs in clouds").edge_id == a.edge_id    # the old name still works
    with pytest.raises(GraphError, match="already merged"):
        g.merge(dup, keep)
    with pytest.raises(GraphError, match="backbone"):
        g.merge(g.search("crude oil price")[0]["node_id"], keep)


def test_prune_archives_merges_and_reports(store, g, tid):
    old, new = link(g, tid, src="Hash rate"), link(g, tid, src="Power cost")
    x, y = link(g, tid, src="Capex intensity ratio"), link(g, tid, src="Other thing")
    with g.eng.begin() as c:
        c.execute(update(E).where(E.c.edge_id == old.edge_id).values(created_at=utcnow() - timedelta(days=80)))
        c.execute(update(N).where(N.c.key.in_(("hash rate",))).values(created_at=utcnow() - timedelta(days=80)))
        # same words in another order, as if added before the check existed
        c.execute(update(N).where(N.c.key == "other thing").values(name="Intensity ratio capex", key="intensity ratio capex"))
        c.execute(update(A).where(A.c.alias == "other thing").values(alias="intensity ratio capex"))
    backbone = g.overview()["backbone_links"]
    rep = UP.prune(store)
    assert [r["why"] for r in rep["archived_links"]] == ["not tested within 75 days"]
    assert rep["archived_nodes"] == ["driver Hash rate"] and len(rep["merged"]) == 1
    assert edge(g, new.edge_id)["status"] == "proposed" and g.overview()["backbone_links"] == backbone
    assert UP.last_report(store)["summary"] == rep["summary"]
    assert link(g, tid, src="hash rates").text.startswith("stays archived")    # until a result supports it


def test_step_seeds_then_waits_a_week(store, mdb, monkeypatch):
    calls = []
    real = SEED.seed
    monkeypatch.setattr(SEED, "seed", lambda s, c: calls.append(1) or real(s, c, online=False))
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    con = db.connect_readonly(mdb)
    said = []
    try:
        UP.step(store, con, utcnow(), said.append)
        UP.step(store, con, utcnow(), said.append)
        assert len(calls) == 1 and len(said) == 2 and "companies" in said[0] and "pruning" in said[1]
        UP.step(store, con, utcnow() + timedelta(days=8), said.append)
        assert len(calls) == 2
    finally:
        con.close()


def test_decay_is_towards_even():
    t = utcnow()
    assert decayed(0.9, t, t) == 0.9 and math.isclose(decayed(0.9, t - timedelta(days=90), t), 0.7)
    assert math.isclose(decayed(0.1, t - timedelta(days=90), t), 0.3) and decayed(0.8, None, t) == 0.8


# ---------------------------------------------------------------- a whole research round

def test_round_declares_tests_and_promotes_links(store, market_db):  # noqa: F811
    class Fake(FakeModel):
        def plan(self):
            p = super().plan()
            ln = dict(src_type="driver", src="Results surprises", rel="drives", dst_type="company", dst="NSE:ALPHA",
                      direction="same", strength="medium", if_true="supports", if_false="contradicts")
            p["hypotheses"][0]["links"] = [ln]
            p["hypotheses"][1]["links"] = [{**ln, "src": "Low volatility", "dst": "NSE:BETA"}, {**ln, "dst": "NSE:NOPE"}]
            p["hypotheses"][2]["links"] = [{**ln, "src": "Promoter selling", "dst": "NSE:BETA", "direction": "opposite"}]
            return p

        def worker(self, messages):
            if isinstance(messages[-1]["content"], str) and "Your hypothesis H3" in messages[0]["content"]:
                self.log.append("graph")
                return resp([text("x"), tool_use(1, "graph_lookup", {"name": "NSE:BETA"}), tool_use(
                    2, "propose_link", {**self.plan()["hypotheses"][0]["links"][0], "src": "Rural demand", "why": "seen"}),
                    tool_use(30, "sql", {"query": "SELECT count(*) AS n FROM corporate_actions"})], stop="tool_use")
            last = messages[-1]["content"]
            for r in last if isinstance(last, list) else []:
                if r.get("name") in ("graph_lookup", "propose_link"):
                    assert not r["is_error"], r
                    messages = [*messages[:-1], {"role": "user", "content": messages[-1]["content"][2:]}]
            return super().worker(messages)

    con = db.connect_readonly(market_db)
    try:
        SEED.seed(store, con, online=False)
    finally:
        con.close()
    from test_engine import make_topic
    t = make_topic(store, market_db)
    fake = Fake(build_market())
    fake.narrow_links = ["H2"]                                                # the reviewer overrules the plan here
    _, r = run(store, market_db, fake, t)
    assert "graph" in fake.log
    links = {x["text"].split(" [")[0]: x["text"] for x in Graph(store).research_links()}
    assert "tested" in links["driver Results surprises drives company Alpha Industries Ltd (NSE:ALPHA)"], links
    assert "proposed" in links["driver Low volatility drives company Beta Textiles Ltd (NSE:BETA)"]        # its narrow claim failed
    assert "proposed" in links["driver Promoter selling drives company Beta Textiles Ltd (NSE:BETA)"]      # blocked: no evidence
    assert "proposed" in links["driver Rural demand drives company Alpha Industries Ltd (NSE:ALPHA)"]
    assert len(links) == 4
    with store.eng.connect() as c:
        one = {r.edge_id for r in c.execute(select(S.kg_one_sided))}
        ends = {r.edge_id: r.name for r in c.execute(select(E.c.edge_id, N.c.name).join(N, N.c.node_id == E.c.src))}
    assert [ends[i] for i in one] == ["Low volatility"]
    assert any("NOPE" in e["detail"] for e in store.activity(t) if e["action"] == "graph_refused")
    assert not any(e["action"] == "graph_error" for e in store.activity(t))
    assert KG.topic_slice(store, store.get_topic(t))["links"]


def test_empty_graph_does_not_disturb_planning(store, tid):
    assert KG.topic_slice(store, store.get_topic(tid)) == {}


# ---------------------------------------------------------------- dashboard

def test_health_graph_page(store, mdb, tid):
    c = TestClient(create_app(store, "pw", market_db=mdb), follow_redirects=False)
    c.auth = ("admin", "pw")
    assert "graph is empty" in c.get("/health/graph").text
    do_seed(store, mdb)
    g = Graph(store)
    link(g, tid, src="AI compute demand growth <b>")
    link(g, tid, src="AI compute demand growth outlook")
    UP.prune(store)
    page = c.get("/health/graph?q=US:IREN").text
    for want in ("Pruning report", "Possible duplicates", "0 links and 0 ideas archived", "IREN Limited", "&lt;b&gt;"):
        assert want in page, want
    assert "growth <b>" not in page
    _, a, b = g.duplicates()[0]
    form = {"a": a["node_id"], "b": b["node_id"]}
    assert c.post("/health/graph/apart", data=form).status_code == 303 and g.duplicates() == []
    assert c.post("/health/graph/merge", data=form).status_code == 303
    assert g.node(a["node_id"])["merged_into"] == b["node_id"]
    assert "already+merged" in c.post("/health/graph/merge", data=form).headers["location"]
    assert c.post("/health/graph/merge", data={"a": "x", "b": "1"}).status_code == 404
    assert "error" not in c.get("/health/graph?q=nothing%20here").text.lower().split("<main")[0]
