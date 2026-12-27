"""News APIs: World News API and Benzinga clients, the workers' news_search, caps, cache, sweep."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import httpx
import pytest

from research_agent.engine.toolbox import Toolbox
from research_agent.health import apis
from research_agent.news import access as A
from research_agent.news import providers as P
from research_agent.news import store as N
from research_agent.news import sweep
from research_agent.state.store import Store, make_engine, utcnow
from research_agent.tools.common import ToolError

NOW = utcnow()


def wn_item(i, title, when=None, sentiment=0.4):
    return {"id": i, "title": title, "text": "Body " * 300, "summary": f"Summary of {title}",
            "url": f"https://www.business-standard.com/a{i}", "publish_date": f"{(when or NOW):%Y-%m-%d %H:%M:%S}",
            "authors": ["A Writer"], "sentiment": sentiment}


def bz_item(i, title, when=None):
    when = (when or NOW) - timedelta(hours=4)      # Benzinga sends US Eastern (-0400)
    return {"id": 1000 + i, "author": "Benzinga Newsdesk", "created": f"{when:%a, %d %b %Y %H:%M:%S} -0400",
            "title": title, "teaser": "<p>First line &amp; more</p>", "body": "<p>Full <b>text</b></p>",
            "url": f"https://www.benzinga.com/n{i}", "stocks": [{"name": "MSFT"}], "channels": [{"name": "News"}]}


def al_item(i, title):
    return {"id": 5000 + i, "headline": title, "author": "Benzinga Insights", "summary": "Short",
            "content": "<p>Full article</p>", "url": f"https://www.benzinga.com/a{i}", "symbols": ["ODFL"],
            "source": "benzinga", "created_at": f"{NOW:%Y-%m-%dT%H:%M:%S}Z"}


class Fake:
    """Both APIs, counting requests."""

    def __init__(self):
        self.wn, self.bz, self.al, self.points_left = [], [], [], 450.0
        self.wn_items = [wn_item(1, "HDFC Bank posts record profit"), wn_item(2, "HDFC Bank shares rise")]
        self.bz_items = [bz_item(1, "Microsoft wins cloud deal")]

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.url.host == "api.worldnewsapi.com":
            assert req.headers["x-api-key"] == "wn-key"
            self.wn.append(dict(req.url.params))
            n = len(self.wn_items)
            self.points_left -= 1 + 0.01 * n
            return httpx.Response(200, json={"offset": 0, "number": n, "available": 57, "news": self.wn_items},
                                  headers={"X-API-Quota-Request": f"{1 + 0.01 * n}",
                                           "X-API-Quota-Left": f"{self.points_left}"})
        if req.url.host == "data.alpaca.markets":
            assert req.headers["APCA-API-KEY-ID"] == "al-key" and req.url.path == "/v1beta1/news"
            self.al.append(dict(req.url.params))
            if "page_token" in req.url.params:
                return httpx.Response(200, json={"news": [al_item(3, "Old Dominion beats estimates")],
                                                 "next_page_token": None})
            return httpx.Response(200, json={"news": [al_item(1, "Old Dominion cuts guidance"),
                                                      al_item(2, "Old Dominion shares slide")], "next_page_token": "p2"})
        assert req.url.host == "api.benzinga.com" and req.url.params["token"] == "bz-key"
        self.bz.append(dict(req.url.params))
        return httpx.Response(200, json=self.bz_items if req.url.params["page"] == "0" else [])


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    real = apis.client
    monkeypatch.setattr(P.apis, "client", lambda svc, inner=None, **kw: real(svc, httpx.MockTransport(f), **kw))
    monkeypatch.setenv("WORLD_NEWS_API_KEY", "wn-key")
    monkeypatch.setenv("BENZINGA_API_KEY", "bz-key")
    return f


@pytest.fixture
def store(tmp_path):
    s = Store(make_engine(tmp_path / "state.sqlite"))
    yield s
    apis.flush()
    apis.bind(None)


def topic(**cfg):
    return {"topic_id": None, "config": {"news_searches_per_round": 10, **cfg},
            "stocks": [{"exchange": "NSE", "symbol": "HDFCBANK", "name": "HDFC Bank Limited"},
                       {"exchange": "US", "symbol": "MSFT", "name": "Microsoft Corporation Common Stock"}]}


def allow_storing(store, on=True):
    gs = store.get_settings()
    gs.news_store_worldnews = on
    store.save_settings(gs)


def test_company_query_drops_legal_words():
    assert P.company_query("Old Dominion Freight Line, Inc. Common Stock", "ODFL") == "Old Dominion Freight"
    assert P.company_query("HDFC Bank Limited", "HDFCBANK") == "HDFC Bank"
    assert P.company_query("Dixon Technologies (India) Limited", "DIXON") == "Dixon Technologies"
    assert P.company_query("", "IREN") == "IREN"


def test_clients_parse_both_apis(store, fake):
    page = P.worldnews_search("HDFC Bank", start=NOW - timedelta(days=2), end=NOW, country="in")
    assert page.available == 57 and page.points == pytest.approx(1.02) and page.points_left == pytest.approx(448.98)
    a = page.articles[0]
    assert a["domain"] == "business-standard.com" and a["sentiment"] == 0.4 and len(a["body"]) <= P.BODY_CHARS
    sent = fake.wn[0]
    assert sent["text-match-indexes"] == "title" and sent["source-country"] == "in" and sent["sort"] == "publish-time"
    bz = P.benzinga_news(["msft"], start=NOW.date(), end=NOW.date())
    b = bz.articles[0]
    assert b["tickers"] == ["MSFT"] and b["body"] == "Full text" and b["summary"] == "First line & more"
    assert abs((b["published_at"] - NOW).total_seconds()) < 2        # -0400 converted to UTC
    assert fake.bz[0]["tickers"] == "MSFT" and fake.bz[0]["displayOutput"] == "full"


def test_search_us_stock_uses_both_saves_and_caches(store, fake):
    allow_storing(store)            # with World News API's written permission
    news = A.NewsAccess.for_round(store, topic(), None)
    out = news.search({"symbol": "msft", "exchange": "US"}, caller="worker H1")
    assert out["search_text"] == "Microsoft" and out["found"] == {"benzinga": 1, "worldnews": 57}
    assert len(fake.bz) == 1 and len(fake.wn) == 1 and fake.wn[0]["source-country"] == "us"
    assert out["articles_found"] == 3 and out["avg_sentiment"] == 0.4 and out["sources"]
    again = news.search({"symbol": "MSFT", "exchange": "US"}, caller="worker H2")
    assert len(fake.wn) == 1 and len(fake.bz) == 1                     # served from the saved request
    assert again["articles_found"] == 3
    assert N.points_since(store.eng, NOW.replace(hour=0, minute=0, second=0, microsecond=0)) == pytest.approx(1.02)
    apis.flush()
    assert apis.usage("worldnews", apis.day_key()) == 1 and apis.usage("benzinga", apis.day_key()) == 1


def test_theme_query_searches_title_and_content(store, fake):
    news = A.NewsAccess.for_round(store, topic(), None)
    out = news.search({"query": "RBI repo rate", "exchange": "NSE"})
    assert out["stock"] is None and "text-match-indexes" not in fake.wn[0] and not fake.bz
    with pytest.raises(ToolError):
        news.search({"query": "x"})
    with pytest.raises(ToolError):
        news.search({"symbol": "HDFCBANK"})                            # no exchange


def test_daily_points_cap_and_providers_floor(store, fake):
    news = A.NewsAccess.for_round(store, topic(), None)
    news.daily_points = 1.0
    out = news.search({"symbol": "HDFCBANK", "exchange": "NSE"})
    assert not fake.wn and any("allowance" in n for n in out["notes"])
    news.daily_points = 400
    fake.points_left = 12
    news.search({"symbol": "HDFCBANK", "exchange": "NSE", "start": str((NOW - timedelta(days=3)).date())})
    out = news.search({"symbol": "HDFCBANK", "exchange": "NSE", "company": "HDFC"})
    assert len(fake.wn) == 1 and any("points left" in n for n in out["notes"])


def test_round_budget(store, fake):
    news = A.NewsAccess.for_round(store, topic(news_searches_per_round=1), None)
    news.search({"query": "steel tariffs"})
    news.search({"query": "copper tariffs"})
    out = news.search({"query": "aluminium tariffs"})
    assert len(fake.wn) == 2 and any("used up" in n for n in out["notes"])


def test_switched_off_service_is_skipped(store, fake):
    apis.configure(store.eng, "worldnews", enabled=False)
    out = A.NewsAccess.for_round(store, topic(), None).search({"symbol": "HDFCBANK", "exchange": "NSE"})
    assert not fake.wn and any("switched off" in n for n in out["notes"])
    apis.configure(store.eng, "worldnews", enabled=True)


def test_back_dated_run_reads_saved_articles_only(store, fake):
    old = NOW - timedelta(days=40)
    N.save(store.eng, [P._worldnews(wn_item(9, "HDFC Bank old news", when=old)),
                       P._worldnews(wn_item(10, "HDFC Bank later news", when=NOW))], ("NSE", "HDFCBANK"))
    news = A.NewsAccess.for_round(store, topic(), None, as_of=NOW - timedelta(days=30))
    out = news.search({"symbol": "HDFCBANK", "exchange": "NSE"})
    assert not fake.wn and [a["title"] for a in out["articles"]] == ["HDFC Bank old news"]
    with pytest.raises(ToolError):
        news.search({"query": "RBI policy"})


def test_no_keys_no_tool(store, monkeypatch):
    monkeypatch.delenv("WORLD_NEWS_API_KEY", raising=False)
    monkeypatch.delenv("BENZINGA_API_KEY", raising=False)
    news = A.NewsAccess.for_round(store, topic(), None)
    assert not news.enabled
    tb = Toolbox(None, store, 1, 1)
    tb.news = news
    assert "news_search" not in {t["name"] for t in tb.tools()}


def test_toolbox_stores_news_as_unverified_evidence(store, fake):
    from research_agent.state.store import StockRef

    tid = store.create_topic(title="Banks", question="Q?", markets=["NSE"],
                             stocks=[StockRef("NSE", "HDFCBANK", None, "HDFC Bank Limited")], start=True)
    t = store.get_topic(tid)
    did = store.request_drop(tid)
    tb = Toolbox(None, store, tid, did)
    tb.news = A.NewsAccess.for_round(store, t, did)
    assert "news_search" in {x["name"] for x in tb.tools()}
    text, eid, err = tb.call("news_search", {"symbol": "HDFCBANK", "exchange": "NSE"}, caller="worker H1")
    assert not err and eid
    ev = store.evidence(tid, ids=[eid])[0]
    assert ev["source_type"] == "web" and json.loads(ev["content"])["sources"]


def test_sweep_first_30_days_then_daily(store, fake):
    from research_agent.state.store import StockRef

    allow_storing(store)

    store.create_topic(title="Mixed", question="Q?", markets=["NSE", "US"], start=True,
                       stocks=[StockRef("NSE", "HDFCBANK", None, "HDFC Bank Limited"),
                               StockRef("US", "MSFT", None, "Microsoft Corp")])
    lines = []
    rep = sweep.step(store, NOW, lines.append)
    assert rep["stocks"] == 2 and len(fake.wn) == 2 and len(fake.bz) == 1 and lines
    first = datetime.strptime(fake.wn[0]["earliest-publish-date"], "%Y-%m-%d %H:%M:%S")
    assert (NOW - first).days == sweep.FIRST_DAYS
    assert sweep.step(store, NOW + timedelta(hours=2), lines.append)["stocks"] == 0      # done today
    rep = sweep.step(store, NOW + timedelta(hours=21), lines.append)
    assert rep["stocks"] == 2 and len(fake.wn) == 4
    later = datetime.strptime(fake.wn[2]["earliest-publish-date"], "%Y-%m-%d %H:%M:%S")
    assert later > NOW - timedelta(hours=3)
    assert len(N.for_stock(store.eng, "NSE", "HDFCBANK", NOW - timedelta(days=1), NOW + timedelta(days=1))) == 2


def test_sweep_respects_its_allowance(store, fake):
    from research_agent.state.store import StockRef

    store.create_topic(title="Banks", question="Q?", markets=["NSE"], start=True,
                       stocks=[StockRef("NSE", "HDFCBANK", None, "HDFC Bank"), StockRef("NSE", "ICICIBANK", None, "ICICI Bank")])
    gs = store.get_settings()
    gs.news_sweep_points, gs.news_store_worldnews = 1.6, True
    store.save_settings(gs)
    rep = sweep.step(store, NOW, lambda s: None)
    assert len(fake.wn) == 1 and rep["skipped"]


def test_world_news_not_stored_by_default(store, fake):
    """Their terms: no storing and no caching without written permission."""
    from research_agent.state.store import StockRef

    assert store.get_settings().news_store_worldnews is False
    store.create_topic(title="Mixed", question="Q?", markets=["NSE", "US"], start=True,
                       stocks=[StockRef("NSE", "HDFCBANK", None, "HDFC Bank"), StockRef("US", "MSFT", None, "Microsoft")])
    rep = sweep.step(store, NOW, lambda s: None)
    assert not fake.wn and len(fake.bz) == 1 and rep["stocks"] == 1            # Benzinga only, US only
    news = A.NewsAccess.for_round(store, topic(), None)
    out = news.search({"symbol": "HDFCBANK", "exchange": "NSE"})
    assert out["articles_found"] == 2 and out["found"]["worldnews"] == 57
    news.search({"symbol": "HDFCBANK", "exchange": "NSE"})
    assert len(fake.wn) == 2                                                   # no cache: asked again
    from sqlalchemy import select

    from research_agent.state import schema as S
    with store.eng.connect() as c:
        assert c.execute(select(S.news_articles.c.provider)).scalars().all() == ["benzinga"]
        assert all(r.article_ids is None for r in c.execute(select(S.news_log)).all() if r.provider == "worldnews")


def test_round_end_strips_world_news_text(store, fake):
    from research_agent.state.store import StockRef

    tid = store.create_topic(title="Banks", question="Q?", markets=["NSE", "US"], start=True,
                             stocks=[StockRef("NSE", "HDFCBANK", None, "HDFC Bank"), StockRef("US", "MSFT", None, "Microsoft")])
    did = store.request_drop(tid)
    tb = Toolbox(None, store, tid, did)
    tb.news = A.NewsAccess.for_round(store, store.get_topic(tid), did)
    _, e1, _ = tb.call("news_search", {"symbol": "HDFCBANK", "exchange": "NSE"}, caller="worker H1")
    _, e2, _ = tb.call("news_search", {"symbol": "MSFT", "exchange": "US"}, caller="worker H1")
    assert "record profit" in store.evidence(tid, ids=[e1])[0]["content"]      # usable during the round
    assert A.strip_world_news(store, drop_id=did) == 2
    o1 = json.loads(store.evidence(tid, ids=[e1])[0]["content"])
    assert A.STRIPPED in o1["note"] and "record profit" not in json.dumps(o1) and "avg_sentiment" not in o1
    assert all(set(a) <= {"published_utc", "provider", "source", "url"} for a in o1["articles"]) and o1["sources"]
    o2 = json.loads(store.evidence(tid, ids=[e2])[0]["content"])
    assert any(a.get("title") == "Microsoft wins cloud deal" for a in o2["articles"])   # Benzinga's stay
    assert A.strip_world_news(store, drop_id=did) == 0                         # once


def test_purge_command_deletes_saved_world_news(store, fake, tmp_path, monkeypatch):
    from research_agent import cli

    N.save(store.eng, [P._worldnews(wn_item(5, "HDFC Bank old"))], ("NSE", "HDFCBANK"))
    N.save(store.eng, [P._benzinga(bz_item(5, "Microsoft old"))], ("US", "MSFT"))
    path = store.eng.url.database
    assert cli.main(["--db", str(tmp_path / "none.duckdb"), "news", "purge-worldnews", "--state-db", path]) == 0
    from sqlalchemy import select

    from research_agent.state import schema as S
    with store.eng.connect() as c:
        assert c.execute(select(S.news_articles.c.provider)).scalars().all() == ["benzinga"]


def test_alpaca_replaces_the_benzinga_sandbox_for_us(store, fake, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "al-key")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "al-secret")
    from research_agent.adapters import alpaca

    real = alpaca.apis.client
    monkeypatch.setattr(alpaca.apis, "client", lambda svc, inner=None, **kw: real(svc, httpx.MockTransport(fake), **kw))
    monkeypatch.setattr(alpaca.time, "sleep", lambda s: None)
    assert P.us_provider() == P.ALPACA
    t = topic()
    t["stocks"].append({"exchange": "US", "symbol": "ODFL", "name": "Old Dominion Freight Line Inc"})
    out = A.NewsAccess.for_round(store, t, None).search({"symbol": "ODFL", "exchange": "US"})
    assert not fake.bz and len(fake.al) == 2 and fake.al[0]["include_content"] == "true"
    assert out["found"]["alpaca"] == 3 and {a["provider"] for a in out["articles"]} >= {"alpaca"}
    saved = N.for_stock(store.eng, "US", "ODFL", NOW - timedelta(days=1), NOW + timedelta(days=1))
    assert {a["body"] for a in saved} == {"Full article"}
    apis.flush()
    assert apis.usage("alpaca", apis.day_key()) == 2
