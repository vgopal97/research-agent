"""Upstox and Alpaca: daily US loads, vendor hand-over, live prices, the NSE history check."""

import json
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from research_agent import db
from research_agent.adapters import alpaca, upstox
from research_agent.engine.toolbox import Toolbox
from research_agent.health import apis
from research_agent.market import checks, corporate_actions as ca, ingest, live
from research_agent.scheduler import due_loads
from research_agent.state.store import Store, make_engine
from research_agent.tools import price_stats
from research_agent.tools.common import ToolError

from synth import FakeClient, build_market
from synth_us import FakeMassive, build_us

NOW = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
KEYS = {"key": "ak-id", "secret": "ak-secret"}


@pytest.fixture(scope="module")
def us():
    return build_us()


class AlpacaServer:
    """Alpaca's response shapes over the synthetic market, small pages, renames resolved by asof."""

    def __init__(self, m, page=700):
        self.m, self.page, self.requests = m, page, []

    def _company(self, ticker, asof):
        i = max((k for k, d in enumerate(self.m.days) if d <= asof), default=0)
        for key in self.m.px:
            lo, hi = self.m.live.get(key, (0, len(self.m.days) - 1))
            if key.split("_")[0] == ticker and lo <= i <= hi:
                return key
        return None

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        assert req.headers["APCA-API-KEY-ID"] == "ak-id" and req.headers["APCA-API-SECRET-KEY"] == "ak-secret"
        p = req.url.params
        if req.url.path == "/v1/corporate-actions":
            fs = [{"symbol": s["ticker"], "old_rate": s["split_from"], "new_rate": s["split_to"],
                   "ex_date": s["execution_date"], "process_date": s["execution_date"]} for s in self.m.splits]
            cd = [{"symbol": d["ticker"], "rate": d["cash_amount"], "special": False, "foreign": False,
                   "ex_date": d["ex_dividend_date"], "record_date": d["record_date"]} for d in self.m.dividends]
            inside = [r for r in fs + cd if p["start"] <= r["ex_date"] <= p["end"]]
            return httpx.Response(200, json={"corporate_actions": {
                "forward_splits": [r for r in inside if "new_rate" in r],
                "cash_dividends": [r for r in inside if "rate" in r]}, "next_page_token": None})
        assert req.url.path == "/v2/stocks/bars" and p["adjustment"] == "raw" and p["feed"] == "sip"
        symbols = p["symbols"].split(",")
        if "CRSH" in symbols and getattr(self, "reject", None) == "CRSH":
            return httpx.Response(400, json={"message": "invalid symbol: CRSH"})
        asof = date.fromisoformat(p["asof"]) if "asof" in p else self.m.days[-1]
        rows = []
        for s in sorted(symbols):
            key = self._company(s, asof)
            if key is None:
                continue
            lo, hi = (0, len(self.m.days) - 1) if key in ("FBX", "MTA") else self.m.live.get(
                key, (0, len(self.m.days) - 1))       # a rename returns the company's whole history
            for i in range(lo, hi + 1):
                d = self.m.days[i]
                if p["start"] <= d.isoformat() and f"{d}T05:00:00Z" <= p["end"]:
                    c = round(float(self.m.px[key][i]), 4)
                    rows.append((s, {"t": f"{d}T05:00:00Z", "o": c, "h": round(c * 1.01, 4), "l": round(c * .99, 4),
                                     "c": c, "v": 1_000_100, "vw": c, "n": 5001}))
        at = int(p.get("page_token", 0))
        bars = {}
        for s, b in rows[at:at + self.page]:
            bars.setdefault(s, []).append(b)
        nxt = at + self.page
        return httpx.Response(200, json={"bars": bars, "next_page_token": str(nxt) if nxt < len(rows) else None})


def a_client(handler):
    return alpaca.AlpacaClient(**KEYS, inner=httpx.MockTransport(handler), sleep=lambda s: None)


def rows(con, sql, *p):
    return con.execute(sql, list(p)).fetchall()


def test_alpaca_load_matches_massive(tmp_path, us):
    """Same market through both vendors: same securities, days, symbols, closes and factors."""
    out = {}
    server = AlpacaServer(us, page=37)
    for name in ("alpaca", "massive"):
        con = db.connect(tmp_path / f"{name}.duckdb")
        ingest.ingest_us_reference(con, client=FakeMassive(us))
        if name == "alpaca":
            res = ingest.ingest_us_equities_alpaca(con, us.days[0], us.days[-1], a_client(server), now=NOW)
            assert "260 trading days" in res.summary()
        else:
            ingest.ingest_us_equities(con, us.days[0], us.days[-1], client=FakeMassive(us))
        out[name] = (
            rows(con, """SELECT i.value, p.trade_date, p.close FROM prices_latest p JOIN security_ids i
                         ON i.security_id = p.security_id AND i.id_type IN ('FIGI', 'TICKER') ORDER BY 1, 2"""),
            rows(con, """SELECT value, first_seen, last_seen FROM security_ids WHERE id_type = 'US' ORDER BY 1, 2"""),
            rows(con, "SELECT ex_date, factor FROM price_adjustments_latest"),
            rows(con, "SELECT ex_date, action_type, factor, amount FROM corporate_actions ORDER BY 1"),
            [r for r in checks.run_checks(con, "US") if not r["ok"] and "40%" not in r["check"]])
        con.close()
    assert out["alpaca"] == out["massive"]
    assert out["alpaca"][2] == [(us.days[180], pytest.approx(0.1))] and out["alpaca"][4] == []
    assert any("page_token" in r.url.params for r in server.requests)
    con = db.connect_readonly(tmp_path / "alpaca.duckdb")
    assert price_stats(con, "MTA", us.days[100], us.days[140], exchange="US")["window"]["trading_days"] == 41


def test_vendors_dont_rewrite_each_other_or_double_a_split(tmp_path, us):
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities(con, us.days[150], us.days[185], client=FakeMassive(us))
    n = rows(con, "SELECT count(*) FROM prices_daily")[0][0]
    server = AlpacaServer(us)
    res = ingest.ingest_us_equities_alpaca(con, us.days[150], us.days[185], a_client(server), now=NOW)
    assert (res.rows_new, res.rows_changed) == (0, 0) and rows(con, "SELECT count(*) FROM prices_daily")[0][0] == n
    ingest.ingest_us_equities_alpaca(con, us.days[186], us.days[190], a_client(server), now=NOW)
    again = ingest.ingest_us_equities(con, us.days[170], us.days[190], client=FakeMassive(us))
    assert (again.rows_new, again.rows_changed) == (0, 0) and "21 trading days" in again.summary()
    assert rows(con, "SELECT count(*) FROM corporate_actions WHERE factor IS NOT NULL")[0][0] == 1
    assert rows(con, "SELECT factor FROM price_adjustments_latest") == [(pytest.approx(0.1),)]


def test_only_finished_days_load(tmp_path, us):
    assert alpaca.last_complete_day(datetime(2025, 6, 3, 23, tzinfo=timezone.utc)) == date(2025, 6, 2)   # 19:00 there
    assert alpaca.last_complete_day(datetime(2025, 6, 4, 0, 30, tzinfo=timezone.utc)) == date(2025, 6, 3)
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities_alpaca(con, date(2025, 6, 2), date(2025, 6, 3), a_client(AlpacaServer(us)),
                                     now=datetime(2025, 6, 3, 18, tzinfo=timezone.utc))
    assert rows(con, "SELECT DISTINCT trade_date FROM prices_daily") == [(date(2025, 6, 2),)]


def test_unknown_ticker_is_skipped_and_other_refusals_raise(us):
    server = AlpacaServer(us)
    server.reject = "CRSH"
    got = a_client(server).daily_bars(["CRSH", "NVDA"], us.days[0], us.days[3], now=NOW)
    assert list(got) == ["NVDA"] and len(got["NVDA"]) == 4
    c = a_client(lambda r: httpx.Response(403, json={"message": "subscription does not permit querying recent SIP data"}))
    with pytest.raises(RuntimeError, match="subscription does not permit"):
        c.daily_bars(["NVDA"], us.days[0], us.days[3], now=NOW)


def test_stays_15_minutes_behind(us):
    server = AlpacaServer(us)
    a_client(server).daily_bars(["NVDA"], date(2025, 6, 2), date(2025, 6, 3),
                                now=datetime(2025, 6, 3, 18, 0, tzinfo=timezone.utc))
    assert server.requests[0].url.params["end"] == "2025-06-03T17:44:00Z"


def test_corporate_action_kinds():
    df = alpaca.parse_corporate_actions({
        "reverse_splits": [{"symbol": "A", "old_rate": 10, "new_rate": 1, "ex_date": "2025-01-02"}],
        "stock_dividends": [{"symbol": "B", "rate": 0.25, "ex_date": "2025-01-02"}],
        "spin_offs": [{"source_symbol": "C", "new_symbol": "D", "ex_date": "2025-01-02"}]})
    assert [(r.symbol, r.action_type) for r in df.itertuples()] == [("A", "CONSOLIDATION"), ("B", "BONUS"), ("C", "DEMERGER")]
    assert df["factor"][0] == 10 and df["factor"][1] == pytest.approx(0.8)


# ---------------------------------------------------------------- choosing the vendor

@pytest.fixture
def store(tmp_path):
    yield Store(make_engine(tmp_path / "state.sqlite"))
    apis.bind(None)


def test_massive_takes_over(store, monkeypatch):
    calls = []

    def fail(con, s, e):
        calls.append("alpaca")
        raise RuntimeError("Alpaca is down")

    monkeypatch.setattr(ingest, "ingest_us_equities_alpaca", fail)
    monkeypatch.setattr(ingest, "ingest_us_equities",
                        lambda con, s, e: calls.append("massive") or ingest.loader.LoadResult("x", "massive_daily"))
    d = date(2025, 6, 2)
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no US price source"):
        ingest.ingest_us_prices(None, d, d)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    with pytest.raises(RuntimeError, match="Alpaca is down"):
        ingest.ingest_us_prices(None, d, d)
    monkeypatch.setenv("MASSIVE_API_KEY", "m")
    calls.clear()
    assert "Alpaca is down" in ingest.ingest_us_prices(None, d, d).summary() and calls == ["alpaca", "massive"]
    apis.configure(store.eng, "alpaca", enabled=False)
    calls.clear()
    ingest.ingest_us_prices(None, d, d)
    assert calls == ["massive"]


def test_scheduler_waits_for_final_alpaca_bars(store, tmp_path, us, monkeypatch):
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities(con, date(2025, 6, 2), date(2025, 6, 2), client=FakeMassive(us))
    seven_pm = datetime(2025, 6, 3, 23, 0)          # 19:00 New York, naive UTC
    monkeypatch.setenv("MASSIVE_API_KEY", "m")
    assert [x[0] for x in due_loads(store, con, seven_pm)] == ["US"]
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    assert due_loads(store, con, seven_pm) == []
    assert due_loads(store, con, seven_pm + timedelta(minutes=90)) == [("US", date(2025, 6, 3), date(2025, 6, 3))]


# ---------------------------------------------------------------- Upstox and live prices

@pytest.fixture(scope="module")
def nse(tmp_path_factory):
    mkt = build_market()
    path = tmp_path_factory.mktemp("nse") / "m.duckdb"
    con = db.connect(path)
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[60], FakeClient(mkt))
    sym, isin = con.execute("""SELECT n.value, i.value FROM security_ids n JOIN security_ids i
        ON i.security_id = n.security_id AND i.id_type = 'ISIN' WHERE n.id_type = 'NSE'
        AND (SELECT count(*) FROM prices_daily p WHERE p.security_id = n.security_id) = 61
        ORDER BY 1 LIMIT 1""").fetchall()[0]
    con.close()
    return path, mkt, sym, isin


def u_client(handler):
    return upstox.UpstoxClient(token="up-token", inner=httpx.MockTransport(handler), sleep=lambda s: None)


def test_live_price_nse(nse):
    path, _, sym, isin = nse

    def handler(req):
        assert req.headers["Authorization"] == "Bearer up-token" and req.url.path == "/v3/market-quote/ohlc"
        assert req.url.params["instrument_key"] == f"NSE_EQ|{isin}" and req.url.params["interval"] == "1d"
        return httpx.Response(200, json={"status": "success", "data": {f"NSE_EQ:{sym}": {
            "last_price": 102.0, "instrument_token": f"NSE_EQ|{isin}",
            "live_ohlc": {"open": 101, "high": 103, "low": 100, "close": 102, "volume": 5, "ts": 1766979000000},
            "prev_ohlc": {"open": 99, "high": 101, "low": 98, "close": 100, "volume": 9, "ts": 1766719800000}}}})

    out = live.live_price(db.connect_readonly(path), [sym.lower(), "NOPE"], "NSE", u_client(handler))
    [p] = out["prices"]
    assert (p["price"], p["change_from_prev_close"], p["session_date"]) == (102.0, 0.02, "2025-12-29")
    assert out["not_found"] == ["NOPE"] and out["currency"] == "INR"


def test_live_price_us(tmp_path, us):
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities(con, us.days[0], us.days[1], client=FakeMassive(us))

    def handler(req):
        assert req.url.path == "/v2/stocks/snapshots" and req.url.params["feed"] == "iex"
        return httpx.Response(200, json={"NVDA": {"latestTrade": {"p": 110.0, "t": "2025-06-03T15:00:00.1Z"},
                                                  "dailyBar": {"o": 1, "h": 2, "l": 1, "v": 3, "t": "2025-06-03T04:00:00Z"},
                                                  "prevDailyBar": {"c": 100.0}}})

    out = live.live_price(con, ["NVDA", "SPY"], "US", a_client(handler))
    assert out["prices"][0]["change_from_prev_close"] == 0.1
    assert out["prices"][0]["price_time"] == "2025-06-03 11:00 EDT" and out["not_found"] == ["SPY"]


def test_previous_close_before_the_open_and_when_upstox_leaves_it_out(tmp_path, us, nse):
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities(con, us.days[0], us.days[1], client=FakeMassive(us))
    snap = {"NVDA": {"latestTrade": {"p": 110.0, "t": "2025-06-04T12:42:00Z"},              # 08:42 New York
                     "dailyBar": {"o": 1, "h": 2, "l": 1, "c": 88.0, "v": 3, "t": "2025-06-03T04:00:00Z"},
                     "prevDailyBar": {"c": 100.0, "t": "2025-06-02T04:00:00Z"}}}
    [p] = live.live_price(con, ["NVDA"], "US", a_client(lambda r: httpx.Response(200, json=snap)))["prices"]
    assert (p["change_from_prev_close"], p["prev_close_date"], p["session_date"]) == (0.25, "2025-06-03", "2025-06-03")

    path, mkt, sym, isin = nse
    con = db.connect_readonly(path)
    want = con.execute("""SELECT p.close FROM prices_latest p JOIN security_ids i USING (security_id)
                          WHERE i.id_type = 'NSE' AND i.value = ? AND p.trade_date = ?""", [sym, mkt.days[59]]).fetchall()[0][0]

    def quote(day):
        ts = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
        return u_client(lambda r: httpx.Response(200, json={"data": {"x": {
            "last_price": want * 1.1, "instrument_token": f"NSE_EQ|{isin}", "live_ohlc": {"open": 1, "ts": ts},
            "prev_ohlc": None}}}))

    [p] = live.live_price(con, [sym], "NSE", quote(mkt.days[60]))["prices"]
    assert p["change_from_prev_close"] == 0.1 and p["prev_close_date"] == str(mkt.days[59])
    [p] = live.live_price(con, [sym], "NSE", quote(mkt.days[60] + timedelta(days=30)))["prices"]
    assert p["change_from_prev_close"] is None                    # our history is too old to be "yesterday"


def test_worker_tool_needs_a_key_and_a_live_run(nse, store, monkeypatch):
    con = db.connect_readonly(nse[0])
    names = lambda tb: {t["name"] for t in tb.tools()}  # noqa: E731
    assert "live_price" not in names(Toolbox(con, store, 1, 1))
    with pytest.raises(ToolError, match="no key"):
        live.live_price(con, [nse[2]], "NSE")
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "up-token")
    assert "live_price" in names(Toolbox(con, store, 1, 1))
    back = Toolbox(con, store, 1, 1, as_of=datetime(2025, 1, 1))
    assert "live_price" not in names(back)
    text, eid, err = back.call("live_price", {"symbols": [nse[2]], "exchange": "NSE"})
    assert err and eid is None and "back-dated" in text


def test_history_check_finds_a_missed_action_and_a_missing_day(nse):
    path, mkt, sym, isin = nse
    con = db.connect_readonly(path)
    ours = live.price_series(con, live.resolve(con, sym, "NSE")[0], "NSE", mkt.days[0], mkt.days[60], datetime(2030, 1, 1))
    bend = {"on": False}

    def handler(req):
        assert req.url.raw_path.decode().startswith(f"/v3/historical-candle/NSE_EQ%7C{isin}/days/1/")
        candles = []
        for i, (d, c) in enumerate(ours["adj_close"].items()):
            c = c * 0.5 if not (bend["on"] and i >= 30) else c      # another base is fine; a break is not
            candles.append([f"{d.date()}T00:00:00+05:30", c, c, c, c, 1, 0])
        if bend["on"]:
            candles.append(["2025-01-04T00:00:00+05:30", 1, 1, 1, 1, 1, 0])
        return httpx.Response(200, json={"status": "success", "data": {"candles": candles[::-1]}})

    args = (con, [sym], mkt.days[0], mkt.days[60], u_client(handler))
    assert live.check_history(*args)["clean"] == 1
    bend["on"] = True
    [p] = live.check_history(*args)["problems"]
    assert str(ours.index[30].date()) in [m["date"] for m in p["moves_differ"]]


def test_bad_token_says_what_to_do():
    with pytest.raises(RuntimeError, match="generate a new one"):
        u_client(lambda r: httpx.Response(401, json={})).ohlc(["INE040A01034"])
    import base64
    body = base64.urlsafe_b64encode(json.dumps({"exp": 1800000000}).encode()).decode().rstrip("=")
    assert upstox.token_expiry(f"x.{body}.y").year == 2027 and upstox.token_expiry("nope") is None


def test_key_test_reports_each_failure():
    out = live.test_sources(a_client(lambda r: httpx.Response(403, json={"message": "no"})),
                            u_client(lambda r: httpx.Response(200, json={"data": {}})))
    assert {r["source"] for r in out} == {"Upstox", "Alpaca"} and not any(r["ok"] for r in out)
    assert any("news" in r["check"] for r in out)


# ---------------------------------------------------------------- dividends listed by both vendors

def test_already_listed():
    assert ca.already_listed([0.83226], [0.82628]) == {0.8323}
    assert ca.already_listed([0.25, 1.0], [0.25]) == {0.25}             # a special on the same day is new
    assert ca.already_listed([0.2501, 1.0], [0.25]) == {0.2501}
    assert ca.already_listed([0.25], [0.25, 1.0]) == {0.25}


def test_dividends_from_two_vendors_are_stored_once_and_old_doubles_can_be_cleared(tmp_path, us):
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities(con, us.days[45], us.days[55], client=FakeMassive(us))      # SPY 1.74 on day 50
    ex = us.days[50].isoformat()
    listed = [("SPY", 1.7432), ("SPY", 0.5), ("NVDA", 0.01)]

    def handler(req):
        return httpx.Response(200, json={"next_page_token": None, "corporate_actions": {"cash_dividends": [
            {"symbol": s, "rate": x, "special": False, "ex_date": ex} for s, x in listed]}})

    def amounts():
        return sorted(r[0] for r in rows(con, "SELECT amount FROM corporate_actions WHERE action_type = 'DIVIDEND'"))

    def load(source="alpaca_corporate_actions"):
        res = ingest.loader.start_load(con, source, {})
        ca.load_parsed_actions(con, alpaca.parse_corporate_actions(a_client(handler).corporate_actions(
            us.days[50], us.days[50])), "US", res, lambda d: datetime(d.year, d.month, d.day))
        return res

    load()
    assert amounts() == [0.01, 0.5, 1.74]
    listed[2] = ("NVDA", 0.0104)                                  # the vendor revises its own amount
    assert load().rows_new == 0

    # What the first version stored: Alpaca's 1.7432 beside Massive's 1.74.
    con.execute("""INSERT INTO corporate_actions SELECT security_id, exchange, ex_date, record_date, action_type,
                   factor, 1.7432, 'DIVIDEND 1.7432 USD', known_on, (SELECT load_id FROM corporate_actions WHERE amount = 0.5)
                   FROM corporate_actions WHERE amount = 1.74""").fetchall()
    broken = a_client(lambda r: httpx.Response(403, json={"message": "no"}))
    with pytest.raises(RuntimeError):
        ingest.fix_us_dividends(con, broken)
    assert amounts() == [0.01, 0.5, 1.74, 1.7432]
    assert "2 dividends removed, 1 put back" in ingest.fix_us_dividends(con, a_client(handler)).summary()
    assert amounts() == [0.01, 0.5, 1.74]
    ingest.fix_us_dividends(con, a_client(handler))               # safe to run again
    assert amounts() == [0.01, 0.5, 1.74]


def test_a_split_dated_differently_by_the_second_vendor_counts_once(tmp_path, us):
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities(con, us.days[170], us.days[190], client=FakeMassive(us))
    res = ingest.loader.start_load(con, "alpaca_corporate_actions", {})
    ca.load_parsed_actions(con, alpaca.parse_corporate_actions({"forward_splits": [
        {"symbol": "NVDA", "old_rate": 1, "new_rate": 10, "ex_date": us.days[182].isoformat()},
        {"symbol": "NVDA", "old_rate": 1, "new_rate": 2, "ex_date": us.days[184].isoformat()}]}), "US", res,
        lambda d: datetime(d.year, d.month, d.day))
    got = rows(con, "SELECT ex_date, factor FROM corporate_actions WHERE factor IS NOT NULL ORDER BY 1")
    assert got == [(us.days[180], pytest.approx(0.1)), (us.days[184], 0.5)]


def test_nse_weekend_sessions_are_asked_for():
    from research_agent.adapters import nse as nse_adapter

    asked = []

    class Client:
        def index_close(self, d):
            asked.append(d)

    ingest.ingest_nse_indices(db.connect(":memory:"), date(2026, 1, 30), date(2026, 2, 2), Client())
    assert date(2026, 2, 1) in asked and len(asked) == 4 == len(list(nse_adapter.calendar_days(asked[0], asked[-1])))


def test_a_split_listed_under_two_dates_is_applied_once(nse, tmp_path):
    """AJMERA, January 2026: NSE listed its split for the 14th and the 15th, and it didn't trade on the 15th."""
    con = db.connect(tmp_path / "m.duckdb")
    d = [date(2026, 1, 12), date(2026, 1, 13), date(2026, 1, 14), date(2026, 1, 16)]
    con.execute("INSERT INTO securities VALUES (1, 'A', now()::TIMESTAMP), (2, 'B', now()::TIMESTAMP)").fetchall()
    for sid, closes in ((1, [1000, 1000, 200, 200]), (2, [50, 50, 50, 50])):
        for day, c in zip(d, closes):
            con.execute("""INSERT INTO prices_daily VALUES (?, 'NSE', ?, 'EQ', ?, ?, ?, ?, NULL, 1, 1, 1, 'INR', ?, 'x')""",
                        [sid, day, c, c, c, c, datetime(2026, 1, 16)]).fetchall()

    def action(day):
        con.execute("INSERT INTO corporate_actions VALUES (1, 'NSE', ?, NULL, 'SPLIT', 0.2, NULL, 'FVSPLT ' || ?, ?, 'x')",
                    [day, str(day), datetime(2026, 1, 1)]).fetchall()

    def derive(lo, hi):
        res = ingest.loader.start_load(con, "t", {})
        ca.derive_adjustments(con, "NSE", lo, hi, res, lambda x: datetime(x.year, x.month, x.day, 14))
        return res

    def applied():
        return rows(con, "SELECT ex_date, factor FROM price_adjustments_latest WHERE NOT abs(factor - 1) < 1e-9 ORDER BY 1")

    action(date(2026, 1, 15))
    derive(date(2026, 1, 15), date(2026, 1, 15))                  # only the wrong date known: applied for now
    assert applied() == [(date(2026, 1, 15), 0.2)]
    action(date(2026, 1, 14))
    derive(date(2026, 1, 14), date(2026, 1, 14))                  # the right one arrives: the other is switched off
    assert applied() == [(date(2026, 1, 14), 0.2)]
    assert derive(date(2026, 1, 12), date(2026, 1, 16)).adjustments == 0        # settled: nothing more to write
    px = live.price_series(con, 1, "NSE", d[0], d[-1], datetime(2030, 1, 1))
    assert list(px["adj_close"].round(6)) == [200] * 4


def test_a_gap_after_an_ex_date_without_trading_is_not_a_second_action(tmp_path):
    """JAKHARIA, October 2025: bonus 2:1 on the 8th, next trade on the 15th."""
    con = db.connect(tmp_path / "m.duckdb")
    con.execute("INSERT INTO securities VALUES (1, 'J', now()::TIMESTAMP)").fetchall()
    for day, c in ((6, 165.35), (7, 173.60), (15, 60.0), (16, 60.5)):
        con.execute("INSERT INTO prices_daily VALUES (1, 'NSE', ?, 'EQ', ?, ?, ?, ?, NULL, 1, 1, 1, 'INR', ?, 'x')",
                    [date(2025, 10, day), c, c, c, c, datetime(2025, 10, 16)]).fetchall()
    for day in range(6, 17):
        con.execute("INSERT INTO trading_days VALUES ('NSE', ?)", [date(2025, 10, day)]).fetchall()

    def derive(lo, hi):
        res = ingest.loader.start_load(con, "t", {})
        ca.derive_adjustments(con, "NSE", date(2025, 10, lo), date(2025, 10, hi), res,
                              lambda x: datetime(x.year, x.month, x.day, 14))
        return res.adjustments

    def adjusted():
        px = live.price_series(con, 1, "NSE", date(2025, 10, 6), date(2025, 10, 16), datetime(2030, 1, 1))
        return list(px["adj_close"].round(2))

    assert derive(15, 15) == 1 and adjusted()[1] == 57.87         # nothing listed yet: guessed from the gap
    con.execute("INSERT INTO corporate_actions VALUES (1, 'NSE', DATE '2025-10-08', NULL, 'BONUS', 1/3.0, NULL, "
                "'BONUS 2:1', TIMESTAMP '2025-10-07 14:00', 'x')").fetchall()
    assert derive(8, 15) == 2 and adjusted()[1] == 57.87          # the listing counts, the guess is switched off
    assert derive(8, 15) == 0 and derive(15, 15) == 0 and adjusted()[1] == 57.87


def test_one_vendor_listing_a_dividend_twice_counts_once(tmp_path, us):
    con = db.connect(tmp_path / "m.duckdb")
    ingest.ingest_us_reference(con, client=FakeMassive(us))
    ingest.ingest_us_equities(con, us.days[0], us.days[3], client=FakeMassive(us))
    res = ingest.loader.start_load(con, "alpaca_corporate_actions", {})
    ca.load_parsed_actions(con, alpaca.parse_corporate_actions({"cash_dividends": [
        {"symbol": "SPY", "rate": x, "ex_date": us.days[2].isoformat()} for x in (0.052193, 0.0521938, 0.4)]}),
        "US", res, lambda d: datetime(d.year, d.month, d.day))
    assert res.rows_new == 2


# ---------------------------------------------------------------- rights issues

def test_rights_terms_in_nse_wordings():
    for text, want in {"RIGHTS 3:8@ PRM RS 267/-": (3 / 8, 267), "RIGHTS97:1000@PRMRS140/-": (0.097, 140),
                       "RIGHTS1:11 @PRM RS107.10": (1 / 11, 107.1), "RIGHTS 3:2 @PRM RE 0.63": (1.5, 0.63),
                       "RIGHTS 3:20 @ PRM RS 133/": (0.15, 133), "RIGHTS 1:5 @ PREMIUM RS 100/-": (0.2, 100),
                       "RGTS 277:630PRM RS 11.50": (277 / 630, 11.5), "RHTS 161:250@PRM RE 0.45": (0.644, 0.45),
                       "RGHT 36:311 @PRM RS 3.86": (36 / 311, 3.86), "RGHTS 2:7 @PRM RS 3496/-": (2 / 7, 3496),
                       "RIGHTS 5:9": None, "RIGHTS- 7CCPS/ 7WRNTS:40": None, "BONUS 1:1": None}.items():
        assert ca.rights_terms(text) == (want and pytest.approx(want)), text
    for text in ("RIGHTS97:1000@PRMRS140/-", "RGHTS 1:6 @PRM RS 110/-", "RHTS 161:250@PRM RE 0.45", "RGTS 277:630PRM RS 11.50"):
        assert ca.parse_purpose(text)[0]["action_type"] == "RIGHTS"


# Real issues: purpose, face value, last close, open and close on the ex-date (None: no trade), factor.
RIGHTS = {
    "SADHNANIQ": ("RIGHTS 8:1 @ PRM RS 0/-", 1, 5.61, 1.66, 1.66, 0.2696),
    "GENESYS": ("RIGHTS 3:5 @PRM RS 45/-", 5, 328.7, 215.05, 229.0, 0.6820),      # was guessed as 2/3 from the gap
    "MAHLOG": ("RIGHTS 3:8@ PRM RS 267/-", 10, 407.65, 370.0, 358.1, 0.9126),
    "JFLLIFE": ("RIGHTS 1:1 @ PRM RS 0/-", 10, 11.0, None, None, 0.9545),
    "HCC": ("RGTS 277:630PRM RS 11.50", 1, 25.94, 19.99, 19.9, 0.8418),
    "WOMANCART": ("RIGHTS97:1000@PRMRS140/-", 10, 106.15, 107.0, 116.65, None),   # above the market price
    "GANGAFORGE": ("RIGHTS 3:2 @PRM RE 0.63", 1, 2.48, 2.33, 2.36, None),         # no such gap in the prices
    "PRAXIS": ("RIGHTS 5:9", 5, 4.93, 4.93, 4.69, None),                          # no price given
}
CUM, LISTED, LAST, EX, NEXT = (date(2026, 3, d) for d in (4, 5, 6, 9, 10))


def pr_zip(actions, faces):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("bc05032026.csv", "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
                    + "".join(f"EQ,{s},x,{ex}, , ,{ex}, , ,{p}\n" for s, ex, p in actions))
        zf.writestr("mcap05032026.csv", "Trade Date,Symbol,Series,Security Name,Category,Last Trade Date,Face Value(Rs.),"
                    "Issue Size,Close Price/Paid up value(Rs.),Market Cap(Rs.)              \n"
                    + "".join(f"05 MAR 2026,{s},{series},x,Listed,05 MAR 2026,{f},1,1,1\n" for s, series, f in faces))
    return buf.getvalue()


@pytest.fixture
def rights(tmp_path):
    """Prices around one ex-date, with the actions stored the old way (no issue price) and one guessed factor."""
    con = db.connect(tmp_path / "m.duckdb")
    for d in (CUM, LISTED, LAST, EX, NEXT):
        con.execute("INSERT INTO trading_days VALUES ('NSE', ?)", [d]).fetchall()
    for sid, (sym, (purpose, _, last, o, c, _)) in enumerate(RIGHTS.items(), 1):
        con.execute("INSERT INTO securities VALUES (?, ?, now()::TIMESTAMP)", [sid, sym]).fetchall()
        con.execute("INSERT INTO security_ids (security_id, id_type, value, first_seen, last_seen) VALUES (?, 'NSE', ?, ?, ?)",
                    [sid, sym, CUM, NEXT]).fetchall()
        after = c or last * 0.97
        for d, op, cl in ((CUM, last, last), (LISTED, last, last), (LAST, last, last), (EX, o, c), (NEXT, after, after)):
            if cl:
                con.execute("INSERT INTO prices_daily VALUES (?, 'NSE', ?, 'EQ', ?, ?, ?, ?, NULL, 1, 1, 1, 'INR', ?, 'x')",
                            [sid, d, op, op, op, cl, datetime(d.year, d.month, d.day, 14)]).fetchall()
        kind = "OTHER" if sym in ("WOMANCART", "HCC") else "RIGHTS"
        con.execute("INSERT INTO corporate_actions VALUES (?, 'NSE', ?, NULL, ?, NULL, NULL, ?, TIMESTAMP '2026-03-05 14:00', 'x')",
                    [sid, EX, kind, purpose]).fetchall()
    con.execute("INSERT INTO price_adjustments VALUES (2, 'NSE', ?, 2/3.0, 'gap_inferred', TIMESTAMP '2026-03-09 14:00')", [EX]).fetchall()
    return con


class PRClient:
    def __init__(self, data):
        self.data, self.asked = data, []

    def pr_archive(self, d):
        self.asked.append(d)
        return self.data


def rights_file(ex=EX):
    return pr_zip([(s, ex, r[0]) for s, r in RIGHTS.items()],
                  [("MAHLOG", "E1", 3)] + [(s, "SM" if s == "JFLLIFE" else "EQ", r[1]) for s, r in RIGHTS.items()])


def in_force(con):
    return {s: round(f, 4) for s, f in con.execute(
        "SELECT i.value, a.factor FROM price_adjustments_latest a JOIN security_ids i USING (security_id)").fetchall()}


def test_stored_rights_issues_get_their_price_and_factor(rights):
    client = PRClient(rights_file())
    res = ingest.fill_nse_rights(rights, client)
    assert client.asked == [LISTED]
    assert in_force(rights) == {s: r[5] for s, r in RIGHTS.items() if r[5]}      # GENESYS: the guess is replaced
    assert res.unconfirmed_rights == 1
    assert dict(rows(rights, "SELECT value, amount FROM corporate_actions JOIN security_ids USING (security_id) "
                             "WHERE value IN ('MAHLOG', 'WOMANCART')")) == {"MAHLOG": 277.0, "WOMANCART": 150.0}
    # Usable from the evening the last price before the ex-date was out, not earlier.
    px = lambda as_of: live.price_series(rights, 1, "NSE", CUM, NEXT, as_of)["adj_close"].iloc[0]
    assert px(datetime(2026, 3, 6, 13)) == 5.61 and px(datetime(2026, 3, 6, 15)) == pytest.approx(5.61 * 0.2696, abs=1e-3)
    [listed] = [c for c in checks.run_checks(rights) if c["check"].startswith("rights issues not adjusted")]
    assert {e[0] for e in listed["examples"]} == {"WOMANCART", "GANGAFORGE", "PRAXIS"}
    assert ingest.fill_nse_rights(rights, client).adjustments == 0               # safe to run again


def test_new_rights_issue_waits_for_its_ex_date_and_counts_once_when_moved(rights):
    from research_agent.adapters import nse as nse_files
    for t in ("corporate_actions", "price_adjustments"):
        rights.execute(f"DELETE FROM {t}").fetchall()
    rights.execute("DELETE FROM trading_days WHERE trade_date >= ?", [EX]).fetchall()

    def load(ex, day):
        res = ingest.loader.start_load(rights, "t", {})
        ca.load_corporate_actions(rights, nse_files.parse_pr_corporate_actions(rights_file(ex)), "NSE", res, nse_files.publish_time(day))
        ca.derive_adjustments(rights, "NSE", day, day, res, nse_files.publish_time)

    load(EX, LAST)
    assert in_force(rights) == {}
    for d in (EX, NEXT):
        rights.execute("INSERT INTO trading_days VALUES ('NSE', ?)", [d]).fetchall()
    load(date(2026, 3, 12), EX)                                                   # listed again under a later date
    rights.execute("INSERT INTO trading_days VALUES ('NSE', DATE '2026-03-12')").fetchall()
    ingest.fill_nse_rights(rights, PRClient(None))
    got = rows(rights, "SELECT value, ex_date FROM price_adjustments_latest JOIN security_ids USING (security_id) "
                       "WHERE factor <> 1 AND value IN ('SADHNANIQ', 'GENESYS')")
    assert sorted(got) == [("GENESYS", EX), ("SADHNANIQ", EX)]


def test_rights_with_a_bonus_on_the_same_day(rights):
    rights.execute("UPDATE corporate_actions SET amount = 6, purpose = 'RIGHTS 1:2 @ PRM RS 5/-' WHERE security_id = 1").fetchall()
    rights.execute("INSERT INTO corporate_actions VALUES (1, 'NSE', ?, NULL, 'BONUS', 0.5, NULL, 'BONUS 1:1', "
                   "TIMESTAMP '2026-03-05 14:00', 'x')", [EX]).fetchall()
    rights.execute("UPDATE prices_daily SET close = 20 WHERE security_id = 1 AND trade_date < ?", [EX]).fetchall()
    rights.execute("UPDATE prices_daily SET open = 9.2, close = 9.2 WHERE security_id = 1 AND trade_date >= ?", [EX]).fetchall()
    res = ingest.loader.start_load(rights, "t", {})
    ca.derive_adjustments(rights, "NSE", EX, EX, res, lambda d: datetime(d.year, d.month, d.day, 14))
    assert in_force(rights)["SADHNANIQ"] == round((20 + 0.5 * 6) / 2.5 / 20, 4)


def test_history_check_allows_for_upstox_ignoring_rights(rights, monkeypatch):
    import pandas as pd
    ingest.fill_nse_rights(rights, PRClient(rights_file()))
    monkeypatch.setattr(live, "_isin", lambda con, sid: "INE0")

    class Upstox:
        def daily_candles(self, isin, start, end):
            return pd.DataFrame({"close": self.closes}, index=pd.to_datetime([CUM, LISTED, LAST, EX, NEXT]))

    up = Upstox()
    up.closes = [5.61, 5.61, 5.61, 1.66, 1.66]
    assert live.check_history(rights, ["SADHNANIQ"], CUM, NEXT, up)["clean"] == 1
    up.closes = [5.61, 5.61, 5.61, 3.0, 3.0]                                      # neither our raw move nor our adjusted one
    assert live.check_history(rights, ["SADHNANIQ"], CUM, NEXT, up)["problems"]


def test_a_listing_with_two_actions_stores_both(rights):
    from research_agent.adapters import nse as nse_files
    data = pr_zip([("MAHLOG", date(2026, 3, 20), "DIV - RS 2 PER SH/BONUS 1:1")], [])
    res = ingest.loader.start_load(rights, "t", {})
    for _ in range(2):
        ca.load_corporate_actions(rights, nse_files.parse_pr_corporate_actions(data), "NSE", res, datetime(2026, 3, 10, 14))
    assert rows(rights, "SELECT action_type, factor, amount FROM corporate_actions WHERE ex_date = DATE '2026-03-20' ORDER BY 1") == [
        ("BONUS", 0.5, None), ("DIVIDEND", None, 2.0)]
