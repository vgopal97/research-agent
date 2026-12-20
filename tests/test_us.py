from datetime import datetime

import pandas as pd
import pytest

from research_agent import db, markets
from research_agent.adapters import edgar, massive, nasdaq
from research_agent.market import checks, ingest
from research_agent.tools import event_study, filings, price_stats

from synth_us import FakeEdgar, FakeMassive, build_us


@pytest.fixture(scope="module")
def us():
    return build_us()


@pytest.fixture(scope="module")
def us_db(tmp_path_factory, us):
    path = tmp_path_factory.mktemp("us") / "m.duckdb"
    con = db.connect(path)
    fm = FakeMassive(us)
    ingest.ingest_us_reference(con, client=fm)
    ingest.ingest_us_equities(con, us.days[0], us.days[-1], client=fm)
    ingest.ingest_us_filings(con, ["NVDA", "QQQ"], client=FakeEdgar(us))
    con.close()
    return path


def ro(p):
    return db.connect_readonly(p)


def _sid(con, sym, on=None):
    rows = con.execute("SELECT security_id, first_seen, last_seen FROM security_ids WHERE id_type='US' AND value=?",
                       [sym]).fetchall()
    return sorted(rows, key=lambda r: r[1])


def test_holidays_and_calendar(us_db, us):
    con = ro(us_db)
    days = [r[0] for r in con.execute("SELECT trade_date FROM trading_days WHERE exchange='US' ORDER BY 1").fetchall()]
    assert days == us.days


def test_warrants_excluded(us_db):
    con = ro(us_db)
    assert _sid(con, "NVDAW") == []


def test_ticker_change_keeps_one_security_by_figi(us_db, us):
    con = ro(us_db)
    fbx, mta = _sid(con, "FBX"), _sid(con, "MTA")
    assert len(fbx) == 1 and len(mta) == 1 and fbx[0][0] == mta[0][0]
    out = price_stats(con, "MTA", us.days[100], us.days[140], exchange="US")
    assert out["window"]["trading_days"] == 41


def test_reused_ticker_is_two_securities(us_db, us):
    con = ro(us_db)
    zzz = _sid(con, "ZZZ")
    assert len(zzz) == 2 and zzz[0][0] != zzz[1][0]
    assert zzz[0][2] == us.days[99] and zzz[1][1] == us.days[150]
    # The symbol resolves to the listing alive on the requested end date.
    old = price_stats(con, "ZZZ", us.days[10], us.days[90], exchange="US", benchmark="QQQ")
    new = price_stats(con, "ZZZ", us.days[160], us.days[250], exchange="US", benchmark="QQQ")
    assert old["security"]["name"] == "Old Zed Inc" and new["security"]["name"] == "New Zed Corp"


def test_split_from_vendor_list_and_beta_vs_qqq(us_db, us):
    con = ro(us_db)
    adj = con.execute("""SELECT f.ex_date, f.factor, f.source FROM price_adjustments_latest f
        JOIN security_ids i ON i.security_id=f.security_id AND i.id_type='US' WHERE i.value='NVDA'""").fetchall()
    assert adj == [(us.days[180], pytest.approx(0.1), "massive")]
    out = price_stats(con, "NVDA", us.days[150], us.days[210], exchange="US")
    assert out["currency"] == "USD" and out["benchmark"]["name"] == "QQQ"
    assert out["worst_day"]["return"] > -0.15
    full = price_stats(con, "NVDA", us.days[0], us.days[-1], exchange="US")
    assert full["benchmark"]["beta"] == pytest.approx(1.5, abs=0.2)


def test_no_gap_inference_for_us(us_db, us):
    con = ro(us_db)
    out = price_stats(con, "CRSH", us.days[90], us.days[110], exchange="US")
    assert out["worst_day"]["return"] == pytest.approx(-0.5, abs=0.01)
    n = con.execute("SELECT count(*) FROM price_adjustments WHERE exchange='US' AND source='gap_inferred'").fetchall()[0][0]
    assert n == 0


def test_dividend_recorded_with_declaration_known_on(us_db, us):
    con = ro(us_db)
    rows = con.execute("SELECT action_type, amount, ex_date, known_on FROM corporate_actions WHERE exchange='US' "
                       "AND action_type='DIVIDEND'").fetchall()
    assert len(rows) == 1 and rows[0][1] == 1.74 and rows[0][2] == us.days[50]
    assert rows[0][3].date() == us.days[40] or rows[0][3].date() == us.days[41]


def test_filings_and_after_close_event_study(us_db, us):
    con = ro(us_db)
    f = filings(con, "NVDA", forms=["8-K"], items=["2.02"])
    assert f["count"] == 4 and all(r["after_close"] for r in f["filings"])
    assert f["filings"][0]["accepted_et"].endswith("16:20")
    events = [r["event"] for r in f["filings"]]
    out = event_study(con, "NVDA", events, exchange="US", pre=2, post=2, estimation_window=40, gap=5)
    # Day 0 must be the session after each filing, where the +6% reaction sits.
    assert [e["day0"] for e in sorted(out["events"], key=lambda e: e["day0"])] == \
        [str(us.days[k + 1]) for k in us.earnings_days]
    assert out["result"]["mean_car"] == pytest.approx(0.06, abs=0.025)


def test_edgar_time_conversion():
    assert edgar._accepted_utc("2025-03-05T16:20:00.000Z") == datetime(2025, 3, 5, 21, 20)   # EST
    assert edgar._accepted_utc("2025-07-10T16:20:00.000Z") == datetime(2025, 7, 10, 20, 20)  # EDT


def test_event_day0_rules():
    cal = pd.DatetimeIndex(pd.to_datetime(["2025-07-09", "2025-07-10", "2025-07-11", "2025-07-14"]))
    assert markets.event_day0("US", "2025-07-10", cal) == 1
    assert markets.event_day0("US", "2025-07-10 15:59", cal) == 1
    assert markets.event_day0("US", "2025-07-10T20:05:00+00:00", cal) == 2      # 16:05 New York
    assert markets.event_day0("NSE", "2025-07-11 15:45", cal) == 3              # after 15:30 IST, next session
    assert markets.event_day0("NSE", "2025-07-11T09:00:00+00:00", cal) == 2     # 14:30 IST, same day


def test_nasdaq100_parse_and_membership(tmp_path, us):
    payload = {"data": {"date": "x", "data": {"headers": {}, "rows": [
        {"symbol": "NVDA", "companyName": "NVIDIA Corporation"},
        {"symbol": "QQQX", "companyName": "Not Loaded Inc"}]}}}
    df = nasdaq.parse_index_list(payload)
    assert list(df["symbol"]) == ["NVDA", "QQQX"]
    con = db.connect(tmp_path / "m.duckdb")
    fm = FakeMassive(us)
    ingest.ingest_us_reference(con, client=fm)
    ingest.ingest_us_equities(con, us.days[0], us.days[5], client=fm)
    res = ingest.ingest_nasdaq100(con, fetch=lambda: payload)
    nvda = con.execute("SELECT security_id FROM security_ids WHERE id_type='US' AND value='NVDA'").fetchall()[0][0]
    members = {r[0] for r in con.execute("SELECT security_id FROM index_members WHERE index_name='Nasdaq-100'").fetchall()}
    assert nvda in members and len(members) == 2
    assert "not yet in price history" in res.summary()


def test_missing_credentials_are_clear(monkeypatch):
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(massive.MissingKey):
        massive.MassiveClient()
    with pytest.raises(edgar.MissingUserAgent):
        edgar.EdgarClient()


def test_checks_clean_for_us(us_db):
    res = checks.run_checks(ro(us_db), exchange="US")
    bad = [r for r in res if not r["ok"] and "40%" not in r["check"]]
    assert bad == [], bad


def test_paging_keeps_the_cursor(monkeypatch):
    import httpx

    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url)
        if "cursor" not in req.url.params:
            return httpx.Response(200, json={"results": [1], "next_url": "https://api.example.com/v3/x?cursor=abc"})
        return httpx.Response(200, json={"results": [2]})

    c = massive.MassiveClient(api_key="k123", base_url="https://api.example.com", calls_per_min=10_000)
    c.client = httpx.Client(transport=httpx.MockTransport(handler))
    assert c._paged("/v3/x", {"limit": 1000}) == [1, 2]
    assert seen[1].params["cursor"] == "abc" and seen[1].params["apiKey"] == "k123"
    assert seen[0].params["limit"] == "1000" and len(seen) == 2
