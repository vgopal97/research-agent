from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from research_agent import db
from research_agent.adapters import nse
from research_agent.market import checks, ingest
from research_agent.tools import ToolError, catalog_search, event_study, price_stats, run_sql

from synth import FakeClient, build_market, udiff_bytes


@pytest.fixture(scope="module")
def mkt():
    return build_market()


@pytest.fixture(scope="module")
def loaded(tmp_path_factory, mkt):
    path = tmp_path_factory.mktemp("db") / "m.duckdb"
    con = db.connect(path)
    client = FakeClient(mkt)
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[-1], client)
    ingest.ingest_nse_indices(con, mkt.days[0], mkt.days[-1], client)
    ingest.ingest_nifty500(con, client)
    con.close()
    return path


def ro(path):
    return db.connect_readonly(path)


# ----------------------------------------------------------------------------- loading

def test_load_is_idempotent(tmp_path, mkt):
    con = db.connect(tmp_path / "m.duckdb")
    client = FakeClient(mkt)
    r1 = ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[60], client)
    r2 = ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[60], client)
    assert r1.rows_new > 100 and r1.rows_changed == 0
    assert r2.rows_new == 0 and r2.rows_changed == 0
    n_days = con.execute("SELECT count(*) FROM trading_days").fetchall()[0][0]
    assert n_days == 61


def test_holidays_not_trading_days(loaded, mkt):
    con = ro(loaded)
    days = {r[0] for r in con.execute("SELECT trade_date FROM trading_days").fetchall()}
    assert pd.Timestamp("2024-08-15").date() not in days
    assert len(days) == len(mkt.days)


def test_isin_change_keeps_one_security(loaded, mkt):
    con = ro(loaded)
    ids = con.execute("""SELECT security_id, value FROM security_ids WHERE id_type='ISIN'
                         AND value IN ('INE000A01011','INE000A01029')""").fetchall()
    assert len(ids) == 2 and ids[0][0] == ids[1][0]
    assert con.execute("SELECT count(*) FROM securities").fetchall()[0][0] == 2


def test_split_detected_and_adjusted(loaded, mkt):
    con = ro(loaded)
    adj = con.execute("SELECT ex_date, factor FROM price_adjustments").fetchall()
    assert len(adj) == 1
    ex_date, factor = adj[0]
    assert ex_date == mkt.days[mkt.stocks["ALPHA"]["split_day"]]
    assert factor == pytest.approx(0.5, rel=1e-3)


def test_correction_is_versioned_and_point_in_time(tmp_path, mkt):
    con = db.connect(tmp_path / "m.duckdb")
    client = FakeClient(mkt)
    d = mkt.days[11]  # a day both stocks trade
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[20], client)
    before = db.utcnow()
    rows = [dict(r) for r in mkt.rows[d]]
    rows[0]["close"] = round(rows[0]["close"] * 1.01, 2)
    rows[0]["high"] = round(rows[0]["close"] * 1.01, 2)
    client.overrides[d] = udiff_bytes(rows)
    res = ingest.ingest_nse_equities(con, d, d, client)
    assert res.rows_changed == 1 and res.rows_new == 0
    n = con.execute("SELECT count(*) FROM prices_daily WHERE trade_date = ?", [d]).fetchall()[0][0]
    assert n == 3  # two stocks + one correction
    con.close()
    rcon = ro(tmp_path / "m.duckdb")
    old = price_stats(rcon, "ALPHA", mkt.days[0], d, benchmark="none", as_of=before)
    new = price_stats(rcon, "ALPHA", mkt.days[0], d, benchmark="none")
    assert new["last_close_raw"] == pytest.approx(old["last_close_raw"] * 1.01, abs=0.02)


def test_gap_in_loaded_history_creates_no_false_adjustment(tmp_path, mkt):
    con = db.connect(tmp_path / "m.duckdb")
    client = FakeClient(mkt, skip=set(mkt.days[30:45]))
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[80], client)
    assert con.execute("SELECT count(*) FROM price_adjustments").fetchall()[0][0] == 0


def test_bad_rows_rejected(tmp_path, mkt):
    con = db.connect(tmp_path / "m.duckdb")
    client = FakeClient(mkt)
    d = mkt.days[5]
    bad = dict(mkt.rows[d][0], symbol="BAD", isin="INE000Z01019", high=10, low=20, close=15)
    client.overrides[d] = udiff_bytes(mkt.rows[d], extra_rows=[bad])
    res = ingest.ingest_nse_equities(con, d, d, client)
    assert res.rows_rejected == 1


def test_non_stock_and_secondary_series_filtered(mkt):
    d = mkt.days[0]
    r = mkt.rows[d][0]
    extra = [dict(r, series="BL"), dict(r, type="FUT")]
    df = nse.parse_bhavcopy(udiff_bytes(mkt.rows[d], extra_rows=extra))
    assert len(df) == 2 and set(df["series"]) == {"EQ"}


def test_legacy_bhavcopy_parses():
    csv = ("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
           "RELIANCE,EQ,2900,2950,2880,2940,2941,2890,1000,2940000,03-JAN-2024,500,INE002A01018,\n"
           "RELIANCE,BL,2900,2900,2900,2900,2900,2890,10,29000,03-JAN-2024,1,INE002A01018,\n").encode()
    df = nse.parse_bhavcopy(csv)
    assert len(df) == 1 and df.iloc[0]["close"] == 2940 and str(df.iloc[0]["trade_date"]) == "2024-01-03"


# ----------------------------------------------------------------------------- tools

def test_price_stats_matches_ground_truth(loaded, mkt):
    con = ro(loaded)
    s, e = mkt.days[100], mkt.days[300]
    out = price_stats(con, "ALPHA", s, e)
    truth = mkt.stocks["ALPHA"]["adj"]
    expected = truth[300] / truth[100] - 1
    assert out["total_return"] == pytest.approx(expected, abs=2e-3)  # price rounding only
    assert out["benchmark"]["beta"] == pytest.approx(1.2, abs=0.2)
    assert out["missing_trading_days"] == 0
    assert out["currency"] == "INR"
    # the split must not show up as a -50% day
    assert out["worst_day"]["return"] > -0.2


def test_price_stats_by_isin_and_illiquid(loaded, mkt):
    con = ro(loaded)
    out = price_stats(con, "INE000B01015", mkt.days[0], mkt.days[-1])
    assert out["security"]["symbol"] == "BETA"
    assert out["missing_trading_days"] > 30
    assert out["benchmark"]["beta"] == pytest.approx(0.5, abs=0.2)


def test_event_study_recovers_planted_effect(loaded, mkt):
    con = ro(loaded)
    out = event_study(con, "ALPHA", [str(d) for d in mkt.stocks["ALPHA"]["events"]], pre=2, post=2)
    assert out["n_events"] == 8
    r = out["result"]
    assert r["mean_car"] == pytest.approx(0.05, abs=0.02)
    assert r["t_stat_cross_section"] > 3
    assert r["mean_car_path"]["-1"] == pytest.approx(0, abs=0.02)
    assert "anecdotal" in r["sample_note"]


def test_event_study_skips_events_without_history(loaded, mkt):
    con = ro(loaded)
    out = event_study(con, "ALPHA", [str(mkt.days[20]), str(mkt.days[200])])
    assert out["n_skipped"] == 1 and out["n_events"] == 1


def test_event_study_point_in_time(loaded, mkt):
    con = ro(loaded)
    out = event_study(con, "ALPHA", [str(mkt.days[200])], as_of=str(mkt.days[150]))
    assert out["n_events"] == 0
    assert out["skipped"][0]["reason"] == "after last loaded trading day"


def test_sql_is_read_only_and_capped(loaded):
    con = ro(loaded)
    out = run_sql(con, "SELECT * FROM prices_latest")
    assert 0 < out["row_count"] <= 50 and out["truncated"] and "aggregate" in out["note"]
    with pytest.raises(ToolError):
        run_sql(con, "DELETE FROM prices_daily")
    with pytest.raises(ToolError):
        run_sql(con, "SELECT 1; DROP TABLE prices_daily")
    with pytest.raises(ToolError):
        run_sql(con, "SELECT * FROM read_csv('/etc/passwd')")
    agg = run_sql(con, "SELECT count(*) AS n FROM prices_latest")
    assert agg["rows"][0][0] > 500


def test_readonly_connection_blocks_writes(loaded):
    con = ro(loaded)
    with pytest.raises(Exception):
        con.execute("INSERT INTO trading_days VALUES ('NSE', DATE '2030-01-01')")


def test_catalog_search(loaded):
    con = ro(loaded)
    top = catalog_search(con, "stock splits and bonus issues")["matches"][0]["dataset"]
    assert top == "price_adjustments"
    assert catalog_search(con, "rupee dollar exchange rate")["matches"][0]["dataset"] == "fx_rates"
    assert catalog_search(con, "nifty sector index pe")["matches"][0]["dataset"] == "index_levels"


def test_index_members_snapshot(loaded):
    con = ro(loaded)
    n = con.execute("SELECT count(*) FROM index_members WHERE index_name = 'Nifty 500'").fetchall()[0][0]
    assert n == 2


def test_checks_pass_on_clean_data(loaded):
    res = checks.run_checks(ro(loaded))
    assert all(r["ok"] for r in res), res
