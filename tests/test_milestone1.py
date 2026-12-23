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
    assert con.execute("SELECT count(*) FROM securities").fetchall()[0][0] == 4


def _adj(con, sym):
    return con.execute("""SELECT ex_date, factor, source FROM price_adjustments_latest f
        JOIN security_ids i ON i.security_id = f.security_id AND i.id_type = 'NSE' WHERE i.value = ?""",
                       [sym]).fetchall()


def test_split_from_exchange_corporate_action_list(loaded, mkt):
    con = ro(loaded)
    adj = _adj(con, "ALPHA")
    assert len(adj) == 1
    ex_date, factor, source = adj[0]
    assert ex_date == mkt.days[mkt.stocks["ALPHA"]["split_day"]]
    assert factor == pytest.approx(0.5) and source == "nse_bc"
    # known from its first listing, 5 trading days before the ex-date
    known = con.execute("SELECT min(known_on) FROM corporate_actions WHERE action_type = 'SPLIT'").fetchall()[0][0]
    assert known.date() == mkt.days[mkt.stocks["ALPHA"]["split_day"] - 5]


def test_listed_bonus_without_price_gap_not_applied(loaded, mkt):
    con = ro(loaded)
    assert _adj(con, "BETA") == []
    res = checks.run_checks(con)
    item = next(r for r in res if r["check"].startswith("listed splits/bonuses not applied"))
    assert item["count"] == 1


def test_unlisted_bonus_inferred_from_gap(loaded, mkt):
    con = ro(loaded)
    adj = _adj(con, "GAMMA")
    assert [(a[0], round(a[1], 4), a[2]) for a in adj] == [(mkt.days[250], 0.5, "gap_inferred")]
    out = price_stats(con, "GAMMA", mkt.days[240], mkt.days[260])
    assert out["worst_day"]["return"] > -0.1


def test_odd_open_alone_does_not_infer_split(tmp_path, mkt):
    con = db.connect(tmp_path / "m.duckdb")
    client = FakeClient(mkt)
    d = mkt.days[40]
    rows = [dict(r) for r in mkt.rows[d]]
    k = next(i for i, r in enumerate(rows) if r["symbol"] == "DELTA")
    rows[k]["open"] = round(rows[k]["prev"] * 0.5, 2)   # stray print at half price
    rows[k]["low"] = rows[k]["open"]
    client.overrides[d] = udiff_bytes(rows)
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[60], client)
    assert con.execute("SELECT count(*) FROM price_adjustments WHERE source = 'gap_inferred'").fetchall()[0][0] == 0


def test_genuine_crash_not_adjusted(loaded, mkt):
    con = ro(loaded)
    assert _adj(con, "DELTA") == []
    out = price_stats(con, "DELTA", mkt.days[100], mkt.days[140])
    assert out["worst_day"]["return"] == pytest.approx(-0.30, abs=0.01)


def test_dividends_recorded_not_adjusted(loaded):
    con = ro(loaded)
    rows = con.execute("SELECT action_type, amount, factor FROM corporate_actions WHERE action_type='DIVIDEND'").fetchall()
    assert rows == [("DIVIDEND", 4.0, None)]


@pytest.mark.parametrize("purpose,expected", [
    ("BONUS 1:1", [("BONUS", 0.5)]),
    ("BONUS 2:1                ", [("BONUS", 1 / 3)]),
    ("BONUS 1:2", [("BONUS", 2 / 3)]),
    ("FVSPLT FRM RS 10 TO RS 2 ", [("SPLIT", 0.2)]),
    ("FV SPLIT RS.10/- TO RE.1/-", [("SPLIT", 0.1)]),
    ("FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 5/- PER SHARE TO RE 1/- PER SHARE", [("SPLIT", 0.2)]),
    ("DIV - RS 60 PER SH", [("DIVIDEND", None)]),
    ("INTERIM DIVIDEND - RS 5.50 PER SHARE", [("DIVIDEND", None)]),
    ("RIGHTS 1:5 @ PREMIUM RS 100/-", [("RIGHTS", None)]),
    ("ANNUAL GENERAL MEETING", [("OTHER", None)]),
    ("AGM/DIV - RS 1.50 PER SH", [("DIVIDEND", None)]),
    ("DV/SPDV RS 8.35/RS 3.35", [("DIVIDEND", None), ("DIVIDEND", None), ("OTHER", None)]),
    ("DVSPDV - RS 35/RS 130", [("DIVIDEND", None), ("OTHER", None)]),
    ("DEMERGER", [("DEMERGER", None)]),
])
def test_parse_purpose(purpose, expected):
    from research_agent.market.corporate_actions import parse_purpose
    got = [(a["action_type"], None if a["factor"] is None else pytest.approx(a["factor"])) for a in parse_purpose(purpose)]
    assert got == expected


def test_correction_is_versioned_and_point_in_time(tmp_path, mkt):
    con = db.connect(tmp_path / "m.duckdb")
    client = FakeClient(mkt)
    d = mkt.days[11]  # a day both stocks trade
    ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[20], client)
    before = db.utcnow()
    rows = [dict(r) for r in mkt.rows[d]]
    k = next(i for i, r in enumerate(rows) if r["symbol"] == "ALPHA")
    rows[k]["close"] = round(rows[k]["close"] * 1.01, 2)
    rows[k]["high"] = round(rows[k]["close"] * 1.01, 2)
    client.overrides[d] = udiff_bytes(rows)
    res = ingest.ingest_nse_equities(con, d, d, client)
    assert res.rows_changed == 1 and res.rows_new == 0
    n = con.execute("SELECT count(*) FROM prices_daily WHERE trade_date = ?", [d]).fetchall()[0][0]
    assert n == len(mkt.rows[d]) + 1  # all stocks + one correction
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
    # only the postponed BETA bonus is listed in this range, and it must not be applied
    assert con.execute("SELECT count(*) FROM corporate_actions WHERE factor IS NOT NULL").fetchall()[0][0] == 1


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
    assert len(df) == len(mkt.rows[d]) and set(df["series"]) == {"EQ"}


def test_rights_entitlements_excluded(mkt):
    d = mkt.days[0]
    r = mkt.rows[d][0]
    extra = [dict(r, symbol="ALPHA-RE", isin="INE000A20019"), dict(r, symbol="ALPHA-RE2", isin="INE000A20027")]
    df = nse.parse_bhavcopy(udiff_bytes(mkt.rows[d], extra_rows=extra))
    assert not df["symbol"].str.contains("-RE").any()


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
    top2 = {m["dataset"] for m in catalog_search(con, "stock splits and bonus issues")["matches"][:2]}
    assert top2 == {"price_adjustments", "corporate_actions"}
    assert catalog_search(con, "rupee dollar exchange rate")["matches"][0]["dataset"] == "fx_rates"
    assert catalog_search(con, "nifty sector index pe")["matches"][0]["dataset"] == "index_levels"


def test_index_members_snapshot(loaded):
    con = ro(loaded)
    n = con.execute("SELECT count(*) FROM index_members WHERE index_name = 'Nifty 500'").fetchall()[0][0]
    assert n == 4


def test_checks_pass_on_clean_data(loaded):
    res = checks.run_checks(ro(loaded))
    assert all(r["ok"] for r in res), res


def _pr_zip(dates):
    import io
    import zipfile

    head = "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE"
    rows = [f"EQ,ALPHA,Alpha Industries Ltd,{d}, , ,{d}, , ,DIV - RS 2 PER SH" for d in dates]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("bc08122025.csv", "\n".join([head, *rows]) + "\n")
    return buf.getvalue()


def test_corporate_action_dates_in_both_nse_formats():
    from datetime import date

    out = nse.parse_pr_corporate_actions(_pr_zip(["13/10/2025", "2025-12-11", " "]))
    assert list(out["ex_date"]) == [date(2025, 10, 13), date(2025, 12, 11)]
    assert nse.parse_pr_corporate_actions(_pr_zip([])).empty
    with pytest.raises(ValueError, match="11-Dec-2025"):
        nse.parse_pr_corporate_actions(_pr_zip(["11-Dec-2025"]))


def test_unreadable_corporate_actions_fail_that_load_but_not_prices(tmp_path, mkt):
    class Changed(FakeClient):
        def pr_archive(self, d):
            return _pr_zip(["11-Dec-2025"])

    con = db.connect(tmp_path / "m.duckdb")
    res = ingest.ingest_nse_equities(con, mkt.days[0], mkt.days[2], Changed(mkt))
    status = dict(con.execute("SELECT source, status FROM load_log").fetchall())
    assert status == {"nse_bhavcopy": "ok", "nse_corporate_actions": "failed"}
    assert res.rows_new > 0 and "unreadable" in res.summary()
