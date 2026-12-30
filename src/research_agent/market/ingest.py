"""Ingest jobs: fetch from a source, parse with its adapter, load through the shared loader.

These are the scheduled loads (no LLM). Each is safe to re-run over the same dates.
"""

from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta

import pandas as pd

from research_agent.adapters import fred, nse
from research_agent.market import corporate_actions as ca
from research_agent.market import loader

log = logging.getLogger(__name__)


def ingest_nse_equities(con, start: date, end: date, client: nse.NSEClient | None = None) -> loader.LoadResult:
    """Prices, then the day's corporate-action list, then adjustment factors for the range."""
    client = client or nse.NSEClient()
    res = loader.start_load(con, "nse_bhavcopy", {"start": start, "end": end})
    ca_res = loader.start_load(con, "nse_corporate_actions", {"start": start, "end": end})
    days_found, pr_missing, pr_unread = 0, 0, []
    try:
        for d in nse.calendar_days(start, end):
            data = client.bhavcopy(d)
            if data is None:
                log.info("no bhavcopy for %s (holiday?)", d)
                continue
            df = nse.parse_bhavcopy(data)
            loader.load_equity_eod(con, df, nse.EXCHANGE, res, nse.publish_time)
            days_found += 1
            pr = client.pr_archive(d)
            if pr is None:
                pr_missing += 1
            else:
                try:
                    actions = nse.parse_pr_corporate_actions(pr)
                except ValueError as e:     # prices still load; the corporate-action load is marked failed
                    log.warning("%s: %s", d, e)
                    pr_unread.append(f"{d}: {e}")
                else:
                    ca.load_corporate_actions(con, actions, nse.EXCHANGE, ca_res, nse.publish_time(d))
            log.info("%s: %d stocks", d, len(df))
        res.messages.append(f"{days_found} trading days")
        if getattr(ca_res, "ca_unknown_symbols", 0):
            ca_res.messages.append(f"{ca_res.ca_unknown_symbols} listings for symbols not in price history skipped")
        if pr_missing:
            ca_res.messages.append(f"corporate-action file missing for {pr_missing} trading days")
        if pr_unread:
            ca_res.messages.append(f"{len(pr_unread)} files unreadable, first {pr_unread[0]}")
        ca.derive_adjustments(con, nse.EXCHANGE, start, end, res, nse.publish_time)
        if getattr(res, "unconfirmed_actions", 0):
            res.messages.append(f"{res.unconfirmed_actions} listed splits/bonuses not applied: "
                                "prices on the listed ex-date show no such gap (see ra check)")
        if getattr(res, "unconfirmed_rights", 0):
            res.messages.append(f"{res.unconfirmed_rights} rights issues not applied: "
                                "prices on the listed ex-date show no such gap (see ra check)")
        loader.finish_load(con, ca_res, status="failed" if pr_unread else "ok")
        loader.finish_load(con, res)
    except Exception as e:
        res.messages.append(f"failed: {e}")
        loader.finish_load(con, res, status="failed")
        loader.finish_load(con, ca_res, status="failed")
        raise
    res.messages.append(ca_res.summary())
    return res


def fill_nse_rights(con, client: nse.NSEClient | None = None) -> loader.LoadResult:
    """Adjust for rights issues stored before we kept their issue price. Safe to run again.

    Reads only the daily file that first listed each one (its face value gives the issue price), then
    derives factors for those ex-dates. Prices are not reloaded.
    """
    client = client or nse.NSEClient()
    res = loader.start_load(con, "nse_rights_fill", {})
    try:
        for (d,) in con.execute(
                """SELECT DISTINCT CAST(known_on AS DATE) FROM corporate_actions WHERE exchange = ? AND amount IS NULL
                   AND action_type IN ('RIGHTS', 'OTHER') AND regexp_matches(upper(purpose), ?) ORDER BY 1""",
                [nse.EXCHANGE, ca.RIGHTS_LISTED]).fetchall():
            pr = client.pr_archive(d)
            if pr is None:
                res.messages.append(f"no file for {d}")
                continue
            df = nse.parse_pr_corporate_actions(pr)
            ca.load_corporate_actions(con, df[df["purpose"].str.upper().str.contains(ca.RIGHTS_LISTED)], nse.EXCHANGE, res,
                                      nse.publish_time(d))
        for (ex,) in con.execute("SELECT DISTINCT ex_date FROM corporate_actions WHERE exchange = ? AND action_type = 'RIGHTS' "
                                 "AND amount IS NOT NULL ORDER BY 1", [nse.EXCHANGE]).fetchall():
            ca.derive_adjustments(con, nse.EXCHANGE, ex, ex, res, nse.publish_time)
        loader.finish_load(con, res)
    except Exception as e:
        res.messages.append(f"failed: {e}")
        loader.finish_load(con, res, status="failed")
        raise
    return res


def ingest_nse_indices(con, start: date, end: date, client: nse.NSEClient | None = None) -> loader.LoadResult:
    client = client or nse.NSEClient()
    res = loader.start_load(con, "nse_index_close", {"start": start, "end": end})
    try:
        for d in nse.calendar_days(start, end):
            data = client.index_close(d)
            if data is None:
                continue
            loader.load_index_levels(con, nse.parse_index_close(data), nse.EXCHANGE, res, nse.publish_time)
        loader.finish_load(con, res)
    except Exception as e:
        res.messages.append(f"failed: {e}")
        loader.finish_load(con, res, status="failed")
        raise
    return res


def ingest_nifty500(con, client: nse.NSEClient | None = None) -> loader.LoadResult:
    client = client or nse.NSEClient()
    res = loader.start_load(con, "nse_nifty500_members", {})
    data = client.nifty500()
    if data is None:
        res.messages.append("constituent file not found")
        loader.finish_load(con, res, status="failed")
        return res
    loader.load_index_members(con, nse.parse_index_constituents(data), "Nifty 500", nse.EXCHANGE, res)
    loader.finish_load(con, res)
    return res


def ingest_fx(con, pair: str = "USDINR") -> loader.LoadResult:
    res = loader.start_load(con, f"fred_{pair.lower()}", {"pair": pair})
    df = fred.parse_fred_csv(fred.fetch(pair))
    loader.load_fx(con, df, pair, fred.SOURCE, res, fred.PUBLISH_LAG)
    loader.finish_load(con, res)
    return res


def ingest_driver_series(con, start: date = date(2015, 1, 1)) -> loader.LoadResult:
    """The daily FRED series behind the graph's drivers. One that fails is reported; the rest still load."""
    res = loader.start_load(con, "fred_drivers", {"series": list(fred.DRIVER_SERIES)})
    failed = 0
    for sid, (_, lag) in fred.DRIVER_SERIES.items():
        try:
            df = fred.parse_fred_csv(fred.fetch_series(sid))
            loader.load_driver_series(con, df[df["rate_date"] >= start], sid, fred.SOURCE, res, timedelta(days=lag))
        except Exception as e:  # noqa: BLE001
            failed += 1
            res.messages.append(f"{sid} failed: {e.__class__.__name__}: {str(e)[:120]}")
    loader.finish_load(con, res, **({"status": "failed"} if failed == len(fred.DRIVER_SERIES) else {}))
    return res


# ---------------------------------------------------------------------------- US (Alpaca, Massive, EDGAR)

def _us_reference(con):
    import pandas as pd
    ref = con.execute("SELECT * EXCLUDE (known_on) FROM us_tickers").df()
    if ref.empty:
        raise RuntimeError("no US reference list yet; run `ra load us-reference` first")
    return ref


def ingest_us_reference(con, client=None, include_delisted: bool = True) -> loader.LoadResult:
    """Ticker list with FIGI/CIK/type. Replaces the stored list (it is a snapshot, not history).
    Delisted tickers are included so backfills are not limited to today's survivors."""
    from research_agent.adapters import massive
    from research_agent.db import run, utcnow

    client = client or massive.MassiveClient()
    res = loader.start_load(con, "massive_tickers", {"include_delisted": include_delisted})
    frames = [massive.parse_tickers(client.tickers(active=True))]
    if include_delisted:
        frames.append(massive.parse_tickers(client.tickers(active=False)))
    import pandas as pd
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "composite_figi", "delisted_utc"])
    df["known_on"] = utcnow()
    run(con, "DELETE FROM us_tickers")
    con.register("ref_df", df)
    run(con, "INSERT INTO us_tickers SELECT * FROM ref_df")
    con.unregister("ref_df")
    res.rows_in = res.rows_new = len(df)
    res.messages.append(f"{int(df['active'].fillna(False).sum())} active, "
                        f"{int((~df['active'].fillna(False).astype(bool)).sum())} delisted")
    loader.finish_load(con, res)
    return res


def ingest_us_equities(con, start: date, end: date, client=None) -> loader.LoadResult:
    """Daily summaries (one call per day), then splits and dividends, then adjustment factors."""
    from research_agent.adapters import massive

    client = client or massive.MassiveClient()
    ref = _us_reference(con)
    res = loader.start_load(con, "massive_daily", {"start": start, "end": end})
    ca_res = loader.start_load(con, "massive_corporate_actions", {"start": start, "end": end})
    days = 0
    try:
        for d in massive.weekdays(start, end):
            data = client.grouped_daily(d)
            if data is None:
                log.info("no US data for %s (holiday?)", d)
                continue
            df = loader.drop_rows_from_other_vendors(con, massive.parse_grouped_daily(data, d, ref), massive.EXCHANGE,
                                                     "massive")
            days += 1
            if df.empty:
                continue
            loader.load_equity_eod(con, df, massive.EXCHANGE, res, massive.publish_time)
            log.info("%s: %d US securities", d, len(df))
        res.messages.append(f"{days} trading days")
        ca.load_parsed_actions(con, massive.parse_splits(client.splits(start, end)), massive.EXCHANGE,
                               ca_res, massive.publish_time)
        ca.load_parsed_actions(con, massive.parse_dividends(client.dividends(start, end)), massive.EXCHANGE,
                               ca_res, massive.publish_time)
        if getattr(ca_res, "ca_unknown_symbols", 0):
            ca_res.messages.append(f"{ca_res.ca_unknown_symbols} actions for tickers not in price history skipped")
        ca.derive_adjustments(con, massive.EXCHANGE, start, end, res, massive.publish_time)
        if getattr(res, "unconfirmed_actions", 0):
            res.messages.append(f"{res.unconfirmed_actions} listed splits not applied: no matching price gap")
        loader.finish_load(con, ca_res)
        loader.finish_load(con, res)
    except Exception as e:
        res.messages.append(f"failed: {e}")
        loader.finish_load(con, res, status="failed")
        loader.finish_load(con, ca_res, status="failed")
        raise
    res.messages.append(ca_res.summary())
    return res


def us_price_vendors() -> list[str]:
    """Usable US price vendors, preferred first: Alpaca, then Massive as the backup."""
    from research_agent.adapters import alpaca
    from research_agent.health import apis

    have = [("alpaca", alpaca.has_key()),
            ("massive", bool(os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")))]
    return [v for v, ok in have if ok and not apis.blocked(v)]


def ingest_us_prices(con, start: date, end: date) -> loader.LoadResult:
    """US days from the preferred vendor; the next one takes over if it fails."""
    jobs = {"alpaca": ingest_us_equities_alpaca, "massive": ingest_us_equities}
    vendors = us_price_vendors()
    if not vendors:
        raise RuntimeError("no US price source: set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY (or MASSIVE_API_KEY), "
                           "or switch one on under Health > APIs")
    failed = []
    for i, v in enumerate(vendors):
        try:
            res = jobs[v](con, start, end)
            res.messages += failed
            return res
        except Exception as e:  # noqa: BLE001 - any failure hands over to the backup
            if i == len(vendors) - 1:
                raise
            log.warning("US prices from %s failed, trying %s: %s", v, vendors[i + 1], e)
            failed.append(f"{v} failed first: {str(e)[:200]}")
    raise AssertionError("unreachable")


def ingest_us_equities_alpaca(con, start: date, end: date, client=None, now: datetime | None = None,
                              window_days: int = 31) -> loader.LoadResult:
    """Alpaca daily bars in month-sized windows, then splits and dividends, then factors.
    Only finished days are loaded; days Massive already filled are kept as they are."""
    from research_agent.adapters import alpaca
    from research_agent.markets import publish_time_utc

    client = client or alpaca.AlpacaClient()
    ref = _us_reference(con)
    start, end = max(start, alpaca.FIRST_DAY), min(end, alpaca.last_complete_day(now))
    res = loader.start_load(con, "alpaca_daily", {"start": start, "end": end})
    ca_res = loader.start_load(con, "alpaca_corporate_actions", {"start": start, "end": end})

    def publish_time(d):
        return publish_time_utc("US", d, hours_after_close=4)

    days: set[date] = set()
    try:
        lo = start
        while lo <= end:
            hi = min(end, lo + timedelta(days=window_days - 1))
            frames = [alpaca.parse_daily_bars(client.daily_bars(list(g["ticker"]), lo, hi, asof), g, hi)
                      for asof, g in alpaca.listings(ref, lo, hi) if len(g)]
            df = alpaca.one_row_per_day(frames)
            if not df.empty:
                days |= set(df["trade_date"])
                df = loader.drop_rows_from_other_vendors(con, df, "US", "alpaca")
            if not df.empty:
                loader.load_equity_eod(con, df, "US", res, publish_time)
            log.info("%s to %s: %d US rows", lo, hi, len(df))
            lo = hi + timedelta(days=1)
        res.messages.append(f"{len(days)} trading days")
        if start <= end:
            # A split can be listed a few days late: look back a little on every load.
            since = start - timedelta(days=10)
            ca.load_parsed_actions(con, alpaca.parse_corporate_actions(client.corporate_actions(since, end)), "US",
                                   ca_res, publish_time)
            ca.derive_adjustments(con, "US", since, end, res, publish_time)
        if getattr(ca_res, "ca_unknown_symbols", 0):
            ca_res.messages.append(f"{ca_res.ca_unknown_symbols} actions for tickers not in price history skipped")
        if getattr(res, "unconfirmed_actions", 0):
            res.messages.append(f"{res.unconfirmed_actions} listed splits not applied: no matching price gap")
        loader.finish_load(con, ca_res)
        loader.finish_load(con, res)
    except Exception as e:
        res.messages.append(f"failed: {e}")
        loader.finish_load(con, res, status="failed")
        loader.finish_load(con, ca_res, status="failed")
        raise
    res.messages.append(ca_res.summary())
    return res


def fix_us_dividends(con, client=None) -> loader.LoadResult:
    """One-off: remove dividends Alpaca loads stored a second time (before `already_listed`).

    Every Alpaca dividend on a stock and ex-date that an earlier load had covered is taken out, then
    Alpaca's list for those dates goes through today's rule, which puts genuine extra payments back.
    """
    from research_agent.adapters import alpaca
    from research_agent.db import run
    from research_agent.markets import publish_time_utc

    twice = """SELECT c.rowid AS rid, c.security_id, c.ex_date FROM corporate_actions c JOIN load_log l USING (load_id)
               WHERE c.exchange = 'US' AND c.action_type = 'DIVIDEND' AND starts_with(c.load_id, 'alpaca_')
               AND EXISTS (SELECT 1 FROM corporate_actions o JOIN load_log ol ON ol.load_id = o.load_id
                           WHERE o.exchange = 'US' AND o.action_type = 'DIVIDEND' AND o.security_id = c.security_id
                           AND o.ex_date = c.ex_date AND ol.started_at < l.started_at)"""
    found = con.execute(twice).df()
    if found.empty:
        res = loader.start_load(con, "alpaca_dividend_fix", {})
        res.messages.append("no dividends recorded twice")
        loader.finish_load(con, res)
        return res
    lo, hi = pd.Timestamp(found["ex_date"].min()).date(), pd.Timestamp(found["ex_date"].max()).date()
    # Fetched before anything is removed, so a failed call leaves the table as it was.
    df = alpaca.parse_corporate_actions((client or alpaca.AlpacaClient()).corporate_actions(lo, hi))
    df = df[df["action_type"] == "DIVIDEND"]
    if df.empty:
        raise RuntimeError(f"Alpaca lists no dividends from {lo} to {hi}; nothing changed")
    run(con, "BEGIN")
    try:
        res = loader.start_load(con, "alpaca_dividend_fix", {"start": lo, "end": hi})
        run(con, f"DELETE FROM corporate_actions WHERE rowid IN (SELECT rid FROM ({twice}))")
        ca.load_parsed_actions(con, df, "US", res, lambda d: publish_time_utc("US", d, hours_after_close=4))
        res.messages.append(f"{len(found)} dividends removed, {res.rows_new} put back as separate payments")
        loader.finish_load(con, res)
        run(con, "COMMIT")
    except Exception:
        run(con, "ROLLBACK")
        raise
    return res


def ingest_nasdaq100(con, fetch=None) -> loader.LoadResult:
    """Nasdaq-100 membership snapshot from Nasdaq's public quote-list API."""
    from research_agent.adapters import nasdaq

    res = loader.start_load(con, "nasdaq100_members", {})
    df = nasdaq.parse_index_list((fetch or nasdaq.fetch_nasdaq100)())
    if df.empty:
        res.messages.append("no members parsed")
        loader.finish_load(con, res, status="failed")
        return res
    loader.load_index_members(con, df, "Nasdaq-100", "US", res)
    loader.finish_load(con, res)
    return res


def ingest_us_filings(con, symbols: list[str], client=None) -> loader.LoadResult:
    """EDGAR filings for the given tickers (or index members). Safe to re-run."""
    from research_agent.adapters import edgar
    from research_agent.db import run_many

    client = client or edgar.EdgarClient()
    res = loader.start_load(con, "edgar_filings", {"symbols": symbols[:20], "n": len(symbols)})
    cik_by_sym = dict(con.execute(
        """SELECT s.value, c.value FROM security_ids s JOIN security_ids c
           ON c.security_id = s.security_id AND c.id_type = 'CIK' WHERE s.id_type = 'US'""").fetchall())
    sid_by_cik = dict(con.execute("SELECT value, security_id FROM security_ids WHERE id_type = 'CIK'").fetchall())
    missing = [s for s in symbols if s not in cik_by_sym]
    if missing:
        t = client.tickers()
        if t:
            m = edgar.parse_tickers(t)
            cik_by_sym.update({r.ticker: r.cik for r in m.itertuples() if r.ticker in missing})
    have = {a for (a,) in con.execute("SELECT accession FROM filings").fetchall()}
    no_cik = 0
    for sym in symbols:
        cik = cik_by_sym.get(sym)
        if not cik:
            no_cik += 1
            continue
        data = client.submissions(cik)
        if not data:
            continue
        df = edgar.parse_submissions(data)
        res.rows_in += len(df)
        rows = []
        for r in df.itertuples(index=False):
            if r.accession in have:
                continue
            have.add(r.accession)
            known = r.accepted_at or datetime.combine(r.filing_date, datetime.max.time())
            rows.append((r.accession, sid_by_cik.get(cik), cik, r.form, r.filing_date, r.accepted_at,
                         r.report_date if r.report_date and not pd.isna(r.report_date) else None,
                         r.items or None, r.primary_doc, known, res.load_id))
        run_many(con, "INSERT INTO filings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        res.rows_new += len(rows)
    if no_cik:
        res.messages.append(f"{no_cik} tickers without a CIK (ETFs and some ADRs have none)")
    loader.finish_load(con, res)
    return res
