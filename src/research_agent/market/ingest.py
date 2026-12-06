"""Ingest jobs: fetch from a source, parse with its adapter, load through the shared loader.

These are the scheduled loads (no LLM). Each is safe to re-run over the same dates.
"""

from __future__ import annotations

import logging
from datetime import date

from research_agent.adapters import fred, nse
from research_agent.market import corporate_actions as ca
from research_agent.market import loader

log = logging.getLogger(__name__)


def ingest_nse_equities(con, start: date, end: date, client: nse.NSEClient | None = None) -> loader.LoadResult:
    """Prices, then the day's corporate-action list, then adjustment factors for the range."""
    client = client or nse.NSEClient()
    res = loader.start_load(con, "nse_bhavcopy", {"start": start, "end": end})
    ca_res = loader.start_load(con, "nse_corporate_actions", {"start": start, "end": end})
    days_found, pr_missing = 0, 0
    try:
        for d in nse.weekdays(start, end):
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
                ca.load_corporate_actions(con, nse.parse_pr_corporate_actions(pr), nse.EXCHANGE, ca_res,
                                          nse.publish_time(d))
            log.info("%s: %d stocks", d, len(df))
        res.messages.append(f"{days_found} trading days")
        if getattr(ca_res, "ca_unknown_symbols", 0):
            ca_res.messages.append(f"{ca_res.ca_unknown_symbols} listings for symbols not in price history skipped")
        if pr_missing:
            ca_res.messages.append(f"corporate-action file missing for {pr_missing} trading days")
        ca.derive_adjustments(con, nse.EXCHANGE, start, end, res, nse.publish_time)
        if getattr(res, "unconfirmed_actions", 0):
            res.messages.append(f"{res.unconfirmed_actions} listed splits/bonuses not applied: "
                                "prices on the listed ex-date show no such gap (see ra check)")
        loader.finish_load(con, ca_res)
        loader.finish_load(con, res)
    except Exception as e:
        res.messages.append(f"failed: {e}")
        loader.finish_load(con, res, status="failed")
        loader.finish_load(con, ca_res, status="failed")
        raise
    res.messages.append(ca_res.summary())
    return res


def ingest_nse_indices(con, start: date, end: date, client: nse.NSEClient | None = None) -> loader.LoadResult:
    client = client or nse.NSEClient()
    res = loader.start_load(con, "nse_index_close", {"start": start, "end": end})
    try:
        for d in nse.weekdays(start, end):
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
