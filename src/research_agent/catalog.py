"""Dataset catalog: plain-language descriptions and synonyms for every dataset.

The research agent searches this with ``catalog_search`` before filing any data request.
Entries live in code so they are reviewed with the loaders that fill them.
"""

from __future__ import annotations

import duckdb

from research_agent.db import run

ENTRIES = [
    {
        "dataset": "prices_daily",
        "description": "End-of-day stock prices (open, high, low, close, previous close), volume, "
                       "turnover and number of trades for every listed equity. Raw, not adjusted "
                       "for splits or bonuses; use price_adjustments or the price tools for adjusted "
                       "series. Versioned by known_on.",
        "synonyms": "ohlc ohlcv eod bhavcopy quotes share price stock price daily candles volume "
                    "traded value turnover trades deliverable",
        "columns": "security_id, exchange, trade_date, series, open, high, low, close, prev_close, "
                   "volume, turnover, trades, currency, known_on, load_id",
        "grain": "one row per security per exchange per trading day per version",
        "source": "NSE CM bhavcopy (UDiFF format)",
        "markets": "NSE",
    },
    {
        "dataset": "price_adjustments",
        "description": "Price adjustment factors for splits, bonuses, consolidations and rights issues. Multiply raw "
                       "prices before ex_date by factor. Use price_adjustments_latest for the best "
                       "factor per ex-date. Dividends are not adjusted.",
        "synonyms": "split bonus consolidation adjustment factor ex-date face value adjusted price",
        "columns": "security_id, exchange, ex_date, factor, source (nse_bc, gap_inferred, manual), known_on",
        "grain": "one row per security per ex-date per source per version",
        "source": "NSE corporate-action list; large unexplained gaps inferred as a fallback",
        "markets": "NSE",
    },
    {
        "dataset": "corporate_actions",
        "description": "Corporate actions as announced by the exchange: bonus, stock split, "
                       "consolidation, dividend, rights, with ex-date and record date. amount is the cash "
                       "per share of a dividend or the issue price of a rights issue. "
                       "known_on is when the action first appeared in the exchange's list.",
        "synonyms": "dividend payout bonus split rights issue ex-date record date book closure "
                    "corporate announcement buyback",
        "columns": "security_id, exchange, ex_date, record_date, action_type, factor, amount, purpose, known_on",
        "grain": "one row per security per action",
        "source": "NSE daily PR archive (Bc file)",
        "markets": "NSE",
    },
    {
        "dataset": "index_levels",
        "description": "Daily index values (open, high, low, close) with index P/E, P/B and dividend "
                       "yield for all NSE indices, including Nifty 50, Nifty 500 and sector indices.",
        "synonyms": "benchmark nifty sensex sector index bank nifty nifty it valuation pe pb "
                    "dividend yield market index",
        "columns": "index_name, exchange, trade_date, open, high, low, close, pe, pb, div_yield, "
                   "known_on, load_id",
        "grain": "one row per index per trading day per version",
        "source": "NSE ind_close_all daily file",
        "markets": "NSE",
    },
    {
        "dataset": "index_members",
        "description": "Index constituents snapshots with industry classification, e.g. Nifty 500 "
                       "membership.",
        "synonyms": "constituents universe members nifty 500 list industry sector classification",
        "columns": "index_name, security_id, industry, known_on",
        "grain": "one row per index per member per snapshot",
        "source": "NSE index constituent lists",
        "markets": "NSE",
    },
    {
        "dataset": "securities",
        "description": "Stock master list: internal security_id and company name. Join "
                       "security_ids for ISIN, exchange symbols and SEC CIK.",
        "synonyms": "stock master company list universe instruments isin ticker symbol mapping",
        "columns": "security_id, name, created_at",
        "grain": "one row per security",
        "source": "built from exchange files",
        "markets": "NSE, US",
    },
    {
        "dataset": "security_ids",
        "description": "Identifiers for each security over time: ISIN, NSE symbol, BSE code, SEC CIK, "
                       "with the first and last date each was seen. Handles symbol and ISIN changes.",
        "synonyms": "isin ticker symbol cik scrip code identifier mapping rename",
        "columns": "security_id, id_type, value, first_seen, last_seen",
        "grain": "one row per security per identifier",
        "source": "built from exchange files",
        "markets": "NSE, US",
    },
    {
        "dataset": "trading_days",
        "description": "Trading calendar per exchange: the days the exchange was open. Use it to "
                       "count trading days on the stock's own exchange.",
        "synonyms": "calendar holidays sessions business days market open",
        "columns": "exchange, trade_date",
        "grain": "one row per exchange per trading day",
        "source": "observed from exchange daily files",
        "markets": "NSE",
    },
    {
        "dataset": "fx_rates",
        "description": "Daily exchange rates. USDINR is rupees per US dollar. Use for explicit "
                       "currency conversion; never convert silently.",
        "synonyms": "currency forex exchange rate usd inr rupee dollar conversion",
        "columns": "pair, rate_date, rate, source, known_on",
        "grain": "one row per pair per day per version",
        "source": "FRED DEXINUS (noon New York buying rate)",
        "markets": "NSE, US",
    },
    {
        "dataset": "driver_series",
        "description": "Daily macro and market series behind the knowledge graph's drivers. series_id: DGS10 and "
                       "DGS2 (US Treasury yields, %), T10YIE (US 10-year breakeven inflation, %), BAMLH0A0HYM2 "
                       "(US high-yield spread, %), DCOILBRENTEU and DCOILWTICO (Brent, WTI, USD a barrel), DHHNGSP "
                       "(Henry Hub gas, USD per MMBtu), DTWEXBGS (broad US dollar index), VIXCLS (VIX), CBBTCUSD "
                       "(bitcoin in USD, every calendar day). Use the view driver_series_latest.",
        "synonyms": "interest rates treasury yield credit spread oil gas dollar vix volatility bitcoin btc macro driver",
        "columns": "series_id, obs_date, value, source, known_on",
        "grain": "one row per series per day per version",
        "source": "FRED",
        "markets": "NSE, US",
    },
    {
        "dataset": "linked_listings",
        "description": "Dual listings such as Indian stocks with US ADRs, with the share ratio.",
        "synonyms": "adr dual listing cross listing gdr depositary receipt",
        "columns": "security_id, linked_security_id, ratio, note",
        "grain": "one row per linked pair",
        "source": "manual",
        "markets": "NSE, US",
    },
]


ENTRIES += [
    {
        "dataset": "us_tickers",
        "description": "US ticker reference: company name, type (CS common stock, ADRC ADR, ETF), primary "
                       "exchange (XNAS Nasdaq, XNYS NYSE, ARCX), CIK and FIGI, including delisted tickers.",
        "synonyms": "nasdaq nyse listing ticker reference adr etf common stock delisted cik figi us universe",
        "columns": "ticker, name, primary_exchange, type, cik, composite_figi, share_class_figi, active, "
                   "delisted_utc, currency_name, known_on",
        "grain": "one row per ticker listing (snapshot)",
        "source": "Massive (formerly Polygon.io) reference tickers",
        "markets": "US",
    },
    {
        "dataset": "filings",
        "description": "SEC EDGAR filings for US companies: form type (8-K, 10-Q, 10-K, 4 insider trades, "
                       "13F), filing date, acceptance time in UTC, period, and 8-K item numbers (2.02 = "
                       "results of operations / earnings release). Use as event dates.",
        "synonyms": "sec edgar 8-k 10-q 10-k earnings release results announcement insider form 4 "
                    "13f institutional holdings filing events us",
        "columns": "accession, security_id, cik, form, filing_date, accepted_at, report_date, items, "
                   "primary_doc, known_on",
        "grain": "one row per filing",
        "source": "SEC EDGAR submissions API",
        "markets": "US",
    },
]
for _e in ENTRIES:
    if _e["dataset"] in ("prices_daily", "price_adjustments", "corporate_actions", "trading_days", "index_members"):
        _e["markets"] = "NSE, US"
        if _e["dataset"] == "prices_daily":
            _e["source"] = "NSE CM bhavcopy; US: Alpaca daily bars, Massive as backup (unadjusted, USD)"
            _e["synonyms"] += " nasdaq nyse us stocks etf qqq spy"
        if _e["dataset"] == "index_members":
            _e["description"] += " Also Nasdaq-100 membership for US."
            _e["synonyms"] += " nasdaq 100 ndx"


def seed_catalog(con: duckdb.DuckDBPyConnection) -> None:
    for e in ENTRIES:
        run(con, 
            """INSERT OR REPLACE INTO catalog
               (dataset, description, synonyms, columns, grain, source, markets, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, now())""",
            [e["dataset"], e["description"], e["synonyms"], e["columns"], e["grain"],
             e["source"], e["markets"]],
        )
