"""Market database: schema, connections, and point-in-time helpers.

Design rules (from the design doc):
- Only loading code writes. Research gets a read-only connection.
- Every fact row carries ``known_on``: when that version became known. Loads never
  overwrite; a correction is a new row with a later ``known_on``. Queries pass an
  ``as_of`` time so backtests never see future information.
- Tickers are never keys. ``security_id`` is internal; ISINs, NSE symbols, CIKs etc.
  live in ``security_ids`` with the dates they were seen.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import duckdb

DEFAULT_DB = Path(os.environ.get("RA_DB", "data/market.duckdb"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS securities (
    security_id  INTEGER PRIMARY KEY,
    name         VARCHAR,
    created_at   TIMESTAMP NOT NULL
);

-- Identifiers over time. id_type: ISIN, NSE (symbol), BSE (scrip code), CIK, ...
CREATE TABLE IF NOT EXISTS security_ids (
    security_id  INTEGER NOT NULL,
    id_type      VARCHAR NOT NULL,
    value        VARCHAR NOT NULL,
    first_seen   DATE NOT NULL,
    last_seen    DATE NOT NULL,
    PRIMARY KEY (security_id, id_type, value)
);

-- Dual listings (e.g. Infosys on NSE and its NYSE ADR), with the share ratio.
CREATE TABLE IF NOT EXISTS linked_listings (
    security_id        INTEGER NOT NULL,
    linked_security_id INTEGER NOT NULL,
    ratio              DOUBLE NOT NULL,  -- local shares per linked share
    note               VARCHAR,
    PRIMARY KEY (security_id, linked_security_id)
);

CREATE TABLE IF NOT EXISTS trading_days (
    exchange    VARCHAR NOT NULL,
    trade_date  DATE NOT NULL,
    PRIMARY KEY (exchange, trade_date)
);

-- Raw (unadjusted) end-of-day prices, versioned by known_on.
CREATE TABLE IF NOT EXISTS prices_daily (
    security_id  INTEGER NOT NULL,
    exchange     VARCHAR NOT NULL,
    trade_date   DATE NOT NULL,
    series       VARCHAR,
    open         DOUBLE,
    high         DOUBLE,
    low          DOUBLE,
    close        DOUBLE NOT NULL,
    prev_close   DOUBLE,
    volume       BIGINT,
    turnover     DOUBLE,
    trades       BIGINT,
    currency     VARCHAR NOT NULL,
    known_on     TIMESTAMP NOT NULL,
    load_id      VARCHAR NOT NULL,
    PRIMARY KEY (security_id, exchange, trade_date, known_on)
);

-- Corporate actions as announced by the exchange (bonus, split, dividend, rights...).
CREATE TABLE IF NOT EXISTS corporate_actions (
    security_id  INTEGER NOT NULL,
    exchange     VARCHAR NOT NULL,
    ex_date      DATE NOT NULL,
    record_date  DATE,
    action_type  VARCHAR NOT NULL,   -- BONUS, SPLIT, CONSOLIDATION, DIVIDEND, RIGHTS, DEMERGER, OTHER
    factor       DOUBLE,             -- price factor for BONUS/SPLIT/CONSOLIDATION
    amount       DOUBLE,             -- cash per share for DIVIDEND, issue price for RIGHTS
    purpose      VARCHAR NOT NULL,   -- exchange's wording, kept for audit
    known_on     TIMESTAMP NOT NULL,
    load_id      VARCHAR NOT NULL
);

-- Price factors. Adjusted price on day d = raw price on d times the product of
-- factors for ex_date > d. Sources: nse_bc / massive (listed corporate actions; "massive" is the
-- label for every US vendor list, Alpaca included; corporate_actions.load_id names the vendor),
-- gap_inferred (large gap matching a common ratio), manual. Best source wins.
CREATE TABLE IF NOT EXISTS price_adjustments (
    security_id  INTEGER NOT NULL,
    exchange     VARCHAR NOT NULL,
    ex_date      DATE NOT NULL,
    factor       DOUBLE NOT NULL,
    source       VARCHAR NOT NULL,
    known_on     TIMESTAMP NOT NULL,
    PRIMARY KEY (security_id, exchange, ex_date, source, known_on)
);

CREATE TABLE IF NOT EXISTS index_levels (
    index_name   VARCHAR NOT NULL,
    exchange     VARCHAR NOT NULL,
    trade_date   DATE NOT NULL,
    open         DOUBLE,
    high         DOUBLE,
    low          DOUBLE,
    close        DOUBLE NOT NULL,
    pe           DOUBLE,
    pb           DOUBLE,
    div_yield    DOUBLE,
    known_on     TIMESTAMP NOT NULL,
    load_id      VARCHAR NOT NULL,
    PRIMARY KEY (index_name, trade_date, known_on)
);

-- Index membership snapshots (point in time).
CREATE TABLE IF NOT EXISTS index_members (
    index_name   VARCHAR NOT NULL,
    security_id  INTEGER NOT NULL,
    industry     VARCHAR,
    known_on     TIMESTAMP NOT NULL,
    PRIMARY KEY (index_name, security_id, known_on)
);

CREATE TABLE IF NOT EXISTS fx_rates (
    pair       VARCHAR NOT NULL,   -- e.g. USDINR = INR per 1 USD
    rate_date  DATE NOT NULL,
    rate       DOUBLE NOT NULL,
    source     VARCHAR NOT NULL,
    known_on   TIMESTAMP NOT NULL,
    PRIMARY KEY (pair, rate_date, known_on)
);

-- Daily series behind the knowledge graph's drivers (FRED ids: yields, oil, gas, dollar, VIX, bitcoin).
CREATE TABLE IF NOT EXISTS driver_series (
    series_id  VARCHAR NOT NULL,
    obs_date   DATE NOT NULL,
    value      DOUBLE NOT NULL,
    source     VARCHAR NOT NULL,
    known_on   TIMESTAMP NOT NULL,
    PRIMARY KEY (series_id, obs_date, known_on)
);

-- US reference list from the price vendor: maps tickers to FIGI, CIK, type, venue.
CREATE TABLE IF NOT EXISTS us_tickers (
    ticker            VARCHAR NOT NULL,
    name              VARCHAR,
    primary_exchange  VARCHAR,          -- XNAS (Nasdaq), XNYS (NYSE), ARCX, BATS, ...
    type              VARCHAR,          -- CS common stock, ADRC ADR, ETF, ...
    cik               VARCHAR,
    composite_figi    VARCHAR,
    share_class_figi  VARCHAR,
    active            BOOLEAN,
    delisted_utc      VARCHAR,
    currency_name     VARCHAR,
    known_on          TIMESTAMP NOT NULL
);

-- SEC filings (EDGAR), usable as event dates. accepted_at is UTC.
CREATE TABLE IF NOT EXISTS filings (
    accession     VARCHAR PRIMARY KEY,
    security_id   INTEGER,
    cik           VARCHAR NOT NULL,
    form          VARCHAR NOT NULL,
    filing_date   DATE NOT NULL,
    accepted_at   TIMESTAMP,
    report_date   DATE,
    items         VARCHAR,          -- 8-K item numbers, e.g. "2.02,9.01" (2.02 = results of operations)
    primary_doc   VARCHAR,
    known_on      TIMESTAMP NOT NULL,
    load_id       VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS catalog (
    dataset      VARCHAR PRIMARY KEY,
    description  VARCHAR NOT NULL,
    synonyms     VARCHAR,
    columns      VARCHAR,
    grain        VARCHAR,
    source       VARCHAR,
    markets      VARCHAR,
    updated_at   TIMESTAMP
);

CREATE TABLE IF NOT EXISTS load_log (
    load_id       VARCHAR PRIMARY KEY,
    source        VARCHAR NOT NULL,
    params        VARCHAR,
    started_at    TIMESTAMP NOT NULL,
    finished_at   TIMESTAMP,
    rows_in       BIGINT,
    rows_new      BIGINT,
    rows_changed  BIGINT,
    rows_rejected BIGINT,
    status        VARCHAR,
    message       VARCHAR
);

-- Latest known version of each row, for convenience. Tools use as-of queries instead.
CREATE OR REPLACE VIEW prices_latest AS
SELECT * EXCLUDE (rn) FROM (
    SELECT *, row_number() OVER (PARTITION BY security_id, exchange, trade_date ORDER BY known_on DESC) AS rn
    FROM prices_daily) WHERE rn = 1;

-- Best current factor per ex-date (source preference, then latest version).
CREATE OR REPLACE VIEW price_adjustments_latest AS
SELECT * EXCLUDE (rn) FROM (
    SELECT *, row_number() OVER (PARTITION BY security_id, exchange, ex_date
        ORDER BY CASE source WHEN 'manual' THEN 0 WHEN 'nse_bc' THEN 1 WHEN 'massive' THEN 1 WHEN 'demerger' THEN 2 ELSE 3 END, known_on DESC) AS rn
    FROM price_adjustments) WHERE rn = 1;

CREATE OR REPLACE VIEW index_levels_latest AS
SELECT * EXCLUDE (rn) FROM (
    SELECT *, row_number() OVER (PARTITION BY index_name, trade_date ORDER BY known_on DESC) AS rn
    FROM index_levels) WHERE rn = 1;

CREATE OR REPLACE VIEW fx_rates_latest AS
SELECT * EXCLUDE (rn) FROM (
    SELECT *, row_number() OVER (PARTITION BY pair, rate_date ORDER BY known_on DESC) AS rn
    FROM fx_rates) WHERE rn = 1;

CREATE OR REPLACE VIEW driver_series_latest AS
SELECT * EXCLUDE (rn) FROM (
    SELECT *, row_number() OVER (PARTITION BY series_id, obs_date ORDER BY known_on DESC) AS rn
    FROM driver_series) WHERE rn = 1;
"""


def run(con: duckdb.DuckDBPyConnection, sql: str, params=None) -> None:
    """Execute a statement and drain its result (DuckDB needs results finished before the next call)."""
    cur = con.execute(sql) if params is None else con.execute(sql, params)
    cur.fetchall()


def run_many(con: duckdb.DuckDBPyConnection, sql: str, rows) -> None:
    if rows:
        con.executemany(sql, rows).fetchall()


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def connect(path: Path | str = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    """Read-write connection for loading code. Creates the schema if needed."""
    path = Path(path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    run(con, SCHEMA)
    from research_agent.catalog import seed_catalog

    seed_catalog(con)
    return con


def connect_readonly(path: Path | str = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    """Connection for research code: no writes, no file or network access."""
    con = duckdb.connect(
        str(path),
        read_only=True,
        config={"enable_external_access": False, "autoinstall_known_extensions": False,
                "autoload_known_extensions": False},
    )
    try:
        run(con, "SET lock_configuration = true")
    except duckdb.InvalidInputException:
        pass  # already locked: same database file opened earlier in this process
    return con
