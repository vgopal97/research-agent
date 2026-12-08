"""Shared helpers for research tools: identifier lookup and point-in-time series."""

from __future__ import annotations

import json
import re
from datetime import date, datetime

import duckdb
import numpy as np
import pandas as pd

from research_agent.db import utcnow

ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
BENCHMARKS = {"NSE": "Nifty 50", "US": "QQQ"}
CURRENCIES = {"NSE": "INR", "BSE": "INR", "US": "USD"}
TRADING_DAYS_PER_YEAR = 252


class ToolError(ValueError):
    """Raised for bad tool input; the message is returned to the model."""


def to_date(x) -> date | None:
    if x is None or isinstance(x, date) and not isinstance(x, datetime):
        return x
    return pd.Timestamp(x).date()


def to_asof(x) -> datetime:
    if x is None:
        return utcnow()
    ts = pd.Timestamp(x)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    # a bare date means "end of that day"
    if isinstance(x, (str, date)) and not isinstance(x, datetime) and len(str(x)) <= 10:
        ts = ts + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return ts.to_pydatetime()


def _first(cur):
    rows = cur.fetchall()
    return rows[0] if rows else None


def resolve(con: duckdb.DuckDBPyConnection, identifier: str, exchange: str = "NSE",
            on: date | None = None) -> tuple[int, str, str]:
    """ISIN or exchange symbol -> (security_id, symbol, name). Symbols resolve as of `on`."""
    ident = identifier.strip().upper()
    if ISIN_RE.match(ident):
        row = _first(con.execute("SELECT security_id FROM security_ids WHERE id_type = 'ISIN' AND value = ?",
                                 [ident]))
    else:
        on = on or date.max
        row = _first(con.execute(
            """SELECT security_id FROM security_ids WHERE id_type = ? AND value = ?
               ORDER BY (first_seen <= ? AND ? <= last_seen) DESC, last_seen DESC LIMIT 1""",
            [exchange, ident, on, on]))
    if row is None:
        raise ToolError(f"unknown security {identifier!r} on {exchange}. Try catalog_search or sql on security_ids.")
    sid = row[0]
    sym = _first(con.execute(
        "SELECT value FROM security_ids WHERE security_id = ? AND id_type = ? ORDER BY last_seen DESC LIMIT 1",
        [sid, exchange]))
    name = _first(con.execute("SELECT name FROM securities WHERE security_id = ?", [sid]))
    return sid, (sym[0] if sym else ident), (name[0] if name else "")


def price_series(con, security_id: int, exchange: str, start: date, end: date,
                 as_of: datetime) -> pd.DataFrame:
    """Daily rows as known at as_of, with split/bonus-adjusted columns (adj_close etc.)."""
    px = con.execute(
        """SELECT trade_date, open, high, low, close, volume, turnover FROM (
               SELECT *, row_number() OVER (PARTITION BY trade_date ORDER BY known_on DESC) rn
               FROM prices_daily
               WHERE security_id = ? AND exchange = ? AND trade_date BETWEEN ? AND ? AND known_on <= ?)
           WHERE rn = 1 ORDER BY trade_date""",
        [security_id, exchange, start, end, as_of]).df()
    if px.empty:
        return px
    adj = con.execute(
        """SELECT ex_date, factor FROM (
               SELECT *, row_number() OVER (PARTITION BY ex_date ORDER BY
                   CASE source WHEN 'manual' THEN 0 WHEN 'nse_bc' THEN 1 WHEN 'massive' THEN 1 WHEN 'demerger' THEN 2 ELSE 3 END, known_on DESC) rn
               FROM price_adjustments WHERE security_id = ? AND exchange = ? AND known_on <= ?)
           WHERE rn = 1 AND ex_date > ?""",
        [security_id, exchange, as_of, start]).df()
    px["trade_date"] = pd.to_datetime(px["trade_date"])
    mult = np.ones(len(px))
    for ex_date, factor in zip(pd.to_datetime(adj["ex_date"]), adj["factor"]):
        mult[px["trade_date"].values < np.datetime64(ex_date)] *= factor
    for c in ("open", "high", "low", "close"):
        px[f"adj_{c}"] = px[c] * mult
    px["adj_volume"] = px["volume"] / mult
    return px.set_index("trade_date")


def index_series(con, index_name: str, start: date, end: date, as_of: datetime) -> pd.Series:
    df = con.execute(
        """SELECT trade_date, close FROM (
               SELECT *, row_number() OVER (PARTITION BY trade_date ORDER BY known_on DESC) rn
               FROM index_levels WHERE lower(index_name) = lower(?) AND trade_date BETWEEN ? AND ?
                 AND known_on <= ?)
           WHERE rn = 1 ORDER BY trade_date""",
        [index_name, start, end, as_of]).df()
    if df.empty:
        return pd.Series(dtype=float)
    return df.set_index(pd.to_datetime(df["trade_date"]))["close"]


def trading_days(con, exchange: str, start: date, end: date) -> pd.DatetimeIndex:
    rows = con.execute("SELECT trade_date FROM trading_days WHERE exchange = ? AND trade_date BETWEEN ? AND ? "
                       "ORDER BY trade_date", [exchange, start, end]).fetchall()
    return pd.DatetimeIndex([r[0] for r in rows])


def rnd(x, n: int = 4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    if isinstance(x, (np.floating, float)):
        return round(float(x), n)
    if isinstance(x, np.integer):
        return int(x)
    return x


def to_json(obj) -> str:
    return json.dumps(obj, default=str, ensure_ascii=False)


def benchmark_series(con, exchange: str, name: str, start: date, end: date, as_of: datetime) -> pd.Series:
    """Benchmark closes: an index from index_levels (e.g. "Nifty 50"), else a security on the
    same exchange used as a benchmark (e.g. the QQQ or SPY ETF, split-adjusted)."""
    s = index_series(con, name, start, end, as_of)
    if not s.empty:
        return s
    try:
        sid, _, _ = resolve(con, name, exchange, on=end)
    except ToolError:
        return pd.Series(dtype=float)
    px = price_series(con, sid, exchange, start, end, as_of)
    return px["adj_close"] if not px.empty else pd.Series(dtype=float)
