"""FRED adapter for daily FX and the daily series behind the graph's drivers. DEXINUS = Indian rupees to one US dollar (noon NY buying rate).

FRED publishes the H.10 series with a lag of up to a week, so first versions are
treated as known 7 days after the rate date. That is conservative for backtests.
"""

from __future__ import annotations

import io
from datetime import timedelta

import pandas as pd

from research_agent.health import apis

SERIES = {"USDINR": "DEXINUS"}
# Daily series behind the graph's drivers: id -> (how a day's move is measured, days until published).
# "diff" for yields and spreads (percentage points), "log" for prices and index levels.
DRIVER_SERIES = {
    "DGS10": ("diff", 1), "DGS2": ("diff", 1), "T10YIE": ("diff", 1), "BAMLH0A0HYM2": ("diff", 1),
    "DCOILBRENTEU": ("log", 7), "DCOILWTICO": ("log", 7), "DHHNGSP": ("log", 7), "DTWEXBGS": ("log", 7),
    "VIXCLS": ("log", 1), "CBBTCUSD": ("log", 1),
}
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
PUBLISH_LAG = timedelta(days=7)
SOURCE = "FRED"


def parse_fred_csv(data: bytes) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(data), dtype=str)
    date_col = raw.columns[0]  # "DATE" or "observation_date"
    val_col = raw.columns[1]
    return pd.DataFrame({
        "rate_date": pd.to_datetime(raw[date_col]).dt.date,
        "rate": pd.to_numeric(raw[val_col], errors="coerce"),  # "." marks holidays
    }).dropna()


def fetch(pair: str = "USDINR") -> bytes:
    return fetch_series(SERIES[pair])


def fetch_series(series: str) -> bytes:
    with apis.client("fred", timeout=30, follow_redirects=True) as c:
        r = c.get(URL.format(series=series))
        r.raise_for_status()
        return r.content
