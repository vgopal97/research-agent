"""FRED adapter for daily FX. DEXINUS = Indian rupees to one US dollar (noon NY buying rate).

FRED publishes the H.10 series with a lag of up to a week, so first versions are
treated as known 7 days after the rate date. That is conservative for backtests.
"""

from __future__ import annotations

import io
from datetime import timedelta

import pandas as pd

from research_agent.health import apis

SERIES = {"USDINR": "DEXINUS"}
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
    with apis.client("fred", timeout=30, follow_redirects=True) as c:
        r = c.get(URL.format(series=SERIES[pair]))
        r.raise_for_status()
        return r.content
