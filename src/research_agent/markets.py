"""Per-market rules in one place, so nothing above the adapters assumes one market.

Adapted from pattern-mining-agent's market registry (mcp_servers/markets.py): timezone,
regular-session close, currency and benchmarks per market.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

MARKETS = {
    "NSE": {
        "name": "India (NSE)",
        "tz": "Asia/Kolkata",
        "close": time(15, 30),
        "currency": "INR",
        "benchmark": "Nifty 50",
        "listed_source": "nse_bc",     # corporate-action list used for adjustments
        "infer_gaps": True,            # price bands make 25%+ gaps almost always corporate actions
    },
    "US": {
        "name": "US (Nasdaq / NYSE)",
        "tz": "America/New_York",
        "close": time(16, 0),
        "currency": "USD",
        "benchmark": "QQQ",            # Nasdaq-100 tracker; use SPY for the broad market
        "listed_source": "massive",
        "infer_gaps": False,           # no price bands; 50% news moves are real, the split list is complete
    },
}

# Sector gauges (SPDR sector ETFs), from pattern-mining-agent.
US_SECTOR_ETFS = {
    "Technology": "XLK", "Financials": "XLF", "Healthcare": "XLV", "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP", "Industrials": "XLI", "Energy": "XLE", "Utilities": "XLU",
    "Real Estate": "XLRE", "Materials": "XLB", "Communication Services": "XLC",
}
US_BENCHMARK_ETFS = {"QQQ": "Nasdaq-100", "SPY": "S&P 500", "IWM": "Russell 2000", **{v: k for k, v in US_SECTOR_ETFS.items()}}


def get(exchange: str) -> dict:
    try:
        return MARKETS[exchange.upper()]
    except KeyError:
        raise ValueError(f"unknown market {exchange!r}; known: {sorted(MARKETS)}") from None


def event_day0(exchange: str, when, trading_days: pd.DatetimeIndex) -> int:
    """Index in trading_days of the first session that could react to an event at `when`.

    A bare date means "during that day's session or before it". A timestamp after the
    regular close (in the market's own timezone) moves day 0 to the next session. Naive
    timestamps are read as market-local time; aware ones are converted.
    """
    ts = pd.Timestamp(when)
    d = ts.date()
    has_time = isinstance(when, datetime) or (isinstance(when, str) and len(when.strip()) > 10)
    if has_time:
        tz = ZoneInfo(get(exchange)["tz"])
        local = ts.tz_convert(tz) if ts.tzinfo else ts.tz_localize(tz)
        d = local.date()
        if local.time() >= get(exchange)["close"]:
            d = d + timedelta(days=1)
    return int(trading_days.searchsorted(pd.Timestamp(d)))


def publish_time_utc(exchange: str, d: date, hours_after_close: float = 4.0) -> datetime:
    """When a day's end-of-day data is reasonably available, as naive UTC."""
    tz = ZoneInfo(get(exchange)["tz"])
    local = datetime.combine(d, get(exchange)["close"], tzinfo=tz) + timedelta(hours=hours_after_close)
    return local.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)
