"""Nasdaq-100 membership from Nasdaq's public quote-list API (used by nasdaq.com)."""

from __future__ import annotations

import pandas as pd

from research_agent.health import apis

NASDAQ100_URL = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com",
           "Referer": "https://www.nasdaq.com/"}


def fetch_nasdaq100() -> dict:
    with apis.client("nasdaq", headers=HEADERS, timeout=30, follow_redirects=True) as c:
        r = c.get(NASDAQ100_URL)
        r.raise_for_status()
        return r.json()


def _find_rows(obj):
    """The member list is a list of dicts with a 'symbol' key somewhere in the payload."""
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "symbol" in obj[0]:
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            found = _find_rows(v)
            if found:
                return found
    if isinstance(obj, list):
        for v in obj:
            found = _find_rows(v)
            if found:
                return found
    return None


def parse_index_list(data: dict) -> pd.DataFrame:
    rows = _find_rows(data) or []
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["key", "key_type", "symbol", "name", "industry"])
    sym = df["symbol"].astype(str).str.strip().str.upper()
    name = df["companyName"] if "companyName" in df.columns else df.get("name", sym)
    return pd.DataFrame({"key": sym, "key_type": "TICKER", "symbol": sym, "name": name,
                         "industry": df.get("sector")}).drop_duplicates("symbol").reset_index(drop=True)
