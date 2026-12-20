"""US adapter: Massive (formerly Polygon.io) REST API, parsed into the shared format.

Endpoints (free "Stocks Basic" plan: end-of-day data, 2 years of history, 5 calls/minute):
- Daily market summary, every US stock for one day in one call:
  GET /v2/aggs/grouped/locale/us/market/stocks/{date}?adjusted=false
- Reference tickers (type, primary exchange, CIK, composite FIGI):
  GET /v3/reference/tickers?market=stocks&active=true|false&limit=1000
- Splits:    GET /stocks/v1/splits     (split_from old shares -> split_to new shares)
- Dividends: GET /stocks/v1/dividends  (cash_amount per share on ex_dividend_date)

Configuration (environment): MASSIVE_API_KEY (or POLYGON_API_KEY), MASSIVE_BASE_URL
(default https://api.massive.com), MASSIVE_CALLS_PER_MIN (default 5).

Securities are keyed on the composite FIGI, which survives ticker changes; US tickers are
reused by unrelated companies, so a ticker is only the key when no FIGI exists.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import date, datetime, timedelta

import httpx
import pandas as pd

from research_agent import markets
from research_agent.health import apis

log = logging.getLogger(__name__)

EXCHANGE = "US"
CURRENCY = "USD"
# Common stock, ADRs and ETFs. Warrants, units, rights and preferreds are left out.
KEEP_TYPES = {"CS", "ADRC", "ETF"}
SOURCE = "massive"


def publish_time(d: date) -> datetime:
    # Basic plan end-of-day bars are available after the close; assume 4 hours later.
    return markets.publish_time_utc(EXCHANGE, d, hours_after_close=4)


class MissingKey(RuntimeError):
    pass


class MassiveClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 calls_per_min: float | None = None, timeout: float = 60.0):
        self.key = api_key or os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")
        if not self.key:
            raise MissingKey("set MASSIVE_API_KEY (free key from massive.com) to load US data")
        self.base = (base_url or os.environ.get("MASSIVE_BASE_URL") or "https://api.massive.com").rstrip("/")
        cpm = calls_per_min or float(os.environ.get("MASSIVE_CALLS_PER_MIN", "5"))
        self.min_interval = 60.0 / cpm + 0.2
        self._last = 0.0
        self.client = apis.client("massive", timeout=timeout, follow_redirects=True)

    def _get(self, url: str, params: dict | None = None) -> dict:
        # httpx replaces a URL's query with `params`, which would drop next_url's paging cursor:
        # merge the key (and any params) into the URL instead
        full = httpx.URL(url if url.startswith("http") else self.base + url)
        merged = dict(params or {})
        if "apiKey" not in full.params:
            merged["apiKey"] = self.key
        full = full.copy_merge_params(merged)
        for attempt in range(1, 6):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self.client.get(full)
            if r.status_code == 429:
                log.warning("rate limited; waiting 60s")
                time.sleep(60)
                continue
            if r.status_code >= 500 and attempt < 5:
                time.sleep(5 * attempt)
                continue
            if r.status_code in (401, 403):
                raise RuntimeError(f"Massive refused the request ({r.status_code}): {r.text[:200]}")
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"Massive request kept failing: {full.copy_remove_param('apiKey')}")

    def _paged(self, path: str, params: dict) -> list[dict]:
        out, data = [], self._get(path, params)
        out += data.get("results") or []
        while data.get("next_url"):
            data = self._get(data["next_url"])
            out += data.get("results") or []
        return out

    def grouped_daily(self, d: date) -> dict | None:
        data = self._get(f"/v2/aggs/grouped/locale/us/market/stocks/{d.isoformat()}", {"adjusted": "false"})
        return data if data.get("resultsCount") else None   # 0 results: market holiday or weekend

    def tickers(self, active: bool = True) -> list[dict]:
        return self._paged("/v3/reference/tickers", {"market": "stocks", "active": str(active).lower(), "limit": 1000})

    def splits(self, start: date, end: date) -> list[dict]:
        return self._paged("/stocks/v1/splits", {"execution_date.gte": start.isoformat(),
                                                  "execution_date.lte": end.isoformat(), "limit": 5000})

    def dividends(self, start: date, end: date) -> list[dict]:
        return self._paged("/stocks/v1/dividends", {"ex_dividend_date.gte": start.isoformat(),
                                                     "ex_dividend_date.lte": end.isoformat(), "limit": 5000})


# ---------------------------------------------------------------------------- parsing

def parse_tickers(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    for c in ("ticker", "name", "primary_exchange", "type", "cik", "composite_figi", "share_class_figi",
              "active", "delisted_utc", "currency_name"):
        if c not in df.columns:
            df[c] = None
    df = df[["ticker", "name", "primary_exchange", "type", "cik", "composite_figi", "share_class_figi",
             "active", "delisted_utc", "currency_name"]]
    df["cik"] = df["cik"].map(lambda x: str(int(x)).zfill(10) if pd.notna(x) and str(x).strip() else None)
    return df


def parse_grouped_daily(data: dict, d: date, reference: pd.DataFrame) -> pd.DataFrame:
    """Daily summary -> shared equity EOD format, limited to KEEP_TYPES in the reference list.

    `reference` comes from the stored ticker list (see load_reference); when a ticker
    appears there more than once (an old delisted company and a new one), the active,
    most recently listed row wins for current dates.
    """
    rows = pd.DataFrame(data.get("results") or [])
    if rows.empty:
        return pd.DataFrame()
    ref = reference.copy()
    ref = ref[ref["type"].isin(KEEP_TYPES)]
    # A ticker can belong to an old, since-delisted company and later to a new one. On date d
    # the listing that was delisted on or after d is the one that traded; otherwise the active one.
    ref["_del"] = pd.to_datetime(ref["delisted_utc"], errors="coerce", utc=True)
    active = ref["active"].fillna(False).astype(bool)
    alive_old = (~active) & ref["_del"].notna() & (ref["_del"].dt.date >= d)
    ref = ref[active | alive_old]
    ref["_prio"] = alive_old[ref.index].astype(int)
    ref = ref.sort_values(["_prio", "_del"], na_position="first").drop_duplicates("ticker", keep="last")
    m = rows.merge(ref, left_on="T", right_on="ticker", how="inner")
    if "otc" in m.columns:
        m = m[m["otc"] != True]  # noqa: E712
    key = m["composite_figi"].where(m["composite_figi"].notna() & (m["composite_figi"] != ""), None)
    df = pd.DataFrame({
        "key": key.fillna(m["T"]),
        "key_type": key.notna().map({True: "FIGI", False: "TICKER"}),
        "symbol": m["T"],
        "name": m["name"],
        "series": m["type"],
        "trade_date": d,
        "open": m.get("o"), "high": m.get("h"), "low": m.get("l"), "close": m.get("c"),
        "prev_close": None,
        "volume": m.get("v"),
        "turnover": m.get("vw") * m.get("v") if "vw" in m.columns else None,
        "trades": m.get("n"),
        "currency": CURRENCY,
        "cik": m["cik"],
        "venue": m["primary_exchange"],
    })
    return df.reset_index(drop=True)


def parse_splits(results: list[dict]) -> pd.DataFrame:
    """-> symbol, ex_date, purpose, action_type, factor (price multiplier for earlier dates)."""
    out = []
    for r in results:
        f, t = r.get("split_from"), r.get("split_to")
        if not f or not t or not r.get("execution_date"):
            continue
        kind = r.get("adjustment_type") or ("reverse_split" if t < f else "forward_split")
        action = {"forward_split": "SPLIT", "reverse_split": "CONSOLIDATION", "stock_dividend": "BONUS"}.get(kind, "SPLIT")
        out.append({"symbol": r["ticker"], "ex_date": pd.Timestamp(r["execution_date"]).date(),
                    "record_date": None, "purpose": f"{kind.upper()} {f:g}->{t:g}",
                    "action_type": action, "factor": float(f) / float(t), "amount": None})
    return pd.DataFrame(out, columns=["symbol", "ex_date", "record_date", "purpose", "action_type", "factor", "amount"])


def parse_dividends(results: list[dict]) -> pd.DataFrame:
    out = []
    for r in results:
        if not r.get("ex_dividend_date"):
            continue
        amt = r.get("cash_amount")
        out.append({"symbol": r["ticker"], "ex_date": pd.Timestamp(r["ex_dividend_date"]).date(),
                    "record_date": pd.Timestamp(r["record_date"]).date() if r.get("record_date") else None,
                    "purpose": f"DIVIDEND {r.get('distribution_type') or ''} {amt} {r.get('currency') or ''}".strip(),
                    "action_type": "DIVIDEND", "factor": None, "amount": amt,
                    "declared": pd.Timestamp(r["declaration_date"]).date() if r.get("declaration_date") else None})
    return pd.DataFrame(out, columns=["symbol", "ex_date", "record_date", "purpose", "action_type", "factor",
                                      "amount", "declared"])


def weekdays(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)
