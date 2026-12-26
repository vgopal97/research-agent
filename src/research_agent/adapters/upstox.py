"""Upstox market data for NSE: live prices, and daily candles used to cross-check our history.

Endpoints (checked against the docs on 2026-12-26):
- Live and previous session OHLC, up to 500 stocks a call: GET /v3/market-quote/ohlc
- Daily candles from 2000, up to 10 years a call:
  GET /v3/historical-candle/{instrument}/days/1/{to}/{from}

Upstox adjusts its candles for corporate actions and drops delisted stocks, so NSE's own files
stay the stored history (raw prices, delisted stocks kept) and these candles are only compared
with it, never loaded over it.

Configuration (environment): UPSTOX_ANALYTICS_TOKEN, a free read-only token (account.upstox.com,
Developer Apps, Analytics tab). It can't place orders and lasts one year.
Limits: 50 calls a second, 500 a minute, 2,000 per 30 minutes.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from datetime import date, datetime, timezone
from urllib.parse import quote

import httpx
import pandas as pd

from research_agent.health import apis

log = logging.getLogger(__name__)

SOURCE = "upstox"
BASE_URL = "https://api.upstox.com"
TOKEN_ENV = "UPSTOX_ANALYTICS_TOKEN"
MAX_QUOTES = 500
BULK_INTERVAL_S = 0.95     # 2,000 calls per 30 minutes


class MissingKey(RuntimeError):
    pass


def has_key() -> bool:
    return bool(os.environ.get(TOKEN_ENV))


def token_expiry(token: str | None = None) -> datetime | None:
    """When the token runs out (it is a JWT with an `exp` field), or None if it doesn't say."""
    try:
        part = (token or os.environ[TOKEN_ENV]).split(".")[1]
        exp = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))["exp"]
        return datetime.fromtimestamp(int(exp), timezone.utc)
    except (KeyError, IndexError, ValueError, TypeError):
        return None


def instrument_key(isin: str) -> str:
    return f"NSE_EQ|{isin}"


class UpstoxClient:
    def __init__(self, token: str | None = None, min_interval: float = 0.15,
                 inner: httpx.BaseTransport | None = None, timeout: float = 30.0, sleep=time.sleep):
        token = token or os.environ.get(TOKEN_ENV)
        if not token:
            raise MissingKey(f"set {TOKEN_ENV} (Upstox Developer Apps, Analytics tab)")
        self.min_interval, self._last, self._sleep = min_interval, 0.0, sleep
        self.client = apis.client("upstox", inner, base_url=BASE_URL, timeout=timeout,
                                  headers={"Accept": "application/json", "Authorization": f"Bearer {token}"})

    def get(self, path: str, params: dict | None = None) -> dict:
        for attempt in range(1, 5):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            r = self.client.get(path, params=params)
            if r.status_code == 429 and attempt < 4:       # repeated breaches can suspend access
                log.warning("Upstox rate limit; waiting 60s")
                self._sleep(60)
                continue
            if r.status_code >= 500 and attempt < 4:
                self._sleep(3 * attempt)
                continue
            if r.status_code == 401:
                raise RuntimeError("Upstox refused the token (401): it lasts one year, so generate a new one "
                                   f"and set {TOKEN_ENV}")
            if r.status_code >= 400:
                raise RuntimeError(f"Upstox refused the request ({r.status_code}): {r.text[:200]}")
            return r.json().get("data") or {}
        raise RuntimeError(f"Upstox request kept failing: {path}")

    def ohlc(self, isins: list[str]) -> dict[str, dict]:
        """{isin: {last_price, live_ohlc, prev_ohlc}} for the current session."""
        out = {}
        for i in range(0, len(isins), MAX_QUOTES):
            data = self.get("/v3/market-quote/ohlc", {
                "instrument_key": ",".join(instrument_key(x) for x in isins[i:i + MAX_QUOTES]), "interval": "1d"})
            for v in data.values():               # keyed by symbol; the instrument is inside
                out[str(v.get("instrument_token", "")).split("|")[-1]] = v
        return out

    def daily_candles(self, isin: str, start: date, end: date) -> pd.DataFrame:
        """trade_date-indexed open/high/low/close/volume, adjusted by Upstox."""
        data = self.get(f"/v3/historical-candle/{quote(instrument_key(isin), safe='')}/days/1/{end}/{start}")
        rows = [c[:6] for c in data.get("candles") or []]
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df["trade_date"] = pd.to_datetime(df.pop("ts").astype(str).str[:10])
        return df.drop_duplicates("trade_date").set_index("trade_date").sort_index()
