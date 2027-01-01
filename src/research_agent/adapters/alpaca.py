"""US adapter: Alpaca market data (free "Basic" plan), parsed into the shared format.

Endpoints (https://data.alpaca.markets; checked against the docs on 2026-12-26):
- Daily bars for many symbols:  GET /v2/stocks/bars   (all US exchanges, back to 2016)
- Splits, dividends, spin-offs: GET /v1/corporate-actions
- Live prices:                  GET /v2/stocks/snapshots   (IEX exchange only on the free plan)

The free plan allows 200 calls a minute, and all-exchange ("sip") data only once it is 15
minutes old. Bars come unadjusted; factors come from the corporate actions, as for Massive.

Alpaca has no FIGIs, so securities are keyed through the stored ticker list (us_tickers, from
Massive). A ticker means different companies at different times: each query says on which date
its tickers were valid (`asof`), and the listing decides the key.

Configuration (environment): ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY (Alpaca's own
APCA_API_KEY_ID / APCA_API_SECRET_KEY work too).
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import date, datetime, time as clock, timedelta, timezone
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from research_agent.adapters.massive import KEEP_TYPES
from research_agent.health import apis

log = logging.getLogger(__name__)

SOURCE = "alpaca"
BASE_URL = "https://data.alpaca.markets"
KEY_ENV = ("ALPACA_API_KEY_ID", "APCA_API_KEY_ID")
SECRET_ENV = ("ALPACA_API_SECRET_KEY", "APCA_API_SECRET_KEY")
ET = ZoneInfo("America/New_York")
FIRST_DAY = date(2016, 1, 1)
# Daily bars keep collecting volume until after-hours trading ends at 20:00 New York.
DAY_COMPLETE = clock(20, 15)
SIP_DELAY = timedelta(minutes=16)      # the free plan refuses all-exchange data under 15 minutes old
SYMBOLS_PER_CALL = 400                 # keeps the URL to about 2,500 characters
ACTION_LEAD_DAYS, ACTION_LAG_DAYS = 7, 60
_INVALID = re.compile(r"invalid symbol:?\s*\"?([A-Za-z0-9.\-/ ]+)", re.I)


class MissingKey(RuntimeError):
    pass


def _env(names: tuple[str, ...]) -> str | None:
    return next((os.environ[n] for n in names if os.environ.get(n)), None)


def has_key() -> bool:
    return bool(_env(KEY_ENV) and _env(SECRET_ENV))


def last_complete_day(now: datetime | None = None) -> date:
    """The newest date whose daily bar is final (weekends and holidays simply have no bars)."""
    local = (now or datetime.now(timezone.utc)).astimezone(ET)
    return local.date() if local.time() >= DAY_COMPLETE else local.date() - timedelta(days=1)


class AlpacaClient:
    def __init__(self, key: str | None = None, secret: str | None = None, calls_per_min: float = 190,
                 inner: httpx.BaseTransport | None = None, timeout: float = 60.0, sleep=time.sleep):
        key, secret = key or _env(KEY_ENV), secret or _env(SECRET_ENV)
        if not key or not secret:
            raise MissingKey("set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY (free account at alpaca.markets)")
        self.min_interval = 60.0 / calls_per_min
        self._last, self._sleep = 0.0, sleep
        self.client = apis.client("alpaca", inner, base_url=BASE_URL, timeout=timeout,
                                  headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    def get(self, path: str, params: dict) -> dict:
        for attempt in range(1, 6):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            r = self.client.get(path, params=params)
            if r.status_code == 429 and attempt < 5:
                log.warning("Alpaca rate limit; waiting 30s")
                self._sleep(30)
                continue
            if r.status_code >= 500 and attempt < 5:
                self._sleep(5 * attempt)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Alpaca refused {path} ({r.status_code}): {r.text[:200]}")
            return r.json()
        raise RuntimeError(f"Alpaca request kept failing: {path}")

    def daily_bars(self, symbols: list[str], start: date, end: date, asof: date | None = None,
                   now: datetime | None = None) -> dict[str, list[dict]]:
        """Unadjusted daily bars {symbol: [bar, ...]}. `asof`: the date on which these tickers
        named the companies meant. Tickers Alpaca doesn't accept are dropped."""
        now = now or datetime.now(timezone.utc)
        stop = min(datetime.combine(end, clock(23, 59), tzinfo=ET), now - SIP_DELAY)
        params = {"timeframe": "1Day", "start": start.isoformat(),
                  "end": stop.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "adjustment": "raw", "feed": "sip", "limit": 10000}
        if asof:
            params["asof"] = asof.isoformat()
        out: dict[str, list[dict]] = {}
        for i in range(0, len(symbols), SYMBOLS_PER_CALL):
            chunk, token = list(symbols[i:i + SYMBOLS_PER_CALL]), None
            while chunk:
                try:
                    data = self.get("/v2/stocks/bars", {**params, "symbols": ",".join(chunk),
                                                        **({"page_token": token} if token else {})})
                except RuntimeError as e:
                    bad = _INVALID.search(str(e))
                    if not bad or bad[1].strip() not in chunk:
                        raise
                    log.info("Alpaca doesn't know %s; skipped", bad[1].strip())
                    chunk.remove(bad[1].strip())
                    continue
                for sym, bars in (data.get("bars") or {}).items():
                    out.setdefault(sym, []).extend(bars)
                token = data.get("next_page_token")
                if not token:
                    break
        return out

    def corporate_actions(self, start: date, end: date) -> dict[str, list[dict]]:
        """Splits, stock and cash dividends and spin-offs with an ex-date in [start, end].
        The API filters on its processing date, often weeks after the ex-date, so ask wider."""
        params = {"types": "forward_split,reverse_split,stock_dividend,cash_dividend,spin_off", "limit": 1000,
                  "start": (start - timedelta(days=ACTION_LEAD_DAYS)).isoformat(),
                  "end": (end + timedelta(days=ACTION_LAG_DAYS)).isoformat()}
        out: dict[str, list[dict]] = {}
        token = None
        while True:
            data = self.get("/v1/corporate-actions", {**params, **({"page_token": token} if token else {})})
            for kind, rows in (data.get("corporate_actions") or {}).items():
                out.setdefault(kind, []).extend(
                    r for r in rows if start.isoformat() <= (r.get("ex_date") or "") <= end.isoformat())
            token = data.get("next_page_token")
            if not token:
                return out

    def snapshots(self, symbols: list[str]) -> dict[str, dict]:
        data = self.get("/v2/stocks/snapshots", {"symbols": ",".join(symbols), "feed": "iex"})
        return data.get("snapshots") or data


# ---------------------------------------------------------------------------- parsing

def listings(reference: pd.DataFrame, start: date, end: date) -> list[tuple[date | None, pd.DataFrame]]:
    """Which tickers to ask for in a window: [(asof, listings)], one group per delisting date.

    Active listings come first with asof None (their tickers are valid now). A ticker that was
    delisted or renamed inside or after the window is asked for as of the day before that.
    """
    ref = reference[reference["type"].isin(KEEP_TYPES)].copy()
    ref["_end"] = pd.to_datetime(ref["delisted_utc"], errors="coerce", utc=True).dt.date
    active = ref["active"].fillna(False).astype(bool)
    out = [(None, ref[active].assign(_end=None).drop_duplicates("ticker", keep="last"))]
    old = ref[~active & ref["_end"].notna()]
    old = old[old["_end"] >= start]
    for ended, g in old.groupby("_end", sort=True):
        out.append((ended - timedelta(days=1), g.drop_duplicates("ticker", keep="last")))
    return out


def parse_daily_bars(bars: dict[str, list[dict]], group: pd.DataFrame, last_day: date) -> pd.DataFrame:
    """Bars for one group of listings -> shared equity EOD format, up to last_day."""
    ref = {r.ticker: r for r in group.itertuples(index=False)}
    ends = dict(zip(group["ticker"], group["_end"]))
    rows = []
    for sym, items in bars.items():
        r = ref.get(sym)
        if r is None:
            continue
        ended = ends[sym] if isinstance(ends[sym], date) else None
        figi = r.composite_figi if isinstance(r.composite_figi, str) and r.composite_figi else None
        for b in items:
            d = pd.Timestamp(b["t"]).tz_convert(ET).date()
            if d > last_day or (ended and d > ended):
                continue
            rows.append({"key": figi or sym, "key_type": "FIGI" if figi else "TICKER", "symbol": sym, "name": r.name,
                         "series": r.type, "trade_date": d, "open": b["o"], "high": b["h"], "low": b["l"],
                         "close": b["c"], "prev_close": None, "volume": b["v"],
                         "turnover": b["vw"] * b["v"] if b.get("vw") is not None else None, "trades": b.get("n"),
                         "currency": "USD", "cik": r.cik, "venue": r.primary_exchange, "_end": ended or date.max})
    return pd.DataFrame(rows)


def one_row_per_day(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Join the groups. After a rename both tickers return the old days: keep the ticker in use then
    (the listing that ended soonest after the day)."""
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values("_end", kind="stable")
    return df.drop_duplicates(["key_type", "key", "trade_date"]).drop(columns="_end").reset_index(drop=True)


_COLS = ["symbol", "ex_date", "record_date", "purpose", "action_type", "factor", "amount"]


def parse_corporate_actions(data: dict[str, list[dict]]) -> pd.DataFrame:
    """-> the shape corporate_actions.load_parsed_actions takes."""
    out = []

    def add(r, symbol, purpose, kind, factor=None, amount=None):
        out.append({"symbol": symbol, "ex_date": date.fromisoformat(r["ex_date"]),
                    "record_date": date.fromisoformat(r["record_date"]) if r.get("record_date") else None,
                    "purpose": purpose, "action_type": kind, "factor": factor, "amount": amount})

    for kind, action in (("forward_splits", "SPLIT"), ("reverse_splits", "CONSOLIDATION")):
        for r in data.get(kind, []):
            old, new = float(r.get("old_rate") or 0), float(r.get("new_rate") or 0)
            if old > 0 and new > 0:
                add(r, r["symbol"], f"{kind[:-1].upper()} {old:g}->{new:g}", action, factor=old / new)
    for r in data.get("stock_dividends", []):
        # Shares held after the dividend per share before it: 1.05 for 5% (all 88 from 2016 to mid-2025 read
        # so, against prices). Under 1 can only be the new shares alone.
        rate = float(r.get("rate") or 0)
        if rate > 0 and rate != 1:
            add(r, r["symbol"], f"STOCK_DIVIDEND {rate:g}", "BONUS", factor=1 / (rate if rate > 1 else 1 + rate))
    for r in data.get("cash_dividends", []):
        amt = float(r.get("rate") or 0)
        if amt > 0:
            add(r, r["symbol"], f"DIVIDEND{' special' if r.get('special') else ''} {amt:g} USD", "DIVIDEND", amount=amt)
    for r in data.get("spin_offs", []):             # derive_adjustments takes the factor from the ex-date open
        add(r, r["source_symbol"], f"SPIN_OFF {r.get('new_symbol') or ''}".strip(), "DEMERGER")
    return pd.DataFrame(out, columns=_COLS)
