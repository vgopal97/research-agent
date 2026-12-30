"""Live prices (Upstox for NSE, Alpaca for the US) and the check of our NSE history against Upstox.

Live prices are read when asked for and never stored: the daily files stay the record.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from research_agent import markets
from research_agent.adapters import alpaca, upstox
from research_agent.health import apis
from research_agent.tools.common import ToolError, price_series, resolve, rnd

MAX_SYMBOLS = 20
RETURN_TOL = 0.02          # a daily move that differs by more than 2 points is reported

TOOL = {
    "name": "live_price",
    "description": "Latest traded price, today's open/high/low and the change from the previous close, for up to "
                   f"{MAX_SYMBOLS} stocks of one exchange. Use it only when the current price matters (the database "
                   "holds complete days up to the last close; use price_stats for history). US prices come from the "
                   "IEX exchange alone: quiet stocks can show an old trade, so check price_time.",
    "input_schema": {"type": "object", "properties": {
        "symbols": {"type": "array", "items": {"type": "string"}},
        "exchange": {"type": "string", "enum": ["NSE", "US"]}},
        "required": ["symbols", "exchange"], "additionalProperties": False}}
NAMES = (TOOL["name"],)
SERVICE = {"NSE": "upstox", "US": "alpaca"}


def available(exchange: str | None = None) -> bool:
    has = {"NSE": upstox.has_key, "US": alpaca.has_key}
    return any(has[x]() and not apis.blocked(SERVICE[x]) for x in ([exchange] if exchange else has))


def _isin(con, sid: int) -> str | None:
    r = con.execute("SELECT value FROM security_ids WHERE security_id = ? AND id_type = 'ISIN' "
                    "ORDER BY last_seen DESC, first_seen DESC LIMIT 1", [sid]).fetchall()
    return r[0][0] if r else None


def _local(ts, exchange: str) -> str | None:
    if not ts:
        return None
    t = pd.Timestamp(ts, unit="ms", tz="UTC") if isinstance(ts, (int, float)) else pd.Timestamp(ts)
    return t.tz_convert(ZoneInfo(markets.get(exchange)["tz"])).strftime("%Y-%m-%d %H:%M %Z")


def _day(ts, exchange: str) -> str | None:
    return (_local(ts, exchange) or "")[:10] or None


def _stored_close(con, sid: int, exchange: str, before: str | None) -> tuple[str, float] | None:
    """Our last stored close before a session, if it is recent enough to be the previous one."""
    if not before:
        return None
    day = date.fromisoformat(before)
    r = con.execute("SELECT trade_date, close FROM prices_latest WHERE security_id = ? AND exchange = ? "
                    "AND trade_date < ? AND trade_date >= ? ORDER BY trade_date DESC LIMIT 1",
                    [sid, exchange, day, day - timedelta(days=5)]).fetchall()
    return (str(r[0][0]), r[0][1]) if r else None


def _row(symbol, name, price, bar: dict, prev: tuple | None, extra: dict) -> dict:
    prev_date, prev_close = prev or (None, None)
    return {"symbol": symbol, "name": name, "price": price,
            "change_from_prev_close": rnd(price / prev_close - 1) if price and prev_close else None,
            "prev_close": prev_close, "prev_close_date": prev_date, **{k: bar.get(k) for k in ("open", "high", "low", "volume")}, **extra}


def live_price(con, symbols: list[str], exchange: str, client=None) -> dict:
    symbols = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if not symbols or len(symbols) > MAX_SYMBOLS:
        raise ToolError(f"give 1 to {MAX_SYMBOLS} symbols")
    if exchange not in SERVICE:
        raise ToolError("exchange must be NSE or US")
    if client is None and not available(exchange):
        raise ToolError(f"no live prices for {exchange}: {apis.label(SERVICE[exchange])} has no key or is switched off")
    known, missing = [], []
    for s in symbols:
        try:
            known.append(resolve(con, s, exchange))
        except ToolError:
            missing.append(s)
    rows = []
    if exchange == "NSE":
        isins = {sid: _isin(con, sid) for sid, _, _ in known}
        ask = [i for i in isins.values() if i]
        got = (client or upstox.UpstoxClient()).ohlc(ask) if ask else {}
        for sid, sym, name in known:
            q = got.get(isins[sid])
            if not q or q.get("last_price") is None:
                missing.append(sym)
                continue
            live, prev = q.get("live_ohlc") or {}, q.get("prev_ohlc") or {}
            session = _day(live.get("ts"), "NSE")
            # Upstox leaves the previous day empty after the close: use our own stored close then.
            before = ((_day(prev.get("ts"), "NSE"), prev["close"]) if prev.get("close")
                      else _stored_close(con, sid, "NSE", session))
            rows.append(_row(sym, name, q["last_price"], live, before, {"session_date": session}))
    else:
        got = (client or alpaca.AlpacaClient()).snapshots([s for _, s, _ in known]) if known else {}
        for _, sym, name in known:
            q = got.get(sym) or {}
            trade, day, prev = q.get("latestTrade") or {}, q.get("dailyBar") or {}, q.get("prevDailyBar") or {}
            if trade.get("p") is None:
                missing.append(sym)
                continue
            bar = {"open": day.get("o"), "high": day.get("h"), "low": day.get("l"), "volume": day.get("v")}
            session, traded = _day(day.get("t"), "US"), _day(trade.get("t"), "US")
            # Before the open the "daily bar" is still the last finished day, so that is the previous close.
            last = day if session and traded and session < traded else prev
            before = (_day(last.get("t"), "US"), last["c"]) if last.get("c") else None
            rows.append(_row(sym, name, trade["p"], bar, before,
                             {"price_time": _local(trade.get("t"), "US"), "session_date": session}))
    return {"tool": "live_price", "exchange": exchange, "currency": markets.get(exchange)["currency"],
            "asked_at": _local(datetime.now(timezone.utc), exchange),
            "source": "Upstox" if exchange == "NSE" else "Alpaca (IEX trades only; volume is IEX volume)",
            "prices": rows, "not_found": missing}


# ---- history check -------------------------------------------------------------------------------
def check_history(con, symbols: list[str], start: date, end: date, client=None, tol: float = RETURN_TOL) -> dict:
    """Compare our split/bonus-adjusted NSE closes with Upstox's adjusted candles, day by day.

    Returns are compared, not levels, so a different adjustment base doesn't matter. A single
    differing day usually means a corporate action one side has and the other doesn't.
    """
    client = client or upstox.UpstoxClient(min_interval=upstox.BULK_INTERVAL_S)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    out = {"window": f"{start} to {end}", "checked": 0, "clean": 0, "problems": [], "skipped": []}
    for s in symbols:
        try:
            sid, sym, _ = resolve(con, s, "NSE")
        except ToolError as e:
            out["skipped"].append(f"{s}: {e}")
            continue
        isin = _isin(con, sid)
        ours = price_series(con, sid, "NSE", start, end, now)
        if not isin or ours.empty:
            out["skipped"].append(f"{sym}: no prices of ours in the window")
            continue
        try:
            theirs = client.daily_candles(isin, start, end)
        except apis.ServiceDisabled:
            raise
        except RuntimeError as e:
            if "(401)" in str(e) or "(429)" in str(e):
                raise
            out["skipped"].append(f"{sym}: {e}")
            continue
        if theirs.empty:
            out["skipped"].append(f"{sym}: Upstox has no candles for {isin}")
            continue
        out["checked"] += 1
        both = ours.index.intersection(theirs.index)
        a, b = ours.loc[both, "adj_close"].pct_change(), theirs.loc[both, "close"].pct_change()
        diff = (a - b).abs()
        moves = [{"date": str(d.date()), "ours": rnd(a[d]), "upstox": rnd(b[d])}
                 for d in diff.index[np.asarray(diff > tol)]]
        # Upstox doesn't adjust for rights issues: where it shows our raw move on one, that is expected.
        rights = [r[0] for r in con.execute("SELECT ex_date FROM corporate_actions WHERE security_id = ? AND exchange = 'NSE' "
                                            "AND action_type = 'RIGHTS'", [sid]).fetchall()]
        ex_days = {ours.index[i] for i in ours.index.searchsorted(pd.to_datetime(rights)) if i < len(ours)}
        raw = ours.loc[both, "close"].pct_change()
        expected = {str(d.date()) for d in ex_days if d in raw.index and abs(raw[d] - b[d]) <= tol}
        moves = [m for m in moves if m["date"] not in expected]
        # Only days inside both histories: a later listing or load start is not a gap.
        lo, hi = max(ours.index[0], theirs.index[0]), min(ours.index[-1], theirs.index[-1])
        gaps = [str(d.date()) for d in theirs.index.difference(ours.index) if lo <= d <= hi]
        extra = [str(d.date()) for d in ours.index.difference(theirs.index) if lo <= d <= hi]
        if moves or gaps or extra:
            out["problems"].append({"symbol": sym, "moves_differ": moves[:10], "n_moves_differ": len(moves),
                                    "days_we_lack": gaps[:10], "n_days_we_lack": len(gaps),
                                    "days_upstox_lacks": extra[:10], "n_days_upstox_lacks": len(extra)})
        else:
            out["clean"] += 1
    return out


# ---- key test ------------------------------------------------------------------------------------
def test_sources(alpaca_client=None, upstox_client=None) -> list[dict]:
    """Try each thing we use, with a few calls. Returns [{source, check, ok, detail}]."""
    out: list[dict] = []

    def attempt(source, check, fn):
        try:
            out.append({"source": source, "check": check, "ok": True, "detail": fn()})
        except Exception as e:  # noqa: BLE001 - the point is to report what fails
            out.append({"source": source, "check": check, "ok": False, "detail": str(e)[:300]})

    def need(x, what):
        if not x:
            raise RuntimeError(f"empty answer: {what}")
        return x

    today = date.today()
    if upstox_client or upstox.has_key():
        u = upstox_client or upstox.UpstoxClient()
        isin = "INE040A01034"      # HDFC Bank
        attempt("Upstox", "live price (HDFCBANK)",
                lambda: f"Rs {need(u.ohlc([isin]).get(isin), 'quote')['last_price']}")

        def candles(a, b):
            df = u.daily_candles(isin, a, b)
            need(len(df), "candles")
            return f"{len(df)} days, {df.index[0].date()} to {df.index[-1].date()}"

        attempt("Upstox", "recent daily candles", lambda: candles(today - timedelta(days=30), today))
        attempt("Upstox", "2016 daily candles", lambda: candles(date(2016, 1, 1), date(2016, 3, 31)))
        exp = upstox.token_expiry()
        if exp:
            out.append({"source": "Upstox", "check": "token expiry", "ok": exp > datetime.now(timezone.utc),
                        "detail": f"{exp:%Y-%m-%d}"})
    else:
        out.append({"source": "Upstox", "check": "key", "ok": False, "detail": f"{upstox.TOKEN_ENV} is not set"})
    if alpaca_client or alpaca.has_key():
        c = alpaca_client or alpaca.AlpacaClient()

        def bars(sym, a, b, asof=None):
            got = need(c.daily_bars([sym], a, b, asof).get(sym), "bars")
            return f"{len(got)} days, {got[0]['t'][:10]} to {got[-1]['t'][:10]}"

        attempt("Alpaca", "live price (AAPL, IEX)",
                lambda: f"$ {need(c.snapshots(['AAPL']).get('AAPL'), 'snapshot')['latestTrade']['p']}")
        attempt("Alpaca", "recent all-exchange daily bars", lambda: bars("AAPL", today - timedelta(days=10), today))
        attempt("Alpaca", "2016 daily bars", lambda: bars("AAPL", date(2016, 1, 4), date(2016, 3, 31)))
        attempt("Alpaca", "delisted stock (TWTR, 2022)",
                lambda: bars("TWTR", date(2022, 9, 1), date(2022, 10, 27), date(2022, 10, 26)))
        attempt("Alpaca", "splits and dividends", lambda: ", ".join(
            f"{len(v)} {k}" for k, v in need(c.corporate_actions(date(2024, 6, 3), date(2024, 6, 14)), "actions").items()))
        attempt("Alpaca", "news (Benzinga) on this plan", lambda: "{} articles".format(len(need(
            c.get("/v1beta1/news", {"symbols": "AAPL", "limit": 5}).get("news"), "news"))))
    else:
        out.append({"source": "Alpaca", "check": "keys", "ok": False,
                    "detail": f"{alpaca.KEY_ENV[0]} and {alpaca.SECRET_ENV[0]} are not both set"})
    return out
