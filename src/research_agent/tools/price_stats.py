"""price_stats: return, risk and liquidity for one stock over a window, versus its benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd

from research_agent.tools.common import (BENCHMARKS, CURRENCIES, TRADING_DAYS_PER_YEAR, ToolError,
                                         benchmark_series, price_series, resolve, rnd, to_asof, to_date,
                                         trading_days)


def price_stats(con, symbol: str, start, end, exchange: str = "NSE", benchmark: str | None = None,
                as_of=None) -> dict:
    """Split- and bonus-adjusted statistics from close to close.

    Returns are simple price returns (dividends not included). Volatility is annualised
    from daily log returns. Beta is estimated on daily simple returns against the benchmark.
    """
    start, end, asof = to_date(start), to_date(end), to_asof(as_of)
    if start is None or end is None or start >= end:
        raise ToolError("need start < end")
    sid, sym, name = resolve(con, symbol, exchange, on=end)
    px = price_series(con, sid, exchange, start, end, asof)
    if len(px) < 2:
        raise ToolError(f"fewer than 2 price rows for {sym} between {start} and {end} as of {asof:%Y-%m-%d}")

    close = px["adj_close"]
    rets = close.pct_change().dropna()
    logr = np.log(close).diff().dropna()
    running_max = close.cummax()
    drawdown = close / running_max - 1
    trough = drawdown.idxmin()
    peak = close.loc[:trough].idxmax()
    n_days = len(px)
    years = (px.index[-1] - px.index[0]).days / 365.25

    out = {
        "tool": "price_stats",
        "security": {"symbol": sym, "name": name, "exchange": exchange, "security_id": sid},
        "window": {"start": str(px.index[0].date()), "end": str(px.index[-1].date()),
                   "requested": [str(start), str(end)], "trading_days": n_days},
        "as_of": str(asof),
        "currency": CURRENCIES.get(exchange, "?"),
        "price_basis": "close-to-close, adjusted for splits/bonuses, excluding dividends",
        "first_close": rnd(close.iloc[0], 2),
        "last_close": rnd(close.iloc[-1], 2),
        "last_close_raw": rnd(px["close"].iloc[-1], 2),
        "total_return": rnd(close.iloc[-1] / close.iloc[0] - 1),
        "annualised_return": rnd((close.iloc[-1] / close.iloc[0]) ** (1 / years) - 1) if years >= 0.5 else None,
        "annualised_volatility": rnd(logr.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(logr) > 1 else None,
        "max_drawdown": rnd(drawdown.min()),
        "max_drawdown_peak": str(peak.date()),
        "max_drawdown_trough": str(trough.date()),
        "best_day": {"date": str(rets.idxmax().date()), "return": rnd(rets.max())} if len(rets) else None,
        "worst_day": {"date": str(rets.idxmin().date()), "return": rnd(rets.min())} if len(rets) else None,
        "avg_daily_turnover": rnd(px["turnover"].mean(), 0),
        "median_daily_volume": rnd(float(px["volume"].median()), 0),
        "missing_trading_days": None,
    }

    cal = trading_days(con, exchange, px.index[0].date(), px.index[-1].date())
    if len(cal):
        out["missing_trading_days"] = int(len(cal.difference(px.index)))

    bench = benchmark or BENCHMARKS.get(exchange)
    if bench:
        b = benchmark_series(con, exchange, bench, start, end, asof)
        common = close.index.intersection(b.index)
        if len(common) >= 2:
            b = b.loc[common]
            s = close.loc[common]
            br = b.pct_change().dropna()
            sr = s.pct_change().dropna()
            bench_ret = b.iloc[-1] / b.iloc[0] - 1
            stock_ret = s.iloc[-1] / s.iloc[0] - 1
            out["benchmark"] = {
                "name": bench,
                "total_return": rnd(bench_ret),
                "excess_return": rnd(stock_ret - bench_ret),
                "beta": rnd(np.cov(sr, br, ddof=1)[0, 1] / np.var(br, ddof=1)) if len(br) >= 20 else None,
                "correlation": rnd(sr.corr(br)) if len(br) >= 20 else None,
                "days_used": len(common),
            }
        else:
            out["benchmark"] = {"name": bench, "error": "no overlapping benchmark data"}
    return out
