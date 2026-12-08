"""event_study: abnormal returns around event dates, market model, trading days on the stock's exchange."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
from scipy import stats

from research_agent import markets
from research_agent.tools.common import (BENCHMARKS, ToolError, benchmark_series, price_series, resolve,
                                         rnd, to_asof, to_date, trading_days)

MIN_EST_FRACTION = 0.8
MAX_EVENT_ROWS = 25


def event_study(con, symbol: str, event_dates: list, pre: int = 5, post: int = 10,
                estimation_window: int = 120, gap: int = 10, exchange: str = "NSE",
                benchmark: str | None = None, after_close: bool = False, as_of=None) -> dict:
    """Market-model event study.

    Day 0 is the first trading day on or after each event date (the next one if
    after_close). Normal returns come from an OLS fit of stock on benchmark returns over
    `estimation_window` trading days ending `gap` days before the event window. Reports
    cumulative abnormal returns (CAR) per event and averaged, with t-statistics.
    """
    if not event_dates:
        raise ToolError("event_dates is empty")
    if pre < 0 or post < 0 or estimation_window < 20:
        raise ToolError("pre/post must be >= 0 and estimation_window >= 20")
    asof = to_asof(as_of)
    # Events may be dates or timestamps; a timestamp after the market's close moves day 0
    # to the next session (e.g. an 8-K accepted at 16:05 New York time).
    raw_events = sorted({str(d) for d in event_dates}, key=lambda x: pd.Timestamp(x))
    events = [to_date(pd.Timestamp(d)) for d in raw_events]
    bench = benchmark or BENCHMARKS.get(exchange)
    if not bench:
        raise ToolError(f"no default benchmark for {exchange}; pass benchmark")
    sid, sym, name = resolve(con, symbol, exchange, on=events[-1])

    # Calendar span generously covering estimation + event windows.
    lead_days = int((estimation_window + gap + pre) * 1.6) + 15
    span_start = events[0] - timedelta(days=lead_days)
    span_end = events[-1] + timedelta(days=int(post * 1.6) + 10)
    cal = trading_days(con, exchange, span_start, min(span_end, asof.date()))
    px = price_series(con, sid, exchange, span_start, span_end, asof)
    idx = benchmark_series(con, exchange, bench, span_start, span_end, asof)
    if px.empty or idx.empty or len(cal) == 0:
        raise ToolError("no price, benchmark or calendar data for the requested span")

    # Returns on the exchange calendar. A day the stock did not trade has no return;
    # the next traded day's return spans the gap, so the benchmark return is compounded to match.
    s = px["adj_close"].reindex(cal)
    m = idx.reindex(cal)
    r_s = s.pct_change(fill_method=None)
    m_ff = m.ffill()
    r_m = pd.Series(np.nan, index=cal)
    prev_i = None
    for i, d in enumerate(cal):
        if pd.notna(s.iloc[i]):
            if prev_i is not None and pd.notna(m_ff.iloc[prev_i]) and pd.notna(m_ff.iloc[i]):
                r_m.iloc[i] = m_ff.iloc[i] / m_ff.iloc[prev_i] - 1
                if i - prev_i > 1:
                    r_s.iloc[i] = s.iloc[i] / s.iloc[prev_i] - 1
            prev_i = i

    rows, car_paths = [], []
    skipped = []
    for raw, ev in zip(raw_events, events):
        pos = markets.event_day0(exchange, raw, cal)
        if after_close:
            pos += 1
        if pos >= len(cal):
            skipped.append({"date": str(ev), "reason": "after last loaded trading day"})
            continue
        w0, w1 = pos - pre, pos + post
        e1 = w0 - gap - 1
        e0 = e1 - estimation_window + 1
        if e0 < 0:
            skipped.append({"date": str(ev), "reason": "not enough history before event"})
            continue
        if w1 >= len(cal):
            skipped.append({"date": str(ev), "reason": "event window extends past loaded data"})
            continue
        est = pd.DataFrame({"s": r_s.iloc[e0:e1 + 1], "m": r_m.iloc[e0:e1 + 1]}).dropna()
        if len(est) < MIN_EST_FRACTION * estimation_window:
            skipped.append({"date": str(ev), "reason": f"only {len(est)} estimation returns"})
            continue
        slope, intercept, *_ = stats.linregress(est["m"], est["s"])
        resid = est["s"] - (intercept + slope * est["m"])
        sigma = resid.std(ddof=2)
        win = pd.DataFrame({"s": r_s.iloc[w0:w1 + 1], "m": r_m.iloc[w0:w1 + 1]})
        ar = win["s"] - (intercept + slope * win["m"])
        ar.index = range(-pre, post + 1)
        n_obs = int(ar.notna().sum())
        car = float(ar.sum(skipna=True))
        t = car / (sigma * np.sqrt(n_obs)) if sigma > 0 and n_obs else np.nan
        car_paths.append(ar.fillna(0).cumsum())
        rows.append({
            "event": raw, "day0": str(cal[pos].date()),
            "car": rnd(car), "t_stat": rnd(t, 2), "ar_day0": rnd(ar.get(0)),
            "alpha": rnd(intercept, 6), "beta": rnd(slope, 3), "resid_sd": rnd(sigma, 5),
            "window_returns": n_obs,
        })

    n = len(rows)
    out = {
        "tool": "event_study",
        "security": {"symbol": sym, "name": name, "exchange": exchange, "security_id": sid},
        "benchmark": bench, "as_of": str(asof),
        "window": {"pre": pre, "post": post, "estimation_window": estimation_window, "gap": gap,
                   "day0_rule": ("next trading day after event" if after_close else
                                "first session on/after the event; timestamps after the close roll to the next session")},
        "method": "market model OLS on daily simple returns; split/bonus adjusted; dividends excluded",
        "n_events": n, "n_skipped": len(skipped),
        "skipped": skipped[:10],
    }
    if n == 0:
        out["result"] = None
        return out
    cars = np.array([r["car"] for r in rows], dtype=float)
    path = pd.concat(car_paths, axis=1).mean(axis=1)
    summary = {
        "mean_car": rnd(cars.mean()),
        "median_car": rnd(float(np.median(cars))),
        "share_positive": rnd(float((cars > 0).mean()), 3),
        "mean_car_path": {str(k): rnd(path.loc[k]) for k in path.index
                          if k in (-pre, -1, 0, 1, 2, 5, post) and k in path.index},
    }
    if n >= 2:
        sd = cars.std(ddof=1)
        tcs = cars.mean() / (sd / np.sqrt(n)) if sd > 0 else np.nan
        summary["t_stat_cross_section"] = rnd(tcs, 2)
        summary["p_value"] = rnd(2 * stats.t.sf(abs(tcs), df=n - 1), 4) if np.isfinite(tcs) else None
    else:
        summary["t_stat_single_event"] = rows[0]["t_stat"]
    # Ties into the evidence-strength rubric in the design doc.
    summary["sample_note"] = ("fewer than 20 events: anecdotal under the evidence rubric" if n < 20
                              else "n >= 20; check out-of-sample before treating as strong (rubric needs n >= 30)"
                              if n < 30 else "n >= 30")
    out["result"] = summary
    out["events"] = rows[:MAX_EVENT_ROWS]
    if n > MAX_EVENT_ROWS:
        out["events_truncated"] = n - MAX_EVENT_ROWS
    return out
