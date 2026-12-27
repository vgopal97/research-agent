"""Which general drivers does a stock move with? Code only, on daily prices.

For each stock of an active topic and each driver with a daily series: does the driver's move explain the
stock's return on days when the overall market's move is already accounted for? A link is suggested (as
"proposed") only if the pattern
  - is very unlikely to be luck: 1% shared out over every series tried for the stock (Bonferroni), and
  - runs the same way in both halves of the history, each clear on its own.
It is a reason to look, not evidence: rounds still have to test it on something other than these prices.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from research_agent.adapters.fred import DRIVER_SERIES
from research_agent.graph import model as M
from research_agent.graph.core import E, LOG, Graph, GraphError, log_change
from research_agent.graph.seed import MACRO
from research_agent.state import schema as S
from research_agent.state.store import Store, utcnow
from research_agent.tools.common import BENCHMARKS, ToolError, benchmark_series, price_series, resolve

log = logging.getLogger(__name__)

MIN_DAYS = 120
OVERALL_P = 0.01
HALF_T = 1.65                  # each half alone: about 5% one way
OUTLIER = 0.01                 # the most extreme 1% on each side is pulled in, so one crash day can't decide
MAX_SUGGESTED = 5              # open suggestions per stock, from prices and filings together
EVERY = timedelta(days=7)


def _winsor(x: np.ndarray) -> np.ndarray:
    lo, hi = np.quantile(x, [OUTLIER, 1 - OUTLIER])
    return np.clip(x, lo, hi)


def partial(y: np.ndarray, mkt: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """(t, partial correlation) of x in y ~ 1 + mkt + x, with errors that allow for changing volatility."""
    X = np.column_stack([np.ones_like(mkt), mkt, x])
    n, k = X.shape
    inv = np.linalg.pinv(X.T @ X)
    b = inv @ X.T @ y
    e = y - X @ b
    cov = inv @ (X.T * e ** 2) @ X @ inv * n / (n - k)
    if cov[2, 2] <= 0:
        return 0.0, 0.0
    base = np.column_stack([np.ones_like(mkt), mkt])
    res = lambda v: v - base @ np.linalg.lstsq(base, v, rcond=None)[0]  # noqa: E731
    ry, rx = res(y), res(x)
    r = float(ry @ rx / math.sqrt((ry @ ry) * (rx @ rx))) if (rx @ rx) > 1e-18 and (ry @ ry) > 1e-18 else 0.0
    return float(b[2] / math.sqrt(cov[2, 2])), r


def _moves(values: pd.Series, days: pd.DatetimeIndex, kind: str, lag_days: int) -> pd.Series:
    """The driver's move between consecutive trading days of the stock. Days on which it has no new value
    are left out rather than counted as no move."""
    at = days - pd.Timedelta(days=lag_days)
    pos = values.index.searchsorted(at, side="right") - 1
    ok = pos >= 0
    v = np.where(ok, values.to_numpy()[np.maximum(pos, 0)], np.nan)
    if kind == "log":
        v = np.where(v > 0, v, np.nan)
        d = np.diff(np.log(v), prepend=np.nan)
    else:
        d = np.diff(v, prepend=np.nan)
    d[1:][np.diff(pos) == 0] = np.nan
    return pd.Series(d, index=days)


def screen(con, exchange: str, symbol: str, *, today: date | None = None, asof: datetime | None = None) -> dict:
    """Test every driver series against one stock. Read-only; returns what passed and what didn't."""
    end, asof = today or date.today(), asof or utcnow()
    start = date(2015, 1, 1)
    sid, sym, _ = resolve(con, symbol, exchange, on=end)
    px = price_series(con, sid, exchange, start, end, asof)
    out = {"stock": f"{exchange}:{sym}", "days": len(px), "market": BENCHMARKS[exchange], "tested": [], "passed": []}
    if len(px) < MIN_DAYS:
        return {**out, "note": f"only {len(px)} days of prices; needs {MIN_DAYS}"}
    mkt = benchmark_series(con, exchange, BENCHMARKS[exchange], start, end, asof)
    days = px.index.intersection(mkt.index)
    if len(days) < MIN_DAYS:
        return {**out, "note": f"only {len(days)} days shared with {BENCHMARKS[exchange]}"}
    base = pd.DataFrame({"y": np.log(px["adj_close"].loc[days]).diff(), "m": np.log(mkt.loc[days]).diff()})
    # India closes hours before the US-dated series do, so an NSE day is matched with the day before
    lag = 1 if exchange == "NSE" else 0
    rows = []
    for name, driver, sign, source, series in MACRO:
        if series not in DRIVER_SERIES:
            continue
        v = con.execute("SELECT obs_date, value FROM driver_series_latest WHERE series_id = ? ORDER BY obs_date",
                        [series]).df()
        if v.empty:
            continue
        s = pd.Series(v["value"].to_numpy(), index=pd.to_datetime(v["obs_date"]))
        d = base.assign(x=_moves(s, days, DRIVER_SERIES[series][0], lag)).dropna()
        if len(d) < MIN_DAYS or d["x"].std() == 0:
            continue
        y, m, x = (_winsor(d[c].to_numpy()) for c in ("y", "m", "x"))
        h = len(d) // 2
        t, r = partial(y, m, x)
        halves = [partial(y[:h], m[:h], x[:h])[0], partial(y[h:], m[h:], x[h:])[0]]
        rows.append({"indicator": name, "driver": driver, "series": series, "direction": int(math.copysign(1, t)) * sign,
                     "t": round(t, 2), "p": math.erfc(abs(t) / math.sqrt(2)), "halves": [round(z, 2) for z in halves],
                     "correlation": round(r, 2), "n": len(d), "from": str(d.index[0].date()), "to": str(d.index[-1].date())})
    for r in rows:
        bar = OVERALL_P / len(rows)
        steady = all(abs(z) >= HALF_T and z * r["t"] > 0 for z in r["halves"])
        r["why"] = "" if r["p"] < bar and steady else ("could be luck" if r["p"] >= bar else "not steady over time")
        r["p"] = float(f"{r['p']:.2g}")
    out["tested"] = sorted(rows, key=lambda r: -abs(r["t"]))
    best = {}
    for r in out["tested"]:
        if not r["why"]:
            best.setdefault(r["driver"], r)          # one per driver: its clearest series
    out["passed"] = list(best.values())
    return out


def strength(r: float) -> str:
    return "strong" if abs(r) >= 0.4 else "medium" if abs(r) >= 0.2 else "weak"


def open_suggestions(g: Graph, node_id: int) -> int:
    """Untested links to this company that code suggested."""
    with g.eng.connect() as c:
        return c.execute(select(func.count()).select_from(E).where(
            E.c.dst == node_id, E.c.status == "proposed", E.c.origin.in_(M.SCREENS))).scalar()


def suggest(store: Store, con, exchange: str, symbol: str, topic_id: int | None, **kw) -> dict:
    """Screen one stock and add what passed to the graph as proposed links."""
    g = Graph(store)
    res = screen(con, exchange, symbol, **kw)
    ticker = f"{exchange}:{symbol}"
    with g.eng.connect() as c:
        node = g._find(c, ticker, "company")
    if node is None:
        raise GraphError(f"{ticker} is not in the graph")
    room, res["added"] = MAX_SUGGESTED - open_suggestions(g, node["node_id"]), []
    for r in res["passed"]:
        if room <= 0:
            break
        note = (f"Price screen: moves with {r['indicator']} on days after removing {res['market']}'s move "
                f"(partial correlation {r['correlation']:+.2f}, t {r['t']:+.1f}, {r['n']} days {r['from']} to "
                f"{r['to']}, both halves agree)")
        p = g.propose_link(src_type="driver", src=r["driver"], rel="drives", dst_type="company", dst=ticker,
                           direction=M.direction_word(r["direction"]), strength=strength(r["correlation"]), note=note,
                           topic_id=topic_id, actor="code", origin="prices")
        if p.created:
            room -= 1
            res["added"].append(p.text)
    with g.eng.begin() as c:
        log_change(c, "code", "price_screen", node_id=node["node_id"], topic_id=topic_id,
                   detail=f"{ticker}: {len(res['tested'])} series tried, {len(res['passed'])} drivers passed, "
                          f"{len(res['added'])} links added" + (f"; {res['note']}" if res.get("note") else ""))
    return res


def topic_stocks(store: Store) -> list[tuple[str, str, int]]:
    """Each stock of the active topics once, with the first topic that has it."""
    out: dict[tuple[str, str], int] = {}
    for t in store.list_topics():
        if t["status"] == S.ACTIVE:
            for s in t["stocks"]:
                out.setdefault((s["exchange"], s["symbol"].upper()), t["topic_id"])
    return [(e, s, t) for (e, s), t in sorted(out.items())]


def last_at(g: Graph, node_id: int, action: str) -> datetime | None:
    with g.eng.connect() as c:
        return c.execute(select(func.max(LOG.c.at)).where(LOG.c.action == action, LOG.c.node_id == node_id)).scalar()


def step(store: Store, con, now: datetime, say) -> None:
    """Scheduler step: screen each topic stock weekly, new ones at once."""
    g = Graph(store)
    if g.empty() or not con.execute("SELECT count(*) FROM driver_series").fetchall()[0][0]:
        return
    for exchange, symbol, tid in topic_stocks(store):
        with g.eng.connect() as c:
            node = g._find(c, f"{exchange}:{symbol}", "company")
        if node is None:
            continue
        last = last_at(g, node["node_id"], "price_screen")
        if last is not None and now - last < EVERY:
            continue
        try:
            r = suggest(store, con, exchange, symbol, tid)
        except (ToolError, GraphError) as e:
            log.warning("price screen for %s:%s: %s", exchange, symbol, e)
            with g.eng.begin() as c:
                log_change(c, "code", "price_screen", node_id=node["node_id"], topic_id=tid, detail=f"not screened: {e}")
            continue
        if r["added"]:
            say(f"graph: {len(r['added'])} driver link(s) suggested for {exchange}:{symbol} from prices")
