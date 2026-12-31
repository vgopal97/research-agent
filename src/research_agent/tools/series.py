"""series_stats: any dated numbers against any others, whatever they measure.

A series is a listing's adjusted close or a value column of any table (a feed, a macro series, figures
copied out of a report). Series of different frequency are compared at the coarsest one."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from research_agent.tools.common import ToolError, price_series, resolve, rnd, to_asof, to_date

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,70}$")
STEPS = (("daily", 4, None), ("weekly", 10, "W-FRI"), ("monthly", 45, "ME"), ("quarterly", 120, "QE"),
         ("yearly", 10**6, "YE"))
MIN_CORR, MIN_LAGS, MAX_LAG = 8, 24, 3
MAX_SERIES = 4

TOOL = {
    "name": "series_stats",
    "description": "Statistics for 1-4 dated series from any source, and how they move together: a listing's price "
                   "(symbol + exchange) or a value column of any table (dataset + value + date, with where to pick "
                   "one series out of it). Gives each series' first and last value, change, range and recent values, "
                   "and for each pair the correlation of changes with its sample size, also with one leading the "
                   "other. Changes are fractions (0.042 = 4.2%). Series of different frequency are compared at the "
                   "coarsest one.",
    "input_schema": {"type": "object", "properties": {
        "series": {"type": "array", "minItems": 1, "maxItems": MAX_SERIES, "items": {
            "type": "object", "properties": {
                "name": {"type": "string", "description": "short label"},
                "symbol": {"type": "string"}, "exchange": {"type": "string", "enum": ["NSE", "US"]},
                "dataset": {"type": "string", "description": "table name from catalog_search"},
                "value": {"type": "string", "description": "its value column"},
                "date": {"type": "string", "description": "its date column"},
                "where": {"type": "object", "description": "column: value pairs that pick one series, e.g. "
                                                           '{"series_id": "DGS10"}',
                          "additionalProperties": {"type": ["string", "number"]}},
                "change": {"type": "string", "enum": ["percent", "difference"],
                           "description": "difference for rates and spreads; default percent"}},
            "additionalProperties": False}},
        "start": {"type": "string", "description": "YYYY-MM-DD"},
        "end": {"type": "string", "description": "YYYY-MM-DD"}},
        "required": ["series", "start", "end"], "additionalProperties": False},
}


def _columns(con, table: str) -> dict[str, str]:
    return dict(con.execute("SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ?",
                            [table]).fetchall())


def _from_table(con, ref: dict, start, end) -> pd.Series:
    ds, val, dat = (str(ref.get(k) or "") for k in ("dataset", "value", "date"))
    where = ref.get("where") or {}
    for x in (ds, val, dat, *where):
        if not IDENT.match(x):
            raise ToolError(f"{x!r} isn't a table or column name; a table series needs dataset, value and date")
    table = ds if ds.endswith("_latest") or not _columns(con, f"{ds}_latest") else f"{ds}_latest"
    cols = _columns(con, table)
    if not cols:
        raise ToolError(f"no table {ds}; try catalog_search")
    missing = [c for c in (val, dat, *where) if c not in cols]
    if missing:
        raise ToolError(f"{table} has no column {', '.join(missing)}; it has {', '.join(cols)}")
    cond = "".join(f' AND CAST("{c}" AS VARCHAR) = ?' for c in where)
    df = con.execute(f'SELECT TRY_CAST("{dat}" AS DATE) d, TRY_CAST("{val}" AS DOUBLE) v FROM "{table}" '
                     f'WHERE TRY_CAST("{dat}" AS DATE) BETWEEN ? AND ?{cond} ORDER BY 1',
                     [start, end, *(str(v) for v in where.values())]).df().dropna()
    if df.empty:
        raise ToolError(f"{table} has no rows for that between {start} and {end}")
    df = df.drop_duplicates()
    if df["d"].duplicated().any():
        others = [c for c, t in cols.items() if t == "VARCHAR" and c not in (*where, dat, "load_id")]
        raise ToolError(f"several values for one date in {table}: pick one series with where (columns: "
                        f"{', '.join(others) or 'none'})")
    return pd.Series(df["v"].to_numpy(), index=pd.to_datetime(df["d"]))


def _load(con, ref: dict, start, end, as_of) -> tuple[str, pd.Series]:
    if ref.get("symbol"):
        exch = ref.get("exchange") or "US"
        sid, sym, _ = resolve(con, ref["symbol"], exch, on=end)
        px = price_series(con, sid, exch, start, end, to_asof(as_of))
        if len(px) < 2:
            raise ToolError(f"no prices for {exch}:{sym} between {start} and {end}")
        return ref.get("name") or f"{exch}:{sym}", px["adj_close"]
    if as_of is not None:
        raise ToolError("a back-dated run can only compare listings")
    return ref.get("name") or " ".join([str(ref.get("dataset")), *map(str, (ref.get("where") or {}).values())]), \
        _from_table(con, ref, start, end)


def _step(s: pd.Series) -> int:
    if len(s) < 2:
        return 0
    gap = float(np.median(np.diff(s.index.values).astype("timedelta64[D]").astype(int)))
    return next(i for i, (_, most, _) in enumerate(STEPS) if gap <= most)


def _at(s: pd.Series, step: int) -> pd.Series:
    rule = STEPS[step][2]
    return s if rule is None else s.resample(rule).last().dropna()


def _corr(a: pd.Series, b: pd.Series) -> tuple[float | None, int]:
    both = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(both) < MIN_CORR or both.iloc[:, 0].std() == 0 or both.iloc[:, 1].std() == 0:
        return None, len(both)
    return rnd(float(both.iloc[:, 0].corr(both.iloc[:, 1])), 3), len(both)


def series_stats(con, series: list[dict], start, end, as_of=None) -> dict:
    start, end = to_date(start), to_date(end)
    if start is None or end is None or start >= end:
        raise ToolError("need start < end")
    if not 1 <= len(series) <= MAX_SERIES:
        raise ToolError(f"give 1 to {MAX_SERIES} series")
    loaded = [(*_load(con, r, start, end, as_of), r) for r in series]
    out = {"tool": "series_stats", "window": [str(start), str(end)], "series": []}
    for name, s, r in loaded:
        diff = r.get("change") == "difference" or bool((s <= 0).any())
        first, last = float(s.iloc[0]), float(s.iloc[-1])
        out["series"].append({
            "name": name, "frequency": STEPS[_step(s)][0], "observations": len(s),
            "first": {"date": str(s.index[0].date()), "value": rnd(first, 6)},
            "last": {"date": str(s.index[-1].date()), "value": rnd(last, 6)},
            "change": rnd(last - first if diff else last / first - 1), "change_is": "difference" if diff else "fraction",
            "low": {"date": str(s.idxmin().date()), "value": rnd(float(s.min()), 6)},
            "high": {"date": str(s.idxmax().date()), "value": rnd(float(s.max()), 6)},
            "recent": {str(d.date()): rnd(float(v), 6) for d, v in _at(s, max(_step(s), 2)).tail(8).items()}})
    if len(loaded) < 2:
        return out
    step = max(_step(s) for _, s, _ in loaded)
    moves = []
    if step == 0:                    # daily: only days every series has, so each change spans the same time
        common = pd.concat([s for _, s, _ in loaded], axis=1, join="inner").index
        aligned = [s.loc[common] for _, s, _ in loaded]
    else:
        aligned = [_at(s, step) for _, s, _ in loaded]
    for (_, _, r), s in zip(loaded, aligned):
        moves.append(s.diff().dropna() if r.get("change") == "difference" or (s <= 0).any() else s.pct_change().dropna())
    pairs = []
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            c, n = _corr(moves[i], moves[j])
            p = {"a": loaded[i][0], "b": loaded[j][0], "compared": STEPS[step][0], "correlation_of_changes": c, "n": n}
            if c is None:
                p["note"] = f"too few shared periods for a correlation (needs {MIN_CORR})"
            elif n >= MIN_LAGS:
                p["a_leads_b"] = {k: _corr(moves[i].shift(k), moves[j])[0] for k in range(1, MAX_LAG + 1)}
                p["b_leads_a"] = {k: _corr(moves[i], moves[j].shift(k))[0] for k in range(1, MAX_LAG + 1)}
            pairs.append(p)
    out["pairs"] = pairs
    out["note"] = "Moving together isn't cause; the best of several leads tried is partly luck."
    return out
