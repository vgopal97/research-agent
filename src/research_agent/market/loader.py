"""Market-independent loading into the shared format.

Adapters turn exchange files into DataFrames in the shared format; everything here
works the same for any market. Loads are safe to repeat: unchanged rows are skipped,
changed rows become new versions, nothing is overwritten.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd

from research_agent.db import run, run_many, utcnow

# Columns every adapter must produce for end-of-day equity prices.
EQUITY_EOD_COLUMNS = [
    "key", "key_type", "symbol", "name", "series", "trade_date", "open", "high", "low", "close",
    "prev_close", "volume", "turnover", "trades", "currency",
]
VALUE_COLUMNS = ["series", "open", "high", "low", "close", "prev_close", "volume", "turnover", "trades"]

# How long a symbol can go unseen and still be matched to a new ISIN (ISIN changes on splits).
ISIN_CHANGE_MAX_GAP_DAYS = 10


@dataclass
class LoadResult:
    load_id: str
    source: str
    rows_in: int = 0
    rows_new: int = 0
    rows_changed: int = 0
    rows_rejected: int = 0
    adjustments: int = 0
    messages: list[str] = field(default_factory=list)

    def summary(self) -> str:
        msg = (f"{self.source}: {self.rows_in} rows in, {self.rows_new} new, "
               f"{self.rows_changed} changed, {self.rows_rejected} rejected")
        if self.adjustments:
            msg += f"; {self.adjustments} corporate-action adjustments recorded"
        return msg + ("; " + "; ".join(self.messages) if self.messages else "")


def start_load(con: duckdb.DuckDBPyConnection, source: str, params: dict) -> LoadResult:
    load_id = f"{source}-{uuid.uuid4().hex[:10]}"
    run(con, 
        "INSERT INTO load_log (load_id, source, params, started_at, status) VALUES (?, ?, ?, ?, 'running')",
        [load_id, source, json.dumps(params, default=str), utcnow()],
    )
    return LoadResult(load_id=load_id, source=source)


def finish_load(con: duckdb.DuckDBPyConnection, res: LoadResult, status: str = "ok") -> None:
    run(con, 
        """UPDATE load_log SET finished_at = ?, rows_in = ?, rows_new = ?, rows_changed = ?,
           rows_rejected = ?, status = ?, message = ? WHERE load_id = ?""",
        [utcnow(), res.rows_in, res.rows_new, res.rows_changed, res.rows_rejected, status,
         "; ".join(res.messages)[:2000], res.load_id],
    )


# ---------------------------------------------------------------------------- validation

def validate_eod(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into (good, rejected). Basic sanity only; outliers are flagged by checks."""
    tol = 1e-6
    key = df["key"].astype(str)
    bad = (
        df["close"].isna() | (df["close"] <= 0)
        | df["key"].isna() | (key.str.len() == 0)
        | ((df["key_type"] == "ISIN") & (key.str.len() != 12))
        | (df["high"].notna() & df["low"].notna() & (df["high"] + tol < df["low"]))
        | (df["high"].notna() & (df["close"] > df["high"] + tol))
        | (df["low"].notna() & (df["close"] + tol < df["low"]))
        | (df["volume"].fillna(0) < 0)
    )
    return df[~bad].copy(), df[bad].copy()


def with_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Adapters give each row a stable key: NSE uses ISIN; US uses the composite FIGI, which
    survives ticker changes. Older adapter output with only `isin` is accepted too."""
    if "key" not in df.columns:
        df = df.assign(key=df["isin"], key_type="ISIN")
    if "key_type" not in df.columns:
        df = df.assign(key_type="ISIN")
    return df


# Extra identifier columns an adapter may supply; stored in security_ids under these types.
EXTRA_ID_COLUMNS = {"cik": "CIK", "figi": "FIGI", "venue": "VENUE"}


# ---------------------------------------------------------------------------- securities

def resolve_securities(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, exchange: str) -> pd.Series:
    """Map each row's (key, symbol) to an internal security_id, creating securities as needed.

    Matching order: known key; else, for ISIN keys only, the same exchange symbol seen
    recently under an ISIN that is absent on this date (an ISIN change, common on NSE
    face-value splits); else new. US tickers are reused by unrelated companies, so a
    symbol alone never links two US keys. Returns security_ids aligned with df.index.
    """
    df = with_keys(df)
    key_map: dict[tuple[str, str], int] = {
        (t, v): sid for t, v, sid in con.execute(
            "SELECT id_type, value, security_id FROM security_ids").fetchall()}
    sym_rows = con.execute(
        "SELECT value, security_id, last_seen FROM security_ids WHERE id_type = ? ORDER BY last_seen",
        [exchange]).fetchall()
    sym_map: dict[str, tuple[int, date]] = {s: (sid, ls) for s, sid, ls in sym_rows}
    next_id = (con.execute("SELECT coalesce(max(security_id), 0) FROM securities").fetchall()[0][0]) + 1

    sid_keys: dict[int, set[tuple[str, str]]] = {}
    for k, sid in key_map.items():
        sid_keys.setdefault(sid, set()).add(k)

    new_securities: list[tuple[int, str]] = []
    ids_seen: dict[tuple[int, str, str], list[date]] = {}
    out = pd.Series(index=df.index, dtype="Int64")
    extras = [(c, t) for c, t in EXTRA_ID_COLUMNS.items() if c in df.columns]

    def seen(sid, id_type, value, d):
        e = ids_seen.setdefault((sid, id_type, value), [d, d])
        e[0], e[1] = min(e[0], d), max(e[1], d)

    for trade_date, day in df.sort_values("trade_date").groupby("trade_date", sort=True):
        keys_today = set(zip(day["key_type"], day["key"]))
        for idx, row in day.iterrows():
            k = (row["key_type"], row["key"])
            sym = row["symbol"]
            sid = key_map.get(k)
            if sid is None and k[0] == "ISIN" and sym in sym_map:
                cand, last_seen = sym_map[sym]
                gap = (trade_date - last_seen).days
                if 0 < gap <= ISIN_CHANGE_MAX_GAP_DAYS and not (sid_keys.get(cand, set()) & keys_today):
                    sid = cand
            if sid is None:
                sid = next_id
                next_id += 1
                new_securities.append((sid, row.get("name") or sym))
            key_map[k] = sid
            sid_keys.setdefault(sid, set()).add(k)
            sym_map[sym] = (sid, trade_date)
            out.at[idx] = sid
            seen(sid, k[0], k[1], trade_date)
            seen(sid, exchange, sym, trade_date)
            for col, id_type in extras:
                v = row.get(col)
                if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v) != "" and (id_type, str(v)) != k:
                    seen(sid, id_type, str(v), trade_date)

    now = utcnow()
    if new_securities:
        run_many(con, "INSERT INTO securities VALUES (?, ?, ?)", [(s, n, now) for s, n in new_securities])
    if ids_seen:
        ids_df = pd.DataFrame(
            [(k[0], k[1], k[2], v[0], v[1]) for k, v in ids_seen.items()],
            columns=["security_id", "id_type", "value", "first_seen", "last_seen"])
        con.register("ids_df", ids_df)
        run(con, """
            INSERT INTO security_ids
            SELECT security_id, id_type, value, first_seen, last_seen FROM ids_df
            ON CONFLICT (security_id, id_type, value) DO UPDATE SET
                first_seen = least(security_ids.first_seen, excluded.first_seen),
                last_seen  = greatest(security_ids.last_seen, excluded.last_seen)""")
        con.unregister("ids_df")
    return out.astype("int64")


# ---------------------------------------------------------------------------- prices

def _same(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    try:
        return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-9))
    except (TypeError, ValueError):
        return a == b


def load_equity_eod(
    con: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
    exchange: str,
    res: LoadResult,
    publish_time,
) -> None:
    """Load end-of-day equity rows (shared format) as new versions where needed.

    publish_time(trade_date) -> datetime: when the exchange file is normally published.
    First versions get that time as known_on (so backfills are usable in backtests);
    corrections get the load time.
    """
    df = with_keys(df)
    missing = set(EQUITY_EOD_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"adapter output missing columns: {sorted(missing)}")
    if df.empty:
        return
    keep = EQUITY_EOD_COLUMNS + [c for c in EXTRA_ID_COLUMNS if c in df.columns]
    df = df[keep].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    res.rows_in += len(df)

    good, bad = validate_eod(df)
    res.rows_rejected += len(bad)
    if len(bad):
        res.messages.append(f"rejected {len(bad)} rows failing sanity checks "
                            f"(e.g. {bad['symbol'].head(3).tolist()})")
    if good.empty:
        return
    good["security_id"] = resolve_securities(con, good, exchange)
    good = good.drop_duplicates(["security_id", "trade_date"], keep="first")

    dmin, dmax = good["trade_date"].min(), good["trade_date"].max()
    existing = con.execute(
        """SELECT security_id, trade_date, series, open, high, low, close, prev_close, volume, turnover, trades
           FROM (SELECT *, row_number() OVER (PARTITION BY security_id, exchange, trade_date
                                              ORDER BY known_on DESC) rn
                 FROM prices_daily WHERE exchange = ? AND trade_date BETWEEN ? AND ?) WHERE rn = 1""",
        [exchange, dmin, dmax]).df()
    existing_map = {(r.security_id, r.trade_date.date() if hasattr(r.trade_date, "date") else r.trade_date): r
                    for r in existing.itertuples(index=False)}

    now = utcnow()
    rows = []
    for r in good.itertuples(index=False):
        prev = existing_map.get((r.security_id, r.trade_date))
        if prev is None:
            known_on = publish_time(r.trade_date)
            res.rows_new += 1
        elif all(_same(getattr(r, c), getattr(prev, c)) for c in VALUE_COLUMNS):
            continue
        else:
            known_on = now
            res.rows_changed += 1
        rows.append((r.security_id, exchange, r.trade_date, r.series, r.open, r.high, r.low, r.close,
                     r.prev_close, None if pd.isna(r.volume) else int(r.volume), r.turnover,
                     None if pd.isna(r.trades) else int(r.trades), r.currency, known_on, res.load_id))
    if rows:
        ins = pd.DataFrame(rows, columns=[
            "security_id", "exchange", "trade_date", "series", "open", "high", "low", "close", "prev_close",
            "volume", "turnover", "trades", "currency", "known_on", "load_id"])
        con.register("ins_df", ins)
        run(con, "INSERT INTO prices_daily SELECT * FROM ins_df")
        con.unregister("ins_df")

    days = pd.DataFrame({"exchange": exchange, "trade_date": sorted(good["trade_date"].unique())})
    con.register("days_df", days)
    run(con, "INSERT INTO trading_days SELECT * FROM days_df ON CONFLICT DO NOTHING")
    con.unregister("days_df")


def drop_rows_from_other_vendors(con, df: pd.DataFrame, exchange: str, vendor: str) -> pd.DataFrame:
    """Leave out days another vendor already filled. Two vendors differ slightly on volume and
    trade counts; without this, switching between them would rewrite every row as a correction.
    A vendor's load ids start with its name (`alpaca_daily-...`)."""
    if df.empty:
        return df
    df = with_keys(df)
    have = con.execute(
        """SELECT DISTINCT i.id_type AS key_type, i.value AS key, p.trade_date FROM prices_daily p
           JOIN security_ids i ON i.security_id = p.security_id AND i.id_type IN ('FIGI', 'TICKER', 'ISIN')
           WHERE p.exchange = ? AND p.trade_date BETWEEN ? AND ? AND NOT starts_with(p.load_id, ?)""",
        [exchange, df["trade_date"].min(), df["trade_date"].max(), vendor + "_"]).df()
    if have.empty:
        return df
    taken = pd.MultiIndex.from_arrays([have["key_type"], have["key"], pd.to_datetime(have["trade_date"])])
    mine = pd.MultiIndex.from_arrays([df["key_type"], df["key"], pd.to_datetime(df["trade_date"])])
    return df[~mine.isin(taken)].reset_index(drop=True)


# ---------------------------------------------------------------------------- indices, fx

def load_index_levels(con, df: pd.DataFrame, exchange: str, res: LoadResult, publish_time) -> None:
    cols = ["index_name", "trade_date", "open", "high", "low", "close", "pe", "pb", "div_yield"]
    df = df[cols].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    res.rows_in += len(df)
    bad = df["close"].isna() | (df["close"] <= 0)
    res.rows_rejected += int(bad.sum())
    df = df[~bad]
    if df.empty:
        return
    existing = con.execute(
        "SELECT index_name, trade_date, open, high, low, close, pe, pb, div_yield FROM index_levels_latest "
        "WHERE trade_date BETWEEN ? AND ?", [df["trade_date"].min(), df["trade_date"].max()]).df()
    emap = {(r.index_name, pd.Timestamp(r.trade_date).date()): r for r in existing.itertuples(index=False)}
    now = utcnow()
    rows = []
    for r in df.itertuples(index=False):
        prev = emap.get((r.index_name, r.trade_date))
        if prev is None:
            known_on = publish_time(r.trade_date)
            res.rows_new += 1
        elif all(_same(getattr(r, c), getattr(prev, c)) for c in cols[2:]):
            continue
        else:
            known_on = now
            res.rows_changed += 1
        rows.append((r.index_name, exchange, r.trade_date, r.open, r.high, r.low, r.close, r.pe, r.pb,
                     r.div_yield, known_on, res.load_id))
    if rows:
        run_many(con, "INSERT INTO index_levels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def load_fx(con, df: pd.DataFrame, pair: str, source: str, res: LoadResult, publish_lag: timedelta) -> None:
    """df columns: rate_date, rate. First versions are known publish_lag after the rate date."""
    _load_series(con, df, "fx_rates", ("pair", "rate_date", "rate"), pair, source, res, publish_lag)


def load_driver_series(con, df: pd.DataFrame, series: str, source: str, res: LoadResult, publish_lag: timedelta) -> None:
    """Same as load_fx, for one of the graph's driver series."""
    _load_series(con, df, "driver_series", ("series_id", "obs_date", "value"), series, source, res, publish_lag)


def _load_series(con, df, table: str, cols: tuple[str, str, str], key: str, source: str, res: LoadResult,
                 publish_lag: timedelta) -> None:
    df = df.dropna(subset=["rate"]).copy()
    df["rate_date"] = pd.to_datetime(df["rate_date"]).dt.date
    res.rows_in += len(df)
    existing = dict(
        ((pd.Timestamp(d).date(), r) for d, r in con.execute(
            f"SELECT {cols[1]}, {cols[2]} FROM {table}_latest WHERE {cols[0]} = ?", [key]).fetchall()))
    now = utcnow()
    rows = []
    for r in df.itertuples(index=False):
        prev = existing.get(r.rate_date)
        if prev is None:
            known_on = datetime.combine(r.rate_date, datetime.min.time()) + publish_lag
            res.rows_new += 1
        elif _same(prev, r.rate):
            continue
        else:
            known_on = now
            res.rows_changed += 1
        rows.append((key, r.rate_date, float(r.rate), source, known_on))
    if rows:                                       # as one frame: row by row, years of history take minutes on the Pi
        new = pd.DataFrame(rows, columns=["k", "d", "v", "s", "t"])
        con.register("_new_series", new)
        run(con, f"INSERT INTO {table} SELECT k, d, v, s, t FROM _new_series")
        con.unregister("_new_series")


def load_index_members(con, df: pd.DataFrame, index_name: str, exchange: str, res: LoadResult) -> None:
    """Snapshot of constituents. df columns: key, key_type (or isin), symbol, name, industry.
    Members are matched by key, else by the exchange symbol currently in use."""
    df = with_keys(df).reset_index(drop=True)
    res.rows_in += len(df)
    key_map = {(t, v): sid for t, v, sid in con.execute(
        "SELECT id_type, value, security_id FROM security_ids").fetchall()}
    sym_map = {v: sid for v, sid in con.execute(
        "SELECT value, security_id FROM security_ids WHERE id_type = ? ORDER BY last_seen", [exchange]).fetchall()}
    sids: list[int | None] = []
    for r in df.itertuples():
        sids.append(key_map.get((r.key_type, r.key)) or sym_map.get(r.symbol))
    df["security_id"] = sids
    unknown = df[df["security_id"].isna()]
    now = utcnow()
    if len(unknown):
        tmp = unknown.assign(series=None, trade_date=now.date())
        new = resolve_securities(con, tmp, exchange)
        df.loc[unknown.index, "security_id"] = new.values
        res.messages.append(f"{len(unknown)} members not yet in price history were added to the master")
    df["security_id"] = df["security_id"].astype(int)
    latest = set(con.execute(
        """SELECT security_id FROM index_members WHERE index_name = ?
           AND known_on = (SELECT max(known_on) FROM index_members WHERE index_name = ?)""",
        [index_name, index_name]).fetchall())
    current = {(int(x),) for x in df["security_id"]}
    if current == latest:
        res.messages.append("membership unchanged")
        return
    run_many(con, "INSERT INTO index_members VALUES (?, ?, ?, ?)",
             [(index_name, int(r.security_id), getattr(r, "industry", None), now) for r in df.itertuples()])
    res.rows_new += len(df)
