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
    "isin", "symbol", "name", "series", "trade_date", "open", "high", "low", "close",
    "prev_close", "volume", "turnover", "trades", "currency",
]
VALUE_COLUMNS = ["series", "open", "high", "low", "close", "prev_close", "volume", "turnover", "trades"]

# How long a symbol can go unseen and still be matched to a new ISIN (ISIN changes on splits).
ISIN_CHANGE_MAX_GAP_DAYS = 10
# Ignore |factor - 1| below this (tick rounding).
ADJ_TOLERANCE = 1e-4
# Weekdays between two rows that are neither loaded trading days nor plausible holidays.
MAX_UNEXPLAINED_WEEKDAYS = 3


@dataclass
class LoadResult:
    load_id: str
    source: str
    rows_in: int = 0
    rows_new: int = 0
    rows_changed: int = 0
    rows_rejected: int = 0
    messages: list[str] = field(default_factory=list)

    def summary(self) -> str:
        msg = (f"{self.source}: {self.rows_in} rows in, {self.rows_new} new, "
               f"{self.rows_changed} changed, {self.rows_rejected} rejected")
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
    bad = (
        df["close"].isna() | (df["close"] <= 0)
        | df["isin"].isna() | (df["isin"].astype(str).str.len() != 12)
        | (df["high"].notna() & df["low"].notna() & (df["high"] + tol < df["low"]))
        | (df["high"].notna() & (df["close"] > df["high"] + tol))
        | (df["low"].notna() & (df["close"] + tol < df["low"]))
        | (df["volume"].fillna(0) < 0)
    )
    return df[~bad].copy(), df[bad].copy()


# ---------------------------------------------------------------------------- securities

def resolve_securities(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, exchange: str) -> pd.Series:
    """Map each row's (isin, symbol) to an internal security_id, creating securities as needed.

    Matching order: known ISIN; else the same exchange symbol seen recently under an ISIN
    that is absent on this date (an ISIN change, common on face-value splits); else new.
    Returns a Series of security_id aligned with df.index and updates security_ids.
    """
    isin_map: dict[str, int] = dict(con.execute(
        "SELECT value, security_id FROM security_ids WHERE id_type = 'ISIN'").fetchall())
    sym_rows = con.execute(
        "SELECT value, security_id, last_seen FROM security_ids WHERE id_type = ? ORDER BY last_seen",
        [exchange]).fetchall()
    sym_map: dict[str, tuple[int, date]] = {s: (sid, ls) for s, sid, ls in sym_rows}
    next_id = (con.execute("SELECT coalesce(max(security_id), 0) FROM securities").fetchall()[0][0]) + 1

    # sid -> ISINs, to tell whether a symbol's old ISIN still trades on this date
    sid_isins: dict[int, set[str]] = {}
    for isin, sid in isin_map.items():
        sid_isins.setdefault(sid, set()).add(isin)

    new_securities: list[tuple[int, str]] = []
    ids_seen: dict[tuple[int, str, str], list[date]] = {}
    out = pd.Series(index=df.index, dtype="Int64")

    for trade_date, day in df.sort_values("trade_date").groupby("trade_date", sort=True):
        isins_today = set(day["isin"])
        for idx, row in day.iterrows():
            isin, sym = row["isin"], row["symbol"]
            sid = isin_map.get(isin)
            if sid is None and sym in sym_map:
                cand, last_seen = sym_map[sym]
                gap = (trade_date - last_seen).days
                if 0 < gap <= ISIN_CHANGE_MAX_GAP_DAYS and not (sid_isins.get(cand, set()) & isins_today):
                    sid = cand
            if sid is None:
                sid = next_id
                next_id += 1
                new_securities.append((sid, row.get("name") or sym))
            isin_map[isin] = sid
            sid_isins.setdefault(sid, set()).add(isin)
            sym_map[sym] = (sid, trade_date)
            out.at[idx] = sid
            for key in ((sid, "ISIN", isin), (sid, exchange, sym)):
                d = ids_seen.setdefault(key, [trade_date, trade_date])
                d[0] = min(d[0], trade_date)
                d[1] = max(d[1], trade_date)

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
    missing = set(EQUITY_EOD_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"adapter output missing columns: {sorted(missing)}")
    if df.empty:
        return
    df = df[EQUITY_EOD_COLUMNS].copy()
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

    derive_adjustments(con, exchange, dmin, dmax, res)


def derive_adjustments(con, exchange: str, dmin: date, dmax: date, res: LoadResult) -> None:
    """Corporate-action factors from the exchange's adjusted previous close.

    On an ex-date the exchange restates previous close for the action, so
    factor = prev_close(t) / close(previous traded day). Skipped across gaps in our
    own loaded history, where the previous row would not be the real previous close.
    """
    lo = dmin - timedelta(days=30)
    hi = dmax + timedelta(days=30)  # a later day's prev_close may refer back into this range
    found = con.execute(
        """
        WITH p AS (
            SELECT security_id, trade_date, close, prev_close,
                   lag(close) OVER w AS last_close, lag(trade_date) OVER w AS last_date
            FROM prices_latest WHERE exchange = $ex AND trade_date BETWEEN $lo AND $hi
            WINDOW w AS (PARTITION BY security_id ORDER BY trade_date)
        ),
        cand AS (
            SELECT security_id, trade_date AS ex_date, last_date, prev_close / last_close AS factor
            FROM p WHERE last_close > 0 AND prev_close > 0
              AND abs(prev_close / last_close - 1) > $tol
        )
        SELECT c.security_id, c.ex_date, c.factor
        FROM cand c
        WHERE (
            -- weekdays strictly between the two rows that are not loaded trading days
            (SELECT count(*) FROM range(c.last_date + 1, c.ex_date, INTERVAL 1 DAY) r(d)
              WHERE dayofweek(d) BETWEEN 1 AND 5)
            - (SELECT count(*) FROM trading_days t
               WHERE t.exchange = $ex AND t.trade_date > c.last_date AND t.trade_date < c.ex_date)
        ) <= $gap
        """,
        {"ex": exchange, "lo": lo, "hi": hi, "tol": ADJ_TOLERANCE, "gap": MAX_UNEXPLAINED_WEEKDAYS},
    ).df()
    if found.empty:
        return
    existing = con.execute(
        """SELECT security_id, ex_date, factor FROM (
              SELECT *, row_number() OVER (PARTITION BY security_id, exchange, ex_date ORDER BY known_on DESC) rn
              FROM price_adjustments WHERE exchange = ?) WHERE rn = 1""", [exchange]).df()
    seen = {(int(r.security_id), pd.Timestamp(r.ex_date).date()): r.factor for r in existing.itertuples()}
    now = utcnow()
    rows = []
    for r in found.itertuples():
        key = (int(r.security_id), pd.Timestamp(r.ex_date).date())
        if key in seen and np.isclose(seen[key], r.factor, rtol=1e-9):
            continue
        rows.append((key[0], exchange, key[1], float(r.factor), "prev_close", now))
    if rows:
        run_many(con, "INSERT INTO price_adjustments VALUES (?, ?, ?, ?, ?, ?)", rows)
        res.messages.append(f"{len(rows)} corporate-action adjustments recorded")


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
    df = df.dropna(subset=["rate"]).copy()
    df["rate_date"] = pd.to_datetime(df["rate_date"]).dt.date
    res.rows_in += len(df)
    existing = dict(
        ((pd.Timestamp(d).date(), r) for d, r in con.execute(
            "SELECT rate_date, rate FROM fx_rates_latest WHERE pair = ?", [pair]).fetchall()))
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
        rows.append((pair, r.rate_date, float(r.rate), source, known_on))
    if rows:
        run_many(con, "INSERT INTO fx_rates VALUES (?, ?, ?, ?, ?)", rows)


def load_index_members(con, df: pd.DataFrame, index_name: str, exchange: str, res: LoadResult) -> None:
    """Snapshot of constituents. df columns: isin, symbol, name, industry."""
    res.rows_in += len(df)
    isin_map = dict(con.execute(
        "SELECT value, security_id FROM security_ids WHERE id_type = 'ISIN'").fetchall())
    now = utcnow()
    unknown = df[~df["isin"].isin(isin_map.keys())]
    if len(unknown):
        tmp = unknown.assign(series="EQ", trade_date=now.date())
        sids = resolve_securities(con, tmp, exchange)
        for isin, sid in zip(unknown["isin"], sids):
            isin_map[isin] = int(sid)
        res.messages.append(f"{len(unknown)} members not yet in price history were added to the master")
    latest = set(con.execute(
        """SELECT security_id FROM index_members WHERE index_name = ?
           AND known_on = (SELECT max(known_on) FROM index_members WHERE index_name = ?)""",
        [index_name, index_name]).fetchall())
    current = {(isin_map[i],) for i in df["isin"]}
    if current == latest:
        res.messages.append("membership unchanged")
        return
    run_many(con, "INSERT INTO index_members VALUES (?, ?, ?, ?)",
                    [(index_name, isin_map[r.isin], r.industry, now) for r in df.itertuples()])
    res.rows_new += len(df)
