"""Staging, validation, promotion and the catalog entry for a feed's rows (code only).

Rows go to stg_<name> first. Validation decides; only then are new or changed rows appended to
ds_<name> with known_on (when we learned them) and load_id. Nothing is overwritten: a corrected
row is a new version, and ds_<name>_latest shows the newest version of each key. One-off
fetches go to scratch_<name>, replaced each time and labelled unvalidated in the catalog."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone

import pandas as pd

from research_agent.dataagent.spec import FeedSpec

MIN_SYMBOL_MATCH = 0.5
WARN_SYMBOL_MATCH = 0.9
MAX_REJECTED = 0.10
SQL_TYPES = {"date": "DATE", "datetime": "TIMESTAMP", "float": "DOUBLE", "int": "BIGINT", "str": "VARCHAR"}


def map_symbols(con, spec: FeedSpec, df: pd.DataFrame) -> pd.DataFrame:
    """Adds security_id from the spec's symbol column (None where we don't know the stock)."""
    if spec.symbol is None or df.empty:
        return df
    vals = sorted({str(v).strip().upper() for v in df[spec.symbol.column].dropna()})
    found: dict[str, int] = {}
    if vals:
        id_type = spec.symbol.id_type
        rows = con.execute(
            "SELECT upper(value), security_id FROM (SELECT *, row_number() OVER (PARTITION BY upper(value) "
            "ORDER BY last_seen DESC) rn FROM security_ids WHERE id_type = ? AND upper(value) IN (SELECT unnest(?))) "
            "WHERE rn = 1", [id_type, vals]).fetchall()
        found = dict(rows)
    df = df.copy()
    df["security_id"] = df[spec.symbol.column].map(lambda v: found.get(str(v).strip().upper()) if v else None)
    df["security_id"] = df["security_id"].astype("Int64")
    return df


def validate(spec: FeedSpec, df: pd.DataFrame, stats: dict) -> tuple[list[str], list[str]]:
    """(blocking issues, warnings)."""
    issues, warns = [], []
    if stats.get("errors"):
        warns += [f"fetch: {e}" for e in stats["errors"][:3]]
    if stats.get("refused"):
        warns += [f"left out {r}" for r in stats["refused"][:5]]
    if df.empty:
        issues.append("no rows")
        return issues, warns
    total = stats.get("rows_in") or len(df)
    if total and stats.get("rows_rejected", 0) / total > MAX_REJECTED:
        issues.append(f"{stats['rows_rejected']} of {total} rows missing required values")
    dup = int(df.duplicated(subset=spec.key).sum())
    if dup:
        issues.append(f"{dup} rows share a key ({', '.join(spec.key)}); the key must identify one row")
    for c in spec.columns:
        if spec.format == "pages":                       # not every fact has a day
            break
        if c.type in ("float", "int", "date", "datetime") and df[c.name].isna().all():
            issues.append(f"column {c.name} has no parseable {c.type} values (check source/date_format)")
    if spec.symbol is not None and "security_id" in df:
        rate = float(df["security_id"].notna().mean())
        if rate < MIN_SYMBOL_MATCH:
            issues.append(f"only {rate:.0%} of rows matched a known security via {spec.symbol.id_type}")
        elif rate < WARN_SYMBOL_MATCH:
            warns.append(f"{rate:.0%} of rows matched a known security")
    if spec.date_column:
        d = pd.to_datetime(df[spec.date_column], errors="coerce")
        if d.notna().any() and (d.min() < pd.Timestamp("1990-01-01") or d.max() > pd.Timestamp.now() +
                                pd.Timedelta(days=400)):
            warns.append(f"dates run from {d.min().date()} to {d.max().date()}")
    return issues, warns


def _ddl(spec: FeedSpec, table: str) -> str:
    cols = [f'"{c.name}" {SQL_TYPES[c.type]}' for c in spec.columns]
    if spec.symbol is not None:
        cols.append("security_id INTEGER")
    cols += ["known_on TIMESTAMP NOT NULL", "load_id VARCHAR NOT NULL"]
    return f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(cols)})"


def _frame(spec: FeedSpec, df: pd.DataFrame, load_id: str, known_on: datetime) -> pd.DataFrame:
    cols = [c.name for c in spec.columns] + (["security_id"] if spec.symbol is not None else [])
    out = df[cols].copy()
    out["known_on"] = known_on
    out["load_id"] = load_id
    return out


def promote(con, spec: FeedSpec, df: pd.DataFrame) -> dict:
    """Stage, then append new or changed rows to ds_<name>. Returns counts."""
    load_id = f"{spec.name}-{uuid.uuid4().hex[:10]}"
    known_on = datetime.now(timezone.utc).replace(tzinfo=None)
    stg, ds = f"stg_{spec.name}", spec.table
    frame = _frame(spec, df, load_id, known_on)
    con.execute(f"DROP TABLE IF EXISTS {stg}")
    con.execute(_ddl(spec, stg))
    con.register("_incoming", frame)
    try:
        con.execute(f"INSERT INTO {stg} SELECT * FROM _incoming")
    finally:
        con.unregister("_incoming")
    con.execute(_ddl(spec, ds))
    keys = " AND ".join(f's."{k}" IS NOT DISTINCT FROM l."{k}"' for k in spec.key)
    vals = " AND ".join(f's."{c.name}" IS NOT DISTINCT FROM l."{c.name}"' for c in spec.columns)
    part = ", ".join(f'"{k}"' for k in spec.key)
    before = con.execute(f"SELECT count(*) FROM {ds}").fetchone()[0]
    con.execute(f"""INSERT INTO {ds} SELECT s.* FROM {stg} s WHERE NOT EXISTS (
        SELECT 1 FROM (SELECT * FROM {ds} QUALIFY row_number() OVER (PARTITION BY {part} ORDER BY known_on DESC) = 1) l
        WHERE {keys} AND {vals})""")
    added = con.execute(f"SELECT count(*) FROM {ds}").fetchone()[0] - before
    con.execute(f"""CREATE OR REPLACE VIEW {ds}_latest AS SELECT * FROM {ds}
        QUALIFY row_number() OVER (PARTITION BY {part} ORDER BY known_on DESC) = 1""")
    con.execute(f"DROP TABLE IF EXISTS {stg}")
    catalog(con, spec, ds)
    return {"load_id": load_id, "rows": len(df), "new_or_changed": int(added)}


def scratch(con, spec: FeedSpec, df: pd.DataFrame) -> dict:
    """One-off fetch: replaced each time, not validated beyond parsing, labelled in the catalog."""
    t = f"scratch_{spec.name}"
    load_id = f"{spec.name}-oneoff-{uuid.uuid4().hex[:8]}"
    frame = _frame(spec, df, load_id, datetime.now(timezone.utc).replace(tzinfo=None))
    con.execute(f"DROP TABLE IF EXISTS {t}")
    con.execute(_ddl(spec, t))
    con.register("_incoming", frame)
    try:
        con.execute(f"INSERT INTO {t} SELECT * FROM _incoming")
    finally:
        con.unregister("_incoming")
    catalog(con, spec, t, unvalidated=True)
    return {"load_id": load_id, "rows": len(df), "table": t}


def catalog(con, spec: FeedSpec, table: str, unvalidated: bool = False) -> None:
    cols = ", ".join([c.name for c in spec.columns] + (["security_id"] if spec.symbol else []) +
                     ["known_on", "load_id"])
    desc = spec.description + (f" Use {table}_latest for the newest version of each row." if not unvalidated
                               else "")
    if spec.stand_in:
        desc = f"[STAND-IN: {spec.stand_in}] " + desc
    if spec.format == "document":
        desc += (" Figures copied out of the document by a model; code checked that each one is in the quote and the "
                 "quote in the document. Read the quote before relying on its unit or period.")
    if spec.format == "pages":
        desc += (" Facts gathered from web pages by a model, one per row; code checked that the quote is on the page and "
                 "that the fact's figures are in the quote. What a page says can still be wrong: cite its url and quote.")
    if unvalidated:
        desc = f"[UNVALIDATED one-off fetch on {date.today()}] " + desc
    con.execute("""INSERT OR REPLACE INTO catalog (dataset, description, synonyms, columns, grain, source, markets,
                   updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, now())""",
                [table, desc, spec.synonyms, cols, "one row per " + ", ".join(spec.key) + " per version",
                 f"{spec.source.name} ({spec.source.kind}); feed {spec.name} by the data agent", spec.exchange])


def last_date(con, spec: FeedSpec) -> date | None:
    if not spec.date_column:
        return None
    try:
        v = con.execute(f'SELECT max("{spec.date_column}") FROM {spec.table}').fetchone()[0]
    except Exception:  # noqa: BLE001 - table not there yet
        return None
    if v is None:
        return None
    return v.date() if isinstance(v, datetime) else v


def last_load(con, spec: FeedSpec) -> datetime | None:
    try:
        return con.execute(f"SELECT max(known_on) FROM {spec.table}").fetchone()[0]
    except Exception:  # noqa: BLE001 - table not there yet
        return None


def labels(con, spec: FeedSpec, limit: int = 60) -> list[str]:
    """The names a document feed already uses, so a later reading doesn't call the same thing something else."""
    try:
        if spec.format == "pages":
            return [e for (e,) in con.execute(f"SELECT DISTINCT entity FROM {spec.table} ORDER BY 1 LIMIT ?", [limit]).fetchall()]
        return [f"{e} | {m}" for e, m in con.execute(
            f"SELECT DISTINCT entity, metric FROM {spec.table} ORDER BY 1, 2 LIMIT ?", [limit]).fetchall()]
    except Exception:  # noqa: BLE001 - table not there yet
        return []
