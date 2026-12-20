"""Feed specs: what the data agent writes instead of code.

A spec says where a file is (a URL template), how to read it (CSV, JSON, zipped CSV), which
columns to keep with which types, the row key, and how to map rows to our securities. A
generic runner does the rest, so nothing the model writes is ever executed."""

from __future__ import annotations

import io
import json
import os
import re
import zipfile
from datetime import date, timedelta
from typing import Literal
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from research_agent.dataagent import fetch
from research_agent.health import apis

NAME_RE = r"^[a-z][a-z0-9_]{2,40}$"
SOURCE_KINDS = ("official", "free_api", "rss", "paid", "scrape")
AUTO_KINDS = ("official", "free_api", "rss")          # act and report; the rest wait for the admin
MAX_DAYS_PER_RUN = 31


class Column(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,40}$")
    source: str = Field(description="column name (or JSON key) in the file")
    type: Literal["date", "datetime", "float", "int", "str"] = "str"
    required: bool = False
    date_format: str | None = Field(None, description="strftime format if dates aren't ISO, e.g. %d-%b-%Y")


class SymbolMap(BaseModel):
    column: str = Field(description="output column holding the identifier")
    id_type: Literal["NSE", "BSE", "ISIN", "US", "CIK"] = "NSE"


class Source(BaseModel):
    name: str
    homepage: str = ""
    kind: Literal[SOURCE_KINDS] = "official"   # type: ignore[valid-type]
    license_note: str = ""
    price_note: str = Field("", description="what it costs (plan, price, free tier limits), from the scout")


class FeedSpec(BaseModel):
    name: str = Field(pattern=NAME_RE, description="table becomes ds_<name>")
    title: str
    description: str = Field(description="plain language: what each row is, units, caveats")
    synonyms: str = ""
    source: Source
    url: str = Field(description="URL template; placeholders {d:%Y%m%d} (a date, any strftime) and "
                                 "{symbol} (per_symbol mode)")
    mode: Literal["daily", "snapshot", "per_symbol"] = "snapshot"
    format: Literal["csv", "json", "zip_csv"] = "csv"
    csv_delimiter: str = ","
    csv_skip_rows: int = Field(0, ge=0, le=50)
    json_path: str = Field("", description="dotted path to the list of records, e.g. data.rows")
    zip_member: str = Field("", description="regex for the CSV inside a zip (first match)")
    params: dict[str, str] = Field(default_factory=dict)
    headers: dict[str, str] = Field(default_factory=dict)
    api_key_env: str = Field("", description="env var holding this feed's own key (paid sources only)")
    api_key_param: str = Field("", description="query parameter for the key, or")
    api_key_header: str = Field("", description="header for the key")
    columns: list[Column] = Field(min_length=1)
    key: list[str] = Field(min_length=1, description="output columns that identify a row")
    date_column: str = Field("", description="the output column with the row's date, if any")
    symbol: SymbolMap | None = None
    exchange: str = ""
    frequency: Literal["daily", "weekly", "monthly"] = "daily"

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        u = urlparse(v.replace("{", "").replace("}", ""))
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("url must be http(s) with a host")
        return v

    @field_validator("headers")
    @classmethod
    def _no_secret_headers(cls, v: dict) -> dict:
        for k in v:
            if k.lower() in ("authorization", "cookie", "x-api-key"):
                raise ValueError("secrets never go in a spec; use api_key_env")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise ValueError("duplicate output column names")
        for k in self.key:
            if k not in names:
                raise ValueError(f"key column {k!r} is not an output column")
        if self.date_column and self.date_column not in names:
            raise ValueError(f"date_column {self.date_column!r} is not an output column")
        if self.symbol and self.symbol.column not in names:
            raise ValueError(f"symbol column {self.symbol.column!r} is not an output column")
        if self.mode == "daily" and "{d" not in self.url:
            raise ValueError("daily mode needs a {d:...} date placeholder in the url")
        if self.mode == "per_symbol" and "{symbol}" not in self.url:
            raise ValueError("per_symbol mode needs {symbol} in the url")
        if self.api_key_env and not (self.api_key_param or self.api_key_header):
            raise ValueError("api_key_env needs api_key_param or api_key_header")
        if self.api_key_env and self.source.kind not in ("paid", "free_api"):
            raise ValueError("only API sources take a key")
        return self

    @property
    def table(self) -> str:
        return f"ds_{self.name}"

    @property
    def host(self) -> str:
        return urlparse(self.url.replace("{", "").replace("}", "")).hostname or ""

    @property
    def auto_approve(self) -> bool:
        return self.source.kind in AUTO_KINDS and not self.api_key_env


# ---- running a spec --------------------------------------------------------------------
def urls_for(spec: FeedSpec, start: date | None = None, end: date | None = None,
             symbols: list[str] | None = None) -> list[tuple[str, dict]]:
    """(url, context) pairs to fetch. Daily mode walks weekdays from start to end."""
    if spec.mode == "daily":
        end = end or date.today()
        start = start or end
        start = max(start, end - timedelta(days=MAX_DAYS_PER_RUN))
        out, d = [], start
        while d <= end:
            if d.weekday() < 5:
                out.append((spec.url.format(d=d, symbol=""), {"d": d}))
            d += timedelta(days=1)
        return out
    if spec.mode == "per_symbol":
        return [(spec.url.format(d=date.today(), symbol=s), {"symbol": s}) for s in (symbols or [])]
    return [(spec.url.format(d=date.today(), symbol=""), {})]


def _records(spec: FeedSpec, raw: bytes) -> pd.DataFrame:
    if spec.format == "zip_csv":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            pat = re.compile(spec.zip_member) if spec.zip_member else None
            pick = next((n for n in names if (pat.search(n) if pat else n.lower().endswith(".csv"))), None)
            if pick is None:
                raise ValueError(f"no matching file in the zip ({', '.join(names[:10])})")
            raw = z.read(pick)
    if spec.format in ("csv", "zip_csv"):
        return pd.read_csv(io.BytesIO(raw), sep=spec.csv_delimiter, skiprows=spec.csv_skip_rows, dtype=str,
                           skipinitialspace=True, on_bad_lines="skip")
    data = json.loads(raw.decode("utf-8-sig"))
    for part in [p for p in spec.json_path.split(".") if p]:
        if isinstance(data, list) and part.isdigit():
            data = data[int(part)]
        elif isinstance(data, dict) and part in data:
            data = data[part]
        else:
            raise ValueError(f"json_path {spec.json_path!r}: no {part!r} here")
    if not isinstance(data, list):
        raise ValueError("json_path must lead to a list of records")
    return pd.DataFrame([r for r in data if isinstance(r, dict)]).astype(str)


def _convert(col: Column, s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().replace({"": None, "-": None, "nan": None, "None": None, "NA": None})
    if col.type in ("date", "datetime"):
        v = pd.to_datetime(s, format=col.date_format, errors="coerce") if col.date_format else \
            pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=False)
        return v.dt.date if col.type == "date" else v
    if col.type in ("float", "int"):
        v = pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")
        return v.round().astype("Int64") if col.type == "int" else v.astype(float)
    return s


def parse(spec: FeedSpec, raw: bytes, ctx: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """File bytes -> typed rows with the spec's output columns. Returns (df, stats)."""
    df = _records(spec, raw)
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    missing = [c.source for c in spec.columns if c.source not in df.columns and c.source.lower() not in lower]
    if missing:
        raise ValueError(f"columns not in the file: {missing}; the file has {list(df.columns)[:40]}")
    out = pd.DataFrame({c.name: _convert(c, df[c.source if c.source in df.columns else lower[c.source.lower()]])
                        for c in spec.columns})
    if ctx and "symbol" in ctx and spec.symbol and out[spec.symbol.column].isna().all():
        out[spec.symbol.column] = ctx["symbol"]
    n = len(out)
    req = [c.name for c in spec.columns if c.required]
    bad = out[req].isna().any(axis=1) if req else pd.Series(False, index=out.index)
    out = out[~bad].reset_index(drop=True)
    return out, {"rows_in": n, "rows_rejected": int(bad.sum())}


def api_key_args(spec: FeedSpec) -> tuple[dict, dict]:
    """(params, headers) with this feed's own key, read from the environment at run time."""
    if not spec.api_key_env:
        return dict(spec.params), dict(spec.headers)
    key = os.environ.get(spec.api_key_env)
    if not key:
        raise fetch.FetchError(f"{spec.api_key_env} is not set")
    params, headers = dict(spec.params), dict(spec.headers)
    if spec.api_key_param:
        params[spec.api_key_param] = key
    else:
        headers[spec.api_key_header] = key
    return params, headers


def run(spec: FeedSpec, start: date | None = None, end: date | None = None, symbols: list[str] | None = None,
        limit_urls: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Fetch and parse every URL the spec needs. Missing days (404 on a holiday) are skipped."""
    params, headers = api_key_args(spec)
    frames, stats = [], {"urls": 0, "fetched": 0, "missing": 0, "rows_in": 0, "rows_rejected": 0, "errors": []}
    for url, ctx in urls_for(spec, start, end, symbols)[:limit_urls]:
        stats["urls"] += 1
        try:
            raw, _, _ = fetch.get(url, params=params or None, headers=headers or None, allowed_hosts={spec.host},
                                  service=apis.FEED_PREFIX + spec.name)
        except fetch.FetchError as e:
            if "HTTP 404" in str(e) and spec.mode == "daily":
                stats["missing"] += 1
                continue
            msg, key = str(e), os.environ.get(spec.api_key_env) if spec.api_key_env else None
            stats["errors"].append(msg.replace(key, "***") if key else msg)
            continue
        stats["fetched"] += 1
        df, st = parse(spec, raw, ctx)
        stats["rows_in"] += st["rows_in"]
        stats["rows_rejected"] += st["rows_rejected"]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[c.name for c in spec.columns])
    return df, stats


def sample(df: pd.DataFrame, n: int = 5, width: int = 60) -> list[dict]:
    """A few rows for the data agent, strings cut short (file content is untrusted)."""
    rows = []
    for r in df.head(n).to_dict("records"):
        rows.append({k: (str(v)[:width] if v is not None and not (isinstance(v, float) and np.isnan(v)) else None)
                     for k, v in r.items()})
    return rows


def describe(spec: FeedSpec) -> str:
    return json.dumps(spec.model_dump(exclude_defaults=True), default=str)

