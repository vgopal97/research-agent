"""Feed specs: what the data agent writes instead of code.

A spec says where a file is (a URL template), how to read it (CSV, JSON, zipped CSV, Excel, a table
on a web page, or a report whose figures a model copies out and code checks), which columns to keep with which types, the row key, and how to map rows to our securities. A
generic runner does the rest, so nothing the model writes is ever executed."""

from __future__ import annotations

import html
import io
import json
import os
import re
import zipfile
from datetime import date, timedelta
from typing import Literal
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from research_agent.dataagent import extract as X
from research_agent.dataagent import fetch, tables
from research_agent.health import apis

NAME_RE = r"^[a-z][a-z0-9_]{2,40}$"
SOURCE_KINDS = ("official", "free_api", "rss", "paid", "scrape")
AUTO_KINDS = ("official", "free_api", "rss")          # act and report; the rest wait for the admin
MAX_DAYS_PER_RUN = 31
READ_BY_MODEL = ("document", "pages")
MAX_PAGES = 12                                        # pages a "pages" feed reads per run
PAGE_FORMATS = ("html_table", "document", "pages")    # read off a page: free of approval only on official sites


class Unpivot(BaseModel):
    """Turns a wide table (one column per year) into one row per year."""
    columns: str = Field(description="regex for the headers to turn into rows, e.g. ^(19|20)\\d\\d$")
    name_to: str = Field("period", description="source column that will hold the header")
    value_to: str = Field("value", description="source column that will hold the cell")

    @field_validator("columns")
    @classmethod
    def _regex(cls, v: str) -> str:
        re.compile(v)
        return v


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
    format: Literal["csv", "json", "zip_csv", "xlsx", "html_table", "document", "pages"] = Field("csv", description=
        "xlsx: an Excel sheet. html_table: a table on a web page. document: a PDF or page whose figures must be "
        "copied out of the text; columns, key and date_column are then set for you (entity, metric, period, "
        "period_end, value, unit, quote). pages: facts in words from one or more web pages or PDFs (events, "
        "contracts, plans, rules); columns are set for you (entity, fact, event_date, quote, url)")
    csv_delimiter: str = ","
    csv_skip_rows: int = Field(0, ge=0, le=50, description="rows above the header (csv, zip_csv, xlsx)")
    sheet: str = Field("", description="xlsx: regex for the sheet name (empty: the first)")
    table_match: str = Field("", description="html_table: regex for text in the table you want (empty: the first)")
    extract: str = Field("", description="document: which figures to copy out, for which entities and periods. "
                                         "pages: which facts to gather, about whom, since when")
    more_urls: list[str] = Field(default_factory=list, max_length=MAX_PAGES - 1, description="pages: further pages to read, "
                                 "also on other sites the scout reported")
    follow: str = Field("", description="pages: regex for links on those pages to read too, matched against the link's "
                                        "address, same site only (e.g. /news/2026/); for a list of announcements")
    unpivot: Unpivot | None = None
    stand_in: str = Field("", description="only if this data stands in for what was asked: what it stands in for "
                                          "and how it differs, in one sentence")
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

    @model_validator(mode="before")
    @classmethod
    def _document_columns(cls, v):
        if isinstance(v, dict) and v.get("format") == "document":
            v = {**v, "columns": X.COLUMNS, "key": X.KEY, "date_column": "period_end", "symbol": None,
                 "frequency": "weekly" if v.get("frequency", "daily") == "daily" else v["frequency"]}
        if isinstance(v, dict) and v.get("format") == "pages":
            v = {**v, "columns": X.FACT_COLUMNS, "key": X.FACT_KEY, "date_column": "event_date", "symbol": None,
                 "frequency": "weekly" if v.get("frequency", "daily") == "daily" else v["frequency"]}
        return v

    @field_validator("sheet", "table_match", "follow")
    @classmethod
    def _regex(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"not a valid regex: {e}") from None
        return v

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
        for u in self.more_urls:
            if urlparse(u).scheme not in ("http", "https") or not urlparse(u).hostname:
                raise ValueError("more_urls must be http(s) with a host")
        if (self.more_urls or self.follow) and self.format != "pages":
            raise ValueError("more_urls and follow are for format pages")
        if self.format in READ_BY_MODEL and (len(self.extract.strip()) < 10 or self.mode != "snapshot"):
            raise ValueError(f"format {self.format} needs extract (what to copy out) and mode snapshot")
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
    def hosts(self) -> list[str]:
        return list(dict.fromkeys([self.host, *(urlparse(u).hostname or "" for u in self.more_urls)]))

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
    if spec.format == "pages":
        return [(u, {"url": u}) for u in dict.fromkeys([spec.url, *spec.more_urls])]
    return [(spec.url.format(d=date.today(), symbol=""), {})]


def _links(raw: bytes, base: str, pattern: str) -> list[str]:
    """Links on a page to the same site whose address matches, in page order."""
    out = []
    for href in re.findall(r'href\s*=\s*["\']([^"\'#]+)', raw.decode("utf-8", errors="replace"), re.I):
        u = urljoin(base, html.unescape(href).strip())
        if urlparse(u).hostname == urlparse(base).hostname and re.search(pattern, u) and u not in out:
            out.append(u)
    return out


def _records(spec: FeedSpec, raw: bytes) -> pd.DataFrame:
    if spec.format == "zip_csv":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            pat = re.compile(spec.zip_member) if spec.zip_member else None
            pick = next((n for n in names if (pat.search(n) if pat else n.lower().endswith(".csv"))), None)
            if pick is None:
                raise ValueError(f"no matching file in the zip ({', '.join(names[:10])})")
            raw = z.read(pick)
    if spec.format == "xlsx":
        return tables.sheet_frame(raw, spec.sheet, spec.csv_skip_rows)
    if spec.format == "html_table":
        return tables.html_frame(raw, spec.table_match)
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


def _unpivot(u: Unpivot, df: pd.DataFrame) -> pd.DataFrame:
    wide = [c for c in df.columns if re.search(u.columns, str(c))]
    if not wide:
        raise ValueError(f"unpivot: no header matches {u.columns!r}; the table has {list(df.columns)[:40]}")
    out = df.melt(id_vars=[c for c in df.columns if c not in wide], value_vars=wide, var_name=u.name_to,
                  value_name=u.value_to)
    empty = out[u.value_to].isna() | out[u.value_to].astype(str).str.strip().isin(["", "-", "–", "—", "nan"])
    return out[~empty].reset_index(drop=True)            # a wide table's blanks aren't rejected rows


def _year_dates(s: pd.Series) -> pd.Series:
    """'2024' means the end of that year, so yearly figures sort and compare as dates."""
    return s.str.replace(r"^((?:19|20)\d\d)(?:\.0)?$", r"\1-12-31", regex=True)


def _convert(col: Column, s: pd.Series, year_end: bool = False) -> pd.Series:
    s = s.astype(str).str.strip().replace({"": None, "-": None, "nan": None, "None": None, "NA": None})
    if col.type in ("date", "datetime"):
        if year_end and not col.date_format:
            s = _year_dates(s)
        v = pd.to_datetime(s, format=col.date_format, errors="coerce") if col.date_format else \
            pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=False)
        return v.dt.date if col.type == "date" else v
    if col.type in ("float", "int"):
        v = pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")
        return v.round().astype("Int64") if col.type == "int" else v.astype(float)
    return s


def parse(spec: FeedSpec, raw: bytes, ctx: dict | None = None, reader=None) -> tuple[pd.DataFrame, dict]:
    """File bytes -> typed rows with the spec's output columns. Returns (df, stats).
    reader(raw, what to look for) copies figures out of a document (dataagent/extract.py with a model)."""
    refused = []
    if spec.format in READ_BY_MODEL:
        if reader is None:
            raise NeedsModel("a feed of this kind needs a model to read it")
        df, info = reader(raw, spec.extract)
        refused = info["refused"]
        if spec.format == "pages":
            df = df.assign(url=(ctx or {}).get("url", spec.url))
    else:
        df = _records(spec, raw)
    df.columns = [str(c).strip() for c in df.columns]
    if spec.unpivot is not None:
        df = _unpivot(spec.unpivot, df)
    lower = {c.lower(): c for c in df.columns}
    year_end = spec.format in (*PAGE_FORMATS, "xlsx") or spec.unpivot is not None
    missing = [c.source for c in spec.columns if c.source not in df.columns and c.source.lower() not in lower]
    if missing:
        raise ValueError(f"columns not in the file: {missing}; the file has {list(df.columns)[:40]}")
    out = pd.DataFrame({c.name: _convert(c, df[c.source if c.source in df.columns else lower[c.source.lower()]],
                                          year_end)
                        for c in spec.columns})
    if ctx and "symbol" in ctx and spec.symbol and out[spec.symbol.column].isna().all():
        out[spec.symbol.column] = ctx["symbol"]
    n = len(out)
    req = [c.name for c in spec.columns if c.required]
    bad = out[req].isna().any(axis=1) if req else pd.Series(False, index=out.index)
    out = out[~bad].reset_index(drop=True)
    return out, {"rows_in": n, "rows_rejected": int(bad.sum()), "refused": refused}


class NeedsModel(RuntimeError):
    """A document feed was run where no model is available; it isn't broken."""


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
        limit_urls: int | None = None, reader=None) -> tuple[pd.DataFrame, dict]:
    """Fetch and parse every URL the spec needs. Missing days (404 on a holiday) are skipped."""
    params, headers = api_key_args(spec)
    frames, stats = [], {"urls": 0, "fetched": 0, "missing": 0, "rows_in": 0, "rows_rejected": 0, "errors": [], "refused": []}
    queue, robots = urls_for(spec, start, end, symbols)[:limit_urls], {}
    roots, cap = {u for u, _ in queue}, min(limit_urls or MAX_PAGES, MAX_PAGES)
    for url, ctx in queue:                               # a page's links join the queue while it runs
        stats["urls"] += 1
        try:
            if spec.source.kind == "scrape" and not fetch.robots_allow(url, robots):
                raise fetch.FetchError(f"the site's robots.txt asks programs not to read {url}")
            raw, _, final = fetch.get(url, params=params or None, headers=headers or None, allowed_hosts=set(spec.hosts),
                                  service=apis.FEED_PREFIX + spec.name)
        except fetch.FetchError as e:
            if "HTTP 404" in str(e) and spec.mode == "daily":
                stats["missing"] += 1
                continue
            msg, key = str(e), os.environ.get(spec.api_key_env) if spec.api_key_env else None
            stats["errors"].append(msg.replace(key, "***") if key else msg)
            continue
        stats["fetched"] += 1
        if spec.follow and url in roots:
            have = {u for u, _ in queue}
            queue += [(u, {"url": u}) for u in _links(raw, final, spec.follow) if u not in have][:max(0, cap - len(queue))]
        df, st = parse(spec, raw, ctx, reader)
        stats["refused"] += st["refused"]
        stats["rows_in"] += st["rows_in"]
        stats["rows_rejected"] += st["rows_rejected"]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[c.name for c in spec.columns])
    if spec.format == "pages":
        df = df.drop_duplicates(spec.key, ignore_index=True)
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

