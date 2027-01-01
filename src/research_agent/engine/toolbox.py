"""Database tools for workers. Every successful call is saved as evidence with an ID the
model must cite (E12). Output is capped so summarising happens in code, not in context.

Shared across the workers of a drop: one read-only DuckDB connection (a cursor per call),
a query cache (the same call by two workers runs once), and the evidence store.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from urllib.parse import urlparse

from research_agent.engine import telemetry
from research_agent.state.store import Store
from research_agent.tools.catalog_search import catalog_search
from research_agent.tools.common import ToolError
from research_agent.tools.event_study import event_study
from research_agent.tools.filings import filings, from_edgar
from research_agent.tools.price_stats import price_stats
from research_agent.tools.series import TOOL as SERIES_TOOL
from research_agent.tools.series import series_stats
from research_agent.tools.sql import run_sql

MAX_CHARS = 8000  # about 2,000 tokens

_EXCH = {"type": "string", "enum": ["NSE", "US"], "description": "Exchange of the symbol"}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}

TOOLS = [
    {"name": "price_stats",
     "description": "Split/bonus-adjusted return, volatility, drawdown, beta and liquidity for one stock "
                    "over a window, versus its market benchmark (Nifty 50 for NSE, QQQ for US). "
                    "Returns are fractions (0.042 = 4.2%).",
     "input_schema": {"type": "object", "properties": {
         "symbol": {"type": "string"}, "exchange": _EXCH, "start": _DATE, "end": _DATE},
         "required": ["symbol", "exchange", "start", "end"], "additionalProperties": False}},
    {"name": "event_study",
     "description": "Market-model event study: cumulative abnormal returns (CAR) around event dates with "
                    "t-statistics. Use for results days, announcements, policy dates. Returns are fractions.",
     "input_schema": {"type": "object", "properties": {
         "symbol": {"type": "string"}, "exchange": _EXCH,
         "event_dates": {"type": "array", "items": {"type": "string"},
                         "description": "Dates or UTC timestamps; a US filing's `event` field works as is"},
         "pre": {"type": "integer", "description": "Trading days before day 0 (default 5)"},
         "post": {"type": "integer", "description": "Trading days after day 0 (default 10)"}},
         "required": ["symbol", "exchange", "event_dates"], "additionalProperties": False}},
    {"name": "filings",
     "description": "US SEC filings for a stock (10-K, 10-Q, 8-K with items; 8-K item 2.02 = results). "
                    "US only.",
     "input_schema": {"type": "object", "properties": {
         "symbol": {"type": "string"},
         "forms": {"type": "array", "items": {"type": "string"}},
         "items": {"type": "array", "items": {"type": "string"}},
         "start": _DATE, "end": _DATE},
         "required": ["symbol"], "additionalProperties": False}},
    {"name": "sql",
     "description": "One read-only DuckDB SQL query over the whole market database (at most 50 rows back; "
                    "aggregate in SQL). Use views prices_latest, price_adjustments_latest, "
                    "index_levels_latest, fx_rates_latest, driver_series_latest (yields, oil, gas, "
                    "dollar, VIX, bitcoin) and tables securities, security_ids, "
                    "corporate_actions, index_members, filings, catalog. In security_ids a ticker is in value,"
                    " with id_type 'US' or 'NSE' (never 'ticker' or 'symbol'). Use catalog_search first if unsure.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"], "additionalProperties": False}},
    {"name": "catalog_search",
     "description": "Search the data catalog (what datasets exist, their columns and coverage).",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"], "additionalProperties": False}},
    {"name": "request_data",
     "description": "Ask for data or information that isn't in the database (search the catalog first): figures, "
                    "or facts the news and feeds don't carry (contracts, plans, rules, events), which the data agent can "
                    "gather from web pages. The data agent "
                    "works on it after this drop; you get no data now, so keep working with what you have.",
     "input_schema": {"type": "object", "properties": {
         "need": {"type": "string", "description": "the data, as specific as you can: fields, market, frequency"},
         "link": {"type": "string", "description": "one line on how it links to the topic's stocks; name them"}},
         "required": ["need", "link"], "additionalProperties": False}},
]

from research_agent.dataagent.feedback import TOOL as _DISPUTE  # noqa: E402

TOOLS.append(_DISPUTE)

from research_agent.graph import agents as _graph  # noqa: E402

TOOLS += _graph.RESEARCH_TOOLS
from research_agent.webaccess import access as webaccess  # noqa: E402

TOOLS += webaccess.TOOLS
from research_agent.news import access as newsaccess  # noqa: E402

TOOLS += newsaccess.TOOLS
from research_agent.market import live  # noqa: E402

TOOLS.append(live.TOOL)


MAX_QUESTION_REQUESTS = 1       # data requests one emailed question may open


def _any_subject(t: dict) -> dict:
    """request_data without the rule that a stock must be named."""
    if t["name"] != "request_data":
        return t
    props = t["input_schema"]["properties"]
    return {**t, "input_schema": {**t["input_schema"], "properties": {
        **props, "link": {"type": "string", "description": "one line on what this data tells us about the question"}}}}


@dataclass
class Toolbox:
    con: object                 # duckdb read-only connection
    store: Store
    topic_id: int
    drop_id: int | None         # None: a lookup outside a round (a stakeholder's question)
    as_of: object = None
    cache: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    key_locks: dict = field(default_factory=dict)
    topic: dict | None = None               # set by the drop, for request_data scope checks
    hypothesis_ids: set = field(default_factory=set)
    web: object = None                      # webaccess.access.WebAccess, set by the drop; None: no web
    news: object = None                     # news.access.NewsAccess, set by the drop; None: no news

    asked: int = 0                          # data requests opened outside a round

    @property
    def any_data(self) -> bool:
        return bool(self.topic and self.topic["config"].get("any_data"))

    def company_name(self, exchange: str, symbol: str) -> str:
        from research_agent.news.sweep import name_lookup

        return name_lookup(self.con)(exchange, symbol)

    def tools(self) -> list[dict]:
        """The tools a worker gets: no web tools when web access is off for the topic."""
        off = set()
        if self.web is None or not self.web.enabled:
            off |= set(webaccess.NAMES)
        if self.news is None or not self.news.enabled:
            off |= set(newsaccess.NAMES)
        if self.as_of is not None or not live.available():     # a back-dated run must not see today's price
            off |= set(live.NAMES)
        if self.any_data:
            return [_any_subject(t) for t in TOOLS if t["name"] not in off] + [SERIES_TOOL]
        return [t for t in TOOLS if t["name"] not in off]

    def _run(self, name: str, a: dict) -> dict:
        cur = self.con.cursor()
        try:
            if name == "price_stats":
                return price_stats(cur, a["symbol"], a["start"], a["end"], exchange=a.get("exchange", "NSE"),
                                   as_of=self.as_of)
            if name == "event_study":
                return event_study(cur, a["symbol"], a["event_dates"], pre=a.get("pre", 5), post=a.get("post", 10),
                                   exchange=a.get("exchange", "NSE"), as_of=self.as_of)
            if name == "filings":
                return filings(cur, a["symbol"], forms=a.get("forms"), items=a.get("items"), start=a.get("start"),
                               end=a.get("end"), as_of=self.as_of, fetch=from_edgar if self.any_data else None)
            if name == "live_price":
                if self.as_of is not None:
                    raise ToolError("live prices are not available in a back-dated run")
                return live.live_price(cur, a["symbols"], a["exchange"])
            if name == "series_stats":
                return series_stats(cur, a["series"], a["start"], a["end"], as_of=self.as_of)
            if name == "sql":
                return run_sql(cur, a["query"])
            if name == "catalog_search":
                return catalog_search(cur, a["query"])
        finally:
            cur.close()
        raise ToolError(f"unknown tool {name}")

    def call(self, name: str, args: dict, caller: str = "") -> tuple[str, int | None, bool]:
        """Run a tool. Returns (text for the model, evidence_id or None, is_error)."""
        if name == "request_data":
            return self._request_data(args, caller)
        if name in _graph.RESEARCH_NAMES:        # the graph is a map, so its answers get no evidence id
            text, err = (_graph.lookup(self.store, args) if name == "graph_lookup" else
                         _graph.propose(self.store, args, topic_id=self.topic_id, drop_id=self.drop_id, actor=caller))
            telemetry.emit("tool", topic_id=self.topic_id, drop_id=self.drop_id, worker=caller, tool=name,
                           ok=not err, ms=0, evidence_id=None, cached=False, error=text[:200] if err else None)
            return text[:MAX_CHARS], None, err
        if name == "dispute_data":
            from research_agent.dataagent.feedback import dispute

            topic = self.topic or self.store.get_topic(self.topic_id)
            hid = caller.split()[-1] if caller.startswith("worker ") else ""
            text, err = dispute(self.store, topic, self.drop_id, hid, str(args.get("dataset", "")),
                                str(args.get("problem", "")), str(args.get("detail", "")))
            telemetry.emit("tool", topic_id=self.topic_id, drop_id=self.drop_id, worker=caller, tool=name,
                           ok=not err, ms=0, evidence_id=None, cached=False, error=text[:200] if err else None)
            return text, None, err
        key = (name, json.dumps(args, sort_keys=True, default=str))
        with self.lock:
            klock = self.key_locks.setdefault(key, threading.Lock())
        with klock, telemetry.Timer() as tm:  # identical calls from parallel workers run once
            text, eid, err = self._call(name, args, key, caller)
        telemetry.emit("tool", topic_id=self.topic_id, drop_id=self.drop_id, worker=caller, tool=name, ok=not err,
                       ms=tm.ms, evidence_id=eid, cached=text.startswith(f"evidence_id: E{eid} (cached)"),
                       error=text[:200] if err else None)
        return text, eid, err

    def _call(self, name: str, args: dict, key, caller: str) -> tuple[str, int | None, bool]:
        with self.lock:
            hit = self.cache.get(key)
        if hit:
            eid, text = hit
            return f"evidence_id: E{eid} (cached)\n{text}", eid, False
        source_type = "tool"
        try:
            if name in webaccess.NAMES:
                out, source_type = self._web(name, args, caller)
            elif name in newsaccess.NAMES:
                if self.news is None:
                    raise ToolError("news search is not available in this run")
                out, source_type = self.news.search(args, caller), "web"     # news is unverified reporting
            else:
                out = self._run(name, args)
                if name in ("sql", "series_stats") and self._from_unverified_pages(key[1]):
                    source_type = "web"                  # what a website says stays unverified in a table too
        except (ToolError, KeyError, TypeError, ValueError) as e:
            return f"error: {e}", None, True
        except Exception as e:  # duckdb errors etc.: report, don't crash the worker
            return f"error: {e.__class__.__name__}: {e}", None, True
        text = json.dumps(out, default=str)
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS] + ' ... [truncated: narrow the query or aggregate in SQL]'
        eid = self.store.add_evidence(self.topic_id, self.drop_id, source_type,
                                      f"{name} {key[1]}" + (f" ({caller})" if caller else ""), text)
        with self.lock:
            self.cache[key] = (eid, text)
        return f"evidence_id: E{eid}\n{text}", eid, False

    def _from_unverified_pages(self, args: str) -> bool:
        from research_agent.state.store import StateError
        from research_agent.webaccess.policy import is_public_body

        for table in set(re.findall(r"\b(?:ds|scratch)_([a-z0-9_]+)", args.lower())):
            for name in (table, table.removesuffix("_latest")):
                try:
                    spec = self.store.feed(name)["spec"]
                except StateError:
                    continue
                if spec.get("format") == "pages" and not all(
                        is_public_body((urlparse(u).hostname or "").removeprefix("www."))
                        for u in [spec["url"], *spec.get("more_urls", [])]):
                    return True
        return False

    def _web(self, name: str, args: dict, caller: str) -> tuple[dict, str]:
        """Returns (result, evidence type): "filing" for an official document, else "web" (unverified)."""
        if self.web is None or self.as_of is not None:      # a back-dated run must not see today's web
            raise ToolError("web access is not available in this run")
        if name == "web_search":
            return self.web.search(args["query"], args.get("sites"), caller), "web"
        out, official = self.web.fetch(args["url"], args.get("find", ""), args.get("offset", 0), caller)
        return out, "filing" if official else "web"

    def _request_data(self, args: dict, caller: str) -> tuple[str, int | None, bool]:
        from research_agent.dataagent.service import submit_request

        topic = self.topic or self.store.get_topic(self.topic_id)
        hid = caller.split()[-1] if caller.startswith("worker ") else str(args.get("hypothesis_id", ""))
        if self.drop_id is None and self.asked >= MAX_QUESTION_REQUESTS:
            return "one data request per question; answer with what you have", None, True
        text, rid = submit_request(self.store, topic, self.drop_id, self.hypothesis_ids, hid,
                                   str(args.get("need", "")), str(args.get("link", "")))
        if self.drop_id is None and self.any_data and text.startswith("logged"):
            from research_agent.engine.datamap import wake_when_it_lands

            self.asked += 1                      # a question's request: its arrival starts a round, then the answer
            wake_when_it_lands(self.store, self.topic_id, rid, str(args.get("need", ""))[:200], None)
        telemetry.emit("tool", topic_id=self.topic_id, drop_id=self.drop_id, worker=caller, tool="request_data",
                       ok=not text.startswith("request rejected"), ms=0, evidence_id=None, cached=False,
                       error=text[:200] if text.startswith("request rejected") else None)
        return text, None, text.startswith("request rejected")
