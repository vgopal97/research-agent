"""news_search for one research round: World News API and Benzinga behind our own budgets,
cache and log. Articles are saved, so repeats and back-dated runs cost no quota."""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable

from research_agent.health import apis
from research_agent.news import providers as P
from research_agent.news import store as N
from research_agent.state.store import Store, utcnow
from research_agent.tools.common import ToolError

PER_WORKER = 4
FRESH_TTL, PAST_TTL = timedelta(hours=12), timedelta(days=30)   # a window that ended days ago won't change
MAX_DAYS = 365
SHOW = 12                     # articles the model sees
MAX_SOURCES = 8
POINTS_FLOOR = 15.0           # never take the provider's own count below this (no overage charges)
WN_CACHE = timedelta(minutes=45)   # only with news_store_worldnews (their written permission); see strip_world_news

TOOL = {
    "name": "news_search",
    "description": "News articles about a stock, or on a theme, from licensed news APIs (World News API: Indian "
                   "business press and world news, with sentiment; Benzinga via Alpaca: ticker-tagged US market "
                   "news). "
                   "Give symbol + exchange for a stock (the company name is looked up), or query for a theme or "
                   "event ('RBI repo rate', 'Nvidia export curbs'). Returns dated headlines, short summaries, "
                   "sentiment (-1..1) and counts. News is UNVERIFIED reporting: use it for what happened and "
                   "what is being said, then confirm figures in the database or a filing.",
    "input_schema": {"type": "object", "properties": {
        "symbol": {"type": "string"},
        "exchange": {"type": "string", "enum": ["NSE", "US"]},
        "query": {"type": "string", "description": "theme or event words, 3-100 characters (all words must appear)"},
        "company": {"type": "string", "description": "optional: the name to search for instead of the looked-up one"},
        "start": {"type": "string", "description": "YYYY-MM-DD (default: 30 days before end)"},
        "end": {"type": "string", "description": "YYYY-MM-DD (default: today)"}},
        "additionalProperties": False}}
TOOLS = [TOOL]
NAMES = (TOOL["name"],)


@dataclass
class NewsAccess:
    store: Store
    topic_id: int
    drop_id: int | None                        # None: a stakeholder's question, outside a round (set `since`)
    searches: int                              # live searches allowed this round (0: no news tool)
    daily_points: float
    as_of: datetime | None = None
    store_worldnews: bool = False              # World News API agreed in writing to longer storage
    name_of: Callable[[str, str], str] = lambda exchange, symbol: ""
    since: datetime | None = None              # count only what was used from here on
    reserved: int = 0
    by_worker: Counter = field(default_factory=Counter)
    lock: threading.Lock = field(default_factory=threading.Lock)
    key_locks: dict = field(default_factory=dict)

    @classmethod
    def for_round(cls, store: Store, topic: dict, drop_id: int | None, as_of=None,
                  name_of: Callable[[str, str], str] | None = None) -> "NewsAccess":
        gs = store.get_settings()
        names = {(s["exchange"], s["symbol"].upper()): s.get("name") or "" for s in topic["stocks"]}

        def lookup(exchange: str, symbol: str) -> str:
            return names.get((exchange, symbol.upper())) or (name_of(exchange, symbol) if name_of else "")

        n = topic["config"].get("news_searches_per_round", 10)
        if not cls.has_provider():
            n = 0
        return cls(store, topic["topic_id"], drop_id, searches=n, daily_points=gs.news_daily_points,
                   as_of=as_of, store_worldnews=gs.news_store_worldnews, name_of=lookup)

    @staticmethod
    def has_provider() -> bool:
        return P.has_key(P.WORLDNEWS) or P.us_provider() is not None

    @property
    def enabled(self) -> bool:
        return self.searches > 0

    # ---- the tool ------------------------------------------------------------------------------
    def search(self, args: dict, caller: str = "") -> dict:
        if not self.enabled:
            raise ToolError("news search is off for this topic")
        if not self.store_worldnews:
            N.purge_provider(self.store.eng, P.WORLDNEWS, WN_CACHE)
        symbol = str(args.get("symbol") or "").strip().upper()
        exchange = str(args.get("exchange") or "").strip().upper() or None
        query = P.clean_query(args.get("query") or "")
        if symbol and exchange not in ("NSE", "US"):
            raise ToolError("give exchange (NSE or US) with symbol")
        if not symbol and len(query) < 3:
            raise ToolError("give symbol + exchange, or a query of at least 3 characters")
        today = (self.as_of or utcnow()).date()
        start, end = P.window(_date(args.get("start")), _date(args.get("end")), today, MAX_DAYS)
        company = P.clean_query(args.get("company") or "") or (
            P.company_query(self.name_of(exchange, symbol), symbol) if symbol else "")
        text = company if symbol else query
        out = {"tool": "news_search", "verification": "UNVERIFIED news reports: say what was reported and when; "
               "confirm figures in the database or a filing before relying on them",
               "stock": f"{exchange}:{symbol}" if symbol else None, "search_text": text,
               "window": f"{start} to {end}", "found": {}, "notes": []}
        if self.as_of is not None:
            if not symbol:
                raise ToolError("a back-dated run can only read news already saved for a stock")
            arts = N.for_stock(self.store.eng, exchange, symbol, _dt(start), _dt(end, True))
            out["notes"].append("back-dated run: saved articles only")
            return self._present(out, arts)
        with self.lock:
            klock = self.key_locks.setdefault(f"{exchange}:{symbol}:{text}:{start}:{end}", threading.Lock())
        with klock:
            arts = self._live(out, symbol, exchange, text, start, end, caller)
        if symbol:   # what the daily sweep already saved for this stock
            arts += N.for_stock(self.store.eng, exchange, symbol, _dt(start), _dt(end, True))
        return self._present(out, arts)

    def _live(self, out: dict, symbol: str, exchange: str | None, text: str, start: date, end: date,
              caller: str) -> list[dict]:
        link = (exchange, symbol) if symbol else None
        ttl = PAST_TTL if end < utcnow().date() - timedelta(days=1) else FRESH_TTL
        arts: list[dict] = []
        us = P.us_provider() if symbol and exchange == "US" else None
        if us:
            key = f"{'al' if us == P.ALPACA else 'bz'} {symbol} {start} {end}"
            arts += self._fetch(us, key, ttl, link, caller, out, lambda: P.us_news(us, symbol, start, end))
            if us == P.BENZINGA and not out["found"].get(P.BENZINGA):
                out["notes"].append("Benzinga had nothing for this stock (the current key covers Dow 30 stocks only)")
        if P.has_key(P.WORLDNEWS) and len(text) >= 3:
            country = {"NSE": "in", "US": "us"}.get(exchange or "")
            key = f"wn {text.lower()} {country or '-'} {'title' if symbol else 'all'} {start} {end}"
            arts += self._fetch(P.WORLDNEWS, key, ttl if self.store_worldnews else WN_CACHE, link, caller, out,
                                lambda: P.worldnews_search(text, start=_dt(start), end=_dt(end, True), country=country,
                                                           title_only=bool(symbol), number=30))
        return arts

    def _fetch(self, provider: str, key: str, ttl: timedelta, link, caller: str, out: dict, call) -> list[dict]:
        eng = self.store.eng
        keep = provider != P.WORLDNEWS or self.store_worldnews   # their terms: no storing, no caching
        hit = N.cached(eng, provider, key, ttl) if keep else None
        row = dict(topic_id=self.topic_id, drop_id=self.drop_id, worker=caller[:40], kind="search", provider=provider,
                   key=key)
        if hit:
            N.log(eng, **row, points=0.0, available=hit["available"], article_ids=hit["article_ids"], cached=True,
                  ok=True)
            out["found"][provider] = hit["available"] or 0
            return N.articles(eng, hit["article_ids"] or [])
        if apis.blocked(provider):
            out["notes"].append(f"{apis.label(provider)} is {apis.blocked(provider)} on the health page")
            return []
        why = self._take(provider, caller)
        if why:
            out["notes"].append(why)
            return []
        try:
            page = call()
        except (P.NewsError, apis.ServiceDisabled) as e:
            N.log(eng, **row, points=0.0, ok=False, error=str(e)[:500])
            out["notes"].append(str(e))
            return []
        finally:
            with self.lock:
                self.reserved -= 1
        if not keep:       # used for this answer only; nothing of the articles is written down
            N.log(eng, **row, points=page.points, points_left=page.points_left, available=page.available, ok=True)
            out["found"][provider] = page.available if page.available is not None else len(page.articles)
            return [{**a, "article_id": f"wn:{a['ext_id']}"} for a in page.articles if a.get("published_at")]
        ids = N.save(eng, page.articles, link)
        N.log(eng, **row, points=page.points, points_left=page.points_left, available=page.available,
              article_ids=ids, ok=True)
        out["found"][provider] = page.available if page.available is not None else len(ids)
        return N.articles(eng, ids)

    def _take(self, provider: str, caller: str) -> str | None:
        """Reserve one live call, or say why not."""
        with self.lock:
            if N.calls_in_round(self.store.eng, self.drop_id, self.since) + self.reserved >= self.searches * 2:  # 2 providers
                return f"this round's news searches are used up ({self.searches}); work with what you have"
            if caller.startswith("worker ") and self.by_worker[caller] >= PER_WORKER * 2:
                return f"you have used your {PER_WORKER} news searches; work with what you have"
            if provider == P.WORLDNEWS:
                why = points_left_reason(self.store, self.daily_points)
                if why:
                    return why
            self.reserved += 1
            self.by_worker[caller] += 1
        return None

    # ---- what the model sees -------------------------------------------------------------------------
    def _present(self, out: dict, arts: list[dict]) -> dict:
        seen, uniq = set(), []
        for a in sorted(arts, key=lambda a: a["published_at"], reverse=True):
            k = " ".join(a["title"].lower().split())[:80]
            if k in seen or a["article_id"] in seen:
                continue
            seen |= {k, a["article_id"]}
            uniq.append(a)
        sent = [a["sentiment"] for a in uniq if a["sentiment"] is not None]
        out["articles_found"] = len(uniq)
        out["by_source"] = dict(Counter(a["domain"] or a["provider"] for a in uniq).most_common(8))
        out["avg_sentiment"] = round(sum(sent) / len(sent), 3) if sent else None
        out["articles"] = [{"published_utc": f"{a['published_at']:%Y-%m-%d %H:%M}", "provider": a["provider"],
                            "source": a["domain"] or a["provider"],
                            "title": a["title"][:200], "summary": (a["summary"] or "")[:250],
                            "sentiment": None if a["sentiment"] is None else round(a["sentiment"], 2),
                            "url": a["url"]} for a in uniq[:SHOW]]
        out["sources"] = [{"url": a["url"], "domain": a["domain"], "title": a["title"][:200], "provider": a["provider"]}
                          for a in uniq[:MAX_SOURCES] if a["url"]]
        if not uniq:
            out["notes"].append("no articles found: try the company's short name in company, or a wider window")
        return out


def points_left_reason(store: Store, daily_points: float, extra: float = 0.0) -> str | None:
    day = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)     # the quota resets at 00:00 UTC
    used = N.points_since(store.eng, day)
    if used + 1.3 + extra > daily_points:
        return f"today's World News API allowance ({daily_points:.0f} points) is used up"
    left = N.last_points_left(store.eng, day)
    if left is not None and left < POINTS_FLOOR:
        return f"World News API has only {left:.0f} points left today"
    return None


def _date(s) -> date | None:
    try:
        return date.fromisoformat(str(s)[:10]) if s else None
    except ValueError:
        raise ToolError(f"bad date {s!r}: use YYYY-MM-DD") from None


def _dt(d: date, end: bool = False) -> datetime:
    return datetime(d.year, d.month, d.day, 23, 59, 59) if end else datetime(d.year, d.month, d.day)



# ---- World News API's terms: no storing ----------------------------------------------------------------
STRIPPED = "World News API text removed after the round (their terms allow no storing)"


def strip_world_news(store: Store, *, drop_id: int | None = None, older_than: timedelta | None = None,
                     since: datetime | None = None) -> int:
    """Remove World News API article text (titles, summaries, sentiment) from saved news_search
    evidence: of one round when it ends, or of anything older than `older_than` (a crashed run).
    Links, dates and source names stay, so the drop's list of sources still works."""
    import json
    import re

    from sqlalchemy import select, update

    from research_agent.state import schema as S

    if store.get_settings().news_store_worldnews:
        return 0
    e = S.evidence
    q = select(e.c.evidence_id, e.c.content).where(e.c.source_ref.like("news_search %"))
    if drop_id is not None:
        q = q.where(e.c.drop_id == drop_id)
    if older_than is not None:
        q = q.where(e.c.created_at < utcnow() - older_than)
    if since is not None:
        q = q.where(e.c.created_at >= since)
    n = 0
    with store.eng.begin() as c:
        for eid, content in c.execute(q).all():
            if not content or STRIPPED in content or '"worldnews"' not in content:
                continue
            try:
                o = json.loads(content)
            except ValueError:                       # cut at the size cap: keep the links only
                o = {"tool": "news_search", "sources": [{"url": u} for u in
                                                        dict.fromkeys(re.findall(r'"url": "(https?://[^"\\]+)"', content))]}
            wn = lambda x: x.get("provider") in (None, P.WORLDNEWS)   # noqa: E731
            o["articles"] = [({k: a.get(k) for k in ("published_utc", "provider", "source", "url")} if wn(a) else a)
                             for a in o.get("articles") or []]
            o["sources"] = [({k: s.get(k) for k in ("url", "domain", "provider")} if wn(s) else s)
                            for s in o.get("sources") or []]
            o.pop("avg_sentiment", None)
            o.pop("search_text", None)
            o["note"] = STRIPPED
            c.execute(update(e).where(e.c.evidence_id == eid).values(content=json.dumps(o, default=str)))
            n += 1
    return n
