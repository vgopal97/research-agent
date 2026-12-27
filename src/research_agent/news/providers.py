"""World News API, Benzinga and Alpaca news clients. All return articles in one shape (see `_article`).

Alpaca's news is Benzinga's full feed for every US ticker, free with an Alpaca account; it is
used for US stocks when its keys are set, in place of the Benzinga sandbox key (Dow 30 only).

Calls go through health.apis, so each one is counted on the health page and refused when the
admin switched the service off. Keys come from the environment: WORLD_NEWS_API_KEY,
BENZINGA_API_KEY (BENNZINGA_API_KEY is accepted too)."""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import httpx

from research_agent.health import apis

WORLDNEWS, BENZINGA, ALPACA = "worldnews", "benzinga", "alpaca"
ALPACA_PAGE, ALPACA_MAX_PAGES = 50, 4
WORLDNEWS_URL = "https://api.worldnewsapi.com/search-news"
BENZINGA_URL = "https://api.benzinga.com/api/v2/news"
WORLDNEWS_ENV = ("WORLD_NEWS_API_KEY",)
BENZINGA_ENV = ("BENZINGA_API_KEY", "BENNZINGA_API_KEY")
TIMEOUT = 30.0
BODY_CHARS, SUMMARY_CHARS = 6000, 400
BENZINGA_PAGE, BENZINGA_MAX_PAGES = 50, 4     # the sandbox key returns 25 a page whatever we ask


class NewsError(RuntimeError):
    pass


@dataclass
class Page:
    articles: list[dict] = field(default_factory=list)
    available: int | None = None      # matches the provider says it has (World News API)
    points: float = 0.0               # World News API quota points this request cost
    points_left: float | None = None


def key(env: tuple[str, ...]) -> str:
    return next((os.environ[n] for n in env if os.environ.get(n)), "")


def has_key(provider: str) -> bool:
    if provider == ALPACA:
        from research_agent.adapters import alpaca

        return alpaca.has_key()
    return bool(key(WORLDNEWS_ENV if provider == WORLDNEWS else BENZINGA_ENV))


def us_provider() -> str | None:
    """Ticker-tagged US news: Alpaca (full Benzinga feed) if set up, else the Benzinga key."""
    return next((p for p in (ALPACA, BENZINGA) if has_key(p)), None)


def us_news(provider: str, symbol: str, start: date, end: date, client=None) -> Page:
    if provider == ALPACA:
        return alpaca_news(symbol, start=start, end=end, client=client)
    return benzinga_news([symbol], start=start, end=end, client=client)


def available(provider: str) -> bool:
    """Key present and not switched off on the health page."""
    return has_key(provider) and not apis.blocked(provider)


# ---- World News API ------------------------------------------------------------------------------
def worldnews_search(text: str, *, start: datetime, end: datetime, country: str | None = None,
                     language: str = "en", title_only: bool = True, number: int = 30,
                     client: httpx.Client | None = None) -> Page:
    """One search-news request (cost: 1 point + 0.01 per article returned)."""
    k = key(WORLDNEWS_ENV)
    if not k:
        raise NewsError("WORLD_NEWS_API_KEY is not set")
    text = clean_query(text)
    if len(text) < 3:
        raise NewsError("search text must be at least 3 characters")
    params = {"text": text, "language": language, "number": max(1, min(int(number), 100)),
              "earliest-publish-date": f"{start:%Y-%m-%d %H:%M:%S}", "latest-publish-date": f"{end:%Y-%m-%d %H:%M:%S}",
              "sort": "publish-time", "sort-direction": "DESC"}
    if title_only:
        params["text-match-indexes"] = "title"
    if country:
        params["source-country"] = country
    r = _get(WORLDNEWS, WORLDNEWS_URL, params, {"x-api-key": k}, client)
    body = r.json()
    return Page(articles=[_worldnews(a) for a in body.get("news") or []], available=body.get("available"),
                points=_float(r.headers.get("X-API-Quota-Request")) or 0.0,
                points_left=_float(r.headers.get("X-API-Quota-Left")))


def _worldnews(a: dict) -> dict:
    return _article(WORLDNEWS, a.get("id"), _parse_wn_time(a.get("publish_date")), a.get("title"), a.get("url"),
                    a.get("summary") or a.get("text"), a.get("text"), a.get("sentiment"), [], a.get("authors") or [])


def _parse_wn_time(s) -> datetime | None:
    try:
        return datetime.strptime(str(s)[:19], "%Y-%m-%d %H:%M:%S")      # the API's times are UTC
    except (TypeError, ValueError):
        return None


# ---- Benzinga ------------------------------------------------------------------------------------
def benzinga_news(tickers: list[str], *, start: date, end: date, max_pages: int = BENZINGA_MAX_PAGES,
                  client: httpx.Client | None = None) -> Page:
    """Ticker-tagged news, newest first, paged until a short page or max_pages."""
    k = key(BENZINGA_ENV)
    if not k:
        raise NewsError("BENZINGA_API_KEY is not set")
    out: list[dict] = []
    for page in range(max_pages):
        params = {"token": k, "tickers": ",".join(t.upper() for t in tickers[:50]), "dateFrom": f"{start:%Y-%m-%d}",
                  "dateTo": f"{end:%Y-%m-%d}", "pageSize": BENZINGA_PAGE, "page": page, "displayOutput": "full",
                  "sort": "created:desc"}
        r = _get(BENZINGA, BENZINGA_URL, params, {"accept": "application/json"}, client)
        try:
            items = r.json()
        except ValueError:
            items = []
        if not isinstance(items, list) or not items:
            break
        out += [_benzinga(a) for a in items]
        if len(items) < 25:              # a short page is the last (25 = the smallest page size we've seen)
            break
    seen, uniq = set(), []
    for a in out:
        if a["ext_id"] not in seen:
            seen.add(a["ext_id"])
            uniq.append(a)
    return Page(articles=uniq, available=len(uniq))


def _benzinga(a: dict) -> dict:
    try:
        when = parsedate_to_datetime(a.get("created") or "").astimezone(timezone.utc).replace(tzinfo=None)
    except (TypeError, ValueError):
        when = None
    tickers = [s.get("name") for s in a.get("stocks") or [] if isinstance(s, dict) and s.get("name")]
    return _article(BENZINGA, a.get("id"), when, a.get("title"), a.get("url"), a.get("teaser"), a.get("body"), None,
                    tickers, [a["author"]] if a.get("author") else [])


# ---- Alpaca (Benzinga's feed) -----------------------------------------------------------------------
def alpaca_news(symbol: str, *, start: date, end: date, max_pages: int = ALPACA_MAX_PAGES, client=None) -> Page:
    """GET /v1beta1/news for one ticker, newest first, with article text. `client`: an AlpacaClient
    (paced, counted as "alpaca" on the health page)."""
    from research_agent.adapters import alpaca

    try:
        c = client or alpaca.AlpacaClient()
    except alpaca.MissingKey as e:
        raise NewsError(str(e)) from None
    params = {"symbols": symbol.upper(), "start": f"{start:%Y-%m-%d}T00:00:00Z", "end": f"{end:%Y-%m-%d}T23:59:59Z",
              "limit": ALPACA_PAGE, "include_content": "true", "sort": "desc"}
    out, token = [], None
    try:
        for _ in range(max_pages):
            data = c.get("/v1beta1/news", {**params, **({"page_token": token} if token else {})})
            out += [_alpaca(a) for a in data.get("news") or []]
            token = data.get("next_page_token")
            if not token:
                break
    except apis.ServiceDisabled:
        raise
    except (RuntimeError, httpx.HTTPError) as e:
        raise NewsError(f"Alpaca news: {e}"[:300]) from None
    return Page(articles=out, available=len(out))


def _alpaca(a: dict) -> dict:
    try:
        when = datetime.fromisoformat(str(a.get("created_at")).replace("Z", "+00:00")).astimezone(timezone.utc)
        when = when.replace(tzinfo=None)
    except (TypeError, ValueError):
        when = None
    return _article(ALPACA, a.get("id"), when, a.get("headline"), a.get("url"), a.get("summary"), a.get("content"),
                    None, [s for s in a.get("symbols") or [] if isinstance(s, str)],
                    [a["author"]] if a.get("author") else [])


# ---- shared --------------------------------------------------------------------------------------
def _get(provider: str, url: str, params: dict, headers: dict, client: httpx.Client | None) -> httpx.Response:
    own = client is None
    c = client or apis.client(provider, timeout=TIMEOUT)
    try:
        r = c.get(url, params=params, headers=headers)
    except apis.ServiceDisabled:
        raise
    except httpx.HTTPError as e:
        raise NewsError(f"{apis.label(provider)}: {e.__class__.__name__}") from None
    finally:
        if own:
            c.close()
    if r.status_code in (401, 403):
        raise NewsError(f"{apis.label(provider)} refused the key (HTTP {r.status_code})")
    if r.status_code == 402:
        raise NewsError(f"{apis.label(provider)}: today's quota is used up (HTTP 402)")
    if r.status_code == 429:
        raise NewsError(f"{apis.label(provider)}: rate limited (HTTP 429); try later")
    if r.status_code >= 400:
        raise NewsError(f"{apis.label(provider)}: HTTP {r.status_code}: {r.text[:200]}")
    return r


def _article(provider, ext_id, published, title, url, summary, body, sentiment, tickers, authors) -> dict:
    return {"provider": provider, "ext_id": str(ext_id or url or title)[:64], "published_at": published,
            "title": plain(title)[:500], "url": url or None, "domain": domain(url),
            "summary": plain(summary)[:SUMMARY_CHARS], "body": plain(body)[:BODY_CHARS],
            "sentiment": _float(sentiment), "tickers": tickers, "authors": [str(x)[:100] for x in authors][:5]}


def plain(s) -> str:
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", str(s or ""), flags=re.S | re.I)
    s = html.unescape(re.sub(r"<[^>]+>", " ", s))
    return " ".join(s.split())


def domain(url) -> str:
    try:
        return (urlparse(str(url)).hostname or "").removeprefix("www.")
    except ValueError:
        return ""


def clean_query(s: str) -> str:
    return " ".join(str(s or "").replace('"', " ").split())[:100]


def _float(x) -> float | None:
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


_SUFFIX = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|holdings?|group|the|"
    r"ordinary|common|class [a-z]|shares?|stock|ads|adr|american depositary|n\.?v|s\.?a|ag|se|"
    r"\(the\)|india|industries)\b\.?", re.I)


def company_query(name: str, symbol: str) -> str:
    """A search phrase for a company: its name without legal suffixes and share-class words
    ("Old Dominion Freight Line, Inc. Common Stock" -> "Old Dominion Freight Line")."""
    s = re.sub(r"[,.()]", " ", str(name or ""))
    words = _SUFFIX.sub(" ", s).split()[:3]        # the search ANDs every word, so fewer words find more
    s = " ".join(words)
    return s if len(s) >= 3 else symbol


def window(start: date | None, end: date | None, today: date, max_days: int) -> tuple[date, date]:
    end = min(end or today, today)
    start = start or end - timedelta(days=30)
    if start > end:
        start, end = end, start
    return max(start, end - timedelta(days=max_days)), end
