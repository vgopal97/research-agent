"""Outside services (APIs): one switch, quota and request counter per service.

Every outside call goes through here: HTTP adapters use `client(service)` (or `transport()`),
the LLM wrapper and the mail transport call `check()` and `record()` directly. A call to a
service the admin switched off (or that hit its quota with "pause when quota is hit" on)
raises ServiceDisabled before anything goes out.

Counts are buffered in memory and written to the state database (api_usage, api_services)
every few seconds and at exit, so a load of thousands of requests costs few writes. The
database is the one the process's Store opened (Store binds it); with none bound, calls go
through and nothing is recorded.
"""

from __future__ import annotations

import atexit
import os
import re
import ssl
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import httpx
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from research_agent.health.redact import redact
from research_agent.state import schema as S


@dataclass(frozen=True)
class Service:
    label: str
    kind: str                  # llm | market | mail | web | feed
    env: tuple[str, ...] = ()  # any one of these set = credentials present
    note: str = ""
    critical: str = ""         # what stops when it's off (shown as a warning)


SERVICES: dict[str, Service] = {
    "openai": Service("OpenAI", "llm", ("OPENAI_API_KEY",), "Billed per token; the budgets on Settings cap spend.",
                      "every model call that uses OpenAI: drops, replies, the data agent"),
    "anthropic": Service("Anthropic", "llm", ("ANTHROPIC_API_KEY",), "Billed per token.",
                         "every model call that uses Anthropic"),
    "google": Service("Google Gemini", "llm", ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "Billed per token.",
                      "every model call that uses Gemini"),
    "nse": Service("NSE archives", "market", (), "Daily bhavcopy, indices, corporate actions. No key."),
    "bse": Service("BSE", "market", (), "Weekly list of BSE-listed companies for the knowledge graph. No key."),
    "upstox": Service("Upstox (NSE live prices)", "market", ("UPSTOX_ANALYTICS_TOKEN",),
                      "Live NSE prices, and a check of our price history. The read-only token lasts one year.",
                      "live NSE prices for research"),
    "alpaca": Service("Alpaca (US prices, news)", "market", ("ALPACA_API_KEY_ID", "APCA_API_KEY_ID"),
                      "Daily US prices, splits and dividends, live prices from the IEX exchange, and Benzinga's US news "
                      "for news_search. When it is off or fails, Massive loads the daily prices.",
                      "live US prices and US news; daily prices move to Massive"),
    "massive": Service("Massive (US prices)", "market", ("MASSIVE_API_KEY", "POLYGON_API_KEY"),
                       "US ticker list, and the backup for daily prices. Free plan: 5 calls per minute "
                       "(paced in code, MASSIVE_CALLS_PER_MIN)."),
    "edgar": Service("SEC EDGAR", "market", ("SEC_USER_AGENT",), "US filings. SEC allows 10 requests per second."),
    "fred": Service("FRED", "market", (), "USD/INR and the daily series behind the graph's drivers. No key."),
    "nasdaq": Service("Nasdaq-100 list", "market", (), "api.nasdaq.com. No key."),
    "mail_send": Service("Email sending (SMTP)", "mail", ("RA_MAIL_PASSWORD",),
                         "Gmail allows about 500 recipients a day. Emails not sent while this is off are not resent.",
                         "drop, plan and admin emails"),
    "mail_read": Service("Email reading (IMAP)", "mail", ("RA_MAIL_PASSWORD",),
                         "Stakeholder replies and plan approvals by email.", "reading replies and approvals"),
    "web_search": Service("Web search (research)", "web", (), "Searches the workers ask for. The model provider runs and "
                          "bills them; limits per round and per day are on Settings.", "the workers' web searches"),
    "web": Service("Web pages", "web", (), "Pages the workers and the data scout read."),
    "worldnews": Service("World News API", "news", ("WORLD_NEWS_API_KEY",),
                         "News with full text and sentiment; the main source for Indian stocks and themes. "
                         "1 point a search + 0.01 an article; daily caps on Settings (news_daily_points).",
                         "the workers' news_search and the daily news sweep"),
    "benzinga": Service("Benzinga news", "news", ("BENZINGA_API_KEY", "BENNZINGA_API_KEY"),
                        "Ticker-tagged US market news. The current key is a sandbox: Dow 30 stocks only.",
                        "US news in news_search and the daily sweep"),
}
FEED_PREFIX = "feed:"
NO_ERROR_STATUS = {404}           # "not there" is an answer, not a failure
FLUSH_EVERY_S, FLUSH_EVERY_N, STATUS_TTL_S = 5.0, 50, 15.0
ON_LIMIT = ("continue", "stop", "fallback")
CALLS_KEEP_DAYS = 30

# What we know about each service's plan; the admin can change any of it on the APIs page.
DEFAULT_PLANS: dict[str, dict] = {
    "openai": dict(plan="Pay as you go", limits="Usage-tier rate limits; spend capped by the budgets on Settings",
                   resets="monthly billing", billing_url="https://platform.openai.com/settings/organization/billing"),
    "anthropic": dict(plan="Pay as you go", limits="Usage-tier rate limits; spend capped by the budgets on Settings",
                      resets="monthly billing", billing_url="https://platform.claude.com/settings/billing"),
    "google": dict(plan="Gemini API", limits="Per-project rate limits", billing_url="https://aistudio.google.com/"),
    "upstox": dict(plan="Free Analytics Token", cost_usd_month=0.0,
                   limits="50 calls a second, 500 a minute, 2,000 per 30 minutes",
                   billing_url="https://account.upstox.com/developer/apps"),
    "alpaca": dict(plan="Free (Basic)", cost_usd_month=0.0,
                   limits="200 calls a minute; live prices from IEX only, all exchanges after 15 minutes",
                   billing_url="https://app.alpaca.markets/"),
    "massive": dict(plan="Free (Basic)", cost_usd_month=0.0, limits="5 calls a minute, end-of-day data",
                    billing_url="https://massive.com/dashboard"),
    "edgar": dict(plan="Free public API", cost_usd_month=0.0, limits="10 requests a second; contact in User-Agent"),
    "nse": dict(plan="Free public archives", cost_usd_month=0.0),
    "fred": dict(plan="Free public data", cost_usd_month=0.0),
    "nasdaq": dict(plan="Free public endpoint", cost_usd_month=0.0),
    "mail_send": dict(plan="Gmail (free)", cost_usd_month=0.0, limits="About 500 recipients a day",
                      resets="rolling 24 hours"),
    "mail_read": dict(plan="Gmail (free)", cost_usd_month=0.0),
    "web_search": dict(plan="Billed by the model provider", limits="About $10 per 1,000 searches, plus tokens"),
    "web": dict(plan="Public web pages", cost_usd_month=0.0),
    "worldnews": dict(plan="World News API Reporter", cost_usd_month=39.0,
                      limits="500 points a day (search = 1 point + 0.01 per result)", resets="05:30 IST daily",
                      billing_url="https://worldnewsapi.com/console/"),
    "benzinga": dict(plan="Benzinga sandbox key", cost_usd_month=0.0, limits="Dow 30 tickers only, 25 per page"),
}
# Feeds are named by the data agent; recognise known paid APIs by host.
HOST_PLANS: dict[str, dict] = {
    "worldnewsapi.com": dict(plan="World News API Reporter", cost_usd_month=39.0,
                             limits="500 points a day (search = 1 point + 0.01 per result)", resets="05:30 IST daily",
                             billing_url="https://worldnewsapi.com/console/"),
    "benzinga.com": dict(plan="Benzinga sandbox key", cost_usd_month=0.0, limits="Dow 30 tickers only, 25 per page"),
}
# A model provider's own "you're out" errors: rate limits pass in minutes, quota and billing in hours.
_RATE = re.compile(r"\b429\b|rate.?limit|too many requests", re.I)
_QUOTA = re.compile(r"insufficient_quota|quota|exceeded your current|credit balance|billing|\b402\b", re.I)
RATE_COOLDOWN, QUOTA_COOLDOWN = timedelta(minutes=2), timedelta(hours=1)


class ServiceDisabled(RuntimeError):
    def __init__(self, service: str, reason: str):
        self.service, self.reason = service, reason
        super().__init__(f"{label(service)} is {reason} on the health page")


def label(service: str) -> str:
    if service.startswith(FEED_PREFIX):
        return f"feed {service[len(FEED_PREFIX):]}"
    s = SERVICES.get(service)
    return s.label if s else service


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def day_key(dt: datetime | None = None) -> str:
    return (dt or utcnow()).strftime("%Y-%m-%d")


@dataclass
class _Pending:
    requests: int = 0
    errors: int = 0
    ms: int = 0
    tokens: int = 0
    last_ok: datetime | None = None
    last_error: tuple[datetime, str] | None = None
    trailing_errors: int = 0     # errors since the last success in this batch
    had_ok: bool = False


@dataclass
class _Tracker:
    engine: Engine | None = None
    pending: dict[tuple[str, str], _Pending] = field(default_factory=dict)
    n_pending: int = 0
    last_flush: float = field(default_factory=time.monotonic)
    calls: list[dict] = field(default_factory=list)
    status: dict[str, dict] = field(default_factory=dict)
    plans: dict[str, dict] = field(default_factory=dict)
    status_at: float = 0.0
    lock: threading.RLock = field(default_factory=threading.RLock)


_T = _Tracker()


def bind(engine: Engine | None) -> None:
    """Record into this database from now on (Store does this when it opens one)."""
    with _T.lock:
        if _T.engine is not None and _T.engine is not engine:
            _flush_locked()
        _T.engine = engine
        _T.status, _T.plans, _T.status_at = {}, {}, 0.0


def bound() -> Engine | None:
    return _T.engine


# ---- status: switches and quotas -------------------------------------------------------------
def _load_status() -> dict[str, dict]:
    if _T.engine is None:
        return {}
    now = time.monotonic()
    if now - _T.status_at > STATUS_TTL_S:
        with _T.engine.connect() as c:
            _T.status = {r["service"]: dict(r) for r in c.execute(select(S.api_services)).mappings()}
            _T.plans = {r["service"]: dict(r) for r in c.execute(select(S.api_plans)).mappings()}
        _T.status_at = now
    return _T.status


def invalidate() -> None:
    with _T.lock:
        _T.status_at = 0.0


def usage(service: str, since_day: str) -> int:
    """Requests from since_day (inclusive) to now, including what isn't written yet."""
    n = sum(p.requests for (s, d), p in _T.pending.items() if s == service and d >= since_day)
    if _T.engine is not None:
        with _T.engine.connect() as c:
            n += c.execute(select(func.coalesce(func.sum(S.api_usage.c.requests), 0)).where(
                S.api_usage.c.service == service, S.api_usage.c.day >= since_day)).scalar()
    return int(n)


def on_limit(service: str) -> str:
    with _T.lock:
        _load_status()
        return (_T.plans.get(service) or {}).get("on_limit") or "continue"


def blocked(service: str) -> str | None:
    """Why calls to this service are blocked right now ("switched off", "over its daily quota"), or None."""
    with _T.lock:
        st = _load_status().get(service)
        pl = _T.plans.get(service) or {}
        mode = pl.get("on_limit") or "continue"
        if st and not st["enabled"]:
            return "switched off"
        if mode != "continue" and pl.get("limited_until") and pl["limited_until"] > utcnow():
            return f"at its limit ({pl.get('limited_reason') or 'provider limit'})"
        if st and (st["pause_on_quota"] or mode != "continue"):
            today = day_key()
            if st["quota_day"] and usage(service, today) >= st["quota_day"]:
                return "paused: daily quota reached"
            if st["quota_month"] and usage(service, today[:8] + "01") >= st["quota_month"]:
                return "paused: monthly quota reached"
        return None


def limit_kind(error: str) -> str | None:
    """'rate' or 'quota' when a provider's error says we're over a limit."""
    if _QUOTA.search(error or ""):
        return "quota"
    if _RATE.search(error or ""):
        return "rate"
    return None


def mark_limited(service: str, error: str, kind: str | None = None) -> None:
    """The provider said we're out: remember until when, so on_limit can stop or reroute calls."""
    kind = kind or limit_kind(error) or "rate"
    until = utcnow() + (QUOTA_COOLDOWN if kind == "quota" else RATE_COOLDOWN)
    if _T.engine is None:
        return
    try:
        set_plan(_T.engine, service, limited_until=until, limited_reason=redact(error)[:300])
    except Exception:  # noqa: BLE001 - never fail the call over this
        pass


def fallback_spec(service: str) -> str | None:
    """The "provider:model" to use instead when this service is blocked and on_limit says fall back."""
    with _T.lock:
        _load_status()
        pl = _T.plans.get(service) or {}
    if (pl.get("on_limit") or "continue") != "fallback" or not pl.get("fallback"):
        return None
    target = pl["fallback"]
    if target.split(":", 1)[0] == service or blocked(target.split(":", 1)[0]):
        return None
    return target


def check(service: str) -> None:
    reason = blocked(service)
    if reason:
        raise ServiceDisabled(service, reason)


# ---- recording ---------------------------------------------------------------------------------
def record(service: str, *, ok: bool, ms: int = 0, error: str | None = None, tokens: int = 0,
           method: str | None = None, endpoint: str | None = None, status: int | None = None,
           bytes_out: int | None = None, bytes_in: int | None = None, info: dict | None = None) -> None:
    now = utcnow()
    with _T.lock:
        _T.calls.append(dict(at=now, service=service, method=method, endpoint=(endpoint or "")[:300] or None,
                             status=status, ok=ok, ms=max(int(ms), 0), bytes_out=bytes_out, bytes_in=bytes_in,
                             error=redact(error)[:1000] if error else None, info=info or None))
        p = _T.pending.setdefault((service, day_key(now)), _Pending())
        p.requests += 1
        p.ms += max(int(ms), 0)
        p.tokens += tokens
        if ok:
            p.last_ok, p.had_ok, p.trailing_errors = now, True, 0
        else:
            p.errors += 1
            p.trailing_errors += 1
            p.last_error = (now, redact(error or "error")[:1000])
        _T.n_pending += 1
        if _T.n_pending >= FLUSH_EVERY_N or time.monotonic() - _T.last_flush >= FLUSH_EVERY_S:
            _flush_locked()


def flush() -> None:
    with _T.lock:
        _flush_locked()


def _flush_locked() -> None:
    _T.last_flush = time.monotonic()
    if _T.engine is None:          # nowhere to write: drop the counts
        _T.pending, _T.n_pending, _T.calls = {}, 0, []
        return
    if not _T.pending:
        return
    batch, _T.pending, _T.n_pending = _T.pending, {}, 0
    calls, _T.calls = _T.calls, []
    try:
        with _T.engine.begin() as c:
            for (svc, day), p in batch.items():
                _add_usage(c, svc, day, p)
                _update_service(c, svc, p)
            if calls:
                c.execute(insert(S.api_calls), calls)
    except Exception:  # noqa: BLE001 - counting must never break the call that was counted
        pass


def _add_usage(c, svc: str, day: str, p: _Pending) -> None:
    u = S.api_usage.c
    vals = dict(requests=u.requests + p.requests, errors=u.errors + p.errors, ms_total=u.ms_total + p.ms,
                tokens=u.tokens + p.tokens)
    if c.execute(update(S.api_usage).where(u.service == svc, u.day == day).values(**vals)).rowcount == 0:
        try:
            with c.begin_nested():
                c.execute(insert(S.api_usage).values(service=svc, day=day, requests=p.requests, errors=p.errors,
                                                     ms_total=p.ms, tokens=p.tokens))
        except IntegrityError:   # another process inserted it first
            c.execute(update(S.api_usage).where(u.service == svc, u.day == day).values(**vals))


def _ensure_service(c, svc: str) -> dict:
    row = c.execute(select(S.api_services).where(S.api_services.c.service == svc)).mappings().first()
    if row is not None:
        return dict(row)
    try:
        with c.begin_nested():
            c.execute(insert(S.api_services).values(service=svc, enabled=True, pause_on_quota=False,
                                                    consecutive_errors=0, updated_at=utcnow()))
    except IntegrityError:
        pass
    return dict(c.execute(select(S.api_services).where(S.api_services.c.service == svc)).mappings().first())


def _update_service(c, svc: str, p: _Pending) -> None:
    cur = _ensure_service(c, svc)
    vals: dict = {}
    if p.last_ok:
        vals["last_ok_at"] = p.last_ok
    if p.last_error:
        vals["last_error_at"], vals["last_error"] = p.last_error
    vals["consecutive_errors"] = p.trailing_errors if p.had_ok else (cur["consecutive_errors"] or 0) + p.trailing_errors
    c.execute(update(S.api_services).where(S.api_services.c.service == svc).values(**vals))


atexit.register(flush)


# ---- admin changes -------------------------------------------------------------------------------
def configure(engine: Engine, service: str, **vals) -> None:
    """Set enabled / quota_day / quota_month / pause_on_quota / alerted_at for a service."""
    allowed = {"enabled", "quota_day", "quota_month", "pause_on_quota", "alerted_at"}
    bad = set(vals) - allowed
    if bad:
        raise ValueError(f"unknown service settings: {', '.join(sorted(bad))}")
    with engine.begin() as c:
        _ensure_service(c, service)
        c.execute(update(S.api_services).where(S.api_services.c.service == service)
                  .values(**vals, updated_at=utcnow()))
    invalidate()


def plan_for(service: str, row: dict | None = None, host: str = "") -> dict:
    """The service's plan: the admin's values over what we know (DEFAULT_PLANS, HOST_PLANS)."""
    base = dict(DEFAULT_PLANS.get(service, {}))
    for suffix, p in HOST_PLANS.items():
        if host and (host == suffix or host.endswith("." + suffix)):
            base = {**base, **p}
    out = {k: base.get(k) for k in ("plan", "cost_usd_month", "limits", "resets", "billing_url", "notes")}
    out.update(on_limit="continue", fallback=None, limited_until=None, limited_reason=None)
    for k, v in (row or {}).items():
        if k in out and v not in (None, ""):
            out[k] = v
    out["defaulted"] = not row or not row.get("plan")
    return out


def plans(engine: Engine) -> dict[str, dict]:
    with engine.connect() as c:
        return {r["service"]: dict(r) for r in c.execute(select(S.api_plans)).mappings()}


def set_plan(engine: Engine, service: str, **vals) -> None:
    allowed = {"plan", "cost_usd_month", "limits", "resets", "billing_url", "notes", "on_limit", "fallback",
               "limited_until", "limited_reason"}
    bad = set(vals) - allowed
    if bad:
        raise ValueError(f"unknown plan settings: {', '.join(sorted(bad))}")
    if "on_limit" in vals and vals["on_limit"] not in ON_LIMIT:
        raise ValueError(f"on_limit must be one of {', '.join(ON_LIMIT)}")
    with engine.begin() as c:
        t = S.api_plans
        if c.execute(update(t).where(t.c.service == service).values(**vals, updated_at=utcnow())).rowcount == 0:
            try:
                with c.begin_nested():
                    c.execute(insert(t).values(service=service, **vals, updated_at=utcnow()))
            except IntegrityError:
                c.execute(update(t).where(t.c.service == service).values(**vals, updated_at=utcnow()))
    invalidate()


def calls(engine: Engine, *, since: datetime, service: str = "", errors_only: bool = False, q: str = "",
          topic: int | None = None, limit: int = 300) -> list[dict]:
    t = S.api_calls
    stmt = select(t).where(t.c.at >= since).order_by(t.c.at.desc(), t.c.call_id.desc()).limit(limit)
    if service:
        stmt = stmt.where(t.c.service == service)
    if errors_only:
        stmt = stmt.where(t.c.ok.is_(False))
    if q:
        stmt = stmt.where(t.c.endpoint.like(f"%{q}%") | t.c.error.like(f"%{q}%"))
    if topic is not None:
        stmt = stmt.where(t.c.info["topic_id"].as_integer() == topic)
    with engine.connect() as c:
        return [dict(r) for r in c.execute(stmt).mappings()]


def call_stats(engine: Engine, *, since: datetime, service: str = "", topic: int | None = None) -> list[dict]:
    """Per service: requests, errors, latency (p50/p95), bytes, tokens, cost, and per-hour counts."""
    t = S.api_calls
    stmt = select(t.c.service, t.c.at, t.c.ok, t.c.ms, t.c.bytes_in, t.c.status, t.c.info).where(t.c.at >= since)
    if service:
        stmt = stmt.where(t.c.service == service)
    if topic is not None:
        stmt = stmt.where(t.c.info["topic_id"].as_integer() == topic)
    by: dict[str, dict] = {}
    with engine.connect() as c:
        for r in c.execute(stmt):
            a = by.setdefault(r.service, {"service": r.service, "requests": 0, "errors": 0, "ms": [], "bytes_in": 0,
                                          "tokens": 0, "cost": 0.0, "limited": 0, "hours": {}})
            a["requests"] += 1
            a["errors"] += 0 if r.ok else 1
            a["limited"] += 1 if r.status in (402, 429) else 0
            a["ms"].append(r.ms or 0)
            a["bytes_in"] += r.bytes_in or 0
            info = r.info or {}
            a["tokens"] += int(info.get("tokens") or 0)
            a["cost"] += float(info.get("cost") or 0.0)
            h = a["hours"].setdefault(r.at.strftime("%Y-%m-%d %H"), [0, 0])
            h[0] += 1
            h[1] += 0 if r.ok else 1
    for a in by.values():
        ms = sorted(a.pop("ms"))
        a["p50"] = ms[len(ms) // 2] if ms else None
        a["p95"] = ms[min(len(ms) - 1, int(len(ms) * 0.95))] if ms else None
    return sorted(by.values(), key=lambda a: -a["requests"])


def prune_calls(engine: Engine, keep_days: int = CALLS_KEEP_DAYS) -> int:
    with engine.begin() as c:
        return c.execute(delete(S.api_calls).where(S.api_calls.c.at < utcnow() - timedelta(days=keep_days))).rowcount


def services(engine: Engine) -> dict[str, dict]:
    with engine.connect() as c:
        return {r["service"]: dict(r) for r in c.execute(select(S.api_services)).mappings()}


def usage_rows(engine: Engine, since_day: str) -> list[dict]:
    with engine.connect() as c:
        return [dict(r) for r in c.execute(select(S.api_usage).where(S.api_usage.c.day >= since_day)).mappings()]


# ---- HTTP -----------------------------------------------------------------------------------------
def _base_transport() -> httpx.BaseTransport:
    # Passing a transport turns off httpx's own proxy/CA lookup from the environment: keep both.
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None
    cafile = os.environ.get("SSL_CERT_FILE")
    verify = ssl.create_default_context(cafile=cafile) if cafile else True
    return httpx.HTTPTransport(proxy=proxy, verify=verify)


class TrackedTransport(httpx.BaseTransport):
    """Counts every request (retries and pages included) and refuses them when the service is off."""

    def __init__(self, service: str, inner: httpx.BaseTransport | None = None):
        self.service = service
        self.inner = inner or _base_transport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        check(self.service)
        t0 = time.monotonic()
        where = dict(method=request.method, endpoint=f"{request.url.host}{request.url.path}",
                     bytes_out=len(request.content) if request.method != "GET" else None)
        try:
            resp = self.inner.handle_request(request)
        except Exception as e:
            record(self.service, ok=False, ms=int((time.monotonic() - t0) * 1000),
                   error=f"{request.url.host}: {e.__class__.__name__}: {e}", **where)
            raise
        code = resp.status_code
        ok = code < 400 or code in NO_ERROR_STATUS
        info = None
        if not ok:   # keep the start of an error body: it usually says why (bad key, out of credits)
            try:
                resp.read()
                info = {"response": redact(resp.content[:400].decode("utf-8", "replace"))}
            except Exception:  # noqa: BLE001
                pass
        size = resp.headers.get("content-length")
        record(self.service, ok=ok, ms=int((time.monotonic() - t0) * 1000), status=code,
               bytes_in=int(size) if size and size.isdigit() else None, info=info,
               error=None if ok else f"HTTP {code} from {request.url.host}", **where)
        if code == 402:   # payment required: the plan's credits are used up
            mark_limited(self.service, f"HTTP 402 from {request.url.host}", "quota")
        return resp

    def close(self) -> None:
        self.inner.close()


def client(service: str, inner: httpx.BaseTransport | None = None, **kw) -> httpx.Client:
    return httpx.Client(transport=TrackedTransport(service, inner), **kw)


# ---- LLM providers ----------------------------------------------------------------------------
LLM_PROVIDERS = ("openai", "anthropic", "google")


def env_present(service: str, extra_env: str = "") -> bool | None:
    """True/False if the service needs credentials, None if it needs none."""
    names = (extra_env,) if extra_env else SERVICES[service].env if service in SERVICES else ()
    if not names:
        return None
    return any(os.environ.get(n) for n in names)
