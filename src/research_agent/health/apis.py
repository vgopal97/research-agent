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
import ssl
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
from sqlalchemy import func, insert, select, update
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
    "massive": Service("Massive (US prices)", "market", ("MASSIVE_API_KEY", "POLYGON_API_KEY"),
                       "Free plan: 5 calls per minute (paced in code, MASSIVE_CALLS_PER_MIN)."),
    "edgar": Service("SEC EDGAR", "market", ("SEC_USER_AGENT",), "US filings. SEC allows 10 requests per second."),
    "fred": Service("FRED (USD/INR)", "market", (), "Exchange rates. No key."),
    "nasdaq": Service("Nasdaq-100 list", "market", (), "api.nasdaq.com. No key."),
    "mail_send": Service("Email sending (SMTP)", "mail", ("RA_MAIL_PASSWORD",),
                         "Gmail allows about 500 recipients a day. Emails not sent while this is off are not resent.",
                         "drop, plan and admin emails"),
    "mail_read": Service("Email reading (IMAP)", "mail", ("RA_MAIL_PASSWORD",),
                         "Stakeholder replies and plan approvals by email.", "reading replies and approvals"),
    "web_search": Service("Web search (research)", "web", (), "Searches the workers ask for. The model provider runs and "
                          "bills them; limits per round and per day are on Settings.", "the workers' web searches"),
    "web": Service("Web pages", "web", (), "Pages the workers and the data scout read."),
}
FEED_PREFIX = "feed:"
NO_ERROR_STATUS = {404}           # "not there" is an answer, not a failure
FLUSH_EVERY_S, FLUSH_EVERY_N, STATUS_TTL_S = 5.0, 50, 15.0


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
    status: dict[str, dict] = field(default_factory=dict)
    status_at: float = 0.0
    lock: threading.RLock = field(default_factory=threading.RLock)


_T = _Tracker()


def bind(engine: Engine | None) -> None:
    """Record into this database from now on (Store does this when it opens one)."""
    with _T.lock:
        if _T.engine is not None and _T.engine is not engine:
            _flush_locked()
        _T.engine = engine
        _T.status, _T.status_at = {}, 0.0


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


def blocked(service: str) -> str | None:
    """Why calls to this service are blocked right now ("switched off", "over its daily quota"), or None."""
    with _T.lock:
        st = _load_status().get(service)
        if not st:
            return None
        if not st["enabled"]:
            return "switched off"
        if st["pause_on_quota"]:
            today = day_key()
            if st["quota_day"] and usage(service, today) >= st["quota_day"]:
                return "paused: daily quota reached"
            if st["quota_month"] and usage(service, today[:8] + "01") >= st["quota_month"]:
                return "paused: monthly quota reached"
        return None


def check(service: str) -> None:
    reason = blocked(service)
    if reason:
        raise ServiceDisabled(service, reason)


# ---- recording ---------------------------------------------------------------------------------
def record(service: str, *, ok: bool, ms: int = 0, error: str | None = None, tokens: int = 0) -> None:
    now = utcnow()
    with _T.lock:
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
        _T.pending, _T.n_pending = {}, 0
        return
    if not _T.pending:
        return
    batch, _T.pending, _T.n_pending = _T.pending, {}, 0
    try:
        with _T.engine.begin() as c:
            for (svc, day), p in batch.items():
                _add_usage(c, svc, day, p)
                _update_service(c, svc, p)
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
        try:
            resp = self.inner.handle_request(request)
        except Exception as e:
            record(self.service, ok=False, ms=int((time.monotonic() - t0) * 1000),
                   error=f"{request.url.host}: {e.__class__.__name__}: {e}")
            raise
        ok = resp.status_code < 400 or resp.status_code in NO_ERROR_STATUS
        record(self.service, ok=ok, ms=int((time.monotonic() - t0) * 1000),
               error=None if ok else f"HTTP {resp.status_code} from {request.url.host}")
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
