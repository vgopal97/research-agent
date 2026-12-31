"""Admin dashboard: see each research topic, and create, edit, pause, resume, close or delete it.

Server-rendered pages with plain HTML forms (no JavaScript build). Run with `ra web`; it
listens on the LAN by default (RA_WEB_HOST) and asks for the admin password (HTTP Basic,
user "admin"); repeated wrong passwords lock the address out for 15 minutes.
"""

from __future__ import annotations

import math
import os
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode, urlparse
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from research_agent.health import apis
from research_agent.health import logs as HL
from research_agent.health import status as H
from research_agent.engine import datamap
from research_agent.markets import MARKETS
from research_agent.scheduler import next_scheduled_drop  # noqa: F401 - also used by tests
from research_agent.state import schema as S
from research_agent.state.config import CADENCES, SOURCES, WEEKDAYS, GlobalSettings, TopicConfig
from research_agent.state.store import TRANSITIONS, StateError, Store, resolve_stocks, utcnow
from research_agent.webaccess.policy import BLOCKED, split_domains

IST = ZoneInfo("Asia/Kolkata")
TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
TEMPLATES.env.filters["prob"] = lambda lo: 1.0 / (1.0 + math.exp(-(lo or 0.0)))

# Which buttons a topic shows in each status.
ACTIONS_BY_STATUS = {st: [a for a, (frm, _) in TRANSITIONS.items() if st in frm] for st in S.STATUSES}
ACTION_LABELS = {"start": "Start", "pause": "Pause", "resume": "Resume", "close": "Close", "reopen": "Reopen",
                 "archive": "Delete", "restore": "Restore"}


def ist(dt: datetime | None, fmt: str = "%d %b %Y, %H:%M") -> str:
    """Naive UTC -> IST display string."""
    if dt is None:
        return "—"
    return dt.replace(tzinfo=ZoneInfo("UTC")).astimezone(IST).strftime(fmt) + " IST"


def parse_stocks(text: str, markets: list[str]) -> list[tuple[str, str]]:
    """'NSE:RELIANCE, US:NVDA' or one per line. A bare symbol goes to the only market, if there is one."""
    out = []
    for tok in text.replace("\n", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            exch, sym = (x.strip().upper() for x in tok.split(":", 1))
        elif len(markets) == 1:
            exch, sym = markets[0], tok.upper()
        else:
            raise StateError(f"say which market {tok!r} is on, e.g. NSE:{tok.upper()} or US:{tok.upper()}")
        if exch not in MARKETS:
            raise StateError(f"unknown market {exch!r} in {tok!r}")
        out.append((exch, sym))
    return out


def parse_stakeholders(text: str) -> list[tuple[str, str]]:
    """One per line: 'Name <email>' or just 'email'."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if "<" in line and line.endswith(">"):
            name, email = line[:-1].split("<", 1)
            out.append((name.strip(), email.strip()))
        else:
            out.append(("", line))
    return out


def _bool(form, key) -> bool:
    return form.get(key) in ("on", "true", "1", "yes")


def _num(form, key: str, default):
    """A number field where 0 is a real answer; a missing or blank field takes the default."""
    v = form.get(key)
    return default if v is None or str(v).strip() == "" else v


def parse_config(form) -> TopicConfig:
    return TopicConfig(
        cadence=form.get("cadence", "weekly"),
        drop_weekday=form.get("drop_weekday", "Mon"),
        drop_time_ist=form.get("drop_time_ist", "08:00"),
        event_triggers=_bool(form, "event_triggers"),
        event_merge_hours=form.get("event_merge_hours") or 2,
        max_drops_per_day=form.get("max_drops_per_day") or 2,
        scope_width=form.get("scope_width", "standard"),
        monthly_budget_usd=form.get("monthly_budget_usd") or 0,
        drop_token_budget=form.get("drop_token_budget") or 1_500_000,
        max_workers=form.get("max_workers") or 6,
        approved_sources=[s for s in form.getlist("approved_sources") if s in SOURCES],
        auto_free_feeds=_bool(form, "auto_free_feeds"),
        plan_approval_drops=form.get("plan_approval_drops") or 0,
        approval_timeout_hours=form.get("approval_timeout_hours") or 24,
        time_limit_days=form.get("time_limit_days") or 90,
        auto_close_on_convergence=_bool(form, "auto_close_on_convergence"),
        confidence_move_pts=form.get("confidence_move_pts") or 15,
        min_days_between_drops=_num(form, "min_days_between_drops", 2),
        max_silent_days=form.get("max_silent_days") or 14,
        first_drop_max_days=_num(form, "first_drop_max_days", 3),
        weekly_round_budget_usd=_num(form, "weekly_round_budget_usd", 15.0),
        max_wakeups=_num(form, "max_wakeups", 3),
        any_data=_bool(form, "any_data"),
        web_searches_per_round=_num(form, "web_searches_per_round", 8),
        news_searches_per_round=_num(form, "news_searches_per_round", 10),
    )


def _err_text(e: Exception) -> str:
    if isinstance(e, ValidationError):
        return "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
    return str(e)


def create_app(store: Store, password: str, market_db: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="Research agent admin", docs_url=None, redoc_url=None, openapi_url=None)
    security = HTTPBasic(realm="research-agent")

    failures: dict[str, list[datetime]] = {}

    def admin(request: Request, creds: HTTPBasicCredentials = Depends(security)) -> str:
        # On the LAN, slow down password guessing: 10 wrong tries in 15 minutes locks that address out.
        ip = request.client.host if request.client else "?"
        now = datetime.now()
        recent = [t for t in failures.get(ip, []) if now - t < timedelta(minutes=15)]
        if len(recent) >= 10:
            raise HTTPException(429, "too many wrong passwords; try again in 15 minutes")
        ok_user = secrets.compare_digest(creds.username.encode(), b"admin")
        ok_pw = secrets.compare_digest(creds.password.encode(), password.encode())
        if not (ok_user and ok_pw):
            failures[ip] = recent + [now]
            raise HTTPException(401, "wrong password", headers={"WWW-Authenticate": 'Basic realm="research-agent"'})
        failures.pop(ip, None)
        return "admin"

    @app.middleware("http")
    async def same_origin_posts(request: Request, call_next):
        # Browsers resend Basic credentials on cross-site form posts; refuse posts from other origins.
        if request.method == "POST":
            src = request.headers.get("origin") or request.headers.get("referer")
            if src and urlparse(src).netloc != request.headers.get("host"):
                return HTMLResponse("cross-origin request refused", status_code=403)
        resp = await call_next(request)
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "same-origin"
        return resp

    def render(request: Request, name: str, **ctx):
        base = dict(request=request, ist=ist, msg=request.query_params.get("msg"),
                    err=request.query_params.get("err"), spend=store.spend(), settings=store.get_settings(),
                    health_level=ctx.pop("health_level", None) or H.badge(store))
        return TEMPLATES.TemplateResponse(request, name, {**base, **ctx}, status_code=400 if ctx.get("err") else 200)

    def back(url: str, msg: str = "", err: str = "") -> RedirectResponse:
        q = {k: v for k, v in (("msg", msg), ("err", err)) if v}
        return RedirectResponse(url + ("?" + urlencode(q) if q else ""), status_code=303)

    def topic_or_404(tid: int) -> dict:
        try:
            return store.get_topic(tid)
        except StateError:
            raise HTTPException(404, "no such topic") from None

    form_ctx = dict(markets=MARKETS, cadences=CADENCES, weekdays=WEEKDAYS, sources=SOURCES)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, archived: int = 0, _=Depends(admin)):
        now = utcnow()
        topics = store.list_topics(include_archived=bool(archived))
        for t in topics:
            t["next_drop"] = next_scheduled_drop(t, now)
        counts = {st: sum(1 for t in topics if t["status"] == st) for st in S.STATUSES}
        return render(request, "index.html", topics=topics, counts=counts, archived=archived)

    @app.get("/topics/new", response_class=HTMLResponse)
    def new_topic(request: Request, _=Depends(admin)):
        t = {"title": "", "question": "", "markets": ["NSE"], "horizon": "", "out_of_scope": "",
             "stocks_text": "", "stakeholders_text": "", "config": {**store.get_settings().default_topic.model_dump(), "any_data": True}}
        return render(request, "topic_form.html", t=t, is_new=True, **form_ctx)

    async def _topic_fields(request: Request):
        form = await request.form()
        markets = [m for m in form.getlist("markets") if m in MARKETS]
        stocks_text = form.get("stocks", "")
        return form, markets, stocks_text

    @app.post("/topics", response_class=HTMLResponse)
    async def create_topic(request: Request, _=Depends(admin)):
        form, markets, stocks_text = await _topic_fields(request)
        try:
            cfg = parse_config(form)
            refs, warnings = resolve_stocks(parse_stocks(stocks_text, markets), market_db)
            tid = store.create_topic(
                title=form.get("title", ""), question=form.get("question", ""), markets=markets,
                horizon=form.get("horizon", ""), out_of_scope=form.get("out_of_scope", ""), stocks=refs,
                stakeholders=parse_stakeholders(form.get("stakeholders", "")), config=cfg,
                start=form.get("start_now") == "on")
        except (StateError, ValidationError) as e:
            t = {"title": form.get("title", ""), "question": form.get("question", ""), "markets": markets,
                 "horizon": form.get("horizon", ""), "out_of_scope": form.get("out_of_scope", ""),
                 "stocks_text": stocks_text, "stakeholders_text": form.get("stakeholders", ""),
                 "config": _safe_config(form)}
            return render(request, "topic_form.html", t=t, is_new=True, err=_err_text(e), **form_ctx)
        return back(f"/topics/{tid}", msg="Topic created." + (" " + " ".join(warnings) if warnings else ""))

    @app.get("/topics/{tid}", response_class=HTMLResponse)
    def topic_detail(request: Request, tid: int, _=Depends(admin)):
        t = topic_or_404(tid)
        drops = store.drops(tid)
        done = [d for d in drops if d["status"] == "done"]
        t["last_drop"] = max((d["finished_at"] for d in done if d["finished_at"]), default=None)
        t["next_drop"] = next_scheduled_drop(t, utcnow())
        from research_agent.engine.wakeups import describe

        wakeups = [{**w, "rule": describe(w["spec"])} for w in reversed(store.wakeups(tid))][:20]
        t["next_wake"] = min((w["due_at"] for w in wakeups if w["status"] in ("waiting", "due") and w["due_at"]),
                             default=None)
        month_start = utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        t["month_spend"] = sum(d["cost_usd"] or 0 for d in drops if d["requested_at"] >= month_start)
        th = H.topic_health(store, t, utcnow(), H.scheduler_state(store),
                            {r["service"]: r for r in H.service_rows(store)})
        return render(request, "topic.html", t=t, drops=drops,
                      needs=datamap.sync(store, tid) if t["config"]["any_data"] else [], findings=store.findings(tid), health=th, wakeups=wakeups,
                      backlog=store.backlog(tid), activity=store.activity(tid, 50),
                      actions=ACTIONS_BY_STATUS[t["status"]], labels=ACTION_LABELS, sources=SOURCES)

    @app.get("/topics/{tid}/edit", response_class=HTMLResponse)
    def edit_topic(request: Request, tid: int, _=Depends(admin)):
        t = topic_or_404(tid)
        t["stocks_text"] = ", ".join(f"{s['exchange']}:{s['symbol']}" for s in t["stocks"])
        return render(request, "topic_form.html", t=t, is_new=False, **form_ctx)

    @app.post("/topics/{tid}/edit", response_class=HTMLResponse)
    async def save_topic(request: Request, tid: int, _=Depends(admin)):
        t = topic_or_404(tid)
        form, markets, stocks_text = await _topic_fields(request)
        try:
            cfg = parse_config(form)
            refs, warnings = resolve_stocks(parse_stocks(stocks_text, markets), market_db)
            store.update_topic(tid, title=form.get("title", ""), question=form.get("question", ""),
                               markets=markets, horizon=form.get("horizon", ""),
                               out_of_scope=form.get("out_of_scope", ""), stocks=refs, config=cfg)
        except (StateError, ValidationError) as e:
            t.update(title=form.get("title", ""), question=form.get("question", ""), markets=markets,
                     horizon=form.get("horizon", ""), out_of_scope=form.get("out_of_scope", ""),
                     stocks_text=stocks_text, config=_safe_config(form))
            return render(request, "topic_form.html", t=t, is_new=False, err=_err_text(e), **form_ctx)
        return back(f"/topics/{tid}", msg="Saved." + (" " + " ".join(warnings) if warnings else ""))

    @app.post("/topics/{tid}/action/{action}")
    async def topic_action(request: Request, tid: int, action: str, _=Depends(admin)):
        topic_or_404(tid)
        form = await request.form()
        try:
            to = store.transition(tid, action, reason=form.get("reason", ""))
        except StateError as e:
            return back(f"/topics/{tid}", err=str(e))
        if to == S.ARCHIVED:
            return back("/", msg="Topic deleted. It is kept in the archive and can be restored or purged there.")
        return back(f"/topics/{tid}", msg=f"Topic is now {to}.")

    @app.post("/topics/{tid}/purge")
    async def purge(request: Request, tid: int, _=Depends(admin)):
        topic_or_404(tid)
        form = await request.form()
        try:
            store.purge_topic(tid, form.get("confirm_title", ""))
        except StateError as e:
            return back(f"/topics/{tid}", err=str(e))
        return back("/?archived=1", msg="Topic permanently deleted.")

    @app.post("/topics/{tid}/drops")
    def run_drop(tid: int, _=Depends(admin)):
        topic_or_404(tid)
        try:
            did = store.request_drop(tid)
        except StateError as e:
            return back(f"/topics/{tid}", err=str(e))
        return back(f"/topics/{tid}", msg=f"Drop {did} queued. It runs when the scheduler next picks it up, "
                                          "and is sent whatever the readiness rules say.")

    @app.post("/topics/{tid}/drops/{did}/cancel")
    def cancel_drop(tid: int, did: int, _=Depends(admin)):
        try:
            store.cancel_drop(tid, did)
        except StateError as e:
            return back(f"/topics/{tid}", err=str(e))
        return back(f"/topics/{tid}", msg=f"Drop {did} cancelled.")

    @app.get("/topics/{tid}/drops/{did}", response_class=HTMLResponse)
    def drop_detail(request: Request, tid: int, did: int, _=Depends(admin)):
        t = topic_or_404(tid)
        try:
            d = store.get_drop(tid, did)
        except StateError:
            raise HTTPException(404, "no such drop") from None
        plan = None
        if d["status"] in ("awaiting_approval", "approved", "running", "done", "held"):
            import json as _json

            plans = [e for e in store.evidence(tid, drop_id=did) if e["source_type"] == "plan"]
            plan = _json.loads(plans[-1]["content"]) if plans else None
        steps = H.timeline(d, H.drop_steps(store, tid).get(did, []))
        return render(request, "drop.html", t=t, d=d, plan=plan, steps=steps)

    @app.post("/topics/{tid}/drops/{did}/plan")
    async def decide_plan(request: Request, tid: int, did: int, _=Depends(admin)):
        form = await request.form()
        approve = form.get("decision") == "approve"
        try:
            store.decide_plan(tid, did, approve=approve, note=(form.get("note") or "").strip(), actor="admin")
        except StateError as e:
            return back(f"/topics/{tid}/drops/{did}", err=str(e))
        return back(f"/topics/{tid}/drops/{did}",
                    msg="Plan approved. The drop runs when the scheduler next picks it up." if approve
                    else "Plan rejected; the drop is cancelled.")

    @app.post("/topics/{tid}/stakeholders")
    async def add_stakeholder(request: Request, tid: int, _=Depends(admin)):
        topic_or_404(tid)
        form = await request.form()
        try:
            for name, email in parse_stakeholders(form.get("stakeholders", "")):
                store.add_stakeholder(tid, name, email)
        except StateError as e:
            return back(f"/topics/{tid}", err=str(e))
        return back(f"/topics/{tid}", msg="Stakeholders updated.")

    @app.post("/topics/{tid}/stakeholders/{sid}/{onoff}")
    def toggle_stakeholder(tid: int, sid: int, onoff: str, _=Depends(admin)):
        if onoff not in ("on", "off"):
            raise HTTPException(404)
        try:
            store.set_stakeholder_active(tid, sid, onoff == "on")
        except StateError as e:
            return back(f"/topics/{tid}", err=str(e))
        return back(f"/topics/{tid}", msg="Stakeholder " + ("re-added." if onoff == "on" else "removed."))

    @app.post("/topics/{tid}/backlog")
    async def add_backlog(request: Request, tid: int, _=Depends(admin)):
        topic_or_404(tid)
        form = await request.form()
        try:
            store.add_backlog(tid, form.get("question", ""))
        except StateError as e:
            return back(f"/topics/{tid}", err=str(e))
        return back(f"/topics/{tid}", msg="Question added to the backlog for the next drop.")

    @app.get("/settings", response_class=HTMLResponse)
    def settings_page(request: Request, _=Depends(admin)):
        return render(request, "settings.html", web_blocked=", ".join(BLOCKED), gs=store.get_settings().model_dump(), **form_ctx)

    @app.post("/settings", response_class=HTMLResponse)
    async def save_settings(request: Request, _=Depends(admin)):
        form = await request.form()
        try:
            gs = GlobalSettings(**{
                **store.get_settings().model_dump(),   # keeps fields not on the form (alert thresholds)
                "data_feedback_rounds": form.get("data_feedback_rounds") or 2,
                "global_daily_budget_usd": form.get("global_daily_budget_usd") or 0,
                "worker_token_budget": form.get("worker_token_budget") or 150_000,
                "lead_max_turns": form.get("lead_max_turns") or 30,
                "worker_max_turns": form.get("worker_max_turns") or 15,
                "worker_max_tool_calls": form.get("worker_max_tool_calls") or 15,
                "worker_time_limit_min": form.get("worker_time_limit_min") or 10,
                "drop_time_limit_min": form.get("drop_time_limit_min") or 60,
                "graph_links_per_round": _num(form, "graph_links_per_round", 8),
                "graph_open_links_per_topic": form.get("graph_open_links_per_topic") or 60,
                "graph_proposal_days": form.get("graph_proposal_days") or 75,
                "graph_pool_stocks": str(form.get("graph_pool_stocks", "all")).strip(),
                "web_pages_per_round": _num(form, "web_pages_per_round", 20),
                "web_daily_usd": _num(form, "web_daily_usd", 1.0),
                "news_daily_points": _num(form, "news_daily_points", 480.0),
                "news_sweep_points": _num(form, "news_sweep_points", 120.0),
                "news_store_worldnews": _bool(form, "news_store_worldnews"),
                "web_allow_domains": "\n".join(split_domains(form.get("web_allow_domains", ""))),
                "web_block_domains": "\n".join(split_domains(form.get("web_block_domains", ""))),
                "default_topic": parse_config(form),
            })
            store.save_settings(gs)
        except ValidationError as e:
            return back("/settings", err=_err_text(e))
        return back("/settings", msg="Settings saved.")

    @app.get("/data", response_class=HTMLResponse)
    def data_page(request: Request, _=Depends(admin)):
        titles = {t["topic_id"]: t["title"] for t in store.list_topics(include_archived=True)}
        reqs = store.data_requests()[:200]
        return render(request, "data.html", requests=reqs, feeds=store.feeds(), titles=titles,
                      feedback={r["request_id"]: store.feedback(r["request_id"]) for r in reqs})

    @app.post("/data/feeds/{fid}/{action}")
    def feed_action(fid: int, action: str, _=Depends(admin)):
        from research_agent.dataagent import service as DS

        try:
            if action == "approve":
                DS.approve_feed_later(store, fid)
                msg = "Feed approved; it loads on the next scheduler tick."
            elif action in ("reject", "disable"):
                DS.reject_feed(store, fid)
                msg = "Feed disabled."
            elif action == "enable":
                store.set_feed_status(fid, "active")
                msg = "Feed enabled; it runs on the next tick."
            else:
                raise HTTPException(404)
        except StateError as e:
            return back("/data", err=str(e))
        return back("/data", msg=msg)

    @app.post("/data/requests/{rid}/{action}")
    def request_action(rid: int, action: str, _=Depends(admin)):
        from research_agent.dataagent import service as DS

        try:
            if action in ("accept", "reject"):
                DS.decide_scope(store, rid, accept=action == "accept")
                msg = ("Request accepted; the data agent picks it up next tick." if action == "accept"
                       else "Request rejected.")
            elif action in ("accept_data", "end"):
                DS.decide_arbitration(store, rid, accept=action == "accept_data")
                msg = ("Research will use the data as is and state its limits." if action == "accept_data"
                       else "Request ended as not feasible.")
            else:
                raise HTTPException(404)
        except StateError as e:
            return back("/data", err=str(e))
        return back("/data", msg=msg)

    @app.get("/activity", response_class=HTMLResponse)
    def activity(request: Request, _=Depends(admin)):
        titles = {t["topic_id"]: t["title"] for t in store.list_topics(include_archived=True)}
        return render(request, "activity.html", entries=store.activity(None, 300), titles=titles)

    # ---- health: outside services, what blocks the pipeline, logs ----------------------------
    @app.get("/health", response_class=HTMLResponse)
    def health(request: Request, _=Depends(admin)):
        ov = H.overview(store)
        return render(request, "health_pipeline.html", ov=ov, health_level=ov["level"])

    @app.get("/health/pipeline")
    def health_pipeline(_=Depends(admin)):
        return RedirectResponse("/health", status_code=307)

    @app.get("/health/apis", response_class=HTMLResponse)
    def health_apis(request: Request, _=Depends(admin)):
        rows = H.service_rows(store)
        groups = [(k, lbl, [r for r in rows if r["kind"] == k]) for k, lbl in (
            ("llm", "Model providers"), ("market", "Market data"), ("feed", "Data-agent feeds"),
            ("news", "News"), ("web", "Web"), ("mail", "Email"), ("other", "Other"))]
        return render(request, "health_apis.html", groups=[g for g in groups if g[2]],
                      day=apis.day_key())

    @app.post("/health/apis")
    async def health_api_save(request: Request, _=Depends(admin)):
        form = await request.form()
        svc = form.get("service", "")
        feeds = {apis.FEED_PREFIX + f["name"]: f for f in store.feeds()}
        if svc not in apis.SERVICES and svc not in feeds and svc not in apis.services(store.eng):
            raise HTTPException(404, "no such service")
        action = form.get("action")
        name = apis.label(svc)
        if action in ("on", "off"):
            f = feeds.get(svc)
            if f is not None:
                if f["status"] == "awaiting_approval":
                    return back("/health/apis", err=f"{name} waits for approval; decide on the Data page.")
                store.set_feed_status(f["feed_id"], "active" if action == "on" else "disabled")
            else:
                apis.configure(store.eng, svc, enabled=action == "on")
            store.log(None, "admin", "service_" + action, f"{svc}: switched {action}")
            return back("/health/apis", msg=f"{name} switched {action}. Running jobs see it within 15 seconds.")
        if action == "quota":
            def num(k):
                v = (form.get(k) or "").strip()
                if not v:
                    return None
                if not v.isdigit():
                    raise ValueError(f"{k.replace('_', ' ')} must be a whole number")
                return int(v)
            try:
                qd, qm = num("quota_day"), num("quota_month")
            except ValueError as e:
                return back("/health/apis", err=str(e))
            apis.configure(store.eng, svc, quota_day=qd, quota_month=qm, pause_on_quota=_bool(form, "pause_on_quota"))
            store.log(None, "admin", "service_quota", f"{svc}: day {qd}, month {qm}, pause {_bool(form, 'pause_on_quota')}")
            return back("/health/apis", msg=f"Quota for {name} saved.")
        if action == "plan":
            try:
                vals = _plan_form(form, svc)
                qd, qm = _whole(form, "quota_day"), _whole(form, "quota_month")
            except ValueError as e:
                return back("/health/apis", err=f"{name}: {e}")
            apis.set_plan(store.eng, svc, **vals)
            apis.configure(store.eng, svc, quota_day=qd, quota_month=qm, pause_on_quota=vals["on_limit"] != "continue")
            store.log(None, "admin", "service_plan", f"{svc}: plan {vals['plan'] or '-'}, quota {qd}/{qm} "
                                                     f"on limit {vals['on_limit']} {vals['fallback'] or ''}".strip())
            return back("/health/apis", msg=f"{name}: plan and limits saved.")
        if action == "clear_limit":
            apis.set_plan(store.eng, svc, limited_until=None, limited_reason=None)
            store.log(None, "admin", "service_plan", f"{svc}: provider limit cleared")
            return back("/health/apis", msg=f"{name}: limit cleared; calls go to it again.")
        raise HTTPException(400, "unknown action")

    @app.get("/health/graph", response_class=HTMLResponse)
    def health_graph(request: Request, q: str = "", at: str = "", topic: int = 0, _=Depends(admin)):
        from research_agent.graph import pool, seed, upkeep
        from research_agent.graph.core import Graph

        g = Graph(store)
        rep = upkeep.last_report(store)
        ov = {**g.overview(), "unclassified": len(seed.unclassified_us(g)), "seeded": upkeep.last_run(g, "seed")}
        of = topic_or_404(topic) if topic else None
        stocks = [f"{s['exchange']}:{s['symbol']}" for t in ([of] if of else store.list_topics())
                  if of or t["status"] == "active" for s in t["stocks"]]
        found_id = g.around(q).get("center", {}).get("id") if q.strip() else None
        return render(request, "health_graph.html", at=at or found_id or next(iter(stocks), "Crude oil price"),
                      of=of, stocks=list(dict.fromkeys(stocks))[:8], pool=pool.terms(store), g=ov, q=q, found=g.lookup(q) if q.strip() else None, rep=rep,
                      rep_at=datetime.fromisoformat(rep["at"]) if rep else None, dups=g.duplicates()[:20],
                      research=g.research_links(), log=g.changes(30),
                      titles={t["topic_id"]: t["title"] for t in store.list_topics(include_archived=True)})

    @app.get("/health/graph/map")
    def health_graph_map(at: str, archived: int = 0, _=Depends(admin)):
        from research_agent.graph.core import Graph

        return Graph(store).around(at.strip()[:300], archived=bool(archived))

    @app.get("/health/graph/link/{edge_id}")
    def health_graph_link(edge_id: int, _=Depends(admin)):
        from research_agent.graph.core import Graph

        d = Graph(store).link_detail(edge_id)
        if d is None:
            raise HTTPException(404)
        titles = {t["topic_id"]: t["title"] for t in store.list_topics(include_archived=True)}
        for x in (d, *d["claims"]):
            x["topic"] = titles.get(x["topic_id"])
        return {**d, "history": [{**h, "at": ist(h["at"], "%d %b %Y, %H:%M")} for h in d["history"]]}

    @app.post("/health/graph/{action}")
    async def health_graph_action(request: Request, action: str, _=Depends(admin)):
        from research_agent.graph.core import Graph, GraphError

        form = await request.form()
        a, b = form.get("a", ""), form.get("b", "")
        if action not in ("merge", "apart") or not (a.isdigit() and b.isdigit()):
            raise HTTPException(404)
        g = Graph(store)
        if g.node(int(a)) is None or g.node(int(b)) is None:
            raise HTTPException(404)
        try:
            if action == "merge":
                return back("/health/graph", msg=g.merge(int(a), int(b), actor="admin") + ".")
            g.keep_apart(int(a), int(b))
        except GraphError as e:
            return back("/health/graph", err=str(e))
        return back("/health/graph", msg="Kept as two separate ideas.")

    @app.get("/health/telemetry", response_class=HTMLResponse)
    def health_telemetry(request: Request, service: str = "", errors: int = 0, q: str = "", hours: int = 24,
                         topic: int = 0, _=Depends(admin)):
        hours = hours if hours in (1, 6, 24, 168, 720) else 24
        of = topic_or_404(topic) if topic else None
        apis.flush()
        since = utcnow() - timedelta(hours=hours)
        stats = apis.call_stats(store.eng, since=since, topic=topic or None)
        rows = apis.calls(store.eng, since=since, service=service, errors_only=bool(errors), q=q.strip(),
                          topic=topic or None, limit=300)
        sel = [st for st in stats if not service or st["service"] == service]
        buckets = _hour_buckets(since, hours, sel)
        return render(request, "health_telemetry.html", stats=stats, calls=rows, buckets=buckets, of=of,
                      topics=store.list_topics(include_archived=True), f=dict(topic=topic, service=service, errors=errors, q=q, hours=hours), label=apis.label,
                      services=sorted({st["service"] for st in stats} | ({service} if service else set())))

    @app.get("/health/logs", response_class=HTMLResponse)
    def health_logs(request: Request, source: str = "tick.log", q: str = "", level: str = "all", topic: str = "",
                    drop: str = "", service: str = "", n: int = 300, follow: int = 0, _=Depends(admin)):
        n = max(20, min(n, 3000))
        level = level if level in HL.LEVELS else "all"
        f = dict(q=q, level=level, topic=topic, drop=drop, service=service, n=n)
        srcs = HL.sources()
        if source == "traces":
            lines, traces = None, HL.read_traces(**f)
        else:
            lines, traces = HL.read_file(source, **f), None
        return render(request, "health_logs.html", sources=srcs, source=source, lines=lines, traces=traces,
                      f=f, follow=follow, log_dir=str(HL.log_dir()),
                      self_url="/health/logs?" + urlencode({"source": source, **f}))

    return app


def _whole(form, k) -> int | None:
    v = (form.get(k) or "").strip()
    if not v:
        return None
    if not v.isdigit():
        raise ValueError(f"{k.replace('_', ' ')} must be a whole number")
    return int(v)


def _plan_form(form, svc: str) -> dict:
    """Plan fields from the APIs page form, checked."""
    from research_agent.engine.providers import parse_spec

    txt = lambda k, n: (form.get(k) or "").strip()[:n] or None  # noqa: E731
    cost = (form.get("cost_usd_month") or "").strip()
    try:
        cost_v = float(cost) if cost else None
    except ValueError:
        raise ValueError("monthly cost must be a number") from None
    if cost_v is not None and cost_v < 0:
        raise ValueError("monthly cost can't be negative")
    url = txt("billing_url", 300)
    if url and not url.startswith("https://"):
        raise ValueError("the billing link must start with https://")
    mode = form.get("on_limit") or "continue"
    if mode not in apis.ON_LIMIT:
        raise ValueError("unknown 'when the limit is reached' choice")
    fb = txt("fallback", 120)
    if mode == "fallback":
        if svc not in apis.LLM_PROVIDERS:
            raise ValueError("only model providers can fall back to another provider")
        if not fb:
            raise ValueError("name the fallback as provider:model, e.g. anthropic:claude-sonnet-5-5")
        try:
            spec = parse_spec(fb)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"fallback {fb!r}: {e}") from None
        if spec.provider not in apis.LLM_PROVIDERS or spec.provider == svc:
            raise ValueError("the fallback must be a different model provider (openai, anthropic or google)")
        fb = f"{spec.provider}:{spec.model}"
    return dict(plan=txt("plan", 120), cost_usd_month=cost_v, limits=txt("limits", 2000), resets=txt("resets", 120),
                billing_url=url, notes=txt("notes", 2000), on_limit=mode, fallback=fb if mode == "fallback" else None)


def _hour_buckets(since: datetime, hours: int, stats: list[dict]) -> list[dict]:
    """Per-hour (or per-day past 2 days) requests and errors for the chart, summed over `stats`."""
    by_day = hours > 48
    step = timedelta(days=1) if by_day else timedelta(hours=1)
    start = since.replace(minute=0, second=0, microsecond=0, **({"hour": 0} if by_day else {}))
    out, t, end = [], start, utcnow()
    while t <= end:
        out.append({"t": t, "requests": 0, "errors": 0})
        t += step
    idx = {b["t"]: b for b in out}
    for st in stats:
        for h, (n, e) in st["hours"].items():
            k = datetime.strptime(h, "%Y-%m-%d %H")
            if by_day:
                k = k.replace(hour=0)
            if k in idx:
                idx[k]["requests"] += n
                idx[k]["errors"] += e
    peak = max((b["requests"] for b in out), default=0) or 1
    for b in out:
        b["h_ok"] = 100 * (b["requests"] - b["errors"]) / peak
        b["h_err"] = 100 * b["errors"] / peak
    return out


def _safe_config(form) -> dict:
    """Echo what the admin typed back into the form after a validation error."""
    try:
        return parse_config(form).model_dump()
    except ValidationError:
        d = TopicConfig().model_dump()
        for k in d:
            if k == "approved_sources":
                d[k] = form.getlist(k)
            elif isinstance(d[k], bool):
                d[k] = _bool(form, k)
            elif form.get(k) is not None:
                d[k] = form.get(k)
        return d


def app_from_env() -> FastAPI:
    """For `uvicorn research_agent.web.app:app_from_env --factory`."""
    from research_agent import db
    from research_agent.state.store import DEFAULT_STATE_DB, make_engine

    pw = os.environ.get("RA_ADMIN_PASSWORD")
    if not pw:
        raise RuntimeError("set RA_ADMIN_PASSWORD")
    return create_app(Store(make_engine(os.environ.get("RA_STATE_DB", DEFAULT_STATE_DB))), pw, db.DEFAULT_DB)
