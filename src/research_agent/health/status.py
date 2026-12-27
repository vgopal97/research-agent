"""What the health pages show: each outside service's state, and what is holding up each topic.

Everything here reads state that already exists (drops, the audit log's drop steps, the last
tick's report, api_services/api_usage); nothing new is written. "Blocked by" lines come from
drop status and step events rather than from schedule slots, so they stay right however drops
get requested (schedule, events, "send when ready").
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from research_agent.health import apis
from research_agent.state import schema as S
from research_agent.state.store import Store, utcnow

OK, INFO, WARN, BAD = "ok", "info", "warn", "bad"
RANK = {OK: 0, INFO: 1, WARN: 2, BAD: 3}
TICK_EXPECTED = timedelta(minutes=15)
TICK_LATE = timedelta(minutes=45)
QUEUED_LATE = timedelta(minutes=40)
FAILING_AFTER = 3


def worst(levels) -> str:
    return max(levels, key=lambda lv: RANK[lv], default=OK)


def _b(level: str, text: str, link: str = "", logs: str = "") -> dict:
    return {"level": level, "text": text, "link": link, "logs": logs}


# ---- services ---------------------------------------------------------------------------------
def _models():
    from research_agent.engine.llm import models_from_env

    try:
        return models_from_env()
    except Exception:  # noqa: BLE001 - a bad model spec shows up elsewhere
        return {}


def services_in_use(store: Store) -> dict[str, list[str]]:
    """service -> what uses it (roles for model providers, markets for data sources)."""
    use: dict[str, list[str]] = {}
    for role, spec in _models().items():
        use.setdefault(spec.provider, []).append(role)
    markets = {m for t in store.list_topics() if t["status"] == S.ACTIVE for m in t["markets"]}
    if "NSE" in markets:
        use.setdefault("nse", []).append("NSE topics")
        if apis.env_present("upstox"):
            use.setdefault("upstox", []).append("NSE live prices")
    if "US" in markets:
        if apis.env_present("alpaca"):
            use.setdefault("alpaca", []).append("US topics")
        for s in ("massive", "edgar", "nasdaq"):
            use.setdefault(s, []).append("US topics")
        use.setdefault("benzinga", []).append("US news")
    if markets:
        use.setdefault("worldnews", []).append("news for " + " and ".join(sorted(markets)) + " topics")
    if os.environ.get("RA_MAIL_ADDRESS"):
        use.setdefault("mail_send", []).append("drop and admin emails")
        use.setdefault("mail_read", []).append("replies and approvals")
    return use


def service_rows(store: Store, now: datetime | None = None) -> list[dict]:
    now = now or utcnow()
    apis.flush()
    today, month = apis.day_key(now), apis.day_key(now)[:8] + "01"
    cfg = apis.services(store.eng)
    use = services_in_use(store)
    usage: dict[str, dict] = {}
    for u in apis.usage_rows(store.eng, month):
        a = usage.setdefault(u["service"], {"month": 0, "today": 0, "errors_today": 0, "ms_today": 0,
                                            "tokens_today": 0, "tokens_month": 0})
        a["month"] += u["requests"]
        a["tokens_month"] += u["tokens"]
        if u["day"] == today:
            a["today"], a["errors_today"] = u["requests"], u["errors"]
            a["ms_today"], a["tokens_today"] = u["ms_total"], u["tokens"]
    feeds = {apis.FEED_PREFIX + f["name"]: f for f in store.feeds()}
    plan_rows = apis.plans(store.eng)
    names = list(apis.SERVICES) + sorted(feeds) + sorted(set(cfg) - set(apis.SERVICES) - set(feeds))
    rows = []
    for svc in names:
        meta = apis.SERVICES.get(svc)
        c = cfg.get(svc, {})
        u = usage.get(svc, {})
        f = feeds.get(svc)
        if meta is None and f is None and not u and not c.get("last_ok_at") and not c.get("last_error_at"):
            continue
        used_by = use.get(svc, [])
        if meta and meta.kind == "llm" and not used_by and not u:
            continue   # a provider nobody is configured to use
        row = {
            "service": svc, "label": apis.label(svc), "kind": meta.kind if meta else ("feed" if f else "other"),
            "note": meta.note if meta else (f["spec"].get("description", "") if f else ""),
            "critical": meta.critical if meta else "", "used_by": used_by,
            "enabled": (f["status"] != "disabled") if f else c.get("enabled", True),
            "feed": f, "quota_day": c.get("quota_day"), "quota_month": c.get("quota_month"),
            "pause_on_quota": bool(c.get("pause_on_quota")),
            "today": u.get("today", 0), "month": u.get("month", 0), "errors_today": u.get("errors_today", 0),
            "avg_ms": (u["ms_today"] // u["today"]) if u.get("today") else None,
            "tokens_today": u.get("tokens_today", 0), "tokens_month": u.get("tokens_month", 0),
            "last_ok_at": c.get("last_ok_at") or (f["last_ok"] if f else None),
            "last_error_at": c.get("last_error_at"), "last_error": c.get("last_error") or (f["last_error"] if f else None),
            "consecutive_errors": c.get("consecutive_errors") or 0,
            "blocked": apis.blocked(svc), "key": apis.env_present(svc, (f["spec"].get("api_key_env") or "") if f else ""),
        }
        row["plan"] = apis.plan_for(svc, plan_rows.get(svc), (f["spec"].get("host") or "") if f else "")
        row["can_fallback"] = svc in apis.LLM_PROVIDERS
        row["on_limit_text"] = on_limit_text(svc, row["plan"])
        if row["plan"]["limited_until"] and row["plan"]["limited_until"] <= now:
            row["plan"]["limited_until"] = None   # passed
        row["level"] = service_level(row, now)
        rows.append(row)
    return rows


def on_limit_text(svc: str, plan: dict) -> str:
    mode = plan.get("on_limit") or "continue"
    if mode == "stop":
        return "Stops calling it until the limit resets"
    if mode == "fallback":
        if not plan.get("fallback"):
            return "Fallback chosen but no target set: stops calling it"
        alt = plan["fallback"]
        blocked = apis.blocked(alt.split(":", 1)[0])
        return f"Switches to {alt}" + (f" (but {apis.label(alt.split(':', 1)[0])} is {blocked} too)" if blocked else "")
    return "Keeps calling it (your quota is only counted)"


def service_level(r: dict, now: datetime) -> str:
    if r["consecutive_errors"] >= FAILING_AFTER and r["last_error_at"] and now - r["last_error_at"] < timedelta(hours=6):
        return BAD
    if not r["enabled"] or r["blocked"]:
        return WARN if r["used_by"] else INFO
    if r["key"] is False and r["used_by"] and r["service"] != "anthropic":
        return WARN
    if r["errors_today"]:
        return WARN
    if r["quota_day"] and r["today"] >= 0.8 * r["quota_day"]:
        return WARN
    return OK


# ---- the scheduler ----------------------------------------------------------------------------
def _project() -> Path:
    return Path.cwd()


def scheduler_state(store: Store, now: datetime | None = None, project: Path | None = None) -> dict:
    from research_agent.maintain import planned_pause
    from research_agent.scheduler import last_tick

    now = now or utcnow()
    rep = last_tick(store) or {}
    last = store.last_log("tick")
    pause = planned_pause(project or _project(), now.replace(tzinfo=timezone.utc))
    out = {"last": last, "report": rep, "pause": pause, "steps": rep.get("steps", {}), "blockers": [], "took": ""}
    try:
        secs = (datetime.fromisoformat(rep["finished"]) - datetime.fromisoformat(rep["at"])).total_seconds()
        out["took"] = f"{secs / 60:.0f} min" if secs >= 90 else f"{secs:.0f} s"
    except (KeyError, TypeError, ValueError):
        pass
    if last is None:
        out["blockers"].append(_b(WARN, "The scheduler has never run, so nothing happens on its own. "
                                        "On the machine: `ra service install`.", logs="tick"))
    elif now - last > TICK_LATE:
        if pause:
            out["blockers"].append(_b(INFO, f"The scheduler is paused on purpose: {pause}"))
        else:
            out["blockers"].append(_b(BAD, f"The scheduler last ran {_ago(now - last)} ago (it should run every "
                                           f"15 minutes). No loads, drops or replies happen until it runs again. "
                                           f"On the machine: `ra service status`.", logs="tick"))
    for step, st in out["steps"].items():
        if not st.get("ok"):
            out["blockers"].append(_b(BAD, f"Last tick: the {step} step failed: {st.get('error', '')}", logs="tick"))
    gs = store.get_settings()
    spent = store.spend().get("today", 0.0)
    if gs.global_daily_budget_usd > 0 and spent >= gs.global_daily_budget_usd:
        out["blockers"].append(_b(BAD, f"Today's spend (${spent:.2f}) has reached the daily limit "
                                       f"(${gs.global_daily_budget_usd:.2f}). Model calls stop until tomorrow "
                                       f"(UTC) or until you raise it.", link="/settings"))
    from research_agent.scheduler import llm_holds

    for h in llm_holds(_models()):
        out["blockers"].append(_b(BAD, f"Drops are held: {h}.", link="/health/apis"))
    out["level"] = worst(b["level"] for b in out["blockers"])
    return out


IST = ZoneInfo("Asia/Kolkata")


def _t(dt: datetime) -> str:
    """Naive UTC -> '20 Dec, 00:05 IST'."""
    return dt.replace(tzinfo=timezone.utc).astimezone(IST).strftime("%d %b, %H:%M") + " IST"


def _ago(td: timedelta) -> str:
    m = int(td.total_seconds() // 60)
    if m < 90:
        return f"{m} min"
    if m < 48 * 60:
        return f"{m // 60} h"
    return f"{m // 1440} days"


# ---- drops and topics -------------------------------------------------------------------------
_STEP = re.compile(r"^drop (\d+): (.+)$")


def drop_steps(store: Store, topic_id: int, limit: int = 2000) -> dict[int, list[dict]]:
    """drop_id -> [{step, at}] in order, from the engine's drop_step audit entries."""
    out: dict[int, list[dict]] = {}
    for e in reversed(store.activity(topic_id, limit)):
        if e["action"] != "drop_step":
            continue
        m = _STEP.match(e["detail"] or "")
        if m:
            out.setdefault(int(m.group(1)), []).append({"step": m.group(2), "at": e["at"]})
    return out


def timeline(d: dict, steps: list[dict]) -> list[dict]:
    """A drop's steps with their outcome: done, current, failed (with the error) or waiting."""
    out = [{"step": "requested", "at": d["requested_at"], "state": "done", "detail": d["trigger"]}]
    st = d["status"]
    failed_at = None
    if st in ("failed", "cancelled") and d.get("error"):
        m = re.match(r"(?:stopped at )?([\w ]+?):", d["error"])
        failed_at = m.group(1) if m else None
    for i, s in enumerate(steps):
        last = i == len(steps) - 1
        state = "done"
        if last and st == "running":
            state = "current"
        elif last and st in ("failed", "cancelled") and (failed_at is None or failed_at == s["step"]):
            state = "failed"
        out.append({"step": s["step"], "at": s["at"], "state": state,
                    "detail": d.get("error") if state == "failed" else ""})
    if st == "awaiting_approval":
        out.append({"step": "plan approval", "at": None, "state": "waiting", "detail": "waiting for the admin"})
    elif st in ("pending", "approved"):
        out.append({"step": "queued", "at": None, "state": "waiting", "detail": "runs on the next scheduler tick"})
    elif st == "done":
        out.append({"step": "finished", "at": d["finished_at"], "state": "done", "detail": d.get("summary") or ""})
    elif st == "held":
        out.append({"step": "held back (not sent)", "at": d["finished_at"], "state": "done",
                    "detail": (d.get("summary") or "")[6:]})
    elif st in ("failed", "cancelled") and not any(x["state"] == "failed" for x in out):
        out.append({"step": st, "at": d["finished_at"], "state": "failed", "detail": d.get("error") or ""})
    return out


def _evidence_count(store: Store, topic_id: int, drop_id: int) -> int:
    return sum(1 for e in store.evidence(topic_id, drop_id=drop_id) if e["source_type"] != "plan")


def topic_health(store: Store, t: dict, now: datetime | None = None, sched: dict | None = None,
                 services: dict[str, dict] | None = None) -> dict:
    """The topic's blockers, most serious first, and its newest drop's timeline."""
    from research_agent.scheduler import MAX_RETRIES, retriable

    now = now or utcnow()
    tid, cfg = t["topic_id"], t["config"]
    out: list[dict] = []
    if t["status"] != S.ACTIVE:
        out.append(_b(WARN if t["status"] == S.PAUSED else INFO,
                      f"The topic is {t['status']}, so it doesn't run.", link=f"/topics/{tid}"))
    month = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    limit = cfg.get("monthly_budget_usd") or 0
    if limit > 0:
        spent = store.spend_since(month, topic_id=tid)
        if spent >= limit:
            out.append(_b(BAD, f"Monthly budget used up (${spent:.2f} of ${limit:.2f}). New drops stop until next "
                               f"month or until you raise it.", link=f"/topics/{tid}/edit"))
    drops = sorted(store.drops(tid), key=lambda d: d["drop_id"])
    steps = drop_steps(store, tid)
    held = [b for b in (sched or {}).get("blockers", []) if b["level"] == BAD]
    for d in drops:
        did, st, link = d["drop_id"], d["status"], f"/topics/{tid}/drops/{d['drop_id']}"
        logs = f"drop={did}&topic={tid}"
        if st == "awaiting_approval":
            plans = [e for e in store.evidence(tid, drop_id=did) if e["source_type"] == "plan"]
            since = plans[-1]["created_at"] if plans else d["requested_at"]
            auto = since + timedelta(hours=cfg.get("approval_timeout_hours", 24))
            out.append(_b(WARN, f"Drop {did} waits for your plan approval (since {_t(since)}); "
                                f"it goes ahead on its own at {_t(auto)}.", link=link))
        elif st in ("pending", "approved"):
            if held:
                out.append(_b(BAD, f"Drop {did} is queued but held: " + "; ".join(b["text"] for b in held),
                              link=link, logs=logs))
            elif now - d["requested_at"] > QUEUED_LATE and t["status"] == S.ACTIVE:
                out.append(_b(WARN, f"Drop {did} has been queued since {_t(d['requested_at'])} and "
                                    f"hasn't started. Another drop may be running, or ticks are failing.",
                              link=link, logs="tick"))
            else:
                out.append(_b(INFO, f"Drop {did} is queued and runs on the next scheduler tick.", link=link))
        elif st == "running":
            cur = (steps.get(did) or [{"step": "starting", "at": d["started_at"]}])[-1]
            out.append(_b(INFO, f"Drop {did} is running: {cur['step']} since {_t((cur['at'] or now))}.",
                          link=link, logs=logs))
    last = next((d for d in reversed(drops) if d["status"] in ("done", "held", "failed", "cancelled")), None)
    has_open = any(d["status"] in S.DROP_OPEN_STATUSES for d in drops)
    if last is not None and last["status"] == "failed" and not has_open:
        did = last["drop_id"]
        attempt = int(last["trigger"][5:] or 0) if last["trigger"].startswith("retry") else 0
        nxt = ("The scheduler retries it soon (retry {} of {}).".format(attempt + 1, MAX_RETRIES)
               if retriable(last) and attempt < MAX_RETRIES and t["status"] == S.ACTIVE
               else "It won't be retried on its own; fix the cause and run a drop from the topic page.")
        out.append(_b(BAD, f"Drop {did} failed: {last.get('error') or 'no error recorded'}. {nxt}",
                      link=f"/topics/{tid}/drops/{did}", logs=f"drop={did}&topic={tid}"))
    elif last is not None and last["status"] == "done" and _evidence_count(store, tid, last["drop_id"]) == 0:
        out.append(_b(WARN, f"Drop {last['drop_id']} finished with no evidence: the research found no data. "
                            f"Check the data sources this topic needs.", link=f"/topics/{tid}/drops/{last['drop_id']}",
                      logs=f"drop={last['drop_id']}&topic={tid}"))
    prices = "alpaca" if apis.env_present("alpaca") else "massive"
    needs = {"NSE": ["nse"], "US": [prices, "edgar", "nasdaq"]}
    for m in t["markets"]:
        for svc in needs.get(m, []):
            r = (services or {}).get(svc)
            if r is None:
                continue
            if not r["enabled"] or r["blocked"]:
                out.append(_b(WARN, f"{r['label']} is {r['blocked'] or 'switched off'}: {m} data isn't updated.",
                              link="/health/apis"))
            elif r["level"] == BAD:
                out.append(_b(BAD, f"{r['label']} keeps failing ({r['consecutive_errors']} in a row): {r['last_error']}",
                              link="/health/apis", logs=f"service={svc}"))
    waiting = [r for r in store.data_requests(topic_id=tid) if r["status"] == "awaiting_admin"]
    if waiting:
        out.append(_b(WARN, f"{len(waiting)} data request(s) wait for your decision.", link="/data"))
    out.sort(key=lambda b: -RANK[b["level"]])
    newest = drops[-1] if drops else None
    return {"topic": t, "blockers": out, "level": worst(b["level"] for b in out) if t["status"] == S.ACTIVE else INFO,
            "drop": newest, "timeline": timeline(newest, steps.get(newest["drop_id"], [])) if newest else []}


def overview(store: Store, now: datetime | None = None) -> dict:
    now = now or utcnow()
    sched = scheduler_state(store, now)
    rows = service_rows(store, now)
    by = {r["service"]: r for r in rows}
    topics = [topic_health(store, t, now, sched, by) for t in store.list_topics()]
    level = worst([sched["level"]] + [r["level"] for r in rows if r["used_by"]] +
                  [x["level"] for x in topics if x["topic"]["status"] == S.ACTIVE])
    return {"level": level, "scheduler": sched, "services": rows, "topics": topics}


def badge(store: Store) -> str:
    """Cheap overall level for the header: scheduler, failing services, failed or held drops."""
    try:
        return overview(store)["level"]
    except Exception:  # noqa: BLE001 - the header must render even if a check breaks
        return WARN
