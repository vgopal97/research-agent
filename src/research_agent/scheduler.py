"""One scheduler tick (`ra tick`), run every ~15 minutes by launchd or cron.

Nothing runs continuously (design doc): each tick does whatever is due and exits.
Every drop row is a research round; the engine's readiness check decides whether it is sent
(engine/readiness.py). Rounds are woken by events, not a timetable:
  1. load the day's market data once the exchange has published it
  2. find event triggers (unusual moves, new US filings) and merge them into one round
  2a. knowledge graph: refresh the backbone and prune it weekly (graph/upkeep.py)
  2b. wake-ups: a new topic's first round, hypotheses whose data has landed, the lead's own
      timers (resolved by code every tick), new stakeholder questions
  3. the fallback schedule (cadence), only if no round ran lately
  Rounds stay within each topic's daily cap and weekly round budget.
  4. retry failed drops (twice at most, never after a budget stop)
  5. read and answer stakeholder email
  6. approve plans that waited past the topic's timeout
  7. run pending and approved drops, email them
  8. budget alerts to the admin, and alerts for outside services that keep failing
A lock file keeps two ticks from overlapping. Each step is guarded: one failing step is
logged and the rest still run.
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from research_agent.health import apis
from research_agent.state import schema as S
from research_agent.state.config import WEEKDAYS, TopicConfig
from research_agent.state.store import Store, utcnow

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

NSE_DATA_READY = time(19, 0)       # IST; bhavcopy is usually out by 18:30
US_DATA_READY = time(18, 30)       # New York; Massive's end-of-day aggregates settle after the close
ALPACA_DATA_READY = time(20, 20)   # New York; Alpaca's daily bar is final once after-hours trading ends
LOAD_RETRY_EVERY = timedelta(hours=2)
MOVE_SIGMA = 3.0                   # unusual move: |excess return| > 3x trailing std
MOVE_MIN_ABS = 0.03                # ... and at least 3% (quiet stocks have tiny std)
MOVE_WINDOW = 60                   # trading days of history for the std
FRESH_DAYS = 5                     # only react to data this recent
MAX_RETRIES = 2
DRIVERS_EVERY = timedelta(hours=20)
DROP_ROLES = ("lead", "worker", "reviewer", "critic")
SERVICE_ALERT_AFTER = 3            # failures in a row before the admin gets an email
SERVICE_ALERT_EVERY = timedelta(hours=24)
RETRY_BACKOFF = timedelta(minutes=30)
SPIKE_FACTOR = 3.0
SPIKE_MIN_USD = 1.0


# ---- schedule -------------------------------------------------------------------------
def next_scheduled_drop(t: dict, now_utc: datetime) -> datetime | None:
    """Next scheduled drop time (naive UTC) strictly after now_utc, or None."""
    if t["status"] != S.ACTIVE:
        return None
    cfg = t["config"]
    if cfg["cadence"] == "manual":
        return None
    hh, mm = map(int, cfg["drop_time_ist"].split(":"))
    now = now_utc.replace(tzinfo=UTC).astimezone(IST)
    cand = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if cfg["cadence"] == "daily":
        if cand <= now:
            cand += timedelta(days=1)
    elif cfg["cadence"] == "monthly":
        cand = cand.replace(day=1)
        if cand <= now:
            cand = (cand + timedelta(days=32)).replace(day=1)
    else:  # weekly / fortnightly on drop_weekday
        wd = WEEKDAYS.index(cfg["drop_weekday"])
        cand += timedelta(days=(wd - cand.weekday()) % 7)
        if cand <= now:
            cand += timedelta(days=7)
        last = t.get("last_drop")
        if cfg["cadence"] == "fortnightly" and last is not None:
            while cand.astimezone(UTC).replace(tzinfo=None) - last < timedelta(days=13):
                cand += timedelta(days=7)
    return cand.astimezone(UTC).replace(tzinfo=None)


def ist_day_start(now_utc: datetime) -> datetime:
    """Start of today in IST, as naive UTC (the daily drop cap counts IST days)."""
    d = now_utc.replace(tzinfo=UTC).astimezone(IST).replace(hour=0, minute=0, second=0, microsecond=0)
    return d.astimezone(UTC).replace(tzinfo=None)


@dataclass
class TickReport:
    lines: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    steps: dict[str, dict] = field(default_factory=dict)   # step -> {ok, ms, error}; shown on the health page

    def add(self, msg: str) -> None:
        log.info("%s", msg)
        self.lines.append(msg)


def _guard(store: Store, rep: TickReport, step: str, fn: Callable[[], None]) -> None:
    import time as _time

    t0, n0 = _time.monotonic(), len(rep.lines)
    try:
        fn()
        rep.steps[step] = {"ok": True, "ms": int((_time.monotonic() - t0) * 1000), "lines": rep.lines[n0:][-5:]}
    except Exception as e:  # noqa: BLE001 - a tick must keep going; the error is logged
        msg = f"{step}: {e.__class__.__name__}: {e}"
        log.exception("tick step failed: %s", step)
        rep.errors.append(msg)
        rep.steps[step] = {"ok": False, "ms": int((_time.monotonic() - t0) * 1000), "error": msg[:1000],
                           "lines": rep.lines[n0:][-5:]}
        store.log(None, "scheduler", "tick_error", msg[:2000])


# ---- 1. data loads --------------------------------------------------------------------
def _missing_range(con, exchange: str, today: date) -> tuple[date, date] | None:
    last = con.execute("SELECT max(trade_date) FROM prices_daily WHERE exchange = ?", [exchange]).fetchall()[0][0]
    if last is None or last >= today:
        return None  # nothing loaded yet for this market (first load is manual) or up to date
    return last + timedelta(days=1), min(today, last + timedelta(days=31))


def due_loads(store: Store, con, now_utc: datetime) -> list[tuple[str, date, date]]:
    """(market, start, end) loads that are due: published data missing, not tried in 2 hours."""
    from research_agent.market.ingest import us_price_vendors

    out = []
    us = us_price_vendors()
    us_ready = ALPACA_DATA_READY if us[:1] == ["alpaca"] else US_DATA_READY
    for mkt, tz, ready in (("NSE", IST, NSE_DATA_READY), ("US", ET, us_ready)):
        local = now_utc.replace(tzinfo=UTC).astimezone(tz)
        today = local.date() if local.time() >= ready else local.date() - timedelta(days=1)
        while today.weekday() >= 5:
            today -= timedelta(days=1)
        rng = _missing_range(con, mkt, today)
        if rng is None:
            continue
        if (mkt == "US" and not us) or (mkt == "NSE" and apis.blocked("nse")):
            continue   # no key, or switched off (or over quota) on the health page
        last = store.last_log("data_load", f"{mkt} ")
        if last and now_utc - last < LOAD_RETRY_EVERY:
            continue
        out.append((mkt, *rng))
    return out


def run_loads(store: Store, market_db: Path, now_utc: datetime, rep: TickReport, ingest_mod=None) -> None:
    from research_agent import db
    from research_agent.market import ingest as default_ingest

    ingest = ingest_mod or default_ingest
    if not Path(market_db).exists():
        return
    con = db.connect(market_db)
    try:
        for mkt, start, end in due_loads(store, con, now_utc):
            if mkt == "NSE":
                results = [ingest.ingest_nse_equities(con, start, end), ingest.ingest_nse_indices(con, start, end)]
            else:
                results = [ingest.ingest_us_prices(con, start, end)]
                syms = _topic_symbols(store, "US")
                if syms:
                    results.append(ingest.ingest_us_filings(con, syms))
            summary = "; ".join(r.summary() for r in results)
            store.log(None, "scheduler", "data_load", f"{mkt} {start}..{end}: {summary}"[:2000])
            rep.add(f"loaded {mkt} {start}..{end}")
    finally:
        con.close()


def load_drivers(store: Store, market_db: Path, now_utc: datetime, rep: TickReport, ingest_mod=None) -> None:
    """Once a day: the daily FRED series behind the graph's drivers."""
    from research_agent import db
    from research_agent.market import ingest as default_ingest

    last = store.last_log("data_load", "drivers ")
    if not Path(market_db).exists() or apis.blocked("fred") or (last and now_utc - last < DRIVERS_EVERY):
        return
    con = db.connect(market_db)
    try:
        r = (ingest_mod or default_ingest).ingest_driver_series(con)
        store.log(None, "scheduler", "data_load", f"drivers {r.summary()}"[:2000])
        rep.add("loaded driver series")
    finally:
        con.close()


def _topic_symbols(store: Store, exchange: str) -> list[str]:
    from research_agent.engine import datamap

    syms = set()
    for t in store.list_topics():
        if t["status"] == S.ACTIVE:
            mapped = datamap.listings(store.needs(t["topic_id"])) if t["config"].get("any_data") else []
            syms |= {s["symbol"] for s in [*t["stocks"], *mapped] if s["exchange"] == exchange and s["security_id"]}
    return sorted(syms)


# ---- 2. event triggers ----------------------------------------------------------------
def unusual_move(con, security_id: int, exchange: str, as_of: datetime) -> dict | None:
    """The latest day's excess return versus the benchmark, if it is unusual."""
    from research_agent.tools.common import BENCHMARKS, benchmark_series, price_series

    end = con.execute("SELECT max(trade_date) FROM prices_daily WHERE security_id = ? AND exchange = ?",
                      [security_id, exchange]).fetchall()[0][0]
    if end is None:
        return None
    start = end - timedelta(days=int(MOVE_WINDOW * 1.6) + 10)
    px = price_series(con, security_id, exchange, start, end, as_of)
    bench = benchmark_series(con, exchange, BENCHMARKS[exchange], start, end, as_of)
    if px.empty or bench.empty:
        return None
    r = px["adj_close"].pct_change()
    b = bench.reindex(px.index).pct_change()
    ex = (r - b).dropna()
    if len(ex) < MOVE_WINDOW // 2 + 1:
        return None
    last, hist = float(ex.iloc[-1]), ex.iloc[-MOVE_WINDOW - 1:-1]
    sd = float(hist.std())
    if not math.isfinite(sd) or sd == 0:
        return None
    if abs(last) <= MOVE_SIGMA * sd or abs(last) < MOVE_MIN_ABS:
        return None
    return {"date": str(ex.index[-1].date()), "excess_return": round(last, 4),
            "stock_return": round(float(r.iloc[-1]), 4), "benchmark": BENCHMARKS[exchange],
            "trailing_std": round(sd, 4), "sigmas": round(abs(last) / sd, 1)}


def find_triggers(store: Store, con, now_utc: datetime, rep: TickReport) -> None:
    """Record new triggers for active topics that allow event drops (deduped per event)."""
    fresh = (now_utc - timedelta(days=FRESH_DAYS)).date()
    for t in store.list_topics():
        if t["status"] != S.ACTIVE or not t["config"]["event_triggers"]:
            continue
        tid = t["topic_id"]
        for s in t["stocks"]:
            sid, exch = s["security_id"], s["exchange"]
            if not sid:
                continue
            mv = unusual_move(con, sid, exch, now_utc)
            if mv and date.fromisoformat(mv["date"]) >= fresh:
                ref = f"move:{exch}:{s['symbol']}:{mv['date']}"
                if store.add_trigger(tid, ref, json.dumps({"kind": "unusual_move", "symbol": s["symbol"],
                                                           "exchange": exch, **mv})):
                    rep.add(f"topic {tid}: trigger {ref}")
            if exch == "US":
                for f in _new_filings(con, sid, fresh):
                    ref = f"filing:US:{s['symbol']}:{f['accession']}"
                    if store.add_trigger(tid, ref, json.dumps({"kind": "filing", "symbol": s["symbol"],
                                                               "exchange": exch, **f})):
                        rep.add(f"topic {tid}: trigger {ref}")


def _new_filings(con, security_id: int, since: date) -> list[dict]:
    """8-K filings (results, material events) filed since `since`."""
    try:
        rows = con.execute("SELECT form, filing_date, items, accession FROM filings WHERE security_id = ? "
                           "AND form IN ('8-K', '8-K/A') AND filing_date >= ? ORDER BY filing_date",
                           [security_id, since]).fetchall()
    except Exception:  # noqa: BLE001 - no filings table yet
        return []
    return [{"form": r[0], "filing_date": str(r[1]), "items": r[2], "accession": r[3]} for r in rows]


def request_event_drops(store: Store, now_utc: datetime, rep: TickReport) -> None:
    """One drop per topic for the triggers collected over the merge window."""
    for t in store.list_topics():
        tid, cfg = t["topic_id"], t["config"]
        if t["status"] != S.ACTIVE or not cfg["event_triggers"] or t["pending_drops"]:
            continue  # an open drop will pick the triggers up when it starts
        trig = store.unclaimed_triggers(tid)
        if not trig:
            continue
        if now_utc - trig[0]["created_at"] < timedelta(hours=cfg["event_merge_hours"]):
            continue  # still collecting
        if round_blocked(store, t, now_utc):
            continue
        did = store.request_drop(tid, trigger="event", actor="scheduler")
        rep.add(f"topic {tid}: event drop {did} for {len(trig)} trigger(s)")


# ---- 2b. wake-ups ----------------------------------------------------------------------
def round_blocked(store: Store, t: dict, now_utc: datetime) -> str | None:
    """Why the topic can't start another automatic round now (daily cap, weekly round budget)."""
    tid, cfg = t["topic_id"], t["config"]
    if store.drops_requested_since(tid, ist_day_start(now_utc)) >= cfg["max_drops_per_day"]:
        return f"daily cap of {cfg['max_drops_per_day']} round(s) reached"
    cap = cfg["weekly_round_budget_usd"]
    if cap > 0:
        spent = store.spend_since(now_utc - timedelta(days=7), topic_id=tid)
        if spent >= cap:
            key = f"topic {tid} weekly cap {now_utc:%Y-%m-%d}"
            if store.last_log("round_cap", key) is None:
                store.log(tid, "scheduler", "round_cap", f"{key}: ${spent:.2f} of ${cap:.2f} in 7 days; "
                                                          "automatic rounds wait")
            return f"weekly round budget used (${spent:.2f} of ${cap:.2f})"
    return None


def wake_reason(store: Store, t: dict) -> str | None:
    tid = t["topic_id"]
    ds = store.drops(tid)
    if not ds:
        return "start"
    if store.wakeups(tid, status="due"):
        return "wakeup"
    last_req = max(d["requested_at"] for d in ds)
    if any(b["source"] == "stakeholder" and b["status"] == "open" and b["created_at"] > last_req
           for b in store.backlog(tid)):
        return "question"
    return None


def request_wake_rounds(store: Store, now_utc: datetime, rep: TickReport) -> None:
    for t in store.list_topics():
        tid = t["topic_id"]
        if t["status"] != S.ACTIVE or t["pending_drops"] or t["config"]["cadence"] == "manual":
            continue   # manual topics run only when the admin asks
        why = wake_reason(store, t)
        if why is None:
            continue
        blocked = round_blocked(store, t, now_utc)
        if blocked:
            continue
        did = store.request_drop(tid, trigger=why, actor="scheduler")
        rep.add(f"topic {tid}: round {did} ({why})")


def refresh_wakeups(store: Store, con, now_utc: datetime, rep: TickReport) -> None:
    from research_agent.engine.wakeups import refresh_all

    for line in refresh_all(store, con, now_utc):
        rep.add(line)


# ---- 3. fallback schedule ---------------------------------------------------------------
FALLBACK_QUIET = {"daily": timedelta(hours=12), "weekly": timedelta(days=6), "fortnightly": timedelta(days=12),
                  "monthly": timedelta(days=24)}


def request_scheduled_drops(store: Store, now_utc: datetime, rep: TickReport) -> None:
    """The safety net: a round on the cadence's slot, unless another round ran recently."""
    for t in store.list_topics():
        tid, cfg = t["topic_id"], t["config"]
        if t["status"] != S.ACTIVE or cfg["cadence"] == "manual" or t["pending_drops"]:
            continue
        slot = next_scheduled_drop(t, _last_slot(store, t))
        if slot is None or slot > now_utc:
            continue
        ds = [d for d in store.drops(tid) if not d["trigger"].startswith("retry")]
        recent = max((d["requested_at"] for d in ds), default=None)
        if recent is not None and now_utc - recent < FALLBACK_QUIET[cfg["cadence"]]:
            store.log(tid, "scheduler", "schedule_slot", f"{slot:%Y-%m-%d %H:%M} skipped: a round ran "
                                                         f"{recent:%Y-%m-%d %H:%M}")
            continue
        if round_blocked(store, t, now_utc):
            continue
        did = store.request_drop(tid, trigger="schedule", actor="scheduler")
        store.log(tid, "scheduler", "schedule_slot", f"{slot:%Y-%m-%d %H:%M} drop {did}")
        rep.add(f"topic {tid}: scheduled drop {did}")


def _last_slot(store: Store, t: dict) -> datetime:
    """The last slot that got a drop (naive UTC); the topic's creation time if none yet."""
    for e in store.activity(t["topic_id"], limit=500):
        if e["action"] == "schedule_slot":
            return datetime.strptime(e["detail"][:16], "%Y-%m-%d %H:%M")
    return t["created_at"]


# ---- 4. retries -----------------------------------------------------------------------
def retriable(d: dict) -> bool:
    """Failures worth retrying: model or network errors. Budget stops and pauses are not."""
    err = d.get("error") or ""
    return (d["status"] == "failed" and not err.startswith("stopped at") and "budget" not in err.lower()
            and "on the health page" not in err)   # a switched-off service: wait for the admin


def request_retries(store: Store, now_utc: datetime, rep: TickReport) -> None:
    for t in store.list_topics():
        tid = t["topic_id"]
        if t["status"] != S.ACTIVE or t["pending_drops"]:
            continue
        ds = store.drops(tid)
        if not ds:
            continue
        last = max(ds, key=lambda d: d["drop_id"])
        if not retriable(last):
            continue
        attempt = int(last["trigger"][5:] or 0) if last["trigger"].startswith("retry") else 0
        if attempt >= MAX_RETRIES:
            continue
        if last["finished_at"] and now_utc - last["finished_at"] < RETRY_BACKOFF * (attempt + 1):
            continue
        did = store.request_drop(tid, trigger=f"retry{attempt + 1}", actor="scheduler")
        store.log(tid, "scheduler", "drop_retry", f"drop {did} retries drop {last['drop_id']} "
                                                  f"(attempt {attempt + 1} of {MAX_RETRIES})")
        rep.add(f"topic {tid}: retry drop {did} for failed drop {last['drop_id']}")


# ---- 6/7. approvals and runs ----------------------------------------------------------
def approve_timed_out(store: Store, now_utc: datetime | None = None) -> list[tuple[int, int]]:
    """Awaiting plans past the topic's approval timeout proceed (design doc: proceed after 24h)."""
    now_utc = now_utc or utcnow()
    out = []
    for t in store.list_topics():
        hours = t["config"]["approval_timeout_hours"]
        for d in store.drops(t["topic_id"]):
            if d["status"] != "awaiting_approval":
                continue
            plans = [e for e in store.evidence(t["topic_id"], drop_id=d["drop_id"]) if e["source_type"] == "plan"]
            if plans and now_utc - plans[-1]["created_at"] >= timedelta(hours=hours):
                store.decide_plan(t["topic_id"], d["drop_id"], approve=True, actor="scheduler", note="")
                store.log(t["topic_id"], "scheduler", "plan_timeout",
                          f"drop {d['drop_id']}: no reply in {hours}h, proceeding")
                out.append((t["topic_id"], d["drop_id"]))
    return out


def runnable_drops(store: Store) -> list[tuple[int, int]]:
    todo = []
    for t in store.list_topics():
        if store.can_run(t["topic_id"]):
            todo += [(t["topic_id"], d["drop_id"]) for d in store.drops(t["topic_id"])
                     if d["status"] in ("pending", "approved")]
    return todo


def run_and_mail(store: Store, market_con, todo: list[tuple[int, int]], models: dict, mcfg, tr,
                 out_dir: Path | None, as_of=None, say: Callable[[str], None] = print,
                 providers: dict | None = None) -> int:
    """Run each drop, then email the drop (or the plan, if it waits for approval). Returns 0 if all ok."""
    from research_agent.engine.budget import DropBudget
    from research_agent.engine.drop import run_drop
    from research_agent.engine.llm import LLM
    from research_agent.mail.service import send_drop, send_plan
    from research_agent.mail.transport import TransportError

    rc = 0
    for tid, did in todo:
        t = store.get_topic(tid)
        budget = DropBudget(store, tid, did, TopicConfig.model_validate(t["config"]), store.get_settings())
        llm = LLM(budget, models=models, **({"providers": providers} if providers else {}))
        say(f"topic {tid} drop {did}: running")
        try:
            run_drop(store, llm, market_con, tid, did, out_dir=out_dir, as_of=as_of)
        except Exception as e:  # noqa: BLE001 - recorded on the drop by run_drop; keep going
            say(f"topic {tid} drop {did}: crashed: {e.__class__.__name__}: {e}")
        d = store.get_drop(tid, did)
        say(f"topic {tid} drop {did}: {d['status']} · ${d['cost_usd']:.2f} · {d['tokens']:,} tokens"
            + (f" · {d['error']}" if d["error"] else "")
            + (f" · {out_dir / f'topic{tid}-drop{did}.html'}" if d["status"] == "done" and out_dir else ""))
        try:
            if d["status"] == "awaiting_approval":
                if mcfg:
                    send_plan(store, tr, mcfg, tid, did)
                    say("  plan emailed to the admin for approval")
                else:
                    say("  plan waits for approval in the dashboard")
            elif d["status"] == "done" and mcfg:
                r = send_drop(store, tr, mcfg, tid, did)
                say(f"  emailed to {len(r['sent'])} stakeholder(s) and the admin")
            elif d["status"] == "held":
                say(f"  not sent: {(d['summary'] or '')[6:]}")
        except TransportError as e:
            say(f"  email failed: {e}")
            rc = 1
        rc = rc or (0 if d["status"] in ("done", "held", "awaiting_approval") else 1)
    return rc


# ---- 8. budget alerts -----------------------------------------------------------------
def budget_alerts(store: Store, now_utc: datetime) -> list[tuple[str, str]]:
    """New alerts as (key, message); each key is raised once (deduped in the audit log)."""
    gs = store.get_settings()
    out = []
    month = now_utc.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    day = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)

    def crossed(spent: float, limit: float) -> list[int]:
        if limit <= 0:
            return []
        pct = 100 * spent / limit
        return [th for th in sorted(gs.alert_thresholds_pct) if pct >= th]

    for t in store.list_topics():
        tid, limit = t["topic_id"], t["config"]["monthly_budget_usd"]
        spent = store.spend_since(month, topic_id=tid)
        for th in crossed(spent, limit)[-1:]:
            out.append((f"topic {tid} {month:%Y-%m} {th}%",
                        f"Topic {tid} \"{t['title']}\" has used {th}%+ of its monthly budget: "
                        f"${spent:.2f} of ${limit:.2f}." + (" New drops will stop until next month or until "
                                                           "you raise the budget." if th >= 100 else "")))
    spent = store.spend_since(day)
    for th in crossed(spent, gs.global_daily_budget_usd)[-1:]:
        out.append((f"global {day:%Y-%m-%d} {th}%",
                    f"Today's spend across all topics is at {th}%+ of the daily limit: "
                    f"${spent:.2f} of ${gs.global_daily_budget_usd:.2f}."))
    hour = now_utc.replace(minute=0, second=0, microsecond=0)
    last_hour = store.spend_since(now_utc - timedelta(hours=1))
    week = store.spend_since(now_utc - timedelta(days=7)) - last_hour
    avg = week / (7 * 24 - 1)
    if last_hour >= SPIKE_MIN_USD and last_hour > SPIKE_FACTOR * max(avg, 0.01):
        out.append((f"spike {hour:%Y-%m-%d %H}",
                    f"Spend spike: ${last_hour:.2f} in the last hour against an hourly average of ${avg:.2f} "
                    f"over the past week."))
    return [(k, m) for k, m in out if store.last_log("budget_alert", k + ":") is None]


def send_alerts(store: Store, now_utc: datetime, mcfg, tr, rep: TickReport) -> None:
    from research_agent.mail import messages as M

    for key, msg in budget_alerts(store, now_utc):
        store.log(None, "scheduler", "budget_alert", f"{key}: {msg}")
        rep.add(f"alert: {msg}")
        if mcfg:
            tr.send(M.build(mcfg, to=mcfg.admin, subject=M.admin_subject("Budget alert"),
                            text=msg + "\n\nSpend and limits are on the dashboard's Settings page."))


# ---- the tick -------------------------------------------------------------------------
class TickLocked(RuntimeError):
    pass


class TickLock:
    def __init__(self, path: Path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.f.close()
            raise TickLocked(f"another tick is running ({self.path})") from None
        self.f.write(str(os.getpid()))
        self.f.flush()
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()
        return False


def tick(store: Store, market_db: Path, *, now_utc: datetime | None = None, models: dict | None = None,
         providers: dict | None = None, mcfg=None, tr=None, out_dir: Path | None = Path("data/drops"),
         load_data: bool = True, run: bool = True, ingest_mod=None, scout_fn=None) -> TickReport:
    from research_agent import db

    now = now_utc or utcnow()
    rep = TickReport()
    store.log(None, "scheduler", "tick", f"tick at {now:%Y-%m-%d %H:%M} UTC")
    if load_data:
        _guard(store, rep, "data load", lambda: run_loads(store, market_db, now, rep, ingest_mod))
        _guard(store, rep, "driver data", lambda: load_drivers(store, market_db, now, rep, ingest_mod))
    if Path(market_db).exists():
        _guard(store, rep, "data agent", lambda: data_step(store, market_db, now, models, providers, mcfg, tr, rep,
                                                           load_data=load_data, scout_fn=scout_fn))
    con = db.connect_readonly(market_db) if Path(market_db).exists() else None
    try:
        if con is not None:
            _guard(store, rep, "event triggers", lambda: find_triggers(store, con, now, rep))
            if load_data:
                _guard(store, rep, "knowledge graph", lambda: graph_step(store, con, now, rep))
                _guard(store, rep, "graph links", lambda: graph_links_step(store, con, now, models, providers, rep))
        if load_data:
            _guard(store, rep, "news sweep", lambda: news_step(store, con, now, rep))
        _guard(store, rep, "event drops", lambda: request_event_drops(store, now, rep))
        _guard(store, rep, "wake-ups", lambda: refresh_wakeups(store, con, now, rep))
        _guard(store, rep, "wake rounds", lambda: request_wake_rounds(store, now, rep))
        _guard(store, rep, "scheduled drops", lambda: request_scheduled_drops(store, now, rep))
        _guard(store, rep, "retries", lambda: request_retries(store, now, rep))
        if mcfg is not None and models is not None:
            _guard(store, rep, "mail", lambda: _poll_mail(store, mcfg, tr, models, providers, rep, con))
        _guard(store, rep, "plan timeouts", lambda: [rep.add(f"topic {t} drop {d}: plan timed out, proceeding")
                                                    for t, d in approve_timed_out(store, now)])
        if run and con is not None and models is not None:
            todo = runnable_drops(store)
            held = llm_holds(models)
            if todo and held:
                rep.add(f"{len(todo)} drop(s) held: " + "; ".join(held))
                todo = []
            if todo:
                _guard(store, rep, "drops", lambda: run_and_mail(store, con, todo, models, mcfg, tr, out_dir,
                                                                  say=rep.add, providers=providers))
        if run and con is not None and models is not None and mcfg is not None:   # after the rounds they wait for
            _guard(store, rep, "question follow-ups", lambda: _follow_up(store, mcfg, tr, models, providers, rep, con))
        _guard(store, rep, "alerts", lambda: send_alerts(store, utcnow() if now_utc is None else now,
                                                         mcfg, tr, rep))
        _guard(store, rep, "service alerts", lambda: service_alerts(store, utcnow() if now_utc is None else now,
                                                                    mcfg, tr, rep))
    finally:
        if con is not None:
            con.close()
        apis.flush()
        save_tick(store, now, rep)
    return rep


def news_step(store: Store, con, now: datetime, rep: TickReport) -> None:
    from research_agent.news import sweep

    sweep.step(store, now, rep.add, name_of=sweep.name_lookup(con))


def graph_step(store: Store, con, now: datetime, rep: TickReport) -> None:
    from research_agent.graph import upkeep

    upkeep.step(store, con, now, rep.add)


def graph_links_step(store: Store, con, now: datetime, models, providers, rep: TickReport) -> None:
    """Suggest driver links for the topics' stocks: from prices (code), and from filings (keyword pool)."""
    from research_agent.engine.budget import UsageBudget
    from research_agent.engine.llm import LLM
    from research_agent.graph import pool, screen

    screen.step(store, con, now, rep.add)
    if models is None or llm_holds(models):
        return
    gs = store.get_settings()
    pool.step(store, con, now, lambda tid: LLM(UsageBudget(store, tid, gs, limit_usd=pool.JOB_LIMIT_USD), models=models,
                                               **({"providers": providers} if providers else {})), rep.add)


def llm_holds(models: dict) -> list[str]:
    """Why drops can't run now: a model provider they need is switched off or over quota."""
    provs = sorted({models[r].provider for r in DROP_ROLES if r in models})
    return [f"{apis.label(p)} is {why}" for p in provs
            if (why := apis.blocked(p)) and not apis.fallback_spec(p)]   # a fallback keeps drops going


def save_tick(store: Store, at: datetime, rep: TickReport) -> None:
    """The last tick's step results, for the health page."""
    from sqlalchemy import delete, insert

    val = {"at": at.isoformat(), "finished": utcnow().isoformat(), "steps": rep.steps,
           "errors": rep.errors[-20:], "lines": rep.lines[-40:]}
    try:
        with store.eng.begin() as c:
            c.execute(delete(S.settings).where(S.settings.c.key == "health:last_tick"))
            c.execute(insert(S.settings).values(key="health:last_tick", value=val, updated_at=utcnow()))
    except Exception:  # noqa: BLE001 - never fail a tick over its own report
        log.exception("could not save the tick report")


def last_tick(store: Store) -> dict | None:
    from sqlalchemy import select

    with store.eng.connect() as c:
        return c.execute(select(S.settings.c.value).where(S.settings.c.key == "health:last_tick")).scalar()


def failing_services(store: Store, now_utc: datetime) -> list[dict]:
    """Services that failed SERVICE_ALERT_AFTER+ times in a row recently and weren't alerted on lately."""
    out = []
    for svc, r in apis.services(store.eng).items():
        if (r["consecutive_errors"] or 0) < SERVICE_ALERT_AFTER or not r["enabled"]:
            continue
        if not r["last_error_at"] or now_utc - r["last_error_at"] > timedelta(hours=2):
            continue
        a = r["alerted_at"]
        if a and now_utc - a < SERVICE_ALERT_EVERY and not (r["last_ok_at"] and r["last_ok_at"] > a):
            continue
        out.append({"service": svc, **r})
    return out


def service_alerts(store: Store, now_utc: datetime, mcfg, tr, rep: TickReport) -> None:
    from research_agent.mail import messages as M

    for r in failing_services(store, now_utc):
        msg = (f"{apis.label(r['service'])} has failed {r['consecutive_errors']} times in a row. "
               f"Latest error: {r['last_error']}")
        store.log(None, "scheduler", "service_alert", msg[:2000])
        rep.add(f"alert: {msg}")
        apis.configure(store.eng, r["service"], alerted_at=now_utc)
        if mcfg and r["service"] != "mail_send":
            tr.send(M.build(mcfg, to=mcfg.admin, subject=M.admin_subject(f"{apis.label(r['service'])} keeps failing"),
                            text=msg + "\n\nDetails and logs are on the dashboard's Health page "
                                       "(Health > APIs). You can switch the service off there."))


def _poll_mail(store: Store, mcfg, tr, models: dict, providers, rep: TickReport, con=None) -> None:
    from research_agent.engine.budget import UsageBudget
    from research_agent.engine.llm import LLM
    from research_agent.mail.service import poll

    if apis.blocked("mail_read"):
        return
    gs = store.get_settings()
    res = poll(store, tr, mcfg, lambda tid: LLM(UsageBudget(store, tid, gs), models=models,
                                                  **({"providers": providers} if providers else {})),
               question_look_up(store, con, models, providers) if con is not None else None)
    if res.handled:
        rep.add(f"mail: {len(res.handled)} message(s) handled")


def question_look_up(store: Store, con, models: dict, providers=None):
    """topic id -> a lookup with its own spend limit, for one stakeholder question."""
    from research_agent.engine.budget import UsageBudget
    from research_agent.engine.llm import LLM
    from research_agent.mail import answerer

    def for_topic(tid: int):
        def look_up(topic, question):
            llm = LLM(UsageBudget(store, tid, store.get_settings(), limit_usd=answerer.LIMIT_USD), models=models,
                      **({"providers": providers} if providers else {}))
            return answerer.look_up(llm, con, store, topic, question)
        return look_up
    return for_topic


def _follow_up(store: Store, mcfg, tr, models: dict, providers, rep: TickReport, con) -> None:
    from research_agent.mail.service import follow_up

    if apis.blocked("mail_send") or llm_holds(models):
        return
    follow_up(store, tr, mcfg, question_look_up(store, con, models, providers), say=rep.add)


def data_step(store: Store, market_db: Path, now: datetime, models, providers, mcfg, tr, rep: TickReport, *,
              load_data: bool = True, scout_fn=None) -> None:
    """Milestone 5: run due feeds (repairing broken ones), judge new data requests, and let the
    data agent work on up to two. What needs the admin goes out in one email."""
    from research_agent.dataagent import service as DS
    from research_agent.engine.budget import UsageBudget
    from research_agent.engine.llm import LLM

    notes = DS.Notes()
    make_llm = None
    if models is not None:
        gs = store.get_settings()

        def make_llm(tid):
            return LLM(UsageBudget(store, tid, gs, limit_usd=DS.JOB_LIMIT_USD), models=models,
                       **({"providers": providers} if providers else {}))
    if load_data:
        DS.run_due_feeds(store, market_db, now, make_llm, notes, scout_fn=scout_fn)
    if make_llm is not None:
        from research_agent.webaccess.repeats import request_feeds

        for line in request_feeds(store, now, DS._known_hosts(store)):
            notes.add(line)
        DS.classify_open(store, make_llm, notes)
        DS.process_requests(store, market_db, make_llm, notes, scout_fn=scout_fn)
        DS.arbitrate(store, market_db, make_llm, notes)
    for line in notes.lines:
        rep.add(line)
    if notes.approvals and mcfg is not None:
        from research_agent.mail.service import send_feed_approval

        for fid in notes.approvals:
            send_feed_approval(store, tr, mcfg, fid)
            rep.add(f"approval request emailed for feed {fid}")
    if notes.admin and mcfg is not None:
        from research_agent.mail import messages as M

        tr.send(M.build(mcfg, to=mcfg.admin, subject=M.admin_subject("Data updates"),
                        text="\n\n".join(notes.admin) + "\n\nDetails are on the dashboard's Data page."))
