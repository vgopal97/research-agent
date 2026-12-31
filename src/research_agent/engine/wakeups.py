"""Wake-ups: what makes a topic run its next research round, besides events and questions.

The lead books a wake-up as a rule ("2 trading sessions after HDFCBANK's results, after that
evening's data load"), never as a date it worked out. Code checks the rule against the limits,
then resolves it on every tick:
  - results:  the results date comes from the database (US: 8-K item 2.02 filings; any market: a
              feed with a results / board-meeting date column). Unknown dates wait, and on NSE a
              data request asks the data agent for a results calendar. If the date moves, the
              wake-up moves with it.
  - sessions: N trading sessions after the latest data at booking time.
  - time:     a fixed time in IST.
Session offsets count days that actually appear in the price data, so weekends and market
holidays are skipped without a holiday list, and the wake-up fires once that session's data is
loaded. due_at is code's estimate until then (weekdays only), shown on the dashboard.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from research_agent.markets import MARKETS
from research_agent.state.store import Store

log = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")
MIN_AHEAD = timedelta(hours=1)
MAX_AHEAD = timedelta(days=30)
MAX_SESSIONS = 21                   # ~30 calendar days
MAX_RESULTS_OFFSET = 10
ANCHORS = ("results", "sessions", "time")
RESULTS_COL = re.compile(r"result|board_meet|earning")


def _data_ready_utc(exchange: str, d: date) -> datetime:
    from research_agent.scheduler import ET, NSE_DATA_READY, US_DATA_READY

    tz, t = (IST, NSE_DATA_READY) if exchange == "NSE" else (ET, US_DATA_READY)
    return datetime.combine(d, t, tzinfo=tz).astimezone(UTC).replace(tzinfo=None)


def _add_weekdays(d: date, n: int) -> date:
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def _latest_session(con, exchange: str) -> date | None:
    r = con.execute("SELECT max(trade_date) FROM prices_daily WHERE exchange = ?", [exchange]).fetchall()
    return r[0][0] if r and r[0][0] else None


def _sessions_after(con, exchange: str, after: date, inclusive: bool = False) -> list[date]:
    op = ">=" if inclusive else ">"
    rows = con.execute(f"SELECT DISTINCT trade_date FROM prices_daily WHERE exchange = ? AND trade_date {op} ? "
                       "ORDER BY trade_date LIMIT ?", [exchange, after, MAX_SESSIONS + 1]).fetchall()
    return [r[0] for r in rows]


def _parse_ist(s: str) -> datetime | None:
    try:
        local = datetime.strptime(s.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    except (ValueError, AttributeError):
        return None
    return local.astimezone(UTC).replace(tzinfo=None)


# ---- booking (the lead's schedule_wakeup calls) ---------------------------------------------
def book(store: Store, topic: dict, drop_id: int | None, items: list[dict], con, now: datetime) -> list[str]:
    """Check each requested wake-up against the limits and save the valid ones. Returns one line
    per item (booked or why not), for the audit log and the drop's admin notes."""
    tid, cfg = topic["topic_id"], topic["config"]
    stocks = {s["symbol"].upper(): s for s in topic["stocks"]}
    open_timers = [w for w in store.wakeups(tid, status=("waiting", "due")) if w["kind"] == "timer"]
    out = []
    for it in items:
        anchor, reason = it.get("anchor"), (it.get("reason") or "").strip()
        sym = (it.get("symbol") or "").strip().upper()
        try:
            n = int(it.get("offset_sessions") or 0)
        except (TypeError, ValueError):
            n = -1
        if len(open_timers) >= cfg["max_wakeups"]:
            out.append(f"not booked ({reason[:60]}): already {len(open_timers)} wake-up(s) waiting, the limit")
            continue
        if anchor not in ANCHORS or len(reason) < 10:
            out.append(f"not booked: needs an anchor ({', '.join(ANCHORS)}) and a reason")
            continue
        spec: dict = {"anchor": anchor, "booked_on": str(now.date())}
        if anchor == "time":
            at = _parse_ist(it.get("at_ist") or "")
            if at is None or not (MIN_AHEAD <= at - now <= MAX_AHEAD):
                out.append(f"not booked ({reason[:60]}): at_ist must be 'YYYY-MM-DD HH:MM' IST, 1 hour to 30 days ahead")
                continue
            spec["at_ist"] = it["at_ist"].strip()
        else:
            exch = (it.get("exchange") or "").strip().upper()
            if anchor == "results":
                if sym not in stocks:
                    out.append(f"not booked ({reason[:60]}): {sym or 'symbol'} is not one of the topic's stocks")
                    continue
                exch = stocks[sym]["exchange"]
                if not 0 <= n <= MAX_RESULTS_OFFSET:
                    out.append(f"not booked ({reason[:60]}): offset_sessions must be 0-{MAX_RESULTS_OFFSET} after results")
                    continue
                spec.update(symbol=sym, exchange=exch, security_id=stocks[sym]["security_id"])
            else:
                known = topic["markets"] or list(MARKETS)
                exch = exch if exch in known else known[0]
                if not 1 <= n <= MAX_SESSIONS:
                    out.append(f"not booked ({reason[:60]}): offset_sessions must be 1-{MAX_SESSIONS}")
                    continue
                last = _latest_session(con, exch) if con is not None else None
                spec.update(exchange=exch, from_date=str(last or now.date()))
            spec["offset_sessions"] = n
        if it.get("hypothesis_id"):
            spec["hypothesis_id"] = str(it["hypothesis_id"])[:20]
        same = [w for w in open_timers if {k: v for k, v in w["spec"].items() if k != "booked_on"}
                == {k: v for k, v in spec.items() if k != "booked_on"}]
        if same:
            out.append(f"already booked as W{same[0]['wakeup_id']}")
            continue
        wid = store.add_wakeup(tid, kind="timer", reason=reason, spec=spec, drop_id=drop_id,
                               expires_at=now + MAX_AHEAD + timedelta(hours=1))
        w = store.wakeups(tid)[-1]
        if con is not None or anchor == "time":
            refresh(store, con, w, now, topic=topic)
        open_timers.append(store.wakeups(tid)[-1])
        out.append(f"booked W{wid}: {describe(spec)} ({reason[:80]})")
    return out


def describe(spec: dict) -> str:
    a = spec.get("anchor")
    if a == "time":
        return f"at {spec['at_ist']} IST"
    if a == "results":
        n = spec["offset_sessions"]
        return (f"{n} trading session(s) after {spec['symbol']} results" if n else f"on {spec['symbol']} results day")
    if a == "sessions":
        return f"after {spec['offset_sessions']} more {spec['exchange']} session(s) of data (from {spec['from_date']})"
    if a == "data":
        return "when the requested data lands"
    return json.dumps(spec)


# ---- resolution (every tick) ----------------------------------------------------------------
def results_date(store: Store, con, spec: dict) -> date | None:
    """The first results date on or after the booking day, from data already in the database."""
    since = date.fromisoformat(spec["booked_on"])
    sym, exch, sid = spec["symbol"], spec["exchange"], spec.get("security_id")
    found: list[date] = []
    if exch == "US" and sid:
        try:
            rows = con.execute("SELECT min(filing_date) FROM filings WHERE security_id = ? AND form IN ('8-K','8-K/A') "
                               "AND items LIKE '%2.02%' AND filing_date >= ?", [sid, since]).fetchall()
            if rows and rows[0][0]:
                found.append(rows[0][0])
        except Exception:  # noqa: BLE001 - no filings table
            pass
    for f in store.feeds(status=("active",)):
        sp = f["spec"] or {}
        smap = sp.get("symbol_map") or {}
        cols = [c["name"] for c in sp.get("columns", []) if c.get("type") in ("date", "datetime")
                and RESULTS_COL.search(c["name"])]
        if not cols or not smap.get("column"):
            continue
        for col in cols:
            try:
                rows = con.execute(f'SELECT min(CAST("{col}" AS DATE)) FROM "ds_{sp["name"]}" '
                                   f'WHERE upper(CAST("{smap["column"]}" AS VARCHAR)) = ? AND CAST("{col}" AS DATE) >= ?',
                                   [sym, since]).fetchall()
            except Exception:  # noqa: BLE001 - table not loaded yet or odd types
                continue
            if rows and rows[0][0]:
                found.append(rows[0][0] if isinstance(rows[0][0], date) else date.fromisoformat(str(rows[0][0])[:10]))
    return min(found) if found else None


def _ask_for_results_calendar(store: Store, w: dict, topic: dict) -> int | None:
    from research_agent.dataagent.service import submit_request

    sym = w["spec"]["symbol"]
    _, rid = submit_request(
        store, topic, w["created_drop_id"], set(), w["spec"].get("hypothesis_id", ""),
        f"Upcoming and past quarterly financial results dates (board meeting dates) for {sym} on NSE, "
        f"as a feed with a date column named results_date and the NSE symbol",
        f"The research agent re-checks {sym} a set number of sessions after its results, so it needs "
        f"{sym}'s results dates")
    return rid


def refresh(store: Store, con, w: dict, now: datetime, topic: dict | None = None) -> str:
    """Re-resolve one waiting wake-up. Returns its status after the check."""
    spec = w["spec"]
    if now >= w["expires_at"]:
        store.update_wakeup(w["wakeup_id"], status="expired", log=f"expired unresolved: {w['detail'] or ''}"[:300])
        return "expired"
    if w["kind"] == "data":
        req = (store.data_requests_by_id([w["request_id"]]) or [None])[0] if w["request_id"] else None
        st = req["status"] if req else "missing"
        if st in ("done", "one_off"):
            store.update_wakeup(w["wakeup_id"], status="due", due_at=now, detail=f"data request R{w['request_id']} {st}",
                                log=f"data ready (R{w['request_id']} {st})")
            return "due"
        if st in ("rejected", "not_feasible", "failed", "missing"):
            store.update_wakeup(w["wakeup_id"], status="cancelled", detail=f"data request R{w['request_id']} {st}",
                                log=f"data request R{w['request_id']} {st}; hypothesis stays untested")
            return "cancelled"
        _set(store, w, None, f"waiting for data request R{w['request_id']} ({st})")
        return "waiting"
    anchor = spec["anchor"]
    if anchor == "time":
        at = _parse_ist(spec["at_ist"])
        if at is not None and now >= at:
            store.update_wakeup(w["wakeup_id"], status="due", due_at=at, detail="time reached", log="time reached")
            return "due"
        _set(store, w, at, f"at {spec['at_ist']} IST")
        return "waiting"
    exch, n = spec["exchange"], int(spec["offset_sessions"])
    if anchor == "results":
        d0 = results_date(store, con, spec)
        if d0 is None:
            detail = f"waiting for {spec['symbol']} results date"
            if exch == "NSE" and not spec.get("request_id"):
                topic = topic or store.get_topic(w["topic_id"])
                rid = _ask_for_results_calendar(store, w, topic)
                if rid:
                    store.update_wakeup(w["wakeup_id"], spec={**spec, "request_id": rid})
                    detail += f" (asked the data agent: R{rid})"
            _set(store, w, None, detail)
            return "waiting"
        inclusive, need, label = (True, 1, f"{spec['symbol']} results on {d0}") if n == 0 else \
            (False, n, f"{n} session(s) after {spec['symbol']} results on {d0}")
        start = d0
    else:
        start, inclusive, need = date.fromisoformat(spec["from_date"]), False, n
        label = f"{n} {exch} session(s) after {start}"
    have = _sessions_after(con, exch, start, inclusive)
    if len(have) >= need:
        store.update_wakeup(w["wakeup_id"], status="due", due_at=now, detail=f"{label}: data for {have[need - 1]} loaded",
                            log=f"{label}: data loaded")
        return "due"
    est_day = start if (inclusive and need == 1) else _add_weekdays(have[-1] if have else start, need - len(have))
    _set(store, w, _data_ready_utc(exch, est_day), f"{label}; expected after the {est_day} data load")
    return "waiting"


def _set(store: Store, w: dict, due_at: datetime | None, detail: str) -> None:
    if w["due_at"] != due_at or w["detail"] != detail:
        store.update_wakeup(w["wakeup_id"], due_at=due_at, detail=detail)


def refresh_all(store: Store, con, now: datetime) -> list[str]:
    from research_agent.state import schema as S

    lines = []
    topics = {t["topic_id"]: t for t in store.list_topics()}
    for w in store.wakeups(status="waiting"):
        t = topics.get(w["topic_id"])
        if t is None or t["status"] in (S.CLOSED, S.ARCHIVED):
            store.update_wakeup(w["wakeup_id"], status="cancelled", log="topic closed")
            continue
        if con is None and w["kind"] == "timer" and w["spec"]["anchor"] != "time":
            continue
        try:
            st = refresh(store, con, w, now)
        except Exception as e:  # noqa: BLE001 - one bad wake-up mustn't stop the rest
            log.exception("wake-up W%s", w["wakeup_id"])
            lines.append(f"wake-up W{w['wakeup_id']}: error {e.__class__.__name__}: {e}")
            continue
        if st != "waiting":
            lines.append(f"topic {w['topic_id']}: wake-up W{w['wakeup_id']} {st}")
    return lines
