"""Glue for the scheduler: data requests in, feeds out, admin told (act and report / ask first).

Approval rules (design doc):
  act and report   free feeds from official sources, free APIs and RSS; one-off fetches of
                   adjacent data with a stated link
  ask first        paid or scraped sources, anything needing an API key
Out-of-scope requests are rejected and logged; a high out-of-scope share is reported."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd

from research_agent.dataagent import feedback as FB
from research_agent.dataagent import pipeline, scope
from research_agent.dataagent import spec as S
from research_agent.dataagent.agent import DataAgent, _hosts, repair_prompt, request_prompt
from research_agent.engine.budget import BudgetStop
from research_agent.engine.llm import LLMError
from research_agent.graph import agents as KG
from research_agent.health import apis
from research_agent.state import schema as SS
from research_agent.state.store import StateError, Store, utcnow

log = logging.getLogger(__name__)

MAX_REQUESTS_PER_TICK = 2
MAX_REPAIRS_PER_DAY = 3
MAX_ATTEMPTS = 2
OOS_WINDOW = 20
OOS_ALERT_SHARE = 0.3
RUN_SPACING = timedelta(hours=2)
DUE = {"daily": timedelta(hours=20), "weekly": timedelta(days=7), "monthly": timedelta(days=28)}
JOB_LIMIT_USD = 1.50       # per data-agent job (request or repair), on top of the daily cap


@dataclass
class Notes:
    """What happened, for the tick report and the admin email."""
    lines: list[str] = field(default_factory=list)
    admin: list[str] = field(default_factory=list)
    approvals: list[int] = field(default_factory=list)     # feeds that need the admin's yes (own email)

    def add(self, line: str, tell_admin: bool = False) -> None:
        log.info("%s", line)
        self.lines.append(line)
        if tell_admin:
            self.admin.append(line)


# ---- requests from workers ----------------------------------------------------------------
def submit_request(store: Store, topic: dict, drop_id: int | None, hypothesis_ids: set[str], hypothesis_id: str,
                   need: str, link: str) -> tuple[str, int | None]:
    """Called from the worker's request_data tool. Returns (text for the worker, request id)."""
    why = scope.code_check(topic, hypothesis_ids, hypothesis_id, need, link)
    if why:
        rid = store.add_data_request(topic_id=topic["topic_id"], drop_id=drop_id, hypothesis_id=hypothesis_id,
                                     need=need, link=link, status="rejected", detail=f"code: {why}")
        return f"request rejected: {why}", rid
    dup = [r for r in store.data_requests(topic_id=topic["topic_id"],
                                          status=("open", "working", "awaiting_admin"))
           if r["need"].strip().lower() == need.strip().lower()]
    if dup:
        return f"already requested as R{dup[0]['request_id']}; continue with the data you have", dup[0]["request_id"]
    rid = store.add_data_request(topic_id=topic["topic_id"], drop_id=drop_id, hypothesis_id=hypothesis_id,
                                 need=need, link=link, status="open")
    return (f"logged as data request R{rid}. The data agent works on it after this drop; continue with the "
            "data you have and say in your finding what the missing data would settle."), rid


def classify_open(store: Store, make_llm: Callable[[int | None], object], notes: Notes) -> None:
    for r in reversed(store.data_requests(status="open")):          # oldest first
        if r["scope"] is not None or r["topic_id"] is None:
            continue
        topic = store.get_topic(r["topic_id"])
        try:
            v = scope.classify(make_llm(r["topic_id"]), topic, r["need"], r["link"], r["hypothesis_id"] or "")
        except (BudgetStop, LLMError) as e:
            notes.add(f"R{r['request_id']}: scope check waits ({e})")
            continue
        detail = json.dumps(v)
        if v.get("disagree"):
            store.update_data_request(r["request_id"], scope=v["scope"], status="awaiting_admin", detail=detail)
            notes.add(f"R{r['request_id']} ({topic['title']}): models disagree on scope; waiting for you in the "
                      f"dashboard: {r['need'][:120]}", tell_admin=True)
        elif v["scope"] == "out_of_scope":
            store.update_data_request(r["request_id"], scope="out_of_scope", status="rejected", detail=detail)
            store.log(r["topic_id"], "data agent", "data_request_rejected", f"R{r['request_id']}: {v['reason'][:300]}")
            notes.add(f"R{r['request_id']}: out of scope, rejected")
        else:
            store.update_data_request(r["request_id"], scope=v["scope"], detail=detail)
            notes.add(f"R{r['request_id']}: {v['scope']}")
    oos_check(store, notes)


def oos_check(store: Store, notes: Notes) -> None:
    recent = [r for r in store.data_requests()[:OOS_WINDOW] if r["scope"] is not None]
    if len(recent) < 10:
        return
    share = sum(r["scope"] == "out_of_scope" for r in recent) / len(recent)
    if share >= OOS_ALERT_SHARE:
        key = f"oos {date.today():%Y-%m-%d}"
        if store.last_log("data_alert", key) is None:
            store.log(None, "data agent", "data_alert", f"{key}: {share:.0%}")
            notes.add(f"{share:.0%} of the last {len(recent)} data requests were out of scope: a topic brief may "
                      "be too narrow, or the planner is drifting.", tell_admin=True)


# ---- the data agent on requests -----------------------------------------------------------
def _symbols(store: Store, exchange: str = "") -> list[str]:
    out = set()
    for t in store.list_topics():
        if t["status"] == SS.ACTIVE:
            out |= {s["symbol"] for s in t["stocks"] if s["security_id"] and (not exchange or s["exchange"] == exchange)}
    return sorted(out)


def _known_hosts(store: Store) -> dict[str, str]:
    out = {}
    for f in store.feeds(status=("active", "broken", "one_off")):
        sp = S.FeedSpec.model_validate(f["spec"])
        out[sp.host.removeprefix("www.")] = sp.source.kind
    return out


def process_requests(store: Store, market_db: Path, make_llm: Callable[[int | None], object], notes: Notes,
                     *, scout_fn=None, max_n: int = MAX_REQUESTS_PER_TICK) -> None:
    from research_agent import db

    todo = [r for r in reversed(store.data_requests(status="open")) if r["scope"] in ("in_scope", "adjacent")]
    for r in todo[:max_n]:
        rid = r["request_id"]
        topic = store.get_topic(r["topic_id"]) if r["topic_id"] else None
        store.update_data_request(rid, status="working", attempts=r["attempts"] + 1)
        fb = FB.history(store, rid)
        feed = store.feed(r["feed_id"]) if r["feed_id"] else None
        con = db.connect_readonly(market_db)
        try:
            agent = DataAgent(make_llm(r["topic_id"]), con, symbols=_symbols(store), allowed=_known_hosts(store),
                              scout_fn=scout_fn, store=store)
            gaps = KG.topic_slice(store, topic).get("indicators_without_data") if topic else None
            res = agent.run(request_prompt(r, topic, fb, feed, gaps))
        except BudgetStop as e:
            store.update_data_request(rid, status="open", detail=f"waiting: {e}")
            notes.add(f"R{rid}: waits ({e})")
            continue
        finally:
            con.close()
        findings = json.dumps([f.get("summary") for f in res.findings])[:1500]
        if any(x["outcome"] == "pending" for x in fb):
            FB.record_reply(store, rid, res.decision, res.note)
            if res.decision == "already_have":
                notes.add(f"R{rid}: the data agent stands by {res.dataset}: {res.note[:200]}")
        if res.decision == "already_have":
            store.update_data_request(rid, status="done", detail=f"already in {res.dataset}: "
                                      + (f"STAND-IN: {res.stand_in} | " if res.stand_in else "") + res.note)
            notes.add(f"R{rid}: already have it in {res.dataset}")
        elif res.decision == "feed":
            _accept(store, market_db, r, topic, res.spec, res.note, notes, make_llm(r["topic_id"]))
        elif res.decision == "graph":
            pass                                         # the facts below are the answer
        elif res.decision == "not_feasible":
            store.update_data_request(rid, status="not_feasible", detail=f"{res.note} | scout: {findings}")
            notes.add(f"R{rid} ({r['need'][:80]}): not feasible: {res.note}", tell_admin=True)
        else:
            final = r["attempts"] + 1 >= MAX_ATTEMPTS
            store.update_data_request(rid, status="failed" if final else "open",
                                      detail=f"{res.note or res.stopped} | scout: {findings}")
            notes.add(f"R{rid}: data agent didn't finish ({res.note or res.stopped})"
                      + ("; giving up" if final else "; will retry"), tell_admin=final)
        if res.facts:
            _record_facts(store, market_db, r, res, agent.hosts(), notes)


def _record_facts(store: Store, market_db: Path, req: dict, res, hosts: set[str], notes: Notes) -> None:
    """Write the graph facts the data agent queued. They are the whole answer when it decided "graph"."""
    from research_agent import db

    rid = req["request_id"]
    con = db.connect_readonly(market_db)
    try:
        ok, bad = KG.apply_facts(store, con, res.facts, hosts, req["topic_id"])
    finally:
        con.close()
    if res.decision == "graph":
        store.update_data_request(rid, status="done" if ok else "failed", detail=(
            "in the knowledge graph (graph_lookup): " + "; ".join(ok) if ok else "; ".join(bad))[:1500])
    if ok:
        notes.add(f"R{rid}: knowledge graph: " + "; ".join(ok[:5]) + (f" and {len(ok) - 5} more" if len(ok) > 5 else ""))
    if bad:
        notes.add(f"R{rid}: knowledge graph refused: " + "; ".join(bad[:3]))


def r_topic(req: dict) -> int | None:
    return req.get("topic_id")


def key_missing(spec_dict: dict) -> str | None:
    """The env var a feed's key should be in, if it isn't set yet."""
    import os

    name = spec_dict.get("api_key_env") or ""
    return name if name and not os.environ.get(name) else None


def _reader(store: Store, spec: S.FeedSpec, llm, con=None):
    """What copies figures or facts out of a feed's pages. None when the feed needs no model, or there is none."""
    if spec.format not in S.READ_BY_MODEL or llm is None:
        return None
    import hashlib

    from research_agent.dataagent import extract as X

    def read(raw: bytes, want: str):
        seen = f"{spec.name} {hashlib.sha256(raw + want.encode()).hexdigest()[:24]}"
        if con is not None and store.last_log("document_read", seen) is not None and \
                pipeline.last_load(con, spec) is not None:
            if spec.format == "document":
                raise Unchanged("the document hasn't changed")
            return pd.DataFrame(columns=[c.name for c in spec.columns], dtype=str), {"refused": []}
        labels = pipeline.labels(con, spec) if con is not None else []
        try:
            out = X.read(llm, spec.format, raw, want, labels=labels)
        except LLMError as e:                            # the model's trouble, not the feed's
            raise S.NeedsModel(str(e)) from None
        read.seen.append(seen)
        return out
    read.seen = []
    return read


class Unchanged(RuntimeError):
    pass


def _accept(store: Store, market_db: Path, req: dict, topic: dict | None, spec: S.FeedSpec, note: str,
            notes: Notes, llm=None) -> None:
    from research_agent import db

    rid = req["request_id"]
    auto = spec.auto_approve and (topic is None or topic["config"].get("auto_free_feeds", True))
    if req["scope"] == "adjacent" and auto:
        # adjacent data: a one-off fetch, labelled unvalidated; a permanent feed needs approval
        try:
            df, stats = S.run(spec, symbols=_symbols(store, spec.exchange), reader=_reader(store, spec, llm))
        except S.NeedsModel as e:
            store.update_data_request(rid, status="open", detail=f"waiting: {e}")
            notes.add(f"R{rid}: waits ({e})")
            return
        con = db.connect(market_db)
        try:
            df = pipeline.map_symbols(con, spec, df)
            out = pipeline.scratch(con, spec, df)
        finally:
            con.close()
        fid = store.save_feed(spec.name, spec.model_dump(), "one_off", request_id=rid)
        store.update_data_request(rid, status="one_off", feed_id=fid,
                                  detail=f"{out['rows']} rows in {out['table']} (unvalidated): {note}")
        notes.add(f"R{rid}: one-off fetch of {spec.title} into {out['table']} ({out['rows']} rows, unvalidated; "
                  f"a daily feed needs your approval)", tell_admin=True)
        return
    if not auto:
        fid = store.save_feed(spec.name, spec.model_dump(), "awaiting_approval", request_id=rid)
        store.update_data_request(rid, status="awaiting_admin", feed_id=fid, detail=note)
        store.log(r_topic(req), "data agent", "feed_note", f"{spec.name}: {note[:900]}")
        notes.add(f"R{rid}: new {spec.source.kind} source {spec.source.name} for {spec.title} waits for your "
                  "approval")
        notes.approvals.append(fid)
        return
    fid = store.save_feed(spec.name, spec.model_dump(), "active", request_id=rid)
    ok, msg = run_feed(store, market_db, store.feed(fid), llm)
    store.update_data_request(rid, status="done" if ok else "failed", feed_id=fid, detail=f"{msg} | {note}")
    notes.add(f"R{rid}: new feed {spec.name} ({spec.source.name}, {spec.source.kind}): {msg}", tell_admin=True)


# ---- feeds ------------------------------------------------------------------------------------
def run_feed(store: Store, market_db: Path, feed: dict, llm=None) -> tuple[bool, str]:
    """Fetch, validate, promote. Records the outcome on the feed. Returns (ok, message).
    Only a document or pages feed uses `llm`; without one it is left for the next tick."""
    from research_agent import db

    spec = S.FeedSpec.model_validate(feed["spec"])
    con = db.connect(market_db)
    try:
        start = None
        if spec.mode == "daily":
            last = pipeline.last_date(con, spec)
            start = (last + timedelta(days=1)) if last else date.today() - timedelta(days=7)
        reader = _reader(store, spec, llm, con)
        df, stats = S.run(spec, start=start, end=date.today(), symbols=_symbols(store, spec.exchange), reader=reader)
        if spec.mode == "daily" and stats["fetched"] == 0 and not stats["errors"]:
            store.update_feed(feed["feed_id"], last_run=utcnow())
            return True, "no new files yet"
        df = pipeline.map_symbols(con, spec, df)
        nothing_new = (spec.format == "pages" and df.empty and stats["fetched"] and reader is not None
                       and pipeline.last_load(con, spec) is not None)
        if not nothing_new:
            issues, warns = pipeline.validate(spec, df, stats)
            if issues:
                raise ValueError("; ".join(issues))
            out = pipeline.promote(con, spec, df)
        for seen in reader.seen if reader is not None else []:
            store.log(None, "scheduler", "document_read", seen)
        if nothing_new:
            raise Unchanged("nothing new on the pages")
    except Unchanged as e:
        store.update_feed(feed["feed_id"], last_run=utcnow(), last_ok=utcnow(), last_error=None, status="active")
        return True, str(e)
    except S.NeedsModel as e:
        return True, f"not read yet ({e}); it is read on a later tick"
    except (ValueError, KeyError, S.fetch.FetchError) as e:
        msg = f"{e.__class__.__name__}: {e}"[:1500]
        store.update_feed(feed["feed_id"], last_run=utcnow(), last_error=msg, status="broken")
        store.log(None, "scheduler", "feed_broken", f"{feed['name']}: {msg[:300]}")
        return False, msg
    finally:
        con.close()
    store.update_feed(feed["feed_id"], last_run=utcnow(), last_ok=utcnow(), last_error=None, status="active")
    msg = f"{out['rows']} rows, {out['new_or_changed']} new or changed" + (f" ({'; '.join(warns)})" if warns else "")
    store.log(None, "scheduler", "feed_run", f"{feed['name']}: {msg}"[:500])
    return True, msg


def due_feeds(store: Store, now: datetime) -> list[dict]:
    out = []
    for f in store.feeds(status=("active", "broken")):
        if f["last_run"] and now - f["last_run"] < RUN_SPACING:
            continue
        freq = f["spec"].get("frequency", "daily")
        if f["status"] == "active" and f["last_ok"] and now - f["last_ok"] < DUE[freq]:
            continue
        out.append(f)
    return out


def run_due_feeds(store: Store, market_db: Path, now: datetime, make_llm: Callable[[int | None], object] | None,
                  notes: Notes, *, scout_fn=None) -> None:
    for f in due_feeds(store, now):
        missing = key_missing(f["spec"])
        if missing:
            key = f"{f['name']} {date.today():%Y-%m-%d}"
            if store.last_log("feed_waiting_key", key) is None:
                store.log(None, "scheduler", "feed_waiting_key", f"{key}: {missing} not set")
                notes.add(f"feed {f['name']} is approved but waits for its key: add {missing}=... to .env",
                          tell_admin=True)
            continue
        why = apis.blocked(apis.FEED_PREFIX + f["name"])
        if why:
            notes.add(f"feed {f['name']} skipped: {why} on the health page")
            continue
        try:
            ok, msg = run_feed(store, market_db, f,
                               make_llm(None) if make_llm and f["spec"].get("format") in S.READ_BY_MODEL else None)
        except (apis.ServiceDisabled, BudgetStop) as e:
            notes.add(f"feed {f['name']} stopped: {e}")
            continue
        if ok:
            notes.add(f"feed {f['name']}: {msg}")
            continue
        notes.add(f"feed {f['name']} failed: {msg[:200]}")
        if make_llm is not None:
            repair(store, market_db, store.feed(f["feed_id"]), make_llm, notes, scout_fn=scout_fn)


def repair(store: Store, market_db: Path, feed: dict, make_llm, notes: Notes, *, scout_fn=None) -> bool:
    from research_agent import db

    today = date.today().isoformat()
    n = feed["repairs_today"] if feed["repairs_day"] == today else 0
    if n >= MAX_REPAIRS_PER_DAY:
        return False
    store.update_feed(feed["feed_id"], repairs_today=n + 1, repairs_day=today)
    con = db.connect_readonly(market_db)
    try:
        agent = DataAgent(make_llm(None), con, symbols=_symbols(store), allowed=_known_hosts(store),
                          scout_fn=scout_fn)
        res = agent.run(repair_prompt(feed, feed["last_error"] or ""))
    except BudgetStop as e:
        notes.add(f"feed {feed['name']}: repair waits ({e})")
        return False
    finally:
        con.close()
    if res.decision == "feed" and res.spec is not None:
        old = S.FeedSpec.model_validate(feed["spec"])
        spec = res.spec.model_copy(update={"name": old.name})
        if spec.source.kind != old.source.kind and not spec.auto_approve:
            store.save_feed(old.name, spec.model_dump(), "awaiting_approval")
            notes.add(f"feed {old.name}: the fix moves it to a {spec.source.kind} source; waits for your approval",
                      tell_admin=True)
            return False
        store.save_feed(old.name, spec.model_dump(), "active", actor="data agent (repair)")
        ok, msg = run_feed(store, market_db, store.feed(old.name), make_llm(None))
        notes.add(f"feed {old.name}: repaired ({res.note[:150]}); {msg}", tell_admin=True)
        return ok
    if n + 1 >= MAX_REPAIRS_PER_DAY or res.decision == "not_feasible":
        notes.add(f"feed {feed['name']} is broken and the data agent couldn't fix it: "
                  f"{(res.note or res.stopped)[:300]}", tell_admin=True)
    return False


# ---- admin decisions (dashboard) ------------------------------------------------------------------
def approve_feed(store: Store, market_db: Path, feed_id: int) -> str:
    f = store.feed(feed_id)
    store.set_feed_status(feed_id, "active")
    ok, msg = run_feed(store, market_db, store.feed(feed_id))
    if f["request_id"]:
        store.update_data_request(f["request_id"], status="done" if ok else "failed", detail=msg)
    return msg


def approve_feed_later(store: Store, feed_id: int, actor: str = "admin") -> None:
    """Dashboard approval: the feed turns active and loads on the next scheduler tick."""
    f = store.feed(feed_id)
    if f["status"] not in ("awaiting_approval", "disabled"):
        raise StateError(f"feed {f['name']} is {f['status']}, not waiting for approval")
    store.set_feed_status(feed_id, "active", actor=actor)
    missing = key_missing(f["spec"])
    if f["request_id"]:
        store.update_data_request(f["request_id"], status="done", detail="feed approved; " + (
            f"loads once {missing} is in .env" if missing else "loads on the next tick"))


def reject_feed(store: Store, feed_id: int, actor: str = "admin") -> None:
    f = store.feed(feed_id)
    if f["status"] == "disabled":
        raise StateError(f"feed {f['name']} is already off")
    store.set_feed_status(feed_id, "disabled", actor=actor)
    if f["request_id"]:
        store.update_data_request(f["request_id"], status="rejected", detail="source not approved by the admin")


def decide_scope(store: Store, request_id: int, accept: bool) -> None:
    r = store.data_request(request_id)
    store.update_data_request(request_id, status="open" if accept else "rejected",
                              scope=(r["scope"] if r["scope"] != "out_of_scope" else "in_scope") if accept
                              else "out_of_scope")
    store.log(r["topic_id"], "admin", "data_request_" + ("accept" if accept else "reject"), f"R{request_id}")


# ---- arbitration ------------------------------------------------------------------------------
def arbitrate(store: Store, market_db: Path, make_llm: Callable[[int | None], object], notes: Notes) -> None:
    from research_agent import db

    for r in store.data_requests(status="arbitration"):
        rid = r["request_id"]
        rows = store.feedback(rid)
        row = next(x for x in reversed(rows) if x["outcome"] == "arbitration")
        feed = store.feed(r["feed_id"]) if r["feed_id"] else None
        con = db.connect_readonly(market_db)
        try:
            delivered = FB.delivered_summary(con, feed) if feed else {}
        finally:
            con.close()
        try:
            v = FB.judge(make_llm(r["topic_id"]), r, FB.history(store, rid), delivered)
        except (BudgetStop, LLMError) as e:
            notes.add(f"R{rid}: arbitration waits ({e})")
            continue
        _settle(store, r, row, v, notes, actor="judge")


def _settle(store: Store, req: dict, row: dict, v: dict, notes: Notes, actor: str) -> None:
    rid = req["request_id"]
    link = ""
    if v["verdict"] == "accept_data":
        lim = v.get("limitation") or "state what the data doesn't cover"
        store.update_feedback(row["feedback_id"], outcome="accepted", agent_reply=f"{v['reason']} Limitation: {lim}")
        store.update_data_request(rid, status="done", detail=f"arbitrated ({actor}): use the data as is; "
                                                             f"limitation: {lim}")
        notes.add(f"R{rid} ({req['need'][:80]}): {actor} accepted the data as is. {v['reason']}", tell_admin=True)
    elif v["verdict"] == "not_feasible":
        store.update_feedback(row["feedback_id"], outcome="not_feasible", agent_reply=v["reason"])
        store.update_data_request(rid, status="not_feasible", detail=f"arbitrated ({actor}): {v['reason']}")
        notes.add(f"R{rid} ({req['need'][:80]}): {actor} ended it as not feasible. {v['reason']}", tell_admin=True)
    else:
        try:
            from research_agent.mail.service import dashboard_url
            link = f" Decide on the Data page: {dashboard_url('/data')}"
        except Exception:  # noqa: BLE001
            link = ""
        store.update_feedback(row["feedback_id"], outcome="admin", agent_reply=v["reason"])
        store.update_data_request(rid, status="awaiting_admin", detail=f"arbiter unsure: {v['reason']}")
        notes.add(f"R{rid} ({req['need'][:80]}): research and the data agent still disagree after "
                  f"{row['round'] - 1} rounds and the arbiter can't tell ({v['reason']}). Accept the data as is, "
                  f"or end the request?{link}", tell_admin=True)
    store.log(req["topic_id"], actor, "data_arbitration", f"R{rid}: {v['verdict']}: {v['reason'][:300]}")


def decide_arbitration(store: Store, request_id: int, accept: bool) -> None:
    """The admin settles a dispute the judge couldn't."""
    req = store.data_request(request_id)
    row = next((x for x in reversed(store.feedback(request_id)) if x["outcome"] == "admin"), None)
    if row is None:
        raise StateError(f"R{request_id} isn't waiting for an arbitration decision")
    v = {"verdict": "accept_data" if accept else "not_feasible", "confidence": 1.0,
         "reason": "decided by the admin", "limitation": "the admin accepted it as is; state what it doesn't cover"}
    _settle(store, req, row, v, Notes(), actor="admin")


def data_notes(store: Store, topic_id: int, since: datetime | None) -> list[str]:
    """For the drop: datasets new since the last drop, and one-off (unvalidated) fetches."""
    out = []
    for r in store.data_requests(topic_id=topic_id):
        if since and r["updated_at"] < since:
            continue
        if (r["detail"] or "").startswith("arbitrated"):
            out.append(f"R{r['request_id']} ({r['need'][:80]}): {r['detail'][:250]}")
        elif r["status"] == "one_off":
            out.append(f"R{r['request_id']}: {r['detail'][:200]} — unvalidated, used with care")
        elif r["status"] == "done" and (r["detail"] or "").startswith("in the knowledge graph"):
            out.append(f"R{r['request_id']}: {r['detail'][:400]}")
        elif r["status"] == "done" and r["feed_id"]:
            f = store.feed(r["feed_id"])
            out.append(f"R{r['request_id']}: new dataset ds_{f['name']} ({f['spec'].get('title', '')})")
    return out


__all__ = ["arbitrate", "decide_arbitration", "Notes", "submit_request", "classify_open", "process_requests", "run_due_feeds", "run_feed",
           "approve_feed", "decide_scope", "data_notes", "repair", "_hosts"]
