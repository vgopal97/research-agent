"""Topic state store: the only code that writes topic state.

The web dashboard and (later) the research engine and scheduler both go through here.
The engine's contract: call ``can_run(topic_id)`` before every drop step and LLM call, and
stop if it returns False (the admin paused, closed or deleted the topic).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import Engine, create_engine, delete, event, func, insert, select, update

from research_agent.state import schema as S
from research_agent.state.config import GlobalSettings, TopicConfig

DEFAULT_STATE_DB = os.environ.get("RA_STATE_DB", "data/state.sqlite")

# Allowed status changes: action -> (from statuses, to status)
TRANSITIONS = {
    "start": ((S.DRAFT,), S.ACTIVE),
    "pause": ((S.ACTIVE,), S.PAUSED),
    "resume": ((S.PAUSED,), S.ACTIVE),
    "close": ((S.DRAFT, S.ACTIVE, S.PAUSED), S.CLOSED),
    "reopen": ((S.CLOSED,), S.ACTIVE),
    "archive": ((S.DRAFT, S.ACTIVE, S.PAUSED, S.CLOSED), S.ARCHIVED),
    "restore": ((S.ARCHIVED,), S.PAUSED),
}


class StateError(ValueError):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def make_engine(url_or_path: str | Path = DEFAULT_STATE_DB) -> Engine:
    """SQLite file path or a full SQLAlchemy URL (e.g. postgresql+psycopg://...)."""
    s = str(url_or_path)
    if "://" not in s:
        if s != ":memory:":
            Path(s).parent.mkdir(parents=True, exist_ok=True)
        s = f"sqlite:///{s}"
    eng = create_engine(s, future=True)
    if eng.dialect.name == "sqlite":
        @event.listens_for(eng, "connect")
        def _fk_on(dbapi_con, _):
            dbapi_con.execute("PRAGMA foreign_keys = ON")
    S.metadata.create_all(eng)
    return eng


@dataclass
class StockRef:
    exchange: str
    symbol: str
    security_id: int | None = None
    name: str | None = None


class Store:
    def __init__(self, engine: Engine):
        self.eng = engine
        from research_agent.health import apis   # outside-service counters go to this database

        apis.bind(engine)

    # ---- settings ---------------------------------------------------------------------
    def get_settings(self) -> GlobalSettings:
        with self.eng.connect() as c:
            row = c.execute(select(S.settings.c.value).where(S.settings.c.key == "global")).first()
        return GlobalSettings.model_validate(row[0]) if row else GlobalSettings()

    def save_settings(self, gs: GlobalSettings, actor: str = "admin") -> None:
        now = utcnow()
        with self.eng.begin() as c:
            c.execute(delete(S.settings).where(S.settings.c.key == "global"))
            c.execute(insert(S.settings).values(key="global", value=gs.model_dump(), updated_at=now))
            self._log(c, None, actor, "settings", "global settings updated")

    # ---- topics -----------------------------------------------------------------------
    def create_topic(self, *, title: str, question: str, markets: list[str], horizon: str = "",
                     out_of_scope: str = "", stocks: list[StockRef] = (), stakeholders: list[tuple[str, str]] = (),
                     config: TopicConfig | None = None, start: bool = False, actor: str = "admin") -> int:
        title, question = title.strip(), question.strip()
        if not title or not question:
            raise StateError("title and question are required")
        cfg = config or self.get_settings().default_topic
        markets = _check_markets(markets, optional=cfg.any_data)
        for s in stocks:
            if s.exchange not in markets:
                raise StateError(f"{s.symbol} is on {s.exchange}, which is not in this topic's markets")
        now = utcnow()
        with self.eng.begin() as c:
            tid = c.execute(insert(S.topics).values(
                title=title, question=question, markets=markets, horizon=horizon.strip(),
                out_of_scope=out_of_scope.strip(), status=S.ACTIVE if start else S.DRAFT,
                config=cfg.model_dump(), created_at=now, updated_at=now, status_changed_at=now,
            )).inserted_primary_key[0]
            self._set_stocks(c, tid, stocks)
            for name, email in stakeholders:
                self._add_stakeholder(c, tid, name, email, now)
            self._log(c, tid, actor, "create", f"created as {'active' if start else 'draft'}")
        return tid

    def update_topic(self, topic_id: int, *, title: str, question: str, markets: list[str], horizon: str,
                     out_of_scope: str, stocks: list[StockRef], config: TopicConfig, actor: str = "admin") -> None:
        t = self.get_topic(topic_id)
        if t["status"] == S.ARCHIVED:
            raise StateError("restore the topic before editing it")
        markets = _check_markets(markets, optional=config.any_data)
        for s in stocks:
            if s.exchange not in markets:
                raise StateError(f"{s.symbol} is on {s.exchange}, which is not in this topic's markets")
        if not title.strip() or not question.strip():
            raise StateError("title and question are required")
        changed = [k for k, new in (("title", title.strip()), ("question", question.strip()), ("markets", markets),
                                    ("horizon", horizon.strip()), ("out_of_scope", out_of_scope.strip()),
                                    ("config", config.model_dump())) if t[k] != new]
        old_stocks = {(s["exchange"], s["symbol"]) for s in t["stocks"]}
        if old_stocks != {(s.exchange, s.symbol) for s in stocks}:
            changed.append("stocks")
        with self.eng.begin() as c:
            c.execute(update(S.topics).where(S.topics.c.topic_id == topic_id).values(
                title=title.strip(), question=question.strip(), markets=markets, horizon=horizon.strip(),
                out_of_scope=out_of_scope.strip(), config=config.model_dump(), updated_at=utcnow()))
            self._set_stocks(c, topic_id, stocks)
            self._log(c, topic_id, actor, "edit", "changed: " + (", ".join(changed) or "nothing"))

    def transition(self, topic_id: int, action: str, actor: str = "admin", reason: str = "") -> str:
        if action not in TRANSITIONS:
            raise StateError(f"unknown action {action!r}")
        allowed, to = TRANSITIONS[action]
        now = utcnow()
        with self.eng.begin() as c:
            cur = c.execute(select(S.topics.c.status).where(S.topics.c.topic_id == topic_id)).scalar()
            if cur is None:
                raise StateError(f"no topic {topic_id}")
            if cur not in allowed:
                raise StateError(f"can't {action} a {cur} topic")
            vals = dict(status=to, status_changed_at=now, updated_at=now)
            if action == "close":
                vals["closed_reason"] = reason or "closed by admin"
            c.execute(update(S.topics).where(S.topics.c.topic_id == topic_id).values(**vals))
            if to in (S.PAUSED, S.CLOSED, S.ARCHIVED):
                n = c.execute(update(S.drops).where(S.drops.c.topic_id == topic_id,
                                                    S.drops.c.status.in_(("pending", "awaiting_approval", "approved")))
                              .values(status="cancelled", finished_at=now, error=f"topic {to}")).rowcount
                extra = f"; {n} pending drop(s) cancelled" if n else ""
            else:
                extra = ""
            self._log(c, topic_id, actor, action, f"{cur} -> {to}{extra}" + (f" ({reason})" if reason else ""))
        return to

    def purge_topic(self, topic_id: int, confirm_title: str, actor: str = "admin") -> None:
        """Delete a topic and everything under it for good. Only archived topics, and only
        when the admin retypes the title."""
        t = self.get_topic(topic_id)
        if t["status"] != S.ARCHIVED:
            raise StateError("archive the topic before deleting it permanently")
        if confirm_title.strip() != t["title"]:
            raise StateError("the title you typed doesn't match")
        with self.eng.begin() as c:
            for tbl in (S.topic_needs, S.wakeups, S.audit_log, S.backlog, S.findings, S.evidence, S.drops, S.stakeholders, S.topic_stocks):
                c.execute(delete(tbl).where(tbl.c.topic_id == topic_id))
            c.execute(delete(S.topics).where(S.topics.c.topic_id == topic_id))
            self._log(c, None, actor, "purge", f"deleted topic {topic_id} ({t['title']}) permanently")

    def can_run(self, topic_id: int) -> bool:
        """The engine and scheduler call this before every drop step: only active topics run."""
        with self.eng.connect() as c:
            return c.execute(select(S.topics.c.status).where(S.topics.c.topic_id == topic_id)).scalar() == S.ACTIVE

    def get_topic(self, topic_id: int) -> dict:
        with self.eng.connect() as c:
            row = c.execute(select(S.topics).where(S.topics.c.topic_id == topic_id)).mappings().first()
            if row is None:
                raise StateError(f"no topic {topic_id}")
            t = dict(row)
            t["config"] = TopicConfig.model_validate(t["config"]).model_dump()
            t["stocks"] = [dict(r) for r in c.execute(
                select(S.topic_stocks).where(S.topic_stocks.c.topic_id == topic_id)
                .order_by(S.topic_stocks.c.exchange, S.topic_stocks.c.symbol)).mappings()]
            t["stakeholders"] = [dict(r) for r in c.execute(
                select(S.stakeholders).where(S.stakeholders.c.topic_id == topic_id)
                .order_by(S.stakeholders.c.joined_at)).mappings()]
        return t

    def list_topics(self, include_archived: bool = False) -> list[dict]:
        month_start = utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        with self.eng.connect() as c:
            q = select(S.topics).order_by(S.topics.c.updated_at.desc())
            if not include_archived:
                q = q.where(S.topics.c.status != S.ARCHIVED)
            out = []
            for row in c.execute(q).mappings():
                t = dict(row)
                tid = t["topic_id"]
                t["stocks"] = [dict(r) for r in c.execute(
                    select(S.topic_stocks).where(S.topic_stocks.c.topic_id == tid)).mappings()]
                t["n_stakeholders"] = c.execute(select(func.count()).select_from(S.stakeholders).where(
                    S.stakeholders.c.topic_id == tid, S.stakeholders.c.active)).scalar()
                t["last_drop"] = c.execute(select(func.max(S.drops.c.finished_at)).where(
                    S.drops.c.topic_id == tid, S.drops.c.status == "done")).scalar()
                t["pending_drops"] = c.execute(select(func.count()).select_from(S.drops).where(
                    S.drops.c.topic_id == tid, S.drops.c.status.in_(S.DROP_OPEN_STATUSES))).scalar()
                t["month_spend"] = c.execute(select(func.coalesce(func.sum(S.drops.c.cost_usd), 0.0)).where(
                    S.drops.c.topic_id == tid, S.drops.c.requested_at >= month_start)).scalar()
                t["open_backlog"] = c.execute(select(func.count()).select_from(S.backlog).where(
                    S.backlog.c.topic_id == tid, S.backlog.c.status == "open")).scalar()
                t["config"] = TopicConfig.model_validate(t["config"]).model_dump()
                out.append(t)
        return out

    # ---- stakeholders -----------------------------------------------------------------
    def add_stakeholder(self, topic_id: int, name: str, email: str, actor: str = "admin") -> None:
        self.get_topic(topic_id)
        with self.eng.begin() as c:
            self._add_stakeholder(c, topic_id, name, email, utcnow())
            self._log(c, topic_id, actor, "stakeholder_add", email.strip().lower())

    def set_stakeholder_active(self, topic_id: int, stakeholder_id: int, active: bool, actor: str = "admin") -> None:
        with self.eng.begin() as c:
            n = c.execute(update(S.stakeholders).where(
                S.stakeholders.c.topic_id == topic_id, S.stakeholders.c.stakeholder_id == stakeholder_id)
                .values(active=active)).rowcount
            if not n:
                raise StateError("no such stakeholder on this topic")
            email = c.execute(select(S.stakeholders.c.email).where(
                S.stakeholders.c.stakeholder_id == stakeholder_id)).scalar()
            self._log(c, topic_id, actor, "stakeholder_" + ("on" if active else "off"), email)

    # ---- drops, ledger, backlog (read side for the dashboard; engine writes later) ----
    def request_drop(self, topic_id: int, trigger: str = "admin", actor: str = "admin") -> int:
        if not self.can_run(topic_id):
            raise StateError("only an active topic can run a drop; start or resume it first")
        with self.eng.begin() as c:
            pending = c.execute(select(func.count()).select_from(S.drops).where(
                S.drops.c.topic_id == topic_id, S.drops.c.status.in_(S.DROP_OPEN_STATUSES))).scalar()
            if pending:
                raise StateError("a drop is already open (pending, running or awaiting approval) for this topic")
            did = c.execute(insert(S.drops).values(topic_id=topic_id, trigger=trigger, status="pending",
                                                   requested_at=utcnow())).inserted_primary_key[0]
            self._log(c, topic_id, actor, "drop_request", f"drop {did} requested ({trigger})")
        return did

    def cancel_drop(self, topic_id: int, drop_id: int, actor: str = "admin") -> None:
        with self.eng.begin() as c:
            n = c.execute(update(S.drops).where(S.drops.c.topic_id == topic_id, S.drops.c.drop_id == drop_id,
                                                S.drops.c.status.in_(("pending", "awaiting_approval", "approved")))
                          .values(status="cancelled", finished_at=utcnow(), error="cancelled by admin")).rowcount
            if not n:
                raise StateError("only a drop that hasn't started running can be cancelled")
            self._log(c, topic_id, actor, "drop_cancel", f"drop {drop_id} cancelled")

    def drops(self, topic_id: int) -> list[dict]:
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(select(S.drops).where(S.drops.c.topic_id == topic_id)
                                               .order_by(S.drops.c.requested_at.desc())).mappings()]

    def get_drop(self, topic_id: int, drop_id: int) -> dict:
        with self.eng.connect() as c:
            row = c.execute(select(S.drops).where(S.drops.c.topic_id == topic_id,
                                                  S.drops.c.drop_id == drop_id)).mappings().first()
        if row is None:
            raise StateError("no such drop")
        return dict(row)

    def findings(self, topic_id: int) -> list[dict]:
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(select(S.findings).where(S.findings.c.topic_id == topic_id)
                                               .order_by(S.findings.c.updated_at.desc())).mappings()]

    def backlog(self, topic_id: int) -> list[dict]:
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(
                select(S.backlog, S.stakeholders.c.email).select_from(S.backlog.outerjoin(S.stakeholders))
                .where(S.backlog.c.topic_id == topic_id).order_by(S.backlog.c.created_at.desc())).mappings()]

    def add_backlog(self, topic_id: int, question: str, source: str = "admin", stakeholder_id: int | None = None,
                    actor: str = "admin") -> int:
        if not question.strip():
            raise StateError("question is empty")
        self.get_topic(topic_id)
        with self.eng.begin() as c:
            iid = c.execute(insert(S.backlog).values(topic_id=topic_id, question=question.strip(), source=source,
                                                     stakeholder_id=stakeholder_id, status="open",
                                                     created_at=utcnow())).inserted_primary_key[0]
            self._log(c, topic_id, actor, "backlog_add", question.strip()[:200])
        return iid

    # ---- engine write side (research drops) -------------------------------------------
    def start_drop(self, topic_id: int, drop_id: int, actor: str = "engine") -> None:
        """pending -> running. Refuses unless the topic is active."""
        if not self.can_run(topic_id):
            raise StateError("topic is not active")
        with self.eng.begin() as c:
            n = c.execute(update(S.drops).where(S.drops.c.topic_id == topic_id, S.drops.c.drop_id == drop_id,
                                                S.drops.c.status.in_(("pending", "approved")))
                          .values(status="running", started_at=func.coalesce(S.drops.c.started_at, utcnow()))).rowcount
            if not n:
                raise StateError("only a pending or approved drop can start")
            self._log(c, topic_id, actor, "drop_start", f"drop {drop_id} started")

    def record_drop_usage(self, drop_id: int, cost_usd: float, tokens: int) -> None:
        """Running totals, written after every LLM call so spend checks see them."""
        with self.eng.begin() as c:
            c.execute(update(S.drops).where(S.drops.c.drop_id == drop_id)
                      .values(cost_usd=float(cost_usd), tokens=int(tokens)))

    def finish_drop(self, topic_id: int, drop_id: int, *, status: str = "done", summary: str | None = None,
                    email_html: str | None = None, error: str | None = None, actor: str = "engine") -> None:
        if status not in ("done", "held", "failed", "cancelled"):
            raise StateError(f"bad final status {status!r}")
        with self.eng.begin() as c:
            c.execute(update(S.drops).where(S.drops.c.topic_id == topic_id, S.drops.c.drop_id == drop_id)
                      .values(status=status, finished_at=utcnow(), summary=summary, email_html=email_html,
                              error=error))
            self._log(c, topic_id, actor, "drop_" + status,
                      f"drop {drop_id} {status}" + (f": {error[:300]}" if error else ""))

    def add_evidence(self, topic_id: int, drop_id: int | None, source_type: str, source_ref: str,
                     content: str) -> int:
        with self.eng.begin() as c:
            return c.execute(insert(S.evidence).values(
                topic_id=topic_id, drop_id=drop_id, source_type=source_type, source_ref=source_ref,
                content=content, created_at=utcnow())).inserted_primary_key[0]

    def evidence(self, topic_id: int, ids: list[int] | None = None, drop_id: int | None = None) -> list[dict]:
        q = select(S.evidence).where(S.evidence.c.topic_id == topic_id)
        if ids is not None:
            q = q.where(S.evidence.c.evidence_id.in_(list(ids)))
        if drop_id is not None:
            q = q.where(S.evidence.c.drop_id == drop_id)
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(q.order_by(S.evidence.c.evidence_id)).mappings()]

    def add_finding(self, topic_id: int, claim: str, log_odds: float = 0.0, evidence_ids=(),
                    actor: str = "engine") -> int:
        now = utcnow()
        with self.eng.begin() as c:
            fid = c.execute(insert(S.findings).values(
                topic_id=topic_id, claim=claim.strip(), log_odds=float(log_odds), as_of=now,
                evidence_ids=list(evidence_ids), status="open", updated_at=now)).inserted_primary_key[0]
            self._log(c, topic_id, actor, "finding_add", f"F{fid}: {claim.strip()[:200]}")
        return fid

    def update_finding(self, topic_id: int, finding_id: int, *, log_odds: float, evidence_ids, status: str,
                       drop_id: int | None = None, detail: dict | None = None, actor: str = "engine") -> None:
        """Ledger update. The history (one audit entry per update, JSON detail) is what the
        settled-claim rule reads."""
        import json

        now = utcnow()
        with self.eng.begin() as c:
            n = c.execute(update(S.findings).where(S.findings.c.topic_id == topic_id,
                                                   S.findings.c.finding_id == finding_id)
                          .values(log_odds=float(log_odds), evidence_ids=list(evidence_ids), status=status,
                                  as_of=now, updated_at=now)).rowcount
            if not n:
                raise StateError("no such finding")
            self._log(c, topic_id, actor, "ledger_update", json.dumps(
                {"finding_id": finding_id, "drop_id": drop_id, "log_odds": round(float(log_odds), 4),
                 "status": status, **(detail or {})}, default=str))

    def ledger_history(self, topic_id: int) -> list[dict]:
        """Ledger updates oldest first, parsed from the audit log."""
        import json

        with self.eng.connect() as c:
            rows = c.execute(select(S.audit_log.c.at, S.audit_log.c.detail).where(
                S.audit_log.c.topic_id == topic_id, S.audit_log.c.action == "ledger_update")
                .order_by(S.audit_log.c.entry_id)).all()
        out = []
        for at, detail in rows:
            try:
                out.append({"at": at, **json.loads(detail)})
            except (TypeError, ValueError):
                continue
        return out

    def question_attempts(self, topic_id: int, item_id: int) -> list[dict]:
        """Lookups of a stakeholder's question so far, oldest first (from the audit log)."""
        import json

        with self.eng.connect() as c:
            rows = c.execute(select(S.audit_log.c.at, S.audit_log.c.detail).where(
                S.audit_log.c.topic_id == topic_id, S.audit_log.c.action == "question_attempt",
                S.audit_log.c.detail.like(f'{{"item_id": {int(item_id)},%'))
                .order_by(S.audit_log.c.entry_id)).all()
        return [{"at": at, **json.loads(detail)} for at, detail in rows]

    def set_backlog_status(self, topic_id: int, item_ids, status: str, actor: str = "engine") -> None:
        if status not in ("open", "planned", "answered", "rejected"):
            raise StateError(f"bad backlog status {status!r}")
        ids = list(item_ids)
        if not ids:
            return
        with self.eng.begin() as c:
            c.execute(update(S.backlog).where(S.backlog.c.topic_id == topic_id, S.backlog.c.item_id.in_(ids))
                      .values(status=status))
            self._log(c, topic_id, actor, "backlog_" + status, ", ".join(f"#{i}" for i in ids))

    def log(self, topic_id: int | None, actor: str, action: str, detail: str) -> None:
        with self.eng.begin() as c:
            self._log(c, topic_id, actor, action, detail)

    def spend_since(self, since: datetime, topic_id: int | None = None) -> float:
        q = select(func.coalesce(func.sum(S.drops.c.cost_usd), 0.0)).where(S.drops.c.requested_at >= since)
        if topic_id is not None:
            q = q.where(S.drops.c.topic_id == topic_id)
        q2 = select(func.coalesce(func.sum(S.llm_usage.c.cost_usd), 0.0)).where(S.llm_usage.c.at >= since)
        if topic_id is not None:
            q2 = q2.where(S.llm_usage.c.topic_id == topic_id)
        with self.eng.connect() as c:
            return float(c.execute(q).scalar()) + float(c.execute(q2).scalar())

    # ---- plan approval (milestone 3) ---------------------------------------------------
    def set_drop_awaiting(self, topic_id: int, drop_id: int, actor: str = "engine") -> None:
        with self.eng.begin() as c:
            n = c.execute(update(S.drops).where(S.drops.c.topic_id == topic_id, S.drops.c.drop_id == drop_id,
                                                S.drops.c.status == "running")
                          .values(status="awaiting_approval")).rowcount
            if not n:
                raise StateError("only a running drop can wait for approval")
            self._log(c, topic_id, actor, "plan_wait", f"drop {drop_id} plan waiting for admin approval")

    def decide_plan(self, topic_id: int, drop_id: int, approve: bool, note: str = "", actor: str = "admin") -> None:
        """Approve (optionally with comments the lead applies) or reject a plan."""
        with self.eng.begin() as c:
            vals = dict(status="approved") if approve else dict(status="cancelled", finished_at=utcnow(),
                                                                 error="plan rejected" + (f": {note}" if note else ""))
            n = c.execute(update(S.drops).where(S.drops.c.topic_id == topic_id, S.drops.c.drop_id == drop_id,
                                                S.drops.c.status == "awaiting_approval").values(**vals)).rowcount
            if not n:
                raise StateError("this drop is not waiting for plan approval")
            if note and approve:
                c.execute(insert(S.evidence).values(topic_id=topic_id, drop_id=drop_id, source_type="plan_note",
                                                    source_ref=f"{actor} note on drop {drop_id} plan", content=note,
                                                    created_at=utcnow()))
            self._log(c, topic_id, actor, "plan_" + ("approve" if approve else "reject"),
                      f"drop {drop_id}" + (f": {note[:300]}" if note else ""))

    # ---- email sessions and mail log (milestone 3) -------------------------------------
    def session_for(self, topic_id: int, stakeholder_id: int) -> dict:
        import secrets

        with self.eng.begin() as c:
            row = c.execute(select(S.email_sessions).where(S.email_sessions.c.topic_id == topic_id,
                                                           S.email_sessions.c.stakeholder_id == stakeholder_id)
                            ).mappings().first()
            if row:
                return dict(row)
            now = utcnow()
            c.execute(insert(S.email_sessions).values(topic_id=topic_id, stakeholder_id=stakeholder_id,
                                                      token=secrets.token_hex(6), summary="", created_at=now,
                                                      updated_at=now))
            return dict(c.execute(select(S.email_sessions).where(
                S.email_sessions.c.topic_id == topic_id,
                S.email_sessions.c.stakeholder_id == stakeholder_id)).mappings().first())

    def session(self, *, session_id: int | None = None, token: str | None = None) -> dict | None:
        q = select(S.email_sessions)
        q = q.where(S.email_sessions.c.session_id == session_id) if session_id is not None else \
            q.where(S.email_sessions.c.token == token)
        with self.eng.connect() as c:
            row = c.execute(q).mappings().first()
        return dict(row) if row else None

    def session_interests(self, session_id: int) -> list[str]:
        t = S.session_interests
        with self.eng.connect() as c:
            return list(c.execute(select(t.c.interests).where(t.c.session_id == session_id)).scalar() or [])

    def set_session_interests(self, session_id: int, interests: list[str]) -> None:
        t = S.session_interests
        clean = list(dict.fromkeys(i.strip()[:200] for i in interests if i.strip()))[:10]
        with self.eng.begin() as c:
            if not c.execute(update(t).where(t.c.session_id == session_id)
                             .values(interests=clean, updated_at=utcnow())).rowcount:
                c.execute(insert(t).values(session_id=session_id, interests=clean, updated_at=utcnow()))

    def add_email_question(self, item_id: int, session_id: int, message_id: str, question: str, memory: dict) -> None:
        with self.eng.begin() as c:
            c.execute(insert(S.email_questions).values(item_id=item_id, session_id=session_id, message_id=message_id,
                                                       question=question, memory=memory))

    def record_told(self, item_id: int, told: str, status: str, still_open: str = "", evidence_ids=()) -> None:
        """After the email is sent: what the person now knows about their question."""
        with self.eng.begin() as c:
            c.execute(update(S.email_questions).where(S.email_questions.c.item_id == item_id).values(
                told=told, told_status=status, still_open=still_open, evidence_ids=list(evidence_ids),
                told_at=utcnow()))

    def email_questions(self, topic_id: int, stakeholder_id: int) -> list[dict]:
        """One person's questions on one topic, oldest first."""
        q, s = S.email_questions, S.email_sessions
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(
                select(q).join(s, q.c.session_id == s.c.session_id)
                .where(s.c.topic_id == topic_id, s.c.stakeholder_id == stakeholder_id)
                .order_by(q.c.item_id)).mappings()]

    def stakeholder(self, stakeholder_id: int) -> dict | None:
        with self.eng.connect() as c:
            row = c.execute(select(S.stakeholders).where(S.stakeholders.c.stakeholder_id == stakeholder_id)
                            ).mappings().first()
        return dict(row) if row else None

    def stakeholder_topics(self, email: str) -> list[dict]:
        """Active stakeholder rows for this address, with their topic's status."""
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(
                select(S.stakeholders, S.topics.c.status.label("topic_status"))
                .select_from(S.stakeholders.join(S.topics))
                .where(S.stakeholders.c.email == email.strip().lower(), S.stakeholders.c.active)).mappings()]

    def record_mail(self, **fields) -> int:
        fields.setdefault("created_at", utcnow())
        with self.eng.begin() as c:
            return c.execute(insert(S.email_messages).values(**fields)).inserted_primary_key[0]

    def update_mail(self, mail_id: int, **fields) -> None:
        with self.eng.begin() as c:
            c.execute(update(S.email_messages).where(S.email_messages.c.mail_id == mail_id).values(**fields))

    def mail(self, message_id: str) -> dict | None:
        with self.eng.connect() as c:
            row = c.execute(select(S.email_messages).where(S.email_messages.c.message_id == message_id)
                            ).mappings().first()
        return dict(row) if row else None

    def mails(self, *, topic_id: int | None = None, session_id: int | None = None, drop_id: int | None = None,
              direction: str | None = None, kind: str | None = None, since: datetime | None = None,
              from_addr: str | None = None) -> list[dict]:
        t = S.email_messages
        q = select(t)
        for col, v in ((t.c.topic_id, topic_id), (t.c.session_id, session_id), (t.c.drop_id, drop_id),
                       (t.c.direction, direction), (t.c.kind, kind), (t.c.from_addr, from_addr)):
            if v is not None:
                q = q.where(col == v)
        if since is not None:
            q = q.where(t.c.created_at >= since)
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(q.order_by(t.c.mail_id)).mappings()]

    def record_llm_usage(self, topic_id: int | None, role: str, model: str, tokens: int, cost_usd: float) -> None:
        with self.eng.begin() as c:
            c.execute(insert(S.llm_usage).values(topic_id=topic_id, role=role, model=model, tokens=int(tokens),
                                                 cost_usd=float(cost_usd), at=utcnow()))

    def activity(self, topic_id: int | None = None, limit: int = 100) -> list[dict]:
        with self.eng.connect() as c:
            q = select(S.audit_log).order_by(S.audit_log.c.at.desc(), S.audit_log.c.entry_id.desc()).limit(limit)
            if topic_id is not None:
                q = q.where(S.audit_log.c.topic_id == topic_id)
            return [dict(r) for r in c.execute(q).mappings()]

    def spend(self) -> dict:
        now = utcnow()
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        month = day.replace(day=1)
        with self.eng.connect() as c:
            def total(since):
                return c.execute(select(func.coalesce(func.sum(S.drops.c.cost_usd), 0.0))
                                 .where(S.drops.c.requested_at >= since)).scalar() + c.execute(
                    select(func.coalesce(func.sum(S.llm_usage.c.cost_usd), 0.0)).where(S.llm_usage.c.at >= since)).scalar()
            return {"today": total(day), "month": total(month), "last_7d": total(now - timedelta(days=7))}

    # ---- scheduler (milestone 4) -------------------------------------------------------
    def last_log(self, action: str, detail_prefix: str = "", topic_id: int | None = None) -> datetime | None:
        """When an audit entry with this action (and detail prefix) was last written, for dedupe."""
        q = select(func.max(S.audit_log.c.at)).where(S.audit_log.c.action == action)
        if detail_prefix:
            q = q.where(S.audit_log.c.detail.like(detail_prefix.replace("%", r"\%") + "%", escape="\\"))
        if topic_id is not None:
            q = q.where(S.audit_log.c.topic_id == topic_id)
        with self.eng.connect() as c:
            return c.execute(q).scalar()

    def drops_requested_since(self, topic_id: int, since: datetime, exclude_prefix: str = "retry") -> int:
        with self.eng.connect() as c:
            return c.execute(select(func.count()).select_from(S.drops).where(
                S.drops.c.topic_id == topic_id, S.drops.c.requested_at >= since,
                S.drops.c.status != "cancelled", ~S.drops.c.trigger.like(exclude_prefix + "%"))).scalar()

    def add_trigger(self, topic_id: int, ref: str, content: str) -> int | None:
        """An event trigger (unusual move, filing), once per ref. Unclaimed until a drop starts."""
        with self.eng.begin() as c:
            if c.execute(select(S.evidence.c.evidence_id).where(
                    S.evidence.c.topic_id == topic_id, S.evidence.c.source_type == "trigger",
                    S.evidence.c.source_ref == ref)).first():
                return None
            eid = c.execute(insert(S.evidence).values(topic_id=topic_id, drop_id=None, source_type="trigger",
                                                      source_ref=ref, content=content, created_at=utcnow())
                            ).inserted_primary_key[0]
            self._log(c, topic_id, "scheduler", "event_trigger", ref)
        return eid

    def unclaimed_triggers(self, topic_id: int) -> list[dict]:
        """Triggers not yet covered by a finished drop: unclaimed, or claimed by a drop that failed."""
        failed = select(S.drops.c.drop_id).where(S.drops.c.topic_id == topic_id,
                                                 S.drops.c.status.in_(("failed", "cancelled")))
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(select(S.evidence).where(
                S.evidence.c.topic_id == topic_id, S.evidence.c.source_type == "trigger",
                (S.evidence.c.drop_id.is_(None)) | (S.evidence.c.drop_id.in_(failed)))
                .order_by(S.evidence.c.created_at)).mappings()]

    def claim_triggers(self, topic_id: int, drop_id: int) -> list[dict]:
        rows = self.unclaimed_triggers(topic_id)
        if rows:
            with self.eng.begin() as c:
                c.execute(update(S.evidence).where(S.evidence.c.evidence_id.in_([r["evidence_id"] for r in rows]))
                          .values(drop_id=drop_id))
        return rows

    # ---- data requests and feeds (milestone 5) -----------------------------------------
    def add_data_request(self, *, topic_id, drop_id, hypothesis_id, need, link, status="open", scope=None,
                         detail=None) -> int:
        now = utcnow()
        with self.eng.begin() as c:
            rid = c.execute(insert(S.data_requests).values(
                topic_id=topic_id, drop_id=drop_id, hypothesis_id=hypothesis_id, need=need, link=link,
                scope=scope, status=status, detail=detail, attempts=0, created_at=now, updated_at=now)
            ).inserted_primary_key[0]
            self._log(c, topic_id, "engine", "data_request", f"R{rid} {status}: {need[:200]}")
        return rid

    def update_data_request(self, request_id: int, **fields) -> None:
        with self.eng.begin() as c:
            c.execute(update(S.data_requests).where(S.data_requests.c.request_id == request_id)
                      .values(updated_at=utcnow(), **fields))

    def data_requests(self, *, topic_id=None, status=None, since=None) -> list[dict]:
        q = select(S.data_requests).order_by(S.data_requests.c.request_id.desc())
        if topic_id is not None:
            q = q.where(S.data_requests.c.topic_id == topic_id)
        if status is not None:
            q = q.where(S.data_requests.c.status.in_([status] if isinstance(status, str) else status))
        if since is not None:
            q = q.where(S.data_requests.c.created_at >= since)
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

    def data_request(self, request_id: int) -> dict:
        r = self.data_requests_by_id([request_id])
        if not r:
            raise StateError(f"no data request {request_id}")
        return r[0]

    def data_requests_by_id(self, ids) -> list[dict]:
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(select(S.data_requests).where(
                S.data_requests.c.request_id.in_(list(ids)))).mappings()]

    def save_feed(self, name: str, spec: dict, status: str, request_id: int | None = None,
                  actor: str = "data agent") -> int:
        now = utcnow()
        with self.eng.begin() as c:
            row = c.execute(select(S.feeds.c.feed_id).where(S.feeds.c.name == name)).first()
            if row:
                c.execute(update(S.feeds).where(S.feeds.c.feed_id == row[0]).values(
                    spec=spec, status=status, updated_at=now, last_error=None))
                fid = row[0]
            else:
                fid = c.execute(insert(S.feeds).values(name=name, spec=spec, status=status, request_id=request_id,
                                                       repairs_today=0, created_at=now, updated_at=now)
                                ).inserted_primary_key[0]
            self._log(c, None, actor, "feed_save", f"{name} ({status})")
        return fid

    def feeds(self, status=None) -> list[dict]:
        q = select(S.feeds).order_by(S.feeds.c.name)
        if status is not None:
            q = q.where(S.feeds.c.status.in_([status] if isinstance(status, str) else status))
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

    def feed(self, name_or_id) -> dict:
        col = S.feeds.c.feed_id if isinstance(name_or_id, int) else S.feeds.c.name
        with self.eng.connect() as c:
            r = c.execute(select(S.feeds).where(col == name_or_id)).mappings().first()
        if r is None:
            raise StateError(f"no feed {name_or_id}")
        return dict(r)

    def update_feed(self, feed_id: int, **fields) -> None:
        with self.eng.begin() as c:
            c.execute(update(S.feeds).where(S.feeds.c.feed_id == feed_id).values(updated_at=utcnow(), **fields))

    def set_feed_status(self, feed_id: int, status: str, actor: str = "admin") -> None:
        f = self.feed(feed_id)
        self.update_feed(feed_id, status=status)
        self.log(None, actor, "feed_" + status, f["name"])

    def add_feedback(self, **fields) -> int:
        now = utcnow()
        with self.eng.begin() as c:
            fid = c.execute(insert(S.data_feedback).values(created_at=now, updated_at=now, **fields)
                            ).inserted_primary_key[0]
            self._log(c, fields.get("topic_id"), "engine", "data_feedback",
                      f"R{fields['request_id']} round {fields['round']} {fields['problem']}: {fields['detail'][:200]}")
        return fid

    def feedback(self, request_id: int) -> list[dict]:
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(select(S.data_feedback).where(
                S.data_feedback.c.request_id == request_id).order_by(S.data_feedback.c.feedback_id)).mappings()]

    def update_feedback(self, feedback_id: int, **fields) -> None:
        with self.eng.begin() as c:
            c.execute(update(S.data_feedback).where(S.data_feedback.c.feedback_id == feedback_id)
                      .values(updated_at=utcnow(), **fields))

    # ---- wake-ups (send when ready) ------------------------------------------------------
    def add_wakeup(self, topic_id: int, *, kind: str, reason: str, spec: dict, expires_at: datetime,
                   hypothesis: dict | None = None, request_id: int | None = None, due_at: datetime | None = None,
                   detail: str = "", drop_id: int | None = None, actor: str = "engine") -> int:
        now = utcnow()
        with self.eng.begin() as c:
            wid = c.execute(insert(S.wakeups).values(
                topic_id=topic_id, kind=kind, status="waiting", reason=reason.strip()[:1000], spec=spec,
                hypothesis=hypothesis, request_id=request_id, due_at=due_at, detail=detail,
                created_drop_id=drop_id, expires_at=expires_at, created_at=now,
                updated_at=now)).inserted_primary_key[0]
            self._log(c, topic_id, actor, "wakeup_add", f"W{wid} ({kind}): {reason.strip()[:200]}")
        return wid

    def wakeups(self, topic_id: int | None = None, status=None) -> list[dict]:
        q = select(S.wakeups)
        if topic_id is not None:
            q = q.where(S.wakeups.c.topic_id == topic_id)
        if status is not None:
            q = q.where(S.wakeups.c.status.in_([status] if isinstance(status, str) else list(status)))
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(q.order_by(S.wakeups.c.wakeup_id)).mappings()]

    def update_wakeup(self, wakeup_id: int, *, log: str | None = None, **fields) -> None:
        with self.eng.begin() as c:
            c.execute(update(S.wakeups).where(S.wakeups.c.wakeup_id == wakeup_id)
                      .values(updated_at=utcnow(), **fields))
            if log:
                tid = c.execute(select(S.wakeups.c.topic_id).where(S.wakeups.c.wakeup_id == wakeup_id)).scalar()
                self._log(c, tid, "scheduler", "wakeup_" + fields.get("status", "update"), f"W{wakeup_id}: {log}")

    def claim_wakeups(self, topic_id: int, drop_id: int) -> list[dict]:
        """Due wake-ups go to the round that starts now (like event triggers)."""
        with self.eng.begin() as c:
            rows = [dict(r) for r in c.execute(select(S.wakeups).where(
                S.wakeups.c.topic_id == topic_id, S.wakeups.c.status == "due")
                .order_by(S.wakeups.c.wakeup_id)).mappings()]
            if rows:
                c.execute(update(S.wakeups).where(S.wakeups.c.wakeup_id.in_([r["wakeup_id"] for r in rows]))
                          .values(status="claimed", claimed_drop_id=drop_id, updated_at=utcnow()))
        return rows

    # ---- what a topic needs (engine/datamap.py) ------------------------------------------
    def needs(self, topic_id: int) -> list[dict]:
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(select(S.topic_needs).where(S.topic_needs.c.topic_id == topic_id)
                                               .order_by(S.topic_needs.c.need_id)).mappings()]

    def replace_needs(self, topic_id: int, question_key: str, rows: list[dict], actor: str = "engine") -> None:
        now = utcnow()
        with self.eng.begin() as c:
            c.execute(delete(S.topic_needs).where(S.topic_needs.c.topic_id == topic_id))
            for r in rows:
                c.execute(insert(S.topic_needs).values(topic_id=topic_id, question_key=question_key, created_at=now,
                                                       updated_at=now, **r))
            self._log(c, topic_id, actor, "data_map", f"{len(rows)} kinds of data: "
                      + "; ".join(f"{r['name']} ({r['status']})" for r in rows)[:900])

    def update_need(self, need_id: int, **fields) -> None:
        with self.eng.begin() as c:
            c.execute(update(S.topic_needs).where(S.topic_needs.c.need_id == need_id)
                      .values(updated_at=utcnow(), **fields))

    # ---- internals --------------------------------------------------------------------
    def _set_stocks(self, c, tid: int, stocks) -> None:
        c.execute(delete(S.topic_stocks).where(S.topic_stocks.c.topic_id == tid))
        seen = set()
        for s in stocks:
            key = (s.exchange, s.symbol.upper())
            if key in seen:
                continue
            seen.add(key)
            c.execute(insert(S.topic_stocks).values(topic_id=tid, exchange=s.exchange, symbol=s.symbol.upper(),
                                                    security_id=s.security_id, name=s.name))

    def _add_stakeholder(self, c, tid: int, name: str, email: str, now: datetime) -> None:
        email = email.strip().lower()
        if "@" not in email or " " in email or len(email) > 320:
            raise StateError(f"not an email address: {email!r}")
        exists = c.execute(select(S.stakeholders.c.stakeholder_id).where(
            S.stakeholders.c.topic_id == tid, S.stakeholders.c.email == email)).scalar()
        if exists:
            c.execute(update(S.stakeholders).where(S.stakeholders.c.stakeholder_id == exists).values(active=True))
        else:
            c.execute(insert(S.stakeholders).values(topic_id=tid, name=(name or "").strip(), email=email,
                                                    active=True, joined_at=now))

    @staticmethod
    def _log(c, tid, actor, action, detail) -> None:
        c.execute(insert(S.audit_log).values(topic_id=tid, at=utcnow(), actor=actor, action=action, detail=detail))


def _check_markets(markets, optional: bool = False) -> list[str]:
    from research_agent.markets import MARKETS

    ms = sorted({m.strip().upper() for m in markets if m and m.strip()})
    if not ms and not optional:
        raise StateError("pick at least one market")
    bad = [m for m in ms if m not in MARKETS]
    if bad:
        raise StateError(f"unknown market(s) {bad}; known: {sorted(MARKETS)}")
    return ms


def resolve_stocks(entries: list[tuple[str, str]], market_db: str | Path | None) -> tuple[list[StockRef], list[str]]:
    """(exchange, symbol) -> StockRef with security_id from market.duckdb when it's available.
    Returns the refs and a list of warnings for symbols that didn't resolve."""
    refs, warnings = [], []
    con = None
    if market_db and Path(market_db).exists():
        try:
            from research_agent import db

            con = db.connect_readonly(market_db)
        except Exception as e:  # locked by a running load, etc.
            warnings.append(f"market database not readable ({e.__class__.__name__}); stocks saved unresolved")
    elif entries:
        warnings.append("no market database found; stocks saved unresolved")
    try:
        for exch, sym in entries:
            ref = StockRef(exchange=exch, symbol=sym.strip().upper())
            if con is not None:
                from research_agent.tools.common import ToolError, resolve

                try:
                    ref.security_id, _, ref.name = resolve(con, ref.symbol, exchange=exch)
                except ToolError:
                    warnings.append(f"{ref.symbol} not found on {exch} in the market database")
            refs.append(ref)
    finally:
        if con is not None:
            con.close()
    return refs, warnings
