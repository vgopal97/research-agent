"""Cache and log of web access (tables web_cache and web_log), with the counts the budgets use."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from research_agent.state import schema as S
from research_agent.state.store import utcnow

LOG_KEEP_DAYS = 180


def cache_get(eng: Engine, kind: str, key: str) -> dict | None:
    t = S.web_cache.c
    with eng.connect() as c:
        row = c.execute(select(t.content, t.fetched_at).where(t.kind == kind, t.key == key,
                                                              t.expires_at > utcnow())).first()
    return None if row is None else {**json.loads(row.content), "fetched_at": row.fetched_at}


def cache_put(eng: Engine, kind: str, key: str, content: dict, ttl: timedelta) -> None:
    now, t = utcnow(), S.web_cache
    vals = dict(content=json.dumps(content), fetched_at=now, expires_at=now + ttl)
    where = (t.c.kind == kind, t.c.key == key)
    with eng.begin() as c:
        if c.execute(update(t).where(*where).values(**vals)).rowcount == 0:
            try:
                with c.begin_nested():
                    c.execute(insert(t).values(kind=kind, key=key, **vals))
            except IntegrityError:     # another worker stored it first
                c.execute(update(t).where(*where).values(**vals))


def log(eng: Engine, **vals) -> None:
    with eng.begin() as c:
        c.execute(insert(S.web_log).values(at=utcnow(), **vals))


def used_in_round(eng: Engine, drop_id: int | None, kind: str, since: datetime | None = None) -> int:
    """Billed searches, or pages downloaded, so far in this round (cache hits are free). A lookup outside
    a round has no drop id: `since` is when it started."""
    t = S.web_log.c
    with eng.connect() as c:
        return int(c.execute(select(func.coalesce(func.sum(t.units), 0)).where(
            t.drop_id == drop_id, t.kind == kind, *([t.at >= since] if since else []))).scalar())


def spend_since(eng: Engine, since: datetime) -> float:
    t = S.web_log.c
    with eng.connect() as c:
        return float(c.execute(select(func.coalesce(func.sum(t.cost_usd), 0.0)).where(t.at >= since)).scalar())


def rows(eng: Engine, *, topic_id: int | None = None, since: datetime | None = None) -> list[dict]:
    q = select(S.web_log).order_by(S.web_log.c.log_id)
    if topic_id is not None:
        q = q.where(S.web_log.c.topic_id == topic_id)
    if since is not None:
        q = q.where(S.web_log.c.at >= since)
    with eng.connect() as c:
        return [dict(r) for r in c.execute(q).mappings()]


def prune(eng: Engine) -> int:
    now = utcnow()
    with eng.begin() as c:
        n = c.execute(delete(S.web_cache).where(S.web_cache.c.expires_at < now)).rowcount
        n += c.execute(delete(S.web_log).where(S.web_log.c.at < now - timedelta(days=LOG_KEEP_DAYS))).rowcount
    return n
