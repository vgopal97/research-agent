"""Saved news articles and the request log (tables news_articles, news_links, news_log)."""

from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import and_, delete, func, insert, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from research_agent.state import schema as S
from research_agent.state.store import utcnow

LOG_KEEP_DAYS = 180


def save(eng: Engine, articles: list[dict], link: tuple[str, str] | None = None) -> list[int]:
    """Insert new articles (an article seen before keeps its first_seen_at). Returns their ids in order."""
    t, now, ids = S.news_articles, utcnow(), []
    with eng.begin() as c:
        for a in articles:
            if a.get("published_at") is None or not a.get("title"):
                continue
            where = and_(t.c.provider == a["provider"], t.c.ext_id == a["ext_id"])
            aid = c.execute(select(t.c.article_id).where(where)).scalar()
            if aid is None:
                vals = {k: a.get(k) for k in ("provider", "ext_id", "published_at", "title", "url", "domain", "summary",
                                              "body", "sentiment", "tickers", "authors")}
                try:
                    with c.begin_nested():
                        aid = c.execute(insert(t).values(**vals, first_seen_at=now)).inserted_primary_key[0]
                except IntegrityError:       # a parallel worker saved it first
                    aid = c.execute(select(t.c.article_id).where(where)).scalar()
            ids.append(aid)
            if link:
                try:
                    with c.begin_nested():
                        c.execute(insert(S.news_links).values(article_id=aid, exchange=link[0], symbol=link[1].upper()))
                except IntegrityError:
                    pass
    return ids


def articles(eng: Engine, ids: list[int]) -> list[dict]:
    if not ids:
        return []
    with eng.connect() as c:
        rows = {r["article_id"]: dict(r) for r in c.execute(
            select(S.news_articles).where(S.news_articles.c.article_id.in_(ids))).mappings()}
    return [rows[i] for i in ids if i in rows]


def for_stock(eng: Engine, exchange: str, symbol: str, start: datetime, end: datetime,
              seen_by: datetime | None = None, limit: int = 200) -> list[dict]:
    """Saved articles linked to a stock, published in [start, end]; with seen_by, only those we had by then."""
    a, ln = S.news_articles, S.news_links
    q = (select(a).join(ln, ln.c.article_id == a.c.article_id)
         .where(ln.c.exchange == exchange, ln.c.symbol == symbol.upper(), a.c.published_at >= start,
                a.c.published_at <= end).order_by(a.c.published_at.desc()).limit(limit))
    if seen_by is not None:
        q = q.where(a.c.first_seen_at <= seen_by)
    with eng.connect() as c:
        return [dict(r) for r in c.execute(q).mappings()]


def purge_provider(eng: Engine, provider: str, older_than: timedelta) -> int:
    """Delete a provider's articles we got more than `older_than` ago (their terms limit caching)."""
    a, cut = S.news_articles, utcnow() - older_than
    with eng.begin() as c:
        ids = select(a.c.article_id).where(a.c.provider == provider, a.c.first_seen_at < cut)
        c.execute(delete(S.news_links).where(S.news_links.c.article_id.in_(ids)))
        return c.execute(delete(a).where(a.c.provider == provider, a.c.first_seen_at < cut)).rowcount


def log(eng: Engine, **vals) -> None:
    with eng.begin() as c:
        c.execute(insert(S.news_log).values(at=utcnow(), **vals))


def cached(eng: Engine, provider: str, key: str, ttl: timedelta) -> dict | None:
    """The latest successful live request with this key within ttl."""
    t = S.news_log.c
    with eng.connect() as c:
        r = c.execute(select(S.news_log).where(t.provider == provider, t.key == key, t.ok.is_(True),
                                               t.cached.is_(False), t.at > utcnow() - ttl)
                      .order_by(t.log_id.desc()).limit(1)).mappings().first()
    return dict(r) if r else None


def points_since(eng: Engine, since: datetime, kind: str | None = None) -> float:
    t = S.news_log.c
    q = select(func.coalesce(func.sum(t.points), 0.0)).where(t.at >= since, t.provider == "worldnews")
    if kind:
        q = q.where(t.kind == kind)
    with eng.connect() as c:
        return float(c.execute(q).scalar())


def last_points_left(eng: Engine, since: datetime) -> float | None:
    """The quota the provider last reported today (it also counts calls made outside this app)."""
    t = S.news_log.c
    with eng.connect() as c:
        return c.execute(select(t.points_left).where(t.at >= since, t.provider == "worldnews",
                                                     t.points_left.is_not(None))
                         .order_by(t.log_id.desc()).limit(1)).scalar()


def calls_in_round(eng: Engine, drop_id: int | None, since: datetime | None = None) -> int:
    t = S.news_log.c
    with eng.connect() as c:
        return int(c.execute(select(func.count()).where(t.drop_id == drop_id, t.kind == "search",
                                                        t.cached.is_(False),
                                                        *([t.at >= since] if since else []))).scalar())


def last_sweep(eng: Engine, exchange: str, symbol: str) -> datetime | None:
    t = S.news_log.c
    with eng.connect() as c:
        return c.execute(select(func.max(t.at)).where(t.kind == "sweep", t.ok.is_(True),
                                                      t.key.like(f"sweep {exchange}:{symbol.upper()} %"))).scalar()


def rows(eng: Engine, since: datetime) -> list[dict]:
    with eng.connect() as c:
        return [dict(r) for r in c.execute(select(S.news_log).where(S.news_log.c.at >= since)
                                           .order_by(S.news_log.c.log_id)).mappings()]


def counts(eng: Engine) -> dict:
    with eng.connect() as c:
        return {"articles": int(c.execute(select(func.count()).select_from(S.news_articles)).scalar()),
                "stocks": int(c.execute(select(func.count(func.distinct(S.news_links.c.exchange + ":" +
                                                                         S.news_links.c.symbol)))).scalar())}


def prune(eng: Engine) -> int:
    with eng.begin() as c:
        return c.execute(delete(S.news_log).where(S.news_log.c.at < utcnow() - timedelta(days=LOG_KEEP_DAYS))).rowcount

