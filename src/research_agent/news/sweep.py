"""Daily news sweep (scheduler step): news for every active topic's stocks, saved so research
rounds start with it. The first sweep of a stock goes back 30 days; later ones pick up from the
last. World News API points for sweeps are capped by GlobalSettings.news_sweep_points a day.

World News API is swept only when news_store_worldnews is on (their terms forbid storing
without written permission); otherwise it is only read live, inside research rounds."""

from __future__ import annotations

from datetime import datetime, timedelta

from research_agent.health import apis
from research_agent.news import providers as P
from research_agent.news import store as N
from research_agent.news.access import points_left_reason, strip_world_news
from research_agent.state import schema as S
from research_agent.state.store import Store

EVERY = timedelta(hours=20)
STRIP_AFTER = timedelta(hours=2)    # longer than a research round runs
# Rounds before this kept World News text; `ra news purge-worldnews` clears those once the admin agrees.
STRIP_SINCE = datetime(2026, 12, 26)
FIRST_DAYS = 30
OVERLAP = timedelta(hours=2)
PER_STOCK = 50


def name_lookup(con):
    """A function (exchange, symbol) -> the market database's company name ('' if unknown)."""
    def name_of(exchange: str, symbol: str) -> str:
        if con is None:
            return ""
        cur = con.cursor()
        try:
            row = cur.execute("SELECT s.name FROM security_ids i JOIN securities s USING (security_id) "
                              "WHERE i.id_type = ? AND upper(i.value) = upper(?) ORDER BY i.last_seen DESC LIMIT 1",
                              [exchange, symbol]).fetchone()
        except Exception:  # noqa: BLE001 - a name is a nicety; the symbol still works
            return ""
        finally:
            cur.close()
        return (row[0] or "") if row else ""
    return name_of


def stocks(store: Store) -> list[tuple[str, str, str]]:
    out: dict[tuple[str, str], str] = {}
    for t in store.list_topics():
        if t["status"] == S.ACTIVE:
            for s in t["stocks"]:
                out.setdefault((s["exchange"], s["symbol"].upper()), s.get("name") or "")
    return [(e, sym, name) for (e, sym), name in sorted(out.items())]


def step(store: Store, now: datetime, say, name_of=None) -> dict:
    gs = store.get_settings()
    rep = {"stocks": 0, "articles": 0, "points": 0.0, "skipped": [], "errors": [], "purged": 0}
    if not gs.news_store_worldnews:      # their terms: no storing; clear what a crashed round left behind
        rep["purged"] = strip_world_news(store, older_than=STRIP_AFTER, since=STRIP_SINCE)
    use_wn = gs.news_store_worldnews and P.available(P.WORLDNEWS)
    if not (use_wn or (P.has_key(P.BENZINGA) and P.available(P.BENZINGA))):
        return rep
    eng = store.eng
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for exchange, symbol, name in stocks(store):
        if not use_wn and exchange != "US":
            continue
        last = N.last_sweep(eng, exchange, symbol)
        if last is not None and now - last < EVERY:
            continue
        start = (last - OVERLAP) if last else now - timedelta(days=FIRST_DAYS)
        name = name or (name_of(exchange, symbol) if name_of else "")
        rep["stocks"] += 1
        got = 0
        if exchange == "US" and P.has_key(P.BENZINGA) and P.available(P.BENZINGA):
            got += _one(store, P.BENZINGA, exchange, symbol, rep,
                        lambda: P.benzinga_news([symbol], start=start.date(), end=now.date()))
        if use_wn:
            used = N.points_since(eng, day, kind="sweep")
            why = (f"sweep allowance ({gs.news_sweep_points:.0f} points) used" if used + 1.5 > gs.news_sweep_points
                   else points_left_reason(store, gs.news_daily_points))
            if why:
                rep["skipped"].append(f"{exchange}:{symbol} ({why})")
            else:
                text = P.company_query(name, symbol)
                got += _one(store, P.WORLDNEWS, exchange, symbol, rep,
                            lambda: P.worldnews_search(text, start=start, end=now,
                                                       country="in" if exchange == "NSE" else "us",
                                                       number=PER_STOCK))
        rep["articles"] += got
    if rep["stocks"]:
        say(f"news sweep: {rep['stocks']} stocks, {rep['articles']} articles, {rep['points']:.1f} World News points"
            + (f"; skipped {', '.join(rep['skipped'][:5])}" if rep["skipped"] else "")
            + (f"; errors: {'; '.join(rep['errors'][:3])}" if rep["errors"] else ""))
    return rep


def _one(store: Store, provider: str, exchange: str, symbol: str, rep: dict, call) -> int:
    row = dict(kind="sweep", provider=provider, key=f"sweep {exchange}:{symbol} {provider}")
    try:
        page = call()
    except (P.NewsError, apis.ServiceDisabled) as e:
        N.log(store.eng, **row, points=0.0, ok=False, error=str(e)[:500])
        rep["errors"].append(f"{symbol}: {e}")
        return 0
    ids = N.save(store.eng, page.articles, (exchange, symbol))
    N.log(store.eng, **row, points=page.points, points_left=page.points_left, available=page.available,
          article_ids=ids, ok=True)
    rep["points"] += page.points
    return len(ids)
