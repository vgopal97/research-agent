"""Command line: `ra load ...` (writes), `ra tool ...` / `ra sql` / `ra catalog` (read-only), `ra check`."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date, timedelta
from pathlib import Path

from research_agent import db
from research_agent.market import checks, ingest
from research_agent.tools import ToolError, catalog_search, event_study, filings, price_stats, run_sql


def _date(s: str) -> date:
    return date.fromisoformat(s)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ra", description="Stock research agent: data layer and research tools")
    p.add_argument("--db", type=Path, default=db.DEFAULT_DB, help="DuckDB file (default: $RA_DB or data/market.duckdb)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="create the database and catalog")

    ld = sub.add_parser("load", help="run a load job")
    ld.add_argument("job", choices=["nse-equities", "nse-indices", "nifty500", "fx", "drivers", "all",
                                    "us-reference", "us-equities", "nasdaq100", "us-filings", "us-all",
                                    "fix-us-dividends", "nse-rights"])
    ld.add_argument("--symbols", help="comma-separated tickers for us-filings (default: Nasdaq-100 members)")
    ld.add_argument("--source", choices=["auto", "alpaca", "massive"], default="auto",
                    help="us-equities: price vendor (auto: Alpaca if its keys are set, Massive as backup)")
    ld.add_argument("--active-only", action="store_true", help="us-reference: skip delisted tickers")
    ld.add_argument("--start", type=_date, default=date.today() - timedelta(days=7))
    ld.add_argument("--end", type=_date, default=date.today())

    t = sub.add_parser("tool", help="run a research tool")
    tsub = t.add_subparsers(dest="tool", required=True)
    ps = tsub.add_parser("price_stats")
    ps.add_argument("symbol")
    ps.add_argument("--exchange", default="NSE", choices=["NSE", "US"])
    ps.add_argument("--start", required=True)
    ps.add_argument("--end", required=True)
    ps.add_argument("--benchmark")
    ps.add_argument("--as-of")
    es = tsub.add_parser("event_study")
    es.add_argument("symbol")
    es.add_argument("--exchange", default="NSE", choices=["NSE", "US"])
    es.add_argument("--events", help="comma-separated dates (YYYY-MM-DD) or timestamps")
    es.add_argument("--from-filings", help="US: use filings as events, e.g. 8-K:2.02 or 10-Q")
    es.add_argument("--pre", type=int, default=5)
    es.add_argument("--post", type=int, default=10)
    es.add_argument("--estimation-window", type=int, default=120)
    es.add_argument("--after-close", action="store_true")
    es.add_argument("--benchmark")
    es.add_argument("--as-of")

    fl = tsub.add_parser("filings")
    fl.add_argument("symbol")
    fl.add_argument("--forms", help="comma-separated, e.g. 8-K,10-Q")
    fl.add_argument("--items", help="8-K items, e.g. 2.02")
    fl.add_argument("--start")
    fl.add_argument("--end")
    fl.add_argument("--as-of")

    q = sub.add_parser("sql", help="read-only SQL (output capped)")
    q.add_argument("query")
    c = sub.add_parser("catalog", help="search the dataset catalog")
    c.add_argument("query")
    sub.add_parser("check", help="run data quality checks")
    dr = sub.add_parser("drop", help="run research drops (models per role: RA_LEAD_MODEL, RA_WORKER_MODEL, ...)")
    dr.add_argument("action", choices=["run", "run-pending"],
                    help="run: one topic's pending drop (requests one if none); run-pending: all active topics")
    dr.add_argument("--topic", type=int, help="topic id (for run)")
    dr.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")
    dr.add_argument("--out", type=Path, default=Path("data/drops"), help="folder for the rendered HTML")
    dr.add_argument("--as-of", help="research as of this date (backtests); default now")
    dr.add_argument("--no-email", action="store_true", help="don't email the drop or plan even if mail is set up")

    ml = sub.add_parser("mail", help="email: test the mailbox, read and answer replies, resend a drop")
    ml.add_argument("action", choices=["test", "poll", "send-drop"])
    ml.add_argument("--topic", type=int)
    ml.add_argument("--drop", type=int)
    ml.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")

    tk = sub.add_parser("tick", help="one scheduler pass: load data, find triggers, run due drops, read mail")
    tk.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")
    tk.add_argument("--out", type=Path, default=Path("data/drops"))
    tk.add_argument("--no-load", action="store_true", help="skip market data loads")
    tk.add_argument("--no-run", action="store_true", help="request drops but don't run them")
    tk.add_argument("--no-email", action="store_true")

    mn = sub.add_parser("maintain", help="hourly housekeeping: daily backup, log rotation, disk and scheduler health")
    mn.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")
    mn.add_argument("--backup-now", action="store_true", help="back up now, even if today's backup exists")
    mn.add_argument("--no-email", action="store_true")

    sc = sub.add_parser("service", aliases=["scheduler"],
                        help="background jobs: `ra tick` every 15 min and the dashboard, always on "
                             "(launchd on macOS, systemd on Linux / Raspberry Pi)")
    sc.add_argument("action", choices=["install", "uninstall", "status", "show"])
    sc.add_argument("--every", type=int, default=15, help="minutes between ticks")
    sc.add_argument("--no-web", action="store_true", help="scheduler only, no dashboard job")

    da = sub.add_parser("data", help="data requests, feeds, the data agent and the scout")
    da.add_argument("action", choices=["requests", "feeds", "request", "process", "run-feed", "approve", "disable",
                                       "scout"])
    da.add_argument("arg", nargs="?", help="feed name (run-feed/approve/disable), the data needed (request), "
                                           "or a question (scout)")
    da.add_argument("--topic", type=int)
    da.add_argument("--link", default="", help="request: how the data links to the topic's stocks")
    da.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")

    kg = sub.add_parser("graph", help="knowledge graph: refresh the backbone, place US companies, prune, look up")
    kg.add_argument("action", choices=["seed", "classify", "prune", "show", "archived", "restore", "screen", "pool",
                                       "terms"])
    kg.add_argument("arg", nargs="?", help="show: a name, or a company as EXCHANGE:SYMBOL; restore: a link number; "
                                             "screen, pool, terms: a stock as EXCHANGE:SYMBOL")
    kg.add_argument("--why", default="judged on claims narrower than the link", help="restore: the reason, for the log")
    kg.add_argument("--limit", type=int, default=300, help="classify: how many companies to read from SEC EDGAR")
    kg.add_argument("--offline", action="store_true", help="seed: use only what the market database holds")
    kg.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")
    lk = sub.add_parser("lookup", help="try the workers' web access: a search, or a page or PDF by URL")
    lk.add_argument("what", help="a question, or a URL")
    lk.add_argument("--sites", default="", help="search only these domains (comma-separated)")
    lk.add_argument("--find", default="", help="URL: show the passages around these words")
    lk.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")

    nw = sub.add_parser("news", help="news APIs: search by hand, run the daily sweep, or show usage")
    nw.add_argument("action", choices=["search", "sweep", "status", "purge-worldnews"])
    nw.add_argument("what", nargs="?", default="", help="search: EXCHANGE:SYMBOL (e.g. NSE:HDFCBANK) or theme words")
    nw.add_argument("--company", default="", help="search: name to search for instead of the looked-up one")
    nw.add_argument("--start", default="", help="search: YYYY-MM-DD")
    nw.add_argument("--end", default="", help="search: YYYY-MM-DD")
    nw.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")

    pr = sub.add_parser("prices", help="Upstox and Alpaca: test the keys, show live prices, check NSE history")
    pr.add_argument("action", choices=["test", "live", "check"],
                    help="test: try both sources; live: current prices; check: our NSE history against Upstox")
    pr.add_argument("symbols", nargs="?", default="", help="comma-separated (check: default the Nifty 500)")
    pr.add_argument("--exchange", default="NSE", choices=["NSE", "US"], help="live: which market")
    pr.add_argument("--start", type=_date, default=date.today() - timedelta(days=365))
    pr.add_argument("--end", type=_date, default=date.today())
    pr.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")

    mt = sub.add_parser("metrics", help="cost, quality and cache report from traces and the state DB")
    mt.add_argument("--days", type=int, default=30)
    mt.add_argument("--state-db", help="topic state database (default: $RA_STATE_DB or data/state.sqlite)")
    mt.add_argument("--json", action="store_true")

    w = sub.add_parser("web", help="admin dashboard for research topics (localhost)")
    w.add_argument("--state-db", default=None, help="topic state DB: SQLite path or SQLAlchemy URL "
                                                    "(default: $RA_STATE_DB or data/state.sqlite)")
    w.add_argument("--host", default=os.environ.get("RA_WEB_HOST", "0.0.0.0"),
                   help="address to listen on (default: $RA_WEB_HOST or 0.0.0.0, i.e. the WiFi/LAN IP too; "
                        "127.0.0.1 for this machine only)")
    w.add_argument("--port", type=int, default=int(os.environ.get("RA_WEB_PORT", "8765")))

    a = p.parse_args(argv)
    # Jobs write to data/logs/: give those lines a time and a source for the dashboard's log viewer.
    fmt = ("%(levelname)s %(message)s" if sys.stderr.isatty()
           else "%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format=fmt,
                        datefmt="%Y-%m-%d %H:%M:%S")
    for noisy in ("httpx", "httpcore"):   # their request lines carry full URLs, API keys included
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if a.cmd == "web":
        return _web(a)
    if a.cmd == "drop":
        return _drop(a)
    if a.cmd == "mail":
        return _mail(a)
    if a.cmd == "tick":
        return _tick(a)
    if a.cmd in ("service", "scheduler"):
        return _service(a)
    if a.cmd == "maintain":
        return _maintain(a)
    if a.cmd == "metrics":
        return _metrics(a)
    if a.cmd == "data":
        return _data(a)
    if a.cmd == "graph":
        return _graph(a)
    if a.cmd == "lookup":
        return _lookup(a)
    if a.cmd == "news":
        return _news(a)
    if a.cmd == "prices":
        return _prices(a)

    try:
        if a.cmd in ("init", "load", "check"):
            con = db.connect(a.db)
            if a.cmd == "init":
                print(f"database ready at {a.db}")
            elif a.cmd == "load":
                def filings_symbols():
                    if a.symbols:
                        return [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
                    rows = con.execute(
                        """SELECT DISTINCT i.value FROM index_members m JOIN security_ids i
                           ON i.security_id = m.security_id AND i.id_type = 'US'
                           WHERE m.index_name = 'Nasdaq-100' AND m.known_on =
                             (SELECT max(known_on) FROM index_members WHERE index_name = 'Nasdaq-100')""").fetchall()
                    if not rows:
                        raise ToolError("no --symbols and no Nasdaq-100 list; run `ra load nasdaq100` first")
                    return [r[0] for r in rows]

                jobs = {
                    "nse-equities": lambda: ingest.ingest_nse_equities(con, a.start, a.end),
                    "nse-indices": lambda: ingest.ingest_nse_indices(con, a.start, a.end),
                    "nifty500": lambda: ingest.ingest_nifty500(con),
                    "fx": lambda: ingest.ingest_fx(con),
                    "drivers": lambda: ingest.ingest_driver_series(con),
                    "us-reference": lambda: ingest.ingest_us_reference(con, include_delisted=not a.active_only),
                    "us-equities": lambda: {"auto": ingest.ingest_us_prices, "massive": ingest.ingest_us_equities,
                                            "alpaca": ingest.ingest_us_equities_alpaca}[a.source](con, a.start, a.end),
                    "fix-us-dividends": lambda: ingest.fix_us_dividends(con),
                    "nse-rights": lambda: ingest.fill_nse_rights(con),
                    "nasdaq100": lambda: ingest.ingest_nasdaq100(con),
                    "us-filings": lambda: ingest.ingest_us_filings(con, filings_symbols()),
                }
                groups = {"all": ["nse-equities", "nse-indices", "nifty500", "fx"],
                          "us-all": ["us-reference", "us-equities", "nasdaq100", "us-filings", "fx"]}
                for name in groups.get(a.job, [a.job]):
                    print(jobs[name]().summary())
            else:
                res = checks.run_checks(con)
                _print(res)
                return 0 if all(r["ok"] for r in res) else 1
            return 0

        if not Path(a.db).exists():
            print(f"no database at {a.db}; run `ra init` and `ra load` first", file=sys.stderr)
            return 2
        con = db.connect_readonly(a.db)
        if a.cmd == "tool" and a.tool == "price_stats":
            _print(price_stats(con, a.symbol, a.start, a.end, exchange=a.exchange, benchmark=a.benchmark,
                               as_of=a.as_of))
        elif a.cmd == "tool" and a.tool == "event_study":
            if a.from_filings:
                form, _, item = a.from_filings.partition(":")
                f = filings(con, a.symbol, forms=[form], items=[item] if item else None, as_of=a.as_of)
                events = [r["event"] for r in f["filings"]]
                exchange = "US"
            elif a.events:
                events, exchange = a.events.split(","), a.exchange
            else:
                raise ToolError("pass --events or --from-filings")
            _print(event_study(con, a.symbol, events, exchange=exchange, pre=a.pre, post=a.post,
                               estimation_window=a.estimation_window, after_close=a.after_close,
                               benchmark=a.benchmark, as_of=a.as_of))
        elif a.cmd == "tool" and a.tool == "filings":
            _print(filings(con, a.symbol, forms=a.forms.split(",") if a.forms else None,
                           items=a.items.split(",") if a.items else None, start=a.start, end=a.end,
                           as_of=a.as_of))
        elif a.cmd == "sql":
            _print(run_sql(con, a.query))
        elif a.cmd == "catalog":
            _print(catalog_search(con, a.query))
        return 0
    except (ToolError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _web(a) -> int:
    import secrets

    import uvicorn

    from research_agent.service import web_urls
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine
    from research_agent.web.app import create_app

    local = a.host in ("127.0.0.1", "localhost", "::1")
    pw = os.environ.get("RA_ADMIN_PASSWORD")
    if not pw:
        if not local:
            print("RA_ADMIN_PASSWORD is required when the dashboard is reachable on the network; set it in "
                  ".env (or use --host 127.0.0.1)", file=sys.stderr)
            return 2
        pw = secrets.token_urlsafe(12)
        print(f"RA_ADMIN_PASSWORD not set; using a one-time password for this run: {pw}")
    elif not local and len(pw) < 12:
        print("RA_ADMIN_PASSWORD must be at least 12 characters when the dashboard is on the network",
              file=sys.stderr)
        return 2
    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    print("admin dashboard (user: admin): " + "  ".join(web_urls(a.host, a.port)), flush=True)
    if not local:
        print("reachable from your network over plain http: use it on your home WiFi only", flush=True)
    uvicorn.run(create_app(store, pw, a.db), host=a.host, port=a.port, log_level="warning")
    return 0


def _tick(a) -> int:
    from research_agent.service import clock_synced

    if not clock_synced():
        print("clock not synced yet (just booted?); skipping this tick, the next one runs in a few minutes")
        return 0
    from research_agent.engine.llm import models_from_env
    from research_agent.mail.config import MailConfigError
    from research_agent.scheduler import TickLock, TickLocked, tick
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine

    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    try:
        models = models_from_env()
    except Exception as e:  # noqa: BLE001 - bad RA_*_MODEL value: still load data, poll nothing
        print(f"models not set up ({e}); drops and replies wait", file=sys.stderr)
        models = None
    try:
        mcfg, tr = (None, None) if a.no_email else _mail_setup(required=False)
    except MailConfigError as e:
        print(f"mail not set up: {e}", file=sys.stderr)
        mcfg, tr = None, None
    from datetime import datetime

    try:
        with TickLock(Path("data") / "tick.lock"):
            rep = tick(store, a.db, models=models, mcfg=mcfg, tr=tr, out_dir=a.out,
                       load_data=not a.no_load, run=not a.no_run)
    except TickLocked as e:
        print(e)
        return 0
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    for line in rep.lines:
        print(f"{stamp} {line}")
    for err in rep.errors:
        print(f"{stamp} error: {err}", file=sys.stderr)
    return 1 if rep.errors else 0


def _lookup(a) -> int:
    """One web_search or fetch_page by hand, with the same lists, cache, daily cap and log."""
    from research_agent.engine.budget import BudgetStop, UsageBudget
    from research_agent.engine.llm import LLM
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine
    from research_agent.webaccess.access import WebAccess

    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    gs = store.get_settings()
    topic = {"topic_id": None, "config": gs.default_topic.model_dump()}
    web = WebAccess.for_round(store, LLM(UsageBudget(store, None, gs)), topic, None)
    web.searches = web.fetches = 10**9          # no round here; the daily cap still applies
    try:
        if a.what.startswith(("http://", "https://")):
            out, _ = web.fetch(a.what, a.find, caller="cli")
        else:
            out = web.search(a.what, [s for s in a.sites.split(",") if s.strip()], caller="cli")
    except (ToolError, BudgetStop, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0


def _news(a) -> int:
    """news_search by hand (same caches, caps and log as the workers), the sweep, or today's usage."""
    from research_agent.health import apis
    from research_agent.news import store as N
    from research_agent.news import sweep
    from research_agent.news.access import NewsAccess
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine, utcnow

    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    con = db.connect_readonly(a.db) if Path(a.db).exists() else None
    name_of = sweep.name_lookup(con)

    try:
        if a.action == "sweep":
            rep = sweep.step(store, utcnow(), print, name_of=name_of)
            print(json.dumps(rep, indent=2, default=str))
            return 1 if rep["errors"] else 0
        if a.action == "purge-worldnews":     # their terms: delete what was stored before we stopped storing
            from research_agent.news import providers as NP
            from research_agent.news.access import strip_world_news

            n = N.purge_provider(store.eng, NP.WORLDNEWS, timedelta(0))
            m = strip_world_news(store, older_than=timedelta(0))
            print(f"deleted {n} saved World News articles; removed World News text from {m} evidence records")
            return 0
        if a.action == "status":
            day = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
            rows = N.rows(store.eng, day - timedelta(days=6))
            print(json.dumps({"saved": N.counts(store.eng),
                              "world_news_points_today": round(N.points_since(store.eng, day), 2),
                              "world_news_points_left_reported": N.last_points_left(store.eng, day),
                              "requests_7d": {p: sum(1 for r in rows if r["provider"] == p and not r["cached"])
                                              for p in ("worldnews", "benzinga")},
                              "errors_7d": [r["error"] for r in rows if not r["ok"]][-5:]}, indent=2))
            return 0
        gs = store.get_settings()
        topic = {"topic_id": None, "stocks": [], "config": gs.default_topic.model_dump()}
        news = NewsAccess.for_round(store, topic, None, name_of=name_of)
        if not news.enabled:
            print("error: no news API key set (WORLD_NEWS_API_KEY, BENZINGA_API_KEY)", file=sys.stderr)
            return 1
        news.searches = 10**6
        exch, _, sym = a.what.partition(":")
        args = ({"exchange": exch.upper(), "symbol": sym} if sym and exch.upper() in ("NSE", "US")
                else {"query": a.what})
        args.update({k: v for k, v in (("company", a.company), ("start", a.start), ("end", a.end)) if v})
        print(json.dumps(news.search(args, caller="cli"), indent=2, default=str))
        return 0
    except ToolError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        apis.flush()
        if con is not None:
            con.close()


def _prices(a) -> int:
    from research_agent.health import apis
    from research_agent.market import live
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine

    # Opening the store makes the calls count and the switches on Health > APIs apply.
    Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    try:
        if a.action == "test":
            rows = live.test_sources()
            for r in rows:
                print(f"{'ok  ' if r['ok'] else 'FAIL'} {r['source']}: {r['check']}: {r['detail']}")
            return 0 if all(r["ok"] for r in rows) else 1
        if not Path(a.db).exists():
            print(f"no database at {a.db}; run `ra init` and `ra load` first", file=sys.stderr)
            return 2
        con = db.connect_readonly(a.db)
        try:
            symbols = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
            if a.action == "live":
                _print(live.live_price(con, symbols, a.exchange))
                return 0
            if not symbols:
                symbols = [r[0] for r in con.execute(
                    """SELECT arg_max(i.value, i.last_seen) FROM index_members m JOIN security_ids i
                       ON i.security_id = m.security_id AND i.id_type = 'NSE' WHERE m.index_name = 'Nifty 500'
                       AND m.known_on = (SELECT max(known_on) FROM index_members WHERE index_name = 'Nifty 500')
                       GROUP BY m.security_id ORDER BY 1""").fetchall()]
            if not symbols:
                raise ToolError("give symbols, or run `ra load nifty500` first")
            out = live.check_history(con, symbols, a.start, a.end)
            _print(out)
            return 0 if out["checked"] and not out["problems"] else 1
        finally:
            con.close()
    except (ToolError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        apis.flush()


def _maintain(a) -> int:
    from research_agent.service import clock_synced

    if not clock_synced():
        print("clock not synced yet (just booted?); skipping, the next run is in an hour")
        return 0
    from research_agent.mail.config import MailConfigError
    from research_agent.maintain import maintain
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine

    state_db = a.state_db or DEFAULT_STATE_DB
    store = Store(make_engine(state_db)) if "://" in state_db or Path(state_db).exists() else None
    try:
        mcfg, tr = (None, None) if a.no_email else _mail_setup(required=False)
    except MailConfigError:
        mcfg, tr = None, None
    rep = maintain(Path.cwd().resolve(), a.db, state_db, store, mcfg=mcfg, tr=tr, force_backup=a.backup_now)
    from datetime import datetime

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    for line in rep.lines:
        print(f"{stamp} {line}")
    for p in rep.problems:
        print(f"{stamp} problem: {p}", file=sys.stderr)
    return 1 if rep.problems else 0


def _service(a) -> int:
    from research_agent import service as SV

    project = Path.cwd().resolve()
    if not (project / "src" / "research_agent").is_dir():
        print("run this from the project folder (the one with src/research_agent)", file=sys.stderr)
        return 2
    js = SV.jobs(every_min=a.every, web=not a.no_web)
    try:
        if a.action == "show":
            print(SV.show(js, project))
            return 0
        if a.action == "install":
            out = SV.install(js, project)
        elif a.action == "uninstall":
            out = SV.uninstall(SV.jobs(every_min=a.every, web=True))
        else:
            out = SV.status(js)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("\n".join(out))
    if a.action == "install" and not a.no_web:
        print("dashboard: " + "  ".join(SV.web_urls(os.environ.get("RA_WEB_HOST", "0.0.0.0"),
                                                    int(os.environ.get("RA_WEB_PORT", "8765")))))
    return 0


def _data(a) -> int:
    from research_agent.dataagent import service as DS
    from research_agent.engine.budget import UsageBudget
    from research_agent.engine.llm import LLM, models_from_env
    from research_agent.state.store import DEFAULT_STATE_DB, StateError, Store, make_engine

    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    gs = store.get_settings()

    def make_llm(tid):
        return LLM(UsageBudget(store, tid, gs, limit_usd=DS.JOB_LIMIT_USD), models=models_from_env())

    try:
        if a.action == "requests":
            for r in store.data_requests():
                print(f"R{r['request_id']:<4} {r['status']:<15} {r['scope'] or '-':<12} topic {r['topic_id']} "
                      f"{r['hypothesis_id'] or ''}: {r['need'][:90]}" + (f"\n       {r['detail'][:200]}"
                                                                         if r["detail"] else ""))
        elif a.action == "feeds":
            for f in store.feeds():
                sp = f["spec"]
                print(f"{f['name']:<28} {f['status']:<18} {sp['source']['kind']:<9} last ok {f['last_ok'] or '-'}"
                      + (f"\n    error: {f['last_error'][:200]}" if f["last_error"] else ""))
        elif a.action == "request":
            if a.topic is None or not a.arg:
                print("usage: ra data request --topic N \"data needed\" --link \"how it links to the stocks\"",
                      file=sys.stderr)
                return 2
            text, _ = DS.submit_request(store, store.get_topic(a.topic), None, set(), "admin", a.arg,
                                        a.link or "requested by the admin for all of the topic's stocks")
            print(text)
        elif a.action == "process":
            notes = DS.Notes()
            DS.classify_open(store, make_llm, notes)
            DS.process_requests(store, a.db, make_llm, notes)
            print("\n".join(notes.lines) or "nothing to do")
            if notes.approvals:
                from research_agent.mail.service import send_feed_approval

                mcfg, tr = _mail_setup(required=False)
                for fid in notes.approvals:
                    if mcfg:
                        send_feed_approval(store, tr, mcfg, fid)
                        print(f"approval request for feed {fid} emailed to the admin")
        elif a.action == "run-feed":
            ok, msg = DS.run_feed(store, a.db, store.feed(a.arg))
            print(msg)
            return 0 if ok else 1
        elif a.action == "approve":
            print(DS.approve_feed(store, a.db, store.feed(a.arg)["feed_id"]))
        elif a.action == "disable":
            store.set_feed_status(store.feed(a.arg)["feed_id"], "disabled")
            print(f"{a.arg} disabled")
        elif a.action == "scout":
            from research_agent.dataagent.scout import scout

            print(json.dumps(scout(make_llm(None), a.arg or ""), indent=1))
    except StateError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _graph(a) -> int:
    from research_agent.graph import seed, upkeep
    from research_agent.graph.core import Graph
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine

    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    if a.action == "seed":
        con = db.connect_readonly(a.db)
        try:
            _print(seed.seed(store, con, online=not a.offline))
        finally:
            con.close()
    elif a.action == "classify":
        _print(seed.classify_us(store, limit=a.limit))
    elif a.action in ("screen", "pool"):
        return _graph_links(a, store)
    elif a.action == "terms":
        from research_agent.graph import pool

        g = Graph(store)
        with g.eng.connect() as c:
            n = g._find(c, a.arg or "", "company")
        for t in pool.terms(store, n["node_id"]) if n else []:
            print(f"{t['status']:9}{t['term']}  [{t['mentions']} mentions in {t['filings']} reports, {t['ratio'] or 0:g}x usual]  "
                  + (t["why"] or f"-> {t['driver']} ({t['affects']}, {t['direction']}): \"{t['quote']}\""))
    elif a.action == "archived":
        for e in Graph(store).archived_links():
            print(f"{e['edge_id']}  {e['text']}: {e['why']}")
    elif a.action == "restore":
        print("proposed again: " + Graph(store).restore(int(a.arg), a.why))
    elif a.action == "prune":
        _print(upkeep.prune(store))
    else:
        _print(Graph(store).lookup(a.arg or ""))
    return 0


def _graph_links(a, store) -> int:
    """Run the price screen or the keyword pool for one stock now, and add what passes as proposed links."""
    from research_agent.engine.budget import UsageBudget
    from research_agent.engine.llm import LLM
    from research_agent.graph import pool, screen
    from research_agent.health import apis

    exchange, _, symbol = (a.arg or "").upper().partition(":")
    tid = next((t for e, s, t in screen.topic_stocks(store) if (e, s) == (exchange, symbol)), None)
    con = db.connect_readonly(a.db)
    try:
        if a.action == "screen":
            _print(screen.suggest(store, con, exchange, symbol, tid))
        else:
            llm = LLM(UsageBudget(store, tid, store.get_settings(), limit_usd=pool.JOB_LIMIT_USD))
            r = pool.build(store, con, llm, symbol, topic_id=tid, say=print)
            _print({"reports": r["reports"], "kept": len(r["kept"]), "rejected": len(r["rejected"]), "drivers": r["drivers"],
                    "links": r["links"], "cost_usd": round(llm.budget.cost, 4)})
    finally:
        con.close()
        apis.flush()
    return 0


def _metrics(a) -> int:
    from research_agent import metrics
    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine

    r = metrics.report(Store(make_engine(a.state_db or DEFAULT_STATE_DB)), days=a.days)
    print(json.dumps(r, indent=1, default=str) if a.json else metrics.as_text(r))
    return 0


def _mail_setup(required: bool):
    """(MailConfig, transport) or (None, None) when mail isn't configured and not required."""
    from research_agent.mail.config import MailConfig, MailConfigError
    from research_agent.mail.transport import SmtpImapTransport

    try:
        cfg = MailConfig.from_env()
    except MailConfigError as e:
        if required:
            raise
        print(f"note: {e}; drops are saved but not emailed")
        return None, None
    return cfg, SmtpImapTransport(cfg)


def _approve_timed_out(store) -> list[tuple[int, int]]:
    from research_agent.scheduler import approve_timed_out

    return approve_timed_out(store)


def _drop(a) -> int:
    from research_agent.engine.llm import models_from_env
    from research_agent.mail.config import MailConfigError
    from research_agent.scheduler import run_and_mail
    from research_agent.state.store import DEFAULT_STATE_DB, StateError, Store, make_engine

    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    if not Path(a.db).exists():
        print(f"no market database at {a.db}", file=sys.stderr)
        return 2
    todo: list[tuple[int, int]] = []
    if a.action == "run":
        if a.topic is None:
            print("--topic is required for `ra drop run`", file=sys.stderr)
            return 2
        open_ = [d for d in store.drops(a.topic) if d["status"] in ("pending", "approved")]
        try:
            did = open_[-1]["drop_id"] if open_ else store.request_drop(a.topic, trigger="admin", actor="cli")
        except StateError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        todo.append((a.topic, did))
    else:
        from research_agent.scheduler import runnable_drops

        _approve_timed_out(store)
        todo = runnable_drops(store)
    if not todo:
        print("no pending drops")
        return 0
    try:
        models = models_from_env()
    except Exception as e:  # noqa: BLE001 - bad RA_*_MODEL value
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        mcfg, tr = (None, None) if a.no_email else _mail_setup(required=False)
    except MailConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print("models: " + ", ".join(f"{role} {spec}" for role, spec in models.items()))
    con = db.connect_readonly(a.db)
    try:
        return run_and_mail(store, con, todo, models, mcfg, tr, a.out, as_of=a.as_of)
    finally:
        con.close()


def _mail(a) -> int:
    from research_agent.engine.budget import UsageBudget
    from research_agent.engine.llm import LLM, models_from_env
    from research_agent.mail import messages as M
    from research_agent.mail.config import MailConfigError
    from research_agent.mail.service import poll, send_drop
    from research_agent.mail.transport import TransportError
    from research_agent.state.store import DEFAULT_STATE_DB, StateError, Store, make_engine

    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    try:
        cfg, tr = _mail_setup(required=True)
        if a.action == "test":
            tr.send(M.build(cfg, to=cfg.admin, subject=M.admin_subject("Test email"),
                            text="Mail is set up. Replies to this address are read by `ra mail poll`."))
            print(f"test email sent to the admin address; reading the inbox: {len(tr.fetch_new())} unread")
        elif a.action == "send-drop":
            if a.topic is None or a.drop is None:
                print("--topic and --drop are required", file=sys.stderr)
                return 2
            r = send_drop(store, tr, cfg, a.topic, a.drop)
            print(f"sent to {len(r['sent'])}; already sent to {len(r['skipped'])}")
        else:  # poll
            models = models_from_env()
            gs = store.get_settings()
            from research_agent.scheduler import question_look_up

            con = db.connect_readonly(a.db) if Path(a.db).exists() else None
            try:
                res = poll(store, tr, cfg, lambda tid: LLM(UsageBudget(store, tid, gs), models=models),
                           question_look_up(store, con, models) if con is not None else None)
            finally:
                if con is not None:
                    con.close()
            for h in res.handled:
                print(f"mail {h['mail_id']}: {h['status']}" + (f" ({h['detail']})" if h["detail"] else ""))
            print(f"{len(res.handled)} message(s) handled")
    except (MailConfigError, TransportError, StateError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
