"""Command line: `ra load ...` (writes), `ra tool ...` / `ra sql` / `ra catalog` (read-only), `ra check`."""

from __future__ import annotations

import argparse
import json
import logging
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
    ld.add_argument("job", choices=["nse-equities", "nse-indices", "nifty500", "fx", "all",
                                    "us-reference", "us-equities", "nasdaq100", "us-filings", "us-all"])
    ld.add_argument("--symbols", help="comma-separated tickers for us-filings (default: Nasdaq-100 members)")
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

    w = sub.add_parser("web", help="admin dashboard for research topics (localhost)")
    w.add_argument("--state-db", default=None, help="topic state DB: SQLite path or SQLAlchemy URL "
                                                    "(default: $RA_STATE_DB or data/state.sqlite)")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8765)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if a.cmd == "web":
        return _web(a)
    if a.cmd == "drop":
        return _drop(a)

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
                    "us-reference": lambda: ingest.ingest_us_reference(con, include_delisted=not a.active_only),
                    "us-equities": lambda: ingest.ingest_us_equities(con, a.start, a.end),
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
    import os
    import secrets

    import uvicorn

    from research_agent.state.store import DEFAULT_STATE_DB, Store, make_engine
    from research_agent.web.app import create_app

    pw = os.environ.get("RA_ADMIN_PASSWORD")
    if not pw:
        pw = secrets.token_urlsafe(12)
        print(f"RA_ADMIN_PASSWORD not set; using a one-time password for this run: {pw}")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"warning: listening on {a.host}, reachable from other machines", file=sys.stderr)
    store = Store(make_engine(a.state_db or DEFAULT_STATE_DB))
    print(f"admin dashboard on http://{a.host}:{a.port}  (user: admin)")
    uvicorn.run(create_app(store, pw, a.db), host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def _drop(a) -> int:
    from research_agent.engine.budget import DropBudget
    from research_agent.engine.drop import run_drop
    from research_agent.engine.llm import LLM, models_from_env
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
        pending = [d for d in store.drops(a.topic) if d["status"] == "pending"]
        try:
            did = pending[-1]["drop_id"] if pending else store.request_drop(a.topic, trigger="admin", actor="cli")
        except StateError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        todo.append((a.topic, did))
    else:
        for t in store.list_topics():
            if store.can_run(t["topic_id"]):
                todo += [(t["topic_id"], d["drop_id"]) for d in store.drops(t["topic_id"]) if d["status"] == "pending"]
    if not todo:
        print("no pending drops")
        return 0
    try:
        models = models_from_env()
    except Exception as e:  # noqa: BLE001 - bad RA_*_MODEL value
        print(f"error: {e}", file=sys.stderr)
        return 2
    print("models: " + ", ".join(f"{role} {spec}" for role, spec in models.items()))
    con = db.connect_readonly(a.db)
    rc = 0
    for tid, did in todo:
        t = store.get_topic(tid)
        from research_agent.state.config import TopicConfig

        budget = DropBudget(store, tid, did, TopicConfig.model_validate(t["config"]), store.get_settings())
        llm = LLM(budget, models=models)
        print(f"topic {tid} drop {did}: running")
        run_drop(store, llm, con, tid, did, out_dir=a.out, as_of=a.as_of)
        d = store.get_drop(tid, did)
        print(f"topic {tid} drop {did}: {d['status']} · ${d['cost_usd']:.2f} · {d['tokens']:,} tokens"
              + (f" · {d['error']}" if d["error"] else "")
              + (f" · {a.out / f'topic{tid}-drop{did}.html'}" if d["status"] == "done" else ""))
        rc = rc or (0 if d["status"] == "done" else 1)
    return rc
