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
from research_agent.tools import ToolError, catalog_search, event_study, price_stats, run_sql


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
    ld.add_argument("job", choices=["nse-equities", "nse-indices", "nifty500", "fx", "all"])
    ld.add_argument("--start", type=_date, default=date.today() - timedelta(days=7))
    ld.add_argument("--end", type=_date, default=date.today())

    t = sub.add_parser("tool", help="run a research tool")
    tsub = t.add_subparsers(dest="tool", required=True)
    ps = tsub.add_parser("price_stats")
    ps.add_argument("symbol")
    ps.add_argument("--start", required=True)
    ps.add_argument("--end", required=True)
    ps.add_argument("--benchmark")
    ps.add_argument("--as-of")
    es = tsub.add_parser("event_study")
    es.add_argument("symbol")
    es.add_argument("--events", required=True, help="comma-separated dates YYYY-MM-DD")
    es.add_argument("--pre", type=int, default=5)
    es.add_argument("--post", type=int, default=10)
    es.add_argument("--estimation-window", type=int, default=120)
    es.add_argument("--after-close", action="store_true")
    es.add_argument("--benchmark")
    es.add_argument("--as-of")

    q = sub.add_parser("sql", help="read-only SQL (output capped)")
    q.add_argument("query")
    c = sub.add_parser("catalog", help="search the dataset catalog")
    c.add_argument("query")
    sub.add_parser("check", help="run data quality checks")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    try:
        if a.cmd in ("init", "load", "check"):
            con = db.connect(a.db)
            if a.cmd == "init":
                print(f"database ready at {a.db}")
            elif a.cmd == "load":
                jobs = {
                    "nse-equities": lambda: ingest.ingest_nse_equities(con, a.start, a.end),
                    "nse-indices": lambda: ingest.ingest_nse_indices(con, a.start, a.end),
                    "nifty500": lambda: ingest.ingest_nifty500(con),
                    "fx": lambda: ingest.ingest_fx(con),
                }
                for name in (list(jobs) if a.job == "all" else [a.job]):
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
            _print(price_stats(con, a.symbol, a.start, a.end, benchmark=a.benchmark, as_of=a.as_of))
        elif a.cmd == "tool" and a.tool == "event_study":
            _print(event_study(con, a.symbol, a.events.split(","), pre=a.pre, post=a.post,
                               estimation_window=a.estimation_window, after_close=a.after_close,
                               benchmark=a.benchmark, as_of=a.as_of))
        elif a.cmd == "sql":
            _print(run_sql(con, a.query))
        elif a.cmd == "catalog":
            _print(catalog_search(con, a.query))
        return 0
    except ToolError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
