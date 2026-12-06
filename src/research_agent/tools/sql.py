"""Read-only SQL over the market database, with output capped so summarising happens in SQL."""

from __future__ import annotations

import re

import duckdb

from research_agent.tools.common import ToolError, rnd

MAX_ROWS = 50
MAX_CHARS = 8000  # roughly 2,000 tokens

_ALLOWED_START = re.compile(r"^\s*(with|select|from|describe|show|summarize|pivot|unpivot|explain)\b", re.I)


def run_sql(con: duckdb.DuckDBPyConnection, query: str, max_rows: int = MAX_ROWS) -> dict:
    """Run one read-only query. `con` must come from db.connect_readonly(); the statement
    filter here is only a first line of defence and a clearer error message."""
    q = query.strip().rstrip(";")
    if ";" in q:
        raise ToolError("one statement at a time")
    if not _ALLOWED_START.match(q):
        raise ToolError("only SELECT / WITH / DESCRIBE / SHOW / SUMMARIZE queries are allowed")
    cur = con.cursor()  # own cursor so an unfinished result never blocks the shared connection
    try:
        cur.execute(q)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(max_rows + 1)
    except duckdb.Error as e:
        raise ToolError(f"query failed: {e}") from e
    finally:
        cur.close()
    truncated = len(rows) > max_rows
    rows = rows[:max_rows]
    data = [[rnd(v, 6) for v in r] for r in rows]
    out = {"tool": "sql", "columns": cols, "rows": data, "row_count": len(data), "truncated": truncated}
    text = repr(data)
    while len(text) > MAX_CHARS and len(data) > 1:
        data = data[: max(1, len(data) // 2)]
        text = repr(data)
        out.update(rows=data, row_count=len(data), truncated=True)
    if truncated or out["truncated"]:
        out["note"] = (f"output capped at {out['row_count']} rows; aggregate in SQL "
                       f"(GROUP BY, window functions, LIMIT) instead of reading raw rows")
    return out
