"""filings: SEC filings for a US stock, ready to use as event_study events."""

from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

from research_agent import markets
from research_agent.tools.common import ToolError, resolve, to_asof, to_date

MAX_ROWS = 50
ET = ZoneInfo("America/New_York")


def from_edgar(con, security_id: int, symbol: str) -> pd.DataFrame:
    """A company's recent filings straight from EDGAR, for a stock the daily load doesn't cover yet."""
    import httpx

    from research_agent.adapters import edgar

    try:
        client = edgar.EdgarClient()
        row = con.execute("SELECT value FROM security_ids WHERE security_id = ? AND id_type = 'CIK'",
                          [security_id]).fetchone()
        cik = row[0] if row else None
        if cik is None:
            t = client.tickers()
            m = edgar.parse_tickers(t) if t else pd.DataFrame(columns=["ticker", "cik"])
            cik = next(iter(m.loc[m["ticker"] == symbol, "cik"]), None)
        data = client.submissions(cik) if cik else None
    except (edgar.MissingUserAgent, httpx.HTTPError) as e:
        raise ToolError(f"no filings loaded for {symbol}, and EDGAR can't be read now ({e.__class__.__name__})") from None
    if not data:
        raise ToolError(f"EDGAR lists no filings under {symbol} (funds file under their trust, not their ticker)")
    df = edgar.parse_submissions(data)
    df["known_on"] = [pd.Timestamp(r.accepted_at) if pd.notna(r.accepted_at)
                      else pd.Timestamp(r.filing_date) + pd.Timedelta(hours=23, minutes=59, seconds=59)
                      for r in df.itertuples()]
    return df


def filings(con, symbol: str, forms: list[str] | None = None, items: list[str] | None = None,
            start=None, end=None, as_of=None, fetch=None) -> dict:
    """Filings known at as_of. `items` filters 8-K items, e.g. ["2.02"] for results announcements.
    Each row's `event` (UTC timestamp) can be passed straight to event_study, which moves
    filings accepted after the 16:00 New York close to the next session.
    fetch(con, security_id, symbol) gets the list from EDGAR for a stock we hold no filings for."""
    asof = to_asof(as_of)
    sid, sym, name = resolve(con, symbol, "US")
    q = ["SELECT form, filing_date, accepted_at, report_date, items, accession FROM filings "
         "WHERE security_id = ? AND known_on <= ?"]
    params: list = [sid, asof]
    if forms:
        q.append("AND form IN (" + ",".join("?" * len(forms)) + ")")
        params += [f.upper() for f in forms]
    if start:
        q.append("AND filing_date >= ?")
        params.append(to_date(start))
    if end:
        q.append("AND filing_date <= ?")
        params.append(to_date(end))
    df = con.execute(" ".join(q) + " ORDER BY filing_date DESC", params).df()
    if df.empty and not con.execute("SELECT count(*) FROM filings WHERE security_id = ?", [sid]).fetchall()[0][0]:
        if fetch is None:
            raise ToolError(f"no filings loaded for {sym}; run `ra load us-filings --symbols {sym}`")
        df = fetch(con, sid, sym)
        df = df[df["known_on"] <= pd.Timestamp(asof)]
        if forms:
            df = df[df["form"].isin([f.upper() for f in forms])]
        if start:
            df = df[df["filing_date"] >= to_date(start)]
        if end:
            df = df[df["filing_date"] <= to_date(end)]
        df = df.sort_values("filing_date", ascending=False)
    if items:
        want = set(items)
        df = df[df["items"].fillna("").map(lambda s: bool(want & set(x.strip() for x in s.split(","))))]
    close = markets.get("US")["close"]
    rows = []
    for r in df.itertuples(index=False):
        acc = pd.Timestamp(r.accepted_at) if pd.notna(r.accepted_at) else None
        local = acc.tz_localize("UTC").tz_convert(ET) if acc is not None else None
        rows.append({
            "form": r.form, "filing_date": str(pd.Timestamp(r.filing_date).date()),
            "accepted_et": local.strftime("%Y-%m-%d %H:%M") if local is not None else None,
            "after_close": bool(local.time() >= close) if local is not None else None,
            "report_date": str(pd.Timestamp(r.report_date).date()) if pd.notna(r.report_date) else None,
            "items": r.items, "accession": r.accession,
            "event": (acc.tz_localize("UTC").isoformat() if acc is not None
                      else str(pd.Timestamp(r.filing_date).date())),
        })
    return {"tool": "filings", "security": {"symbol": sym, "name": name, "security_id": sid},
            "as_of": str(asof), "count": len(rows), "filings": rows[:MAX_ROWS],
            "truncated": len(rows) > MAX_ROWS}
