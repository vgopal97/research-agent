"""SEC EDGAR adapter: company filings as event dates (8-K, 10-Q, 10-K, 4, 13F...).

- Ticker -> CIK map: https://www.sec.gov/files/company_tickers_exchange.json
- Filings per company: https://data.sec.gov/submissions/CIK##########.json (most recent ~1,000)

SEC asks every automated client to send a User-Agent naming the client and a contact
email, and to stay under 10 requests a second. Set SEC_USER_AGENT, e.g.
"research-agent you@example.com"; nothing is fetched without it.

EDGAR's acceptanceDateTime carries a trailing "Z" but is US Eastern time; it is converted
to UTC here. Whether a filing came after the 16:00 close decides event day 0.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from research_agent.health import apis

TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
DOCUMENT_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{doc}"
ET = ZoneInfo("America/New_York")


class MissingUserAgent(RuntimeError):
    pass


class EdgarClient:
    def __init__(self, user_agent: str | None = None, max_per_sec: float = 5.0):
        ua = user_agent or os.environ.get("SEC_USER_AGENT")
        if not ua or "@" not in ua:
            raise MissingUserAgent('set SEC_USER_AGENT to "<app name> <contact email>" before loading EDGAR data')
        self.client = apis.client("edgar", headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"},
                                   timeout=30, follow_redirects=True)
        self.min_interval = 1.0 / max_per_sec
        self._last = 0.0

    def _fetch(self, url: str):
        for attempt in range(1, 4):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self.client.get(url)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 503) and attempt < 3:
                time.sleep(10 * attempt)
                continue
            r.raise_for_status()
            return r
        return None

    def _get(self, url: str) -> dict | None:
        r = self._fetch(url)
        return None if r is None else r.json()

    def tickers(self) -> dict | None:
        return self._get(TICKERS_URL)

    def document(self, cik: str, accession: str, doc: str) -> str | None:
        """A filing's main document, as HTML."""
        r = self._fetch(DOCUMENT_URL.format(cik=int(cik), folder=accession.replace("-", ""), doc=doc))
        return None if r is None else r.text

    def submissions(self, cik: str) -> dict | None:
        return self._get(SUBMISSIONS_URL.format(cik=str(cik).zfill(10)))


def parse_tickers(data: dict) -> pd.DataFrame:
    df = pd.DataFrame(data["data"], columns=data["fields"])
    df["cik"] = df["cik"].map(lambda x: str(int(x)).zfill(10))
    return df.rename(columns={"exchange": "sec_exchange"})


def _accepted_utc(s: str | None) -> datetime | None:
    if not s:
        return None
    ts = pd.Timestamp(s.replace("Z", ""))
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.tz_localize(ET).tz_convert("UTC").tz_localize(None).to_pydatetime()


def parse_submissions(data: dict) -> pd.DataFrame:
    """Recent filings -> accession, cik, form, filing_date, accepted_at (UTC), report_date, items, primary_doc."""
    rec = (data.get("filings") or {}).get("recent") or {}
    n = len(rec.get("accessionNumber", []))
    cik = str(data.get("cik", "")).zfill(10)

    def col(name):
        v = rec.get(name) or []
        return v if len(v) == n else [None] * n

    df = pd.DataFrame({
        "accession": col("accessionNumber"),
        "cik": cik,
        "form": col("form"),
        "filing_date": pd.to_datetime(pd.Series(col("filingDate")), errors="coerce").dt.date,
        "accepted_at": [_accepted_utc(x) for x in col("acceptanceDateTime")],
        "report_date": pd.to_datetime(pd.Series(col("reportDate")).replace("", None), errors="coerce").dt.date,
        "items": col("items"),
        "primary_doc": col("primaryDocument"),
    })
    return df.dropna(subset=["accession", "form", "filing_date"])
