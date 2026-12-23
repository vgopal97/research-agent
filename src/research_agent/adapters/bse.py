"""BSE adapter: the list of BSE-listed companies, read from the daily bhavcopy (free, official).

https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_YYYYMMDD_F_0000.CSV
Same UDiFF columns as NSE's. Only the listing is used (scrip code, ISIN, name), not prices.
"""

from __future__ import annotations

import io
from datetime import date, timedelta

import pandas as pd

from research_agent.health import apis

URL = "https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{ymd}_F_0000.CSV"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/"}


def parse_listing(data: bytes) -> pd.DataFrame:
    """One row per stock: isin, code (scrip code), symbol, name."""
    df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    out = pd.DataFrame({"isin": df["ISIN"].str.strip(), "code": df["FinInstrmId"].str.strip(),
                        "symbol": df["TckrSymb"].str.strip(), "name": df["FinInstrmNm"].str.strip()})
    return out[out["isin"] != ""].drop_duplicates("code").reset_index(drop=True)


def latest_listing(today: date, back: int = 7) -> pd.DataFrame | None:
    """The newest bhavcopy of the past week, or None if none is there."""
    with apis.client("bse", headers=HEADERS, timeout=30, follow_redirects=True) as c:
        for i in range(back + 1):
            d = today - timedelta(days=i)
            if d.weekday() >= 5:
                continue
            r = c.get(URL.format(ymd=d.strftime("%Y%m%d")))
            # a missing day can come back as a 200 with an HTML page
            if r.status_code == 200 and r.content[:6] == b"TradDt":
                return parse_listing(r.content)
            if r.status_code not in (200, 302, 403, 404):
                r.raise_for_status()
    return None
