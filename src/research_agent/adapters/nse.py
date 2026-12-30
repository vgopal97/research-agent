"""NSE adapter: fetch NSE archive files and parse them into the shared format.

Sources (free, official):
- CM bhavcopy, UDiFF format (July 2024 onward):
  https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip
- CM bhavcopy, legacy format (before July 2024):
  https://nsearchives.nseindia.com/content/historical/EQUITIES/YYYY/MON/cmDDMONYYYYbhav.csv.zip
- Daily PR archive (its Bc file lists corporate actions with ex-dates and ratios):
  https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr/PRDDMMYY.zip
- All-index daily close: https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv
- Nifty 500 constituents: https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv

Parsing is pure (bytes in, DataFrame out) so it is tested without the network.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from datetime import date, datetime, timedelta

import httpx
import pandas as pd

from research_agent.health import apis

log = logging.getLogger(__name__)

EXCHANGE = "NSE"
CURRENCY = "INR"
ARCHIVES = "https://nsearchives.nseindia.com"
BHAVCOPY_URL = ARCHIVES + "/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
LEGACY_BHAVCOPY_URL = ARCHIVES + "/content/historical/EQUITIES/{yyyy}/{mon}/cm{dd}{mon}{yyyy}bhav.csv.zip"
UDIFF_START = date(2024, 7, 8)
PR_URL = ARCHIVES + "/archives/equities/bhavcopy/pr/PR{dmy2}.zip"
INDEX_CLOSE_URL = ARCHIVES + "/content/indices/ind_close_all_{dmy}.csv"
NIFTY500_URL = ARCHIVES + "/content/indices/ind_nifty500list.csv"
TOTAL_MARKET_URL = ARCHIVES + "/content/indices/ind_niftytotalmarket_list.csv"   # ~750 stocks, with industry

# Equity series in order of preference when a stock trades in several on one day.
SERIES_PREFERENCE = ["EQ", "BE", "BZ", "SM", "ST", "SZ"]
# Bhavcopy is published in the evening IST; assume it is known by 19:30 IST (14:00 UTC).
PUBLISH_UTC_HOUR = 14


def publish_time(d: date) -> datetime:
    return datetime.combine(d, datetime.min.time()) + timedelta(hours=PUBLISH_UTC_HOUR)


# ---------------------------------------------------------------------------- parsing

def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
            data = zf.read(name)
    df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", ""), errors="coerce")


def parse_bhavcopy(data: bytes) -> pd.DataFrame:
    """CM bhavcopy (UDiFF or legacy) -> shared equity EOD format, one series per ISIN."""
    raw = _read_csv_bytes(data)
    if "TradDt" not in raw.columns:
        return _parse_legacy_bhavcopy(raw)
    raw = raw[(raw["FinInstrmTp"].str.strip() == "STK") & (raw["SctySrs"].str.strip().isin(SERIES_PREFERENCE))]
    df = pd.DataFrame({
        "isin": raw["ISIN"].str.strip(),
        "symbol": raw["TckrSymb"].str.strip(),
        "name": raw["FinInstrmNm"].str.strip(),
        "series": raw["SctySrs"].str.strip(),
        "trade_date": pd.to_datetime(raw["TradDt"].str.strip()).dt.date,
        "open": _num(raw["OpnPric"]),
        "high": _num(raw["HghPric"]),
        "low": _num(raw["LwPric"]),
        "close": _num(raw["ClsPric"]),
        "prev_close": _num(raw["PrvsClsgPric"]),
        "volume": _num(raw["TtlTradgVol"]),
        "turnover": _num(raw["TtlTrfVal"]),
        "trades": _num(raw["TtlNbOfTxsExctd"]),
        "currency": CURRENCY,
    })
    return _one_series_per_isin(df)


def _parse_legacy_bhavcopy(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw[raw["SERIES"].str.strip().isin(SERIES_PREFERENCE)]
    df = pd.DataFrame({
        "isin": raw["ISIN"].str.strip(),
        "symbol": raw["SYMBOL"].str.strip(),
        "name": raw["SYMBOL"].str.strip(),
        "series": raw["SERIES"].str.strip(),
        "trade_date": pd.to_datetime(raw["TIMESTAMP"].str.strip(), format="%d-%b-%Y").dt.date,
        "open": _num(raw["OPEN"]),
        "high": _num(raw["HIGH"]),
        "low": _num(raw["LOW"]),
        "close": _num(raw["CLOSE"]),
        "prev_close": _num(raw["PREVCLOSE"]),
        "volume": _num(raw["TOTTRDQTY"]),
        "turnover": _num(raw["TOTTRDVAL"]),
        "trades": _num(raw["TOTALTRADES"]) if "TOTALTRADES" in raw else pd.NA,
        "currency": CURRENCY,
    })
    return _one_series_per_isin(df)


# Rights entitlements trade as separate short-lived symbols (e.g. ABC-RE, ABC-RE2); they are
# not shares, so they are kept out of the stock universe.
RIGHTS_ENTITLEMENT = r"-RE\d*$"


def _one_series_per_isin(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["symbol"].str.contains(RIGHTS_ENTITLEMENT, regex=True)]
    rank = df["series"].map({s: i for i, s in enumerate(SERIES_PREFERENCE)})
    df = df.assign(_r=rank).sort_values(["isin", "_r"]).drop_duplicates("isin").drop(columns="_r")
    df = df.rename(columns={"isin": "key"}).assign(key_type="ISIN")
    return df.reset_index(drop=True)


def parse_index_close(data: bytes) -> pd.DataFrame:
    raw = _read_csv_bytes(data)
    return pd.DataFrame({
        "index_name": raw["Index Name"].str.strip(),
        "trade_date": pd.to_datetime(raw["Index Date"].str.strip(), format="%d-%m-%Y").dt.date,
        "open": _num(raw["Open Index Value"]),
        "high": _num(raw["High Index Value"]),
        "low": _num(raw["Low Index Value"]),
        "close": _num(raw["Closing Index Value"]),
        "pe": _num(raw["P/E"]),
        "pb": _num(raw["P/B"]),
        "div_yield": _num(raw["Div Yield"]),
    })


def parse_index_constituents(data: bytes) -> pd.DataFrame:
    raw = _read_csv_bytes(data)
    return pd.DataFrame({
        "isin": raw["ISIN Code"].str.strip(),
        "symbol": raw["Symbol"].str.strip(),
        "name": raw["Company Name"].str.strip(),
        "industry": raw["Industry"].str.strip(),
    })


def _face_values(data: bytes) -> dict[str, float]:
    """mcap file from the daily PR zip -> face value in rupees by symbol, for shares."""
    raw = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    raw.columns = [c.strip() for c in raw.columns]
    if not {"Symbol", "Series", "Face Value(Rs.)"} <= set(raw.columns):
        log.warning("market-cap file has no face values; columns: %s", list(raw.columns))
        return {}
    raw = raw[raw["Series"].str.strip().isin(SERIES_PREFERENCE)]
    face = _num(raw["Face Value(Rs.)"])
    return {s: f for s, f in zip(raw["Symbol"].str.strip(), face) if f > 0}


def parse_pr_corporate_actions(data: bytes) -> pd.DataFrame:
    """Bc file from the daily PR zip -> symbol, ex_date, record_date, purpose, face_value.

    face_value (needed for the price of a rights issue) is that day's, from the zip's mcap file.

    Each action is listed once per series (EQ, BE, ...) and for several days before
    its ex-date; duplicates are dropped here and by the loader. Dates are DD/MM/YYYY in files
    up to October 2025 and YYYY-MM-DD after. Raises ValueError when most ex-dates are in
    neither format, so another change can't pass as a day without actions.
    """
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if n.split("/")[-1].lower().startswith("bc") and n.lower().endswith(".csv")]
        if not names:
            return pd.DataFrame(columns=["symbol", "ex_date", "record_date", "purpose"])
        raw = pd.read_csv(io.BytesIO(zf.read(names[0])), dtype=str, keep_default_na=False)
        mcap = [n for n in zf.namelist() if n.split("/")[-1].lower().startswith("mcap") and n.lower().endswith(".csv")]
        faces = _face_values(zf.read(mcap[0])) if mcap else {}
    raw.columns = [c.strip() for c in raw.columns]

    def dt(col):
        text = raw[col].str.strip()
        old = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
        return old.fillna(pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")).dt.date

    df = pd.DataFrame({
        "symbol": raw["SYMBOL"].str.strip(),
        "ex_date": dt("EX_DT"),
        "record_date": dt("RECORD_DT") if "RECORD_DT" in raw else None,
        "purpose": raw["PURPOSE"].str.strip(),
    })
    df["face_value"] = df["symbol"].map(faces).astype(float)
    given = raw["EX_DT"].str.strip() != ""
    unread = raw.loc[given & df["ex_date"].isna(), "EX_DT"]
    if len(unread) > given.sum() / 2:
        raise ValueError(f"corporate-action file: {len(unread)} of {given.sum()} ex-dates unreadable, "
                         f"e.g. {unread.iloc[0]!r}")
    df = df.dropna(subset=["ex_date"])
    df = df[df["symbol"] != ""]
    return df.drop_duplicates(["symbol", "ex_date", "purpose"]).reset_index(drop=True)


# ---------------------------------------------------------------------------- fetching

class NSEClient:
    """Polite fetcher for NSE archive files. Returns None for days with no file (holidays)."""

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "Accept": "*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }

    def __init__(self, pause: float = 0.6, retries: int = 3, timeout: float = 30.0):
        self.pause, self.retries = pause, retries
        self.client = apis.client("nse", headers=self.HEADERS, timeout=timeout, follow_redirects=True)
        self._warmed = False

    def _warm(self) -> None:
        if not self._warmed:
            try:
                self.client.get("https://www.nseindia.com/")
            except httpx.HTTPError as e:  # archives often work without cookies
                log.debug("warm-up failed: %s", e)
            self._warmed = True

    def get(self, url: str) -> bytes | None:
        self._warm()
        for attempt in range(1, self.retries + 1):
            try:
                r = self.client.get(url)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                time.sleep(self.pause)
                return r.content
            except httpx.HTTPError as e:
                if attempt == self.retries:
                    raise
                log.warning("fetch failed (%s), retry %d: %s", e, attempt, url)
                time.sleep(2 ** attempt)
        return None

    def bhavcopy(self, d: date) -> bytes | None:
        if d >= UDIFF_START:
            return self.get(BHAVCOPY_URL.format(ymd=d.strftime("%Y%m%d")))
        mon = d.strftime("%b").upper()
        return self.get(LEGACY_BHAVCOPY_URL.format(yyyy=d.year, mon=mon, dd=d.strftime("%d")))

    def pr_archive(self, d: date) -> bytes | None:
        return self.get(PR_URL.format(dmy2=d.strftime("%d%m%y")))

    def index_close(self, d: date) -> bytes | None:
        return self.get(INDEX_CLOSE_URL.format(dmy=d.strftime("%d%m%Y")))

    def nifty500(self) -> bytes | None:
        return self.get(NIFTY500_URL)

    def total_market(self) -> bytes | None:
        return self.get(TOTAL_MARKET_URL)


def calendar_days(start: date, end: date):
    """Every date, weekends too: NSE holds some sessions on a Saturday or Sunday (Budget day, Diwali
    trading, disaster-recovery drills). A day without a file is a holiday."""
    for i in range((end - start).days + 1):
        yield start + timedelta(days=i)
