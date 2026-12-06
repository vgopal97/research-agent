"""Synthetic NSE files with known properties, so tests check numbers against ground truth."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

UDIFF_COLS = ["TradDt", "BizDt", "Sgmt", "Src", "FinInstrmTp", "FinInstrmId", "ISIN", "TckrSymb", "SctySrs",
              "XpryDt", "FininstrmActlXpryDt", "StrkPric", "OptnTp", "FinInstrmNm", "OpnPric", "HghPric",
              "LwPric", "ClsPric", "LastPric", "PrvsClsgPric", "UndrlygPric", "SttlmPric", "OpnIntrst",
              "ChngInOpnIntrst", "TtlTradgVol", "TtlTrfVal", "TtlNbOfTxsExctd", "SsnId", "NewBrdLotQty",
              "Rmks", "Rsvd1", "Rsvd2", "Rsvd3", "Rsvd4"]

HOLIDAYS = {date(2024, 8, 15), date(2024, 10, 2), date(2024, 11, 1), date(2024, 12, 25)}


@dataclass
class Market:
    days: list[date]
    index: np.ndarray                       # Nifty 50 closes
    stocks: dict[str, dict] = field(default_factory=dict)   # symbol -> info
    rows: dict[date, list[dict]] = field(default_factory=dict)


def build_market(n_days: int = 320, seed: int = 7) -> Market:
    rng = np.random.default_rng(seed)
    days, d = [], date(2024, 7, 8)
    while len(days) < n_days:
        if d.weekday() < 5 and d not in HOLIDAYS:
            days.append(d)
        d += timedelta(days=1)
    rm = rng.normal(0.0004, 0.01, n_days)
    rm[0] = 0
    index = 22000 * np.cumprod(1 + rm)
    mkt = Market(days=days, index=index)

    # ALPHA: beta 1.2, +5% abnormal on event days, 1:2 split with ISIN change on day 200.
    events = [days[i] for i in (140, 160, 180, 220, 240, 260, 280, 300)]
    split_day = 200
    eps = rng.normal(0, 0.008, n_days)
    ra = 0.0001 + 1.2 * rm + eps
    for e in events:
        ra[days.index(e)] += 0.05
    ra[0] = 0
    true_alpha = 1000 * np.cumprod(1 + ra)          # split-adjusted to pre-split share count
    raw_alpha = true_alpha.copy()
    raw_alpha[split_day:] /= 2                      # post-split raw prices halve
    mkt.stocks["ALPHA"] = dict(events=events, split_day=split_day, adj=true_alpha / 2, raw=raw_alpha,
                               isin_old="INE000A01011", isin_new="INE000A01029")

    # BETA: beta 0.5, illiquid (skips every 7th day), no corporate actions.
    rb = 0.5 * rm + rng.normal(0, 0.012, n_days)
    rb[0] = 0
    beta_px = 250 * np.cumprod(1 + rb)
    traded = np.array([i % 7 != 3 for i in range(n_days)])
    mkt.stocks["BETA"] = dict(raw=beta_px, traded=traded, isin="INE000B01015")

    # GAMMA: 1:1 bonus on day 250 that is missing from the corporate-action list.
    rg = 0.9 * rm + rng.normal(0, 0.01, n_days)
    rg[0] = 0
    gamma = 400 * np.cumprod(1 + rg)
    gamma[250:] /= 2
    # DELTA: a genuine 30% crash on day 120, which must not be "adjusted" away.
    rd = 1.0 * rm + rng.normal(0, 0.01, n_days)
    rd[0] = 0
    rd[120] = -0.30
    delta = 600 * np.cumprod(1 + rd)
    mkt.stocks["GAMMA"] = dict(raw=gamma, bonus_day=250)
    mkt.stocks["DELTA"] = dict(raw=delta, crash_day=120)

    for i, day in enumerate(days):
        rows = []
        rows.append(_row(day, "INE000C01013", "GAMMA", "Gamma Foods Ltd", gamma[i], gamma[i - 1] if i else gamma[0]))
        rows.append(_row(day, "INE000D01011", "DELTA", "Delta Realty Ltd", delta[i], delta[i - 1] if i else delta[0]))
        # ALPHA
        isin = mkt.stocks["ALPHA"]["isin_old"] if i < split_day else mkt.stocks["ALPHA"]["isin_new"]
        prev = raw_alpha[i - 1] if i else raw_alpha[0]   # NSE does NOT restate prev close on ex-date
        rows.append(_row(day, isin, "ALPHA", "Alpha Industries Ltd", raw_alpha[i], prev))
        # BETA
        if traded[i]:
            j = i - 1
            while j > 0 and not traded[j]:
                j -= 1
            rows.append(_row(day, "INE000B01015", "BETA", "Beta Textiles Ltd", beta_px[i],
                             beta_px[j] if i else beta_px[0]))
        mkt.rows[day] = rows
    return mkt


def _row(day, isin, sym, name, close, prev):
    close = round(float(close), 2)
    return {"isin": isin, "symbol": sym, "name": name, "close": close, "prev": round(float(prev), 2),
            "open": close, "high": round(close * 1.01, 2), "low": round(close * 0.99, 2),
            "vol": 100000, "date": day}


def udiff_bytes(rows: list[dict], zipped: bool = True, extra_rows: list[dict] | None = None) -> bytes:
    recs = []
    for r in rows + (extra_rows or []):
        rec = dict.fromkeys(UDIFF_COLS, "")
        rec.update({
            "TradDt": r["date"].isoformat(), "BizDt": r["date"].isoformat(), "Sgmt": "CM", "Src": "NSE",
            "FinInstrmTp": r.get("type", "STK"), "FinInstrmId": "1", "ISIN": r["isin"], "TckrSymb": r["symbol"],
            "SctySrs": r.get("series", "EQ"), "FinInstrmNm": r["name"], "OpnPric": r["open"],
            "HghPric": r["high"], "LwPric": r["low"], "ClsPric": r["close"], "LastPric": r["close"],
            "PrvsClsgPric": r["prev"], "SttlmPric": r["close"], "TtlTradgVol": r["vol"],
            "TtlTrfVal": round(r["vol"] * r["close"], 2), "TtlNbOfTxsExctd": 1000, "SsnId": "F1",
            "NewBrdLotQty": 1,
        })
        recs.append(rec)
    csv = pd.DataFrame(recs, columns=UDIFF_COLS).to_csv(index=False).encode()
    if not zipped:
        return csv
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("BhavCopy_NSE_CM.csv", csv)
    return buf.getvalue()


def index_bytes(day: date, close: float) -> bytes:
    df = pd.DataFrame([{
        "Index Name": "Nifty 50", "Index Date": day.strftime("%d-%m-%Y"), "Open Index Value": round(close, 2),
        "High Index Value": round(close * 1.005, 2), "Low Index Value": round(close * 0.995, 2),
        "Closing Index Value": round(close, 2), "Points Change": 0, "Change(%)": 0, "Volume": 1,
        "Turnover (Rs. Cr.)": 1, "P/E": 22.5, "P/B": 3.9, "Div Yield": 1.2,
    }])
    return df.to_csv(index=False).encode()


class FakeClient:
    """Stands in for NSEClient, serving synthetic files."""

    def __init__(self, mkt: Market, skip: set[date] | None = None):
        self.mkt, self.skip = mkt, skip or set()
        self.overrides: dict[date, bytes] = {}

    def bhavcopy(self, d):
        if d in self.overrides:
            return self.overrides[d]
        if d not in self.mkt.rows or d in self.skip:
            return None
        return udiff_bytes(self.mkt.rows[d])

    def pr_archive(self, d):
        """PR zip with a Bc file listing ALPHA's split from 5 trading days before its ex-date."""
        if d not in self.mkt.rows or d in self.skip:
            return None
        i = self.mkt.days.index(d)
        sd = self.mkt.stocks["ALPHA"]["split_day"]
        ex = self.mkt.days[sd]
        lines = ["SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE"]
        if sd - 5 <= i <= sd:
            for series in ("BE", "EQ"):
                lines.append(f"{series},ALPHA,Alpha Industries Ltd,{ex:%d/%m/%Y}, , ,{ex:%d/%m/%Y}, , ,"
                             "FVSPLT FRM RS 10 TO RS 5   ")
        if i == 60:  # a listed bonus for BETA whose ex-date never shows in prices (postponed)
            lines.append(f"EQ,BETA,Beta Textiles Ltd,{self.mkt.days[64]:%d/%m/%Y}, , ,"
                         f"{self.mkt.days[64]:%d/%m/%Y}, , ,BONUS 1:1")
        if i == 30:
            lines.append(f"EQ,BETA,Beta Textiles Ltd,{self.mkt.days[33]:%d/%m/%Y}, , ,"
                         f"{self.mkt.days[33]:%d/%m/%Y}, , ,DIV - RS 4 PER SH       ")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(f"Bc{d:%d%m%y}.csv", "\n".join(lines) + "\n")
            zf.writestr(f"Pd{d:%d%m%y}.csv", "x\n")
        return buf.getvalue()

    def index_close(self, d):
        if d not in self.mkt.rows or d in self.skip:
            return None
        return index_bytes(d, self.mkt.index[self.mkt.days.index(d)])

    def nifty500(self):
        df = pd.DataFrame([
            {"Company Name": "Alpha Industries Ltd", "Industry": "Capital Goods", "Symbol": "ALPHA",
             "Series": "EQ", "ISIN Code": "INE000A01029"},
            {"Company Name": "Beta Textiles Ltd", "Industry": "Textiles", "Symbol": "BETA",
             "Series": "EQ", "ISIN Code": "INE000B01015"},
            {"Company Name": "Gamma Foods Ltd", "Industry": "FMCG", "Symbol": "GAMMA",
             "Series": "EQ", "ISIN Code": "INE000C01013"},
            {"Company Name": "Delta Realty Ltd", "Industry": "Realty", "Symbol": "DELTA",
             "Series": "EQ", "ISIN Code": "INE000D01011"},
        ])
        return df.to_csv(index=False).encode()
