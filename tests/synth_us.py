"""Synthetic US market served in Massive and EDGAR response shapes, with known answers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

US_HOLIDAYS = {date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18), date(2025, 5, 26), date(2025, 6, 19),
               date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27), date(2025, 12, 25)}
ET = ZoneInfo("America/New_York")


@dataclass
class USMarket:
    days: list[date]
    px: dict[str, np.ndarray] = field(default_factory=dict)        # raw closes by ticker
    live: dict[str, tuple[int, int]] = field(default_factory=dict)  # ticker-listing -> (first, last) day index
    reference: list[dict] = field(default_factory=list)
    splits: list[dict] = field(default_factory=list)
    dividends: list[dict] = field(default_factory=list)
    filings: dict[str, dict] = field(default_factory=dict)          # cik -> submissions json
    earnings_days: list[int] = field(default_factory=list)


def build_us(n_days: int = 260, seed: int = 11) -> USMarket:
    rng = np.random.default_rng(seed)
    days, d = [], date(2025, 1, 2)
    while len(days) < n_days:
        if d.weekday() < 5 and d not in US_HOLIDAYS:
            days.append(d)
        d += timedelta(days=1)
    m = USMarket(days=days)
    rm = rng.normal(0.0005, 0.012, n_days)
    rm[0] = 0
    m.px["QQQ"] = 480 * np.cumprod(1 + rm)
    m.px["SPY"] = 580 * np.cumprod(1 + 0.8 * rm + rng.normal(0, 0.003, n_days))

    # NVDA: beta 1.5, 10-for-1 split on day 180, +6% reaction the session after
    # each after-close earnings 8-K.
    r = 0.0003 + 1.5 * rm + rng.normal(0, 0.01, n_days)
    m.earnings_days = [60, 120, 190, 240]
    for k in m.earnings_days:
        r[k + 1] += 0.06
    r[0] = 0
    nv = 900 * np.cumprod(1 + r)
    nv[180:] /= 10
    m.px["NVDA"] = nv
    m.splits.append({"ticker": "NVDA", "execution_date": days[180].isoformat(), "split_from": 1, "split_to": 10,
                     "adjustment_type": "forward_split", "historical_adjustment_factor": 0.1})

    # CRSH: genuine -50% day on day 100 with no corporate action; must stay unadjusted.
    rc = 1.0 * rm + rng.normal(0, 0.015, n_days)
    rc[0] = 0
    rc[100] = -0.5
    m.px["CRSH"] = 50 * np.cumprod(1 + rc)

    # Ticker change: FBX becomes MTA on day 120, same FIGI.
    rf = 1.1 * rm + rng.normal(0, 0.01, n_days)
    rf[0] = 0
    m.px["FBX"] = m.px["MTA"] = 300 * np.cumprod(1 + rf)
    m.live["FBX"], m.live["MTA"] = (0, 119), (120, n_days - 1)

    # Ticker reuse: ZZZ (old company) delisted after day 99; a new ZZZ lists from day 150.
    m.px["ZZZ_OLD"] = 20 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
    m.px["ZZZ_NEW"] = 75 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
    m.live["ZZZ_OLD"], m.live["ZZZ_NEW"] = (0, 99), (150, n_days - 1)

    # A warrant that must be ignored.
    m.px["NVDAW"] = np.full(n_days, 1.5)

    m.dividends.append({"ticker": "SPY", "ex_dividend_date": days[50].isoformat(), "cash_amount": 1.74,
                        "currency": "USD", "declaration_date": days[40].isoformat(),
                        "record_date": days[50].isoformat(), "distribution_type": "recurring", "frequency": 4})

    m.reference = [
        _ref("QQQ", "Invesco QQQ Trust", "XNAS", "ETF", None, "BBG000BSWKH7"),
        _ref("SPY", "SPDR S&P 500 ETF Trust", "ARCX", "ETF", None, "BBG000BDTBL9"),
        _ref("NVDA", "NVIDIA Corp", "XNAS", "CS", "0001045810", "BBG000BBJQV0"),
        _ref("CRSH", "Crash Co", "XNAS", "CS", "0000000001", "BBG000CRSH01"),
        _ref("MTA", "Meta-ish Platforms", "XNAS", "CS", "0001326801", "BBG000MTA001"),
        _ref("FBX", "Facebook-ish Inc", "XNAS", "CS", "0001326801", "BBG000MTA001", active=False,
             delisted=days[119].isoformat() + "T00:00:00Z"),
        _ref("ZZZ", "Old Zed Inc", "XNYS", "CS", "0000000002", "BBG000ZZZOLD", active=False,
             delisted=days[99].isoformat() + "T00:00:00Z"),
        _ref("ZZZ", "New Zed Corp", "XNAS", "CS", "0000000003", "BBG000ZZZNEW"),
        _ref("NVDAW", "NVIDIA warrant", "XNAS", "WARRANT", None, None),
    ]
    # Earnings 8-Ks for NVDA, accepted 16:20 New York time (after the close).
    acc = [datetime.combine(days[k], datetime.min.time()).replace(hour=16, minute=20) for k in m.earnings_days]
    m.filings["0001045810"] = {
        "cik": "1045810", "name": "NVIDIA CORP",
        "filings": {"recent": {
            "accessionNumber": [f"0001045810-25-00000{i}" for i in range(len(acc))] + ["0001045810-25-000099"],
            "filingDate": [a.date().isoformat() for a in acc] + [days[30].isoformat()],
            "reportDate": [a.date().isoformat() for a in acc] + [days[30].isoformat()],
            # EDGAR quirk: Eastern time written with a trailing Z.
            "acceptanceDateTime": [a.strftime("%Y-%m-%dT%H:%M:%S.000Z") for a in acc]
                                  + [days[30].isoformat() + "T08:00:00.000Z"],
            "form": ["8-K"] * len(acc) + ["4"],
            "items": ["2.02,9.01"] * len(acc) + [""],
            "primaryDocument": ["x.htm"] * (len(acc) + 1),
        }},
    }
    return m


def _ref(t, name, ex, typ, cik, figi, active=True, delisted=None):
    return {"ticker": t, "name": name, "market": "stocks", "locale": "us", "primary_exchange": ex, "type": typ,
            "active": active, "currency_name": "usd", "cik": cik, "composite_figi": figi,
            "share_class_figi": figi, "delisted_utc": delisted}


class FakeMassive:
    def __init__(self, m: USMarket):
        self.m = m
        self.calls = 0

    def _listing_for(self, i):
        out = {}
        for key, arr in self.m.px.items():
            t = key.split("_")[0]
            lo, hi = self.m.live.get(key, (0, len(self.m.days) - 1))
            if lo <= i <= hi:
                out[t] = arr[i]
        return out

    def grouped_daily(self, d):
        self.calls += 1
        if d not in self.m.days:
            return None
        i = self.m.days.index(d)
        res = []
        for t, c in self._listing_for(i).items():
            c = round(float(c), 4)
            res.append({"T": t, "o": c, "h": round(c * 1.01, 4), "l": round(c * 0.99, 4), "c": c,
                        "v": 1_000_000, "vw": c, "n": 5000, "t": 0})
        return {"status": "OK", "resultsCount": len(res), "results": res}

    def tickers(self, active=True):
        return [r for r in self.m.reference if bool(r["active"]) == active]

    def splits(self, start, end):
        return [s for s in self.m.splits if start.isoformat() <= s["execution_date"] <= end.isoformat()]

    def dividends(self, start, end):
        return [s for s in self.m.dividends if start.isoformat() <= s["ex_dividend_date"] <= end.isoformat()]


class FakeEdgar:
    def __init__(self, m: USMarket):
        self.m = m

    def tickers(self):
        return {"fields": ["cik", "name", "ticker", "exchange"],
                "data": [[1045810, "NVIDIA CORP", "NVDA", "Nasdaq"]]}

    def submissions(self, cik):
        return self.m.filings.get(str(cik).zfill(10))
