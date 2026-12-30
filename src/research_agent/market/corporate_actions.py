"""Corporate actions and the price-adjustment factors derived from them.

Primary source: the exchange's corporate-action list (NSE: the Bc file in the daily PR
archive), which names each action with its ex-date and ratio. Fallback: a large overnight
gap that snaps to a common split/bonus ratio, recorded as ``gap_inferred`` so it is never
mistaken for exchange data. Data checks flag big moves neither source explains.

Adjusted price on day d = raw price x product of factors for ex_date > d.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from research_agent import markets
from research_agent.db import run_many, utcnow

# Preference when several sources give a factor for the same ex-date (lower wins).
SOURCE_RANK = {"manual": 0, "nse_bc": 1, "massive": 1, "demerger": 2, "gap_inferred": 3}

# Ratios that splits, bonuses and consolidations actually produce in practice.
COMMON_FACTORS = sorted({1 / 10, 1 / 5, 1 / 4, 1 / 3, 2 / 5, 1 / 2, 3 / 5, 2 / 3, 3 / 4, 2.0, 5.0, 10.0})
INFER_MIN_LOG_MOVE = 0.25     # only gaps bigger than ~22% down / 28% up are considered
INFER_LOG_TOL = 0.04          # observed ratio must be within ~4% of a common factor
INFER_LOG_TOL_ISIN = 0.08     # looser when the ISIN changed that day (strong sign of a split)
MAX_UNEXPLAINED_WEEKDAYS = 3
SAME_SPLIT_DAYS = 7           # the same ratio this close together is one split, listed under two dates

_NUM = r"(\d+(?:\.\d+)?)"
_RS = r"(?:RS|RE|INR)\.?\s*"
RE_BONUS = re.compile(r"BONUS\s*(?:ISSUE)?\s*" + _NUM + r"\s*:\s*" + _NUM)
RE_SPLIT = re.compile(r"(?:F\.?\s*V\.?|FACE\s*VALUE)\s*(?:SPLT|SPLIT|SUB)\D*?" + _RS + _NUM
                      + r".*?\bTO\s*" + _RS + _NUM)
RE_CONSOL = re.compile(r"(?:CONSOLIDATION|CONSOL)\w*.*?" + _RS + _NUM + r"\s*(?:/-)?\s*(?:TO|-)\s*" + _RS + _NUM)
RE_DIV = re.compile(r"(?:DIV(?:IDEND)?|\bDV|SPDV)\b[^/]*?" + _RS + _NUM)
RE_DIV_WORD = re.compile(r"DIV|\bDV\b|SPDV|DVSPDV")
RE_MEETING = re.compile(r"^(AGM|EGM|ANNUAL GENERAL MEETING|EXTRA ?ORDINARY GENERAL MEETING)$")
# NSE also writes RGHTS, RGHT, RHTS and RGTS. Works in DuckDB's regexp_matches too (no look-ahead there).
RIGHTS_WORD = r"\bR(?:IGHT|GHT|HT|GT)S?"
RIGHTS_LISTED = RIGHTS_WORD + r"(?:[^A-Z]|$)"
RE_RIGHTS = re.compile(RIGHTS_LISTED)
# 'RIGHTS 3:8@ PRM RS 267/-', 'RIGHTS97:1000@PRMRS140/-': new shares, held shares, premium over face value.
RE_RIGHTS_TERMS = re.compile(RIGHTS_WORD + r"\s*-?\s*" + _NUM + r"\s*:\s*" + _NUM + r"\s*@?\s*PRE?M(?:IUM)?\s*" + _RS + _NUM)


def rights_terms(purpose: str) -> tuple[float, float] | None:
    """(new shares per share held, premium over face value), or None when the wording lacks either."""
    m = RE_RIGHTS_TERMS.search(re.sub(r"\s+", " ", (purpose or "").upper()))
    if not m or float(m[1]) <= 0 or float(m[2]) <= 0:
        return None
    return float(m[1]) / float(m[2]), float(m[3])


def parse_purpose(purpose: str) -> list[dict]:
    """'BONUS 1:1', 'FVSPLT FRM RS 10 TO RS 2', 'DIV - RS 60 PER SH' -> list of actions.

    Bonus a:b means a new shares for every b held: factor b / (a + b).
    Split from face value x to y: factor y / x. Consolidation likewise (factor > 1).
    """
    text = re.sub(r"\s+", " ", (purpose or "").upper()).strip()
    out = []
    for part in re.split(r"\s*/\s*(?!-)|\s+AND\s+", text):
        if not part:
            continue
        if m := RE_BONUS.search(part):
            a, b = float(m[1]), float(m[2])
            out.append({"action_type": "BONUS", "factor": b / (a + b), "amount": None})
        elif m := RE_SPLIT.search(part):
            x, y = float(m[1]), float(m[2])
            if x > 0 and y > 0:
                out.append({"action_type": "SPLIT", "factor": y / x, "amount": None})
        elif m := RE_CONSOL.search(part):
            x, y = float(m[1]), float(m[2])
            if x > 0 and y > 0:
                out.append({"action_type": "CONSOLIDATION", "factor": y / x, "amount": None})
        elif RE_RIGHTS.search(part):
            out.append({"action_type": "RIGHTS", "factor": None, "amount": None})
        elif "DEMERGER" in part:
            out.append({"action_type": "DEMERGER", "factor": None, "amount": None})
        elif m := RE_DIV.search(part):
            out.append({"action_type": "DIVIDEND", "factor": None, "amount": float(m[1])})
        elif RE_DIV_WORD.search(part):
            out.append({"action_type": "DIVIDEND", "factor": None, "amount": None})
        elif RE_MEETING.match(part) and len(out) + 1 < len(re.split(r"\s*/\s*(?!-)|\s+AND\s+", text)):
            continue  # "AGM/DIV ..." -- the meeting itself is not an action
        else:
            out.append({"action_type": "OTHER", "factor": None, "amount": None})
    return out


def load_corporate_actions(con, df: pd.DataFrame, exchange: str, res, known_on: datetime) -> None:
    """df columns: symbol, ex_date, record_date, purpose, optional face_value (one exchange file).

    An action keeps the known_on of the first file that listed it, so backtests know an
    action only from its announcement onward. A rights issue stores its issue price (face value +
    premium) as amount; one stored without it gets it from a later file.
    """
    if df.empty:
        return
    df = df.drop_duplicates(["symbol", "ex_date", "purpose"])
    sym = con.execute(
        "SELECT value, security_id, first_seen, last_seen FROM security_ids WHERE id_type = ?", [exchange]).df()
    existing = {(int(a), pd.Timestamp(b).date(), c) for a, b, c in con.execute(
        "SELECT security_id, ex_date, purpose FROM corporate_actions WHERE exchange = ?", [exchange]).fetchall()}
    unpriced = {(int(a), pd.Timestamp(b).date(), c) for a, b, c in con.execute(
        "SELECT security_id, ex_date, purpose FROM corporate_actions WHERE exchange = ? AND amount IS NULL "
        "AND action_type IN ('RIGHTS', 'OTHER') AND regexp_matches(upper(purpose), ?)", [exchange, RIGHTS_LISTED]).fetchall()}
    rows, prices, unknown = [], [], 0
    for r in df.itertuples(index=False):
        cands = sym[sym["value"] == r.symbol]
        if cands.empty:
            unknown += 1
            continue
        sid = int(cands.sort_values("last_seen").iloc[-1]["security_id"])
        key = (sid, r.ex_date, r.purpose)
        terms, face = rights_terms(r.purpose), getattr(r, "face_value", None)
        issue_price = terms[1] + float(face) if terms and face is not None and not pd.isna(face) else None
        if key in existing:
            if key in unpriced and issue_price is not None:
                unpriced.discard(key)
                prices.append((issue_price, exchange, *key))
            continue
        existing.add(key)
        for a in parse_purpose(r.purpose):
            if a["action_type"] == "RIGHTS":
                a["amount"] = issue_price
            rows.append((sid, exchange, r.ex_date, r.record_date, a["action_type"], a["factor"], a["amount"],
                         r.purpose, known_on, res.load_id))
            res.rows_new += 1
    run_many(con, "INSERT INTO corporate_actions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    run_many(con, "UPDATE corporate_actions SET amount = ?, action_type = 'RIGHTS' WHERE exchange = ? AND security_id = ? "
                  "AND ex_date = ? AND purpose = ? AND amount IS NULL AND action_type IN ('RIGHTS', 'OTHER')", prices)
    res.rows_changed += len(prices)
    res.rows_in += len(df)
    res.ca_unknown_symbols = getattr(res, "ca_unknown_symbols", 0) + unknown


def _group(action_type: str, factor, amount) -> str:
    """What makes two vendors' entries for one stock and ex-date the same action."""
    if factor is not None and not pd.isna(factor):
        return "factor"
    return f"{action_type} {amount:.4f}" if amount is not None and not pd.isna(amount) else action_type


def already_listed(new: list[float], stored: list[float]) -> set[float]:
    """Dividend amounts in `new` (one vendor's list for a stock and ex-date) that `stored` has already.

    Vendors round and convert differently, and foreign amounts get revised, so 0.826 and 0.832 are
    one payment. Equal amounts pair up first, then each stored amount left over takes the nearest
    new one. What remains is a payment we lack, such as a special dividend on the same day.
    """
    new, stored = sorted({round(x, 4) for x in new}), [round(x, 4) for x in stored]
    listed = {x for x in new if x in stored}
    rest = [x for x in new if x not in listed]
    for s in (s for s in stored if s not in listed):
        if rest:
            near = min(rest, key=lambda x: abs(x - s))
            rest.remove(near)
            listed.add(near)
    return listed


def load_parsed_actions(con, df: pd.DataFrame, exchange: str, res, publish_time) -> None:
    """Actions an adapter already classified (symbol, ex_date, record_date, purpose,
    action_type, factor, amount, optional declared). known_on: the declaration date when
    given, otherwise the evening before the ex-date (vendors list splits in advance)."""
    if df.empty:
        return
    sym = con.execute(
        "SELECT value, security_id, first_seen, last_seen FROM security_ids WHERE id_type = ?", [exchange]).df()
    existing = {(int(a), pd.Timestamp(b).date(), c) for a, b, c in con.execute(
        "SELECT security_id, ex_date, purpose FROM corporate_actions WHERE exchange = ?", [exchange]).fetchall()}
    # Vendors word the same action differently. One already stored from an earlier load counts once:
    # a second split on the same ex-date would be applied twice.
    stored = {(int(a), pd.Timestamp(b).date(), _group(t, f, m)) for a, b, t, f, m in con.execute(
        "SELECT security_id, ex_date, action_type, factor, amount FROM corporate_actions WHERE exchange = ? AND load_id <> ?",
        [exchange, res.load_id]).fetchall()}
    splits: dict[int, list[tuple[date, float]]] = {}     # one split, dated a few days apart by two vendors
    for a, b, f in con.execute("SELECT security_id, ex_date, factor FROM corporate_actions WHERE exchange = ? "
                               "AND load_id <> ? AND factor IS NOT NULL", [exchange, res.load_id]).fetchall():
        splits.setdefault(int(a), []).append((pd.Timestamp(b).date(), f))
    paid: dict[tuple, list[float]] = {}
    for a, b, m in con.execute("SELECT security_id, ex_date, amount FROM corporate_actions WHERE exchange = ? "
                               "AND load_id <> ? AND action_type = 'DIVIDEND' AND amount IS NOT NULL",
                               [exchange, res.load_id]).fetchall():
        paid.setdefault((int(a), pd.Timestamp(b).date()), []).append(m)
    items, dividends, unknown = [], {}, 0
    for r in df.itertuples(index=False):
        cands = sym[sym["value"] == r.symbol]
        if cands.empty:
            unknown += 1
            continue
        # The listing whose seen-range covers the ex-date, else the most recent.
        cover = cands[(cands["first_seen"] <= pd.Timestamp(r.ex_date)) & (cands["last_seen"] >= pd.Timestamp(r.ex_date) - pd.Timedelta(days=10))]
        sid = int((cover if len(cover) else cands).sort_values("last_seen").iloc[-1]["security_id"])
        items.append((sid, r))
        if r.action_type == "DIVIDEND" and not pd.isna(r.amount):
            dividends.setdefault((sid, r.ex_date), []).append(float(r.amount))
    listed = {k: already_listed(v, paid[k]) for k, v in dividends.items() if k in paid}
    rows, in_list = [], set()
    for sid, r in items:
        key = (sid, r.ex_date, r.purpose)
        if key in existing or (sid, r.ex_date, _group(r.action_type, r.factor, r.amount)) in stored:
            continue
        if not pd.isna(r.factor) and any(abs((d - r.ex_date).days) <= SAME_SPLIT_DAYS and math.isclose(f, r.factor, rel_tol=0.01)
                                         for d, f in splits.get(sid, ())):
            continue
        if r.action_type == "DIVIDEND" and not pd.isna(r.amount) and round(float(r.amount), 4) in listed.get(key[:2], ()):
            continue
        if r.action_type == "DIVIDEND" and not pd.isna(r.amount):
            same = (sid, r.ex_date, round(float(r.amount), 4))      # one vendor lists it twice, rounded differently
            if same in in_list:
                continue
            in_list.add(same)
        existing.add(key)
        declared = getattr(r, "declared", None)
        if declared is not None and not pd.isna(declared):
            known_on = publish_time(declared)
        else:
            known_on = publish_time(r.ex_date - timedelta(days=1))
        rows.append((sid, exchange, r.ex_date, r.record_date if not pd.isna(r.record_date) else None,
                     r.action_type, None if pd.isna(r.factor) else float(r.factor),
                     None if pd.isna(r.amount) else float(r.amount), r.purpose, known_on, res.load_id))
        res.rows_new += 1
    run_many(con, "INSERT INTO corporate_actions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    res.rows_in += len(df)
    res.ca_unknown_symbols = getattr(res, "ca_unknown_symbols", 0) + unknown


def snap_factor(ratio: float, tol: float) -> float | None:
    if not ratio or ratio <= 0 or not math.isfinite(ratio):
        return None
    best = min(COMMON_FACTORS, key=lambda f: abs(math.log(ratio / f)))
    return best if abs(math.log(ratio / best)) <= tol else None


def confirmed_by_prices(factor: float, gap) -> bool:
    """True when the price gap on the ex-date is closer to the factor than to no change.

    No price row on the ex-date (not loaded yet, or the stock did not trade) counts as
    confirmed: the exchange list is the better source and later checks flag problems.
    """
    if gap is None:
        return True
    o, c, last = gap
    if not last or last <= 0:
        return True
    if abs(math.log(factor)) < 0.1:  # small factors (e.g. 1:9 bonus) are not distinguishable from noise
        return True
    obs = [x / last for x in (o, c) if x and x > 0]
    return any(abs(math.log(r / factor)) < abs(math.log(r)) for r in obs)


def drop_double_listings(listed: list[tuple], gaps: dict, rel_tol: float = 0.01) -> tuple[list[tuple], set[tuple]]:
    """One split listed under two ex-dates a few days apart (NSE does this when a date moves) counts once.

    listed: (security_id, ex_date, factor, known_on). Keeps the date whose price gap fits the ratio
    best; a date without a trade can't be checked, so it loses to one that can. Returns (kept, the
    dropped (security_id, ex_date) keys).
    """
    def misfit(item):
        gap = gaps.get(item[:2])
        if gap is None or not gap[2] or gap[2] <= 0:
            return (1, 0.0, item[1])
        obs = [abs(math.log(x / gap[2] / item[2])) for x in gap[:2] if x and x > 0]
        return (0, min(obs, default=0.0), item[1])

    kept, dropped = [], set()
    for item in sorted(listed, key=misfit):
        if any(k[0] == item[0] and abs((k[1] - item[1]).days) <= SAME_SPLIT_DAYS
               and math.isclose(k[2], item[2], rel_tol=rel_tol) for k in kept):
            dropped.add(item[:2])
        else:
            kept.append(item)
    return kept, dropped


def rights_factors(con, exchange: str, lo: date, hi: date, splits: dict, publish_time) -> tuple[list[tuple], set[tuple], int]:
    """Price factors for rights issues with ex-dates in [lo, hi].

    A holder of one share worth C (the last close before the ex-date) may buy r new ones at issue
    price P, so each share is worth (C + r x P) / (1 + r) after it: the theoretical ex-rights price.
    An issue at or above the market price takes no value out, so it gets no factor. `splits` holds
    factors applied on the same day: the rights factor returned includes them.
    Returns (items as in drop_double_listings, dropped keys, how many the prices don't confirm).
    """
    last_loaded = con.execute("SELECT max(trade_date) FROM trading_days WHERE exchange = ?", [exchange]).fetchone()[0]
    if last_loaded is None:
        return [], set(), 0
    found = con.execute(
        """SELECT c.security_id, c.ex_date, c.purpose, c.amount, c.known_on,
                  arg_max(p.close, p.trade_date) FILTER (p.trade_date < c.ex_date) AS last_close,
                  max(p.trade_date) FILTER (p.trade_date < c.ex_date) AS last_date,
                  max(p.open) FILTER (p.trade_date = c.ex_date) AS open,
                  max(p.close) FILTER (p.trade_date = c.ex_date) AS close
           FROM corporate_actions c JOIN prices_latest p
             ON p.security_id = c.security_id AND p.exchange = c.exchange AND p.trade_date <= c.ex_date
           WHERE c.exchange = ? AND c.action_type = 'RIGHTS' AND c.amount IS NOT NULL
             AND c.ex_date BETWEEN ? AND ? AND p.trade_date BETWEEN ? AND ?
           GROUP BY ALL ORDER BY c.known_on""",
        # Until the ex-date's own session is loaded, the last close before it can still change.
        [exchange, lo, min(hi, pd.Timestamp(last_loaded).date()), lo - timedelta(days=40), hi]).fetchall()
    items, gaps, unconfirmed = {}, {}, 0
    for sid, ex, purpose, price, known_on, last, last_date, o, c in found:
        terms, key = rights_terms(purpose), (int(sid), pd.Timestamp(ex).date())
        split = splits.get(key, 1.0)
        if terms is None or not last or last <= 0 or price >= last * split:
            continue
        factor = (1 + terms[0] * price / last) / (1 / split + terms[0])
        gap = (o, c, last) if c else None
        if not confirmed_by_prices(factor, gap):
            unconfirmed += 1
            continue
        if gap:
            gaps[key] = gap
        # Reworded listings of one issue: the latest wins.
        items[key] = (*key, factor, max(known_on, publish_time(pd.Timestamp(last_date).date())))
    kept, dropped = drop_double_listings(list(items.values()), gaps, rel_tol=1.0)   # any two this close are one issue
    return kept, dropped, unconfirmed


def derive_adjustments(con, exchange: str, dmin: date, dmax: date, res, publish_time) -> None:
    """Write price_adjustments for ex-dates in [dmin, dmax] from corporate actions, then
    infer factors for large unexplained gaps. Safe to re-run."""
    listed = markets.get(exchange)["listed_source"]
    infer = markets.get(exchange)["infer_gaps"]
    now = utcnow()
    existing = con.execute(
        "SELECT security_id, ex_date, source, factor FROM price_adjustments WHERE exchange = ? ORDER BY known_on",
        [exchange]).fetchall()
    have = {(int(s), pd.Timestamp(d).date(), src): f for s, d, src, f in existing}
    rows = []

    # 1. From corporate actions: combine all factor-bearing actions on one ex-date.
    ca = con.execute(
        """SELECT security_id, ex_date, exp(sum(ln(factor))) AS factor, min(known_on) AS known_on
           FROM corporate_actions WHERE exchange = ? AND factor IS NOT NULL AND ex_date BETWEEN ? AND ?
           GROUP BY security_id, ex_date""",
        [exchange, dmin - timedelta(days=SAME_SPLIT_DAYS), dmax + timedelta(days=SAME_SPLIT_DAYS)]).fetchall()
    # Prices around each listed ex-date, to confirm the action really took effect that day
    # (ex-dates are sometimes postponed after being listed).
    gaps = {}
    if ca:
        g = con.execute(
            """SELECT security_id, trade_date, open, close, last_close FROM (
                 SELECT security_id, trade_date, open, close, lag(close) OVER w AS last_close
                 FROM prices_latest WHERE exchange = ? AND trade_date BETWEEN ? AND ?
                 WINDOW w AS (PARTITION BY security_id ORDER BY trade_date))
               WHERE trade_date >= ?""",
            [exchange, dmin - timedelta(days=40), dmax, dmin - timedelta(days=SAME_SPLIT_DAYS)]).fetchall()
        gaps = {(int(a), pd.Timestamp(b).date()): (o, c, l) for a, b, o, c, l in g}
    ca_keys, confirmed = set(), []
    for sid, ex, factor, known_on in ca:
        key = (int(sid), pd.Timestamp(ex).date())
        if confirmed_by_prices(factor, gaps.get(key)):
            confirmed.append((*key, factor, known_on))
        elif dmin <= key[1] <= dmax:
            res.unconfirmed_actions = getattr(res, "unconfirmed_actions", 0) + 1
    confirmed, doubles = drop_double_listings(confirmed, gaps)
    by_key = {item[:2]: item for item in confirmed}
    rights, moved, unconfirmed = rights_factors(con, exchange, dmin - timedelta(days=SAME_SPLIT_DAYS),
                                                dmax + timedelta(days=SAME_SPLIT_DAYS),
                                                {k: v[2] for k, v in by_key.items()}, publish_time)
    by_key.update({item[:2]: item for item in rights})
    confirmed, doubles = list(by_key.values()), (doubles | moved) - by_key.keys()
    res.unconfirmed_rights = getattr(res, "unconfirmed_rights", 0) + unconfirmed
    for key in sorted(doubles):
        # Applied by an earlier load: a newer version with factor 1 switches it off, and history stays.
        if not np.isclose(have.get(key + (listed,), 1.0), 1.0):
            rows.append((key[0], exchange, key[1], 1.0, listed, now))
    for sid, ex, factor, known_on in confirmed:
        key = (sid, ex)
        if not dmin <= ex <= dmax:
            continue
        ca_keys.add(key)
        prev = have.get(key + (listed,))
        if prev is None or not np.isclose(prev, factor, rtol=1e-9):
            rows.append((key[0], exchange, key[1], float(factor), listed, known_on if prev is None else now))

    # 2. Inferred from gaps where no corporate action explains them.
    px = con.execute(
        """SELECT * FROM (
             SELECT security_id, trade_date, open, close,
                    lag(close) OVER w AS last_close, lag(trade_date) OVER w AS last_date
             FROM prices_latest WHERE exchange = ? AND trade_date BETWEEN ? AND ?
             WINDOW w AS (PARTITION BY security_id ORDER BY trade_date))
           WHERE trade_date >= ? AND last_close > 0
             AND (abs(ln(open / last_close)) > ? OR abs(ln(close / last_close)) > ?)""",
        [exchange, dmin - timedelta(days=40), dmax, dmin, INFER_MIN_LOG_MOVE, INFER_MIN_LOG_MOVE]).df()
    if not px.empty and not infer:
        # Markets without gap inference still get demerger factors from the ex-date open.
        dem = {(int(sid), pd.Timestamp(d).date()) for sid, d in con.execute(
            "SELECT security_id, ex_date FROM corporate_actions WHERE exchange = ? AND action_type = 'DEMERGER'",
            [exchange]).fetchall()}
        px = px[[(int(a), pd.Timestamp(b).date()) in dem for a, b in zip(px["security_id"], px["trade_date"])]]
    if not px.empty:
        in_force: dict[int, set[date]] = {}      # ex-dates with a listed factor, stored before or added above
        for (s, d, src), f in have.items():
            if src == listed and (s, d) not in doubles and not np.isclose(f, 1.0):
                in_force.setdefault(s, set()).add(d)
        for s, d in ca_keys:
            in_force.setdefault(s, set()).add(d)
        tdays = {pd.Timestamp(d).date() for (d,) in con.execute(
            "SELECT trade_date FROM trading_days WHERE exchange = ?", [exchange]).fetchall()}
        demergers = {(int(sid), pd.Timestamp(d).date()) for sid, d in con.execute(
            "SELECT security_id, ex_date FROM corporate_actions WHERE exchange = ? AND action_type = 'DEMERGER'",
            [exchange]).fetchall()}
        new_isin = {(int(s), pd.Timestamp(d).date()) for s, d in con.execute(
            """SELECT a.security_id, a.first_seen FROM security_ids a
               WHERE a.id_type = 'ISIN' AND EXISTS (
                 SELECT 1 FROM security_ids b WHERE b.security_id = a.security_id AND b.id_type = 'ISIN'
                 AND b.first_seen < a.first_seen)""").fetchall()}
        for r in px.itertuples(index=False):
            sid, ex = int(r.security_id), pd.Timestamp(r.trade_date).date()
            last = pd.Timestamp(r.last_date).date()
            if (sid, ex) in ca_keys:
                continue
            if any(last < d < ex for d in in_force.get(sid, ())):
                # The stock didn't trade on its ex-date, so the listed action shows up as today's gap.
                if not np.isclose(have.get((sid, ex, "gap_inferred"), 1.0), 1.0):
                    rows.append((sid, exchange, ex, 1.0, "gap_inferred", now))
                continue
            between = pd.bdate_range(last + timedelta(days=1), ex - timedelta(days=1))
            if sum(1 for d in between if d.date() not in tdays) > MAX_UNEXPLAINED_WEEKDAYS:
                continue  # gap in our own loaded history
            if (sid, ex) in demergers:
                # Value leaves with the demerged company; the special pre-open sets the new open.
                ratio = (r.open or r.close) / r.last_close
                if 0 < ratio < 1 and (sid, ex, "demerger") not in have:
                    rows.append((sid, exchange, ex, float(ratio), "demerger", publish_time(ex)))
                continue
            tol = INFER_LOG_TOL_ISIN if (sid, ex) in new_isin else INFER_LOG_TOL
            f_open = snap_factor(r.open / r.last_close, tol) if r.open else None
            f_close = snap_factor(r.close / r.last_close, tol)
            factor = f_open or f_close
            if factor is None:
                continue
            # The close must agree too: an odd open in an illiquid stock is not a split.
            cr = r.close / r.last_close
            if abs(math.log(cr / factor)) >= abs(math.log(cr)):
                continue
            if (sid, ex, "gap_inferred") in have:
                continue
            rows.append((sid, exchange, ex, float(factor), "gap_inferred", publish_time(ex)))

    if rows:
        run_many(con, "INSERT INTO price_adjustments VALUES (?, ?, ?, ?, ?, ?)", rows)
        res.adjustments += len(rows)
