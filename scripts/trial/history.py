"""One-off: US daily prices and corporate actions 2016-01-01..2025-06-01 from Alpaca into a COPY of the market database.

Differs from `ra load us-equities` in two ways that only matter over years: an old company's prices are not given to
the company that uses its ticker today, and an action listed under a former ticker finds its security by its prices."""
import gzip, hashlib, json, logging, pickle, sys, time
from datetime import date, timedelta
from pathlib import Path
here = Path(__file__).resolve().parent
import research_agent  # loads .env
import pandas as pd
from research_agent import db
from research_agent.adapters import alpaca
from research_agent.health import apis
from research_agent.market import corporate_actions as ca, ingest, loader
from research_agent.markets import publish_time_utc
from research_agent.tools import event_study, price_stats
logging.basicConfig(level=logging.WARNING)
START, END, NEXT = date(2016, 1, 1), date(2025, 6, 1), date(2025, 6, 2)
CACHE = here / "data/alpaca-cache"
HOLE, HOLE_NEW = 90, 20           # days without a price that end a listing's history; HOLE_NEW if it began after NEXT
HOLE_END = 450                    # an old listing may have been halted this long before it was struck off
JUMP_HOLE = 20                    # a shorter hole also ends it if the price comes back over 50% away
STARTS = {"AMTD": date(2019, 8, 5)}          # TD Ameritrade had the ticker until then, with no hole between them
SAME = {"SMCI", "MDXG", "NESR", "NBIS"}     # halted or off the exchange for months, and still the same company
SEAM = 7                          # days between two parts of one history when Alpaca cuts it at a CUSIP change
SEPARATIONS = [("HRI", date(2016, 7, 1)), ("IAC", date(2020, 7, 1)), ("BHVN", date(2022, 10, 4))]   # value left with another company
publish = lambda d: publish_time_utc("US", d, hours_after_close=4)
T0 = time.time()
def say(x): print(f"[{(time.time() - T0) / 60:.0f} min] {x}"[:700], flush=True)
def show(label, x): print(f"\n== {label}\n" + json.dumps(x, indent=1, default=str), flush=True)
def day(b): return date.fromisoformat(b["t"][:10])

class Cached:
    """Keeps every answer on disk; hands out only the days that belong to the listing asked for."""
    def __init__(self):
        self.c = alpaca.AlpacaClient(calls_per_min=150); CACHE.mkdir(parents=True, exist_ok=True)
        self.anchor = {}                         # (asof, ticker) -> first price we hold for that old listing
        self.seams = {}                          # (ticker, asof, first day after the cut) -> close before, close after
        self.cut, self.skip = {}, set()          # active ticker -> first day that is its own; (asof, ticker) to leave out
    def _get(self, key, fn):
        p = CACHE / (hashlib.sha256(repr(key).encode()).hexdigest()[:32] + ".pkl.gz")
        if p.exists():
            return pickle.loads(gzip.decompress(p.read_bytes()))
        out = fn(); tmp = p.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(pickle.dumps(out), 3)); tmp.rename(p)
        return out
    def active(self, symbols, lo, hi):
        return self.fill(self._get(("active", sorted(symbols), lo, hi), lambda: self.c.daily_bars(symbols, lo, hi)), lo, None)
    def old(self, symbols, asof):
        return self.fill(self._get(("old", sorted(symbols), asof), lambda: self.c.daily_bars(symbols, START, min(END, asof + timedelta(days=1)), asof)), START, asof)
    def fill(self, got, lo, asof):
        """When a listing's CUSIP changes inside the days asked for, Alpaca gives only the days from the change on.
        Ask again up to the day before the first bar, until nothing that joins on comes back."""
        ask = {s: min(b, key=lambda b: b["t"]) for s, b in got.items() if b}
        opens = min((day(b) for b in ask.values()), default=lo) if asof is None else max(lo, date(2016, 1, 4))
        ask = {s: b for s, b in ask.items() if day(b) > opens}
        for _ in range(8):
            ends, more = {}, {}
            for s, b in ask.items(): ends.setdefault(day(b) - timedelta(days=1), []).append(s)
            for end, syms in ends.items():
                before = self._get(("fill", sorted(syms), lo, end, asof), lambda: self.c.daily_bars(syms, lo, end, asof))
                for s, bars in before.items():
                    bars = sorted((b for b in bars if day(b) <= end), key=lambda b: b["t"])
                    if not bars or (day(ask[s]) - day(bars[-1])).days > SEAM: continue
                    self.seams[(s, asof, day(ask[s]))] = (bars[-1]["c"], ask[s]["c"])
                    got[s] = bars + got[s]
                    if day(bars[0]) > opens: more[s] = bars[0]
            ask = more
            if not ask: break
        return got
    def daily_bars(self, symbols, lo, hi, asof=None):
        out = {}
        for s, bars in (self.active(symbols, lo, hi) if asof is None else self.old(symbols, asof)).items():
            if (asof, s) in self.skip:
                continue
            bars = [b for b in bars if b["v"]]   # no volume: no trade. Alpaca repeats the last price for years after a company has gone
            first = self.cut.get(s, date.max) if asof is None else own_days(bars, self.anchor.get((asof, s), (min(asof, END), None)), HOLE, HOLE_END)[0]
            keep = [b for b in bars if max(first, lo) <= day(b) <= hi]
            if keep:
                out[s] = keep
        return out
    def corporate_actions(self, lo, hi):
        return {}                                # loaded at the end, when every security has its prices
    def raw_actions(self, lo, hi):
        return self._get(("ca", lo, hi), lambda: self.c.corporate_actions(lo, hi))
    def probe(self, symbols, d):                 # what these tickers were on the eve of d
        return self._get(("probe", sorted(symbols), d), lambda: self.c.daily_bars(symbols, d - timedelta(days=14), d - timedelta(days=1), d - timedelta(days=1)))

def broken(d, c, nxt, hole):
    gap = (nxt[0] - d).days
    return gap > hole or (gap > JUMP_HOLE and nxt[1] is not None and not 1 / 1.5 < nxt[1] / c < 1.5)

def own_days(bars, nxt, hole, hole_end=None):
    """(first day, its close) of the unbroken run of trading days that ends at nxt."""
    for b in sorted(bars, key=lambda b: b["t"], reverse=True):
        if broken(day(b), b["c"], nxt, hole_end or hole):
            break
        nxt, hole_end = (day(b), b["c"]), None
    return nxt

def windows():
    lo = START
    while lo <= END:
        m = lo.month + 2; hi = (date(lo.year + m // 12, m % 12 + 1, 1)) - timedelta(days=1)
        yield lo, min(hi, END); lo = hi + timedelta(days=1)

def set_limits(con, client):
    ref = ingest._us_reference(con)
    first = {(t, v): (d, c) for t, v, d, c in con.execute("""SELECT i.id_type, i.value, CAST(min(p.trade_date) AS DATE), arg_min(p.close, p.trade_date) FROM prices_daily p JOIN security_ids i USING (security_id)
        WHERE p.exchange = 'US' AND p.trade_date >= ? AND i.id_type IN ('FIGI', 'TICKER') GROUP BY 1, 2""", [NEXT]).fetchall()}
    groups = alpaca.listings(ref, START, END)
    figi = lambda r: r.composite_figi if isinstance(r.composite_figi, str) and r.composite_figi else None
    act = groups[0][1]; holes, taken = {}, set()
    for r in act.itertuples():
        d = first.get(("FIGI", figi(r)) if figi(r) else ("TICKER", r.ticker))
        if d: client.cut[r.ticker] = d; holes[r.ticker] = HOLE if d[0] <= NEXT + timedelta(days=10) else HOLE_NEW
        if not figi(r): taken.add(r.ticker)
    for asof, g in reversed(groups[1:]):         # listings without a FIGI share their ticker as key: only the last one gets it
        for r in g.itertuples():
            d = first.get(("FIGI", figi(r)) if figi(r) else ("TICKER", r.ticker))
            if d and asof > END: client.anchor[(asof, r.ticker)] = d
            if not figi(r):
                if r.ticker in taken: client.skip.add((asof, r.ticker))
                taken.add(r.ticker)
    open_, before = set(client.cut), dict(client.cut)
    for lo, hi in reversed(list(windows())):
        bars = client.active(list(act["ticker"]), lo, hi)
        for s in list(open_):
            for b in sorted((b for b in bars.get(s, []) if b["v"]), key=lambda b: b["t"], reverse=True):
                if (s not in SAME and broken(day(b), b["c"], client.cut[s], holes[s])) or day(b) < STARTS.get(s, START): open_.discard(s); break
                client.cut[s] = (day(b), b["c"])
        del bars
    client.cut = {s: d for s, (d, _) in client.cut.items()}
    show("limits", {"active listings with prices": len(before), "history stops at a hole": len(before) - len(open_),
                    "old listings left out (ticker is their only key and a later one has it)": len(client.skip)})

TWINS = """SELECT a.security_id AS a, b.security_id AS b, count(*) AS n, CAST(min(a.trade_date) AS DATE) AS d0, CAST(max(a.trade_date) AS DATE) AS d1 FROM prices_daily a JOIN prices_daily b
    ON a.trade_date = b.trade_date AND a.close = b.close AND a.volume = b.volume AND a.open = b.open AND a.high = b.high AND a.security_id < b.security_id
    WHERE a.exchange='US' AND b.exchange='US' AND a.trade_date < DATE '2025-06-02' AND a.volume > 1000 GROUP BY 1, 2 HAVING count(*) > 20"""

def one_owner(con, newest):
    """A renamed company is listed twice, and both listings got its prices. They stay with the one that trades on from
    there, as one history; the other ticker becomes an alias of it. Returns {loser: [(d0, d1, owner)]}."""
    last = dict(con.execute("SELECT security_id, CAST(max(trade_date) AS DATE) FROM prices_daily WHERE exchange='US' GROUP BY 1").fetchall())
    def goes_on(sid, d1):
        x = con.execute("SELECT CAST(trade_date AS DATE), close FROM prices_daily WHERE security_id = ? AND exchange='US' AND trade_date >= ? ORDER BY trade_date LIMIT 2", [sid, d1]).fetchall()
        return len(x) == 2 and (x[1][0] - d1).days <= 10 and 0.4 < x[1][1] / x[0][1] < 2.5
    moved, tie, drop = {}, 0, []
    for a, b, n, d0, d1 in con.execute(TWINS).fetchall():
        if last[a] == last[b]:
            tie += 1
            continue
        own, lose = (a, b) if last[a] > last[b] else (b, a)
        if not goes_on(own, d1): own, lose = lose, own
        moved.setdefault(lose, []).append((d0, d1, own)); drop.append((lose, own, d0, d1))
    con.register("drop_df", pd.DataFrame(drop, columns=["lose", "own", "d0", "d1"]))
    con.execute("CREATE OR REPLACE TEMP TABLE gone AS SELECT DISTINCT p.security_id, p.trade_date FROM prices_daily p JOIN drop_df x ON p.security_id = x.lose AND p.trade_date BETWEEN x.d0 AND x.d1 "
                "JOIN prices_daily o ON o.security_id = x.own AND o.trade_date = p.trade_date AND o.exchange = 'US' AND o.close = p.close WHERE p.exchange = 'US' AND p.trade_date < DATE '2025-06-02'")
    con.unregister("drop_df")
    n = con.execute("SELECT count(*) FROM gone").fetchone()[0]
    con.execute("DELETE FROM prices_daily WHERE exchange = 'US' AND trade_date < DATE '2025-06-02' AND (security_id, trade_date) IN (SELECT security_id, trade_date FROM gone)")
    left = {x for (x,) in con.execute("SELECT DISTINCT security_id FROM prices_daily").fetchall()}
    alias, going = 0, {x for x in moved if x not in left and x > newest}
    def keeper(sid, seen=()):                    # the owner may itself have given its prices to a later listing
        return sid if sid not in going or sid in seen else keeper(max(moved[sid], key=lambda x: x[1])[2], (*seen, sid))
    moved = {x: [(d0, d1, keeper(own)) for d0, d1, own in runs] for x, runs in moved.items()}
    for lose, runs in moved.items():
        if lose in left or lose <= newest: continue          # only securities this load created
        d0, d1, own = max(runs, key=lambda x: x[1])
        if own in going: continue
        for (v,) in con.execute("SELECT value FROM security_ids WHERE security_id = ? AND id_type = 'US'", [lose]).fetchall():
            con.execute("INSERT INTO security_ids VALUES (?, 'US', ?, ?, ?) ON CONFLICT DO NOTHING", [own, v, d0, min(d1, last[own] - timedelta(days=1))]); alias += 1
        con.execute("DELETE FROM security_ids WHERE security_id = ?", [lose]); con.execute("DELETE FROM securities WHERE security_id = ?", [lose])
    show("one owner per price", {"pairs": len(drop) + tie, "left alone (both trade on)": tie, "rows removed from the other listing": n, "old tickers made an alias": alias})
    return moved

def load_actions(con, client, moved):
    parts = [alpaca.parse_corporate_actions(client.raw_actions(lo - timedelta(days=10), hi)) for lo, hi in windows()]
    acts = pd.concat(parts, ignore_index=True).drop_duplicates(["symbol", "ex_date", "purpose"]).reset_index(drop=True)
    acts = acts[(acts["ex_date"] >= START) & (acts["ex_date"] <= END)].reset_index(drop=True)
    ids = {}
    for v, s, a, z in con.execute("SELECT value, security_id, first_seen, last_seen FROM security_ids WHERE id_type = 'US'").fetchall():
        ids.setdefault(v, []).append((z, a, s))
    def cover(sym, d):
        c = [x for x in ids.get(sym, []) if x[1] <= d and x[0] >= d - timedelta(days=10)]
        sid = max(c)[2] if c else None
        for d0, d1, own in moved.get(sid, []):
            if d0 <= d <= d1: return own
        return sid
    acts["cover"] = [cover(s, d) for s, d in zip(acts["symbol"], acts["ex_date"])]
    sized = acts["factor"].notna() | (acts["action_type"] == "DEMERGER")
    acts["on"] = acts["ex_date"].where(sized, acts.groupby(["symbol", acts["ex_date"].map(lambda d: d.year)])["ex_date"].transform("max"))
    ask = acts[sized | acts["cover"].isna()][["symbol", "on"]].drop_duplicates()
    found = {}
    for n, (d, g) in enumerate(ask.groupby("on")):
        rows = [(s, day(b), float(b["c"]), int(b["v"])) for s, bars in client.probe(list(g["symbol"]), d).items() for b in bars if b["v"]]
        if rows:
            con.register("probe_df", pd.DataFrame(rows, columns=["symbol", "d", "c", "v"]))
            hits = con.execute("""SELECT x.symbol, p.security_id, count(DISTINCT p.trade_date) AS n FROM prices_daily p JOIN probe_df x ON p.trade_date = CAST(x.d AS DATE) AND p.close = x.c AND p.volume = x.v
                WHERE p.exchange = 'US' AND p.trade_date BETWEEN ? AND ? GROUP BY 1, 2 HAVING n >= 3 ORDER BY n, security_id DESC""", [d - timedelta(days=14), d]).fetchall()
            con.unregister("probe_df")
            for s, sid, _ in hits: found[(s, d)] = sid
        if n % 400 == 0: say(f"actions: {n} dates matched by price")
    acts["sid"] = [found.get((s, o), None if pd.isna(c) else int(c)) for s, o, c in zip(acts["symbol"], acts["on"], acts["cover"])]
    hit = acts["sid"].notna()
    other = hit & acts["cover"].notna() & (acts["sid"] != acts["cover"])
    show("actions", {"all": len(acts), "placed": int(hit.sum()), "placed by price under a former ticker": int((hit & acts["cover"].isna()).sum()),
                     "moved to another security than the ticker says": int(other.sum()), "splits not placed": int((~hit & sized).sum()),
                     "examples of former tickers with a split": acts[hit & acts["cover"].isna() & sized][["symbol", "ex_date", "purpose", "sid"]].head(15).to_dict("records")})
    for s, g in acts[hit & ~acts["symbol"].isin(ids)].groupby("symbol"):      # a former ticker nobody uses: an alias
        if g["sid"].nunique() == 1:
            con.execute("INSERT INTO security_ids VALUES (?, 'US', ?, ?, ?) ON CONFLICT DO NOTHING", [int(g["sid"].iloc[0]), s, g["ex_date"].min(), g["ex_date"].max()])
    acts = acts[hit].copy(); acts["symbol"] = ["#" + str(int(s)) for s in acts["sid"]]
    con.execute("DELETE FROM security_ids WHERE id_type = 'US' AND starts_with(value, '#')")
    tags = pd.DataFrame({"s": [int(x[1:]) for x in acts["symbol"].unique()]})
    con.register("tags", tags)
    con.execute("INSERT INTO security_ids SELECT s, 'US', '#' || s, DATE '1990-01-01', DATE '1990-01-02' FROM tags"); con.unregister("tags")
    for lo, hi in windows():
        res = loader.start_load(con, "alpaca_history_factors", {"start": lo, "end": hi}); cr = loader.start_load(con, "alpaca_corporate_actions", {"start": lo, "end": hi, "history": True})
        part = acts[(acts["ex_date"] >= lo) & (acts["ex_date"] <= hi)]
        ca.load_parsed_actions(con, part[alpaca._COLS], "US", cr, publish)
        ca.derive_adjustments(con, "US", lo, hi, res, publish)
        loader.finish_load(con, cr); loader.finish_load(con, res)
        say(f"{lo}..{hi} {cr.summary()}; {res.adjustments} factors, {getattr(res, 'unconfirmed_actions', 0)} not applied (no price gap)")
    con.execute("DELETE FROM security_ids WHERE id_type = 'US' AND starts_with(value, '#')")

def by_hand(con):
    """What Alpaca's list lacks, seen in the rehearsals: U-Haul gave 9 new shares per share; three separations."""
    done = []
    for sym, d in [("UHAL", date(2022, 11, 10)), *SEPARATIONS]:
        sid = con.execute("SELECT security_id FROM security_ids WHERE id_type='US' AND value = ? ORDER BY last_seen DESC LIMIT 1", [sym]).fetchone()
        if not sid: continue
        x = con.execute("SELECT open, lag(close) OVER (ORDER BY trade_date), trade_date FROM prices_latest WHERE security_id = ? AND exchange='US' AND trade_date BETWEEN ? AND ? QUALIFY trade_date = ?", [sid[0], d - timedelta(days=10), d, d]).fetchone()
        if not x or not x[1]: done.append((sym, "no prices")); continue
        f = 0.1 if sym == "UHAL" else x[0] / x[1]
        con.execute("INSERT INTO price_adjustments VALUES (?, 'US', ?, ?, 'manual', ?)", [sid[0], d, f, publish(d)]); done.append((sym, str(d), round(f, 4)))
    show("factors set by hand", done)

def nearby_splits(con):
    """Listed splits that show in the prices on another day within a week: the factor goes on the day the price moved."""
    done = []
    for sid, ex, f in con.execute("""SELECT DISTINCT security_id, CAST(ex_date AS DATE), factor FROM corporate_actions c WHERE exchange='US' AND ex_date < DATE '2025-06-02' AND factor > 0 AND (factor < 0.6 OR factor > 1.7)
            AND NOT EXISTS (SELECT 1 FROM price_adjustments a WHERE a.security_id = c.security_id AND abs(a.ex_date - c.ex_date) <= 10)""").fetchall():
        x = con.execute("""SELECT CAST(trade_date AS DATE), r FROM (SELECT trade_date, open / lag(close) OVER (ORDER BY trade_date) AS r FROM prices_latest WHERE security_id = ? AND exchange='US' AND trade_date BETWEEN ? AND ?)
            WHERE r > 0 AND trade_date < DATE '2025-06-02' AND abs(ln(r / ?)) < 0.2 ORDER BY abs(ln(r / ?)) LIMIT 1""", [sid, ex - timedelta(days=12), ex + timedelta(days=7), f, f]).fetchone()
        if x and not any(k[0] == sid and abs((k[2] - x[0]).days) <= 10 for k in done):
            con.execute("INSERT INTO price_adjustments VALUES (?, 'US', ?, ?, 'manual', ?)", [sid, x[0], f, publish(x[0])]); done.append((sid, ex, x[0], round(f, 4), round(x[1], 4)))
    show("splits placed on a nearby day (id, listed, used, factor, price move)", done)

def fix_recent_stock_dividends(con):
    """Stock dividends since June 2025 that were stored with the wrong factor (rate read as new shares only)."""
    bad = con.execute("SELECT rowid, ex_date, TRY_CAST(split_part(purpose, ' ', 2) AS DOUBLE), load_id FROM corporate_actions WHERE exchange = 'US' AND starts_with(purpose, 'STOCK_DIVIDEND ') "
                      "AND NOT contains(purpose, '->') AND abs(factor * (1 + TRY_CAST(split_part(purpose, ' ', 2) AS DOUBLE)) - 1) < 1e-6 AND TRY_CAST(split_part(purpose, ' ', 2) AS DOUBLE) > 1").fetchall()
    res = loader.start_load(con, "alpaca_history_factors", {"fix": "stock dividends"})
    for rid, ex, rate, _ in bad:
        con.execute("UPDATE corporate_actions SET factor = ? WHERE rowid = ?", [1 / rate, rid])
    for ex in sorted({x[1] for x in bad}):
        ca.derive_adjustments(con, "US", ex, ex, res, publish)
    loader.finish_load(con, res)
    show("stock dividends since June 2025 corrected", {"rows": [(str(b[1]), b[2]) for b in bad], "factors written": res.adjustments})

def snapshot(con):
    q = lambda s: con.execute(s).fetchall()
    out = {"recent": q("SELECT exchange, count(*), sum(hash(security_id, trade_date, close, volume, known_on)) FROM prices_daily WHERE trade_date >= DATE '2025-06-02' OR exchange <> 'US' GROUP BY 1 ORDER BY 1"),
           "recent_adj": q("SELECT count(*), sum(hash(security_id, ex_date, factor, source)) FROM price_adjustments WHERE exchange <> 'US' OR ex_date >= DATE '2025-06-02'"),
           "max_last_seen": q("SELECT id_type, max(last_seen) FROM security_ids GROUP BY 1 ORDER BY 1")}
    ids = dict(q("SELECT value, arg_max(security_id, last_seen) FROM security_ids WHERE id_type = 'US' GROUP BY 1"))
    return out, ids

def main(dbpath):
    con = db.connect(dbpath); before = dbpath.with_suffix(".before.pkl")
    if not before.exists(): before.write_bytes(pickle.dumps(snapshot(con)))
    newest = con.execute("SELECT max(security_id) FROM securities").fetchone()[0]
    assert not con.execute("SELECT count(*) FROM prices_daily WHERE exchange = 'US' AND trade_date < DATE '2025-06-01'").fetchone()[0], "start from a fresh copy"
    client = Cached(); set_limits(con, client); say("limits set")
    done = {p for (p,) in con.execute("SELECT params FROM load_log WHERE source = 'alpaca_daily' AND status = 'ok'").fetchall()}
    for lo, hi in windows():
        if json.dumps({"start": lo, "end": hi}, default=str) in done: continue
        r = ingest.ingest_us_equities_alpaca(con, lo, hi, client=client, window_days=100)
        con.execute("CHECKPOINT"); say(f"{lo}..{hi} {r.summary()}")
    moved = one_owner(con, newest); con.execute("CHECKPOINT"); say("owners settled")
    load_actions(con, client, moved); by_hand(con); nearby_splits(con)
    verify(con, pickle.loads(before.read_bytes())); check_seams(con, client)
    fix_recent_stock_dividends(con); con.execute("CHECKPOINT"); con.close(); apis.flush()
    print("HISTORY FINISHED", flush=True)

def verify(con, old):
    new = snapshot(con); q = lambda s: con.execute(s).df().to_dict("records")
    moved = {s: (i, new[1].get(s)) for s, i in old[1].items() if new[1].get(s) != i}
    show("data since June 2025 unchanged (must be true)", {k: old[0][k] == new[0][k] for k in old[0]})
    show("tickers that now point to another security (should be none)", [len(moved), dict(list(moved.items())[:20])])
    show("per year", q("SELECT year(trade_date) AS y, count(DISTINCT trade_date) AS n_days, count(*) AS n, count(DISTINCT security_id) AS stocks FROM prices_latest WHERE exchange='US' GROUP BY 1 ORDER BY 1"))
    show("adjustments per year", q("SELECT year(ex_date) AS y, source, count(*) n FROM price_adjustments WHERE exchange='US' GROUP BY 1,2 ORDER BY 1,2"))
    show("same day stored twice after load (must be 0)", q("SELECT count(*) n FROM (SELECT 1 FROM prices_daily WHERE exchange='US' AND trade_date < DATE '2025-06-02' GROUP BY security_id, trade_date HAVING count(*) > 1)"))
    gap = """SELECT security_id, max(g) gap FROM (SELECT security_id, trade_date - lag(trade_date) OVER (PARTITION BY security_id ORDER BY trade_date) g
             FROM prices_latest WHERE exchange='US') GROUP BY 1 HAVING max(g) > 90"""
    show("securities with a hole of over 90 days (should be near 0)", q(f"SELECT s.name, x.gap, x.security_id FROM ({gap}) x JOIN securities s USING (security_id) ORDER BY gap DESC LIMIT 60"))
    con.execute("CREATE TEMP TABLE twins AS " + TWINS)
    show("pairs of securities with the same prices (should be near 0)", q("SELECT count(*) AS pairs, sum(n) AS n_rows FROM twins"))
    show("largest pairs", q("""SELECT s.name AS a, t.name AS b, w.n, w.d0, w.d1, (SELECT string_agg(id_type || ':' || value, ' ') FROM security_ids i WHERE i.security_id = w.a AND id_type IN ('US','FIGI','TICKER')) AS ids_a,
        (SELECT string_agg(id_type || ':' || value, ' ') FROM security_ids i WHERE i.security_id = w.b AND id_type IN ('US','FIGI','TICKER')) AS ids_b
        FROM twins w JOIN securities s ON s.security_id = w.a JOIN securities t ON t.security_id = w.b ORDER BY w.n DESC LIMIT 25"""))
    show("FB and META first prices", q("SELECT i.value, i.security_id, min(p.trade_date) AS d0, max(p.trade_date) AS d1 FROM security_ids i JOIN prices_daily p USING (security_id) WHERE i.id_type='US' AND i.value IN ('FB','META','SGI','XYZ','TWTR') GROUP BY 1,2"))
    for sym, a, z in [("AAPL", "2020-08-28", "2020-08-31"), ("TSLA", "2022-08-24", "2022-08-25"), ("NVDA", "2024-06-07", "2024-06-10"), ("AMZN", "2022-06-03", "2022-06-06"), ("GE", "2021-07-30", "2021-08-02"),
                      ("SGI", "2020-11-23", "2020-11-24"), ("UHAL", "2022-11-09", "2022-11-10"), ("AROW", "2021-09-15", "2021-09-16"), ("META", "2016-01-04", "2025-05-30"), ("MP", "2025-04-03", "2025-04-10")]:
        try: show(f"{sym} {a}..{z} total return", price_stats(con, sym, a, z, exchange="US").get("total_return"))
        except Exception as e: show(f"{sym} failed", str(e))
    try: show("MP around 2025-04-04", event_study(con, "MP", ["2025-04-04"], pre=5, post=10, exchange="US")["result"])
    except Exception as e: show("event study failed", str(e))
    big = """SELECT p.security_id, p.trade_date, p.close, lag(p.close) OVER w l, lag(p.volume) OVER w v FROM prices_latest p WHERE exchange='US' WINDOW w AS (PARTITION BY security_id ORDER BY trade_date)"""
    jump = f"""SELECT * FROM ({big}) d WHERE l > 5 AND v > 100000 AND abs(ln(close/l)) > ln(2.5) AND NOT EXISTS (SELECT 1 FROM price_adjustments a WHERE a.security_id=d.security_id AND a.ex_date=d.trade_date)"""
    show("resumes after 20+ days at a price over 50% away (should be near 0)", q("""SELECT s.name, x.d0, x.l AS before, x.trade_date AS d1, x.close AS after FROM (SELECT security_id, trade_date, close, lag(close) OVER w l, lag(trade_date) OVER w d0 FROM prices_latest
        WHERE exchange='US' WINDOW w AS (PARTITION BY security_id ORDER BY trade_date)) x JOIN securities s USING (security_id) WHERE trade_date - d0 > 20 AND abs(ln(close/l)) > ln(1.5) AND d0 < DATE '2025-06-02' ORDER BY trade_date DESC LIMIT 40"""))
    show("rows without volume before June 2025 (must be 0)", q("SELECT count(*) n FROM prices_latest WHERE exchange='US' AND trade_date < DATE '2025-06-02' AND coalesce(volume, 0) = 0"))
    show("first price of reused tickers", q("SELECT i.value, min(p.trade_date) AS d0 FROM security_ids i JOIN prices_daily p USING (security_id) WHERE i.id_type='US' AND i.value IN ('VG','SAIL','SERV','LB','INFO','FLOW','EE','EYEG','GPOR','AMTD','RGC','ALTM','GRAF','SWIN') GROUP BY 1 ORDER BY 1"))
    show("moves over 60% in a day per year", q(f"SELECT year(trade_date) AS y, count(*) n FROM ({jump}) GROUP BY 1 ORDER BY 1"))
    show("of those, moves that fit a whole-number split and may be one we miss", q(f"""SELECT s.name, j.trade_date, j.l AS before, j.close AS after FROM ({jump}) j JOIN securities s USING (security_id)
        WHERE trade_date < DATE '2025-06-02' AND greatest(l/close, close/l) >= 2.9 AND abs(greatest(l/close, close/l) / round(greatest(l/close, close/l)) - 1) < 0.02 ORDER BY 2 LIMIT 150"""))

def check_seams(con, client):
    q = lambda s: con.execute(s).df().to_dict("records")
    con.register("seam_df", pd.DataFrame([(s, str(a or ""), d, c0, c1) for (s, a, d), (c0, c1) in client.seams.items()], columns=["ticker", "asof", "d", "c0", "c1"]))
    show("histories joined at a CUSIP change", len(client.seams))
    show("joins where the price moves over 50% and no factor explains it (should be near 0)", q("""SELECT * FROM seam_df x WHERE c0 > 0 AND abs(ln(c1 / c0)) > ln(1.5) AND NOT EXISTS (SELECT 1 FROM price_adjustments a
        JOIN prices_daily p ON p.security_id = a.security_id AND p.trade_date = CAST(x.d AS DATE) AND p.close = x.c1 WHERE abs(a.ex_date - CAST(x.d AS DATE)) <= 10) ORDER BY d LIMIT 80"""))
    show("traded stocks missing the first days of a quarter (should be near 0)", q("""SELECT s.name, x.d0, x.d1 FROM (SELECT security_id, trade_date d1, lag(trade_date) OVER w d0, avg(close * volume) OVER (PARTITION BY security_id ORDER BY trade_date ROWS 20 PRECEDING) usd
        FROM prices_latest WHERE exchange='US' AND trade_date < DATE '2025-06-02' WINDOW w AS (PARTITION BY security_id ORDER BY trade_date)) x JOIN securities s USING (security_id)
        WHERE d1 - d0 >= 8 AND CAST(date_trunc('quarter', d1) AS DATE) BETWEEN d0 + 1 AND d0 + 5 AND usd > 1e6 ORDER BY d1 LIMIT 60"""))
    show("histories that start on the day of a stored split (should be near 0)", q("""SELECT s.name, f.d0 FROM (SELECT security_id, min(trade_date) d0 FROM prices_daily WHERE exchange='US' GROUP BY 1) f JOIN corporate_actions c ON c.security_id = f.security_id
        AND c.ex_date = f.d0 AND c.factor IS NOT NULL JOIN securities s ON s.security_id = f.security_id WHERE f.d0 > DATE '2016-01-10' AND f.d0 < DATE '2025-06-02' ORDER BY 2"""))
    show("ids without a security (must be none)", q("SELECT DISTINCT i.security_id, i.value FROM security_ids i LEFT JOIN securities s USING (security_id) WHERE s.security_id IS NULL"))
    show("first prices", q("SELECT i.value, min(p.trade_date) AS d0 FROM security_ids i JOIN prices_daily p USING (security_id) WHERE i.id_type='US' AND i.value IN ('JNK','SH','MT','MARA','SPXS','SDOW','DUST','GDXJ','OIH','SMCI','NBIS','DRYS','TVIX','OREX') GROUP BY 1 ORDER BY 1"))

if __name__ == "__main__":
    main(Path(sys.argv[1]))
