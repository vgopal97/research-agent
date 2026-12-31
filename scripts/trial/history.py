"""One-off: US daily prices 2016-01-01..2025-06-01 from Alpaca into a COPY of the market database."""
import gzip, hashlib, json, logging, pickle, sys, time
from datetime import date, timedelta
from pathlib import Path
here = Path(__file__).resolve().parent
import research_agent  # loads .env
import pandas as pd
from research_agent import db
from research_agent.adapters import alpaca
from research_agent.health import apis
from research_agent.market import ingest
from research_agent.tools import event_study, price_stats
logging.basicConfig(level=logging.WARNING)
START, END = date(2016, 1, 1), date(2025, 6, 1)
CACHE = here / "data/alpaca-cache"

class Cached:
    """Keeps every answer on disk. A delisted group is asked for once over the whole range, not once per window."""
    def __init__(self):
        self.c = alpaca.AlpacaClient(calls_per_min=150); CACHE.mkdir(parents=True, exist_ok=True)
    def _get(self, key, fn):
        p = CACHE / (hashlib.sha256(repr(key).encode()).hexdigest()[:32] + ".pkl.gz")
        if p.exists():
            return pickle.loads(gzip.decompress(p.read_bytes()))
        out = fn(); tmp = p.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(pickle.dumps(out), 3)); tmp.rename(p)
        return out
    def daily_bars(self, symbols, lo, hi, asof=None):
        if asof is None:
            return self._get(("active", sorted(symbols), lo, hi), lambda: self.c.daily_bars(symbols, lo, hi))
        full = self._get(("old", sorted(symbols), asof), lambda: self.c.daily_bars(symbols, START, min(END, asof + timedelta(days=1)), asof))
        a, z = str(lo), str(hi + timedelta(days=1))
        return {s: k for s, b in full.items() if (k := [x for x in b if a <= x["t"][:10] < z])}
    def corporate_actions(self, lo, hi):
        return self._get(("ca", lo, hi), lambda: self.c.corporate_actions(lo, hi))

def windows():
    lo = START
    while lo <= END:
        m = lo.month + 2; hi = (date(lo.year + m // 12, m % 12 + 1, 1)) - timedelta(days=1)
        yield lo, min(hi, END); lo = hi + timedelta(days=1)

def show(label, x): print(f"\n== {label}\n" + json.dumps(x, indent=1, default=str), flush=True)

def snapshot(con):
    q = lambda s: con.execute(s).fetchall()
    out = {"recent": q("SELECT exchange, count(*), sum(hash(security_id, trade_date, close, volume, known_on)) FROM prices_daily WHERE trade_date >= DATE '2025-06-02' OR exchange <> 'US' GROUP BY 1 ORDER BY 1"),
           "recent_adj": q("SELECT count(*), sum(hash(security_id, ex_date, factor, source)) FROM price_adjustments WHERE exchange <> 'US' OR ex_date >= DATE '2025-06-02'"),
           "max_last_seen": q("SELECT id_type, max(last_seen) FROM security_ids GROUP BY 1 ORDER BY 1")}
    ids = dict(q("SELECT value, arg_max(security_id, last_seen) FROM security_ids WHERE id_type = 'US' GROUP BY 1"))
    t = {}
    for name, s in {"one stock": "SELECT count(*) FROM prices_latest WHERE security_id = (SELECT security_id FROM security_ids WHERE id_type='US' AND value='MP' LIMIT 1)",
                    "one day": "SELECT count(*), avg(close) FROM prices_latest WHERE exchange='US' AND trade_date = DATE '2026-12-29'",
                    "whole table": "SELECT count(*) FROM prices_latest"}.items():
        t0 = time.time(); q(s); t[name] = round(time.time() - t0, 2)
    return out, ids, t

def main(dbpath):
    con = db.connect(dbpath)
    before = here / "data/history-before.pkl"
    if not before.exists():
        before.write_bytes(pickle.dumps(snapshot(con)))
    client, t0 = Cached(), time.time()
    done = {p for (p,) in con.execute("SELECT params FROM load_log WHERE source = 'alpaca_daily' AND status = 'ok'").fetchall()}
    for lo, hi in windows():
        if json.dumps({"start": lo, "end": hi}, default=str) in done:
            continue
        r = ingest.ingest_us_equities_alpaca(con, lo, hi, client=client, window_days=100)
        con.execute("CHECKPOINT")
        print(f"[{(time.time() - t0) / 60:.0f} min] {lo}..{hi} {r.summary()}"[:700], flush=True)
    verify(con, pickle.loads(before.read_bytes())); con.close(); apis.flush()

def verify(con, old):
    new = snapshot(con); q = lambda s: con.execute(s).df().to_dict("records")
    moved = {s: (i, new[1].get(s)) for s, i in old[1].items() if new[1].get(s) != i}
    show("data since June 2025 unchanged (must be true)", {k: old[0][k] == new[0][k] for k in old[0]})
    show("tickers that now point to another security (should be none)", [len(moved), dict(list(moved.items())[:20])])
    show("query seconds before/after", [old[2], new[2]])
    show("per year", q("SELECT year(trade_date) AS y, count(DISTINCT trade_date) AS n_days, count(*) AS n, count(DISTINCT security_id) AS stocks FROM prices_latest WHERE exchange='US' GROUP BY 1 ORDER BY 1"))
    show("stocks with no price after 2025-06-01 (delisted earlier)", q("SELECT count(*) n FROM (SELECT security_id FROM prices_latest WHERE exchange='US' GROUP BY 1 HAVING max(trade_date) < DATE '2025-06-02')"))
    show("adjustments per year", q("SELECT year(ex_date) AS y, source, count(*) n FROM price_adjustments WHERE exchange='US' GROUP BY 1,2 ORDER BY 1,2"))
    show("same day stored twice after load (must be 0)", q("SELECT count(*) n FROM (SELECT 1 FROM prices_daily WHERE exchange='US' AND trade_date < DATE '2025-06-02' GROUP BY security_id, trade_date HAVING count(*) > 1)"))
    gap = """SELECT security_id, max(g) gap FROM (SELECT security_id, trade_date - lag(trade_date) OVER (PARTITION BY security_id ORDER BY trade_date) g
             FROM prices_latest WHERE exchange='US') GROUP BY 1 HAVING max(g) > 90"""
    show("securities with a hole of over 90 days (two companies under one ticker?)", q(f"""SELECT count(*) n, count(*) FILTER (WHERE i.security_id IS NOT NULL) no_figi FROM ({gap}) x
        LEFT JOIN (SELECT DISTINCT security_id FROM security_ids WHERE id_type='TICKER') i USING (security_id)"""))
    show("examples", q(f"SELECT s.name, x.gap, (SELECT string_agg(value, ',') FROM security_ids i WHERE i.security_id=x.security_id AND id_type IN ('US','TICKER')) ids FROM ({gap}) x JOIN securities s USING (security_id) ORDER BY gap DESC LIMIT 15"))
    for sym, a, z in [("AAPL", "2020-08-28", "2020-08-31"), ("TSLA", "2022-08-24", "2022-08-25"), ("NVDA", "2024-06-07", "2024-06-10"),
                      ("AMZN", "2022-06-03", "2022-06-06"), ("GE", "2021-07-30", "2021-08-02"), ("META", "2016-01-04", "2025-05-30"), ("QQQ", "2016-01-04", "2025-05-30"), ("MP", "2025-04-03", "2025-04-10")]:
        try:
            o = price_stats(con, sym, a, z, exchange="US"); show(f"{sym} {a}..{z}", {k: o.get(k) for k in ("total_return", "window", "benchmark")})
        except Exception as e: show(f"{sym} failed", str(e))
    try: show("MP around 2025-04-04", event_study(con, "MP", ["2025-04-04"], pre=5, post=10, exchange="US"))
    except Exception as e: show("event study failed", str(e))
    show("moves over 60% in a day per year (unadjusted splits show up here)", q("""SELECT year(trade_date) AS y, count(*) n FROM (
        SELECT p.security_id, p.trade_date, p.close, lag(p.close) OVER w l, lag(p.volume) OVER w v FROM prices_latest p WHERE exchange='US' WINDOW w AS (PARTITION BY security_id ORDER BY trade_date)) d
        WHERE l > 5 AND v > 100000 AND abs(ln(close/l)) > ln(2.5) AND NOT EXISTS (SELECT 1 FROM price_adjustments a WHERE a.security_id=d.security_id AND a.ex_date=d.trade_date) GROUP BY 1 ORDER BY 1"""))
    print("HISTORY FINISHED", flush=True)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
