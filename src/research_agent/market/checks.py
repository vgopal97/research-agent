"""Data quality checks run after loads. They flag; they don't change data."""

from __future__ import annotations


def run_checks(con, exchange: str = "NSE") -> list[dict]:
    results = []

    def check(name, sql, params=(), threshold=0, detail_sql=None):
        n = con.execute(sql, list(params)).fetchall()[0][0]
        item = {"check": name, "count": int(n), "ok": n <= threshold}
        if n and detail_sql:
            dp = list(params) + ([exchange] if detail_sql.count("?") > len(params) else [])
            item["examples"] = con.execute(detail_sql, dp).fetchall()[:10]
        results.append(item)

    check("prices with high < low",
          "SELECT count(*) FROM prices_latest WHERE exchange = ? AND high < low", [exchange])
    big_moves = """
        WITH p AS (
            SELECT p.security_id, p.trade_date, p.close,
                   lag(p.close) OVER (PARTITION BY p.security_id ORDER BY p.trade_date) AS last_close
            FROM prices_latest p WHERE p.exchange = ?),
        a AS (
            SELECT p.*, coalesce(f.factor, 1) AS factor, f.source,
                   p.close / (p.last_close * coalesce(f.factor, 1)) - 1 AS adj_move
            FROM p LEFT JOIN price_adjustments_latest f
              ON f.security_id = p.security_id AND f.exchange = ? AND f.ex_date = p.trade_date
            WHERE p.last_close > 0)
        """
    check("adjusted daily moves over 40% (possible missed corporate action)",
          big_moves + "SELECT count(*) FROM a WHERE abs(adj_move) > 0.4", [exchange, exchange],
          detail_sql=big_moves + """SELECT i.value AS symbol, a.trade_date, a.last_close, a.close,
                 round(a.adj_move, 3) FROM a
                 LEFT JOIN security_ids i ON i.security_id = a.security_id AND i.id_type = ?
                 WHERE abs(adj_move) > 0.4 ORDER BY abs(adj_move) DESC""")
    check("exchange-listed factors that disagree with the price gap by over 15%",
          big_moves + "SELECT count(*) FROM a WHERE source IN ('nse_bc', 'massive') AND abs(adj_move) > 0.15", [exchange, exchange],
          detail_sql=big_moves + """SELECT i.value AS symbol, a.trade_date, a.last_close, a.close,
                 round(a.factor, 4), round(a.close / a.last_close, 4) AS raw_ratio, round(a.adj_move, 3) FROM a
                 LEFT JOIN security_ids i ON i.security_id = a.security_id AND i.id_type = ?
                 WHERE a.source IN ('nse_bc', 'massive') AND abs(adj_move) > 0.15 ORDER BY abs(adj_move) DESC""")
    check("factors inferred from price gaps only (review)",
          "SELECT count(*) FROM price_adjustments_latest WHERE exchange = ? AND source = 'gap_inferred'",
          [exchange], threshold=10**9,
          detail_sql="""SELECT i.value, f.ex_date, round(f.factor, 4) FROM price_adjustments_latest f
                        LEFT JOIN security_ids i ON i.security_id = f.security_id AND i.id_type = f.exchange
                        WHERE f.exchange = ? AND f.source = 'gap_inferred'""")
    check("listed splits/bonuses not applied because prices show no gap on the ex-date (review)",
          """SELECT count(*) FROM corporate_actions c WHERE c.exchange = ? AND c.factor IS NOT NULL
             AND c.ex_date <= (SELECT max(trade_date) FROM trading_days WHERE exchange = c.exchange)
             AND NOT EXISTS (SELECT 1 FROM price_adjustments_latest f WHERE f.security_id = c.security_id
                             AND f.exchange = c.exchange AND f.ex_date = c.ex_date)""",
          [exchange], threshold=10**9,
          detail_sql="""SELECT i.value, c.ex_date, c.purpose FROM corporate_actions c
             LEFT JOIN security_ids i ON i.security_id = c.security_id AND i.id_type = c.exchange
             WHERE c.exchange = ? AND c.factor IS NOT NULL
             AND c.ex_date <= (SELECT max(trade_date) FROM trading_days WHERE exchange = c.exchange)
             AND NOT EXISTS (SELECT 1 FROM price_adjustments_latest f WHERE f.security_id = c.security_id
                             AND f.exchange = c.exchange AND f.ex_date = c.ex_date)""")
    unadjusted = """FROM corporate_actions c LEFT JOIN security_ids i ON i.security_id = c.security_id AND i.id_type = c.exchange
             AND i.last_seen = (SELECT max(last_seen) FROM security_ids WHERE security_id = c.security_id AND id_type = c.exchange)
             WHERE c.exchange = ? AND c.action_type = 'RIGHTS'
             AND c.ex_date <= (SELECT max(trade_date) FROM trading_days WHERE exchange = c.exchange)
             AND NOT EXISTS (SELECT 1 FROM price_adjustments_latest f WHERE f.security_id = c.security_id
                             AND f.exchange = c.exchange AND f.ex_date = c.ex_date)"""
    check("rights issues not adjusted: issue price unknown or above the market, or no gap on the ex-date (review)",
          "SELECT count(*) " + unadjusted, [exchange], threshold=10**9,
          detail_sql="SELECT i.value, c.ex_date, c.purpose, c.amount " + unadjusted)
    check("demerger factors taken from the ex-date open (review)",
          "SELECT count(*) FROM price_adjustments_latest WHERE exchange = ? AND source = 'demerger'",
          [exchange], threshold=10**9,
          detail_sql="""SELECT i.value, f.ex_date, round(f.factor, 4) FROM price_adjustments_latest f
                        LEFT JOIN security_ids i ON i.security_id = f.security_id AND i.id_type = f.exchange
                        WHERE f.exchange = ? AND f.source = 'demerger'""")
    check("weekdays missing from calendar between first and last loaded day (beyond ~15 holidays/yr)",
          """WITH b AS (SELECT min(trade_date) lo, max(trade_date) hi FROM trading_days WHERE exchange = ?),
                  w AS (SELECT d FROM b, range(b.lo, b.hi + 1, INTERVAL 1 DAY) r(d) WHERE dayofweek(d) BETWEEN 1 AND 5)
             SELECT greatest(0, (SELECT count(*) FROM w)
                    - (SELECT count(*) FROM trading_days WHERE exchange = ?)
                    - CAST(ceil((SELECT datediff('day', lo, hi) FROM b) / 365.0 * 15) AS BIGINT)) FROM b""",
          [exchange, exchange])
    check("ISINs mapped to more than one security",
          """SELECT count(*) FROM (SELECT value FROM security_ids WHERE id_type = 'ISIN'
                                    GROUP BY value HAVING count(DISTINCT security_id) > 1)""")
    check("failed loads in last 7 days",
          "SELECT count(*) FROM load_log WHERE status = 'failed' AND started_at > now() - INTERVAL 7 DAY")
    return results
