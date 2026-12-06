"""Data quality checks run after loads. They flag; they don't change data."""

from __future__ import annotations


def run_checks(con, exchange: str = "NSE") -> list[dict]:
    results = []

    def check(name, sql, params=(), threshold=0, detail_sql=None):
        n = con.execute(sql, list(params)).fetchall()[0][0]
        item = {"check": name, "count": int(n), "ok": n <= threshold}
        if n and detail_sql:
            item["examples"] = con.execute(detail_sql, list(params)).fetchall()[:5]
        results.append(item)

    check("prices with high < low",
          "SELECT count(*) FROM prices_latest WHERE exchange = ? AND high < low", [exchange])
    check("adjusted daily moves over 40% (possible missed corporate action)",
          """WITH a AS (
               SELECT p.security_id, p.trade_date, p.close, p.prev_close,
                      lag(p.close) OVER (PARTITION BY p.security_id ORDER BY p.trade_date) AS last_close
               FROM prices_latest p WHERE p.exchange = ?)
             SELECT count(*) FROM a WHERE last_close > 0 AND abs(close / prev_close - 1) > 0.4""",
          [exchange],
          detail_sql="""WITH a AS (
               SELECT p.security_id, p.trade_date, p.close, p.prev_close FROM prices_latest p WHERE p.exchange = ?)
             SELECT security_id, trade_date, close, prev_close FROM a
             WHERE prev_close > 0 AND abs(close / prev_close - 1) > 0.4 LIMIT 5""")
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
