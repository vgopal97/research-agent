"""The backbone of the graph, rebuilt from official lists by code (no model): listed companies,
one sector tree, market and macro indicators, the drivers they measure, regulators and programmes.

  companies   NSE and US listings from our market database, BSE from its bhavcopy. One node per
              issuer: Indian share classes share the first 7 characters of the ISIN, US ones the CIK.
  sectors     NSE's industry classification (Nifty Total Market list); US companies by SEC SIC code,
              filled in a few hundred a day (`classify_us`)
  indicators  NSE sector indices and US sector funds we hold prices for, and the main FRED, RBI,
              MOSPI and commodity series. Ones without data say so until the data agent links a feed.

Safe to re-run: it only adds or updates. Backbone rows are never pruned.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime

from sqlalchemy import insert, select, update

from research_agent.graph import model as M
from research_agent.graph import sectors as SEC
from research_agent.graph.core import A, E, N, Graph, log_change
from research_agent.health import apis
from research_agent.markets import US_BENCHMARK_ETFS, US_SECTOR_ETFS
from research_agent.state.store import Store, utcnow

log = logging.getLogger(__name__)

PLACES = {"India": ("in", "bharat"), "United States": ("us", "usa", "america")}
SOURCES = ("NSE", "BSE", "SEC EDGAR", "FRED", "RBI", "MOSPI", "Massive", "DPIIT", "NSDL", "Ministry of Commerce")
# regulators and programmes -> country
POLICIES = {
    "Reserve Bank of India": ("India", ("rbi",)), "Securities and Exchange Board of India": ("India", ("sebi",)),
    "Insurance Regulatory and Development Authority of India": ("India", ("irdai", "irda")),
    "Telecom Regulatory Authority of India": ("India", ("trai",)),
    "Central Drugs Standard Control Organisation": ("India", ("cdsco",)),
    "Central Electricity Regulatory Commission": ("India", ("cerc",)),
    "Production Linked Incentive scheme": ("India", ("pli", "pli scheme")),
    "Goods and Services Tax": ("India", ("gst",)), "Union Budget": ("India", ("india budget",)),
    "Federal Reserve": ("United States", ("fed", "us fed", "fomc")),
    "Securities and Exchange Commission": ("United States", ("sec", "us sec")),
    "Food and Drug Administration": ("United States", ("fda", "us fda")),
    "Federal Energy Regulatory Commission": ("United States", ("ferc",)),
    "Federal Communications Commission": ("United States", ("fcc",)),
    "CHIPS and Science Act": ("United States", ("chips act",)),
    "Inflation Reduction Act": ("United States", ("ira",)),
}
# driver -> other names research might use
DRIVERS = {
    "India interest rates": ("rbi policy rate", "indian interest rates"), "US interest rates": ("fed policy rate",),
    "India inflation": (), "US inflation": (), "India economic growth": ("india gdp growth",),
    "US economic growth": ("us gdp growth",), "US labour market": ("us employment", "us labor market"),
    "Crude oil price": ("oil price",), "Natural gas price": (), "Gold price": (), "Copper price": (),
    "Rupee exchange rate": ("usd inr exchange rate", "rupee"), "US dollar strength": ("dollar index",),
    "Market risk appetite": ("risk sentiment", "market volatility"), "US credit conditions": ("credit spreads",),
    "India credit growth": ("bank credit growth",), "Foreign portfolio flows to India": ("fii flows", "fpi flows"),
    "Bitcoin price": ("btc price", "bitcoin"),
    "India industrial activity": (), "US industrial activity": (), "India foreign trade": ("india trade balance",),
}
# (indicator, driver, +1 rises with it / -1 falls with it, source, series id at the source)
MACRO = [
    ("US 10-year Treasury yield", "US interest rates", 1, "FRED", "DGS10"),
    ("US 2-year Treasury yield", "US interest rates", 1, "FRED", "DGS2"),
    ("Effective federal funds rate", "US interest rates", 1, "FRED", "DFF"),
    ("US consumer price index", "US inflation", 1, "FRED", "CPIAUCSL"),
    ("US 10-year breakeven inflation", "US inflation", 1, "FRED", "T10YIE"),
    ("US real GDP", "US economic growth", 1, "FRED", "GDPC1"),
    ("US unemployment rate", "US labour market", -1, "FRED", "UNRATE"),
    ("US nonfarm payrolls", "US labour market", 1, "FRED", "PAYEMS"),
    ("US industrial production", "US industrial activity", 1, "FRED", "INDPRO"),
    ("US high-yield bond spread", "US credit conditions", -1, "FRED", "BAMLH0A0HYM2"),
    ("Brent crude spot price", "Crude oil price", 1, "FRED", "DCOILBRENTEU"),
    ("WTI crude spot price", "Crude oil price", 1, "FRED", "DCOILWTICO"),
    ("Henry Hub natural gas spot price", "Natural gas price", 1, "FRED", "DHHNGSP"),
    ("Global copper price", "Copper price", 1, "FRED", "PCOPPUSDM"),
    ("Broad US dollar index", "US dollar strength", 1, "FRED", "DTWEXBGS"),
    ("CBOE volatility index", "Market risk appetite", -1, "FRED", "VIXCLS"),
    ("Bitcoin in US dollars", "Bitcoin price", 1, "FRED", "CBBTCUSD"),
    ("Gold spot price", "Gold price", 1, "", ""),
    ("RBI repo rate", "India interest rates", 1, "RBI", "DBIE policy rates"),
    ("India 10-year government bond yield", "India interest rates", 1, "RBI", "DBIE G-Sec yields"),
    ("India bank credit growth", "India credit growth", 1, "RBI", "DBIE scheduled commercial banks"),
    ("India foreign exchange reserves", "Rupee exchange rate", 0, "RBI", "DBIE weekly statistical supplement"),
    ("India consumer price index", "India inflation", 1, "MOSPI", "CPI combined"),
    ("India wholesale price index", "India inflation", 1, "DPIIT", "WPI"),
    ("India real GDP", "India economic growth", 1, "MOSPI", "National accounts"),
    ("India index of industrial production", "India industrial activity", 1, "MOSPI", "IIP"),
    ("India merchandise trade balance", "India foreign trade", 1, "Ministry of Commerce", "Monthly trade data"),
    ("Net foreign portfolio investment in India", "Foreign portfolio flows to India", 1, "NSDL", "FPI monitor"),
]
_US_NAME = re.compile(r"\s+(class [a-c]\s+)?(common (stock|shares?)|ordinary shares?|american depositary|ads\b|"
                      r"class [a-c]$).*$", re.I)
CHUNK = 1000


@dataclass
class Plan:
    """What the backbone should contain. Nodes are keyed by (type, key)."""
    nodes: dict[tuple[str, str], dict] = field(default_factory=dict)
    edges: dict[tuple, dict] = field(default_factory=dict)      # (src key, rel, dst key) -> fields
    notes: list[str] = field(default_factory=list)

    def node(self, type_: str, name: str, *, key: str | None = None, attrs: dict | None = None,
             aliases=()) -> tuple[str, str]:
        k = (type_, (key or M.norm(name, type_))[:300])
        n = self.nodes.setdefault(k, {"name": name[:300], "attrs": {}, "aliases": {k[1]}})
        n["attrs"].update(attrs or {})
        n["aliases"] |= {a[:300] for a in aliases if a}
        return k

    def edge(self, src, rel: str, dst, direction: int = 0) -> None:
        why = M.check_rel(rel, src[0], dst[0])
        assert why is None, why
        self.edges[(src, rel, dst)] = {"direction": direction}


# ---- what the backbone contains ------------------------------------------------------------------
def _static(p: Plan) -> None:
    for name, al in PLACES.items():
        p.node("place", name, aliases=al)
    for name in SOURCES:
        p.node("source", name)
    for sector, macro in SEC.SECTORS.items():
        s, m = p.node("industry", sector), p.node("industry", macro)
        if s != m:
            p.edge(s, "part_of", m)
    for name, (place, al) in POLICIES.items():
        p.edge(p.node("policy", name, aliases=[M.norm(a) for a in al]), "part_of", p.node("place", place))
    for name, al in DRIVERS.items():
        p.node("driver", name, aliases=[M.norm(a) for a in al])
    for name, driver, sign, src, sid in MACRO:
        k = p.node("indicator", name, attrs={"source": src, "source_id": sid} if src else {},
                   aliases=[sid.lower()] if src == "FRED" else ())
        p.edge(k, "measures", p.node("driver", driver), sign)
        if src:
            p.edge(k, "evidenced_by", p.node("source", src))


def _market_indicators(p: Plan, con) -> None:
    """Indicators we already hold daily data for."""
    have = {r[0] for r in con.execute("SELECT DISTINCT index_name FROM index_levels").fetchall()}
    targets = {**{i: ("industry", s) for i, s in SEC.NSE_SECTOR_INDICES.items()}, "Nifty 50": ("place", "India"),
               "Nifty 500": ("place", "India"), "India VIX": ("driver", "Market risk appetite")}
    for idx, (t, name) in targets.items():
        if idx in have:
            k = p.node("indicator", idx, attrs={"series": {"dataset": "index_levels_latest", "column": "close",
                                                           "where": {"index_name": idx}}})
            p.edge(k, "measures", p.node(t, name), -1 if idx == "India VIX" else 1)
            p.edge(k, "evidenced_by", p.node("source", "NSE"))
    funds = {**{etf: ("industry", SEC.US_SECTOR_FUNDS[s], f"US {s} sector fund") for s, etf in US_SECTOR_ETFS.items()},
             **{etf: ("place", "United States", f"{US_BENCHMARK_ETFS[etf]} fund") for etf in ("QQQ", "SPY", "IWM")}}
    ids = dict(con.execute("SELECT value, security_id FROM security_ids WHERE id_type = 'US' ORDER BY last_seen").fetchall())
    for etf, (t, name, title) in funds.items():
        if etf in ids:
            k = p.node("indicator", f"{title} {etf}", aliases=[etf.lower()], attrs={"series": {
                "dataset": "prices_latest", "column": "close", "where": {"security_id": ids[etf], "exchange": "US"}}})
            p.edge(k, "measures", p.node(t, name), 1)
            p.edge(k, "evidenced_by", p.node("source", "Massive"))
    loaded = {r[0] for r in con.execute("SELECT DISTINCT series_id FROM driver_series").fetchall()}
    for name, _, _, _, sid in MACRO:
        if sid in loaded:
            p.node("indicator", name, attrs={"series": {"dataset": "driver_series_latest", "column": "value",
                                                        "where": {"series_id": sid}}})
    if con.execute("SELECT count(*) FROM fx_rates WHERE pair = 'USDINR'").fetchall()[0][0]:
        k = p.node("indicator", "Rupees per US dollar", aliases=["usdinr", "usd inr"], attrs={
            "source": "FRED", "source_id": "DEXINUS",
            "series": {"dataset": "fx_rates_latest", "column": "rate", "where": {"pair": "USDINR"}}})
        p.edge(k, "measures", p.node("driver", "Rupee exchange rate"), -1)
        p.edge(k, "evidenced_by", p.node("source", "FRED"))


def is_equity_isin(isin: str) -> bool:
    """Indian company shares: INE + 4 characters of issuer + 01 (equity). Leaves out funds and bonds."""
    return len(isin) == 12 and isin.startswith("INE") and isin[7:9] == "01"


def _india(p: Plan, con, members, bse) -> None:
    industry = {}
    if members is not None:
        industry = {r.isin: (r.name, r.industry) for r in members.itertuples(index=False)}
    else:                                         # fall back to the Nifty 500 snapshot we hold
        for isin, name, ind in con.execute(
                """SELECT i.value, s.name, m.industry FROM index_members m JOIN securities s USING (security_id)
                   JOIN security_ids i ON i.security_id = m.security_id AND i.id_type = 'ISIN'
                   WHERE m.index_name = 'Nifty 500' AND m.known_on = (SELECT max(known_on) FROM index_members
                         WHERE index_name = 'Nifty 500')""").fetchall():
            industry[isin] = (name, ind)
    rows = con.execute("""SELECT s.name, i.value, n.value, n.last_seen FROM securities s
        JOIN security_ids i ON i.security_id = s.security_id AND i.id_type = 'ISIN'
        JOIN security_ids n ON n.security_id = s.security_id AND n.id_type = 'NSE'
        ORDER BY n.last_seen DESC, i.last_seen DESC, n.value""").fetchall()
    used: dict[str, str] = {}                      # current symbol -> issuer; an old symbol never takes a live one
    for name, isin, sym, _ in rows:
        if not is_equity_isin(isin):
            continue
        issuer = isin[:7]
        if used.setdefault(sym, issuer) != issuer:
            continue
        nm, ind = industry.get(isin, (name or sym, None))
        first = ("company", f"in:{issuer.lower()}") not in p.nodes
        k = p.node("company", nm, key=f"in:{issuer.lower()}",
                   aliases=[f"nse:{sym}".lower(), f"isin:{isin}".lower(), M.company_key(nm)],
                   attrs={"ticker": f"NSE:{sym}", "market": "India"} if first else None)
        if ind:
            sector = p.node("industry", ind)
            if ind not in SEC.SECTORS and first:
                p.notes.append(f"new NSE sector {ind!r} has no macro sector yet")
            p.edge(k, "part_of", sector)
    if bse is None:
        return
    for r in bse.itertuples(index=False):
        if not is_equity_isin(r.isin):
            continue
        key = f"in:{r.isin[:7].lower()}"
        al = [f"bse:{r.code}", f"bse:{r.symbol}".lower(), f"isin:{r.isin}".lower(), M.company_key(r.name)]
        if ("company", key) in p.nodes:
            p.node("company", r.name, key=key, aliases=al[:3], attrs={"bse": r.code})
        else:
            nm = r.name.title() if r.name.isupper() else r.name
            p.node("company", nm, key=key, aliases=al, attrs={"ticker": f"BSE:{r.symbol}", "bse": r.code,
                                                              "market": "India"})


def _us(p: Plan, con) -> None:
    rows = con.execute("""SELECT ticker, name, cik, share_class_figi FROM us_tickers
        WHERE active AND type IN ('CS', 'ADRC') ORDER BY length(ticker), ticker""").fetchall()
    for ticker, name, cik, figi in rows:
        cik = str(cik).zfill(10) if cik else None
        key = f"us:cik{cik}" if cik else f"us:{ticker.lower()}"
        nm = _US_NAME.sub("", (name or ticker).strip()).strip(" ,-") or ticker
        first = ("company", key) not in p.nodes
        p.node("company", nm, key=key,
               aliases=[f"us:{ticker}".lower(), f"cik:{cik}" if cik else "", f"figi:{figi}".lower() if figi else "",
                        M.company_key(nm)],
               attrs={"ticker": f"US:{ticker}", "market": "United States", **({"cik": cik} if cik else {})}
               if first else None)


# ---- writing it ----------------------------------------------------------------------------------
def _chunks(rows: list) -> list[list]:
    return [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]


def sync(g: Graph, p: Plan, *, companies_complete: bool) -> dict:
    """Bring the stored backbone in line with the plan. Short transactions, so the dashboard isn't held up."""
    now = utcnow()
    with g.eng.connect() as c:
        have = {(r["type"], r["key"]): dict(r) for r in c.execute(select(N)).mappings()}
        aliases = {tuple(r) for r in c.execute(select(A.c.alias, A.c.node_id))}
        edges = {(r["src"], r["rel"], r["dst"]): dict(r) for r in c.execute(select(E)).mappings()}
    new = [(k, n) for k, n in p.nodes.items() if k not in have]
    for part in _chunks(new):
        with g.eng.begin() as c:
            c.execute(insert(N), [dict(type=k[0], key=k[1], name=n["name"], status="confirmed", backbone=True,
                                       origin="seed", attrs=n["attrs"], created_at=now, updated_at=now)
                                  for k, n in part])
    changed = 0
    with g.eng.begin() as c:
        for k, n in p.nodes.items():
            old = have.get(k)
            if old is None or old["merged_into"]:
                continue
            attrs = {**(old["attrs"] or {}), **n["attrs"]}
            attrs.pop("unlisted", None)
            if (old["origin"] == "data agent" or not old["backbone"]) and (old["attrs"] or {}).get("series"):
                attrs["series"] = old["attrs"]["series"]
            vals = {"name": n["name"], "attrs": attrs, "backbone": True, "status": "confirmed"}
            if any(old[x] != v for x, v in vals.items()):
                c.execute(update(N).where(N.c.node_id == old["node_id"]).values(updated_at=now, **vals))
                changed += 1
        gone = 0
        if companies_complete:
            for k, old in have.items():
                if k[0] == "company" and old["backbone"] and k not in p.nodes and not (old["attrs"] or {}).get("unlisted"):
                    c.execute(update(N).where(N.c.node_id == old["node_id"]).values(
                        attrs={**(old["attrs"] or {}), "unlisted": now.date().isoformat()}, updated_at=now))
                    gone += 1
    with g.eng.connect() as c:
        ids = {(r.type, r.key): r.merged_into or r.node_id
               for r in c.execute(select(N.c.type, N.c.key, N.c.node_id, N.c.merged_into))}
    al = [{"alias": a, "node_id": ids[k]} for k, n in p.nodes.items() for a in sorted(n["aliases"])
          if (a, ids[k]) not in aliases]
    al = list({(x["alias"], x["node_id"]): x for x in al}.values())
    add, fix, placed = [], [], {}
    for (s, rel, d), f in p.edges.items():
        key = (ids[s], rel, ids[d])
        if s[0] == "company" and rel == "part_of":
            placed.setdefault(ids[s], set()).add(ids[d])
        old = edges.get(key)
        if old is None:
            add.append(dict(src=key[0], rel=rel, dst=key[2], direction=f["direction"], confidence=1.0,
                            status="confirmed", basis="source", backbone=True, origin="seed", sources=[],
                            created_at=now, updated_at=now))
        elif not old["backbone"] or old["status"] == "archived":
            fix.append((old["edge_id"], f["direction"]))
    moved = [e["edge_id"] for (s, rel, d), e in edges.items()
             if rel == "part_of" and e["backbone"] and e["status"] != "archived" and s in placed and d not in placed[s]]
    for part in _chunks(al):
        with g.eng.begin() as c:
            c.execute(insert(A), part)
    for part in _chunks(add):
        with g.eng.begin() as c:
            c.execute(insert(E), part)
    with g.eng.begin() as c:
        for eid, d in fix:
            c.execute(update(E).where(E.c.edge_id == eid).values(
                backbone=True, status="confirmed", basis="source", confidence=1.0, direction=d, archived_why=None,
                updated_at=now))
        for eid in moved:
            c.execute(update(E).where(E.c.edge_id == eid).values(status="archived", archived_why="reclassified",
                                                                 updated_at=now))
            log_change(c, "seed", "link_archived", edge_id=eid, detail="company moved to another sector")
        out = {"nodes_added": len(new), "nodes_changed": changed, "links_added": len(add), "aliases_added": len(al),
               "reclassified": len(moved), "unlisted": gone, "companies": sum(k[0] == "company" for k in p.nodes)}
        log_change(c, "seed", "seed", detail=", ".join(f"{k.replace('_', ' ')} {v}" for k, v in out.items())
                   + ("; " + "; ".join(p.notes) if p.notes else ""))
    return {**out, "notes": p.notes}


def _try(p: Plan, what: str, fn):
    try:
        out = fn()
        if out is None:
            p.notes.append(f"{what}: nothing published this week")
        return out
    except Exception as e:  # noqa: BLE001 - a missing list only makes the backbone smaller this week
        log.warning("graph seed: %s failed: %s", what, e)
        p.notes.append(f"{what} not read ({e.__class__.__name__}: {str(e)[:120]})")
        return None


def seed(store: Store, con, *, today: date | None = None, online: bool = True, nse_client=None, bse_fetch=None) -> dict:
    """Build and store the backbone. online=False uses only what the market database holds."""
    from research_agent.adapters import bse as BSE
    from research_agent.adapters import nse as NSE

    p = Plan()
    members = bse = None
    if online:
        def total_market():
            data = (nse_client or NSE.NSEClient()).total_market()
            return NSE.parse_index_constituents(data) if data else None

        members = _try(p, "Nifty Total Market list", total_market)
        bse = _try(p, "BSE listing", lambda: (bse_fetch or BSE.latest_listing)(today or date.today()))
    _static(p)
    _market_indicators(p, con)
    _india(p, con, members, bse)
    _us(p, con)
    markets = {n["attrs"].get("market") for k, n in p.nodes.items() if k[0] == "company"}
    return sync(Graph(store), p, companies_complete=bse is not None and markets == {"India", "United States"})


# ---- US sectors, a few hundred companies a day ------------------------------------------------------
def unclassified_us(g: Graph) -> list[dict]:
    """US companies with no SIC code read yet; stocks of current topics first."""
    first = set()
    with g.eng.connect() as c:
        for t in g.store.list_topics():
            first |= {n["node_id"] for n in g.topic_companies(c, t)}
        rows = [dict(r) for r in c.execute(select(N).where(N.c.type == "company", N.c.key.like("us:cik%"),
                                                            N.c.status != "archived")).mappings()]
    todo = [r for r in rows if "sic" not in r["attrs"] and not r["attrs"].get("unlisted")]
    return sorted(todo, key=lambda r: (r["node_id"] not in first, r["node_id"]))


def sic_name(desc: str) -> str:
    """'SERVICES-PREPACKAGED SOFTWARE' -> 'Prepackaged Software'."""
    s = re.sub(r"^(services|retail|wholesale)-", "", desc.strip(), flags=re.I)
    return s.title() if s.isupper() else s


def classify_us(store: Store, *, limit: int = 300, client=None) -> dict:
    """Read SIC codes from SEC EDGAR (one small request per company) and place companies in the tree."""
    from research_agent.adapters.edgar import EdgarClient

    g = Graph(store)
    todo = unclassified_us(g)
    batch, done, failed = todo[:limit], 0, 0
    if not batch:
        return {"classified": 0, "left": 0}
    client = client or EdgarClient()
    with g.eng.connect() as c:
        ind = {r.key: r.node_id for r in c.execute(select(N.c.key, N.c.node_id).where(N.c.type == "industry"))}
    for i in range(0, len(batch), 50):
        got = []
        for n in batch[i:i + 50]:
            try:
                d = client.submissions(n["attrs"]["cik"])
            except apis.ServiceDisabled:
                raise
            except Exception as e:  # noqa: BLE001 - one company's failure waits for the next run
                failed += 1
                log.warning("SIC for %s: %s", n["name"], e)
                if failed >= 5:
                    break
                continue
            got.append((n, str((d or {}).get("sic") or ""), str((d or {}).get("sicDescription") or "")))
        now = utcnow()
        with g.eng.begin() as c:
            for n, sic, desc in got:
                c.execute(update(N).where(N.c.node_id == n["node_id"]).values(
                    attrs={**n["attrs"], "sic": sic}, updated_at=now))
                sector = SEC.sic_sector(sic)
                if sector is None:
                    continue
                sid = ind[M.norm(sector)]
                name = sic_name(desc) if desc else sector
                iid = ind.get(M.norm(name))
                if iid is None:
                    iid = ind[M.norm(name)] = c.execute(insert(N).values(
                        type="industry", name=name, key=M.norm(name), status="confirmed", backbone=True, origin="seed",
                        attrs={"sic": sic}, created_at=now, updated_at=now)).inserted_primary_key[0]
                    c.execute(insert(A).values(alias=M.norm(name), node_id=iid))
                    _part_of(c, iid, sid, now)
                _part_of(c, n["node_id"], iid, now)
                done += 1
        if failed >= 5:
            break
    with g.eng.begin() as c:
        log_change(c, "seed", "classify", detail=f"{done} US companies placed by SIC code, "
                                                 f"{len(todo) - len(batch)} left" + (f", {failed} failed" if failed else ""))
    return {"classified": done, "left": len(todo) - len(batch) + failed, "failed": failed}


def _part_of(c, src: int, dst: int, now: datetime) -> None:
    if src == dst or c.execute(select(E.c.edge_id).where(E.c.src == src, E.c.rel == "part_of", E.c.dst == dst)).first():
        return
    c.execute(insert(E).values(src=src, rel="part_of", dst=dst, direction=0, confidence=1.0, status="confirmed",
                               basis="source", backbone=True, origin="seed", sources=[], created_at=now, updated_at=now))
