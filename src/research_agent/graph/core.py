"""The knowledge graph store: the only code that writes kg_* tables.

Who may do what:
  research agent  proposes meaning (themes, drivers, indicators, policies and links between them and
                  known companies or industries). Everything it adds starts as "proposed".
  data agent      records facts (an indicator's data series, relationships read in filings).
  code            validates every write, finds duplicates, moves links from proposed to tested to
                  confirmed on evidence, and logs each change in kg_log.

What moves a research link up (`refresh`), using the findings ledger:
  tested     a linked claim has at least one piece of evidence that counted (anecdotal doesn't)
  confirmed  the evidence puts it at 85%+, the claim is settled in the ledger (steady over several
             rounds, two kinds of evidence) and one supporting result was a strong pattern test
             (30+ cases, held out of sample, as reported by the worker and checked by ledger rules)
  archived   the evidence puts it at 15% or below
A claim narrower than its link only counts when it holds (kg_one_sided). An archived link may be tested
again but stays archived until a result that wasn't counted before supports it and its confidence is
above 30%; proposing it again changes nothing.
There is no backtest engine yet, so basis is recorded as "ledger" on every such link.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlparse

from sqlalchemy import and_, delete, func, insert, or_, select, update

from research_agent.engine.ledger import prob
from research_agent.graph import model as M
from research_agent.state import schema as S
from research_agent.state.store import Store, utcnow

N, A, E, F, LOG = S.kg_nodes, S.kg_aliases, S.kg_edges, S.kg_edge_findings, S.kg_log
ONE = S.kg_one_sided

HALF_LIFE_DAYS = 90
CONFIRM_AT, CONFIRM_FLOOR, REJECT_AT = 0.85, 0.70, 0.15
REOPEN_AT = 0.30              # well above REJECT_AT, so a link doesn't flip back and forth
MAX_LOG_ODDS = 3.0
SLICE_HOPS = 2
SLICE_LINKS = 60
SLICE_ARCHIVED = 15
KNOWN_IDEAS = 80
_LOCK = threading.Lock()          # workers of a round write from several threads


class GraphError(ValueError):
    """Bad graph input; the message goes back to the model."""


@dataclass
class Proposed:
    edge_id: int
    created: bool
    flip: int            # -1 when the existing link runs the other way than the proposal
    text: str


def decayed(confidence: float, evidence_at: datetime | None, now: datetime) -> float:
    """Confidence drifts back to 50% as its evidence ages (half-life 90 days)."""
    if evidence_at is None:
        return confidence
    age = max(0.0, (now - evidence_at).total_seconds() / 86400)
    return 0.5 + (confidence - 0.5) * 0.5 ** (age / HALF_LIFE_DAYS)


def label(n: dict) -> str:
    t = (n["attrs"] or {}).get("ticker")
    return f"{n['name']} ({t})" if t else n["name"]


def log_change(c, actor: str, action: str, *, node_id=None, edge_id=None, topic_id=None, drop_id=None,
               detail: str = "") -> None:
    c.execute(insert(LOG).values(at=utcnow(), actor=actor, action=action, node_id=node_id, edge_id=edge_id,
                                 topic_id=topic_id, drop_id=drop_id, detail=detail[:2000]))


class Graph:
    def __init__(self, store: Store):
        self.store, self.eng = store, store.eng

    # ---- reading --------------------------------------------------------------------------
    @staticmethod
    def _node(c, node_id: int) -> dict:
        return dict(c.execute(select(N).where(N.c.node_id == node_id)).mappings().one())

    def node(self, node_id: int) -> dict | None:
        with self.eng.connect() as c:
            r = c.execute(select(N).where(N.c.node_id == node_id)).mappings().first()
        return dict(r) if r else None

    def empty(self) -> bool:
        with self.eng.connect() as c:
            return c.execute(select(N.c.node_id).limit(1)).first() is None

    @staticmethod
    def _by_alias(c, aliases, types) -> list[dict]:
        q = (select(N).join(A, A.c.node_id == N.c.node_id)
             .where(A.c.alias.in_(list(aliases)), N.c.type.in_(list(types))).distinct())
        rows = [dict(r) for r in c.execute(q).mappings()]
        out = {}
        for r in rows:                          # merged nodes answer for the one they went into
            while r["merged_into"]:
                r = Graph._node(c, r["merged_into"])
            out[r["node_id"]] = r
        return sorted(out.values(), key=lambda r: (r["status"] == "archived", not r["backbone"], r["node_id"]))

    def _find(self, c, ref: str, type_: str) -> dict | None:
        """The node a name or identifier means, or None. Raises if it could be several companies."""
        ref = ref.strip()
        if type_ == "company":
            low = ref.lower().replace(" ", "")
            hits = self._by_alias(c, [low], ["company"]) if ":" in ref else []
            if not hits:
                hits = self._by_alias(c, [f"{p}:{low}" for p in ("nse", "us", "bse", "isin")]
                                      + [M.company_key(ref)], ["company"])
            if len(hits) > 1:
                raise GraphError(f"{ref!r} could be " + " or ".join(label(h) for h in hits[:5])
                                 + "; name it by exchange and symbol, e.g. NSE:HDFCBANK or US:IREN")
            return hits[0] if hits else None
        key = M.norm(ref, type_)
        hits = self._by_alias(c, [key], [type_])
        if not hits and type_ in M.IDEAS:       # the same idea may be filed as a theme or as a driver
            hits = self._by_alias(c, [key], M.IDEAS)
        return hits[0] if hits else None

    def _near(self, c, name: str, type_: str, floor: float = M.NEAR) -> list[tuple[float, dict]]:
        key = M.norm(name, type_)
        types = M.IDEAS if type_ in M.IDEAS else (type_,)
        rows = c.execute(select(N, A.c.alias).join(A, A.c.node_id == N.c.node_id)
                         .where(N.c.type.in_(types), N.c.status != "archived")).mappings()
        best: dict[int, tuple[float, dict]] = {}
        for r in rows:
            r = dict(r)
            s = M.similarity(key, r.pop("alias"))
            if s >= floor and s > best.get(r["node_id"], (0,))[0]:
                best[r["node_id"]] = (s, r)
        return sorted(best.values(), key=lambda x: (-x[0], x[1]["node_id"]))

    # ---- nodes ----------------------------------------------------------------------------
    @staticmethod
    def _add_alias(c, node_id: int, alias: str) -> None:
        alias = alias[:300]
        if c.execute(select(A.c.alias).where(A.c.alias == alias, A.c.node_id == node_id)).first() is None:
            c.execute(insert(A).values(alias=alias, node_id=node_id))

    def _add_node(self, c, type_: str, name: str, *, status: str, origin: str, actor: str, attrs: dict | None = None,
                  topic_id=None, drop_id=None) -> dict:
        now = utcnow()
        key = M.norm(name, type_)
        nid = c.execute(insert(N).values(type=type_, name=name.strip()[:300], key=key[:300], status=status,
                                         backbone=False, origin=origin, attrs=attrs or {}, topic_id=topic_id,
                                         created_at=now, updated_at=now)).inserted_primary_key[0]
        c.execute(insert(A).values(alias=key[:300], node_id=nid))
        log_change(c, actor, "node_add", node_id=nid, topic_id=topic_id, drop_id=drop_id, detail=f"{type_}: {name}")
        return self._node(c, nid)

    def _node_for(self, c, type_: str, name: str, *, creatable, origin: str, actor: str, topic_id=None,
                  drop_id=None) -> dict:
        """The existing node, a near-identical one, or a new one if this caller may add the type."""
        if type_ not in M.NODE_TYPES:
            raise GraphError(f"unknown node type {type_!r}; use one of {', '.join(M.NODE_TYPES)}")
        name = " ".join((name or "").split())
        if not 2 <= len(name) <= 120:
            raise GraphError("a node name needs 2 to 120 characters: a short noun phrase, not a sentence")
        n = self._find(c, name, type_)
        if n is None and type_ not in creatable:
            raise GraphError(f"no {type_} called {name!r}; companies, industries and places come from official lists. "
                             "Check the name with graph_lookup")
        if n is None:
            near = self._near(c, name, type_)
            if near and near[0][0] >= M.SAME:
                n = near[0][1]
                self._add_alias(c, n["node_id"], M.norm(name, type_))
                log_change(c, actor, "alias_add", node_id=n["node_id"], topic_id=topic_id, drop_id=drop_id,
                           detail=f"{name!r} read as {n['name']!r}")
            else:
                n = self._add_node(c, type_, name, status="proposed", origin=origin, actor=actor, topic_id=topic_id,
                                   drop_id=drop_id)
        if n["status"] == "archived":
            c.execute(update(N).where(N.c.node_id == n["node_id"]).values(status="proposed", updated_at=utcnow()))
            log_change(c, actor, "node_reopen", node_id=n["node_id"], topic_id=topic_id, drop_id=drop_id)
            n["status"] = "proposed"
        return n

    # ---- links from research ----------------------------------------------------------------
    def propose_link(self, *, src_type: str, src: str, rel: str, dst_type: str, dst: str, direction: str = "unclear",
                     strength: str = "medium", note: str = "", topic_id: int | None = None,
                     drop_id: int | None = None, actor: str = "research", origin: str = "research") -> Proposed:
        """A link research, or a price or filing screen, thinks may hold. Starts as proposed; raises
        GraphError if it isn't valid."""
        if rel not in M.RESEARCH_RELS:
            raise GraphError(f"unknown link type {rel!r}; use one of {', '.join(M.RESEARCH_RELS)}")
        if direction not in M.DIRECTIONS:
            raise GraphError(f"direction must be one of {', '.join(M.DIRECTIONS)}")
        strength = strength if strength in M.STRENGTHS else None
        gs = self.store.get_settings()
        with _LOCK, self.eng.begin() as c:
            kw = dict(creatable=M.RESEARCH_TYPES, origin=origin, actor=actor, topic_id=topic_id, drop_id=drop_id)
            a = self._node_for(c, src_type, src, **kw)
            b = self._node_for(c, dst_type, dst, **kw)
            a, rel, b = self._canonical(a, rel, b)
            if rel == "exposed_to" and a["type"] == "company" and b["type"] in M.IDEAS:
                a, rel, b = b, "drives", a         # the same idea said from the company's side
            d = M.DIRECTIONS[direction] if rel in ("drives", "exposed_to", "measures") else 0
            old = c.execute(select(E).where(E.c.src == a["node_id"], E.c.rel == rel,
                                            E.c.dst == b["node_id"])).mappings().first()
            if old is None and rel == "drives":    # a filing's revenue share, or a link from before this rule
                old = c.execute(select(E).where(E.c.src == b["node_id"], E.c.rel == "exposed_to",
                                                E.c.dst == a["node_id"])).mappings().first()
            text = f"{label(a)} {rel} {label(b)}"
            if old:
                shut = old["status"] == "archived"
                if old["direction"] == 0 and d and not shut:
                    c.execute(update(E).where(E.c.edge_id == old["edge_id"]).values(direction=d, updated_at=utcnow()))
                    log_change(c, actor, "link_edit", edge_id=old["edge_id"], topic_id=topic_id, drop_id=drop_id,
                               detail=f"direction {direction}")
                flip = -1 if d and old["direction"] and d != old["direction"] else 1
                told = (f"stays archived ({old['archived_why']}) until a new result supports it: {text}" if shut else
                        f"already in the graph ({old['status']}): {text}")
                return Proposed(old["edge_id"], False, flip, told
                                + ("; the graph has the opposite direction" if flip < 0 else ""))
            if topic_id is not None:             # new links count against the caps
                self._check_caps(c, gs, topic_id, drop_id)
            now = utcnow()
            vals = dict(direction=d, strength=strength, status="proposed", basis=None, confidence=0.5,
                        evidence_at=None, archived_why=None, note=note.strip()[:500], topic_id=topic_id,
                        created_at=now, updated_at=now)
            eid = c.execute(insert(E).values(src=a["node_id"], rel=rel, dst=b["node_id"], backbone=False,
                                             origin=origin, sources=[], **vals)).inserted_primary_key[0]
            log_change(c, actor, "link_add", edge_id=eid, topic_id=topic_id,
                       drop_id=drop_id, detail=text + (f" [{direction}]" if d else ""))
        return Proposed(eid, True, 1, f"proposed: {text}")

    @staticmethod
    def _canonical(a: dict, rel: str, b: dict) -> tuple[dict, str, dict]:
        """One way to write each fact: customer_of becomes supplier_of, competitors are ordered."""
        if rel == "customer_of":
            a, rel, b = b, "supplier_of", a
        if a["node_id"] == b["node_id"]:
            raise GraphError(f"both ends are the same node ({label(a)})")
        why = M.check_rel(rel, a["type"], b["type"])
        if why:
            raise GraphError(why)
        if rel == "competitor_of" and a["node_id"] > b["node_id"]:
            a, b = b, a
        return a, rel, b

    @staticmethod
    def _check_caps(c, gs, topic_id: int, drop_id: int | None) -> None:
        if drop_id is not None:
            n = c.execute(select(func.count()).select_from(LOG).where(
                LOG.c.drop_id == drop_id, LOG.c.action == "link_add")).scalar()
            if n >= gs.graph_links_per_round:
                raise GraphError(f"this round already added {n} links (limit {gs.graph_links_per_round})")
        n = c.execute(select(func.count()).select_from(E).where(
            E.c.topic_id == topic_id, E.c.status == "proposed")).scalar()
        if n >= gs.graph_open_links_per_topic:
            raise GraphError(f"this topic has {n} untested links waiting (limit {gs.graph_open_links_per_topic}); "
                             "test some of them first")

    def attach(self, edge_id: int, finding_id: int, stance: int, *, one_sided: bool = False) -> None:
        """This ledger claim tests this link. one_sided: the claim failing says nothing about the link."""
        with _LOCK, self.eng.begin() as c:
            c.execute(delete(F).where(F.c.edge_id == edge_id, F.c.finding_id == finding_id))
            c.execute(insert(F).values(edge_id=edge_id, finding_id=finding_id, stance=1 if stance >= 0 else -1))
            # once narrow, always narrow: a later plan can't turn the claim's old failures against the link
            if one_sided and not c.execute(select(ONE).where(ONE.c.edge_id == edge_id,
                                                             ONE.c.finding_id == finding_id)).first():
                c.execute(insert(ONE).values(edge_id=edge_id, finding_id=finding_id))

    def restore(self, edge_id: int, why: str, actor: str = "admin") -> str:
        """The admin says an archived link was judged on claims narrower than it: back to proposed, and
        those claims count from now on only if they hold."""
        with _LOCK, self.eng.begin() as c:
            e = c.execute(select(E).where(E.c.edge_id == edge_id)).mappings().first()
            if e is None or e["status"] != "archived" or e["backbone"]:
                raise GraphError(f"link {edge_id} is not an archived research link")
            have = set(c.execute(select(ONE.c.finding_id).where(ONE.c.edge_id == edge_id)).scalars())
            for fid in set(c.execute(select(F.c.finding_id).where(F.c.edge_id == edge_id)).scalars()) - have:
                c.execute(insert(ONE).values(edge_id=edge_id, finding_id=fid))
            now = utcnow()
            c.execute(update(E).where(E.c.edge_id == edge_id).values(
                status="proposed", basis=None, confidence=0.5, evidence_at=None, archived_why=None, created_at=now,
                updated_at=now))
            nodes = self._nodes(c, (e["src"], e["dst"]))
            for n in nodes.values():
                if n["status"] == "archived" and not n["merged_into"]:
                    c.execute(update(N).where(N.c.node_id == n["node_id"]).values(status="proposed", updated_at=now))
            text = f"{label(nodes[e['src']])} {e['rel']} {label(nodes[e['dst']])}"
            log_change(c, actor, "link_restore", edge_id=edge_id, topic_id=e["topic_id"], detail=f"{text}: {why}")
        return text

    # ---- promotion on ledger evidence ---------------------------------------------------------
    def refresh(self, edge_ids=None, *, now: datetime | None = None, topic_id=None, drop_id=None) -> list[dict]:
        """Recompute status and confidence of research links from the ledger. Returns the changes.
        Archived links are only looked at when named in edge_ids (a round has just tested them)."""
        now = now or utcnow()
        with self.eng.connect() as c:
            q = select(E).where(E.c.backbone.is_(False), or_(E.c.basis.is_(None), E.c.basis == "ledger"))
            q = q.where(E.c.status != "archived") if edge_ids is None else q.where(E.c.edge_id.in_(list(edge_ids)))
            edges = [dict(r) for r in c.execute(q).mappings()]
            links = [dict(r) for r in c.execute(
                select(F.c.edge_id, F.c.stance, S.findings.c.finding_id, S.findings.c.topic_id, S.findings.c.log_odds,
                       S.findings.c.status).join(S.findings, S.findings.c.finding_id == F.c.finding_id)
                .where(F.c.edge_id.in_([e["edge_id"] for e in edges]))).mappings()]
            one = {tuple(r) for r in c.execute(select(ONE.c.edge_id, ONE.c.finding_id))}
            shut = dict(c.execute(select(LOG.c.edge_id, func.max(LOG.c.at)).where(
                LOG.c.action == "link_archived", LOG.c.edge_id.in_([e["edge_id"] for e in edges]))
                .group_by(LOG.c.edge_id)).all())
        for x in links:
            x["one_sided"] = (x["edge_id"], x["finding_id"]) in one
        history = {}
        for t in {x["topic_id"] for x in links}:
            for h in self.store.ledger_history(t):
                history.setdefault(h.get("finding_id"), []).append(h)
        changes = []
        with _LOCK, self.eng.begin() as c:
            for e in edges:
                mine = [x for x in links if x["edge_id"] == e["edge_id"]]
                new = self._judge(e, mine, history, now)
                if e["status"] == "archived":
                    since = shut.get(e["edge_id"], e["updated_at"])
                    if new["basis"]:
                        c.execute(update(E).where(E.c.edge_id == e["edge_id"]).values(
                            confidence=new["confidence"], evidence_at=new["evidence_at"], basis="ledger"))
                    if new["confidence"] <= REOPEN_AT or not self._new_support(mine, history, since):
                        log_change(c, "code", "link_kept_shut", edge_id=e["edge_id"], topic_id=topic_id, drop_id=drop_id,
                                   detail=f"tested again, stays archived at {new['confidence']:.0%}")
                        continue
                if all(e[k] == v for k, v in new.items()):
                    continue
                c.execute(update(E).where(E.c.edge_id == e["edge_id"]).values(updated_at=now, **new))
                if new["status"] != e["status"]:
                    changes.append({"edge_id": e["edge_id"], "from": e["status"], "to": new["status"],
                                    "confidence": new["confidence"]})
                    log_change(c, "code", "link_" + new["status"], edge_id=e["edge_id"], topic_id=topic_id,
                               drop_id=drop_id, detail=f"{e['status']} to {new['status']} at "
                                                       f"{new['confidence']:.0%}")
            self._sync_nodes(c, {x for e in edges for x in (e["src"], e["dst"])}, now)
        return changes

    @staticmethod
    def _judge(e: dict, links: list[dict], history: dict, now: datetime) -> dict:
        lo, at, strong, settled = 0.0, None, False, False
        for x in links:
            if x["one_sided"] and x["log_odds"] <= 0:
                continue                               # the narrow claim doesn't hold: no news about the link
            for h in history.get(x["finding_id"], []):
                for ev in h.get("counted") or []:
                    if not ev.get("step"):
                        continue                       # anecdotal evidence moves nothing
                    at = max(at or h["at"], h["at"])
                    strong |= ev.get("bucket") == "strong" and ev["step"] * x["stance"] > 0
            lo += x["stance"] * x["log_odds"]
            settled |= x["status"] == "settled" and x["stance"] * x["log_odds"] > 0
        if at is None:
            return {"status": "proposed", "confidence": 0.5, "basis": None, "evidence_at": None, "archived_why": None}
        conf = round(prob(max(-MAX_LOG_ODDS, min(MAX_LOG_ODDS, lo))), 4)
        st, why = "tested", None
        if conf <= REJECT_AT:
            st, why = "archived", "the evidence contradicts it"
        elif conf >= CONFIRM_AT and strong and settled and decayed(conf, at, now) >= CONFIRM_FLOOR:
            st = "confirmed"
        return {"status": st, "confidence": conf, "basis": "ledger", "evidence_at": at, "archived_why": why}

    @staticmethod
    def _new_support(links: list[dict], history: dict, since: datetime) -> bool:
        """A result since then that speaks for the link and whose origin hadn't been counted for it before,
        under any wording of the claim."""
        counted = [(h["at"], ev.get("origin"), ev["step"] * x["stance"]) for x in links
                   for h in history.get(x["finding_id"], []) for ev in h.get("counted") or [] if ev.get("step")]
        old = {o for at, o, _ in counted if at <= since}
        return any(at > since and move > 0 and (o is None or o not in old) for at, o, move in counted)

    @staticmethod
    def _sync_nodes(c, node_ids, now: datetime) -> None:
        """A proposed node is as good as its best live link."""
        for nid in node_ids:
            n = c.execute(select(N.c.status, N.c.backbone).where(N.c.node_id == nid)).first()
            if n is None or n.backbone or n.status == "archived":
                continue
            sts = c.execute(select(E.c.status).where(or_(E.c.src == nid, E.c.dst == nid),
                                                     E.c.status != "archived")).scalars().all()
            best = max(sts, key=M.RANK.get, default="proposed")
            if best != n.status:
                c.execute(update(N).where(N.c.node_id == nid).values(status=best, updated_at=now))

    # ---- facts from the data agent --------------------------------------------------------------
    @staticmethod
    def is_pending(con, dataset: str) -> bool:
        """A feed table (ds_...) that doesn't exist yet: the feed being submitted will create it."""
        return dataset.startswith("ds_") and not con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [dataset]).fetchall()[0][0]

    def check_series(self, con, dataset: str, column: str, where: dict) -> int:
        """Rows behind a data series; raises GraphError if it doesn't exist."""
        cols = {r[0] for r in con.execute("SELECT column_name FROM information_schema.columns WHERE table_name = ?",
                                          [dataset]).fetchall()}
        if not cols:
            raise GraphError(f"no dataset {dataset!r} in the market database")
        bad = [x for x in [column, *where] if x not in cols]
        if bad:
            raise GraphError(f"{dataset} has no column {', '.join(map(repr, bad))}; it has {', '.join(sorted(cols))}")
        cond = " AND ".join(f'"{k}" = ?' for k in where)
        n = con.execute(f'SELECT count("{column}") FROM "{dataset}"' + (f" WHERE {cond}" if cond else ""),
                        list(where.values())).fetchall()[0][0]
        if not n:
            raise GraphError(f"{dataset}.{column} has no rows" + (f" where {where}" if where else ""))
        return n

    def link_series(self, con, *, indicator: str, dataset: str, column: str, where: dict | None = None,
                    topic_id=None, actor: str = "data agent") -> str:
        where = where or {}
        rows = self.check_series(con, dataset, column, where)
        with _LOCK, self.eng.begin() as c:
            n = self._node_for(c, "indicator", indicator, creatable=("indicator",), origin="data agent", actor=actor,
                               topic_id=topic_id)
            attrs = {**(n["attrs"] or {}), "series": {"dataset": dataset, "column": column, "where": where}}
            c.execute(update(N).where(N.c.node_id == n["node_id"]).values(attrs=attrs, updated_at=utcnow()))
            log_change(c, actor, "series_link", node_id=n["node_id"], topic_id=topic_id,
                       detail=f"{n['name']}: {dataset}.{column} {where or ''} ({rows} rows)")
        return f"{n['name']} now reads {dataset}.{column} ({rows} rows)"

    def check_fact(self, con, *, src: str, rel: str, dst_type: str, dst: str, source: str, known_hosts) -> dict:
        """Validate a relationship the data agent read somewhere. Returns {a, rel, b, kind}."""
        if rel not in M.FACT_RELS:
            raise GraphError(f"unknown relationship {rel!r}; use one of {', '.join(M.FACT_RELS)}")
        with self.eng.connect() as c:
            a, b = self._find(c, src, "company"), self._find(c, dst, dst_type)
            for n, ref in ((a, src), (b, dst)):
                if n is None:
                    raise GraphError(f"{ref!r} is not in the graph; it only knows listed companies and existing nodes")
            a, rel, b = self._canonical(a, rel, b)
            ids = [x for (x,) in c.execute(select(A.c.alias).where(
                A.c.node_id.in_([a["node_id"], b["node_id"]]), A.c.alias.like("cik:%")))]
        source = source.strip()
        host = (urlparse(source).hostname or "").lower().removeprefix("www.")
        if not host:                                   # an SEC accession number: must be a filing we hold
            row = con.execute("SELECT cik FROM filings WHERE accession = ?", [source]).fetchall()
            if not row:
                raise GraphError("source must be the URL you read, or the accession number of a filing in our "
                                 "filings table")
            if f"cik:{str(row[0][0]).zfill(10)}" not in ids:
                raise GraphError("that filing was not made by either company")
            return {"a": a, "rel": rel, "b": b, "kind": "filing", "source": source}
        if not any(host == h or host.endswith("." + h) for h in known_hosts):
            raise GraphError(f"{host} is not a source the scout reported")
        return {"a": a, "rel": rel, "b": b, "kind": "web", "source": source}

    def add_fact(self, con, *, share: float | None = None, note: str = "", topic_id=None, actor: str = "data agent",
                 **kw) -> str:
        """Record a relationship. One filing makes it tested; a second independent source confirms it."""
        f = self.check_fact(con, **kw)
        a, rel, b = f["a"], f["rel"], f["b"]
        if share is not None and not 0 <= share <= 1:
            raise GraphError("share is a fraction of revenue between 0 and 1")
        now = utcnow()
        with _LOCK, self.eng.begin() as c:
            old = c.execute(select(E).where(E.c.src == a["node_id"], E.c.rel == rel,
                                            E.c.dst == b["node_id"])).mappings().first()
            srcs = [s for s in (old["sources"] if old else []) if s["ref"] != f["source"]]
            srcs.append({"ref": f["source"], "kind": f["kind"], "at": now.date().isoformat()})
            origins = {s["ref"] if s["kind"] == "filing" else urlparse(s["ref"]).hostname for s in srcs}
            filed = any(s["kind"] == "filing" for s in srcs)
            st = "confirmed" if filed and len(origins) > 1 else "tested" if filed else "proposed"
            # a web page alone never lowers what research already established
            if old and M.RANK[old["status"]] > M.RANK[st]:
                st = old["status"]
            vals = dict(status=st, basis="source" if filed else (old["basis"] if old else None), sources=srcs,
                        archived_why=None, updated_at=now, **({"note": note.strip()[:500]} if note else {}),
                        **({"share": share} if share is not None else {}),
                        **({"confidence": {"tested": 0.8, "confirmed": 0.95}[st], "evidence_at": now} if filed else {}))
            if old:
                eid = old["edge_id"]
                c.execute(update(E).where(E.c.edge_id == eid).values(**vals))
            else:
                eid = c.execute(insert(E).values(src=a["node_id"], rel=rel, dst=b["node_id"], direction=0,
                                                 backbone=False, origin="data agent", topic_id=topic_id,
                                                 created_at=now, **{"confidence": 0.5, **vals})).inserted_primary_key[0]
            text = f"{label(a)} {rel} {label(b)}"
            log_change(c, actor, "fact_" + ("edit" if old else "add"), edge_id=eid, topic_id=topic_id,
                       detail=f"{text} ({st}; source {f['source']})")
            self._sync_nodes(c, {a["node_id"], b["node_id"]}, now)
        return f"{text} ({st})"

    # ---- what agents read ------------------------------------------------------------------------
    def _links_of(self, c, node_ids, *, hub: bool = True, limit: int = 400) -> list[dict]:
        """Live links touching these nodes. hub=False skips an industry's or place's member companies."""
        ids = list(node_ids)
        inward = E.c.dst.in_(ids)
        if not hub:
            inward = and_(inward, E.c.rel != "part_of")
        q = select(E).where(E.c.status != "archived", E.c.rel != "evidenced_by", or_(E.c.src.in_(ids), inward))
        return [dict(r) for r in c.execute(q.order_by(E.c.backbone, E.c.edge_id.desc()).limit(limit)).mappings()]

    def _nodes(self, c, ids) -> dict[int, dict]:
        ids = list(ids)
        out = {}
        for i in range(0, len(ids), 500):
            for r in c.execute(select(N).where(N.c.node_id.in_(ids[i:i + 500]))).mappings():
                out[r["node_id"]] = dict(r)
        return out

    @staticmethod
    def describe(e: dict, nodes: dict[int, dict], now: datetime) -> str:
        a, b = nodes[e["src"]], nodes[e["dst"]]
        bits = [e["status"]]
        if e["direction"]:
            bits.append("same direction" if e["direction"] > 0 else "opposite direction")
        if e["strength"]:
            bits.append(e["strength"])
        if e["share"] is not None:
            bits.append(f"{e['share']:.0%} of revenue")
        if not e["backbone"] and e["status"] != "proposed":
            bits.append(f"confidence {decayed(e['confidence'], e['evidence_at'] if e['basis'] == 'ledger' else None, now):.0%}")
        return f"{a['type']} {label(a)} {e['rel']} {b['type']} {label(b)} [{', '.join(bits)}]"

    def topic_companies(self, c, topic: dict) -> list[dict]:
        out = {}
        for s in topic["stocks"]:
            for n in self._by_alias(c, [f"{s['exchange']}:{s['symbol']}".lower()], ["company"]):
                out[n["node_id"]] = n
        return list(out.values())

    def slice(self, topic: dict, *, now: datetime | None = None, max_links: int = SLICE_LINKS) -> dict:
        """The part of the graph this topic needs: two steps out from its stocks and its own links."""
        now = now or utcnow()
        with self.eng.connect() as c:
            seeds = {n["node_id"] for n in self.topic_companies(c, topic)}
            own = [dict(r) for r in c.execute(select(E).where(
                E.c.topic_id == topic["topic_id"], E.c.status != "archived")).mappings()]
            seeds |= {x for e in own for x in (e["src"], e["dst"])}
            seen, frontier = {e["edge_id"]: (0, e) for e in own}, seeds
            visited = set(seeds)
            for hop in range(1, SLICE_HOPS + 1):
                nxt = set()
                for e in self._links_of(c, frontier, hub=False) if frontier else []:
                    seen.setdefault(e["edge_id"], (hop, e))
                    nxt |= {e["src"], e["dst"]}
                frontier = nxt - visited
                visited |= nxt
            nodes = self._nodes(c, {x for _, e in seen.values() for x in (e["src"], e["dst"])})
            order = sorted(seen.values(), key=lambda x: (x[0], x[1]["backbone"], -M.RANK[x[1]["status"]],
                                                         -x[1]["edge_id"]))[:max_links]
            stocks = {n["node_id"] for n in self.topic_companies(c, topic)}
            shut = [dict(r) for r in c.execute(select(E).where(
                E.c.status == "archived", E.c.backbone.is_(False), E.c.archived_why.not_like("duplicate of%"),
                E.c.archived_why.not_like("no longer%"),
                or_(E.c.topic_id == topic["topic_id"], E.c.src.in_(stocks), E.c.dst.in_(stocks)))
                .order_by(E.c.updated_at.desc()).limit(SLICE_ARCHIVED)).mappings()]
            nodes |= self._nodes(c, {x for e in shut for x in (e["src"], e["dst"])} - set(nodes))
            ideas = c.execute(select(N.c.name).where(N.c.type.in_(M.IDEAS), N.c.status != "archived")
                              .order_by(N.c.backbone.desc(), N.c.updated_at.desc()).limit(KNOWN_IDEAS)).scalars().all()
        shown = {x for _, e in order for x in (e["src"], e["dst"])}
        gaps = [nodes[i]["name"] for i in shown if nodes[i]["type"] == "indicator"
                and not (nodes[i]["attrs"] or {}).get("series")]
        ideas_waiting = [{"src": nodes[e["src"]]["name"], "rel": e["rel"],
                          "dst": nodes[e["dst"]]["attrs"].get("ticker") or nodes[e["dst"]]["name"],
                          "direction": M.direction_word(e["direction"]), "found_in": e["origin"], "why": e["note"]}
                         for _, e in seen.values() if e["origin"] in M.SCREENS and e["status"] == "proposed"]
        return {"suggested_links": ideas_waiting, "links": [self.describe(e, nodes, now) for _, e in order], "known_themes_and_drivers": list(ideas),
                "archived_links": [f"{self.describe(e, nodes, now)}: {e['archived_why']}" for e in shut],
                "indicators_without_data": sorted(gaps)}

    def lookup(self, ref: str, *, now: datetime | None = None, limit: int = 40) -> dict:
        """One node with its links and data series, or the closest names."""
        now = now or utcnow()
        with self.eng.connect() as c:
            hits: dict[int, dict] = {}
            for t in M.NODE_TYPES:
                try:
                    n = self._find(c, ref, t)
                except GraphError as e:
                    return {"error": str(e)}
                if n:
                    hits[n["node_id"]] = n
            if not hits:
                return {"error": f"nothing called {ref!r}", "similar": [f"{n['type']} {label(n)}"
                                                                       for n in self.search(ref, 8)]}
            links = self._links_of(c, hits, limit=limit)
            nodes = self._nodes(c, {x for e in links for x in (e["src"], e["dst"])} | set(hits))
        return {"nodes": [{"type": n["type"], "name": label(n), "status": n["status"],
                           **({"data_series": n["attrs"]["series"]} if (n["attrs"] or {}).get("series") else {})}
                          for n in hits.values()],
                "links": [self.describe(e, nodes, now) for e in links],
                **({"note": f"first {limit} links"} if len(links) == limit else {})}

    def search(self, text: str, limit: int = 25) -> list[dict]:
        words = [w for w in M._ascii(text).split() if w][:6]
        if not words:
            return []
        with self.eng.connect() as c:
            q = select(N).join(A, A.c.node_id == N.c.node_id).where(
                N.c.merged_into.is_(None), and_(*[or_(A.c.alias.contains(M._stem(w), autoescape=True),
                                                       func.lower(N.c.name).contains(w, autoescape=True))
                                                  for w in words])).distinct()
            return [dict(r) for r in c.execute(q.order_by(N.c.backbone, func.length(N.c.name)).limit(limit)).mappings()]

    # ---- upkeep: merge, keep apart, archive --------------------------------------------------------
    def merge(self, dup_id: int, keep_id: int, actor: str = "code") -> str:
        """Fold one node into another: links, evidence and names move; the duplicate is archived."""
        with _LOCK, self.eng.begin() as c:
            dup, keep = self._node(c, dup_id), self._node(c, keep_id)
            if dup_id == keep_id or dup["merged_into"] or keep["merged_into"]:
                raise GraphError("one of these was already merged")
            if dup["backbone"]:
                raise GraphError(f"{label(dup)} is part of the backbone; merge the other one into it")
            if dup["type"] != keep["type"] and not {dup["type"], keep["type"]} <= set(M.IDEAS):
                raise GraphError("only nodes of the same type can be merged")
            now = utcnow()
            for e in [dict(r) for r in c.execute(select(E).where(or_(E.c.src == dup_id, E.c.dst == dup_id))).mappings()]:
                src, dst = (keep_id if x == dup_id else x for x in (e["src"], e["dst"]))
                a, b = self._node(c, src), self._node(c, dst)
                twin = c.execute(select(E).where(E.c.src == src, E.c.rel == e["rel"], E.c.dst == dst)).mappings().first()
                if src == dst or M.check_rel(e["rel"], a["type"], b["type"]):
                    c.execute(update(E).where(E.c.edge_id == e["edge_id"]).values(
                        status="archived", archived_why="no longer a valid link after a merge", updated_at=now))
                elif twin is None:
                    c.execute(update(E).where(E.c.edge_id == e["edge_id"]).values(src=src, dst=dst, updated_at=now))
                else:
                    self._fold_edge(c, e, dict(twin), now)
            for al in c.execute(select(A.c.alias).where(A.c.node_id == dup_id)).scalars().all():
                self._add_alias(c, keep_id, al)
            attrs = {**(dup["attrs"] or {}), **(keep["attrs"] or {})}
            c.execute(update(N).where(N.c.node_id == keep_id).values(attrs=attrs, updated_at=now))
            c.execute(update(N).where(N.c.node_id == dup_id).values(status="archived", merged_into=keep_id,
                                                                    updated_at=now))
            log_change(c, actor, "node_merge", node_id=keep_id, detail=f"{dup['name']!r} into {keep['name']!r}")
            self._sync_nodes(c, {keep_id}, now)
        return f"{dup['name']} merged into {keep['name']}"

    @staticmethod
    def _fold_edge(c, e: dict, twin: dict, now: datetime) -> None:
        flip = -1 if e["direction"] and twin["direction"] and e["direction"] != twin["direction"] else 1
        have = set(c.execute(select(F.c.finding_id).where(F.c.edge_id == twin["edge_id"])).scalars())
        for f in c.execute(select(F).where(F.c.edge_id == e["edge_id"])).mappings().all():
            if f["finding_id"] not in have:
                c.execute(insert(F).values(edge_id=twin["edge_id"], finding_id=f["finding_id"],
                                           stance=f["stance"] * flip))
                if c.execute(select(ONE).where(ONE.c.edge_id == e["edge_id"], ONE.c.finding_id == f["finding_id"])).first():
                    c.execute(insert(ONE).values(edge_id=twin["edge_id"], finding_id=f["finding_id"]))
        refs = {s["ref"] for s in twin["sources"]}
        vals = {"sources": twin["sources"] + [s for s in e["sources"] if s["ref"] not in refs]}
        if not twin["backbone"] and M.RANK[e["status"]] > M.RANK[twin["status"]] and flip > 0:
            vals |= {k: e[k] for k in ("status", "basis", "confidence", "evidence_at", "archived_why")}
        c.execute(update(E).where(E.c.edge_id == twin["edge_id"]).values(updated_at=now, **vals))
        c.execute(update(E).where(E.c.edge_id == e["edge_id"]).values(
            status="archived", archived_why=f"duplicate of link {twin['edge_id']}", updated_at=now))

    def one_way(self) -> int:
        """Research links stored as "company exposed_to driver" become "driver drives company", or are
        folded into that link if it exists too."""
        n = 0
        with _LOCK, self.eng.begin() as c:
            now = utcnow()
            for e in [dict(r) for r in c.execute(select(E).where(
                    E.c.rel == "exposed_to", E.c.backbone.is_(False), E.c.share.is_(None), E.c.status != "archived",
                    or_(E.c.basis.is_(None), E.c.basis == "ledger"))).mappings()]:
                a, b = self._node(c, e["src"]), self._node(c, e["dst"])
                if a["type"] != "company" or b["type"] not in M.IDEAS:
                    continue
                twin = c.execute(select(E).where(E.c.src == e["dst"], E.c.rel == "drives", E.c.dst == e["src"])).mappings().first()
                if twin:
                    self._fold_edge(c, e, dict(twin), now)
                else:
                    c.execute(update(E).where(E.c.edge_id == e["edge_id"]).values(src=e["dst"], rel="drives", dst=e["src"],
                                                                                  updated_at=now))
                log_change(c, "code", "link_edit", edge_id=e["edge_id"], topic_id=e["topic_id"],
                           detail=f"{label(b)} drives {label(a)}: the same link said from the company's side"
                                  + (f", folded into link {twin['edge_id']}" if twin else ""))
                n += 1
        return n

    def keep_apart(self, a_id: int, b_id: int, actor: str = "admin") -> None:
        """The admin says two similar names are different things; they aren't listed again."""
        with _LOCK, self.eng.begin() as c:
            a, b = self._node(c, a_id), self._node(c, b_id)
            attrs = {**(a["attrs"] or {})}
            attrs["distinct_from"] = sorted({*attrs.get("distinct_from", []), b_id})
            c.execute(update(N).where(N.c.node_id == a_id).values(attrs=attrs, updated_at=utcnow()))
            log_change(c, actor, "keep_apart", node_id=a_id, detail=f"{a['name']!r} is not {b['name']!r}")

    def duplicates(self) -> list[tuple[float, dict, dict]]:
        """Pairs of live ideas, indicators and policies with similar names: (score, duplicate, keep)."""
        with self.eng.connect() as c:
            rows = [dict(r) for r in c.execute(select(N).where(
                N.c.type.in_(M.RESEARCH_TYPES), N.c.status != "archived").order_by(N.c.node_id)).mappings()]
        out = []
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                if a["backbone"] and b["backbone"]:
                    continue
                if a["type"] != b["type"] and not {a["type"], b["type"]} <= set(M.IDEAS):
                    continue
                if b["node_id"] in (a["attrs"] or {}).get("distinct_from", []) or \
                        a["node_id"] in (b["attrs"] or {}).get("distinct_from", []):
                    continue
                s = M.similarity(a["key"], b["key"])
                if s >= M.NEAR:
                    dup, keep = (a, b) if b["backbone"] or (not a["backbone"] and M.RANK[b["status"]] > M.RANK[a["status"]]) \
                        else (b, a)
                    out.append((round(s, 2), dup, keep))
        return sorted(out, key=lambda x: -x[0])

    # ---- the map on the dashboard ----------------------------------------------------------------------
    def around(self, ref: str, *, archived: bool = False, per_side: int = 14, now: datetime | None = None) -> dict:
        """One node in the middle and what it is linked to: what points at it, and what it points at."""
        now = now or utcnow()
        with self.eng.connect() as c:
            mid = None
            if ref.isdigit():
                r = c.execute(select(N).where(N.c.node_id == int(ref))).mappings().first()
                mid = dict(r) if r else None
            for t in () if mid else M.NODE_TYPES:
                try:
                    mid = mid or self._find(c, ref, t)
                except GraphError as e:
                    return {"error": str(e)}
            if mid is None:
                return {"error": f"nothing called {ref!r}", "similar": [
                    {"id": n["node_id"], "name": label(n)} for n in self.search(ref, 8)]}
            if mid["merged_into"]:
                mid = self._node(c, mid["merged_into"])
            i = mid["node_id"]
            sides, more = [], {}
            for side, mine in (("in", E.c.dst), ("out", E.c.src)):
                q = select(E).where(mine == i)
                if not archived:
                    q = q.where(E.c.status != "archived")
                n = c.execute(select(func.count()).select_from(q.subquery())).scalar()
                # what research says first, then the fixed links
                rows = c.execute(q.order_by(E.c.backbone, E.c.status == "archived", E.c.confidence.desc(), E.c.edge_id)
                                 .limit(per_side)).mappings()
                sides += [(side, dict(r)) for r in rows]
                more[side] = max(0, n - per_side)
            nodes = self._nodes(c, {x for _, e in sides for x in (e["src"], e["dst"])} | {i})
        def node(n):
            return {"id": n["node_id"], "name": n["name"], "type": n["type"], "ticker": (n["attrs"] or {}).get("ticker"),
                    "status": n["status"]}
        links = []
        for side, e in sides:
            conf = None if e["backbone"] or e["status"] == "proposed" else round(decayed(
                e["confidence"], e["evidence_at"] if e["basis"] == "ledger" else None, now), 2)
            links.append({"id": e["edge_id"], "side": side, "rel": e["rel"], "direction": e["direction"], "status": e["status"],
                          "confidence": conf, "fixed": bool(e["backbone"]), "text": self.describe(e, nodes, now),
                          "node": node(nodes[e["src"] if side == "in" else e["dst"]])})
        return {"center": node(mid), "links": links, "more": more}

    def link_detail(self, edge_id: int, now: datetime | None = None) -> dict | None:
        """One link: why it is there, the claims that test it, and how its status and confidence changed."""
        now = now or utcnow()
        with self.eng.connect() as c:
            e = c.execute(select(E).where(E.c.edge_id == edge_id)).mappings().first()
            if e is None:
                return None
            e = dict(e)
            nodes = self._nodes(c, (e["src"], e["dst"]))
            one = set(c.execute(select(ONE.c.finding_id).where(ONE.c.edge_id == edge_id)).scalars())
            claims = [{"claim": f["claim"], "topic_id": f["topic_id"], "confidence": round(prob(f["log_odds"]), 2),
                       "for": f["stance"] > 0, "only_if_true": f["finding_id"] in one, "status": f["status"]}
                      for f in c.execute(select(F.c.stance, S.findings).join(S.findings, S.findings.c.finding_id == F.c.finding_id)
                                         .where(F.c.edge_id == edge_id).order_by(S.findings.c.finding_id)).mappings()]
            log = [{"at": r["at"], "what": r["action"].removeprefix("link_").replace("_", " "), "detail": r["detail"] or ""}
                   for r in c.execute(select(LOG).where(LOG.c.edge_id == edge_id).order_by(LOG.c.log_id)).mappings()]
        return {"id": edge_id, "text": self.describe(e, nodes, now), "note": e["note"] or "", "origin": e["origin"],
                "fixed": bool(e["backbone"]), "archived_why": e["archived_why"], "topic_id": e["topic_id"],
                "sources": [s.get("ref") for s in e["sources"] or []], "claims": claims, "history": log}

    # ---- numbers for the dashboard -------------------------------------------------------------------
    def counts(self) -> dict:
        with self.eng.connect() as c:
            nodes = [tuple(r) for r in c.execute(select(N.c.type, N.c.backbone, N.c.status, func.count())
                                                 .group_by(N.c.type, N.c.backbone, N.c.status))]
            edges = [tuple(r) for r in c.execute(select(E.c.rel, E.c.backbone, E.c.status, func.count())
                                                 .group_by(E.c.rel, E.c.backbone, E.c.status))]
        return {"nodes": nodes, "edges": edges}

    def overview(self) -> dict:
        """Totals for the health page."""
        n = self.counts()
        links = {st: sum(k for _, bb, s, k in n["edges"] if s == st and not bb) for st in M.STATUSES}
        return {"empty": not n["nodes"], "links": links,
                "companies": sum(k for t, _, s, k in n["nodes"] if t == "company" and s != "archived"),
                "backbone_links": sum(k for _, bb, s, k in n["edges"] if bb and s != "archived")}

    def research_links(self, limit: int = 100) -> list[dict]:
        """Live links that aren't backbone, newest first, described."""
        now = utcnow()
        with self.eng.connect() as c:
            rows = [dict(r) for r in c.execute(select(E).where(E.c.backbone.is_(False), E.c.status != "archived")
                                               .order_by(E.c.edge_id.desc()).limit(limit)).mappings()]
            nodes = self._nodes(c, {x for e in rows for x in (e["src"], e["dst"])})
        return [{"text": self.describe(e, nodes, now), "topic_id": e["topic_id"], "at": e["created_at"]} for e in rows]

    def archived_links(self, limit: int = 100) -> list[dict]:
        """Archived research links, latest first, described."""
        now = utcnow()
        with self.eng.connect() as c:
            rows = [dict(r) for r in c.execute(select(E).where(E.c.backbone.is_(False), E.c.status == "archived")
                                               .order_by(E.c.updated_at.desc()).limit(limit)).mappings()]
            nodes = self._nodes(c, {x for e in rows for x in (e["src"], e["dst"])})
        return [{"edge_id": e["edge_id"], "text": self.describe(e, nodes, now), "why": e["archived_why"]} for e in rows]

    def changes(self, limit: int = 40, actions=None) -> list[dict]:
        q = select(LOG).order_by(LOG.c.log_id.desc()).limit(limit)
        if actions:
            q = q.where(LOG.c.action.in_(actions))
        with self.eng.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

