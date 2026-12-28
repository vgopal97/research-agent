"""The drop as an article: what the writer is told is proven, and what code refuses to let through."""

import json
import re

from research_agent.engine import drop as D
from research_agent.engine import readiness as R
from research_agent.engine.render import render_html, strip_admin
from test_engine import FakeModel, make_topic, market_db, mkt, run, store  # noqa: F401


def para(text, ids=(), fids=(), certainty="established"):
    return {"text": text, "evidence_ids": list(ids), "finding_ids": list(fids), "certainty": certainty}


def test_standing():
    assert [R.standing(p, {"quant"}) for p in (0.7, 0.69, 0.31, 0.3)] == ["proven", "open", "open", "disproved"]
    assert R.standing(0.9, {"web"}) == "open" and R.standing(0.9, {"web", "filings"}) == "proven"


def test_certainty_check():
    out = {"sections": [{"heading": "h", "paragraphs": [
        para("leans on open", [1], [7]), para("nothing cited"), para("web only", [9]), para("fine", [1], [3]),
        para("said to be open", [], [7], "unsettled")]}]}
    bad = D.DropRun.check_certainty(out, is_open={7}, solid={1})
    assert [b["where"][-2] for b in bad] == ["0", "1", "2"] and "F7" in bad[0]["text"]


def test_odds_must_add_up():
    odds = lambda *n: D.DropRun.odds_problem({"cases": [{"odds_in_10": i} for i in n]})  # noqa: E731
    assert odds() is None and odds(2, 5, 3) is None and odds(0, 0, 0) is None
    assert odds(2, 5, 2) and odds(0, 5, 5)


def test_ids_leave_the_text():
    assert D.without_ids({"a": ["Up 4% (E12, F3).", "Cash [E1; E2] fell"]}) == {"a": ["Up 4%.", "Cash fell"]}
    assert D.without_ids("Bitcoin (BTC) in H1 (H1 2026)") == "Bitcoin (BTC) in H1 (H1 2026)"


def test_sources_in_words():
    e = {"source_type": "tool", "content": "{}", "source_ref":
         'price_stats {"end": "2026-12-23", "start": "2026-11-25", "symbol": "IREN"} (worker H1)'}
    assert D.source_of(e)["text"] == "Price history of IREN, 2026-11-25 to 2026-12-23"
    assert D.source_of({**e, "source_ref": "sql {}"})["text"] == "Query of the research database"


def test_one_filing_read_twice_is_one_source(store, market_db, mkt):  # noqa: F811
    filing = json.dumps({"url": "https://www.sec.gov/x/iren-20260930.htm", "title": "iren-20260930"})
    tid = make_topic(store, market_db)
    ids = []

    def edit(out, material, n):
        ids[:] = [store.add_evidence(tid, None, "filing", f"fetch_page {{}} {i}", filing) for i in range(2)]
        out["sections"][0]["paragraphs"].append(para("As filed.", ids, certainty="unsettled"))
    _, r = run(store, market_db, Writer(mkt, edit), tid)
    r.sources |= {i: D.source_of({"source_type": "filing", "content": filing}) for i in ids}
    html = render_html(r)
    assert html.count("IREN report to 2026-09-30 (sec.gov)") == 1 and f"E{ids[0]}, E{ids[1]}" in html


class Writer(FakeModel):
    """Writes the scripted article; keeps the prompts it got."""
    def __init__(self, mkt, edit):  # noqa: F811
        super().__init__(mkt)
        self.edit, self.prompts = edit, []

    def compose(self, prompt):
        self.compose_calls += 1             # skip the base script's deliberate wrong number
        self.prompts.append(prompt)
        out = super().compose(prompt)
        self.edit(out, json.loads(prompt[prompt.index("{"):prompt.index("\n\nRules:")]), len(self.prompts))
        return out


def test_article_layout_and_admin_only_notes(store, market_db, mkt):  # noqa: F811
    def edit(out, material, n):
        out["cases"] = [{"name": "Bull", "text": "It keeps leading.", "evidence_ids": [], "odds_in_10": 4},
                        {"name": "Bear", "text": "It fades.", "evidence_ids": [], "odds_in_10": 6}]
    tid = make_topic(store, market_db)
    w = Writer(mkt, edit)
    did, r = run(store, market_db, w, tid)
    html = store.get_drop(tid, did)["email_html"]
    public = strip_admin(html)
    assert len(w.prompts) == 1 and "Bull (roughly 4 in 10)." in public and "rough judgement" in public
    assert public.index("ALPHA leads") < public.index("How the view moved") < public.index("Sources")
    assert "Price history of ALPHA" in public and re.search(r"\[1\]", public) and not re.search(r"\(E\d+\)", public)
    assert "One window only." in html and "One window only." not in public
    assert "No ownership data." in html and "No ownership data." not in public


def test_open_claim_stated_as_fact_is_sent_back_then_held(store, market_db, mkt):  # noqa: F811
    def edit(out, material, n):
        claim = next(c for c in material["research_so_far"] if c["standing"] == "open")
        out["sections"][0]["paragraphs"][0]["finding_ids"] = [claim["finding_id"]]
    tid = make_topic(store, market_db)
    w = Writer(mkt, edit)
    did, r = run(store, market_db, w, tid)
    assert len(w.prompts) == 2 and "relies on open claim" in w.prompts[1]
    assert r.overstated and not next(g for g in r.gates if g["gate"] == D.HOLD_GATES[2])["ok"]
    assert store.get_drop(tid, did)["status"] == "done"          # asked for by the admin: sent, and noted
    assert "nothing open is stated as established — sections[0]" in store.get_drop(tid, did)["email_html"]

    tid = make_topic(store, market_db, first_drop_max_days=30)
    did = store.request_drop(tid, trigger="schedule", actor="scheduler")
    store.request_drop = lambda t: did
    run(store, market_db, Writer(mkt, edit), tid)
    d = store.get_drop(tid, did)
    assert d["status"] == "held" and "stated as established" in d["summary"], d


def test_writer_gets_earlier_proof_and_must_cite_it(store, market_db, mkt):  # noqa: F811
    """A claim proven in an earlier drop comes with its evidence; its figures only count where cited."""
    tid = make_topic(store, market_db)
    did0, _ = run(store, market_db, Writer(mkt, lambda *a: None), tid)
    fid = store.add_finding(tid, "ALPHA has a big order book", log_odds=2.0)
    eid = store.add_evidence(tid, did0, "tool", "sql {}", json.dumps({"orders": 98765.4}))
    store.update_finding(tid, fid, log_odds=2.0, evidence_ids=[eid], status="open", drop_id=did0, detail={
        "result": "supports", "summary": "Orders of 98,765.4.", "cited": [eid], "counted": [1], "kinds": ["filings"]})
    seen = {}

    def edit(out, material, n):
        seen.update(material)
        out["sections"][0]["paragraphs"].append(para("Orders are 98,765.4.", [eid] if n > 1 else [], [fid]))
    w = Writer(mkt, edit)
    did, r = run(store, market_db, w, tid)
    first = seen["research_so_far"][0]
    assert first["finding_id"] == fid and first["standing"] == "proven" and f"E{eid}" in seen["evidence"]
    assert len(w.prompts) == 2 and "98,765.4" in w.prompts[1].split("could not trace")[1]
    assert r.unverified == [] and r.overstated == []
