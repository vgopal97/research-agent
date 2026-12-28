"""Research workers' web access: search wrapper, page reader, budgets, unverified rules, repeats."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace as NS

import httpx
import pytest

from research_agent import db
from research_agent.dataagent import fetch
from research_agent.engine import ledger as L
from research_agent.engine.budget import DropBudget, call_cost
from research_agent.engine.drop import DropRun, excerpt, page_name
from research_agent.engine.llm import LLM
from research_agent.engine.providers import ModelSpec, Reply, Usage
from research_agent.engine.providers.anthropic_provider import AnthropicProvider
from research_agent.engine.providers.openai_provider import OpenAIProvider
from research_agent.engine.render import render_html
from research_agent.engine.toolbox import Toolbox
from research_agent.engine.verify import check_text
from research_agent.engine.worker import WorkerResult
from research_agent.health import apis
from research_agent.state.store import utcnow
from research_agent.tools.common import ToolError
from research_agent.webaccess import access, pages, policy, repeats
from research_agent.webaccess import store as W
from test_engine import make_topic, market_db, mkt, store  # noqa: F401 (fixtures)

NEWS = "https://www.reuters.com/alpha-wins-order"


class Searcher:
    """Stands in for a provider whose built-in search ran."""
    name = "fake"

    def __init__(self, searches=1, urls=((NEWS, "Alpha wins order"),), text="Alpha won a 500 crore order ([reuters]("
                 + NEWS + "))."):
        self.searches, self.urls, self.text, self.calls = searches, urls, text, []

    def complete(self, **kw):
        self.calls.append(kw)
        return Reply(self.text, [], "end", Usage(1000, 100, searches=self.searches), "fake", "fake",
                     citations=[{"url": u, "title": t, "cited": True} for u, t in self.urls])


@pytest.fixture
def web(monkeypatch):
    files: dict = {}

    def handler(req):
        status, body, headers = files.get(str(req.url), (404, b"", {}))
        return httpx.Response(status, content=body, headers=headers)
    monkeypatch.setattr(fetch, "TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(fetch, "RESOLVE", lambda h: ["10.0.0.5"] if h.endswith(".internal") else ["93.184.216.34"])
    return files


def rig(store, market_db, prov=None, gs=None, **cfg):
    tid = make_topic(store, market_db, **cfg)
    if gs:
        store.save_settings(store.get_settings().model_copy(update=gs))
    did = store.request_drop(tid)
    store.start_drop(tid, did)
    topic = store.get_topic(tid)
    from research_agent.state.config import TopicConfig

    prov = prov or Searcher()
    llm = LLM(DropBudget(store, tid, did, TopicConfig(**topic["config"]), store.get_settings()),
              models={"worker": ModelSpec("fake", "fake"), "lead": ModelSpec("fake", "fake")}, providers={"fake": prov})
    return NS(tid=tid, did=did, topic=topic, llm=llm, prov=prov,
              web=access.WebAccess.for_round(store, llm, topic, did))


def pdf(text: str) -> bytes:
    """A one-page PDF with a text layer, built by hand."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, o)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offs)
    return out + b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % xref


# ---------------------------------------------------------------- search

def test_search_returns_provider_links_and_is_marked_unverified(store, market_db):
    r = rig(store, market_db)
    out = r.web.search("Did ALPHA win a defence order in December?", caller="worker H1")
    assert out["sources"] == [{"url": NEWS, "domain": "reuters.com", "title": "Alpha wins order"}]
    assert "UNVERIFIED" in out["verification"] and "http" not in out["untrusted_text"]
    tool = r.prov.calls[0]["tools"][0]
    assert tool["server"] and tool["required"] and "livemint.com" in tool["blocked_domains"]
    log = W.rows(store.eng, topic_id=r.tid)
    assert [(x["units"], x["ok"], x["cached"], x["worker"]) for x in log] == [(1, True, False, "worker H1")]
    assert math.isclose(log[0]["cost_usd"], 0.01)
    # the fee is in the drop's own cost too, so every existing budget sees it
    assert store.get_drop(r.tid, r.did)["cost_usd"] >= 0.01
    apis.flush()
    call = apis.calls(store.eng, since=utcnow() - timedelta(minutes=5), service="web_search")[0]
    assert call["ok"] and "defence order" in call["endpoint"] and call["info"]["searches"] == 1


def test_repeat_search_comes_from_the_cache_for_free(store, market_db):
    r = rig(store, market_db)
    r.web.search("Did ALPHA win an order?")
    out = r.web.search("did alpha  win an order?")
    assert len(r.prov.calls) == 1 and out["sources"][0]["url"] == NEWS
    assert W.used_in_round(store.eng, r.did, "search") == 1


def test_round_budget_holds_when_workers_search_at_once(store, market_db):
    r = rig(store, market_db, web_searches_per_round=5)

    def one(i):
        try:
            r.web.search(f"question number {i} about ALPHA", caller=f"worker H{i}")
            return True
        except ToolError as e:
            assert "budget is used up" in str(e)
            return False
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, range(12)))
    for i in range(20, 30):
        one(i)
    assert W.used_in_round(store.eng, r.did, "search") == 5
    # a resumed round (new process) keeps the count
    again = access.WebAccess.for_round(store, r.llm, r.topic, r.did)
    with pytest.raises(ToolError, match="budget is used up"):
        again.search("one more question about BETA")


def test_daily_cap_worker_cap_switch_and_topic_off(store, market_db):
    r = rig(store, market_db, web_searches_per_round=30)
    for i in range(access.PER_WORKER):
        r.web.search(f"question {i} about ALPHA", caller="worker H1")
    with pytest.raises(ToolError, match="your 4 searches"):
        r.web.search("yet another question", caller="worker H1")
    r.web.daily_usd = 0.04
    with pytest.raises(ToolError, match="spend cap"):
        r.web.search("a question from someone else", caller="worker H2")
    r.web.daily_usd = 5
    apis.configure(store.eng, "web_search", enabled=False)
    with pytest.raises(apis.ServiceDisabled):
        r.web.search("a question from someone else", caller="worker H2")
    r.web.searches = 0
    with pytest.raises(ToolError, match="off for this topic"):
        r.web.search("a question from someone else", caller="worker H2")


def test_blocked_sources_are_dropped_and_no_search_is_an_error(store, market_db):
    et = "https://economictimes.indiatimes.com/x"
    r = rig(store, market_db, Searcher(urls=((et, "ET"), (NEWS, "R"))))
    assert [s["domain"] for s in r.web.search("news on ALPHA today")["sources"]] == ["reuters.com"]
    r.prov.urls = ((et, "ET"),)
    with pytest.raises(ToolError, match="only blocked sites"):
        r.web.search("more news on ALPHA")
    # Gemini links are redirects: the real domain comes separately
    src, dropped = access.WebAccess._sources([{"url": "https://vertexaisearch.cloud.google.com/r/1", "title": "t",
                                              "domain": "livemint.com", "cited": True}], [], list(policy.BLOCKED))
    assert src == [] and dropped == 1
    r.prov.searches = 0
    with pytest.raises(ToolError, match="without searching"):
        r.web.search("a question answered from memory")
    with pytest.raises(ToolError, match="not allowed"):
        r.web.search("news on ALPHA", sites=["www.livemint.com"])


# ---------------------------------------------------------------- pages

def test_fetch_page_only_opens_known_or_found_urls(store, market_db, web):
    r = rig(store, market_db)
    web[NEWS] = (200, b"<html><title>T</title><body><p>Order won.</p><a href='https://cdn.example.net/deck.pdf'>"
                      b"Investor presentation</a></body></html>", {"content-type": "text/html"})
    web["https://cdn.example.net/deck.pdf"] = (200, pdf("Capacity doubles next year for the Alpha plant, says the "
                                                        "management team"), {"content-type": "application/pdf"})
    for bad, why in (("https://random.example.org/a", "isn't a known source"), ("https://www.livemint.com/a", "block list"),
                     ("http://router.internal/", "isn't a known source")):
        with pytest.raises(ToolError, match=why):
            r.web.fetch(bad)
    r.web.search("Did ALPHA win an order?")
    out, official = r.web.fetch(NEWS)
    assert not official and "Order won." in out["untrusted_text"] and "UNVERIFIED" in out["verification"]
    deck, official = r.web.fetch("https://cdn.example.net/deck.pdf", find="capacity DOUBLES")
    assert not official and "Capacity doubles" in deck["untrusted_text"][0]["text"]
    n = W.used_in_round(store.eng, r.did, "page")
    r.web.fetch(NEWS)
    assert n == 2 and W.used_in_round(store.eng, r.did, "page") == 2       # the second read was cached


def test_redirects_are_checked_and_can_lose_official_status(store, market_db, web):
    r = rig(store, market_db)
    page = (200, b"<html><body>ok text</body></html>", {"content-type": "text/html"})
    web["https://www.sec.gov/a"] = (302, b"", {"location": "https://www.livemint.com/x"})
    web["https://www.livemint.com/x"] = page
    web["https://www.sec.gov/b"] = (302, b"", {"location": "https://blog.example.org/x"})
    web["https://blog.example.org/x"] = page
    web["https://www.sec.gov/c"] = page
    web["https://www.sec.gov/d"] = (302, b"", {"location": "http://nas.internal/x"})
    with pytest.raises(ToolError, match="block list"):
        r.web.fetch("https://www.sec.gov/a")
    with pytest.raises(ToolError, match="not a public address"):
        r.web.fetch("https://www.sec.gov/d")
    assert r.web.fetch("https://www.sec.gov/b")[1] is False
    assert r.web.fetch("https://www.sec.gov/c")[1] is True
    assert not policy.is_official("https://sec.gov.evil.com/x") and not policy.is_official("http://www.sec.gov/x")


def test_page_reader_edges(web):
    ok = lambda h: None  # noqa: E731
    web["https://a.com/x.zip"] = (200, b"PK\x00\x00", {"content-type": "application/zip"})
    web["https://a.com/bad.pdf"] = (200, b"%PDF-1.4 broken", {"content-type": "application/pdf"})
    web["https://a.com/scan.pdf"] = (200, pdf(""), {"content-type": "application/pdf"})
    for u, why in (("x.zip", "not a page"), ("bad.pdf", "can't read"), ("scan.pdf", "no text layer")):
        with pytest.raises(fetch.FetchError, match=why):
            pages.read(f"https://a.com/{u}", ok)
    p = {"url": "u", "title": "", "text": "x" * 15000, "links": [], "format": "text"}
    v = pages.view(p)
    assert len(v["untrusted_text"]) == pages.WINDOW and v["next_offset"] == pages.WINDOW
    assert "next_offset" not in pages.view(p, offset=12000)
    assert "isn't on this page" in pages.view(p, find="orders")["note"]
    p["text"] = "x " * 2000 + "Scheduled maturities of the convertible notes and other debt: 2028" + " y" * 2000
    v = pages.view(p, find="debt maturities schedule notes")
    assert "convertible notes" in v["untrusted_text"][0]["text"] and "word for word" in v["note"]
    web["https://a.com/ix.htm"] = (200, b"<html><body><ix:header><ix:hidden>junk</ix:hidden></ix:header>Real text"
                                        b"</body></html>", {"content-type": "text/html"})
    assert pages.read("https://a.com/ix.htm", ok)["text"] == "Real text"


def test_one_page_has_one_address(store, market_db, web):
    r = rig(store, market_db, Searcher(urls=((NEWS + "?utm_source=openai", "A"), (NEWS + "?+utm_source=x#page=1", ""),
                                             (NEWS.replace("alpha", "Alpha"), ""))))
    assert [s["url"] for s in r.web.search("Did ALPHA win an order?")["sources"]] == [NEWS]
    web[NEWS] = (200, b"<html><body>text</body></html>", {"content-type": "text/html"})
    with ThreadPoolExecutor(4) as ex:                    # parallel workers download it once
        list(ex.map(lambda _: r.web.fetch(NEWS + "?utm_source=openai"), range(4)))
    assert W.used_in_round(store.eng, r.did, "page") == 1


# ---------------------------------------------------------------- toolbox and the unverified rules

def toolbox(store, market_db, r):
    return Toolbox(db.connect_readonly(market_db), store, r.tid, r.did, topic=r.topic, web=r.web)


def test_toolbox_stores_web_and_filing_evidence_apart(store, market_db, web):
    r = rig(store, market_db)
    tb = toolbox(store, market_db, r)
    web["https://www.sec.gov/f"] = (200, b"<html><body>Revenue was 412 million.</body></html>",
                                    {"content-type": "text/html"})
    _, e1, err1 = tb.call("web_search", {"query": "Did ALPHA win an order?"}, caller="worker H1")
    _, e2, err2 = tb.call("fetch_page", {"url": "https://www.sec.gov/f"}, caller="worker H1")
    assert not err1 and not err2
    assert [e["source_type"] for e in store.evidence(r.tid, ids=[e1, e2])] == ["web", "filing"]
    names = {t["name"] for t in tb.tools()}
    assert {"web_search", "fetch_page"} <= names
    tb.web.searches = 0
    assert not {"web_search", "fetch_page"} & {t["name"] for t in tb.tools()}
    tb.web.searches, tb.as_of = 8, utcnow()              # back-dated run: no look-ahead through the web
    assert "not available" in tb.call("web_search", {"query": "another question"})[0]


def drop_with(store, market_db, r, evidence_ids, kind="news", strength="moderate_strong"):
    tb = toolbox(store, market_db, r)
    run = DropRun(store, r.llm, tb, r.topic, r.did)
    run.plan = {"notes": "", "hypotheses": [{"id": "H1", "statement": "s", "finding_id": None, "origin": "brief",
                                             "new_claim": "ALPHA won a large order", "backlog_item_ids": []}]}
    run.results = [WorkerResult("H1", dict(result="supports", summary="won an order", strength=strength, kind=kind,
                                           n_cases=None, out_of_sample=False, baseline="", evidence_ids=evidence_ids,
                                           origin="reuters", searches=[], blocked_reason=""), evidence_ids=evidence_ids)]
    return run


def test_web_only_findings_barely_move_confidence(store, market_db):
    r = rig(store, market_db)
    add = lambda t, ref="x {}": store.add_evidence(r.tid, r.did, t, ref, "{}")  # noqa: E731
    web_e, sql_e, cat_e, filing_e = add("web"), add("tool", "sql {}"), add("tool", "catalog_search {}"), add("filing")
    run = drop_with(store, market_db, r, [web_e])
    assert run.rests_on_web([web_e], "news") and run.rests_on_web([web_e, cat_e], "other")
    assert run.rests_on_web([web_e, sql_e], "news")          # a price move doesn't confirm the story
    assert not run.rests_on_web([web_e, sql_e], "quant")
    assert not run.rests_on_web([web_e, filing_e], "news") and not run.rests_on_web([sql_e], "quant")
    assert not run.rests_on_web([], "news")
    run.update_ledger()
    u = run.updates[0]
    assert u["unverified"] and u["strength"] == "weak"
    assert math.isclose(L.logit(u["after"]), math.log(L.LR["weak"]), rel_tol=1e-6)
    assert store.ledger_history(r.tid)[-1]["kinds"] == ["web"]


def test_unverified_evidence_rules():
    e = L.Evidence("supports", "strong", "o", "news", n_cases=50, out_of_sample=True, unverified=True)
    assert L.effective_bucket(e)[0] == "weak"
    assert L.effective_bucket(L.Evidence("supports", "anecdotal", "o", "news", unverified=True))[0] == "anecdotal"
    hi = [3.0, 3.0, 3.0]
    assert not L.is_settled(3.0, hi, {"quant", "web"}) and L.is_settled(3.0, hi, {"quant", "filings"})


def composed(text, ids):
    return {"headline": "h", "answer": {"text": "s", "evidence_ids": []}, "no_material_change": False, "backlog_answers": [],
            "whats_new": {"text": "", "evidence_ids": []}, "figures": [], "cases": [], "would_change_this": [],
            "objection_answers": [], "next_steps": [], "weak_spots": [],
            "sections": [{"heading": "t", "paragraphs": [{"text": text, "evidence_ids": ids, "finding_ids": [],
                                                                "certainty": "unsettled"}]}]}


def test_numbers_from_the_web_fail_the_verifier_and_links_are_listed(store, market_db, web):
    r = rig(store, market_db)
    tb = toolbox(store, market_db, r)
    _, web_e, _ = tb.call("web_search", {"query": "Did ALPHA win an order?"}, caller="worker H1")
    web["https://www.sec.gov/f"] = (200, b"<html><title>8-K</title><body>An order of 731 crore.</body></html>",
                                    {"content-type": "text/html"})
    _, fil_e, _ = tb.call("fetch_page", {"url": "https://www.sec.gov/f"}, caller="worker H1")
    run = drop_with(store, market_db, r, [web_e, fil_e])
    run.ctx = {"title": "T", "question": "q", "horizon": "", "markets": ["NSE"], "stocks": [], "data_as_of": {},
               "last_drop": None, "drop_number": 1, "recent_moves": [], "backlog": []}
    run.update_ledger()
    answers = [composed("A 500 crore order.", [web_e]), composed("A 731 crore order, per its filing.", [fil_e, web_e])]
    prompts = []

    class Lead:
        def complete(self, **kw):
            prompts.append(kw["messages"][0]["content"])
            return Reply(json.dumps(answers[len(prompts) - 1]), [], "end", Usage(10, 10), "fake", "fake")
    r.llm.providers["fake"] = Lead()
    run.compose()
    assert len(prompts) == 2 and "500 crore" in prompts[1] and '"unverified_web"' in prompts[0]
    assert run.unverified == []
    assert {i: ([x["url"] for x in s["links"]], s["official"]) for i, s in run.sources.items()} == {
        web_e: ([NEWS], False), fil_e: (["https://www.sec.gov/f"], True)}
    html = render_html(run)
    assert f'<a href="{NEWS}">Alpha wins order</a> (unverified)' in html and ">8-K</a> <span" in html


def test_lead_and_critic_see_the_passage_with_the_figure():
    doc = json.dumps({"tool": "fetch_page", "untrusted_text": "lease text " * 300 + "Remainder of 2027 $ 723 total 10,041 "
                      + "other " * 500})
    got = excerpt(doc, "Principal of $723 million is due; 10,041 in all.")
    assert "$ 723 total 10,041" in got and len(got) <= 3000 and got.startswith(doc[:600])
    assert "$ 723" not in excerpt(doc, "nothing quoted") and len(excerpt("[1]" * 2000, "1")) == 1500
    assert page_name("https://www.sec.gov/a/iren.htm?x=1") == "sec.gov: iren.htm"


def test_numbers_in_filing_text_carry_their_units():
    ev = json.dumps({"untrusted_text": "Order of Rs 731 crore and $1.5 billion."})
    assert check_text("a 731 crore order; $1.5 bn", [ev], [ev]) == []
    assert check_text("a 731 lakh order", [ev], [ev]) and check_text("a 15 billion deal", [ev], [ev])
    table = json.dumps({"untrusted_text": "(in thousands) Revenue 412,500"})
    assert check_text("revenue of $412.5 million", [table], [table]) == []


# ---------------------------------------------------------------- providers

def test_search_options_and_results_per_vendor():
    tool = {"name": "web_search", "server": True, "max_uses": 2, "max_calls": 4, "required": True,
            "blocked_domains": ["x.com"]}
    a = AnthropicProvider.to_tools([tool])[0]
    assert a["max_uses"] == 2 and a["blocked_domains"] == ["x.com"] and "required" not in a
    p = OpenAIProvider(client=object(), api="responses")
    kw = p.responses_request(model="gpt-6-luna", system="s", messages=[{"role": "user", "content": "q"}], tools=[tool])
    assert kw["tools"] == [{"type": "web_search", "filters": {"blocked_domains": ["x.com"]}}]
    assert kw["tool_choice"] == "required" and kw["max_tool_calls"] == 4
    assert set(kw["include"]) == {"web_search_call.action.sources", "reasoning.encrypted_content"}

    def item(**k):
        return NS(**k, model_dump=lambda **_: dict(type=k["type"]))
    resp = NS(status="completed", incomplete_details=None, usage=NS(input_tokens=5, output_tokens=5), model="gpt-6-luna",
              output=[item(type="web_search_call", action=NS(type="search", sources=[NS(url="https://b.com/2")])),
                      item(type="web_search_call", action=NS(type="open_page", url="https://b.com/2")),
                      item(type="message", content=[NS(type="output_text", text="t", annotations=[
                          NS(type="url_citation", url="https://a.com/1", title="A")])])])
    r = p.parse_responses(resp, "gpt-6-luna")
    assert r.usage.searches == 1
    assert r.citations == [{"url": "https://b.com/2", "title": "", "cited": False},
                           {"url": "https://a.com/1", "title": "A", "cited": True}]

    resp = NS(stop_reason="end_turn", model="claude-haiku-5-5", usage=NS(
        input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0,
        server_tool_use=NS(web_search_requests=2)), content=[
            NS(type="web_search_tool_result", content=[NS(url="https://b.com/2", title="B")]),
            NS(type="web_search_tool_result", content=NS(error_code="unavailable")),
            NS(type="text", text="t", citations=[NS(url="https://a.com/1", title="A")])])
    r = AnthropicProvider(client=object()).parse(resp, "claude-haiku-5-5")
    assert r.usage.searches == 2 and [c["url"] for c in r.citations] == ["https://b.com/2", "https://a.com/1"]


def test_gemini_google_search():
    types = pytest.importorskip("google.genai.types")
    from research_agent.engine.providers import ProviderError
    from research_agent.engine.providers.google_provider import GoogleProvider

    p = GoogleProvider(client=object())
    tool = {"name": "web_search", "server": True}
    assert p.config(model="gemini-3-flash-preview", system="s", tools=[tool]).tools[0].google_search is not None
    with pytest.raises(ProviderError):
        p.config(model="gemini-3-flash-preview", system="s", tools=[tool, {"name": "f", "description": "", "input_schema": {}}])
    resp = types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text="t")]), finish_reason="STOP",
        grounding_metadata=types.GroundingMetadata(web_search_queries=["q1", "q2"], grounding_chunks=[
            types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://redirect/1", title="reuters.com"))]))])
    r = p.parse(resp, "gemini-3-flash-preview")
    assert r.usage.searches == 2 and r.citations[0]["domain"] == "reuters.com"


def test_search_fees(monkeypatch):
    assert math.isclose(call_cost("gpt-6-luna", Usage(searches=3)), 0.03)
    assert math.isclose(call_cost("gemini-3-flash-preview", Usage(searches=1)), 0.014)
    monkeypatch.setenv("RA_SEARCH_PRICE_USD", "0.02")
    assert math.isclose(call_cost("gpt-6-luna", Usage(searches=1)), 0.02)


# ---------------------------------------------------------------- repeat finds

def test_repeat_finds_become_one_data_request(store, market_db):
    r = rig(store, market_db)

    def use(drop, host):
        W.log(store.eng, topic_id=r.tid, drop_id=drop, kind="search", query=f"latest from {host}", units=1, ok=True,
              sources=[{"url": f"https://{host}/a", "domain": host, "title": ""}])
    drops = [r.did]
    store.finish_drop(r.tid, r.did, status="done")
    for _ in range(2):
        d = store.request_drop(r.tid)
        store.start_drop(r.tid, d)
        store.finish_drop(r.tid, d, status="done")
        drops.append(d)
    for d in drops[:2]:
        use(d, "ppac.gov.in")
    use(drops[0], "ppac.gov.in")
    assert repeats.request_feeds(store, utcnow()) == []           # twice in one round isn't three rounds
    use(drops[2], "ppac.gov.in")
    for d in drops:
        use(d, "sec.gov")                                          # already loaded daily
        use(d, "known.example.org")
    lines = repeats.request_feeds(store, utcnow(), ["known.example.org"])
    assert len(lines) == 1 and "ppac.gov.in" in lines[0]
    req = store.data_requests(status="open")[0]
    assert "ppac.gov.in" in req["need"] and "ALPHA" in req["link"]
    assert repeats.request_feeds(store, utcnow() + timedelta(days=1), ["known.example.org"]) == []
    assert repeats.request_feeds(store, utcnow() + timedelta(days=8), ["known.example.org"]) == []


def test_cache_expires_and_is_pruned(store):
    W.cache_put(store.eng, "page", "k", {"a": 1}, timedelta(hours=1))
    W.cache_put(store.eng, "page", "k", {"a": 2}, timedelta(hours=1))
    assert W.cache_get(store.eng, "page", "k")["a"] == 2
    W.cache_put(store.eng, "page", "old", {"a": 1}, timedelta(seconds=-1))
    assert W.cache_get(store.eng, "page", "old") is None and W.prune(store.eng) == 1
