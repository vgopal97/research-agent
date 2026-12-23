"""Health dashboard: outside-service counters and switches, pipeline blockers, log viewer."""

from __future__ import annotations

from datetime import timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from research_agent import scheduler as SC
from research_agent.dataagent import fetch
from research_agent.engine.budget import UsageBudget
from research_agent.engine.llm import LLM, LLMError
from research_agent.engine.providers import ModelSpec
from research_agent.health import apis
from research_agent.health import status as H
from research_agent.health.redact import redact
from research_agent.mail.config import MailConfig
from research_agent.mail.transport import MemoryTransport
from research_agent.state.store import StockRef, Store, make_engine, utcnow
from research_agent.web.app import create_app


@pytest.fixture
def store(tmp_path):
    s = Store(make_engine(tmp_path / "state.sqlite"))
    yield s
    apis.flush()
    apis.bind(None)


def _client(handler, service="massive"):
    return apis.client(service, httpx.MockTransport(handler))


def _row(store, svc):
    apis.flush()
    return apis.services(store.eng).get(svc)


def _today(store, svc):
    apis.flush()
    return {u["service"]: u for u in apis.usage_rows(store.eng, apis.day_key())}.get(svc)


# ---- counting and switches ------------------------------------------------------------------------
def test_counts_requests_errors_and_streaks(store):
    codes = iter([200, 404, 500, 500, 500])

    def handler(req):
        return httpx.Response(next(codes), json={})

    c = _client(handler)
    for _ in range(5):
        c.get("https://api.massive.com/v2/x?apiKey=SECRETSECRET")
    u = _today(store, "massive")
    assert u["requests"] == 5 and u["errors"] == 3            # 404 is an answer, not a failure
    r = _row(store, "massive")
    assert r["consecutive_errors"] == 3 and r["last_ok_at"] and "HTTP 500 from api.massive.com" in r["last_error"]
    assert "SECRET" not in r["last_error"]


def test_success_resets_the_streak_and_network_errors_count(store):
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectTimeout("timed out")
        return httpx.Response(200)

    c = _client(handler, "nasdaq")
    with pytest.raises(httpx.ConnectTimeout):
        c.get("https://api.nasdaq.com/x")
    assert _row(store, "nasdaq")["consecutive_errors"] == 1
    c.get("https://api.nasdaq.com/x")
    assert _row(store, "nasdaq")["consecutive_errors"] == 0


def test_switched_off_service_makes_no_request(store):
    hit = []
    apis.configure(store.eng, "massive", enabled=False)
    c = _client(lambda req: hit.append(req) or httpx.Response(200))
    with pytest.raises(apis.ServiceDisabled, match="switched off"):
        c.get("https://api.massive.com/x")
    assert hit == []
    apis.configure(store.eng, "massive", enabled=True)
    c.get("https://api.massive.com/x")
    assert len(hit) == 1


def test_quota_pause(store):
    apis.configure(store.eng, "edgar", quota_day=2, pause_on_quota=True)
    c = _client(lambda req: httpx.Response(200), "edgar")
    c.get("https://www.sec.gov/a")
    c.get("https://www.sec.gov/b")
    assert apis.blocked("edgar") == "paused: daily quota reached"
    with pytest.raises(apis.ServiceDisabled):
        c.get("https://www.sec.gov/c")
    apis.configure(store.eng, "edgar", pause_on_quota=False)    # counted only: calls go on
    c.get("https://www.sec.gov/c")
    assert _today(store, "edgar")["requests"] == 3


def test_data_agent_fetch_counts_per_feed_and_known_host(store, monkeypatch):
    monkeypatch.setattr(fetch, "TRANSPORT", httpx.MockTransport(lambda req: httpx.Response(200, content=b"x")))
    monkeypatch.setattr(fetch, "RESOLVE", lambda host: ["93.184.216.34"])
    fetch.get("https://news.example.com/a", service="feed:news")
    fetch.get("https://data.sec.gov/x.json")
    fetch.get("https://blog.example.org/p")
    apis.flush()
    got = {u["service"] for u in apis.usage_rows(store.eng, apis.day_key())}
    assert {"feed:news", "edgar", "web"} <= got


class _Prov:
    name = "openai"

    def __init__(self):
        self.calls = 0

    def complete(self, **kw):
        from research_agent.engine.providers.base import Reply, Usage

        self.calls += 1
        return Reply(text="ok", tool_calls=[], stop="end", usage=Usage(input_tokens=10, output_tokens=5),
                     model="gpt-x", provider="openai")


def test_llm_wrapper_counts_and_refuses_when_off(store):
    tid = store.create_topic(title="T", question="Q?", markets=["NSE"], start=True)
    prov = _Prov()
    llm = LLM(UsageBudget(store, tid, store.get_settings()), models={"worker": ModelSpec("openai", "gpt-x")},
              providers={"openai": prov})
    llm.create(role="worker", system="s", messages=[{"role": "user", "content": "hi"}])
    u = _today(store, "openai")
    assert u["requests"] == 1 and u["tokens"] > 0
    apis.configure(store.eng, "openai", enabled=False)
    with pytest.raises(LLMError, match="OpenAI is switched off on the health page"):
        llm.create(role="worker", system="s", messages=[{"role": "user", "content": "hi"}])
    assert prov.calls == 1


def test_mail_switch_refuses_sending(store):
    from research_agent.mail.transport import SmtpImapTransport, TransportError

    apis.configure(store.eng, "mail_send", enabled=False)
    cfg = MailConfig(address="a@example.com", password="x", admin="b@example.com")
    with pytest.raises(TransportError, match="switched off"):
        SmtpImapTransport(cfg).send(None)


def test_redact():
    s = redact("GET https://x/y?apiKey=abc123def&b=1 Authorization: Bearer sk-abcdefghijklmnop", values=["hunter2pw"])
    assert "abc123def" not in s and "sk-abcdefghijklmnop" not in s
    assert redact("password is hunter2pw", values=["hunter2pw"]) == "password is ***"


# ---- scheduler -------------------------------------------------------------------------------------
def _topic(store, **cfg):
    from research_agent.state.config import TopicConfig

    return store.create_topic(title="Banks", question="Do PSU banks re-rate?", markets=["NSE"],
                              stocks=[StockRef("NSE", "SBIN")], config=TopicConfig(cadence="manual", **cfg),
                              start=True)


def test_drops_held_while_model_provider_off(store, tmp_path, monkeypatch):
    models = {r: ModelSpec("openai", "gpt-x") for r in SC.DROP_ROLES}
    monkeypatch.setattr(H, "_models", lambda: models)
    tid = _topic(store)
    did = store.request_drop(tid)
    apis.configure(store.eng, "openai", enabled=False)
    assert SC.llm_holds(models) == ["OpenAI is switched off"]
    rep = SC.tick(store, tmp_path / "nope.duckdb", models=models, load_data=False)
    st = SC.last_tick(store)
    assert st["steps"]["scheduled drops"]["ok"] and not rep.errors
    sched = H.scheduler_state(store, project=tmp_path)
    assert any("Drops are held: OpenAI is switched off" in b["text"] for b in sched["blockers"])
    th = H.topic_health(store, store.get_topic(tid), sched=sched)
    assert th["blockers"][0]["level"] == H.BAD and f"Drop {did} is queued but held" in th["blockers"][0]["text"]


def test_switched_off_failure_is_not_retried():
    assert not SC.retriable({"status": "failed", "error": "worker: OpenAI is switched off on the health page"})
    assert SC.retriable({"status": "failed", "error": "worker: provider error 529"})


def test_failing_service_alerts_once(store):
    c = _client(lambda req: httpx.Response(503), "nse")
    for _ in range(3):
        c.get("https://nsearchives.nseindia.com/x")
    apis.flush()
    tr = MemoryTransport()
    cfg = MailConfig(address="agent@example.com", password="x", admin="admin@example.com")
    now = utcnow()
    SC.service_alerts(store, now, cfg, tr, SC.TickReport())
    SC.service_alerts(store, now + timedelta(minutes=15), cfg, tr, SC.TickReport())
    assert len(tr.sent) == 1 and "NSE archives keeps failing" in tr.sent[0]["Subject"]


# ---- pipeline status ---------------------------------------------------------------------------------
def test_topic_blockers_for_waiting_and_failed_drops(store):
    tid = _topic(store, plan_approval_drops=1)
    did = store.request_drop(tid)
    store.start_drop(tid, did)
    store.log(tid, "engine", "drop_step", f"drop {did}: plan")
    store.set_drop_awaiting(tid, did)
    th = H.topic_health(store, store.get_topic(tid))
    assert any("waits for your plan approval" in b["text"] for b in th["blockers"])
    assert th["timeline"][-1]["step"] == "plan approval"
    store.decide_plan(tid, did, approve=False, note="", actor="admin")
    d2 = store.request_drop(tid)
    store.start_drop(tid, d2)
    store.log(tid, "engine", "drop_step", f"drop {d2}: context")
    store.log(tid, "engine", "drop_step", f"drop {d2}: workers")
    store.finish_drop(tid, d2, status="failed", error="workers: LLMError: provider error 529")
    th = H.topic_health(store, store.get_topic(tid))
    top = th["blockers"][0]
    assert top["level"] == H.BAD and f"Drop {d2} failed" in top["text"] and "retry 1 of 2" in top["text"]
    assert [s["state"] for s in th["timeline"]] == ["done", "done", "failed"]


# ---- dashboard -------------------------------------------------------------------------------------
@pytest.fixture
def web(store, tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setenv("RA_LOG_DIR", str(logs))
    monkeypatch.setenv("WORLD_NEWS_API_KEY", "wn-secret-value-123")
    (logs / "tick.log").write_text("2026-12-20 08:00 loaded NSE\n"
                                   "2026-12-20 08:15 topic 2 drop 4: failed · key wn-secret-value-123\n"
                                   "2026-12-20 08:15 WARNING research_agent.x: Massive rate limited\n")
    c = TestClient(create_app(store, "pw", market_db=tmp_path / "missing.duckdb"), follow_redirects=False)
    c.auth = ("admin", "pw")
    return c


def test_health_pages_render(web, store):
    tid = _topic(store)
    did = store.request_drop(tid)
    for url in ("/health", "/health/apis", "/health/logs", f"/topics/{tid}", f"/topics/{tid}/drops/{did}"):
        r = web.get(url)
        assert r.status_code == 200, url
    assert "Health" in web.get("/").text
    assert "holding this topic up" in web.get(f"/topics/{tid}").text


def test_switch_and_quota_from_dashboard(web, store):
    r = web.post("/health/apis", data={"service": "massive", "action": "off"})
    assert r.status_code == 303
    assert apis.blocked("massive") == "switched off"
    web.post("/health/apis", data={"service": "massive", "action": "quota", "quota_day": "100", "pause_on_quota": "on"})
    row = _row(store, "massive")
    assert row["quota_day"] == 100 and row["pause_on_quota"] and not row["enabled"]
    web.post("/health/apis", data={"service": "massive", "action": "on"})
    assert apis.blocked("massive") is None
    assert web.post("/health/apis", data={"service": "../etc", "action": "off"}).status_code == 404


def test_log_viewer_filters_and_masks(web):
    r = web.get("/health/logs", params={"source": "tick.log", "drop": "4"})
    assert "drop 4: failed" in r.text and "loaded NSE" not in r.text
    assert "wn-secret-value-123" not in r.text and "***" in r.text
    r = web.get("/health/logs", params={"source": "tick.log", "level": "warning"})
    assert "rate limited" in r.text and "loaded NSE" not in r.text
    assert "No such log" in web.get("/health/logs", params={"source": "../state.sqlite"}).text


# ---- telemetry, plans, limits and fallbacks ---------------------------------------------------------
def test_each_request_is_recorded_without_keys(store):
    def handler(req):
        if req.url.path == "/bad":
            return httpx.Response(401, text='{"error": "invalid apiKey=SECRETSECRET"}')
        return httpx.Response(200, content=b"abc", headers={"content-length": "3"})

    c = _client(handler)
    c.get("https://api.massive.com/v2/ok?apiKey=SECRETSECRET")
    c.get("https://api.massive.com/bad?apiKey=SECRETSECRET")
    apis.flush()
    rows = apis.calls(store.eng, since=utcnow() - timedelta(hours=1), service="massive")
    assert [r["endpoint"] for r in rows] == ["api.massive.com/bad", "api.massive.com/v2/ok"]
    bad, ok = rows
    assert ok["status"] == 200 and ok["bytes_in"] == 3 and ok["method"] == "GET"
    assert bad["status"] == 401 and not bad["ok"] and "SECRET" not in bad["info"]["response"]
    st = apis.call_stats(store.eng, since=utcnow() - timedelta(hours=1))[0]
    assert st["requests"] == 2 and st["errors"] == 1 and st["p50"] is not None
    assert apis.calls(store.eng, since=utcnow() - timedelta(hours=1), errors_only=True)[0]["status"] == 401


def test_http_402_marks_the_plan_limited_and_stop_blocks(store):
    c = _client(lambda req: httpx.Response(402, text="out of points"), "feed:news")
    c.get("https://api.worldnewsapi.com/search-news")
    assert apis.blocked("feed:news") is None               # default: keep calling
    apis.set_plan(store.eng, "feed:news", on_limit="stop")
    assert apis.blocked("feed:news").startswith("at its limit")
    apis.set_plan(store.eng, "feed:news", limited_until=None)
    assert apis.blocked("feed:news") is None


def test_plan_defaults_and_overrides(store):
    p = apis.plan_for("feed:wn", None, host="api.worldnewsapi.com")
    assert p["plan"] == "World News API Reporter" and p["cost_usd_month"] == 39.0 and p["defaulted"]
    apis.set_plan(store.eng, "massive", plan="Starter", cost_usd_month=29.0)
    p = apis.plan_for("massive", apis.plans(store.eng)["massive"])
    assert p["plan"] == "Starter" and p["limits"].startswith("5 calls") and not p["defaulted"]
    with pytest.raises(ValueError):
        apis.set_plan(store.eng, "massive", on_limit="explode")


class _LimitedProv(_Prov):
    def complete(self, **kw):
        from research_agent.engine.providers import ProviderError

        self.calls += 1
        raise ProviderError("429 You exceeded your current quota (insufficient_quota)")


def _llm(store, provs, models):
    tid = store.create_topic(title="T", question="Q?", markets=["NSE"], start=True)
    return LLM(UsageBudget(store, tid, store.get_settings()), models=models, providers=provs)


def test_llm_falls_back_when_provider_is_at_its_limit(store):
    bad, good = _LimitedProv(), _Prov()
    llm = _llm(store, {"openai": bad, "anthropic": good}, {"worker": ModelSpec("openai", "gpt-x")})
    apis.set_plan(store.eng, "openai", on_limit="fallback", fallback="anthropic:claude-sonnet-5-5")
    llm.create(role="worker", system="s", messages=[{"role": "user", "content": "hi"}])
    assert bad.calls == 1 and good.calls == 1
    assert apis.blocked("openai").startswith("at its limit")
    llm.create(role="worker", system="s", messages=[{"role": "user", "content": "hi"}])
    assert bad.calls == 1 and good.calls == 2              # goes straight to the fallback now
    apis.flush()
    rows = apis.calls(store.eng, since=utcnow() - timedelta(hours=1))
    assert rows[0]["service"] == "anthropic" and rows[0]["info"]["fallback_from"] == "openai:gpt-x"
    assert any(r["service"] == "openai" and not r["ok"] for r in rows)
    models = {r: ModelSpec("openai", "gpt-x") for r in SC.DROP_ROLES}
    assert SC.llm_holds(models) == []                      # drops keep running on the fallback


def test_llm_without_fallback_stops_after_limit(store):
    bad = _LimitedProv()
    llm = _llm(store, {"openai": bad}, {"worker": ModelSpec("openai", "gpt-x")})
    apis.set_plan(store.eng, "openai", on_limit="stop")
    with pytest.raises(LLMError, match="quota"):
        llm.create(role="worker", system="s", messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(LLMError, match="at its limit"):
        llm.create(role="worker", system="s", messages=[{"role": "user", "content": "hi"}])
    assert bad.calls == 1


def test_plan_form_and_telemetry_page(web, store):
    r = web.post("/health/apis", data={"service": "openai", "action": "plan", "plan": "Tier 2", "cost_usd_month": "20",
                                       "on_limit": "fallback", "fallback": "anthropic:claude-sonnet-5-5",
                                       "quota_day": "500", "billing_url": "https://platform.openai.com/x"})
    assert r.status_code == 303 and "err" not in r.headers["location"]
    p = apis.plans(store.eng)["openai"]
    assert p["plan"] == "Tier 2" and p["fallback"] == "anthropic:claude-sonnet-5-5"
    assert _row(store, "openai")["quota_day"] == 500 and _row(store, "openai")["pause_on_quota"]
    for bad in ({"on_limit": "fallback", "fallback": "openai:gpt-x"}, {"billing_url": "javascript:alert(1)"},
                {"cost_usd_month": "abc"}):
        r = web.post("/health/apis", data={"service": "openai", "action": "plan", **bad})
        assert "err=" in r.headers["location"]
    r = web.post("/health/apis", data={"service": "massive", "action": "plan", "on_limit": "fallback",
                                       "fallback": "anthropic:x"})
    assert "err=" in r.headers["location"]
    _client(lambda req: httpx.Response(500, text="boom"), "nse").get("https://nsearchives.nseindia.com/a")
    page = web.get("/health/telemetry", params={"service": "nse", "errors": 1}).text
    assert "nsearchives.nseindia.com/a" in page and "boom" in page
    assert web.get("/health/apis").status_code == 200
    assert 'role="switch"' in web.get("/health/apis").text
    for h in (1, 168, 720):
        assert web.get("/health/telemetry", params={"hours": h}).status_code == 200
