"""Milestone 3: email drops, plan approval by email, reply routing, loop guards.
MemoryTransport stands in for Gmail; FakeModel plays every model role."""

import json
import re
from datetime import timedelta
from email.message import EmailMessage
from email.utils import make_msgid

import pytest
from sqlalchemy import update

from research_agent import db
from research_agent.engine.budget import DropBudget, UsageBudget
from research_agent.engine.drop import run_drop
from research_agent.engine.llm import LLM
from research_agent.mail import messages as M
from research_agent.mail.config import MailConfig
from research_agent.mail.service import poll, send_drop, send_plan
from research_agent.mail.transport import MemoryTransport
from research_agent.state import schema as S
from research_agent.state.config import GlobalSettings, TopicConfig
from research_agent.state.store import utcnow
from test_engine import FAKE_MODELS, FakeModel, make_topic, market_db, mkt, store  # noqa: F401 (fixtures)

CFG = MailConfig(address="agent.research@gmail.com", password="x", admin="boss@example.com")


class RouterModel(FakeModel):
    def router(self, prompt):
        msg = prompt[prompt.index("<stakeholder_message>"):]
        ev = json.loads(prompt[prompt.index("{"):prompt.index("\n\n<stakeholder_message>")])["evidence"]
        if "volatile" in msg or "wrong" in msg:
            eid, content = next((k, v) for k, v in ev.items() if '"annualised_volatility"' in v)
            vol = json.loads(content.split("\n", 1)[-1] if content.startswith("evidence") else content)
            pct = f"{vol['annualised_volatility'] * 100:.1f}%" if "volatile" in msg else "99.9%"
            return {"category": "answer", "reply": f"Annualised volatility was {pct}.",
                    "evidence_ids": [int(eid[1:])], "backlog_question": "", "summary": "Asked about volatility."}
        if "weather" in msg:
            return {"category": "out_of_scope", "reply": "That's outside this topic.", "evidence_ids": [],
                    "backlog_question": "", "summary": "Off-topic question."}
        return {"category": "gap", "reply": "We'll look at that next drop.", "evidence_ids": [],
                "backlog_question": "Results-day reactions for ALPHA", "summary": "Asked about results."}


def new_llm(store, tid, did, fake):
    t = store.get_topic(tid)
    return LLM(DropBudget(store, tid, did, TopicConfig.model_validate(t["config"]), GlobalSettings()),
               models=FAKE_MODELS, providers={"fake": fake})


def router_llm(store, fake):
    return lambda tid: LLM(UsageBudget(store, tid, GlobalSettings()), models=FAKE_MODELS, providers={"fake": fake})


def run(store, market_db, fake, tid, did):
    con = db.connect_readonly(market_db)
    try:
        return run_drop(store, new_llm(store, tid, did, fake), con, tid, did)
    finally:
        con.close()


def inbound(sender, body, *, reply_to=None, to=CFG.address, subject="Re: drop", **headers):
    m = EmailMessage()
    m["From"] = sender
    m["To"] = to
    m["Subject"] = subject
    m["Message-ID"] = make_msgid(domain="example.com")
    if reply_to is not None:
        m["In-Reply-To"] = reply_to["Message-ID"]
        m["References"] = reply_to["Message-ID"]
    for k, v in headers.items():
        m[k.replace("_", "-")] = v
    m.set_content(body)
    return m


@pytest.fixture
def setup(store, market_db, mkt):
    tid = make_topic(store, market_db, plan_approval_drops=1)
    store.add_stakeholder(tid, "Ben", "ben@example.com")
    return tid, MemoryTransport(), RouterModel(mkt)


def test_plan_approval_then_drop_email(store, market_db, setup):
    tid, tr, fake = setup
    did = store.request_drop(tid)
    r = run(store, market_db, fake, tid, did)
    assert r.awaiting_approval and store.get_drop(tid, did)["status"] == "awaiting_approval"
    assert "worker" not in fake.log                       # nothing tested before approval
    send_plan(store, tr, CFG, tid, did)
    plan_mail = tr.sent[-1]
    assert plan_mail["To"] == CFG.admin and "H1" in plan_mail.get_content() and "+p" in plan_mail["Reply-To"]
    assert "How to reply" in plan_mail.get_content() and "NO (or cancel, stop)" in plan_mail.get_content()

    # the admin approves by email, with a comment the lead must apply
    tr.deliver(inbound(CFG.admin, "OK, but also compare with the Nifty Bank index.\n\nOn Sat, X wrote:\n> plan",
                       reply_to=plan_mail, subject="Re: " + plan_mail["Subject"]))
    assert plan_mail["Subject"].startswith("[ADMIN_ONLY] [REPLY NEEDED] Approve plan: ")
    res = poll(store, tr, CFG, router_llm(store, fake))
    assert res.handled[0]["status"] == "approval"
    assert tr.sent[-1]["Subject"].startswith("Re: [ADMIN_ONLY] Approve plan: ")   # the receipt needs no reply
    assert store.get_drop(tid, did)["status"] == "approved"
    assert tr.sent[-1]["To"] == CFG.admin and "Approved" in tr.sent[-1].get_content()
    notes = [e for e in store.evidence(tid, drop_id=did) if e["source_type"] == "plan_note"]
    assert notes[0]["content"] == "but also compare with the Nifty Bank index."   # quote stripped

    fake.log.clear()
    r = run(store, market_db, fake, tid, did)
    assert store.get_drop(tid, did)["status"] == "done"
    assert fake.log[0] == "plan" and "review" not in fake.log    # one revision with the admin's note

    out = send_drop(store, tr, CFG, tid, did)
    assert sorted(out["sent"]) == ["asha@example.com", "ben@example.com"]
    drops = [m for m in tr.sent if "research drop" in m["Subject"] and not m["Subject"].startswith("[admin")]
    assert len(drops) == 2 and all("," not in m["To"] for m in drops)    # one recipient each
    for m in drops:
        html = m.get_body(("html",)).get_content()
        assert "Admin notes" not in html and "unsubscribe" in html
        assert "How to reply to this email" in html and "Ask a question" in html
        assert "How to reply to this email" in m.get_body(("plain",)).get_content()   # text part too
        assert m["Auto-Submitted"] == "auto-generated" and re.search(r"\+s[0-9a-f]+@gmail\.com", m["Reply-To"])
    admin = [m for m in tr.sent if m["Subject"].startswith("[ADMIN_ONLY] Report with admin notes: ")]
    assert "Admin notes" in admin[0].get_body(("html",)).get_content()
    assert "Replies to this copy are not read" in admin[0].get_body(("html",)).get_content()
    assert send_drop(store, tr, CFG, tid, did)["sent"] == []          # idempotent


def _done_drop(store, market_db, tid, tr, fake):
    store.update_topic(tid, **{k: store.get_topic(tid)[k] for k in ("title", "question", "markets", "horizon",
                                                                    "out_of_scope")},
                       stocks=[__import__("research_agent.state.store", fromlist=["StockRef"]).StockRef(
                           s["exchange"], s["symbol"], s["security_id"], s["name"]) for s in store.get_topic(tid)["stocks"]],
                       config=TopicConfig(**{**store.get_topic(tid)["config"], "plan_approval_drops": 0}))
    did = store.request_drop(tid)
    run(store, market_db, fake, tid, did)
    send_drop(store, tr, CFG, tid, did)
    return did, {m["To"]: m for m in tr.sent if "research drop" in m["Subject"]}


def test_reply_routing(store, market_db, setup):
    tid, tr, fake = setup
    did, sent = _done_drop(store, market_db, tid, tr, fake)
    asha = sent["asha@example.com"]
    n = len(tr.sent)

    tr.deliver(inbound("Asha <asha@example.com>", "How volatile is ALPHA lately?", reply_to=asha))
    tr.deliver(inbound("asha@example.com", "Will it rain tomorrow? weather", reply_to=asha))
    tr.deliver(inbound("asha@example.com", "How did ALPHA react on results days?", reply_to=asha))
    tr.deliver(inbound("asha@example.com", "Give me the wrong volatility number", reply_to=asha))
    res = poll(store, tr, CFG, router_llm(store, fake))
    assert [h["status"] for h in res.handled] == ["answered", "out_of_scope", "backlogged", "backlogged"]
    assert "untraced" in res.handled[3]["detail"]               # 99.9% didn't trace: no answer sent
    replies = tr.sent[n:]
    assert all(m["To"] == "asha@example.com" for m in replies)    # only the asker
    assert re.search(r"volatility was \d+\.\d%", replies[0].get_content()) and "Sources: E" in replies[0].get_content()
    assert "Reply with a follow-up question" in replies[0].get_content()
    assert replies[0]["In-Reply-To"] and replies[0]["Auto-Submitted"] == "auto-replied"
    assert "99.9" not in replies[3].get_content()
    bl = {b["question"]: b for b in store.backlog(tid)}
    assert bl["Results-day reactions for ALPHA"]["status"] == "open"
    assert bl["Results-day reactions for ALPHA"]["email"] == "asha@example.com"
    assert any(b["status"] == "rejected" and "weather" in b["question"] for b in bl.values())
    sess = store.session_for(tid, bl["Results-day reactions for ALPHA"]["stakeholder_id"])
    assert sess["summary"]
    assert store.spend()["today"] > 0                             # router spend counted


def test_loop_guards_and_subscriptions(store, market_db, setup):
    tid, tr, fake = setup
    did, sent = _done_drop(store, market_db, tid, tr, fake)
    ben = sent["ben@example.com"]
    n = len(tr.sent)
    dup = inbound("ben@example.com", "How volatile is ALPHA?", reply_to=ben, Auto_Submitted="auto-replied")
    tr.deliver(dup)
    tr.deliver(dup)                                                          # duplicate Message-ID
    tr.deliver(inbound("ben@example.com", "I'm away", subject="Out of office: drop", reply_to=ben))
    tr.deliver(inbound("stranger@example.com", "How volatile is ALPHA?", reply_to=ben))
    tr.deliver(inbound("mailer-daemon@gmail.com", "bounce", reply_to=ben))
    tr.deliver(inbound("agent.research+s1@gmail.com", "loop", reply_to=ben))
    tr.deliver(inbound("ben@example.com", "unsubscribe", to=ben["Reply-To"]))   # matched by plus token
    res = poll(store, tr, CFG, router_llm(store, fake))
    assert [h["status"] for h in res.handled] == ["ignored"] * 5 + ["subscription"]
    assert "router" not in fake.log
    assert len(tr.sent) == n + 1 and "unsubscribed" in tr.sent[-1].get_content()
    bens = [s for s in store.get_topic(tid)["stakeholders"] if s["email"] == "ben@example.com"]
    assert not bens[0]["active"]

    # rate limit: at most 5 answers per sender per hour
    asha = sent["asha@example.com"]
    for i in range(7):
        tr.deliver(inbound("asha@example.com", f"How volatile is ALPHA? ({i})", reply_to=asha))
    res = poll(store, tr, CFG, router_llm(store, fake))
    assert [h["status"] for h in res.handled].count("answered") == 5
    assert res.handled[-1]["detail"].startswith("rate limit")


def test_paused_topic_gets_no_model_call(store, market_db, setup):
    tid, tr, fake = setup
    did, sent = _done_drop(store, market_db, tid, tr, fake)
    store.transition(tid, "pause")
    tr.deliver(inbound("asha@example.com", "How volatile is ALPHA?", reply_to=sent["asha@example.com"]))
    res = poll(store, tr, CFG, router_llm(store, fake))
    assert res.handled[0]["status"] == "ignored" and "router" not in fake.log


def test_plan_timeout_and_rejection(store, market_db, setup):
    from research_agent.cli import _approve_timed_out

    tid, tr, fake = setup
    did = store.request_drop(tid)
    run(store, market_db, fake, tid, did)
    assert _approve_timed_out(store) == []
    with store.eng.begin() as c:
        c.execute(update(S.evidence).where(S.evidence.c.drop_id == did)
                  .values(created_at=utcnow() - timedelta(hours=25)))
    assert _approve_timed_out(store) == [(tid, did)] and store.get_drop(tid, did)["status"] == "approved"

    store.transition(tid, "pause")                       # pausing cancels approved-but-not-run drops
    assert store.get_drop(tid, did)["status"] == "cancelled"
    store.transition(tid, "resume")
    did2 = store.request_drop(tid)
    run(store, market_db, fake, tid, did2)
    send_plan(store, tr, CFG, tid, did2)
    tr.deliver(inbound(CFG.admin, "No, not this week.", reply_to=tr.sent[-1]))
    poll(store, tr, CFG, router_llm(store, fake))
    d = store.get_drop(tid, did2)
    assert d["status"] == "cancelled" and "not this week" in d["error"]


def test_parse_and_strip():
    raw = (b"From: A <a@x.com>\r\nTo: agent+sabc@gmail.com\r\nSubject: Re: hi\r\nMessage-ID: <1@x>\r\n"
           b"In-Reply-To: <0@y>\r\nContent-Type: text/plain\r\n\r\nWhat about HDFC?\r\nThanks\r\n\r\n"
           b"On Sat, 12 Dec 2026 at 10:00, Agent <agent@gmail.com> wrote:\r\n> old text\r\n")
    m = M.parse(raw)
    assert m.body_text == "What about HDFC?\nThanks" and m.thread_ids == ["<0@y>"]
    assert m.to_addrs == ["agent+sabc@gmail.com"] and m.from_addr == "a@x.com"
    assert M.approval_command("LGTM, ship it") == ("approve", "ship it")
    assert M.approval_command("Please add Axis")[0] == "comment"
    assert M.subscription_command("Unsubscribe me please") == "unsubscribe"
    assert M.subscription_command("How do I subscribe to more topics?") is None


def test_dashboard_plan_approval(store, market_db, setup):
    from fastapi.testclient import TestClient

    from research_agent.web.app import create_app

    tid, tr, fake = setup
    did = store.request_drop(tid)
    run(store, market_db, fake, tid, did)
    c = TestClient(create_app(store, "pw", market_db=market_db), follow_redirects=False)
    c.auth = ("admin", "pw")
    page = c.get(f"/topics/{tid}/drops/{did}")
    assert page.status_code == 200 and "Approve" in page.text and "H1" in page.text
    r = c.post(f"/topics/{tid}/drops/{did}/plan", data={"decision": "approve", "note": "Add Axis"},
               headers={"origin": "http://testserver"})
    assert r.status_code == 303 and store.get_drop(tid, did)["status"] == "approved"
    assert any(e["source_type"] == "plan_note" for e in store.evidence(tid, drop_id=did))
