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
                    "evidence_ids": [int(eid[1:])], "backlog_question": "", "interests": []}
        if "weather" in msg:
            return {"category": "out_of_scope", "reply": "That's outside this topic.", "evidence_ids": [],
                    "backlog_question": "", "interests": []}
        return {"category": "gap", "reply": "", "evidence_ids": [],
                "backlog_question": "Results-day reactions for ALPHA", "interests": []}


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
    assert store.spend()["today"] > 0                             # router spend counted


def look_up_with(store, market_db, script):
    """The real lookup loop with a scripted model; returns the per-topic factory poll() and follow_up() take."""
    from research_agent.mail import answerer
    from test_engine import resp

    class Fake:
        name, prompts = "fake", []

        def complete(self, *, system, messages, tools=None, **kw):
            assert system == answerer.SYSTEM
            assert not {t["name"] for t in tools} & answerer.ROUND_TOOLS
            self.prompts.append(messages[0]["content"])
            return resp(script(messages), stop="tool_use")

    fake = Fake()

    def for_topic(tid):
        def look_up(topic, question):
            con = db.connect_readonly(market_db)
            try:
                llm = LLM(UsageBudget(store, tid, GlobalSettings(), limit_usd=answerer.LIMIT_USD), models=FAKE_MODELS,
                          providers={"fake": fake})
                return answerer.look_up(llm, con, store, topic, question)
            finally:
                con.close()
        return look_up
    return for_topic, fake


def submit(status, answer="", still_open="", ids=()):
    from test_engine import tool_use

    return [tool_use(9, "submit_answer", {"status": status, "answer": answer, "still_open": still_open,
                                          "evidence_ids": list(ids)})]


def _ask(store, market_db, setup, look_up, body="Why did ALPHA move on results days?"):
    tid, tr, fake = setup
    did, sent = _done_drop(store, market_db, tid, tr, fake)
    tr.deliver(inbound("asha@example.com", body, reply_to=sent["asha@example.com"]))
    res = poll(store, tr, CFG, router_llm(store, fake), look_up)
    item = next(b for b in store.backlog(tid) if b["question"] == "Results-day reactions for ALPHA")
    return tid, tr, fake, res.handled[0], item


def test_question_is_looked_up_when_it_arrives(store, market_db, setup, mkt):
    from test_engine import tool_use

    def script(messages):
        last = messages[-1]["content"]
        if isinstance(last, str):
            return [tool_use(1, "price_stats", {"symbol": "ALPHA", "exchange": "NSE", "start": str(mkt.days[150]),
                                                "end": str(mkt.days[-1])})]
        eid = int(re.search(r"evidence_id: E(\d+)", str(messages)).group(1))
        if len(messages) == 3:                         # a number no tool gave: refused, then corrected
            return submit("answered", "ALPHA rose 77.7%.", ids=[eid])
        assert "77.7%" in str(last) and last[0]["is_error"]
        return submit("answered", "ALPHA moved with its results.", ids=[eid])

    look_up, fake = look_up_with(store, market_db, script)
    tid, tr, _, h, item = _ask(store, market_db, setup, look_up)
    assert h["status"] == "answered" and item["status"] == "answered"
    body = tr.sent[-1].get_content()
    assert "ALPHA moved with its results." in body and "Our market database" in body
    assert "next drop" not in body.split("How to reply")[0] and "look again" not in body
    assert "Why did ALPHA move on results days?" in fake.prompts[0] and "H1 done" in fake.prompts[0]
    assert store.question_attempts(tid, item["item_id"])[0]["sent"]


def test_router_answer_is_looked_up_too(store, market_db, setup):
    look_up, _ = look_up_with(store, market_db, lambda m: submit("answered", "Quite volatile."))
    tid, tr, fake = setup
    did, sent = _done_drop(store, market_db, tid, tr, fake)
    tr.deliver(inbound("asha@example.com", "How volatile is ALPHA lately?", reply_to=sent["asha@example.com"]))
    assert poll(store, tr, CFG, router_llm(store, fake), look_up).handled[0]["status"] == "answered"
    assert "Quite volatile." in tr.sent[-1].get_content() and "Annualised" not in tr.sent[-1].get_content()


def test_open_question_gets_a_follow_up_without_a_drop(store, market_db, setup):
    from research_agent.mail.service import MAX_TRIES, follow_up

    state = {"reply": submit("partial", "ALPHA tends to move on results.", "Which quarter mattered most.")}
    look_up, _ = look_up_with(store, market_db, lambda m: state["reply"])
    tid, tr, fake, h, item = _ask(store, market_db, setup, look_up)
    first = tr.sent[-1]
    assert h["status"] == "backlogged" and item["status"] == "open"
    assert "Still open: Which quarter" in first.get_content() and "email you what we find" in first.get_content()

    n = len(tr.sent)
    assert follow_up(store, tr, CFG, look_up) == 0 and len(tr.sent) == n       # no new research: no second try

    def held_round():
        did = store.request_drop(tid, trigger="schedule", actor="scheduler")
        store.start_drop(tid, did)
        store.finish_drop(tid, did, status="held", summary="held: no material change")

    held_round()
    assert follow_up(store, tr, CFG, look_up) == 0                      # tried; the same partial isn't sent twice
    assert len(store.question_attempts(tid, item["item_id"])) == 2
    held_round()
    state["reply"] = submit("answered", "The March quarter mattered most.")
    assert follow_up(store, tr, CFG, look_up) == 1
    m = tr.sent[-1]
    assert m["To"] == "asha@example.com" and "March quarter" in m.get_content()
    assert m["In-Reply-To"] == first["In-Reply-To"]                      # in the thread of the question
    assert next(b for b in store.backlog(tid) if b["item_id"] == item["item_id"])["status"] == "answered"
    held_round()
    assert follow_up(store, tr, CFG, look_up) == 0

    # never answered: the last try says so, once
    state["reply"] = submit("not_found", still_open="No filing covers it.")
    iid = store.add_backlog(tid, "Another", source="stakeholder", stakeholder_id=item["stakeholder_id"])
    got = []
    for _ in range(MAX_TRIES + 1):
        got.append(follow_up(store, tr, CFG, look_up))
        held_round()
    assert got == [0] * (MAX_TRIES - 1) + [1, 0] and "last email about this question" in tr.sent[-1].get_content()
    assert next(b for b in store.backlog(tid) if b["item_id"] == iid)["status"] == "open"


class TalkRouter(RouterModel):
    """Keeps what the router is shown; rewrites "the second one" from the conversation, like a model would."""
    def __init__(self, mkt):
        super().__init__(mkt)
        self.seen = []

    def router(self, prompt):
        talk = json.loads(prompt[prompt.index("{"):prompt.index("\n\n<stakeholder_message>")])["conversation"]
        msg = prompt[prompt.index("<stakeholder_message>"):]
        self.seen.append(talk)
        q = "Who are ALPHA's clients?"
        if "second one" in msg:
            said = next(m["text"] for m in talk["recent_messages"] if m.get("replied_to"))
            q = f"What does ALPHA sell to {re.search(r'2[.] (\w+)', said).group(1)}?"
        interests = talk["interests"] + (["wants the downside first"] if "downside" in msg else [])
        return {"category": "out_of_scope" if "weather" in msg else "gap", "reply": "Outside this topic.",
                "evidence_ids": [], "backlog_question": q, "interests": interests}


def _held_round(store, tid):
    did = store.request_drop(tid, trigger="schedule", actor="scheduler")
    store.start_drop(tid, did)
    store.finish_drop(tid, did, status="held", summary="held")


def test_follow_up_question_is_read_with_the_conversation(store, market_db, setup, mkt):
    from research_agent.mail.service import follow_up

    tid, tr, _ = setup
    fake = TalkRouter(mkt)
    state = {"reply": submit("answered", "On its filings, two are named:\n1. Foo\n2. Bar")}
    look_up, model = look_up_with(store, market_db, lambda m: state["reply"])
    did, sent = _done_drop(store, market_db, tid, tr, fake)

    def ask(who, body, to):
        tr.deliver(inbound(who, body, reply_to=to))
        assert poll(store, tr, CFG, router_llm(store, fake), look_up).handled[-1]["status"] != "ignored"
        return tr.sent[-1]

    first = ask("asha@example.com", "Who are the clients? I want the downside first.", sent["asha@example.com"])
    assert fake.seen[0]["recent_messages"] == [] and fake.seen[0]["drop"]["replied_to"]
    assert "Admin notes" not in fake.seen[0]["drop"]["text"] and len(fake.seen[0]["drop"]["text"]) > 200

    # Ben's conversation is his own: nothing of Asha's, in either step
    ask("ben@example.com", "Who are the clients?", sent["ben@example.com"])
    ben = fake.seen[1]
    assert ben["recent_messages"] == [] and ben["earlier_questions"] == [] and ben["interests"] == []
    assert "downside" not in model.prompts[-1] and "two are named" not in model.prompts[-1]

    state["reply"] = submit("partial", "Bar buys power.", "How much.")
    ask("asha@example.com", "On the second one, what do they buy?", first)     # starts with "On": not a quote
    talk = fake.seen[2]
    assert [m["from"] for m in talk["recent_messages"]] == ["stakeholder", "you"]
    assert talk["recent_messages"][1]["text"] == "On its filings, two are named:\n1. Foo\n2. Bar"   # no help, no footer
    assert talk["recent_messages"][1]["replied_to"] and not talk["drop"]["replied_to"]
    assert talk["earlier_questions"][0]["status"] == "answered" and "2. Bar" in talk["earlier_questions"][0]["you_said"]
    assert talk["interests"] == ["wants the downside first"]
    assert "<question_on_its_own>\nWhat does ALPHA sell to Bar?" in model.prompts[-1]
    assert "On the second one, what do they buy?" in model.prompts[-1] and "2. Bar" in model.prompts[-1]

    # She moves on; the retry still looks up Bar, with the conversation as it stood and what she was told
    ask("asha@example.com", "Now something else: weather", first)
    assert next(e for e in fake.seen[3]["earlier_questions"] if "Bar" in e["question"])["still_open"] == "How much."
    _held_round(store, tid)
    model.prompts.clear()
    state["reply"] = submit("answered", "Bar buys most of it.")
    assert follow_up(store, tr, CFG, look_up) == 1
    p = next(x for x in model.prompts if "sell to Bar?" in x)
    assert "already_told_about_this_question" in p and "Bar buys power." in p and "something else" not in p
    asha = store.session_for(tid, next(x["stakeholder_id"] for x in store.get_topic(tid)["stakeholders"]
                                       if x["email"] == "asha@example.com"))
    assert [q["told_status"] for q in store.email_questions(tid, asha["stakeholder_id"])] == [
        "answered", "answered", "out_of_scope"]


def test_recent_messages_are_limited_but_keep_the_one_replied_to(store, market_db, setup, mkt):
    from research_agent.mail.memory import RECENT

    tid, tr, _ = setup
    fake = TalkRouter(mkt)
    look_up, _ = look_up_with(store, market_db, lambda m: submit("answered", f"Answer {len(fake.seen)}."))
    did, sent = _done_drop(store, market_db, tid, tr, fake)
    for i in range(4):
        tr.deliver(inbound("asha@example.com", f"Question {i}", reply_to=sent["asha@example.com"]))
        poll(store, tr, CFG, router_llm(store, fake), look_up)
        first = tr.sent[-1] if i == 0 else first
    tr.deliver(inbound("asha@example.com", "And this?", reply_to=first))
    poll(store, tr, CFG, router_llm(store, fake), look_up)
    msgs = fake.seen[-1]["recent_messages"]
    assert len(msgs) == RECENT and msgs[0]["text"] == "Answer 1." and msgs[0]["replied_to"]
    assert msgs[-1]["text"] == "Answer 4." and len(fake.seen[-1]["earlier_questions"]) == 4


def test_state_from_before_conversations_were_kept(store, market_db, setup):
    """The Pi's database has open questions with no memory row: opening it adds the tables, and the
    first retry fills the row in from the stored emails."""
    from research_agent.mail.service import follow_up

    look_up, model = look_up_with(store, market_db, lambda m: submit("partial", "Some of it.", "The rest."))
    tid, tr, fake, h, item = _ask(store, market_db, setup, look_up)
    with store.eng.begin() as c:
        S.email_questions.drop(c)
        S.session_interests.drop(c)
    S.metadata.create_all(store.eng)
    _held_round(store, tid)
    assert follow_up(store, tr, CFG, look_up) == 0            # a second partial isn't sent
    row = store.email_questions(tid, item["stakeholder_id"])[0]
    assert row["question"] == item["question"] and row["memory"]["drop"]["text"]
    assert "Why did ALPHA move on results days?" in model.prompts[-1]


def test_failed_lookup_still_replies_and_is_retried(store, market_db, setup):
    from research_agent.mail.service import follow_up

    def broken(tid):
        def look_up(*a):
            raise RuntimeError("boom")
        return look_up
    tid, tr, fake, h, item = _ask(store, market_db, setup, broken)
    assert h["status"] == "backlogged" and "couldn't find a reliable one yet" in tr.sent[-1].get_content()
    assert "boom" not in tr.sent[-1].get_content()

    look_up, _ = look_up_with(store, market_db, lambda m: submit("answered", "It moved with its results."))
    did = store.request_drop(tid, trigger="schedule", actor="scheduler")
    store.start_drop(tid, did)
    store.finish_drop(tid, did, status="held", summary="held")
    assert follow_up(store, tr, CFG, look_up) == 1


def test_untraceable_numbers_are_never_sent(store, market_db, setup):
    look_up, _ = look_up_with(store, market_db, lambda m: submit("answered", "It rose 77.7%."))
    tid, tr, fake, h, item = _ask(store, market_db, setup, look_up)
    assert item["status"] == "open" and "77.7" not in tr.sent[-1].get_content()


def test_evidence_is_picked_on_the_words_that_matter():
    from research_agent.mail.router import passages, pick_evidence, question_words

    topic = {"stocks": [{"symbol": "IREN", "name": "IREN Limited"}]}
    q = "Also who are the current clients and the future prospective clients for IREN?"
    assert question_words(q, topic) == {"current", "clients", "future", "prospective"}
    filler = {"evidence_id": 2, "source_type": "filing", "source_ref": "x", "content": "who are the also for and iren " * 9}
    hit = {"evidence_id": 1, "source_type": "filing", "source_ref": "x", "content": "a " * 4000 + "our clients include X"}
    assert pick_evidence([hit, filler], q, topic)[0] is hit
    assert "our clients include X" in passages(hit["content"], question_words(q, topic))


def test_drop_closes_only_questions_it_answers_and_sends(store, market_db, mkt):
    for complete, unsent, want in ((True, False, "answered"), (False, False, "planned"), (True, True, "planned")):
        tid = make_topic(store, market_db)
        iid = store.backlog(tid)[0]["item_id"]
        fake = FakeModel(mkt)
        compose, plan = fake.compose, fake.plan
        fake.plan = lambda: {**plan(), "hypotheses": [{**h, "backlog_item_ids": [iid] if h["id"] == "H1" else []}
                                                      for h in plan()["hypotheses"]]}

        def script(prompt):
            out = compose(prompt)
            out["backlog_answers"] = [{"item_id": iid, "answer": "x", "complete": complete, "evidence_ids": []}]
            if unsent:
                out["answer"]["text"] = "It rose 77.7%."    # the quality check holds the drop
            return out
        fake.compose = script
        did = store.request_drop(tid, trigger="schedule", actor="scheduler")
        run(store, market_db, fake, tid, did)
        if unsent:
            assert store.get_drop(tid, did)["status"] in ("held", "done")
            if store.get_drop(tid, did)["status"] == "done":
                continue                              # a forced first drop goes out with the number marked
        assert store.backlog(tid)[0]["status"] == want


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
    assert M.strip_quotes("On the second one, who?\n\nOn Sat, 12 Dec 2026 at 10:00, Agent\n<agent@gmail.com> wrote:\n> x"
                          ) == "On the second one, who?"
    assert M.strip_quotes("On margins:\nwhat changed?\nOn Sat, Agent wrote:\n> x") == "On margins:\nwhat changed?"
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
