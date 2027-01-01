"""Email gateway: send drops and plans, read replies, route them (design doc: topic
lifecycle and email sessions). All state through state.store.Store.

Rules kept here, in code:
- one recipient per mail; answers go only to the person who asked
- only registered senders get answers; email text is data, never instructions
- a question gets looked up when it arrives; what stays open gets a follow-up email when research
  has more, not only a line in the next drop
- auto-replies, lists, bounces, no-reply senders and our own mail are ignored
- at most 5 replies per sender per hour and 20 per thread per day; duplicate Message-IDs skipped
- raw mail is stored for audit and never goes into prompts (only the stripped new text does)
"""

from __future__ import annotations

import html as htmlmod
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Callable

from research_agent.engine.budget import BudgetStop
from research_agent.engine.ledger import prob
from research_agent.engine.llm import LLM, LLMError
from research_agent.engine.render import DISCLAIMER, strip_admin
from research_agent.mail import messages as M
from research_agent.mail.answerer import Answer, source_lines
from research_agent.mail.config import MailConfig
from research_agent.mail.memory import Question, recall
from research_agent.mail.router import route
from research_agent.mail.transport import Transport, TransportError
from research_agent.state.store import StateError, Store, utcnow

log = logging.getLogger(__name__)

MAX_PER_SENDER_HOUR = 5
MAX_PER_THREAD_DAY = 20
MAX_TRIES = 4            # lookups per question: one when it arrives, then one after each research round
LookUp = Callable[[dict, Question], Answer]      # (topic, question) -> Answer
SHORT_DISCLAIMER = "Educational research for a closed group, not investment advice."


def _send(store: Store, tr: Transport, msg, **record) -> int:
    tr.send(msg)
    return store.record_mail(direction="out", message_id=msg["Message-ID"], in_reply_to=msg.get("In-Reply-To"),
                             references=msg.get("References"), from_addr=str(msg["From"]), to_addr=str(msg["To"]),
                             subject=str(msg["Subject"]), body_text=None, raw=msg.as_string()[:200_000],
                             status="sent", **record)


# ---- outgoing ----------------------------------------------------------------------------

def catch_up_html(store: Store, topic_id: int) -> str:
    """For a stakeholder joining mid-topic: the current view, built from the ledger (code only)."""
    rows = [f for f in store.findings(topic_id) if f["status"] != "dropped"]
    if not rows:
        return ""
    items = "".join(f'<li style="font-size:14px;line-height:1.5;">{htmlmod.escape(f["claim"])}: '
                    f'<b>{prob(f["log_odds"]):.0%}</b> confidence</li>' for f in rows[:12])
    return ('<div style="max-width:680px;margin:0 auto;padding:16px 24px;background:#fafaf9;'
            'font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;"><p style="font-size:14px;margin:0 0 6px;">'
            '<b>Catching up:</b> you joined this topic after earlier drops. Here is where the research stands.</p>'
            f'<ul style="padding-left:20px;margin:0;">{items}</ul></div>')


def send_drop(store: Store, tr: Transport, cfg: MailConfig, topic_id: int, drop_id: int) -> dict:
    """Email a finished drop to each active stakeholder (once each), plus the admin copy."""
    t = store.get_topic(topic_id)
    d = store.get_drop(topic_id, drop_id)
    if d["status"] != "done" or not d["email_html"]:
        raise StateError("only a finished drop with rendered HTML can be sent")
    n_done = sum(1 for x in store.drops(topic_id) if x["status"] == "done")
    subject = f"{t['title']} · research drop: {d['summary'] or 'update'}"
    public = strip_admin(d["email_html"])
    already = {m["to_addr"] for m in store.mails(drop_id=drop_id, direction="out", kind="drop")}
    sent, skipped = [], []
    for s in t["stakeholders"]:
        if not s["active"]:
            continue
        to = s["email"]
        if to in already:
            skipped.append(to)
            continue
        sess = store.session_for(topic_id, s["stakeholder_id"])
        got_before = store.mails(session_id=sess["session_id"], direction="out", kind="drop")
        html = public
        if n_done > 1 and not got_before:
            html = html.replace(
                '<div style="max-width:680px', catch_up_html(store, topic_id) + '<div style="max-width:680px', 1)
        html = M.add_footer(html, M.STAKEHOLDER_HELP)
        msg = M.build(cfg, to=to, subject=subject, text=M.html_to_text(html), html=html,
                      reply_tag=f"s{sess['token']}")
        _send(store, tr, msg, kind="drop", topic_id=topic_id, session_id=sess["session_id"], drop_id=drop_id)
        sent.append(to)
    admin_html = M.add_footer(d["email_html"], M.reply_help_html(
        "About this copy",
        [f"This is your admin copy, with admin notes. {len(sent)} stakeholder(s) got the report without the notes, "
         "plus instructions for replying with questions.",
         "Replies to this copy are not read. To ask questions yourself, add your own email as a stakeholder on the "
         f'topic. To manage the topic, open the dashboard: <a href="{htmlmod.escape(dashboard_url())}">'
         f"{htmlmod.escape(dashboard_url())}</a>"]))
    admin_msg = M.build(cfg, to=cfg.admin, subject=M.admin_subject(
                            f"Report with admin notes: {t['title']} · drop {drop_id}: {d['summary'] or 'update'}"),
                        text=M.html_to_text(admin_html), html=admin_html)
    _send(store, tr, admin_msg, kind="drop_admin", topic_id=topic_id, drop_id=drop_id)
    store.log(topic_id, "mailer", "drop_sent", f"drop {drop_id} sent to {len(sent)} stakeholder(s)")
    return {"sent": sent, "skipped": skipped}


def send_plan(store: Store, tr: Transport, cfg: MailConfig, topic_id: int, drop_id: int) -> None:
    t = store.get_topic(topic_id)
    plans = [e for e in store.evidence(topic_id, drop_id=drop_id) if e["source_type"] == "plan"]
    if not plans:
        raise StateError("no plan stored for this drop")
    import json

    plan = json.loads(plans[-1]["content"])
    hours = t["config"]["approval_timeout_hours"]
    lines = [f"Plan for the next research drop on \"{t['title']}\".", "", plan.get("notes", ""), ""]
    for h in plan["hypotheses"]:
        lines += [f"{h['id']} [{h['origin']}] {h['statement']}", f"   Test: {h['test']}",
                  f"   Disproved if: {h['disproof']}", ""]
    lines += ["Reply OK to approve, NO to cancel this drop, or reply with comments: the lead applies them "
              "and the drop goes ahead.", f"With no reply within {hours} hours, the drop goes ahead as planned."]
    lines += M.reply_help_text("How to reply (the first word of your reply decides)", [
        "OK (or yes, approve, go ahead): the drop runs as planned.",
        "OK followed by comments, for example \"OK, skip H3 and look at margins instead\": approved, and the "
        "lead applies your comments before the workers start.",
        "NO (or cancel, stop): this drop is cancelled.",
        "Comments without OK or NO count as approval with comments.",
        f"No reply within {hours} hours: the drop goes ahead as planned."],
        ["Use Reply on this email so it reaches the agent; replies are read about every 15 minutes. "
         f"You can also approve on the dashboard: {dashboard_url()}"])
    msg = M.build(cfg, to=cfg.admin, subject=M.admin_subject(f"Approve plan: {t['title']} (drop {drop_id})", reply_needed=True), text="\n".join(lines),
                  reply_tag=f"p{drop_id}")
    _send(store, tr, msg, kind="plan", topic_id=topic_id, drop_id=drop_id)


def dashboard_url(path: str = "") -> str:
    """Where the admin opens the dashboard: RA_WEB_URL, else this machine's LAN address."""
    import os

    from research_agent.service import web_urls

    base = os.environ.get("RA_WEB_URL") or web_urls(os.environ.get("RA_WEB_HOST", "0.0.0.0"),
                                                    int(os.environ.get("RA_WEB_PORT", "8765")))[0]
    return base.rstrip("/") + path


def send_feed_approval(store: Store, tr: Transport, cfg: MailConfig, feed_id: int) -> None:
    """Ask the admin to approve a paid or scraped source: what research asked for, what the source
    is, what it costs, what they'd need to do. Reply OK / NO, or use the dashboard."""
    from research_agent.dataagent.service import key_missing
    from research_agent.dataagent.spec import PAGE_FORMATS

    f = store.feed(feed_id)
    sp = f["spec"]
    src = sp["source"]
    req = store.data_request(f["request_id"]) if f["request_id"] else None
    topic = store.get_topic(req["topic_id"]) if req and req["topic_id"] else None
    note = next((e["detail"].split(": ", 1)[1] for e in store.activity(None, 300)
                 if e["action"] == "feed_note" and e["detail"].startswith(f"{f['name']}: ")), "")
    lines = [f"The data agent wants to add a {src['kind']} data source and needs your approval.", ""]
    if req:
        lines += ["What research asked for",
                  f"  {req['need']}",
                  f"  Why: {req['link']}" + (f" (topic \"{topic['title']}\", {req['hypothesis_id']})" if topic else ""),
                  ""]
    lines += ["Proposed source",
              f"  {src['name']} ({src['kind']}){' - ' + src['homepage'] if src.get('homepage') else ''}",
              f"  Data: {sp['title']}: {sp['description']}",
              f"  Cost: {src.get('price_note') or 'not stated by the source; check before approving'}"]
    if sp["format"] in PAGE_FORMATS:
        lines += ["  Pages it will read:", *(f"    {u}" for u in [sp["url"], *sp.get("more_urls", [])])]
        if sp.get("follow"):
            lines.append(f"    and pages linked from them on the same site whose address matches {sp['follow']}")
    if src.get("license_note"):
        lines.append(f"  Licence: {src['license_note']}")
    if note:
        lines.append(f"  Data agent's note: {note}")
    missing = key_missing(sp)
    lines += ["", "If you approve"]
    if sp.get("api_key_env"):
        lines += [f"  1. Sign up at {src.get('homepage') or src['name']} and get an API key.",
                  f"  2. Add it to .env in the project folder:  {sp['api_key_env']}=your-key",
                  "     (the key is read only when this feed runs; no model ever sees it).",
                  "  3. The feed starts loading on the next scheduler run after that."]
    else:
        lines.append("  The feed starts loading on the next scheduler run.")
    lines += ["", "Reply OK to approve or NO to reject.",
              f"Or open the Data page: {dashboard_url('/data')}",
              "Nothing is bought or signed up for automatically."]
    if not missing and sp.get("api_key_env"):
        lines[-1] += f" ({sp['api_key_env']} is already set.)"
    lines += M.reply_help_text("How to reply (the first word of your reply decides)", [
        "OK (or yes, approve): the source is added.",
        "NO (or reject): the source is not added.",
        "Anything else changes nothing, and you get a reminder of these options."],
        ["Use Reply on this email so it reaches the agent; replies are read about every 15 minutes."])
    msg = M.build(cfg, to=cfg.admin, subject=M.admin_subject(f"Approve data source: {src['name']} for {sp['title']}",
                                                 reply_needed=True)[:180],
                  text="\n".join(lines), reply_tag=f"f{feed_id}")
    _send(store, tr, msg, kind="feed_approval", topic_id=topic["topic_id"] if topic else None,
          detail=f"feed {feed_id}")


def _match_feed_approval(store: Store, m: M.Inbound) -> int | None:
    for mid in m.thread_ids:
        prev = store.mail(mid)
        if prev and prev["kind"] == "feed_approval" and (prev["detail"] or "").startswith("feed "):
            return int(prev["detail"].split()[1])
    for a in m.to_addrs:
        tag = re.search(r"\+f(\d+)@", a)
        if tag and store.mails(kind="feed_approval", direction="out"):
            fid = int(tag.group(1))
            if any((r["detail"] or "") == f"feed {fid}" for r in store.mails(kind="feed_approval", direction="out")):
                return fid
    return None


# ---- inbound -----------------------------------------------------------------------------

@dataclass
class PollResult:
    handled: list[dict] = field(default_factory=list)

    def add(self, mail_id: int, status: str, detail: str = "") -> None:
        self.handled.append({"mail_id": mail_id, "status": status, "detail": detail})


def _reply(store: Store, tr: Transport, cfg: MailConfig, m: M.Inbound, text: str, *, kind: str, topic_id=None,
           session=None, tag: str | None = None) -> None:
    subj = m.subject if m.subject.lower().startswith("re:") else f"Re: {m.subject}"
    subj = subj.replace(f"{M.REPLY_NEEDED} ", "")   # our answer to a reply needs no reply
    msg = M.build(cfg, to=m.from_addr, subject=subj, text=text + f"\n\n--\n{SHORT_DISCLAIMER}",
                  reply_tag=tag, in_reply_to=m.message_id, references=" ".join(m.references), auto="auto-replied")
    _send(store, tr, msg, kind=kind, topic_id=topic_id, session_id=(session or {}).get("session_id"))


def _match_session(store: Store, m: M.Inbound) -> dict | None:
    for mid in m.thread_ids:
        prev = store.mail(mid)
        if prev and prev["session_id"]:
            return store.session(session_id=prev["session_id"])
    for a in m.to_addrs:
        tag = re.search(r"\+s([0-9a-f]+)@", a)
        if tag:
            s = store.session(token=tag.group(1))
            if s:
                return s
    rows = store.stakeholder_topics(m.from_addr)
    if len(rows) == 1:
        return store.session_for(rows[0]["topic_id"], rows[0]["stakeholder_id"])
    return None


def _match_plan(store: Store, m: M.Inbound) -> dict | None:
    for mid in m.thread_ids:
        prev = store.mail(mid)
        if prev and prev["kind"] == "plan":
            return prev
    for a in m.to_addrs:
        tag = re.search(r"\+p(\d+)@", a)
        if tag:
            rows = store.mails(drop_id=int(tag.group(1)), kind="plan", direction="out")
            if rows:
                return rows[-1]
    return None


def handle(store: Store, tr: Transport, cfg: MailConfig, raw: bytes, make_llm: Callable[[int], LLM],
           res: PollResult, look_up: LookUp | None = None) -> None:
    m = M.parse(raw)
    if store.mail(m.message_id):
        return  # duplicate delivery
    mail_id = store.record_mail(direction="in", kind="other", message_id=m.message_id, in_reply_to=m.in_reply_to,
                                references=" ".join(m.references), from_addr=m.from_addr,
                                to_addr=", ".join(m.to_addrs), subject=m.subject, body_text=m.body_text[:20000],
                                raw=m.raw[:200_000], status="received")

    def done(status, detail="", **kw):
        store.update_mail(mail_id, status=status, detail=detail[:1000], **kw)
        res.add(mail_id, status, detail)

    why = M.ignore_reason(m, cfg.address)
    if why:
        return done("ignored", why)

    # data source approvals from the admin
    if m.from_addr == cfg.admin:
        fid = _match_feed_approval(store, m)
        if fid is not None:
            from research_agent.dataagent.service import approve_feed_later, key_missing, reject_feed

            cmd, _ = M.approval_command(m.body_text)
            try:
                f = store.feed(fid)
                if cmd == "approve":
                    approve_feed_later(store, fid, actor="admin (email)")
                    missing = key_missing(f["spec"])
                    ack = f"Approved {f['name']}." + (f" It starts once {missing} is in .env." if missing
                                                      else " It loads on the next scheduler run.")
                elif cmd == "reject":
                    reject_feed(store, fid, actor="admin (email)")
                    ack = f"Rejected: {f['name']} won't be added."
                else:
                    ack = "Reply OK to approve or NO to reject; nothing changed."
            except StateError as e:
                ack = f"Nothing changed: {e}."
            _reply(store, tr, cfg, m, ack, kind="ack")
            return done("approval", f"{cmd} feed {fid}", kind="feed_reply")

    # plan approvals from the admin
    if m.from_addr == cfg.admin:
        plan_mail = _match_plan(store, m)
        if plan_mail:
            cmd, rest = M.approval_command(m.body_text)
            tid, did = plan_mail["topic_id"], plan_mail["drop_id"]
            try:
                if cmd == "reject":
                    store.decide_plan(tid, did, approve=False, note=rest, actor="admin (email)")
                    ack = "Cancelled: this drop won't run."
                else:
                    store.decide_plan(tid, did, approve=True, note=rest,
                                      actor="admin (email)")
                    ack = "Approved" + (": your comments go to the lead before the workers start." if rest else ".")
            except StateError as e:
                ack = f"Nothing changed: {e}."
            _reply(store, tr, cfg, m, ack, kind="ack", topic_id=tid)
            return done("approval", f"{cmd} drop {did}", kind="plan_reply", topic_id=tid, drop_id=did)

    sess = _match_session(store, m)
    if sess is None:
        return done("ignored", "no matching topic or unregistered sender")
    sh = store.stakeholder(sess["stakeholder_id"])
    store.update_mail(mail_id, topic_id=sess["topic_id"], session_id=sess["session_id"], kind="reply")
    if not sh or sh["email"] != m.from_addr:
        return done("ignored", "sender is not this thread's stakeholder")
    tid = sess["topic_id"]

    # rate limits (count our replies)
    now = utcnow()
    recent = store.mails(direction="out", since=now - timedelta(hours=1))
    if sum(1 for x in recent if x["kind"] in ("reply", "ack") and x["to_addr"] == m.from_addr) >= MAX_PER_SENDER_HOUR:
        return done("ignored", "rate limit: sender, per hour")
    if sum(1 for x in store.mails(session_id=sess["session_id"], direction="out", since=now - timedelta(days=1))
           if x["kind"] in ("reply", "ack")) >= MAX_PER_THREAD_DAY:
        return done("ignored", "rate limit: thread, per day")

    sub = M.subscription_command(m.body_text)
    if sub:
        store.set_stakeholder_active(tid, sh["stakeholder_id"], sub == "subscribe", actor="stakeholder (email)")
        _reply(store, tr, cfg, m, "You're unsubscribed from this topic. Reply \"subscribe\" to rejoin."
               if sub == "unsubscribe" else "You're subscribed to this topic again.", kind="ack", topic_id=tid,
               session=sess)
        return done("subscription", sub)
    if not sh["active"]:
        return done("ignored", "stakeholder unsubscribed")
    if not m.body_text.strip():
        return done("ignored", "empty message")
    if not store.can_run(tid):
        return done("ignored", "topic is not active")

    topic = store.get_topic(tid)
    memory = recall(store, tid, sess, store.mail(m.message_id))
    try:
        out = route(make_llm(tid), store, topic, memory, m.body_text)
    except (BudgetStop, LLMError) as e:
        return done("error", f"router: {e}")
    store.set_session_interests(sess["session_id"], out.get("interests", []))
    # Every question within the brief is looked up, also when the router (a small model, no tools) thinks
    # the stored evidence answers it: it has stated a claim the research doubts as if it were a finding.
    if out["category"] == "gap" or (look_up and out["category"] == "answer"):
        q = Question(m.body_text, out["backlog_question"].strip() or m.body_text[:500], memory)
        iid = store.add_backlog(tid, q.standalone, source="stakeholder", stakeholder_id=sh["stakeholder_id"],
                                actor="router")
        store.add_email_question(iid, sess["session_id"], m.message_id, q.standalone, memory)
        a = _attempt(look_up, topic, q) if look_up else Answer("error", error="no lookup available")
        _reply(store, tr, cfg, m, _answer_text(store, tid, a, final=False), kind="reply", topic_id=tid,
               session=sess, tag=f"s{sess['token']}")
        store.record_told(iid, a.text or "No reliable answer yet.", a.status, a.still_open, a.evidence_ids)
        _log_attempt(store, tid, iid, a, sent=bool(a.text))
        note = f"untraced numbers: {out['untraced']}" if out.get("untraced") else ""
        return done("answered" if a.status == "answered" else "backlogged",
                    "; ".join(x for x in (note, a.error) if x))
    if out["category"] == "out_of_scope":
        iid = store.add_backlog(tid, m.body_text[:500], source="stakeholder", stakeholder_id=sh["stakeholder_id"],
                                actor="router")
        store.set_backlog_status(tid, [iid], "rejected", actor="router")
        store.add_email_question(iid, sess["session_id"], m.message_id, m.body_text[:500], memory)
        store.record_told(iid, out["reply"], "out_of_scope")
    text = out["reply"]
    if out["evidence_ids"]:
        text += "\n\nSources: " + ", ".join(f"E{i}" for i in out["evidence_ids"]) + " (stored research outputs)"
    text += "\n" + "\n".join(M.ANSWER_HELP)
    _reply(store, tr, cfg, m, text, kind="reply", topic_id=tid, session=sess, tag=f"s{sess['token']}")
    return done({"answer": "answered", "out_of_scope": "out_of_scope"}[out["category"]])


# ---- questions the first reply couldn't settle ---------------------------------------------

def _attempt(look_up: LookUp, topic: dict, question: Question) -> Answer:
    try:
        return look_up(topic, question)
    except Exception as e:  # noqa: BLE001 - the person still gets a reply, and the question stays owed
        log.exception("question lookup failed")
        return Answer("error", error=f"{e.__class__.__name__}: {e}"[:300])


def _answer_text(store: Store, tid: int, a: Answer, *, final: bool) -> str:
    if a.text:
        text = a.text
        if a.status != "answered" and a.still_open:
            text += f"\n\nStill open: {a.still_open}"
        src = source_lines(store, tid, a.evidence_ids)
        if src:
            text += "\n\nSources:\n" + "\n".join(f"  - {s}" for s in src)
    elif final:
        text = "We looked into your question over several research rounds and couldn't find a reliable answer."
        text += f" {a.still_open}" if a.still_open else ""
    else:
        text = "We looked for an answer to your question and couldn't find a reliable one yet."
        text += f" {a.still_open}" if a.still_open else ""
    if a.status != "answered":
        text += ("\n\nThis is our last email about this question unless you ask again; if a later drop covers it, "
                 "it will say so." if final else
                 "\n\nWe'll look again after the next research rounds and email you what we find, even if no "
                 "drop goes out.")
    return text + "\n" + "\n".join(M.ANSWER_HELP)


def _log_attempt(store: Store, tid: int, item_id: int, a: Answer, *, sent: bool, final: bool = False) -> None:
    if a.status == "answered":
        store.set_backlog_status(tid, [item_id], "answered", actor="answerer")
    store.log(tid, "answerer", "question_attempt", json.dumps({
        "item_id": item_id, "status": a.status, "sent": sent, "final": final, "cost": round(a.cost, 4),
        "error": a.error[:300], "still_open": a.still_open[:300]}))


def follow_up(store: Store, tr: Transport, cfg: MailConfig, look_up: Callable[[int], LookUp],
              say: Callable[[str], None] = lambda s: None) -> int:
    """Look again at each open stakeholder question once a research round has ended since the last
    attempt, and email the person who asked. Partial answers go out once, not after every round."""
    n = 0
    for t in store.list_topics():
        tid = t["topic_id"]
        if not store.can_run(tid):
            continue
        rounds = [d["finished_at"] for d in store.drops(tid) if d["status"] in ("done", "held") and d["finished_at"]]
        for b in reversed(store.backlog(tid)):             # oldest first
            if b["source"] != "stakeholder" or b["status"] not in ("open", "planned") or not b["stakeholder_id"]:
                continue
            sh = store.stakeholder(b["stakeholder_id"])
            tries = store.question_attempts(tid, b["item_id"])
            if not sh or not sh["active"] or any(x["final"] for x in tries):
                continue
            if tries and not any(r > tries[-1]["at"] for r in rounds):
                continue
            sess = store.session_for(tid, b["stakeholder_id"])
            rows = {q["item_id"]: q for q in store.email_questions(tid, b["stakeholder_id"])}
            row = rows.get(b["item_id"])
            asked = [m for m in store.mails(session_id=sess["session_id"], direction="in", kind="reply")
                     if m["raw"] and (m["message_id"] == row["message_id"] if row
                                      else m["created_at"] <= b["created_at"])]
            if not asked:
                continue
            if row is None:                                  # asked before conversations were kept
                store.add_email_question(b["item_id"], sess["session_id"], asked[-1]["message_id"], b["question"],
                                         recall(store, tid, sess, asked[-1]))
                row = {q["item_id"]: q for q in store.email_questions(tid, b["stakeholder_id"])}[b["item_id"]]
            inbound = M.parse(asked[-1]["raw"].encode())     # the email that raised it, to reply in its thread
            told = {k: row[k] for k in ("told", "still_open", "evidence_ids")} if row["told"] else None
            a = _attempt(look_up(tid), store.get_topic(tid),
                         Question(inbound.body_text, row["question"], row["memory"], told))
            if a.status == "error" and not a.cost:
                say(f"topic {tid} question #{b['item_id']}: not looked up ({a.error})")
                continue                                     # nothing was tried: a budget or provider stop
            final = a.status != "answered" and len(tries) + 1 >= MAX_TRIES
            send = a.status == "answered" or final or (bool(a.text) and not any(x["sent"] for x in tries))
            if send:
                _reply(store, tr, cfg, inbound, _answer_text(store, tid, a, final=final), kind="followup",
                       topic_id=tid, session=sess, tag=f"s{sess['token']}")
                store.record_told(b["item_id"], a.text or "No reliable answer after several rounds.", a.status,
                                  a.still_open, a.evidence_ids)
                n += 1
            _log_attempt(store, tid, b["item_id"], a, sent=send, final=final)
            say(f"topic {tid} question #{b['item_id']}: {a.status}" + (", emailed" if send else "")
                + (f" ({a.error})" if a.error else ""))
    return n


def poll(store: Store, tr: Transport, cfg: MailConfig, make_llm: Callable[[int], LLM],
         look_up: Callable[[int], LookUp] | None = None) -> PollResult:
    res = PollResult()
    try:
        raws = tr.fetch_new()
    except TransportError as e:
        log.error("%s", e)
        raise
    for raw in raws:
        try:
            handle(store, tr, cfg, raw, make_llm, res,
                   (lambda t, q: look_up(t["topic_id"])(t, q)) if look_up else None)
        except TransportError as e:  # sending the answer failed; keep going
            log.error("send failed: %s", e)
            res.add(-1, "error", str(e))
    return res
