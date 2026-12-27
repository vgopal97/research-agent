"""What the agent remembers of one stakeholder's conversation on one topic.

Short-term: the last messages from both sides word for word, and the drop being talked about, so a
follow-up like "and the second one?" can be understood.
Long-term: every question this person has asked with what they were told and what is still open,
and the interests they have stated. The question record is kept by code, not rewritten by a model,
so it can't drift; only the short list of interests comes from the router.

Everything is read through the person's own session and their own questions: nothing here can come
from another stakeholder's conversation. A question keeps a copy of the conversation as it stood
when it was asked, so later emails don't change what a retry looks up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from research_agent.engine.render import strip_admin
from research_agent.mail import messages as M
from research_agent.state.store import StateError, Store

RECENT, MESSAGE_CHARS = 6, 2500
DROP_CHARS = 12_000
EARLIER, TOLD_CHARS = 30, 400
TALK = {"in": {"reply"}, "out": {"reply", "followup"}}


@dataclass
class Question:
    """One emailed question: their words, the same question readable on its own, and the memory."""
    text: str
    standalone: str = ""
    memory: dict = field(default_factory=dict)
    told_so_far: dict | None = None         # on a retry: what the earlier email about it said


def recall(store: Store, topic_id: int, session: dict, mail: dict) -> dict:
    """The memory as it stood when `mail` (a row of email_messages, from this person) arrived."""
    sid = session["session_id"]
    before = [m for m in store.mails(session_id=sid) if m["mail_id"] < mail["mail_id"]]
    by_id = {m["message_id"]: m for m in before}
    chain = [mail["in_reply_to"], *reversed((mail["references"] or "").split())]
    thread = [by_id[i] for i in chain if i in by_id]

    talk = [m for m in before if m["kind"] in TALK[m["direction"]] and m["status"] != "ignored"]
    recent = talk[-RECENT:]
    replied_to = thread[0] if thread else None
    if replied_to in talk and replied_to not in recent:
        recent = [replied_to, *recent[1:]]
    messages = []
    for m in recent:
        text = (m["body_text"] or "") if m["direction"] == "in" else M.sent_text(m["raw"] or "")
        if text:
            messages.append({"from": "stakeholder" if m["direction"] == "in" else "you",
                             "at": str(m["created_at"])[:16], "text": _cut(text, MESSAGE_CHARS),
                             **({"replied_to": True} if m is replied_to else {})})

    # The drop under discussion: the one in this email thread, else the last one they were sent.
    drop = next((m for m in [*thread, *reversed(before)] if m["kind"] == "drop" and m["drop_id"]), None)
    return {
        "recent_messages": messages,
        "drop": _drop(store, topic_id, drop, replied_to) if drop else None,
        "earlier_questions": _earlier(store, topic_id, session["stakeholder_id"], mail["created_at"]),
        "interests": store.session_interests(sid),
        **({"older_summary": session["summary"]} if session.get("summary") else {}),
    }


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " [cut]"


def _drop(store: Store, topic_id: int, mail: dict, replied_to: dict | None) -> dict | None:
    try:
        d = store.get_drop(topic_id, mail["drop_id"])
    except StateError:
        return None
    return {"sent": str(mail["created_at"])[:10], "replied_to": mail is replied_to,
            "text": _cut(M.html_to_text(strip_admin(d["email_html"] or "")), DROP_CHARS)}


def _earlier(store: Store, topic_id: int, stakeholder_id: int, until) -> list[dict]:
    told = {q["item_id"]: q for q in store.email_questions(topic_id, stakeholder_id)}
    out = []
    for b in reversed(store.backlog(topic_id)):         # oldest first
        if b["source"] != "stakeholder" or b["stakeholder_id"] != stakeholder_id or b["created_at"] >= until:
            continue
        q = told.get(b["item_id"]) or {}
        # The status is live: a drop may have closed the question since the last email about it.
        status = {"answered": "answered", "rejected": "outside this topic"}.get(b["status"], "still open")
        e = {"asked": str(b["created_at"])[:10], "question": _cut(q.get("question") or b["question"], TOLD_CHARS),
             "status": status}
        if q.get("told"):
            e["you_said"] = _cut(q["told"], TOLD_CHARS)
            e["evidence_ids"] = q["evidence_ids"] or []
        if status == "still open" and q.get("still_open"):
            e["still_open"] = q["still_open"]
        if status == "answered" and q.get("told_status") != "answered":
            e["note"] = "answered in a later research drop"
        out.append(e)
    return out[-EARLIER:]
