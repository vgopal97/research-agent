"""Building outgoing mail and reading inbound mail. Pure code, no network."""

from __future__ import annotations

import html as htmlmod
import re
from dataclasses import dataclass, field
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import formataddr, getaddresses, make_msgid, parseaddr

from research_agent.mail.config import MailConfig

# ---- outgoing ---------------------------------------------------------------------------


def html_to_text(html: str) -> str:
    t = re.sub(r"(?is)<(script|style|head).*?</\1>", "", html)
    t = re.sub(r"(?i)<br\s*/?>|</p>|</h[1-6]>|</tr>|</li>|</ul>", "\n", t)
    t = re.sub(r"(?i)<li[^>]*>", "- ", t)
    t = re.sub(r"(?i)</t[dh]>", "  ", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = htmlmod.unescape(t)
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


# Subject tags, so the admin sees at a glance what an email is. Stakeholder mail carries none.
ADMIN = "[ADMIN_ONLY]"          # only the admin gets it
REPLY_NEEDED = "[REPLY NEEDED]"  # waits for the admin's answer


def admin_subject(text: str, reply_needed: bool = False) -> str:
    return f"{ADMIN} {REPLY_NEEDED + ' ' if reply_needed else ''}{text}"


# ---- "how to reply" footers: every email that can be answered says what an answer can be ----------

_BOX = ('<div style="max-width:680px;margin:16px auto 0;padding:14px 24px;border-top:1px solid #e7e5e4;'
        'font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;font-size:13px;line-height:1.5;color:#57534e;">')


def reply_help_html(title: str, items: list[str], notes: list[str] = ()) -> str:
    """A small boxed section for the end of an HTML email. Items and notes are trusted HTML."""
    lis = "".join(f'<li style="margin:0 0 4px;">{i}</li>' for i in items)
    ps = "".join(f'<p style="margin:6px 0 0;font-size:12px;color:#78716c;">{n}</p>' for n in notes)
    return (f'{_BOX}<p style="margin:0 0 6px;font-weight:600;color:#44403c;">{title}</p>'
            f'<ul style="margin:0;padding-left:18px;">{lis}</ul>{ps}</div>')


def reply_help_text(title: str, items: list[str], notes: list[str] = ()) -> list[str]:
    """The same section as plain-text lines."""
    out = ["", "----", title] + [f"  - {i}" for i in items]
    return out + ([""] + list(notes) if notes else [])


def add_footer(html: str, footer: str) -> str:
    """Put a footer just before </body>, or at the end when there is no body tag."""
    i = html.lower().rfind("</body>")
    return html + footer if i < 0 else html[:i] + footer + html[i:]


STAKEHOLDER_HELP = reply_help_html(
    "How to reply to this email",
    ["<b>Ask a question</b> about this research, for example <i>\"Why did the stock fall after results?\"</i> "
     "It is looked up when your email is read, and you get the answer by email.",
     "<b>Suggest what to look at next</b>, for example <i>\"Compare margins with the nearest competitor.\"</i> "
     "What can't be answered yet goes on the research list, and you get an email when there is more.",
     "<b>Reply \"unsubscribe\"</b> to stop these emails, or \"subscribe\" later to rejoin."],
    ["Use Reply on this email rather than writing a new one, so your message reaches this topic. Plain words "
     "are fine; one or two questions per email works best. Replies are read about every 15 minutes.",
     "This is educational research: questions asking whether to buy or sell, or for price targets, or about "
     "other topics, get a short note instead of an answer."])

ANSWER_HELP = reply_help_text(
    "How to reply",
    ["Reply with a follow-up question, or something you'd like the next drop to look at.",
     "Reply \"unsubscribe\" to stop emails on this topic."])


def build(cfg: MailConfig, *, to: str, subject: str, text: str, html: str | None = None, reply_tag: str | None = None,
          in_reply_to: str | None = None, references: str | None = None, auto: str = "auto-generated") -> EmailMessage:
    """One recipient per message, always: no stakeholder ever sees another's address."""
    m = EmailMessage()
    m["From"] = formataddr((cfg.name, cfg.address))
    m["To"] = to
    m["Subject"] = subject
    m["Message-ID"] = make_msgid(domain=cfg.domain)
    if reply_tag:
        m["Reply-To"] = cfg.plus(reply_tag)
    if in_reply_to:
        m["In-Reply-To"] = in_reply_to
        m["References"] = ((references or "") + " " + in_reply_to).strip()
    # loop safety: auto responders must not answer us (RFC 3834)
    m["Auto-Submitted"] = auto
    m["X-Auto-Response-Suppress"] = "All"
    m.set_content(text)
    if html:
        m.add_alternative(html, subtype="html")
    return m


# ---- inbound ------------------------------------------------------------------------------

AUTO_SUBJECT = re.compile(r"^\s*(auto(matic)?[ -]?reply|out of (the )?office|ooo\b|away from|vacation|"
                          r"delivery status notification|undeliverable|mail delivery failed|returned mail)", re.I)
NO_REPLY_SENDER = re.compile(r"(^|[.+_-])(no-?reply|do-?not-?reply|mailer-daemon|postmaster|bounce[s]?)@", re.I)
QUOTE_HEADER = re.compile(
    r"^(On .{0,200}wrote:|-----\s*Original Message\s*-----|From: .+|Sent from my \w+.*|"
    r"_{10,}|-- ?$)", re.I)


@dataclass
class Inbound:
    message_id: str
    from_addr: str
    from_name: str
    to_addrs: list[str]
    subject: str
    in_reply_to: str | None
    references: list[str]
    body_text: str            # new text only, quotes and signature removed
    raw: str
    headers: dict = field(default_factory=dict)

    @property
    def thread_ids(self) -> list[str]:
        ids = list(reversed(self.references))
        if self.in_reply_to and self.in_reply_to not in ids:
            ids.insert(0, self.in_reply_to)
        return ids


def _body(msg) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        content = part.get_content()
    except (LookupError, ValueError):
        content = part.get_payload(decode=True).decode("utf-8", "replace") if part.get_payload(decode=True) else ""
    return html_to_text(content) if part.get_content_type() == "text/html" else content


def _wrapped_quote_header(lines: list[str], i: int) -> bool:
    """A long "On <date>, <name> wrote:" that the mail program broke over up to three lines. Any other
    line that starts with "On" is the sender's own ("On the second one, who are they?")."""
    if not lines[i].strip().startswith("On "):
        return False
    for line in lines[i + 1:i + 3]:
        line = line.strip()
        if not line or line.startswith(("On ", ">")):
            return False
        if line.endswith("wrote:"):
            return True
    return False


def strip_quotes(text: str) -> str:
    """Keep only what the sender wrote this time."""
    out = []
    lines = text.replace("\r\n", "\n").split("\n")
    for i, line in enumerate(lines):
        s = line.strip()
        if _wrapped_quote_header(lines, i):
            break
        if s.startswith(">"):
            break
        if QUOTE_HEADER.match(s):
            break
        out.append(line)
    return "\n".join(out).strip()


def sent_text(raw: str) -> str:
    """What we wrote in an answer we sent, without the how-to-reply help and the disclaimer."""
    text = _body(BytesParser(policy=policy.default).parsebytes(raw.encode()))
    text = text.replace("\r\n", "\n")
    for end in ("\n----\nHow to reply", "\n--\n"):
        text = text.split(end)[0]
    return text.strip()


def parse(raw: bytes) -> Inbound:
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    name, addr = parseaddr(str(msg.get("From", "")))
    tos = []
    for h in ("To", "Cc", "Delivered-To"):
        for v in msg.get_all(h, []) or []:
            tos += [a.lower() for _, a in getaddresses([str(v)]) if a and a.lower() not in tos]
    refs = str(msg.get("References", "") or "").split()
    irt = str(msg.get("In-Reply-To", "") or "").strip() or None
    heads = {k.lower(): str(v) for k, v in msg.items() if k.lower() in (
        "auto-submitted", "x-autoreply", "x-autorespond", "precedence", "x-auto-response-suppress",
        "list-id", "list-unsubscribe", "return-path")}
    mid = str(msg.get("Message-ID", "") or "").strip() or f"<missing-{hash(raw)}@local>"
    return Inbound(mid, addr.lower(), name, tos, str(msg.get("Subject", "") or ""), irt, refs,
                   strip_quotes(_body(msg)), raw.decode("utf-8", "replace"), heads)


def ignore_reason(m: Inbound, own_address: str) -> str | None:
    """Why this mail must not get an automatic answer (email-loop rules), or None."""
    h = m.headers
    local, _, dom = m.from_addr.partition("@")
    own_local, _, own_dom = own_address.partition("@")
    if dom == own_dom and local.split("+")[0] == own_local:
        return "from ourselves"
    if h.get("auto-submitted", "no").lower() != "no":
        return "auto-submitted"
    if "x-autoreply" in h or "x-autorespond" in h:
        return "auto-reply header"
    if h.get("precedence", "").lower() in ("bulk", "junk", "list", "auto_reply"):
        return "bulk/list precedence"
    if "list-id" in h:
        return "mailing list"
    if h.get("return-path", "").strip() in ("<>", ""):
        if "return-path" in h:
            return "bounce (empty return path)"
    if NO_REPLY_SENDER.search(m.from_addr):
        return "no-reply sender"
    if AUTO_SUBJECT.search(m.subject):
        return "auto-reply subject"
    return None


UNSUBSCRIBE = re.compile(r"^\s*(unsubscribe|stop|remove me|please remove me)\b", re.I)
RESUBSCRIBE = re.compile(r"^\s*(subscribe|resubscribe|start)\b", re.I)


def subscription_command(text: str) -> str | None:
    first = text.strip().split("\n", 1)[0] if text.strip() else ""
    if UNSUBSCRIBE.match(first):
        return "unsubscribe"
    if RESUBSCRIBE.match(first) and len(first.split()) <= 3:
        return "subscribe"
    return None


APPROVE = re.compile(r"^\s*(ok(ay)?|approve[d]?|yes|go( ahead)?|lgtm|looks good|fine|proceed)\b", re.I)
REJECT = re.compile(r"^\s*(no|reject(ed)?|stop|cancel|don'?t)\b", re.I)


def approval_command(text: str) -> tuple[str, str]:
    """('approve' | 'reject' | 'comment', the rest of the text)."""
    t = text.strip()
    if REJECT.match(t):
        return "reject", REJECT.sub("", t, count=1).lstrip(" .,!:-\n").strip()
    if APPROVE.match(t):
        return "approve", APPROVE.sub("", t, count=1).lstrip(" .,!:-\n").strip()
    return "comment", t
