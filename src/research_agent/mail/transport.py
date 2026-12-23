"""How mail leaves and arrives. SMTP + IMAP works with Gmail and most mailboxes and needs
no public URL; a provider API (Postmark, SES, Resend) can implement the same two methods."""

from __future__ import annotations

import imaplib
import smtplib
import ssl
import time
from contextlib import contextmanager
from email import policy
from email.message import EmailMessage
from email.parser import BytesHeaderParser
from email.utils import getaddresses
from typing import Protocol

from research_agent.health import apis
from research_agent.mail.config import MailConfig


class TransportError(RuntimeError):
    pass


class Transport(Protocol):
    def send(self, msg: EmailMessage) -> None: ...

    def fetch_new(self) -> list[bytes]:
        """Raw RFC 822 bytes of messages not fetched before (marked seen once fetched)."""
        ...


@contextmanager
def _tracked(service: str, endpoint: str | None = None):
    """Refuse when the admin switched this off; count the call and its outcome."""
    try:
        apis.check(service)
    except apis.ServiceDisabled as e:
        raise TransportError(str(e)) from None
    t0 = time.monotonic()
    where = dict(method="SEND" if service == "mail_send" else "READ", endpoint=endpoint)
    try:
        yield
    except Exception as e:
        apis.record(service, ok=False, ms=int((time.monotonic() - t0) * 1000), error=str(e), **where)
        raise
    apis.record(service, ok=True, ms=int((time.monotonic() - t0) * 1000), **where)


class SmtpImapTransport:
    def __init__(self, cfg: MailConfig, mailbox: str = "INBOX"):
        self.cfg, self.mailbox = cfg, mailbox

    def send(self, msg: EmailMessage) -> None:
        with _tracked("mail_send", f"{self.cfg.smtp_host}:{self.cfg.smtp_port}"):
            self._send(msg)

    def fetch_new(self) -> list[bytes]:
        with _tracked("mail_read", f"{self.cfg.imap_host}:{self.cfg.imap_port}"):
            return self._fetch_new()

    def _send(self, msg: EmailMessage) -> None:
        ctx = ssl.create_default_context()
        try:
            if self.cfg.smtp_port == 465:
                with smtplib.SMTP_SSL(self.cfg.smtp_host, self.cfg.smtp_port, context=ctx, timeout=60) as s:
                    s.login(self.cfg.address, self.cfg.password)
                    s.send_message(msg)
            else:
                with smtplib.SMTP(self.cfg.smtp_host, self.cfg.smtp_port, timeout=60) as s:
                    s.starttls(context=ctx)
                    s.login(self.cfg.address, self.cfg.password)
                    s.send_message(msg)
        except smtplib.SMTPAuthenticationError:
            raise TransportError("SMTP login refused: check RA_MAIL_ADDRESS and the app password") from None
        except (smtplib.SMTPException, OSError) as e:
            raise TransportError(f"SMTP send failed: {e}") from None

    def _fetch_new(self) -> list[bytes]:
        out = []
        try:
            with imaplib.IMAP4_SSL(self.cfg.imap_host, self.cfg.imap_port,
                                   ssl_context=ssl.create_default_context()) as m:
                m.login(self.cfg.address, self.cfg.password)
                m.select(self.mailbox)
                typ, data = m.search(None, "UNSEEN")
                if typ != "OK":
                    raise TransportError(f"IMAP search failed: {typ}")
                for num in data[0].split():
                    if self.cfg.shared and not self._addressed_to_us(m, num):
                        continue  # another program's mail: leave it unread
                    typ, msg = m.fetch(num, "(BODY.PEEK[])")
                    if typ == "OK" and msg and isinstance(msg[0], tuple):
                        out.append(msg[0][1])
                        m.store(num, "+FLAGS", "\\Seen")
        except imaplib.IMAP4.error as e:
            raise TransportError(f"IMAP failed (check the app password and that IMAP is on): {e}") from None
        except OSError as e:
            raise TransportError(f"IMAP connection failed: {e}") from None
        return out

    def _addressed_to_us(self, m: imaplib.IMAP4, num: bytes) -> bool:
        typ, msg = m.fetch(num, "(BODY.PEEK[HEADER.FIELDS (TO CC DELIVERED-TO)])")
        if typ != "OK" or not msg or not isinstance(msg[0], tuple):
            return False
        return headers_to_us(self.cfg, msg[0][1])


def headers_to_us(cfg: MailConfig, raw_headers: bytes) -> bool:
    h = BytesHeaderParser(policy=policy.default).parsebytes(raw_headers)
    addrs = [a for k in ("To", "Cc", "Delivered-To") for _, a in getaddresses([str(v) for v in h.get_all(k, [])])]
    return cfg.is_ours(addrs)


class MemoryTransport:
    """For tests: keeps sent mail; inbound mail is queued with deliver()."""

    def __init__(self):
        self.sent: list[EmailMessage] = []
        self.inbox: list[bytes] = []

    def send(self, msg: EmailMessage) -> None:
        self.sent.append(msg)

    def deliver(self, raw: bytes | EmailMessage) -> None:
        self.inbox.append(raw if isinstance(raw, bytes) else raw.as_bytes())

    def fetch_new(self) -> list[bytes]:
        out, self.inbox = self.inbox, []
        return out
