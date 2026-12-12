"""How mail leaves and arrives. SMTP + IMAP works with Gmail and most mailboxes and needs
no public URL; a provider API (Postmark, SES, Resend) can implement the same two methods."""

from __future__ import annotations

import imaplib
import smtplib
import ssl
from email.message import EmailMessage
from typing import Protocol

from research_agent.mail.config import MailConfig


class TransportError(RuntimeError):
    pass


class Transport(Protocol):
    def send(self, msg: EmailMessage) -> None: ...

    def fetch_new(self) -> list[bytes]:
        """Raw RFC 822 bytes of messages not fetched before (marked seen once fetched)."""
        ...


class SmtpImapTransport:
    def __init__(self, cfg: MailConfig, mailbox: str = "INBOX"):
        self.cfg, self.mailbox = cfg, mailbox

    def send(self, msg: EmailMessage) -> None:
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

    def fetch_new(self) -> list[bytes]:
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
                    typ, msg = m.fetch(num, "(RFC822)")  # marks it \\Seen
                    if typ == "OK" and msg and isinstance(msg[0], tuple):
                        out.append(msg[0][1])
        except imaplib.IMAP4.error as e:
            raise TransportError(f"IMAP failed (check the app password and that IMAP is on): {e}") from None
        except OSError as e:
            raise TransportError(f"IMAP connection failed: {e}") from None
        return out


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
