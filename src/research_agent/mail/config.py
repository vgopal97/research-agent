"""Mail settings from the environment (set in ~/.zshrc, never in the repo).

  RA_MAIL_ADDRESS    the agent's mailbox, e.g. name.research@gmail.com
  RA_MAIL_PASSWORD   its app password (Gmail: Google Account > Security > App passwords)
  RA_ADMIN_EMAIL     where plan approvals go; replies from it can approve plans
  RA_MAIL_NAME       display name (default "Research Agent")
  RA_SMTP_HOST / RA_SMTP_PORT   default smtp.gmail.com:465 (SSL)
  RA_IMAP_HOST / RA_IMAP_PORT   default imap.gmail.com:993 (SSL)
"""

from __future__ import annotations

import os
from dataclasses import dataclass


class MailConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class MailConfig:
    address: str
    password: str
    admin: str
    name: str = "Research Agent"
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 465
    imap_host: str = "imap.gmail.com"
    imap_port: int = 993

    @property
    def domain(self) -> str:
        return self.address.split("@", 1)[1]

    def plus(self, tag: str) -> str:
        """research+tag@domain: Gmail and most providers deliver plus addresses to the same box."""
        local, dom = self.address.split("@", 1)
        return f"{local}+{tag}@{dom}"

    @classmethod
    def from_env(cls) -> "MailConfig":
        missing = [k for k in ("RA_MAIL_ADDRESS", "RA_MAIL_PASSWORD", "RA_ADMIN_EMAIL") if not os.environ.get(k)]
        if missing:
            raise MailConfigError("mail is not set up: missing " + ", ".join(missing) + " (see README, Email)")
        addr = os.environ["RA_MAIL_ADDRESS"].strip().lower()
        if "@" not in addr:
            raise MailConfigError("RA_MAIL_ADDRESS is not an email address")
        return cls(address=addr, password=os.environ["RA_MAIL_PASSWORD"],
                   admin=os.environ["RA_ADMIN_EMAIL"].strip().lower(),
                   name=os.environ.get("RA_MAIL_NAME", "Research Agent"),
                   smtp_host=os.environ.get("RA_SMTP_HOST", "smtp.gmail.com"),
                   smtp_port=int(os.environ.get("RA_SMTP_PORT", "465")),
                   imap_host=os.environ.get("RA_IMAP_HOST", "imap.gmail.com"),
                   imap_port=int(os.environ.get("RA_IMAP_PORT", "993")))
