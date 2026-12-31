"""Which sites the agents may read, and which ones count as official."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse

# Exchanges, regulators and statistics offices: a document fetched from here is a filing or
# official data, so it can confirm a claim. Kept short on purpose.
OFFICIAL = (
    "sec.gov", "nseindia.com", "bseindia.com", "sebi.gov.in", "rbi.org.in", "mospi.gov.in", "pib.gov.in",
    "indiabudget.gov.in", "federalreserve.gov", "bls.gov", "bea.gov", "federalregister.gov", "stlouisfed.org",
)
# Names only a government or a treaty body can register, in any country, plus the big international
# bodies. Used for topics about any subject and for tables or documents turned into feeds; the short
# list above still decides for stock topics.
PUBLIC_BODY = re.compile(r"(^|\.)(gov|int)$|(^|\.)(gov|gob|gouv|govt)\.[a-z]{2}$|(^|\.)gc\.ca$"
                         r"|(^|\.)go\.(jp|kr|id|th|ke|tz|ug)$|(^|\.)europa\.eu$")
PUBLIC_BODIES = ("iea.org", "imf.org", "worldbank.org", "oecd.org", "un.org", "bis.org", "wto.org", "fao.org",
                 "opec.org", "iaea.org", "irena.org", "admin.ch", "bund.de")
# Readable without a search first, but still unverified: company news wires, open references.
KNOWN = ("businesswire.com", "globenewswire.com", "prnewswire.com", "nasdaq.com", "nyse.com", "imf.org",
         "worldbank.org", "prsindia.org", "ibef.org")
# Never read or cited. ET and Mint: their terms forbid it and the text is behind a paywall.
BLOCKED = ("economictimes.com", "economictimes.indiatimes.com", "livemint.com")


def clean_domain(d: str) -> str:
    """'https://www.Example.com/x' -> 'example.com'; '' if it isn't a domain."""
    d = (d or "").strip().lower()
    host = urlparse(d if "://" in d else f"https://{d}").hostname or ""
    host = host.removeprefix("www.").rstrip(".")
    return host if "." in host and " " not in host else ""


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower().removeprefix("www.").rstrip(".")


def clean_url(url: str) -> str:
    """Without the fragment and the utm_ tags search providers add, so one page has one address."""
    u = urlparse(str(url or "").strip())
    if "utm_" in u.query:
        u = u._replace(query=urlencode([(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True)
                                        if not k.strip().startswith("utm_")]))
    return u._replace(fragment="").geturl()


def on_list(host: str, domains) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def split_domains(text: str) -> list[str]:
    """The admin's list: one per line, or separated by commas or spaces."""
    out = [clean_domain(x) for x in (text or "").replace(",", " ").split()]
    return list(dict.fromkeys(d for d in out if d))


def blocked_domains(extra=()) -> list[str]:
    return list(dict.fromkeys([*BLOCKED, *extra]))


def is_public_body(host: str) -> bool:
    return bool(PUBLIC_BODY.search(host)) or on_list(host, (*OFFICIAL, *PUBLIC_BODIES))


def is_official(url: str, any_subject: bool = False) -> bool:
    host = host_of(url)
    return urlparse(url).scheme == "https" and (on_list(host, OFFICIAL) or (any_subject and is_public_body(host)))
