"""Fetching from the web for feeds and the scout: public hosts only, size and time capped.

Every hop (including redirects) must resolve to public addresses, so a page or a spec can't
point the agent at the home network (router, NAS, the dashboard itself)."""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urljoin, urlparse

import httpx

from research_agent.health import apis

MAX_BYTES = 30_000_000
TIMEOUT = 30.0
USER_AGENT = "research-agent/0.5 (data loader)"

# Tests swap these: a MockTransport and a resolver that accepts test hosts.
TRANSPORT: httpx.BaseTransport | None = None


class FetchError(RuntimeError):
    pass


def _resolve(host: str) -> list[str]:
    return [ai[4][0] for ai in socket.getaddrinfo(host, None)]


RESOLVE = _resolve


def check_url(url: str) -> str:
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise FetchError(f"only http(s) URLs: {url[:200]}")
    if u.username or u.password:
        raise FetchError("URLs with credentials are not allowed")
    host = u.hostname
    try:
        addrs = RESOLVE(host)
    except OSError as e:
        raise FetchError(f"cannot resolve {host}: {e}") from None
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%")[0])
        if not ip.is_global:
            raise FetchError(f"{host} is not a public address; refused")
    return host


def robots_allow(url: str, seen: dict) -> bool:
    """Whether the site's robots.txt lets us read this page. `seen` keeps one answer per site."""
    from urllib.robotparser import RobotFileParser

    u = urlparse(url)
    root = f"{u.scheme}://{u.netloc}"
    if root not in seen:
        rp = RobotFileParser()
        try:
            rp.parse(get(root + "/robots.txt", max_bytes=500_000)[0].decode("utf-8", errors="replace").splitlines())
        except FetchError:                               # none, or not readable: nothing is forbidden
            rp.parse([])
        seen[root] = rp
    return seen[root].can_fetch(USER_AGENT, url)


def headers_for(url: str, extra: dict | None = None) -> dict:
    h = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    host = urlparse(url).hostname or ""
    if host.endswith("sec.gov") and os.environ.get("SEC_USER_AGENT"):
        h["User-Agent"] = os.environ["SEC_USER_AGENT"]   # SEC asks for a contact in the UA
    if host == "nseindia.com" or host.endswith(".nseindia.com"):
        from research_agent.adapters.nse import NSEClient

        h.update(NSEClient.HEADERS)                      # NSE refuses clients that don't look like a browser
    if extra:
        h.update(extra)
    return h


def service_for(url: str) -> str:
    """Count calls to hosts we know under their service (sec.gov -> edgar); the rest is "web"."""
    host = urlparse(url).hostname or ""
    for suffix, svc in (("sec.gov", "edgar"), ("nseindia.com", "nse"), ("massive.com", "massive"),
                        ("polygon.io", "massive"), ("alpaca.markets", "alpaca"), ("upstox.com", "upstox"), ("stlouisfed.org", "fred"), ("nasdaq.com", "nasdaq")):
        if host == suffix or host.endswith("." + suffix):
            return svc
    return "web"


def get(url: str, *, headers: dict | None = None, params: dict | None = None, max_bytes: int = MAX_BYTES,
        allowed_hosts: set[str] | None = None, service: str | None = None,
        check_host=None) -> tuple[bytes, str, str]:
    """GET with manual redirects (each hop checked). Returns (body, content_type, final_url).
    check_host(host) may raise FetchError to refuse a hop. Counted on the health page under `service` (a feed passes "feed:<name>")."""
    with apis.client(service or service_for(url), TRANSPORT, timeout=TIMEOUT, follow_redirects=False) as client:
        for _ in range(6):
            host = check_url(url)
            if allowed_hosts is not None and not any(host == h or host.endswith("." + h) for h in allowed_hosts):
                raise FetchError(f"{host} is not one of this feed's hosts ({', '.join(sorted(allowed_hosts))})")
            if check_host is not None:
                check_host(host)
            try:
                with client.stream("GET", url, headers=headers_for(url, headers), params=params) as r:
                    if r.is_redirect:
                        url = urljoin(url, r.headers.get("location", ""))
                        params = None
                        continue
                    if r.status_code >= 400:
                        raise FetchError(f"HTTP {r.status_code} from {host}")
                    buf = bytearray()
                    for chunk in r.iter_bytes():
                        buf += chunk
                        if len(buf) > max_bytes:
                            raise FetchError(f"response from {host} is over {max_bytes // 1_000_000} MB")
                    return bytes(buf), r.headers.get("content-type", ""), url
            except httpx.HTTPError as e:
                raise FetchError(f"{host}: {e.__class__.__name__}: {e}") from None
    raise FetchError("too many redirects")
