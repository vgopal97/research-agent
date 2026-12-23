"""Repeat finds: when research rounds of a topic keep going back to the same site, ask the data
agent for a scheduled feed. The usual approval rules for new sources apply to what it finds."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from research_agent.state import schema as S
from research_agent.state.store import Store
from research_agent.webaccess import policy
from research_agent.webaccess import store as W

MIN_ROUNDS = 3                          # different rounds that used the site
WINDOW = timedelta(days=30)
ONE_PER = timedelta(days=7)             # per topic: a data-agent job costs real money
HAVE = ("sec.gov",)                     # filings already load every day


def request_feeds(store: Store, now: datetime, known_hosts=()) -> list[str]:
    """Opens at most one data request per topic per week. Returns lines for the tick report."""
    out = []
    for t in store.list_topics():
        if t["status"] != S.ACTIVE:
            continue
        tid = t["topic_id"]
        last = store.last_log("web_repeat", f"topic {tid} ")
        if last is not None and now - last < ONE_PER:
            continue
        rounds, asked, urls = defaultdict(set), defaultdict(list), defaultdict(list)
        for r in W.rows(store.eng, topic_id=tid, since=now - WINDOW):
            if not r["ok"] or r["drop_id"] is None:
                continue
            for s in (r["sources"] or [])[:1] if r["kind"] == "page" else r["sources"] or []:
                h = policy.clean_domain(s.get("domain") or "")
                if h and not policy.on_list(h, (*HAVE, *known_hosts)):
                    rounds[h].add(r["drop_id"])
                    urls[h].append(s["url"])
                    if r["kind"] == "search":
                        asked[h].append(r["query"])
        for h in sorted(rounds, key=lambda h: (-len(rounds[h]), h)):
            key = f"topic {tid} {h}"
            if len(rounds[h]) < MIN_ROUNDS or store.last_log("web_repeat", key) is not None:
                continue
            q = "; ".join(dict.fromkeys(asked[h][-5:]))
            need = (f"A scheduled feed for what research keeps looking up on {h} ({len(rounds[h])} rounds in "
                    f"{WINDOW.days} days). Lookups: {q or 'pages opened directly'}. Pages: "
                    + ", ".join(list(dict.fromkeys(urls[h]))[-4:]))
            stocks = ", ".join(s["symbol"] for s in store.get_topic(tid)["stocks"]) or "all stocks of the topic"
            rid = store.add_data_request(topic_id=tid, drop_id=None, hypothesis_id="", need=need[:1500],
                                         link=f"Repeat web lookups made while researching {stocks}"[:500])
            store.log(tid, "data agent", "web_repeat", f"{key}: R{rid}")
            out.append(f"R{rid}: asked the data agent for a feed; {h} was used in {len(rounds[h])} rounds "
                       f"of {t['title']}")
            break
    return out
