"""Topic state: research topics, stakeholders, drops, ledger, backlog, budgets, audit log.

Kept in its own database, apart from the market store (market.duckdb), because it is
read-write application state rather than versioned market facts. SQLAlchemy Core keeps the
SQL portable: SQLite on the admin's machine now, Postgres later (see the design doc).

Conventions shared with the market side:
- Market codes are "NSE" and "US" (research_agent.markets).
- Stocks are (exchange, security_id) from market.duckdb; the symbol is a display label only.
- All timestamps are naive UTC.
"""

from __future__ import annotations

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, ForeignKey, Integer, MetaData, String,
                        Table, Text, UniqueConstraint)

metadata = MetaData()

# Topic status. The engine must call store.can_run() before any LLM work; only "active" runs.
DRAFT, ACTIVE, PAUSED, CLOSED, ARCHIVED = "draft", "active", "paused", "closed", "archived"
STATUSES = (DRAFT, ACTIVE, PAUSED, CLOSED, ARCHIVED)

topics = Table(
    "topics", metadata,
    Column("topic_id", Integer, primary_key=True),
    Column("title", String(200), nullable=False),
    Column("question", Text, nullable=False),            # the brief's research question
    Column("markets", JSON, nullable=False),             # ["NSE"], ["US"] or ["NSE", "US"]
    Column("horizon", String(100)),                      # e.g. "3 months"
    Column("out_of_scope", Text),
    Column("status", String(20), nullable=False),
    Column("config", JSON, nullable=False),              # admin rules; see config.TopicConfig
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    Column("status_changed_at", DateTime, nullable=False),
    Column("closed_reason", String(200)),
)

# Stocks in the brief. security_id is NULL when the market store couldn't resolve the symbol yet.
topic_stocks = Table(
    "topic_stocks", metadata,
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), primary_key=True),
    Column("exchange", String(10), primary_key=True),
    Column("symbol", String(40), primary_key=True),      # display label as the admin typed it
    Column("security_id", Integer),
    Column("name", String(200)),
)

stakeholders = Table(
    "stakeholders", metadata,
    Column("stakeholder_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("name", String(200)),
    Column("email", String(320), nullable=False),
    Column("active", Boolean, nullable=False, default=True),
    Column("joined_at", DateTime, nullable=False),
    UniqueConstraint("topic_id", "email"),
)

# A drop is one research run. trigger: schedule | event | admin. status: pending | running |
# done | failed | cancelled. The scheduler picks up pending drops of active topics.
drops = Table(
    "drops", metadata,
    Column("drop_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("trigger", String(20), nullable=False),
    Column("status", String(20), nullable=False),
    Column("requested_at", DateTime, nullable=False),
    Column("started_at", DateTime),
    Column("finished_at", DateTime),
    Column("summary", Text),
    Column("email_html", Text),                          # rendered drop email
    Column("cost_usd", Float, nullable=False, default=0.0),
    Column("tokens", Integer, nullable=False, default=0),
    Column("error", Text),
)

# Evidence store: passages and data results, each with a global ID.
evidence = Table(
    "evidence", metadata,
    Column("evidence_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("drop_id", Integer, ForeignKey("drops.drop_id", ondelete="SET NULL")),
    Column("source_type", String(40), nullable=False),   # tool | filing | news | sql | ...
    Column("source_ref", Text, nullable=False),          # tool call id, URL, accession, ...
    Column("content", Text),
    Column("created_at", DateTime, nullable=False),
)

# Findings ledger: each claim with log-odds confidence, as-of date and evidence IDs.
findings = Table(
    "findings", metadata,
    Column("finding_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("claim", Text, nullable=False),
    Column("log_odds", Float, nullable=False, default=0.0),
    Column("as_of", DateTime, nullable=False),
    Column("evidence_ids", JSON, nullable=False),
    Column("status", String(20), nullable=False),        # open | settled | reopened | dropped
    Column("updated_at", DateTime, nullable=False),
)

# Backlog: open questions from stakeholders and the agent.
backlog = Table(
    "backlog", metadata,
    Column("item_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("question", Text, nullable=False),
    Column("source", String(20), nullable=False),        # stakeholder | agent | admin
    Column("stakeholder_id", Integer, ForeignKey("stakeholders.stakeholder_id", ondelete="SET NULL")),
    Column("status", String(20), nullable=False),        # open | planned | answered | rejected
    Column("created_at", DateTime, nullable=False),
)

# Admin actions and system events, for the activity log.
audit_log = Table(
    "audit_log", metadata,
    Column("entry_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE")),
    Column("at", DateTime, nullable=False),
    Column("actor", String(40), nullable=False),         # admin | engine | scheduler
    Column("action", String(40), nullable=False),
    Column("detail", Text),
)

# Global settings (budgets per call, worker, drop, global day; defaults for new topics).
settings = Table(
    "settings", metadata,
    Column("key", String(80), primary_key=True),
    Column("value", JSON, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)

# ---- Milestone 3: email sessions, mail audit, LLM usage outside drops ---------------------

# One email session per stakeholder per topic. `token` goes in the reply-to plus address
# (research+<token>@domain) as a backup match when In-Reply-To/References are missing.
email_sessions = Table(
    "email_sessions", metadata,
    Column("session_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("stakeholder_id", Integer, ForeignKey("stakeholders.stakeholder_id", ondelete="CASCADE"), nullable=False),
    Column("token", String(40), nullable=False, unique=True),
    Column("summary", Text, nullable=False, default=""),   # from before email_questions; read, no longer written
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    UniqueConstraint("topic_id", "stakeholder_id"),
)

# A stakeholder's question by email: the long-term memory of what they asked and were told. `memory`
# is the conversation as it stood when they asked, for the retries. The backlog row holds the status.
email_questions = Table(
    "email_questions", metadata,
    Column("item_id", Integer, ForeignKey("backlog.item_id", ondelete="CASCADE"), primary_key=True),
    Column("session_id", Integer, ForeignKey("email_sessions.session_id", ondelete="CASCADE"), nullable=False),
    Column("message_id", String(300), nullable=False),   # the email that asked it
    Column("question", Text, nullable=False),            # rewritten so it can be read on its own
    Column("memory", JSON, nullable=False),
    Column("told", Text),                                # the last answer emailed to them
    Column("told_status", String(20)),                   # answered | partial | not_found | error | out_of_scope
    Column("still_open", Text),
    Column("evidence_ids", JSON),
    Column("told_at", DateTime),
)

# What a stakeholder said they care about, across their questions on the topic.
session_interests = Table(
    "session_interests", metadata,
    Column("session_id", Integer, ForeignKey("email_sessions.session_id", ondelete="CASCADE"), primary_key=True),
    Column("interests", JSON, nullable=False),           # short phrases
    Column("updated_at", DateTime, nullable=False),
)

# Every mail in and out, raw kept for audit. Prompts only ever get the new text of a person's own
# mails and the text we wrote to them, in their own conversation (mail/memory.py). direction: in | out.
# kind: drop | reply | plan | ack | other. status for inbound: received | ignored | answered |
# backlogged | out_of_scope | subscription | approval | error.
email_messages = Table(
    "email_messages", metadata,
    Column("mail_id", Integer, primary_key=True),
    Column("direction", String(3), nullable=False),
    Column("kind", String(20), nullable=False),
    Column("message_id", String(300), nullable=False, unique=True),
    Column("in_reply_to", String(300)),
    Column("references", Text),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE")),
    Column("session_id", Integer, ForeignKey("email_sessions.session_id", ondelete="SET NULL")),
    Column("drop_id", Integer, ForeignKey("drops.drop_id", ondelete="SET NULL")),
    Column("from_addr", String(320)),
    Column("to_addr", String(320)),
    Column("subject", Text),
    Column("body_text", Text),                           # inbound: the new text only, quotes stripped
    Column("raw", Text),
    Column("status", String(20), nullable=False),
    Column("detail", Text),
    Column("created_at", DateTime, nullable=False),
)

# Model spend outside drops (reply router, plan revisions), so budgets see all spend.
llm_usage = Table(
    "llm_usage", metadata,
    Column("usage_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE")),
    Column("role", String(20), nullable=False),
    Column("model", String(100), nullable=False),
    Column("tokens", Integer, nullable=False),
    Column("cost_usd", Float, nullable=False),
    Column("at", DateTime, nullable=False),
)

# Drop statuses beyond pending/running/done/failed/cancelled (milestone 3, plan approval):
#   awaiting_approval: plan made, waiting for the admin (proceeds after approval_timeout_hours)
#   approved: the admin approved (or the timeout passed); the engine resumes it from "test"
# Send when ready: every drop row is a research round. A round that the readiness check sends
# ends "done" (emailed); one it holds back ends "held" (findings kept, nothing emailed).
DROP_OPEN_STATUSES = ("pending", "running", "awaiting_approval", "approved")

# ---- Milestone 5: data requests and feeds ------------------------------------------------

# A request for data the research couldn't find. Code checks the hypothesis and the link to the
# topic's stocks; a small model judges scope. scope: in_scope | adjacent | out_of_scope.
# status: rejected | open | awaiting_admin | working | done | one_off | not_feasible | failed
data_requests = Table(
    "data_requests", metadata,
    Column("request_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE")),
    Column("drop_id", Integer, ForeignKey("drops.drop_id", ondelete="SET NULL")),
    Column("hypothesis_id", String(20)),
    Column("need", Text, nullable=False),
    Column("link", Text, nullable=False),
    Column("scope", String(20)),
    Column("status", String(20), nullable=False),
    Column("feed_id", Integer),
    Column("detail", Text),
    Column("attempts", Integer, nullable=False, default=0),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)

# What a topic's question needs to be answered, worked out from the question (engine/datamap.py).
# status: have | stand_in (something related, labelled) | requested | awaiting_admin | missing
topic_needs = Table(
    "topic_needs", metadata,
    Column("need_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("question_key", String(64), nullable=False),     # the question it was worked out from
    Column("name", String(200), nullable=False),
    Column("why", Text, nullable=False),
    Column("status", String(20), nullable=False),
    Column("datasets", JSON, nullable=False),               # tables that hold it
    Column("listings", JSON, nullable=False),               # [{exchange, symbol, security_id, name}]
    Column("stand_in", Text, nullable=False),               # how the stand-in differs from the real thing
    Column("request_id", Integer),
    Column("detail", Text),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)

# A connector the data agent wrote, as a declarative spec (never code). status:
#   awaiting_approval (paid or scraped source) | active | broken | disabled | one_off
feeds = Table(
    "feeds", metadata,
    Column("feed_id", Integer, primary_key=True),
    Column("name", String(60), nullable=False, unique=True),
    Column("spec", JSON, nullable=False),
    Column("status", String(20), nullable=False),
    Column("request_id", Integer),
    Column("last_ok", DateTime),
    Column("last_run", DateTime),
    Column("last_error", Text),
    Column("repairs_today", Integer, nullable=False, default=0),
    Column("repairs_day", String(10)),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)

# Research disputing delivered data. One row per round. problem: coverage | gaps | wrong_field |
# stale | other. outcome: pending | retried | defended | arbitration | accepted | not_feasible |
# admin | closed (raised after arbitration: research uses the data as is)
data_feedback = Table(
    "data_feedback", metadata,
    Column("feedback_id", Integer, primary_key=True),
    Column("request_id", Integer, nullable=False),
    Column("feed_id", Integer),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE")),
    Column("drop_id", Integer, ForeignKey("drops.drop_id", ondelete="SET NULL")),
    Column("hypothesis_id", String(20)),
    Column("round", Integer, nullable=False),
    Column("problem", String(20), nullable=False),
    Column("detail", Text, nullable=False),
    Column("agent_reply", Text),
    Column("outcome", String(20), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)

# ---- Health dashboard: outside services (APIs) ---------------------------------------------

# One row per outside service ("openai", "massive", "feed:<name>", ...): the admin's switch and
# quota, and the latest outcome. Rows appear on first use or when the admin changes a setting.
api_services = Table(
    "api_services", metadata,
    Column("service", String(80), primary_key=True),
    Column("enabled", Boolean, nullable=False, default=True),
    Column("quota_day", Integer),                        # requests per UTC day (None: no limit)
    Column("quota_month", Integer),                      # requests per calendar month (UTC)
    Column("pause_on_quota", Boolean, nullable=False, default=False),   # block calls once a quota is hit
    Column("last_ok_at", DateTime),
    Column("last_error_at", DateTime),
    Column("last_error", Text),
    Column("consecutive_errors", Integer, nullable=False, default=0),
    Column("alerted_at", DateTime),                      # last "service keeps failing" admin email
    Column("updated_at", DateTime, nullable=False),
)

# Requests per service and UTC day. tokens: LLM tokens; ms_total: summed latency.
api_usage = Table(
    "api_usage", metadata,
    Column("service", String(80), primary_key=True),
    Column("day", String(10), primary_key=True),         # YYYY-MM-DD (UTC)
    Column("requests", Integer, nullable=False, default=0),
    Column("errors", Integer, nullable=False, default=0),
    Column("ms_total", Integer, nullable=False, default=0),
    Column("tokens", Integer, nullable=False, default=0),
)

# ---- Send when ready: wake-ups -------------------------------------------------------------

# Why a topic should run its next research round. kind:
#   data:  a hypothesis was parked waiting on a data request (request_id); due when the data lands
#   timer: the lead booked it (schedule_wakeup). spec holds the rule, never a model-computed date:
#          {"anchor": "results" | "sessions" | "time", "symbol", "exchange", "offset_sessions", "at_ist"}
#          Code resolves it on every tick (due_at is code's latest estimate, naive UTC).
# status: waiting | due | claimed (a round picked it up) | cancelled | expired
wakeups = Table(
    "wakeups", metadata,
    Column("wakeup_id", Integer, primary_key=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE"), nullable=False),
    Column("kind", String(10), nullable=False),
    Column("status", String(12), nullable=False),
    Column("reason", Text, nullable=False),
    Column("spec", JSON, nullable=False),
    Column("hypothesis", JSON),                          # parked hypothesis (data kind), re-planned when due
    Column("request_id", Integer),                       # data request it waits on, if any
    Column("due_at", DateTime),                          # code's resolved time (estimate until due)
    Column("detail", Text),                              # what it is waiting for, in plain words
    Column("created_drop_id", Integer),
    Column("claimed_drop_id", Integer),
    Column("expires_at", DateTime, nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)
WAKEUP_OPEN = ("waiting", "due")

# ---- Knowledge graph -----------------------------------------------------------------------

# Typed nodes and links shared by all topics (research_agent.graph; ordinary tables, no graph
# database). Code is the only writer. status: proposed | tested | confirmed | archived. backbone
# rows come from the seeding job (listings, sectors, indicators, regulators) and are never pruned.
kg_nodes = Table(
    "kg_nodes", metadata,
    Column("node_id", Integer, primary_key=True),
    Column("type", String(12), nullable=False),          # see graph.model.NODE_TYPES
    Column("name", String(300), nullable=False),
    Column("key", String(300), nullable=False),          # normalised name; companies: issuer id
    Column("status", String(12), nullable=False),
    Column("backbone", Boolean, nullable=False, default=False),
    Column("origin", String(20), nullable=False),        # seed | research | data agent | admin
    Column("attrs", JSON, nullable=False),               # data series, SIC, listing flags, distinct_from ...
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="SET NULL")),   # who proposed it
    Column("merged_into", Integer),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    UniqueConstraint("type", "key"),
)

# Other names and identifiers: "nse:hdfcbank", "us:iren", "isin:...", "cik:...", normalised names.
# One alias may point at several nodes (two companies can share a name); lookups then ask which.
kg_aliases = Table(
    "kg_aliases", metadata,
    Column("alias", String(300), primary_key=True),
    Column("node_id", Integer, ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), primary_key=True, index=True),
)

kg_edges = Table(
    "kg_edges", metadata,
    Column("edge_id", Integer, primary_key=True),
    Column("src", Integer, ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), nullable=False),
    Column("rel", String(16), nullable=False),           # see graph.model.RELS
    Column("dst", Integer, ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), nullable=False, index=True),
    Column("direction", Integer, nullable=False, default=0),   # +1 same way, -1 opposite, 0 unclear / n.a.
    Column("strength", String(10)),                      # weak | medium | strong
    Column("share", Float),                              # exposed_to: share of revenue, 0-1
    Column("confidence", Float, nullable=False, default=0.5),  # as of evidence_at; decays on read
    Column("status", String(12), nullable=False),
    Column("basis", String(10)),                         # what the status rests on: source | ledger
    Column("backbone", Boolean, nullable=False, default=False),
    Column("origin", String(20), nullable=False),
    Column("note", Text),
    Column("sources", JSON, nullable=False),             # facts: filing accessions, URLs, datasets
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="SET NULL")),
    Column("evidence_at", DateTime),                     # last evidence that counted
    Column("archived_why", String(200)),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    UniqueConstraint("src", "rel", "dst"),
)

# Which ledger claims test a link. stance +1: the claim being true supports the link; -1: it speaks against it.
kg_edge_findings = Table(
    "kg_edge_findings", metadata,
    Column("edge_id", Integer, ForeignKey("kg_edges.edge_id", ondelete="CASCADE"), primary_key=True),
    Column("finding_id", Integer, ForeignKey("findings.finding_id", ondelete="CASCADE"), primary_key=True),
    Column("stance", Integer, nullable=False),
)

# Claims that can only help their link: narrower than the link (one contract, one week), so the claim
# failing says nothing about it. The plan declares this (if_false) and the plan reviewer can add to it.
kg_one_sided = Table(
    "kg_one_sided", metadata,
    Column("edge_id", Integer, ForeignKey("kg_edges.edge_id", ondelete="CASCADE"), primary_key=True),
    Column("finding_id", Integer, ForeignKey("findings.finding_id", ondelete="CASCADE"), primary_key=True),
)

# Keyword pool: terms from a company's own filings that may name a driver of its business
# (graph/pool.py). Terms are kept with the filter that rejected them, so the filters can be judged.
kg_terms = Table(
    "kg_terms", metadata,
    Column("term_id", Integer, primary_key=True),
    Column("node_id", Integer, ForeignKey("kg_nodes.node_id", ondelete="CASCADE"), nullable=False),   # the company
    Column("key", String(120), nullable=False),          # stemmed words
    Column("term", String(120), nullable=False),         # as the filings write it
    Column("status", String(12), nullable=False),        # kept | rejected | archived
    Column("why", String(200)),                          # the filter that rejected it
    Column("mentions", Integer, nullable=False, default=0),
    Column("filings", Integer, nullable=False, default=0),
    Column("ratio", Float),                              # how much oftener than in other companies' filings
    Column("news", Integer, nullable=False, default=0),  # saved articles naming it, last 30 days
    Column("driver", String(120)),                       # the driver it was matched to
    Column("affects", String(10)),                       # revenue | costs | funding
    Column("direction", String(10)),
    Column("quote", Text),
    Column("accession", String(40)),
    Column("edge_id", Integer),                          # the link it suggested, if any
    Column("first_at", DateTime, nullable=False),
    Column("seen_at", DateTime, nullable=False),         # last run that found it in the filings
    UniqueConstraint("node_id", "key"),
)

# Every change to the graph. Bulk seeding writes one line per run with counts.
kg_log = Table(
    "kg_log", metadata,
    Column("log_id", Integer, primary_key=True),
    Column("at", DateTime, nullable=False),
    Column("actor", String(40), nullable=False),
    Column("action", String(24), nullable=False),
    Column("node_id", Integer),
    Column("edge_id", Integer),
    Column("topic_id", Integer),
    Column("drop_id", Integer),
    Column("detail", Text),
)

# ---- Web access of the research workers ------------------------------------------------------

# Search answers and page texts, reused until expires_at. kind: search | page.
web_cache = Table(
    "web_cache", metadata,
    Column("kind", String(10), primary_key=True),
    Column("key", String(2000), primary_key=True),
    Column("content", Text, nullable=False),             # JSON
    Column("fetched_at", DateTime, nullable=False),
    Column("expires_at", DateTime, nullable=False),
)

# One row per web_search or fetch_page call. units: searches the provider billed, or 1 for a page
# download; 0 for a cache hit. The round and daily budgets, and the repeat finds, count from here.
web_log = Table(
    "web_log", metadata,
    Column("log_id", Integer, primary_key=True),
    Column("at", DateTime, nullable=False, index=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE")),
    Column("drop_id", Integer, ForeignKey("drops.drop_id", ondelete="SET NULL"), index=True),
    Column("worker", String(40)),
    Column("kind", String(10), nullable=False),          # search | page
    Column("query", Text, nullable=False),               # the search, or the URL
    Column("provider", String(100)),
    Column("units", Integer, nullable=False, default=0),
    Column("cost_usd", Float, nullable=False, default=0.0),   # search fee only; tokens are in the drop's cost
    Column("cached", Boolean, nullable=False, default=False),
    Column("ok", Boolean, nullable=False),
    Column("error", Text),
    Column("sources", JSON),                             # [{url, domain, title}]
)

# One row per outside call (HTTP request, model call, mail session), for the telemetry page.
# endpoint: host + path without the query (keys live there), or "provider:model" for model
# calls. info: model, role, tokens, cost, topic/drop, fallback, a snippet of an error response.
# Kept 30 days (`ra maintain`).
api_calls = Table(
    "api_calls", metadata,
    Column("call_id", Integer, primary_key=True),
    Column("at", DateTime, nullable=False, index=True),
    Column("service", String(80), nullable=False, index=True),
    Column("method", String(10)),
    Column("endpoint", String(300)),
    Column("status", Integer),                           # HTTP status; None for network errors and non-HTTP
    Column("ok", Boolean, nullable=False),
    Column("ms", Integer, nullable=False, default=0),
    Column("bytes_out", Integer),
    Column("bytes_in", Integer),
    Column("error", Text),
    Column("info", JSON),
)

# The admin's notes on each service's subscription, and what happens when it hits a limit.
# on_limit: stop (no more calls) | continue (count only) | fallback (send calls to `fallback`,
# a "provider:model" spec for model providers). limited_until/limited_reason: the provider
# itself said we're out (HTTP 402, or a model provider's rate limit or quota error).
api_plans = Table(
    "api_plans", metadata,
    Column("service", String(80), primary_key=True),
    Column("plan", String(120)),
    Column("cost_usd_month", Float),
    Column("limits", Text),
    Column("resets", String(120)),
    Column("billing_url", String(300)),
    Column("notes", Text),
    Column("on_limit", String(20)),
    Column("fallback", String(120)),
    Column("limited_until", DateTime),
    Column("limited_reason", Text),
    Column("updated_at", DateTime, nullable=False),
)

# ---- News (World News API, Benzinga) ----------------------------------------------------------

# Articles from the news APIs, kept so a later round, a back-dated run or a repeat search reads
# them without spending quota. published_at is the publisher's time; first_seen_at is when we got it.
news_articles = Table(
    "news_articles", metadata,
    Column("article_id", Integer, primary_key=True),
    Column("provider", String(20), nullable=False),      # worldnews | benzinga
    Column("ext_id", String(64), nullable=False),        # the provider's id
    Column("published_at", DateTime, nullable=False, index=True),
    Column("first_seen_at", DateTime, nullable=False),
    Column("title", Text, nullable=False),
    Column("url", Text),
    Column("domain", String(200)),
    Column("summary", Text),
    Column("body", Text),                                # plain text, capped
    Column("sentiment", Float),                          # -1..1 (World News API only)
    Column("tickers", JSON),                             # tickers the provider tagged (Benzinga)
    Column("authors", JSON),
    UniqueConstraint("provider", "ext_id"),
)

# Which stock an article was found for (by a sweep or a search).
news_links = Table(
    "news_links", metadata,
    Column("article_id", Integer, ForeignKey("news_articles.article_id", ondelete="CASCADE"), primary_key=True),
    Column("exchange", String(10), primary_key=True),
    Column("symbol", String(40), primary_key=True),
)

# One row per news API request (or cache hit). points: World News API quota points it cost.
news_log = Table(
    "news_log", metadata,
    Column("log_id", Integer, primary_key=True),
    Column("at", DateTime, nullable=False, index=True),
    Column("topic_id", Integer, ForeignKey("topics.topic_id", ondelete="CASCADE")),
    Column("drop_id", Integer, ForeignKey("drops.drop_id", ondelete="SET NULL"), index=True),
    Column("worker", String(40)),
    Column("kind", String(10), nullable=False),          # search | sweep
    Column("provider", String(20), nullable=False),
    Column("key", Text, nullable=False),                 # the request, normalised (cache key)
    Column("points", Float, nullable=False, default=0.0),
    Column("points_left", Float),                        # X-API-Quota-Left after the call
    Column("available", Integer),                        # matches the provider reported
    Column("article_ids", JSON),                         # what it returned, for cache hits
    Column("cached", Boolean, nullable=False, default=False),
    Column("ok", Boolean, nullable=False),
    Column("error", Text),
)
