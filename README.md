# research-agent

A stock research agent for NSE/BSE and NASDAQ. An admin starts a research topic and names
stakeholders; the agent emails research drops, answers stakeholders' email questions, and
their questions steer the next drop. The full design is in the "Stock research agent —
design summary" doc.

Principles: **code handles data, models handle judgement** (numbers come from tools, never
from model arithmetic); **nothing runs continuously**; **the admin sets rules once**.

## Status: milestone 5, data agent and scout; runs on a Raspberry Pi

| Piece | State |
|---|---|
| Market store (DuckDB) with versioned, point-in-time rows (`known_on`) | done |
| Stock master keyed on internal IDs; ISIN and symbol history, ISIN changes on splits | done |
| NSE adapter: bhavcopy (UDiFF and legacy), all-index close, Nifty 500 list | done |
| Corporate actions from NSE's daily list (bonus, split, dividend, rights) with announcement dates | done |
| Split/bonus factors from that list; large unexplained gaps inferred as a fallback and flagged | done |
| Trading calendar per exchange (observed from exchange files) | done |
| USD/INR from FRED (DEXINUS) | done |
| Tools: `price_stats`, `event_study`, read-only `sql`, `catalog_search` | done |
| Data checks after loads | done |
| US adapter: Massive daily summary (all US stocks and ETFs per call), splits, dividends | done |
| Alpaca (US daily prices since 2016, splits, dividends, live IEX prices), Massive as backup | built, not run live yet |
| Upstox (NSE live prices, check of our NSE history) | built, not run live yet |
| US identity: composite FIGI keys (survive ticker changes; reused tickers stay separate), CIK | done |
| SEC EDGAR filings with acceptance times; `filings` tool; after-close events roll to next session | done |
| Benchmarks: Nifty 50 (NSE), QQQ / SPY / sector ETFs (US); Nasdaq-100 membership | done |
| Admin dashboard and topic state (SQLite now, Postgres later) | done |
| Research engine: lead plans, workers test in parallel, ledger, critic, verifier, HTML drop | done |
| Email: drops to stakeholders, plan approval, reply router with loop guards (Gmail SMTP + IMAP) | done |
| Scheduler (`ra tick` every 15 min via launchd): data loads, scheduled and event drops, retries, mail, alerts | done |
| Telemetry: a trace line per model and tool call (`data/traces/`), `ra metrics` | done |
| Data requests from workers, scope checks (code, then a small model, then a second opinion) | done |
| Scout (web search, page reading, file probing; no keys, no database) and data agent (feed specs, never code) | done |
| Feeds: staging, validation, versioned promotion, catalog entries, daily runs, up to 3 repairs a day | done |
| Python sandbox, cross-market tools, calibration | later milestones |

## Settings

All keys and settings live in a project file, `.env`, in the repo folder. It is gitignored
and loaded automatically by `ra` (shell variables, if set, take precedence):

```bash
cp .env.example .env     # every key is listed there with a comment
chmod 600 .env           # readable only by you; `ra` warns otherwise
```

The `export ...` lines below show the same keys; put them in `.env` without `export`.
`UV_PROJECT_ENVIRONMENT` is the one exception: uv reads it before `ra` starts, so it stays
in the shell (or prefix commands with it).

## Quick start

```bash
uv sync
uv run ra init
uv run ra -v load nse-equities --start 2024-01-01 --end 2025-12-05
uv run ra -v load nse-indices  --start 2024-01-01 --end 2025-12-05
uv run ra load nifty500
uv run ra load fx
uv run ra check

uv run ra tool price_stats RELIANCE --start 2025-01-01 --end 2025-12-05
uv run ra tool event_study INFY   # results dates, announced after close --events 2025-04-17,2025-07-17,2025-10-16 --after-close
uv run ra sql "SELECT count(*) FROM prices_latest"
uv run ra catalog "stock splits and bonus issues"
```

On macOS, if `uv run ra` fails with `No module named 'research_agent'`, the editable-install
`.pth` file has the hidden flag, which Python 3.12+ skips. In a folder synced to iCloud
(Documents, Desktop) the flag keeps coming back. Keep the environment out of sync instead:

```bash
export UV_PROJECT_ENVIRONMENT=.venv.nosync   # iCloud skips *.nosync; add to ~/.zshrc
uv sync
```

`PYTHONPATH=src uv run --no-sync ra ...` also works as a stopgap.

### US (Nasdaq / NYSE)

Needs two settings (put them in your shell profile, not in the repo):

```bash
export MASSIVE_API_KEY=...                         # free "Stocks Basic" key from massive.com
export SEC_USER_AGENT="research-agent you@example.com"   # SEC requires a contact email
```

```bash
uv run ra load us-reference                        # ticker list incl. delisted (~1-2 min per 5 pages)
uv run ra -v load us-equities --start 2025-06-02 --end 2025-12-05   # one call per day, 5 calls/min
uv run ra load nasdaq100
uv run ra load us-filings                          # Nasdaq-100 members, or --symbols NVDA,AAPL
uv run ra tool price_stats NVDA --exchange US --start 2025-06-02 --end 2025-12-05
uv run ra tool filings NVDA --forms 8-K --items 2.02
uv run ra tool event_study NVDA --from-filings 8-K:2.02 --estimation-window 60
```

The free plan allows 5 calls a minute, so a 6-month US backfill (about 130 days) takes about
27 minutes. Splits and dividends are applied from Massive's lists; unlike NSE there is no gap
inference, because US stocks have no price bands and 50% news moves are real.

**Alpaca** takes over the daily US prices once `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY` are
set (free account; paper-trading keys work). It reaches back to 2016 and allows 200 calls a minute,
so a day takes about 30 calls. Massive still supplies the ticker list (`us-reference`, needed for
the FIGI keys) and loads the prices itself when Alpaca fails or is switched off on Health > APIs.
Days one vendor has filled are not rewritten by the other, and a split or dividend both list is
stored once (`ra load fix-us-dividends` clears dividends stored twice before that rule). `--source alpaca|massive` picks one by hand.

### Live prices and the NSE history check

```bash
uv run ra prices test                              # tries every Upstox and Alpaca feature we use
uv run ra prices live HDFCBANK,ICICIBANK           # Upstox
uv run ra prices live NVDA --exchange US           # Alpaca, IEX trades only
uv run ra prices check HDFCBANK --start 2025-06-02 # our NSE history against Upstox (default: Nifty 500)
```

Upstox needs `UPSTOX_ANALYTICS_TOKEN` (free with an Upstox account, read-only, lasts a year). Its
candles are already adjusted and leave out delisted stocks, so NSE's own files stay the stored
history; `check` lists days where the two disagree, which usually means a missed split or bonus.
Research workers get a `live_price` tool when either key is set; back-dated runs never do.

The database lives at `data/market.duckdb` (override with `--db` or `RA_DB`).
A full year of NSE bhavcopies is about 250 requests; the client waits between requests.

## Admin dashboard

A web page to see every research topic and manage it: create, edit, pause, resume,
close, run a drop now, and delete. Deleting archives the topic first (drops stop, findings
are kept); a permanent delete needs the title retyped.

```bash
uv run ra web        # prints its addresses: http://<WiFi IP>:8765, http://<name>.local:8765; user "admin"
```

By default it listens on every interface, so phones and laptops on the same WiFi can open it
at the machine's WiFi IP. That needs `RA_ADMIN_PASSWORD` in `.env` (12+ characters; it won't
start without one), and ten wrong passwords lock that address out for 15 minutes. It is plain
http, so keep it to your home network and don't forward the port on your router. For this
machine only, set `RA_WEB_HOST=127.0.0.1` (or `--host 127.0.0.1`); `RA_WEB_PORT` changes the
port. Usually you don't start it by hand: `ra service install` keeps it running.

Topic state (topics, stakeholders, drops, findings ledger, evidence, backlog, settings, audit
log) lives in its own database, `data/state.sqlite` (override with `--state-db` or
`RA_STATE_DB`; a SQLAlchemy URL such as `postgresql+psycopg://...` also works). It is kept
apart from the market store. Stocks are stored as `(exchange, security_id)` resolved from
`market.duckdb` when it exists; the symbol is a display label.

Per-topic rules set in the form: when drops are sent (readiness rules, below), the fallback
round's cadence, day and time (IST), event triggers, scope
width, approved sources, monthly budget, token budget and workers per drop, plan approval
for the first N drops, approval timeout, time limit, and auto-close. Settings holds global
limits (daily spend cap, turns, tool calls, time limits) and the defaults for new topics.

Contract for the research engine and scheduler: call `Store.can_run(topic_id)` before every
drop step and model call, and stop when it returns False (paused, closed or deleted). Pausing,
closing or deleting a topic cancels its queued drops.

## Send when ready

Research runs in **rounds**; a drop is sent only when the research is ready. Each drop row in
the dashboard is a round: `done` was emailed, `held` was kept back (its findings stay in the
ledger and the next sent drop covers them).

What wakes a topic (each starts a round, within `max_drops_per_day` and the topic's
`weekly_round_budget_usd` over 7 days):
- **A new topic**: its first round starts at the next tick.
- **Data ready**: a hypothesis blocked on a data request is parked; when the data agent
  delivers, the next round re-tests it.
- **The agent's own timers**: after each round the lead may call `schedule_wakeup` with a rule,
  not a date: `results` (N trading sessions after a stock's next results), `sessions` (N more
  sessions of data) or `time` (a fixed IST time). Code checks the limits (`max_wakeups` at once,
  1 hour to 30 days ahead) and resolves the rule on every tick: results dates from US 8-K item
  2.02 filings or any feed with a results / board-meeting date column (on NSE, code asks the
  data agent for a results calendar if none exists); sessions are counted in the loaded price
  data, so holidays are skipped. If a results date moves, the wake-up moves.
- **Events** (unusual moves, 8-Ks) and **new stakeholder questions**.
- **The fallback round** on the topic's cadence, skipped when another round ran lately.
  `manual` topics only run when the admin presses Run drop now.

After each round code decides (`engine/readiness.py`): send if a claim moved
`confidence_move_pts` since the last sent drop or crossed 70% / 30%, a new claim starts at 70%+
or 30%-, or a stakeholder question was covered; never within `min_days_between_drops` of the
last drop (a wake-up is booked for when the gap ends); a short "nothing changed yet" drop after
`max_silent_days`; the first drop once every hypothesis is tested, or after
`first_drop_max_days`. Untraced numbers, an unanswered major critic objection or an open claim
stated as fact hold a drop back too, unless the admin asked or a limit forces it. Run drop now always sends.

## Research drops

```bash
ant auth login                       # or: export ANTHROPIC_API_KEY=...
uv run ra drop run --topic 1         # runs the topic's pending drop (requests one if none)
uv run ra drop run-pending           # every pending drop of every active topic (for cron)
```

The rendered drop goes to `data/drops/topic<T>-drop<D>.html` and onto the drop's page in the
dashboard. A drop runs the design doc's six steps:

1. **Context** (code): brief, ledger, open backlog, and each stock's move since the last drop
   (first drop: last 90 days) from `price_stats`.
2. **Plan** (lead, `claude-opus-5-5`): 3-6 testable hypotheses with a test and a disproof each,
   at least 20% the agent's own angles or tests against the current view. A small model reviews
   it, code checks it, and the lead revises once if either finds problems.
3. **Test** (workers, `claude-haiku-5-5`, in parallel): each runs the database tools and submits
   one structured finding. Every tool output is saved as evidence (`E12`); identical calls run
   once per drop.
4. **Update confidence** (code): the worker picks a strength bucket; code maps it to a likelihood
   ratio, downgrades "strong" without n >= 30 and an out-of-sample check, counts each origin
   once, and caps the move at ±1.5 log-odds per drop.
5. **Critic** (small model) argues against the biggest moves; **verifier** (code) checks every
   number in the write-up against the tool outputs. The lead gets one chance to fix untraced
   numbers; any left are marked ⚠.
6. **Compose** (lead, JSON) and a template renders HTML. The drop is an article that answers the
   topic's question: the answer first, a small table of key figures, then a few linked sections.
   The writer gets every claim of the topic, not only this round's, marked by code as proven (70%+),
   disproved (30%-) or open; a claim that rests on web pages alone stays open. Open claims may
   only appear as open questions or risks: each paragraph says what it relies on, and code sends
   the draft back once, then holds the drop, if an "established" paragraph leans on an open claim
   or cites no database result or filing. If the question asks for bull, base and bear cases, their
   odds ("3 in 10") are a separate field labelled as judgement; percentages in the text still have
   to trace to evidence. The confidence table and numbered sources come after the article. Admin
   notes at the bottom list the critic's objections, weak spots, quality gates, plan, cost and
   tokens (they are stripped from stakeholder emails).

Hard limits are enforced in code before every model call: topic still active (`can_run`),
drop tokens, drop time, topic monthly budget, global daily budget, and per worker turns, tool
calls, tokens and time (wrap-up prompt at 80%). Loop detection stops a worker after the same
call 3 times, 4 calls with no new evidence, or 3 errors in a row; its partial finding is kept.
A pause or close mid-drop cancels the drop; a budget stop fails it. Findings already written
stay in the ledger either way. 
### Web access

Workers also get two web tools, for what the database can't hold (events, policy, products,
management statements):

- **`web_search`** runs the model provider's own search (OpenAI, Anthropic or Gemini;
  `RA_SEARCH_MODEL`, default the worker model) and returns a short answer with its source links.
- **`fetch_page`** reads a page or PDF: exchange and regulator sites, a few known wires, sites you
  add on Settings, and any URL a search or an earlier page returned this round. Nothing else.

Code, not the prompt, enforces the rules:

- **Unverified until confirmed.** Search answers and ordinary pages are stored as `web` evidence. A
  finding that rests on them counts as weak at most and never helps settle a claim, and a number
  found only there fails the verifier. A document opened on an official site (SEC, NSE, BSE, SEBI,
  RBI and similar) is stored as `filing` evidence and can confirm a claim. Cited pages are listed
  with links at the end of the drop, marked "(unverified)" where they are.
- **Limits.** Searches per round (topic setting, default 8 shared by all workers, 4 per worker; 0
  turns web access off), pages per round (20) and search fees per day ($1) on Settings. Fees, about
  $10 per 1,000 searches, also count in the drop's cost and so in every other budget. "Web search"
  and "Web pages" have their own switch and quota on Health > APIs, and each search shows in Telemetry.
- **Cache.** The same search or page within 24 hours is free (PDFs from official sites: 30 days).
- **Block list.** Economic Times and Mint always (their terms), plus your own on Settings. Redirects
  are checked hop by hop, and only public addresses are opened.
- **Repeat finds.** When three rounds of a topic within 30 days used the same site, the scheduler
  opens a data request so the data agent can turn it into a feed (at most one per topic a week;
  paid or scraped sources still need your approval).

Try it by hand: `uv run ra lookup "question"` or `uv run ra lookup https://... --find "words"`.

### News

Workers get **`news_search`**: dated articles for a stock (`symbol` + `exchange`; the company name
is looked up) or a theme (`query`), from two APIs:

- **World News API** (`WORLD_NEWS_API_KEY`, Reporter plan, 500 points a day: 1 a search + 0.01 an
  article). Indian business press (ET, Mint, Business Standard, BusinessLine, FE) and world news,
  with full text and sentiment. Stocks are matched by company name in the headline, with the
  source country set to India or the US; themes search headline and text.
- **Benzinga via Alpaca** (`ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`, free plan). Benzinga's
  full ticker-tagged US feed with article text, for every US stock; counted under Alpaca on
  Health > APIs and paced with its price calls. Without Alpaca keys, `BENZINGA_API_KEY` is used
  (the current one is a sandbox: Dow 30 only). Alpaca doesn't allow redistributing its data, so
  drops describe news in their own words and link to it.

**World News API's terms forbid storing or caching** its data without their written permission
(and require deleting it when you stop using the API). So by default its articles are used live,
for the answer they were fetched for, and never saved: no cache, no sweep, and when a round ends
their titles, summaries and sentiment are removed from its evidence (links, dates and sources
stay). Settings has a switch, "Keep World News API articles", for if they ever agree in writing.
`uv run ra news purge-worldnews` deletes World News articles saved before this rule.

Rules in code: news is stored as `web` evidence (unverified, its numbers can't be used in a drop,
cited articles are listed at the end); every article is saved in `news_articles` with
`published_at` and `first_seen_at`, so a repeat search within 12 hours (30 days for a past window)
and a back-dated run cost nothing; searches per round are a topic setting (default 10, 0 = off);
World News API points per UTC day are capped on Settings (480 for this app, 120 of them for the
sweep) and nothing runs once the API itself reports fewer than 15 points left, so there's no overage.

The scheduler's **news sweep** saves news for every active topic's stocks once a day (the first
sweep goes back 30 days). Both APIs have their own switch on Health > APIs, and each request shows
in Telemetry. By hand: `uv run ra news search NSE:HDFCBANK`, `uv run ra news search "RBI repo rate"`,
`uv run ra news sweep`, `uv run ra news status`.

### Models and providers

The engine talks to one provider-neutral interface (`engine/providers/`), with adapters for
Anthropic, OpenAI and Google Gemini. Pick a model per role with `provider:model` specs:

```bash
export RA_LEAD_MODEL=anthropic:claude-opus-5-5      # plan + compose (default)
export RA_WORKER_MODEL=anthropic:claude-haiku-5-5   # workers, and reviewer/critic unless set (default)
export RA_REVIEWER_MODEL=google:gemini-3-flash-preview   # optional
export RA_CRITIC_MODEL=openai:gpt-5.1                    # optional
```

| Provider | Install | Credentials |
|---|---|---|
| `anthropic` | included | `ant auth login`, or `ANTHROPIC_API_KEY` |
| `openai` | `uv sync --extra openai` | `OPENAI_API_KEY` (`OPENAI_BASE_URL` for compatible endpoints) |
| `google` | `uv sync --extra google` | `GEMINI_API_KEY`, or Vertex AI env vars |

Each adapter maps the same features: tools, JSON-schema structured output, effort (Anthropic
effort, OpenAI `reasoning_effort` on reasoning models, Gemini 3 thinking level), refusals,
and token usage including cache reads. Each provider's own assistant turns are replayed
unchanged, so Anthropic thinking blocks and Gemini thought signatures survive tool loops.
Claude Opus/Sonnet 5.5 lead calls use Anthropic's server-side refusal fallback.

Budgets need prices. Anthropic's are built in; add others (USD per million tokens: input,
output, cached input) with `RA_MODEL_PRICES='{"gpt-5.1": [1.25, 10, 0.125]}'`. Unknown models
are costed at a deliberately high $10 / $50, so budgets stop early rather than late.

## Scheduler and monitoring

Nothing runs continuously except the dashboard. `ra tick` does whatever is due and exits.
One command installs the background jobs, the same way on a Mac and on Linux (a Raspberry Pi):

```bash
ra service install           # `ra tick` every 15 min, `ra maintain` hourly, the dashboard always on
ra service install --no-web  # scheduler only; --every 30 to tick less often
ra service status
ra service show              # print the job files without installing
ra service uninstall
tail -f data/logs/tick.log data/logs/web.log
```

It picks the platform's own service manager: LaunchAgents (launchd) on macOS, systemd user
units (a timer for the tick, an auto-restarting service for the dashboard) on Linux, and on
anything else it prints the cron lines to add. Run it from the project folder: the jobs start
there, read `.env` and `data/` from there, and use the same Python with `PYTHONPATH=src`, so the
venv's name (.venv, or .venv.nosync on an iCloud Mac) doesn't matter. No secrets go in the job
files. (`ra scheduler ...` still works as an alias.)

On macOS, if `data/logs/tick.log` shows "Operation not permitted", macOS is blocking background
access to ~/Documents: allow the Python binary in System Settings > Privacy & Security > Full
Disk Access, or keep the project outside Documents. The first time the dashboard starts, macOS
may ask whether Python may accept incoming connections: allow it.

### Health page (dashboard > Health)

- **Pipeline** (`/health`): when the scheduler last ran and each step's result, and for every
  topic what is holding it up (plan waiting for approval, a failed drop and whether it will be
  retried, budget used up, a switched-off or failing service, data requests waiting for you),
  with the newest drop's steps. Each topic page shows the same "what's holding this topic up"
  box, and each drop page its steps.
- **APIs** (`/health/apis`): every outside service (model providers, NSE, Massive, EDGAR, FRED,
  Nasdaq, data-agent feeds, web pages, email) with requests today and this month, errors, the
  last success and latency. Every HTTP request is counted, retries and pages included. Switch a
  service off to stop new calls within 15 seconds: drops that need a switched-off model provider
  wait in the queue (and aren't retried as failures), loads and feeds skip it, and research
  records missing data as a gap. Set a daily or monthly quota, optionally pausing the service
  when it's reached. "Today" is the UTC day. A service that fails 3 times in a row emails the
  admin once a day.
- **Graph** (`/health/graph`): the knowledge graph's size, a look-up box, the weekly pruning report,
  possible duplicates to merge or keep apart, research links and recent changes.
- Each API row also shows its **plan** (name, monthly cost, limits, when it resets, billing link;
  pre-filled where we know it, editable) and **what happens when a limit is reached**: keep
  calling (count only), stop, or, for model providers, switch to a fallback `provider:model`.
  Limits include the provider's own: a model provider's rate-limit or quota error, or HTTP 402
  from a paid API, marks it limited for a while (2 minutes for rate limits, 1 hour for quota).
- **Telemetry** (`/health/telemetry`): every request and response (`api_calls`, kept 30 days,
  RA_API_CALLS_KEEP_DAYS): time, endpoint without its query, status, latency, size, model, tokens,
  cost, fallbacks, and the start of any error response; requests per hour, error rate and
  p50/p95 latency per service.
- **Logs** (`/health/logs`): `data/logs/*.log` (RA_LOG_DIR) and the model/tool traces, filtered
  by text, level, topic, drop or service, with keys and passwords masked; tick lines now carry a
  time and a source.

### Housekeeping (`ra maintain`)

The hourly `maintain` job keeps an unattended machine healthy:

- **Backups.** Once a day, after `RA_BACKUP_HOUR` (default 3, local time), both databases are
  copied to `data/backups/YYYY-MM-DD/` (or `RA_BACKUP_DIR`, e.g. a USB drive). It waits for a
  running tick, so nothing is copied mid-write, and opens each copy to check it. The newest
  `RA_BACKUP_KEEP` (default 7) are kept. `ra maintain --backup-now` takes one at once. To restore,
  stop the jobs (`ra service uninstall`), copy the two files back into `data/`, and install again.
- **Logs** in `data/logs/` are rotated past 5 MB (three old copies kept); traces older than
  `RA_TRACE_KEEP_DAYS` (default 180) are deleted.
- **Health.** If the disk has under 2 GB free, or no tick has run for over an hour, the admin gets
  one email a day about it. To stop the scheduler on purpose for a long job (a big backfill) without an
  alert, put the reason in `data/scheduler.paused` and delete the file afterwards; after 24 hours
  the alert comes back anyway.

### Moving to a Raspberry Pi

Test on the Mac first, then move. Needs a 64-bit OS (Raspberry Pi OS 64-bit or Ubuntu arm64;
DuckDB has no 32-bit ARM build), a Pi 4 or 5 with 4 GB+, and ideally an SSD rather than the SD
card, since the databases are written daily (if it boots from SD, point `RA_BACKUP_DIR` at a USB
drive).

From the Mac, in the project folder, one script does the move. It needs `ssh` to the Pi without
a password (`ssh-copy-id pi@raspberrypi.local` once):

```bash
scripts/move-to-pi.sh pi@raspberrypi.local
```

It copies the code (so the Pi needs no GitHub access), installs uv, Python and the packages on
the Pi, writes the Pi's `.env` from this folder's `.env` or, if there is none, from the keys in
your `~/.zshrc`, stops the Mac's jobs (two schedulers would send every email twice), copies
`data/`, and starts the jobs on the Pi. It refuses to overwrite data the Pi already has unless you
pass `--force`.

Later updates: `scripts/move-to-pi.sh pi@raspberrypi.local --code-only` copies the new code,
syncs packages and restarts the jobs. On a Pi that can reach the private repo itself (GitHub
deploy key or `gh auth login`), running `bash scripts/pi-setup.sh` there does the same with a
`git pull`. `pi-setup.sh` also works on its own for a fresh Pi: it checks the OS is 64-bit, the
memory, the disk and the clock, installs what is missing, and is safe to run again.

The dashboard is then at `http://<pi's WiFi IP>:8765` or `http://raspberrypi.local:8765`.
`journalctl` isn't used: the logs are `data/logs/tick.log`, `maintain.log` and `web.log`.

Each tick, in order (a lock file stops two ticks overlapping; a failing step is logged and the
rest still run):

1. **Data loads.** After 19:00 IST on weekdays, missing NSE days (bhavcopy, corporate actions,
   indices). After 20:20 New York (18:30 when only Massive is set up), missing US
   days and filings for topic stocks, if `ALPACA_API_KEY_ID` or `MASSIVE_API_KEY` is set. Tried at most every 2 hours; the first full load is still manual.
2. **Event triggers** (topics with event triggers on). An unusual move: the latest day's return
   over the benchmark is beyond 3x its 60-day standard deviation and at least 3%. A new 8-K for
   a US stock. Each event is recorded once; triggers within the topic's merge window
   (`event_merge_hours`) become one drop, and the drop's context lists them as citable evidence.
3. **Wake-ups and the fallback round** (see Send when ready). Rounds stay within
   `max_drops_per_day` (IST days; retries don't count) and the weekly round budget.
4. **Retries.** A drop that failed on a model or network error is retried after 30 min, then
   60 min, then left for you. Budget stops and pauses are never retried.
5. **Mail.** `ra mail poll`, if mail is set up.
6. **Plan timeouts.** Plans without an answer after `approval_timeout_hours` go ahead.
7. **Runs** pending and approved drops and emails them (or the plan, for approval).
8. **Budget alerts** to the admin, once each: a topic at 50/80/100% of its monthly budget, all
   topics at those shares of the global daily limit, and a spend spike (over $1 in an hour and
   over 3x the past week's hourly average). Thresholds are in the dashboard's settings.

Everything the scheduler does is in the dashboard's activity log.

`ra metrics [--days 30] [--json]` reports spend, drops by status, cost per finished drop and per
finding that moved, numbers the verifier couldn't trace, failed quality gates, peak tokens
against each topic's drop budget, and per role and model: calls, errors, cost, latency and prompt
cache hits; per tool: calls, errors, cache hits, latency. Traces are JSON lines in
`data/traces/YYYY-MM-DD.jsonl` (`RA_TRACE_DIR` to move, `RA_NO_TRACE=1` to switch off), tagged
with topic, drop, worker and role, and never contain prompts or keys.

## Topics about any investment or event

A topic can be about any investment (rare earth metals, gilts, a fund) or an event that could move investments (a
war, sanctions, a tariff). The research always leads back to what it means for investments. Tick **Any investment or event** on the
topic form (new topics have it on; topics made before it existed keep working as stock topics until you
turn it on). Markets and stocks are then optional, and no code is needed per subject:

1. **Data map** (`engine/datamap.py`). On the first round, and when the question changes, the lead lists
   the data the question needs. Code checks every table and listing it names, and asks the data agent for the
   rest (at most 5 requests). The topic page shows each piece: have it, stand-in, looking, needs your OK, missing.
2. **Finding it.** The data agent goes down one list: a free source of the exact data in any format, then a
   paid or keyed one (you are asked first), then a labelled stand-in, else it says what it ruled out. Each
   arrival wakes the topic.
3. **Judging it.** `series_stats` compares any dated series from any table or listing. A finding that rests on a
   stand-in counts as moderate at most, and the drop calls it a stand-in. Government and international bodies
   of any country count as official sources for these topics.

Feeds can now also read Excel sheets, tables on web pages (`html_table`, with `unpivot` for one column per
year) and reports (`document`: PDF or page text). For a report, a model (`RA_EXTRACT_MODEL`, default the worker
model) copies the figures out, and code keeps a figure only if its quote is in the document and the figure is in
the quote; the quote stays in the table. It is read again only when the document changes. Web tables and
reports from anyone but a public body need your approval. Limits: no old `.xls`, no scanned PDFs, no pages that
need a login or build their tables with JavaScript.

Information in words that no news source or feed carries (contracts, plans, rules, events) comes from web pages
too (`pages`). A spec names up to 12 pages, on one or more sites, and can follow links from a list of announcements.
A model writes one row per fact (who, what, when, the exact quote, the address), and code keeps it only if the quote
is on the page and the fact's figures are in the quote. Only new or changed pages are read again. What a website
says counts as unverified web evidence, unless it is a public body's. Pages from anyone else wait for your
approval, and the request lists them. Blocked sites (Settings) and a site's `robots.txt` are respected.

An emailed question on such a topic may open one data request; the answer follows once the data is in.

## Data agent and scout

When a worker can't find data, it calls `request_data` with what it needs and one line on how it
links to the topic's stocks. Code rejects requests that cite no hypothesis of the plan or name
none of the stocks; a small model then judges in scope, adjacent or out of scope, and a second
model looks again when the first is unsure. Only a disagreement reaches you (Data page).

On the next tick the **data agent** works on up to two requests. It searches the catalog first,
asks the **scout** where the data lives, writes a feed spec and tests it against the real source
until it validates, then:

- free official sources, free APIs and RSS: the feed goes live and you get an email (act and report);
- paid sources, scraping, or anything needing a key: you get an email asking for approval, with
  what research asked for and why, the source, its price and licence as the scout found them, and
  what you'd do (sign up, add `NAME_API_KEY=...` to `.env`). Reply OK or NO, or use the Data page
  (`RA_WEB_URL` sets the link if the dashboard isn't on this machine's WiFi address). Nothing is
  bought or signed up for automatically; an approved feed waits until its key is in `.env`;
- adjacent data: a one-off fetch into `scratch_<name>`, labelled unvalidated in the catalog and in
  the next drop's "Data notes"; a daily feed for it needs your approval.

If research finds a delivered dataset falls short (missing stocks or dates, gaps, a wrong field,
stale data), a worker calls `dispute_data` with the problem and the query result that shows it.
The request reopens and the data agent gets every round of feedback: it fixes the feed, explains
why the data is right (or the best available), or concedes. After `data_feedback_rounds` rounds
(default 2, on the Settings page) a judge model (`RA_JUDGE_MODEL`, default the worker model)
reads the request, every round and a code-built summary of what was delivered, and decides:
accept the data (research uses it and states the limitation the judge names) or end the request
as not feasible. If the judge is unsure, you decide: it's in the data updates email and on the
Data page (Accept data as is / End). After a decision, further disputes are answered with it and
nothing reopens. Every round is kept in `data_feedback` and shown on the Data page.

A feed spec is data, not code: a URL template (`{d:%d%m%Y}` for daily files, `{symbol}` per stock),
the file format (CSV, zipped CSV, JSON), which columns to keep with their types, the row key, and
how rows map to our stocks. A generic loader runs it, stages rows in `stg_<name>`, validates
(rows present, few rejects, unique keys, parseable values, most rows matched to known stocks),
then appends new or changed rows to `ds_<name>` with `known_on`, so nothing is overwritten
(`ds_<name>_latest` has the newest version of each row) and adds a catalog entry the research
tools find. The scheduler runs active feeds daily; a feed that breaks gets at most 3 repair
attempts a day by the data agent, and you hear about it if they fail.

Safety: the scout has no keys and no database access, and only its structured findings reach the
data agent, which never reads raw web pages. A spec may only use hosts the scout reported, with
the source kind it reported. Every fetch, including redirects, must resolve to a public address,
so nothing can reach your home network. Keys for paid feeds live in `.env` under the name the
spec gives (`api_key_env`); they're added at fetch time and never shown to a model. Each data-agent
job is capped at $1.50 on top of the daily limit.

```bash
ra data requests                  # what research asked for, and what happened
ra data feeds
ra data request --topic 1 "NSE board meeting dates" --link "results days for all the topic's stocks"
ra data process                   # judge and work on open requests now (the tick does this too)
ra data scout "where can I download NSE board meeting dates?"
ra data run-feed nse_board_meetings
ra data approve nse_board_meetings   # or the Data page in the dashboard
```

Models: `RA_DATA_MODEL` (default: the lead model), `RA_SCOUT_MODEL` and `RA_SCOPE_MODEL` (default:
the worker model). The scout's web search uses the vendor's own search tool, so the scout model
must be `openai:` (Responses API) or `anthropic:`; it can still read pages and probe files
without search on other models.

## Knowledge graph

One map, shared by all topics, of what drives what: themes, drivers, indicators, companies, sources,
industries, places and policies, joined by typed links (`drives`, `measures`, `exposed_to`,
`supplier_of`, `competitor_of`, `evidenced_by`, `part_of`). It lives in ordinary tables (`kg_*` in the
state database); `src/research_agent/graph/` is the only code that writes them.

- **Backbone** (`graph/seed.py`, no model): NSE, BSE and US listed companies, one node per issuer;
  NSE's sector tree, with US companies placed by SIC code (300 a day from SEC EDGAR); sector indices,
  macro indicators, their drivers, regulators and programmes. Refreshed weekly, never pruned.
- **Research proposes meaning.** The planner sees the part of the graph within two links of the
  topic's stocks, and declares which links each hypothesis tests. Workers can look things up
  (`graph_lookup`) and suggest links (`propose_link`). Unknown companies are refused, and near-identical
  names are read as the idea that already exists. The graph is a map, never citable evidence.
- **The data agent keeps facts**: which dataset holds an indicator (`link_series`), and relationships
  a source states (`add_relation`). One SEC filing makes a relationship tested, a second source
  confirms it, and a web page alone leaves it proposed.
- **Code decides status** from the findings ledger. *Tested*: evidence that counted exists for a claim
  that tests the link. *Confirmed*: 85% or more, the claim is settled, and one supporting result was a
  strong pattern test (30+ cases, out of sample, as the worker reported it). 15% or less archives the
  link. A claim narrower than its link (one contract, one week) counts only if it holds: the plan says so
  and the plan reviewer can overrule it. An archived link can be tested again, and the planner sees why it
  was archived, but it returns only when a result not counted before supports it and lifts it above 30%.
  There is no backtest engine yet, so these links carry `basis = ledger`.
- **Code suggests drivers for the topics' stocks**, always as proposed links; a round plans at most one of them.
  - *From prices* (`graph/screen.py`, weekly): regresses the stock's daily return on the market and each daily
    FRED series (`driver_series`: yields, oil, gas, dollar, VIX, bitcoin). A driver passes at 1% shared over all
    series tried, and only if both halves of the history agree. No model is involved.
  - *From filings* (`graph/pool.py`, US stocks, after each new report): a keyword pool. A term must be in two of the
    company's 10-K/10-Q/20-F reports and at least 4 times as frequent there as in annual reports from every sector;
    then a model decides whether it names an outside driver and quotes the filing, and code checks the quote.
    The filings are read three times: a term needs two of the readings, and a link needs all three to agree on the
    driver and its direction. Up to 3 links per run and 5 untested suggestions per stock. `graph_pool_stocks` on
    Settings can limit the stocks it reads (`all`, the default, is every US stock of an active topic). Rejected terms are kept with the filter that stopped them.
- **Health > Graph** draws a map around one stock or driver: colour is direction, thickness is confidence, dashed
  lines are untested. Selecting a line shows the claims that test it and its history. It also lists the keyword pool.
- **Pruning** (weekly): confidence halves its distance to 50% every 90 days, which can take a link
  back to tested; links untested after 75 days are archived, not deleted; duplicates with the same
  words are merged. Limits (8 new links per round, 60 untested per topic, 75 days) are on Settings.

`ra graph seed | classify --limit N | prune | show US:IREN` runs the same steps by hand. `ra graph archived`
lists archived links, and `ra graph restore LINK --why "..."` puts one back that was judged on narrower claims.
`ra load drivers` loads the FRED series; `ra graph screen | pool | terms US:IREN` runs either finder for one stock now, or
lists its keyword pool.

## Email

The agent uses its own mailbox over SMTP + IMAP (a dedicated Gmail account with an app
password works; no domain or public URL needed). Set in `.env` (see Settings):

```bash
export RA_MAIL_ADDRESS=name.research@gmail.com
export RA_MAIL_PASSWORD='app password'          # Google Account > Security > App passwords
export RA_ADMIN_EMAIL=you@example.com           # plan approvals and admin copies
# optional: RA_MAIL_NAME, RA_SMTP_HOST/PORT, RA_IMAP_HOST/PORT (other providers)
# RA_MAIL_SHARED=1   another program reads this inbox too (see below)
```

```bash
uv run ra mail test          # sends a test email to the admin, checks the inbox
uv run ra drop run --topic 1 # a finished drop is emailed; a plan needing approval goes to the admin
uv run ra mail poll          # read replies: approvals, stakeholder questions, unsubscribes
uv run ra drop run-pending   # runs approved drops; plans with no reply proceed after the timeout
```

- **Drops**: one email per stakeholder (nobody sees another's address), admin notes stripped,
  a catch-up block for anyone who joined after earlier drops; the admin gets a copy with notes.
- **Plan approval**: for the topic's first N drops (`plan_approval_drops`) the drop stops after
  planning and emails the admin. Reply OK, NO, or comments (applied by the lead before the
  workers start), or use the buttons on the drop's dashboard page. No answer within
  `approval_timeout_hours`: it goes ahead.
- **Replies**: matched to a session by In-Reply-To/References, then the `+s<token>` reply-to
  address. Quoted history is stripped. A small model (`RA_ROUTER_MODEL`, default the worker
  model) sorts each one: within the brief, or out of scope (polite reply, listed in the backlog as
  rejected for the admin). A question within the brief is looked up right away (`mail/answerer.py`, model `RA_ANSWER_MODEL`, default the lead model) with
  the research tools: prices, SQL, filings, news and web, at most $0.50 a try. The reply gives the
  answer, or what was found and what is still open. An open question stays on the backlog for the
  research rounds and is looked up again after each one, up to 4 tries; the answer is emailed in the
  same thread whether or not a drop goes out, and the last try always gets an email.
  "unsubscribe" / "subscribe" are handled in code. Answers go only to the person who asked.
- **Conversation memory** (`mail/memory.py`), one per stakeholder per topic, never shared between them.
  Short-term: the last 6 messages from both sides word for word and the drop they are replying to, so
  "and the second one?" is understood; the router rewrites each follow-up as a question that stands on
  its own. Long-term: everything they asked, what they were told and what is still open (kept by code,
  table `email_questions`), plus interests they stated. Each question keeps the conversation as it stood
  when it was asked, and retries use that copy.
- **Loop guards**: auto-replies, out-of-office, lists, bounces, no-reply senders, our own mail
  and unregistered senders are ignored; at most 5 answers per sender per hour and 20 per thread
  per day; duplicate Message-IDs are skipped; outgoing mail carries `Auto-Submitted`. Raw mail
  is kept in the state DB for audit; prompts get only the new text of a person's own mails and what we
  wrote to them.
- **Subjects**: everything only the admin gets starts with `[ADMIN_ONLY]`, and what waits for the
  admin's answer (plan and data-source approvals) also has `[REPLY NEEDED]`. Per drop the admin
  gets at most: the plan (first `plan_approval_drops` drops), a receipt for the reply, and the
  report with admin notes. Stakeholders get the report without tags or notes.
- **Shared inbox** (`RA_MAIL_SHARED=1`): when another program reads the same mailbox, the agent
  takes only unread mail sent to its plus addresses (`name+tag@...`, the Reply-To of everything
  it sends) and leaves every other message unread for the other program. Mail sent to the bare
  address is then not read; a reply that drops the plus tag is missed. The other program must
  likewise leave `+tag` mail alone, or it will take the agent's replies.

## Layout

```
src/research_agent/
  db.py               schema, read-write (loaders) and read-only (research) connections
  catalog.py          dataset descriptions and synonyms for catalog_search
  adapters/nse.py     NSE archive fetch + parse into the shared format
  adapters/fred.py    USD/INR
  market/loader.py    market-independent loading: validation, master, versioning, adjustments
  market/ingest.py    load jobs (what the scheduler will run)
  market/checks.py    post-load data checks
  tools/              research tools; each returns a JSON-ready dict
  state/              topic state: schema, admin rules (config.py), store (the only writer)
  web/                admin dashboard (FastAPI, server-rendered templates)
  graph/              knowledge graph: vocabulary, store, seeding, agent tools, pruning
  health/             outside-service counters and switches (apis.py), pipeline blockers, log viewer
  mail/               email: transport (SMTP/IMAP), building and parsing mail, reply router, gateway
  webaccess/          web_search and fetch_page for the workers: site lists, budgets, cache, repeat finds
  engine/             research drops: budgets, LLM wrapper, toolbox, workers, ledger, verifier, render
  scheduler.py        `ra tick`; service.py installs the jobs; maintain.py backups and health
  cli.py              `ra` command
scripts/pi-setup.sh   set up or update a Raspberry Pi (run on the Pi)
scripts/move-to-pi.sh move from the Mac to a Pi, or push new code to it (run on the Mac)
tests/                synthetic market with known answers (split, ISIN change, planted events)
```

## Data rules

- Only loading code writes. Research uses `db.connect_readonly()`: no writes, no file or
  network access from SQL.
- Every fact row has `known_on`. Loads never overwrite; a correction is a new row. Tools take
  `as_of`, so backtests see only what was known then. First versions of backfilled rows get
  the source's normal publish time (bhavcopy: 19:30 IST on the trade date; FRED: 7 days later).
- Tickers are never keys. `security_ids` keeps ISINs and symbols with first/last seen dates.
- Prices are stored raw in their own currency. Adjusted prices are computed from
  `price_adjustments` at query time. Returns exclude dividends for now (dividends are stored
  in `corporate_actions`). Rights issues are recorded but not adjusted.
- NSE does not restate previous close on an ex-date, so split and bonus factors come from the
  exchange's corporate-action list (Bc file in the daily PR archive). A gap of more than ~22%
  that matches a common ratio within 4% is inferred as `gap_inferred` when the list has
  nothing; `ra check` lists these for review and flags any 40%+ move still unexplained.
- SQL tool output is capped at 50 rows / ~2,000 tokens, to push summarising into SQL.

## Tests

```bash
uv run pytest -q
```

Tests build a synthetic market (beta-1.2 stock with a 1:2 split and ISIN change, an illiquid
stock, holidays, planted +5% event returns) and check loader and tool output against it.
