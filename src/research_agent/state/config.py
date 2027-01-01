"""Admin rules per topic and global settings, with defaults from the design doc."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CADENCES = ("daily", "weekly", "fortnightly", "monthly", "manual")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# Data sources the admin can approve per topic. Keys match load jobs / adapters where they exist.
SOURCES = {
    "nse_bhavcopy": "NSE bhavcopy and indices (free, official)",
    "nse_corporate_actions": "NSE corporate actions (free, official)",
    "upstox": "Upstox live NSE prices (free token)",
    "alpaca": "Alpaca US prices, splits, dividends (free key)",
    "massive": "Massive US ticker list and backup prices (API key)",
    "edgar": "SEC EDGAR filings (free, official)",
    "fred": "FRED macro and USD/INR (free, official)",
    "news_rss": "News feeds: summary and link only (free)",
    "scraping": "Web scraping (needs approval per source)",
}


class TopicConfig(BaseModel):
    """Rules the admin sets once at topic creation (design doc: governance)."""

    # Fallback schedule: a research round on this cadence if nothing else woke the topic lately.
    # Drops are sent when the research is ready (readiness rules below), not on this slot.
    cadence: Literal[CADENCES] = "weekly"  # type: ignore[valid-type]
    drop_weekday: Literal[WEEKDAYS] = "Mon"  # type: ignore[valid-type]
    drop_time_ist: str = Field("08:00", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    event_triggers: bool = True           # results, filings, unusual moves
    event_merge_hours: int = Field(2, ge=0, le=48)
    max_drops_per_day: int = Field(2, ge=1, le=10)  # research rounds per IST day (admin runs exempt)
    # Send when ready (readiness check after each round; code, not a model)
    confidence_move_pts: int = Field(15, ge=1, le=50)    # a claim moved this many points since the last drop
    min_days_between_drops: float = Field(2, ge=0, le=30)
    max_silent_days: int = Field(14, ge=1, le=90)       # then a short "nothing changed yet" drop goes out
    first_drop_max_days: int = Field(3, ge=0, le=30)    # first drop goes out by then even if research waits
    weekly_round_budget_usd: float = Field(15.0, ge=0)  # spend cap on rounds per 7 days (0: no cap)
    max_wakeups: int = Field(3, ge=0, le=10)            # timers the agent may have booked at once
    web_searches_per_round: int = Field(8, ge=0, le=30)  # shared by the round's workers (0: no web access)
    news_searches_per_round: int = Field(20, ge=0, le=40)  # news_search calls per round (0: no news tool)
    scope_width: Literal["narrow", "standard", "wide"] = "standard"
    # Any subject, not only stocks: the agent works out which data the question needs (engine/datamap.py),
    # and stocks and markets are optional. Off for topics created before this existed.
    any_data: bool = False
    monthly_budget_usd: float = Field(50.0, ge=0)
    drop_token_budget: int = Field(1_500_000, ge=10_000)
    max_workers: int = Field(6, ge=1, le=12)
    approved_sources: list[str] = Field(default_factory=lambda: [
        "nse_bhavcopy", "nse_corporate_actions", "upstox", "alpaca", "massive", "edgar", "fred", "news_rss"])
    auto_free_feeds: bool = True          # free feeds from approved sources without asking
    plan_approval_drops: int = Field(2, ge=0, le=20)  # admin approves plans for the first N drops
    approval_timeout_hours: int = Field(24, ge=1, le=168)  # proceed without reply after this
    time_limit_days: int = Field(90, ge=1, le=730)
    auto_close_on_convergence: bool = True  # propose closing when uncertainty stops falling


class GlobalSettings(BaseModel):
    """Platform-wide budgets (design doc: hard limits and guardrails)."""

    global_daily_budget_usd: float = Field(20.0, ge=0)
    worker_token_budget: int = Field(150_000, ge=1_000)
    lead_max_turns: int = Field(30, ge=1)
    worker_max_turns: int = Field(15, ge=1)
    worker_max_tool_calls: int = Field(15, ge=1)
    worker_time_limit_min: int = Field(10, ge=1)
    drop_time_limit_min: int = Field(60, ge=1)
    alert_thresholds_pct: list[int] = Field(default_factory=lambda: [50, 80, 100])
    # Data feedback: rounds of "research disputes the data, data agent retries" before a judge decides
    data_feedback_rounds: int = Field(2, ge=1, le=5)
    # Research workers' web access (the per-round search budget is a topic setting)
    web_pages_per_round: int = Field(20, ge=0, le=200)
    web_daily_usd: float = Field(1.0, ge=0)              # search fees per UTC day, all topics
    web_allow_domains: str = ""                          # extra sites fetch_page may open without a search
    web_block_domains: str = ""                          # extra sites never to read or cite
    # News APIs: World News API points a UTC day for this app (the Reporter plan has 500), and the
    # part of them the daily sweep of the topics' stocks may use
    news_daily_points: float = Field(480.0, ge=0)
    news_sweep_points: float = Field(120.0, ge=0)
    # World News API's terms allow caching for 1 hour, with their written permission, and no storing.
    # Off: its articles are deleted an hour after we get them, and the sweep skips it. Switch on only
    # once World News API has agreed in writing to longer storage.
    news_store_worldnews: bool = False
    default_topic: TopicConfig = Field(default_factory=TopicConfig)
    # Knowledge graph: how much research may add, and how long an untested link stays
    graph_links_per_round: int = Field(8, ge=0, le=50)
    graph_open_links_per_topic: int = Field(60, ge=1, le=500)
    graph_proposal_days: int = Field(75, ge=60, le=90)
    # Whose filings the keyword pool reads: "US:IREN, US:MARA", or "all" for every US topic stock
    graph_pool_stocks: str = "all"
