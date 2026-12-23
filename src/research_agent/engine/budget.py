"""Hard limits for a drop, enforced in code before every LLM call (design doc: guardrails).

One DropBudget per drop, shared by the lead and all workers (thread-safe). Each worker gets
a WorkerBudget on top. A check that fails raises BudgetStop; the caller keeps partial work.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta

from research_agent.state.config import GlobalSettings, TopicConfig
from research_agent.state.store import Store, utcnow

# USD per million tokens: (input, output, cache read). Cache writes cost 1.25x input.
# Anthropic prices from its price list (cached 2026-11). Other vendors' prices change often:
# set them with RA_MODEL_PRICES='{"gpt-5.1": [1.25, 10, 0.125]}' (keys match a model name or
# its prefix). Unknown models are costed at FALLBACK_PRICE, deliberately high, so budgets
# stop early rather than late.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    # OpenAI standard tier, short context, from developers.openai.com/api/docs/pricing (2026-12-11)
    "gpt-6.3-astra": (8.00, 40.00, 0.40),
    "gpt-6.2-sol": (2.00, 10.00, 0.10),
    "gpt-6.1-terra": (1.00, 5.00, 0.05),
    "gpt-6-luna": (0.10, 0.50, 0.01),
}
FALLBACK_PRICE = (10.00, 50.00, 1.00)


def price_for(model: str) -> tuple[float, float, float]:
    import json
    import os

    table = dict(PRICES)
    try:
        table.update({k: tuple(v) for k, v in json.loads(os.environ.get("RA_MODEL_PRICES", "{}")).items()})
    except (ValueError, TypeError):
        pass
    if model in table:
        return table[model]
    best = max((k for k in table if model.startswith(k)), key=len, default=None)
    return table[best] if best else FALLBACK_PRICE


# USD per web search the provider runs for us (tokens are extra). OpenAI and Anthropic $10, Gemini
# $14 per 1,000 (their price pages, 2026-12). RA_SEARCH_PRICE_USD overrides.
SEARCH_PRICES = {"gemini": 0.014}
SEARCH_PRICE = 0.010


def search_fee(model: str, usage) -> float:
    import os

    n = getattr(usage, "searches", 0) or 0
    if not n:
        return 0.0
    try:
        return n * float(os.environ["RA_SEARCH_PRICE_USD"])
    except (KeyError, ValueError):
        return n * next((p for k, p in SEARCH_PRICES.items() if model.startswith(k)), SEARCH_PRICE)


def call_cost(model: str, usage) -> float:
    pin, pout, pcache = price_for(model)
    return search_fee(model, usage) + (usage.input_tokens * pin + usage.cache_write_tokens * pin * 1.25
            + usage.cache_read_tokens * pcache + usage.output_tokens * pout) / 1e6


def call_tokens(usage) -> int:
    return usage.total


class BudgetStop(RuntimeError):
    """A drop-level limit was hit, or the admin paused/closed the topic. Stops the drop; never retried."""


class WorkerStop(BudgetStop):
    """A worker's own limit was hit. Stops that worker only; its partial finding is kept."""


@dataclass
class DropBudget:
    store: Store
    topic_id: int
    drop_id: int
    cfg: TopicConfig
    gs: GlobalSettings
    started: float = field(default_factory=time.monotonic)
    tokens: int = 0
    cost: float = 0.0
    calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def check(self, role: str = "") -> None:
        """Before every drop step and LLM call."""
        if not self.store.can_run(self.topic_id):
            raise BudgetStop("topic is no longer active (paused, closed or archived by the admin)")
        if self.tokens >= self.cfg.drop_token_budget:
            raise BudgetStop(f"drop token budget reached ({self.tokens:,} of {self.cfg.drop_token_budget:,})")
        if time.monotonic() - self.started > self.gs.drop_time_limit_min * 60:
            raise BudgetStop(f"drop time limit reached ({self.gs.drop_time_limit_min} min)")
        now = utcnow()
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if self.store.spend_since(day) >= self.gs.global_daily_budget_usd:
            raise BudgetStop(f"global daily budget reached (${self.gs.global_daily_budget_usd:.2f})")
        month = day.replace(day=1)
        if self.store.spend_since(month, self.topic_id) >= self.cfg.monthly_budget_usd:
            raise BudgetStop(f"topic monthly budget reached (${self.cfg.monthly_budget_usd:.2f})")

    def add(self, model: str, usage, role: str = "") -> tuple[int, float]:
        t, c = call_tokens(usage), call_cost(model, usage)
        with self.lock:
            self.tokens += t
            self.cost += c
            self.calls += 1
            tokens, cost = self.tokens, self.cost
        self.store.record_drop_usage(self.drop_id, cost, tokens)
        return t, c

    @property
    def fraction_used(self) -> float:
        return self.tokens / self.cfg.drop_token_budget


@dataclass
class WorkerBudget:
    """Per-worker limits: turns, tool calls, tokens, wall time. wrap_up() is the 80% signal."""
    max_turns: int
    max_tool_calls: int
    max_tokens: int
    time_limit: timedelta
    started: float = field(default_factory=time.monotonic)
    turns: int = 0
    tool_calls: int = 0
    tokens: int = 0

    @classmethod
    def from_settings(cls, gs: GlobalSettings) -> "WorkerBudget":
        return cls(gs.worker_max_turns, gs.worker_max_tool_calls, gs.worker_token_budget,
                   timedelta(minutes=gs.worker_time_limit_min))

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def check(self) -> None:
        if self.turns >= self.max_turns:
            raise WorkerStop(f"worker turn limit ({self.max_turns})")
        if self.tokens >= self.max_tokens:
            raise WorkerStop(f"worker token budget ({self.max_tokens:,})")
        if self.elapsed() > self.time_limit.total_seconds():
            raise WorkerStop(f"worker time limit ({self.time_limit})")

    def wrap_up(self) -> bool:
        return (self.turns >= 0.8 * self.max_turns or self.tool_calls >= 0.8 * self.max_tool_calls
                or self.tokens >= 0.8 * self.max_tokens or self.elapsed() >= 0.8 * self.time_limit.total_seconds())


@dataclass
class UsageBudget:
    """Budget for model calls outside a drop (reply router, plan revisions): the topic must
    be active and the global daily cap not reached; spend is recorded in llm_usage."""
    store: Store
    topic_id: int | None
    gs: GlobalSettings
    tokens: int = 0
    cost: float = 0.0
    calls: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    limit_usd: float | None = None      # per job cap (data agent, scout); None = only the daily cap

    def check(self, role: str = "") -> None:
        if self.limit_usd is not None and self.cost >= self.limit_usd:
            raise BudgetStop(f"job budget reached (${self.limit_usd:.2f})")
        if self.topic_id is not None and not self.store.can_run(self.topic_id):
            raise BudgetStop("topic is no longer active (paused, closed or archived by the admin)")
        day = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        if self.store.spend_since(day) >= self.gs.global_daily_budget_usd:
            raise BudgetStop(f"global daily budget reached (${self.gs.global_daily_budget_usd:.2f})")

    def add(self, model: str, usage, role: str = "router") -> tuple[int, float]:
        t, c = call_tokens(usage), call_cost(model, usage)
        with self.lock:
            self.tokens += t
            self.cost += c
            self.calls += 1
        self.store.record_llm_usage(self.topic_id, role, model, t, c)
        return t, c
