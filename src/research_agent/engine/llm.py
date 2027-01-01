"""The one wrapper every LLM call goes through: budget check before, usage and cost after.
Vendor-neutral: each role maps to a "provider:model" spec, and the call goes to that
provider's adapter (engine/providers/).

Roles: plan and compose (the lead), worker, reviewer, critic. Defaults follow the design
doc (frontier model for the lead, small models for the rest). Override per role with env:
  RA_LEAD_MODEL, RA_WORKER_MODEL           (lead / all small-model roles)
  RA_REVIEWER_MODEL, RA_CRITIC_MODEL, RA_ROUTER_MODEL   (optional, default to RA_WORKER_MODEL)
  RA_ANSWER_MODEL                          (stakeholder questions; defaults to RA_LEAD_MODEL)
e.g. RA_LEAD_MODEL=openai:gpt-5.1  RA_WORKER_MODEL=google:gemini-3-flash-preview
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass, field

from research_agent.engine import telemetry
from research_agent.engine.budget import BudgetStop, DropBudget
from research_agent.engine.providers import ModelSpec, Provider, ProviderError, Reply, make_provider, parse_spec
from research_agent.health import apis

log = logging.getLogger(__name__)

DEFAULT_LEAD = "anthropic:claude-opus-5-5"
DEFAULT_WORKER = "anthropic:claude-haiku-5-5"
LEAD_ROLES = ("plan", "compose")


class LLMError(RuntimeError):
    pass


def models_from_env() -> dict[str, ModelSpec]:
    lead = os.environ.get("RA_LEAD_MODEL", DEFAULT_LEAD)
    worker = os.environ.get("RA_WORKER_MODEL", DEFAULT_WORKER)
    return {"lead": parse_spec(lead), "worker": parse_spec(worker),
            "reviewer": parse_spec(os.environ.get("RA_REVIEWER_MODEL", worker)),
            "critic": parse_spec(os.environ.get("RA_CRITIC_MODEL", worker)),
            "router": parse_spec(os.environ.get("RA_ROUTER_MODEL", worker)),
            "answer": parse_spec(os.environ.get("RA_ANSWER_MODEL", lead)),     # looks up stakeholder questions
            # milestone 5: the data agent writes feed specs (rare, needs care); the scout browses
            "data": parse_spec(os.environ.get("RA_DATA_MODEL", lead)),
            "scout": parse_spec(os.environ.get("RA_SCOUT_MODEL", worker)),
            "search": parse_spec(os.environ.get("RA_SEARCH_MODEL", worker)),    # runs web_search for the workers
            "scope": parse_spec(os.environ.get("RA_SCOPE_MODEL", worker)),
            "extract": parse_spec(os.environ.get("RA_EXTRACT_MODEL", worker)),  # copies figures out of documents
            "judge": parse_spec(os.environ.get("RA_JUDGE_MODEL", worker))}


@dataclass
class CallLog:
    role: str
    model: str
    tokens: int
    cost: float
    stop: str


@dataclass
class LLM:
    budget: DropBudget
    models: dict[str, ModelSpec] = field(default_factory=models_from_env)
    providers: dict[str, Provider] = field(default_factory=dict)   # name -> adapter (tests inject fakes)
    calls: list[CallLog] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def spec_for(self, role: str) -> ModelSpec:
        return self.models["lead" if role in LEAD_ROLES else role if role in self.models else "worker"]

    def provider(self, name: str) -> Provider:
        with self._lock:
            if name not in self.providers:
                try:
                    self.providers[name] = make_provider(name)
                except ProviderError as e:
                    raise LLMError(str(e)) from None
            return self.providers[name]

    def create(self, *, role: str, system: str, messages: list, tools: list | None = None,
               schema: dict | None = None, effort: str | None = None, max_tokens: int = 16000,
               worker_budget=None, worker: str | None = None) -> Reply:
        """One model call. Checks the drop (and worker) budget first; raises BudgetStop."""
        self.budget.check(role)
        if worker_budget is not None:
            worker_budget.check()
        spec = self.spec_for(role)
        fell_from = None
        why = apis.blocked(spec.provider)
        if why:   # switched off or at its limit: use the fallback the admin set on the health page, if any
            alt = apis.fallback_spec(spec.provider)
            if alt is None:
                raise LLMError(f"{role}: {apis.ServiceDisabled(spec.provider, why)}")
            fell_from, spec = str(spec), parse_spec(alt)
        ctx = dict(topic_id=getattr(self.budget, "topic_id", None), drop_id=getattr(self.budget, "drop_id", None),
                   role=role, worker=worker)
        for attempt in (1, 2):
            tags = dict(**ctx, provider=spec.provider, model=spec.model)
            try:
                with telemetry.Timer() as tm:
                    reply = self.provider(spec.provider).complete(model=spec.model, system=system,
                                                                  messages=messages, tools=tools, schema=schema,
                                                                  effort=effort, max_tokens=max_tokens)
                break
            except ProviderError as e:
                telemetry.emit("llm", **tags, ok=False, error=str(e)[:300])
                apis.record(spec.provider, ok=False, ms=tm.ms,
                            error=f"{spec.model}: {e}", method="CALL", endpoint=f"{spec.provider}:{spec.model}",
                            info={**ctx, "model": spec.model, "fallback_from": fell_from})
                kind = apis.limit_kind(str(e))
                if kind:   # the provider says we're over a limit: remember it, and fall back if set
                    apis.mark_limited(spec.provider, str(e), kind)
                    alt = apis.fallback_spec(spec.provider) if attempt == 1 else None
                    if alt:
                        log.warning("%s is at its limit (%s); falling back to %s", spec.provider, kind, alt)
                        fell_from, spec = str(spec), parse_spec(alt)
                        continue
                raise LLMError(f"{role}: {e}") from None
        tokens, cost = self.budget.add(reply.model or spec.model, reply.usage, role=role)
        apis.record(spec.provider, ok=True, ms=tm.ms, tokens=tokens, method="CALL",
                    endpoint=f"{spec.provider}:{spec.model}",
                    info={**ctx, "model": spec.model, "answered_by": reply.model, "tokens": tokens,
                          "input": reply.usage.input_tokens, "output": reply.usage.output_tokens,
                          "cost": round(cost, 6), "searches": reply.usage.searches,
                          "stop": reply.stop, "tool_calls": len(reply.tool_calls),
                          "fallback_from": fell_from})
        u = reply.usage
        telemetry.emit("llm", **tags, ok=True, ms=tm.ms, stop=reply.stop, answered_by=reply.model,
                       input=u.input_tokens, output=u.output_tokens, cache_read=u.cache_read_tokens,
                       cache_write=u.cache_write_tokens, tokens=tokens, cost=round(cost, 6),
                       tool_calls=len(reply.tool_calls))
        if worker_budget is not None:
            worker_budget.tokens += tokens
            worker_budget.turns += 1
        self.calls.append(CallLog(role, str(spec), tokens, cost, reply.stop))
        if reply.stop == "refusal":
            raise LLMError(f"{role}: the model declined this request" + (f" ({reply.detail})" if reply.detail else ""))
        return reply

    def json(self, *, role: str, system: str, prompt: str, schema: dict, effort: str | None = None,
             max_tokens: int = 16000) -> dict:
        """Structured output: returns the parsed JSON object."""
        reply = self.create(role=role, system=system, messages=[{"role": "user", "content": prompt}],
                            schema=schema, effort=effort, max_tokens=max_tokens)
        if reply.stop == "max_tokens":
            raise LLMError(f"{role}: output cut off at max_tokens")
        try:
            return json.loads(reply.text)
        except ValueError as e:
            raise LLMError(f"{role}: output was not valid JSON ({e})") from None


__all__ = ["LLM", "LLMError", "BudgetStop", "models_from_env"]
