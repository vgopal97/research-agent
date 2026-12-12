"""The one wrapper every LLM call goes through: budget check before, usage after.

Models by role (design doc: frontier model plans and writes, small models do the rest).
Override with RA_LEAD_MODEL / RA_WORKER_MODEL. The client is the Anthropic SDK client, or
any object with the same messages.create / beta.messages.create shape (tests use a fake).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field

from research_agent.engine.budget import BudgetStop, DropBudget

log = logging.getLogger(__name__)

LEAD_MODEL = os.environ.get("RA_LEAD_MODEL", "claude-opus-5-5")
WORKER_MODEL = os.environ.get("RA_WORKER_MODEL", "claude-haiku-5-5")
# Models that take the server-side refusal fallback (re-run on a fallback model inside the call).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    pass


@dataclass
class CallLog:
    role: str
    model: str
    tokens: int
    cost: float
    stop_reason: str


@dataclass
class LLM:
    client: object
    budget: DropBudget
    lead_model: str = LEAD_MODEL
    worker_model: str = WORKER_MODEL
    calls: list[CallLog] = field(default_factory=list)

    def model_for(self, role: str) -> str:
        return self.lead_model if role in ("lead", "compose", "plan") else self.worker_model

    def create(self, *, role: str, system: str, messages: list, tools: list | None = None,
               schema: dict | None = None, effort: str | None = None, max_tokens: int = 16000,
               worker_budget=None):
        """One Messages API call. Checks the drop (and worker) budget first; raises BudgetStop."""
        self.budget.check(role)
        if worker_budget is not None:
            worker_budget.check()
        model = self.model_for(role)
        kw: dict = dict(model=model, max_tokens=max_tokens, messages=messages,
                        system=[{"type": "text", "text": system}],
                        cache_control={"type": "ephemeral"})  # system + tools are identical across a role
        if tools:
            kw["tools"] = tools
        oc = {}
        if effort:
            oc["effort"] = effort
        if schema:
            oc["format"] = {"type": "json_schema", "schema": schema}
        if oc:
            kw["output_config"] = oc
        import anthropic

        try:
            if model in FALLBACK_MODELS:
                resp = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kw)
            else:
                resp = self.client.messages.create(**kw)
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            raise LLMError("no Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY") from None
        except anthropic.AuthenticationError:
            raise LLMError("no valid Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY") from None
        except anthropic.RateLimitError as e:
            raise LLMError(f"{role}: rate limited after retries ({e.message})") from None
        except anthropic.APIStatusError as e:
            raise LLMError(f"{role}: API error {e.status_code}: {e.message}") from None
        except anthropic.APIConnectionError as e:
            raise LLMError(f"{role}: cannot reach the Anthropic API ({e})") from None
        tokens, cost = self.budget.add(getattr(resp, "model", model) or model, resp.usage)
        if worker_budget is not None:
            worker_budget.tokens += tokens
            worker_budget.turns += 1
        self.calls.append(CallLog(role, model, tokens, cost, resp.stop_reason))
        if resp.stop_reason == "refusal":
            raise LLMError(f"{role}: the model declined this request")
        return resp

    def json(self, *, role: str, system: str, prompt: str, schema: dict, effort: str | None = None,
             max_tokens: int = 16000) -> dict:
        """Structured output: returns the parsed JSON object."""
        resp = self.create(role=role, system=system, messages=[{"role": "user", "content": prompt}],
                           schema=schema, effort=effort, max_tokens=max_tokens)
        if resp.stop_reason == "max_tokens":
            raise LLMError(f"{role}: output cut off at max_tokens")
        txt = text_of(resp)
        try:
            return json.loads(txt)
        except ValueError as e:
            raise LLMError(f"{role}: output was not valid JSON ({e})") from None


def text_of(resp) -> str:
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


def make_client():
    import anthropic

    return anthropic.Anthropic(max_retries=3)


__all__ = ["LLM", "LLMError", "BudgetStop", "make_client", "text_of", "LEAD_MODEL", "WORKER_MODEL"]
