"""A small tool loop shared by the scout and the data agent: run tools until the model calls
its submit tool, with turn and tool-call limits and loop detection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from research_agent.engine.llm import LLM, LLMError

Handler = Callable[[dict], tuple[str, bool]]   # input -> (text for the model, is_error)


@dataclass
class LoopResult:
    submitted: dict | None = None
    turns: int = 0
    tool_calls: int = 0
    stopped: str = ""
    log: list[str] = field(default_factory=list)


def run_loop(llm: LLM, *, role: str, system: str, prompt: str, tools: list[dict], handlers: dict[str, Handler],
             submit: str, max_turns: int = 20, max_tool_calls: int = 30, effort: str = "medium",
             max_tokens: int = 8000) -> LoopResult:
    res = LoopResult()
    messages: list = [{"role": "user", "content": prompt}]
    seen: dict[str, int] = {}
    errors = 0
    nudged = False
    try:
        while res.turns < max_turns:
            res.turns += 1
            reply = llm.create(role=role, system=system, messages=messages, tools=tools, effort=effort,
                               max_tokens=max_tokens)
            messages.append(reply.as_message())
            if reply.stop == "pause" and not reply.tool_calls:
                continue                       # a server tool (web search) ran long: let it go on
            if not reply.tool_calls:
                if nudged or reply.stop in ("refusal",):
                    res.stopped = f"ended without calling {submit}" + (f" ({reply.stop})" if reply.stop else "")
                    return res
                nudged = True
                messages.append({"role": "user", "content": f"Call {submit} now with what you have."})
                continue
            results, stop = [], ""
            for c in reply.tool_calls:
                if c.name == submit:
                    res.submitted = dict(c.input)
                    results.append({"type": "tool_result", "id": c.id, "name": c.name, "content": "received"})
                    continue
                res.tool_calls += 1
                key = c.name + json.dumps(c.input, sort_keys=True, default=str)
                seen[key] = seen.get(key, 0) + 1
                if seen[key] >= 3:
                    stop = "same call 3 times"
                h = handlers.get(c.name)
                try:
                    text, err = h(dict(c.input)) if h else (f"unknown tool {c.name}", True)
                except Exception as e:  # noqa: BLE001 - tool failures go back to the model
                    text, err = f"error: {e.__class__.__name__}: {e}", True
                errors = errors + 1 if err else 0
                res.log.append(f"{c.name}: {'error' if err else 'ok'}")
                results.append({"type": "tool_result", "id": c.id, "name": c.name, "content": text[:12000],
                                "is_error": err})
            if res.submitted is not None:
                return res
            if errors >= 4:
                stop = stop or "4 tool errors in a row"
            if res.tool_calls >= max_tool_calls:
                stop = stop or f"tool call limit ({max_tool_calls})"
            if stop or res.turns == max_turns - 1:
                results.append({"type": "text", "text": f"Stop{': ' + stop if stop else ''}. Call {submit} now; "
                                                        "no more tools."})
                res.stopped = stop or "turn limit"
            messages.append({"role": "user", "content": results})
    except LLMError as e:
        res.stopped = str(e)
    return res
