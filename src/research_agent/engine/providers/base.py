"""Neutral message, tool and reply types shared by every provider adapter.

Messages (what the engine builds and keeps):
  {"role": "user", "content": str | [block, ...]}
      blocks: {"type": "text", "text"}
              {"type": "tool_result", "id", "name", "content", "is_error"}
  {"role": "assistant", "content": [block, ...], "provider": name, "native": <vendor object>}
      blocks: {"type": "text", "text"} | {"type": "tool_call", "id", "name", "input"}
      `native` is the vendor's own assistant turn, sent back unchanged to the same provider
      (keeps Anthropic thinking blocks and Gemini thought signatures intact).

Tools: {"name", "description", "input_schema" (JSON Schema), "strict": bool}
       or a vendor-run tool: {"name": "web_search", "server": True, "max_uses": int}
       (the vendor searches and reads results itself; nothing comes back as a tool call).
       Optional: "allowed_domains" or "blocked_domains" (not both), "required": True (search, don't
       answer from memory) and "max_calls": cap on searches plus page opens, where the vendor has one.
Schema: a JSON Schema for a structured (JSON) reply, or None.
Effort: "low" | "medium" | "high" | None; each adapter maps it to its own knob.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

STOPS = ("end", "tool_use", "max_tokens", "refusal", "pause")  # pause: a server tool ran long; call again


class ProviderError(RuntimeError):
    """Any vendor failure (auth, rate limit, bad request, network), as a readable message."""


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_spec(spec: str) -> ModelSpec:
    s = spec.strip()
    if ":" in s:
        p, m = s.split(":", 1)
        return ModelSpec(p.strip().lower(), m.strip())
    low = s.lower()
    if low.startswith("claude"):
        return ModelSpec("anthropic", s)
    if low.startswith(("gpt", "o1", "o3", "o4", "chatgpt")):
        return ModelSpec("openai", s)
    if low.startswith("gemini"):
        return ModelSpec("google", s)
    raise ProviderError(f"can't tell the provider of {spec!r}; write it as provider:model")


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Usage:
    input_tokens: int = 0         # uncached input
    output_tokens: int = 0        # including any reasoning tokens
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    searches: int = 0             # vendor-run web searches, billed per search on top of tokens

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    stop: str                     # one of STOPS
    usage: Usage
    model: str                    # the model that actually answered
    provider: str
    native: object = None         # vendor assistant turn, for replay
    detail: str = ""              # e.g. refusal category
    # web pages the vendor's search used: {"url", "title", "cited": bool, "domain"?}
    citations: list[dict] = field(default_factory=list)

    def as_message(self) -> dict:
        content: list[dict] = []
        if self.text:
            content.append({"type": "text", "text": self.text})
        content += [{"type": "tool_call", "id": c.id, "name": c.name, "input": c.input} for c in self.tool_calls]
        return {"role": "assistant", "content": content, "provider": self.provider, "native": self.native}


class Provider(Protocol):
    name: str

    def complete(self, *, model: str, system: str, messages: list[dict], tools: list[dict] | None = None,
                 schema: dict | None = None, effort: str | None = None, max_tokens: int = 16000) -> Reply: ...


def user_blocks(msg: dict) -> list[dict]:
    c = msg["content"]
    return [{"type": "text", "text": c}] if isinstance(c, str) else list(c)
