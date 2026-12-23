"""Anthropic Messages API adapter (official `anthropic` SDK)."""

from __future__ import annotations

from research_agent.engine.providers.base import ProviderError, Reply, ToolCall, Usage, user_blocks

# Models that take the server-side refusal fallback (re-run on a fallback model inside the call).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(max_retries=3)
        return self._client

    def to_messages(self, messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            if m["role"] == "assistant":
                if m.get("provider") == self.name and m.get("native") is not None:
                    out.append({"role": "assistant", "content": m["native"]})  # thinking blocks intact
                    continue
                blocks = []
                for b in m["content"]:
                    if b["type"] == "text" and b["text"]:
                        blocks.append({"type": "text", "text": b["text"]})
                    elif b["type"] == "tool_call":
                        blocks.append({"type": "tool_use", "id": b["id"], "name": b["name"], "input": b["input"]})
                out.append({"role": "assistant", "content": blocks})
            else:
                blocks = []
                for b in user_blocks(m):
                    if b["type"] == "tool_result":
                        blocks.append({"type": "tool_result", "tool_use_id": b["id"], "content": b["content"],
                                       **({"is_error": True} if b.get("is_error") else {})})
                    else:
                        blocks.append({"type": "text", "text": b["text"]})
                out.append({"role": "user", "content": blocks})
        return out

    @staticmethod
    def to_tools(tools: list[dict]) -> list[dict]:
        out = []
        for t in tools:
            if t.get("server"):
                if t["name"] != "web_search":
                    raise ProviderError(f"server tool {t['name']} is not supported by the Anthropic adapter")
                out.append({"type": "web_search_20260318", "name": "web_search", "max_uses": t.get("max_uses", 5),
                            **{k: list(t[k]) for k in ("allowed_domains", "blocked_domains") if t.get(k)}})
            else:
                out.append({"name": t["name"], "description": t["description"], "input_schema": t["input_schema"],
                            **({"strict": True} if t.get("strict") else {})})
        return out

    def request(self, *, model, system, messages, tools=None, schema=None, effort=None, max_tokens=16000) -> dict:
        kw: dict = dict(model=model, max_tokens=max_tokens, messages=self.to_messages(messages),
                        system=[{"type": "text", "text": system}],
                        cache_control={"type": "ephemeral"})  # system + tools repeat across calls
        if tools:
            kw["tools"] = self.to_tools(tools)
        oc = {}
        if effort:
            oc["effort"] = effort
        if schema:
            oc["format"] = {"type": "json_schema", "schema": schema}
        if oc:
            kw["output_config"] = oc
        return kw

    def complete(self, *, model, system, messages, tools=None, schema=None, effort=None, max_tokens=16000) -> Reply:
        import anthropic

        kw = self.request(model=model, system=system, messages=messages, tools=tools, schema=schema, effort=effort,
                          max_tokens=max_tokens)
        try:
            if model in FALLBACK_MODELS:
                resp = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kw)
            else:
                resp = self.client.messages.create(**kw)
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            raise ProviderError("no Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY") from None
        except anthropic.AuthenticationError:
            raise ProviderError("Anthropic rejected the credentials: run `ant auth login` or check "
                                "ANTHROPIC_API_KEY") from None
        except anthropic.RateLimitError as e:
            raise ProviderError(f"Anthropic rate limit after retries: {e.message}") from None
        except anthropic.APIStatusError as e:
            raise ProviderError(f"Anthropic API error {e.status_code}: {e.message}") from None
        except anthropic.APIConnectionError as e:
            raise ProviderError(f"cannot reach the Anthropic API: {e}") from None
        return self.parse(resp, model)

    def parse(self, resp, model: str) -> Reply:
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if getattr(b, "type", None) == "tool_use"]
        stop = {"end_turn": "end", "stop_sequence": "end", "tool_use": "tool_use", "max_tokens": "max_tokens",
                "refusal": "refusal", "pause_turn": "pause"}.get(resp.stop_reason, "end")
        u = resp.usage
        g = lambda k: (u.get(k) if isinstance(u, dict) else getattr(u, k, None)) or 0  # noqa: E731
        usage = Usage(g("input_tokens"), g("output_tokens"), g("cache_read_input_tokens"),
                      g("cache_creation_input_tokens"), searches=self._searches(u))
        detail = ""
        if stop == "refusal" and getattr(resp, "stop_details", None):
            detail = str(getattr(resp.stop_details, "category", "") or "")
        return Reply(text, calls, stop, usage, getattr(resp, "model", None) or model, self.name,
                     native=resp.content, detail=detail, citations=self._citations(resp.content))

    @staticmethod
    def _searches(u) -> int:
        s = u.get("server_tool_use") if isinstance(u, dict) else getattr(u, "server_tool_use", None)
        return ((s.get("web_search_requests") if isinstance(s, dict) else getattr(s, "web_search_requests", 0)) or 0) \
            if s else 0

    @staticmethod
    def _citations(content) -> list[dict]:
        out = []
        for b in content:
            kind = getattr(b, "type", None)
            if kind == "text":
                out += [{"url": c.url, "title": getattr(c, "title", "") or "", "cited": True}
                        for c in getattr(b, "citations", None) or [] if getattr(c, "url", None)]
            elif kind == "web_search_tool_result" and isinstance(b.content, list):   # an object: the search failed
                out += [{"url": r.url, "title": getattr(r, "title", "") or "", "cited": False} for r in b.content
                        if getattr(r, "url", None)]
        return out
