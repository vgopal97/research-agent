"""OpenAI Chat Completions adapter (official `openai` SDK). Also works with any
OpenAI-compatible endpoint via OPENAI_BASE_URL (the SDK reads it)."""

from __future__ import annotations

import json

from research_agent.engine.providers.base import ProviderError, Reply, ToolCall, Usage, user_blocks

REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")  # models that take reasoning_effort


class OpenAIProvider:
    name = "openai"

    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import openai

            try:
                self._client = openai.OpenAI(max_retries=3)
            except openai.OpenAIError as e:
                raise ProviderError(f"no OpenAI credentials: set OPENAI_API_KEY ({e})") from None
        return self._client

    def to_messages(self, system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                text = "".join(b["text"] for b in m["content"] if b["type"] == "text")
                calls = [{"id": b["id"], "type": "function",
                          "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                         for b in m["content"] if b["type"] == "tool_call"]
                msg: dict = {"role": "assistant", "content": text or None}
                if calls:
                    msg["tool_calls"] = calls
                out.append(msg)
                continue
            texts = []
            for b in user_blocks(m):
                if b["type"] == "tool_result":
                    content = b["content"] if not b.get("is_error") else f"error: {b['content']}"
                    out.append({"role": "tool", "tool_call_id": b["id"], "content": content})
                else:
                    texts.append(b["text"])
            if texts:  # text that follows tool results goes in its own user message
                out.append({"role": "user", "content": "\n\n".join(texts)})
        return out

    @staticmethod
    def to_tools(tools: list[dict]) -> list[dict]:
        return [{"type": "function", "function": {
            "name": t["name"], "description": t["description"], "parameters": t["input_schema"],
            **({"strict": True} if t.get("strict") else {})}} for t in tools]

    def request(self, *, model, system, messages, tools=None, schema=None, effort=None, max_tokens=16000) -> dict:
        kw: dict = dict(model=model, messages=self.to_messages(system, messages), max_completion_tokens=max_tokens)
        if tools:
            kw["tools"] = self.to_tools(tools)
        if schema:
            kw["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "output", "schema": schema, "strict": True}}
        if effort and model.lower().startswith(REASONING_PREFIXES):
            kw["reasoning_effort"] = effort
        return kw

    def complete(self, *, model, system, messages, tools=None, schema=None, effort=None, max_tokens=16000) -> Reply:
        import openai

        kw = self.request(model=model, system=system, messages=messages, tools=tools, schema=schema, effort=effort,
                          max_tokens=max_tokens)
        try:
            resp = self.client.chat.completions.create(**kw)
        except openai.AuthenticationError:
            raise ProviderError("OpenAI rejected the credentials: check OPENAI_API_KEY") from None
        except openai.RateLimitError as e:
            raise ProviderError(f"OpenAI rate limit after retries: {e.message}") from None
        except openai.APIStatusError as e:
            raise ProviderError(f"OpenAI API error {e.status_code}: {e.message}") from None
        except openai.APIConnectionError as e:
            raise ProviderError(f"cannot reach the OpenAI API: {e}") from None
        return self.parse(resp, model)

    def parse(self, resp, model: str) -> Reply:
        ch = resp.choices[0]
        msg = ch.message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except ValueError:
                args = {"_invalid_json": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        if getattr(msg, "refusal", None):
            stop, detail = "refusal", msg.refusal
        else:
            stop = {"stop": "end", "tool_calls": "tool_use", "length": "max_tokens",
                    "content_filter": "refusal"}.get(ch.finish_reason, "end")
            detail = ""
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usage = Usage(input_tokens=(u.prompt_tokens or 0) - cached, output_tokens=u.completion_tokens or 0,
                      cache_read_tokens=cached)
        return Reply(msg.content or "", calls, stop, usage, getattr(resp, "model", None) or model, self.name,
                     detail=detail)
