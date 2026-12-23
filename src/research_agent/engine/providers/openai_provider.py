"""OpenAI adapter (official `openai` SDK).

Default: the Responses API, which current reasoning models need for tool calls with
reasoning on (GPT-6 models take function calls on Chat Completions only with
reasoning_effort "none"). Runs with store=False; reasoning items come back encrypted and
are replayed unchanged within the drop.

RA_OPENAI_API=chat switches to Chat Completions, for OpenAI-compatible endpoints set with
OPENAI_BASE_URL (the SDK reads it)."""

from __future__ import annotations

import json
import os

from research_agent.engine.providers.base import ProviderError, Reply, ToolCall, Usage, user_blocks

REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")  # models that take reasoning_effort


class OpenAIProvider:
    name = "openai"

    def __init__(self, client=None, api: str | None = None):
        self._client = client
        self.api = api or os.environ.get("RA_OPENAI_API", "responses")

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
        if any(t.get("server") for t in tools):
            raise ProviderError("web search needs the Responses API; unset RA_OPENAI_API=chat")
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

        chat = self.api == "chat"
        builder = self.request if chat else self.responses_request
        kw = builder(model=model, system=system, messages=messages, tools=tools, schema=schema, effort=effort,
                     max_tokens=max_tokens)
        try:
            resp = self.client.chat.completions.create(**kw) if chat else self.client.responses.create(**kw)
        except openai.AuthenticationError:
            raise ProviderError("OpenAI rejected the credentials: check OPENAI_API_KEY") from None
        except openai.RateLimitError as e:
            raise ProviderError(f"OpenAI rate limit after retries: {e.message}") from None
        except openai.APIStatusError as e:
            raise ProviderError(f"OpenAI API error {e.status_code}: {e.message}") from None
        except openai.APIConnectionError as e:
            raise ProviderError(f"cannot reach the OpenAI API: {e}") from None
        return self.parse(resp, model) if chat else self.parse_responses(resp, model)

    # ---- Responses API ----------------------------------------------------------------
    def to_input(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "assistant":
                if m.get("provider") == self.name and m.get("native") is not None:
                    out += m["native"]  # output items as returned, reasoning included
                    continue
                text = "".join(b["text"] for b in m["content"] if b["type"] == "text")
                if text:
                    out.append({"role": "assistant", "content": text})
                out += [{"type": "function_call", "call_id": b["id"], "name": b["name"],
                         "arguments": json.dumps(b["input"])} for b in m["content"] if b["type"] == "tool_call"]
                continue
            texts = []
            for b in user_blocks(m):
                if b["type"] == "tool_result":
                    content = b["content"] if not b.get("is_error") else f"error: {b['content']}"
                    out.append({"type": "function_call_output", "call_id": b["id"], "output": content})
                else:
                    texts.append(b["text"])
            if texts:
                out.append({"role": "user", "content": "\n\n".join(texts)})
        return out

    def responses_request(self, *, model, system, messages, tools=None, schema=None, effort=None,
                          max_tokens=16000) -> dict:
        reasoning = model.lower().startswith(REASONING_PREFIXES)
        kw: dict = dict(model=model, instructions=system, input=self.to_input(messages),
                        max_output_tokens=max_tokens, store=False)
        if tools:
            kw["tools"] = [self.search_tool(t) if t.get("server") and t["name"] == "web_search" else
                           {"type": "function", "name": t["name"], "description": t["description"],
                            "parameters": t["input_schema"], "strict": bool(t.get("strict"))} for t in tools]
            search = next((t for t in tools if t.get("server") and t["name"] == "web_search"), None)
            if search:
                kw["include"] = ["web_search_call.action.sources"]
                if search.get("required"):
                    kw["tool_choice"] = "required"
                if search.get("max_calls"):
                    kw["max_tool_calls"] = search["max_calls"]     # built-in tools only
        if schema:
            kw["text"] = {"format": {"type": "json_schema", "name": "output", "schema": schema, "strict": True}}
        if reasoning:
            kw["include"] = ["reasoning.encrypted_content", *kw.get("include", [])]
            if effort:
                kw["reasoning"] = {"effort": effort}
        return kw

    @staticmethod
    def search_tool(t: dict) -> dict:
        filters = {k: list(t[k]) for k in ("allowed_domains", "blocked_domains") if t.get(k)}
        return {"type": "web_search", **({"filters": filters} if filters else {})}

    @staticmethod
    def _replayable(item: dict) -> dict:
        # with store=False, item ids can't be looked up server-side; reasoning items keep theirs
        if item.get("type") != "reasoning":
            item.pop("id", None)
        return item

    def parse_responses(self, resp, model: str) -> Reply:
        texts, calls, refusal = [], [], ""
        native, cites, searches = [], [], 0
        for item in resp.output or []:
            t = getattr(item, "type", None)
            if t == "message":
                for c in item.content or []:
                    if getattr(c, "type", None) == "output_text":
                        texts.append(c.text)
                        cites += [{"url": a.url, "title": getattr(a, "title", "") or "", "cited": True}
                                  for a in getattr(c, "annotations", None) or []
                                  if getattr(a, "type", None) == "url_citation"]
                    elif getattr(c, "type", None) == "refusal":
                        refusal = c.refusal
            elif t == "function_call":
                try:
                    args = json.loads(item.arguments or "{}")
                except ValueError:
                    args = {"_invalid_json": item.arguments}
                calls.append(ToolCall(item.call_id, item.name, args))
            elif t == "web_search_call":
                act = getattr(item, "action", None)
                if getattr(act, "type", None) == "search":     # opening a found page isn't billed as a search
                    searches += 1
                    cites += [{"url": s.url, "title": "", "cited": False} for s in getattr(act, "sources", None) or []
                              if getattr(s, "url", None)]
            native.append(self._replayable(item.model_dump(exclude_none=True, by_alias=True)))
        reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
        if refusal or reason == "content_filter":
            stop = "refusal"
        elif calls:
            stop = "tool_use"
        elif resp.status == "incomplete" and reason == "max_output_tokens":
            stop = "max_tokens"
        else:
            stop = "end"
        u = resp.usage
        det = getattr(u, "input_tokens_details", None) if u else None
        cached = (getattr(det, "cached_tokens", 0) or 0) if det else 0
        written = (getattr(det, "cache_write_tokens", 0) or 0) if det else 0
        usage = Usage(input_tokens=max(0, ((u.input_tokens or 0) if u else 0) - cached - written),
                      output_tokens=(u.output_tokens or 0) if u else 0, cache_read_tokens=cached,
                      cache_write_tokens=written, searches=searches)
        return Reply("".join(texts), calls, stop, usage, getattr(resp, "model", None) or model, self.name,
                     native=native, detail=refusal or (reason or ""), citations=cites)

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
