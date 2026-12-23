"""Google Gemini adapter (official `google-genai` SDK). Credentials: GEMINI_API_KEY or
GOOGLE_API_KEY, or Vertex AI via GOOGLE_GENAI_USE_VERTEXAI / GOOGLE_CLOUD_PROJECT (the SDK
reads them)."""

from __future__ import annotations

import uuid

from research_agent.engine.providers.base import ProviderError, Reply, ToolCall, Usage, user_blocks

REFUSALS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "MODEL_ARMOR"}


class GoogleProvider:
    name = "google"

    def __init__(self, client=None):
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google import genai

            try:
                self._client = genai.Client()
            except Exception as e:  # noqa: BLE001 - the SDK raises ValueError without a key
                raise ProviderError(f"no Google credentials: set GEMINI_API_KEY ({e})") from None
        return self._client

    def to_contents(self, messages: list[dict]) -> list:
        from google.genai import types

        out = []
        for m in messages:
            if m["role"] == "assistant":
                if m.get("provider") == self.name and m.get("native") is not None:
                    out.append(m["native"])  # keeps thought signatures
                    continue
                parts = []
                for b in m["content"]:
                    if b["type"] == "text" and b["text"]:
                        parts.append(types.Part(text=b["text"]))
                    elif b["type"] == "tool_call":
                        parts.append(types.Part(function_call=types.FunctionCall(id=b["id"], name=b["name"],
                                                                                 args=b["input"])))
                out.append(types.Content(role="model", parts=parts))
                continue
            parts = []
            for b in user_blocks(m):
                if b["type"] == "tool_result":
                    resp = {"error": b["content"]} if b.get("is_error") else {"result": b["content"]}
                    parts.append(types.Part(function_response=types.FunctionResponse(
                        id=b["id"], name=b["name"], response=resp)))
                else:
                    parts.append(types.Part(text=b["text"]))
            out.append(types.Content(role="user", parts=parts))
        return out

    def config(self, *, model, system, tools=None, schema=None, effort=None, max_tokens=16000):
        from google.genai import types

        kw: dict = dict(system_instruction=system, max_output_tokens=max_tokens,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        if tools and any(t.get("server") for t in tools):
            if len(tools) > 1 or tools[0]["name"] != "web_search":
                raise ProviderError("Google Search with other tools isn't wired for Gemini; use an openai: or "
                                    "anthropic: model for the scout (RA_SCOUT_MODEL)")
            # The Gemini API has no domain filter: the caller asks in the prompt and drops blocked sources.
            kw["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        elif tools:
            kw["tools"] = [types.Tool(function_declarations=[
                types.FunctionDeclaration(name=t["name"], description=t["description"],
                                          parameters_json_schema=t["input_schema"]) for t in tools])]
        if schema:
            kw["response_mime_type"] = "application/json"
            kw["response_json_schema"] = schema
        if effort and model.lower().startswith("gemini-3"):
            kw["thinking_config"] = types.ThinkingConfig(thinking_level="low" if effort == "low" else "high")
        return types.GenerateContentConfig(**kw)

    def complete(self, *, model, system, messages, tools=None, schema=None, effort=None, max_tokens=16000) -> Reply:
        from google.genai import errors

        cfg = self.config(model=model, system=system, tools=tools, schema=schema, effort=effort, max_tokens=max_tokens)
        try:
            resp = self.client.models.generate_content(model=model, contents=self.to_contents(messages), config=cfg)
        except errors.ClientError as e:
            raise ProviderError(f"Gemini API error {e.code}: {e.message}") from None
        except errors.ServerError as e:
            raise ProviderError(f"Gemini server error {e.code}: {e.message}") from None
        except errors.APIError as e:
            raise ProviderError(f"Gemini API error: {e}") from None
        return self.parse(resp, model)

    def parse(self, resp, model: str) -> Reply:
        u = resp.usage_metadata
        g = lambda k: (getattr(u, k, None) or 0) if u is not None else 0  # noqa: E731
        cached = g("cached_content_token_count")
        usage = Usage(input_tokens=g("prompt_token_count") - cached + g("tool_use_prompt_token_count"),
                      output_tokens=g("candidates_token_count") + g("thoughts_token_count"), cache_read_tokens=cached)
        fb = getattr(resp, "prompt_feedback", None)
        if not resp.candidates:
            reason = str(getattr(fb, "block_reason", "") or "no candidates")
            return Reply("", [], "refusal", usage, model, self.name, detail=reason)
        cand = resp.candidates[0]
        parts = (cand.content.parts if cand.content and cand.content.parts else [])
        text = "".join(p.text for p in parts if p.text and not p.thought)
        calls = [ToolCall(p.function_call.id or f"call_{uuid.uuid4().hex[:12]}", p.function_call.name,
                          dict(p.function_call.args or {})) for p in parts if p.function_call]
        # ids we invented must also be in the replayed turn so tool results match
        for p, c in zip([p for p in parts if p.function_call], calls):
            if not p.function_call.id:
                p.function_call.id = c.id
        gm = getattr(cand, "grounding_metadata", None)
        usage.searches = len([q for q in getattr(gm, "web_search_queries", None) or [] if q])
        # chunk links are Google redirects; the title is the source's domain
        cites = [{"url": c.web.uri, "title": c.web.title or "", "cited": True,
                  "domain": getattr(c.web, "domain", None) or c.web.title or ""}
                 for c in getattr(gm, "grounding_chunks", None) or [] if getattr(c, "web", None) and c.web.uri]
        fr = getattr(cand.finish_reason, "value", cand.finish_reason) or ""
        if calls:
            stop = "tool_use"
        elif fr == "MAX_TOKENS":
            stop = "max_tokens"
        elif fr in REFUSALS:
            stop = "refusal"
        else:
            stop = "end"
        return Reply(text, calls, stop, usage, getattr(resp, "model_version", None) or model, self.name,
                     native=cand.content, detail=fr if stop == "refusal" else "", citations=cites)
