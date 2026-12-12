"""Provider adapters: neutral messages -> vendor request, vendor response -> neutral reply.
Fake SDK clients capture the request; no network."""

import json
from types import SimpleNamespace as NS

import pytest

from research_agent.engine.providers import ProviderError, parse_spec
from research_agent.engine.providers.anthropic_provider import AnthropicProvider
from research_agent.engine.providers.google_provider import GoogleProvider
from research_agent.engine.providers.openai_provider import OpenAIProvider

TOOLS = [{"name": "sql", "description": "run sql", "input_schema": {
    "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
    "additionalProperties": False}}]
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
          "additionalProperties": False}


def convo(provider="other", native=None):
    return [
        {"role": "user", "content": "brief"},
        {"role": "assistant", "provider": provider, "native": native, "content": [
            {"type": "text", "text": "checking"},
            {"type": "tool_call", "id": "c1", "name": "sql", "input": {"query": "SELECT 1"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "id": "c1", "name": "sql", "content": "evidence_id: E1\n[1]", "is_error": False},
            {"type": "text", "text": "wrap up"}]},
    ]


class Capture:
    def __init__(self, response):
        self.response, self.kw = response, None

    def __call__(self, **kw):
        self.kw = kw
        return self.response


def test_parse_spec():
    assert str(parse_spec("openai:gpt-5.1")) == "openai:gpt-5.1"
    assert parse_spec("claude-haiku-5-5").provider == "anthropic"
    assert parse_spec("gemini-3-pro-preview").provider == "google"
    assert parse_spec("o3-mini").provider == "openai"
    with pytest.raises(ProviderError):
        parse_spec("llama-4")


# ---------------------------------------------------------------- Anthropic

def test_anthropic_request_and_reply():
    resp = NS(content=[NS(type="thinking", thinking=""), NS(type="text", text="ok"),
                       NS(type="tool_use", id="t9", name="sql", input={"query": "SELECT 2"})],
              stop_reason="tool_use", model="claude-opus-5-5",
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=100, cache_creation_input_tokens=7))
    cap = Capture(resp)
    client = NS(messages=NS(create=cap), beta=NS(messages=NS(create=cap)))
    p = AnthropicProvider(client)
    r = p.complete(model="claude-opus-5-5", system="sys", messages=convo(), tools=TOOLS, schema=SCHEMA, effort="high")
    kw = cap.kw
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}}
    assert "temperature" not in kw
    m = kw["messages"]
    assert m[1]["content"][1] == {"type": "tool_use", "id": "c1", "name": "sql", "input": {"query": "SELECT 1"}}
    assert m[2]["content"][0]["tool_use_id"] == "c1" and m[2]["content"][1]["type"] == "text"
    assert r.stop == "tool_use" and r.text == "ok" and r.tool_calls[0].input == {"query": "SELECT 2"}
    assert (r.usage.input_tokens, r.usage.cache_read_tokens, r.usage.cache_write_tokens) == (10, 100, 7)
    # replay to the same provider sends the native content (thinking blocks intact)
    p.complete(model="claude-haiku-5-5", system="s", messages=convo("anthropic", native=resp.content))
    assert cap.kw["messages"][1]["content"] is resp.content and "fallbacks" not in cap.kw


# ---------------------------------------------------------------- OpenAI

def test_openai_request_and_reply():
    from openai.types.chat import ChatCompletion

    resp = ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-5.1",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "sql", "arguments": '{"query": "SELECT 3"}'}}]}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                  "prompt_tokens_details": {"cached_tokens": 100}}})
    cap = Capture(resp)
    p = OpenAIProvider(NS(chat=NS(completions=NS(create=cap))), api="chat")
    r = p.complete(model="gpt-5.1", system="sys", messages=convo(), tools=TOOLS, schema=SCHEMA, effort="low")
    kw = cap.kw
    assert kw["reasoning_effort"] == "low" and kw["max_completion_tokens"] == 16000
    assert kw["response_format"]["json_schema"]["schema"] == SCHEMA
    assert kw["tools"][0]["function"]["parameters"] == TOOLS[0]["input_schema"]
    roles = [m["role"] for m in kw["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "user"]
    assert json.loads(kw["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {"query": "SELECT 1"}
    assert kw["messages"][3]["tool_call_id"] == "c1"
    assert r.stop == "tool_use" and r.tool_calls[0].id == "call_1" and r.tool_calls[0].input == {"query": "SELECT 3"}
    assert (r.usage.input_tokens, r.usage.cache_read_tokens, r.usage.output_tokens) == (20, 100, 30)
    # non-reasoning models get no reasoning_effort
    p.complete(model="gpt-4.1", system="s", messages=[{"role": "user", "content": "hi"}], effort="high")
    assert "reasoning_effort" not in cap.kw


def test_openai_refusal():
    from openai.types.chat import ChatCompletion

    resp = ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-5.1",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": None, "refusal": "can't help"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
    p = OpenAIProvider(NS(chat=NS(completions=NS(create=Capture(resp)))), api="chat")
    r = p.complete(model="gpt-5.1", system="s", messages=[{"role": "user", "content": "hi"}])
    assert r.stop == "refusal" and r.detail == "can't help"


def test_openai_responses_api():
    from openai.types.responses import Response

    resp = Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6.2-sol", "status": "completed",
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "ok", "annotations": []}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_9", "name": "sql",
             "arguments": '{"query": "SELECT 5"}', "status": "completed"}],
        "usage": {"input_tokens": 120, "output_tokens": 30, "total_tokens": 150,
                  "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 10}}})
    cap = Capture(resp)
    p = OpenAIProvider(NS(responses=NS(create=cap)))
    r = p.complete(model="gpt-6.2-sol", system="sys", messages=convo(), tools=TOOLS, schema=SCHEMA, effort="high")
    kw = cap.kw
    assert kw["instructions"] == "sys" and kw["store"] is False and kw["reasoning"] == {"effort": "high"}
    assert kw["include"] == ["reasoning.encrypted_content"] and kw["max_output_tokens"] == 16000
    assert kw["tools"][0] == {"type": "function", "name": "sql", "description": "run sql",
                              "parameters": TOOLS[0]["input_schema"], "strict": False}
    assert kw["text"]["format"]["schema"] == SCHEMA
    items = kw["input"]
    assert items[0] == {"role": "user", "content": "brief"}
    assert items[2]["type"] == "function_call" and items[2]["call_id"] == "c1"
    assert items[3] == {"type": "function_call_output", "call_id": "c1", "output": "evidence_id: E1\n[1]"}
    assert items[4] == {"role": "user", "content": "wrap up"}
    assert r.stop == "tool_use" and r.text == "ok" and r.tool_calls[0].id == "call_9"
    assert (r.usage.input_tokens, r.usage.cache_read_tokens, r.usage.output_tokens) == (20, 100, 30)
    # replay: native items go back as input; reasoning keeps id + encrypted content, others drop ids
    p.complete(model="gpt-6.2-sol", system="s", messages=[{"role": "user", "content": "brief"}, r.as_message()])
    native = cap.kw["input"][1:]
    assert native[0]["type"] == "reasoning" and native[0]["id"] == "rs_1" and native[0]["encrypted_content"] == "enc"
    assert "id" not in native[1] and "id" not in native[2] and native[2]["call_id"] == "call_9"


# ---------------------------------------------------------------- Google

def test_google_request_and_reply():
    from google.genai import types

    resp = types.GenerateContentResponse(
        candidates=[types.Candidate(finish_reason="STOP", content=types.Content(role="model", parts=[
            types.Part(text="thinking", thought=True),
            types.Part(text="ok"),
            types.Part(function_call=types.FunctionCall(name="sql", args={"query": "SELECT 4"}),
                       thought_signature=b"sig")]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120, cached_content_token_count=100, candidates_token_count=10, thoughts_token_count=5),
        model_version="gemini-3-pro-preview")
    cap = Capture(resp)
    p = GoogleProvider(NS(models=NS(generate_content=cap)))
    r = p.complete(model="gemini-3-pro-preview", system="sys", messages=convo(), tools=TOOLS, schema=SCHEMA,
                   effort="medium")
    cfg = cap.kw["config"]
    assert cfg.system_instruction == "sys" and cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema == SCHEMA and cfg.thinking_config.thinking_level.value.lower() == "high"
    assert cfg.tools[0].function_declarations[0].parameters_json_schema == TOOLS[0]["input_schema"]
    contents = cap.kw["contents"]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1].parts[1].function_call.id == "c1"
    fr = contents[2].parts[0].function_response
    assert fr.id == "c1" and fr.name == "sql" and fr.response == {"result": "evidence_id: E1\n[1]"}
    assert r.stop == "tool_use" and r.text == "ok"            # thought text left out
    call = r.tool_calls[0]
    assert call.id.startswith("call_") and call.input == {"query": "SELECT 4"}
    assert (r.usage.input_tokens, r.usage.cache_read_tokens, r.usage.output_tokens) == (20, 100, 15)
    # replay keeps the native turn (thought signature) with the invented id, so results match
    msgs = [{"role": "user", "content": "brief"}, r.as_message(),
            {"role": "user", "content": [{"type": "tool_result", "id": call.id, "name": "sql", "content": "x"}]}]
    p.complete(model="gemini-3-pro-preview", system="s", messages=msgs)
    replayed = cap.kw["contents"][1]
    assert replayed.parts[2].thought_signature == b"sig" and replayed.parts[2].function_call.id == call.id
    assert cap.kw["contents"][2].parts[0].function_response.id == call.id


def test_google_safety_block_is_refusal():
    from google.genai import types

    resp = types.GenerateContentResponse(candidates=[types.Candidate(finish_reason="SAFETY",
                                                                     content=types.Content(role="model", parts=[]))])
    p = GoogleProvider(NS(models=NS(generate_content=Capture(resp))))
    r = p.complete(model="gemini-2.5-flash", system="s", messages=[{"role": "user", "content": "hi"}], effort="low")
    assert r.stop == "refusal" and r.detail == "SAFETY"


def test_missing_sdk_or_key_is_readable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAIProvider().client
