"""Provider-neutral LLM access. The engine talks only to `Provider.complete()` with neutral
messages; each adapter converts to and from one vendor's SDK.

Model specs are "provider:model", e.g. "anthropic:claude-opus-5-5", "openai:gpt-5.1",
"google:gemini-3-pro-preview". A bare name is matched by prefix (claude -> anthropic,
gpt/o1/o3/o4 -> openai, gemini -> google).
"""

from __future__ import annotations

from research_agent.engine.providers.base import (ModelSpec, Provider, ProviderError, Reply, ToolCall, Usage,
                                                  parse_spec)

_FACTORIES = {
    "anthropic": ("research_agent.engine.providers.anthropic_provider", "AnthropicProvider"),
    "openai": ("research_agent.engine.providers.openai_provider", "OpenAIProvider"),
    "google": ("research_agent.engine.providers.google_provider", "GoogleProvider"),
}
PROVIDERS = tuple(_FACTORIES)


def make_provider(name: str) -> Provider:
    import importlib

    if name not in _FACTORIES:
        raise ProviderError(f"unknown provider {name!r}; known: {', '.join(PROVIDERS)}")
    mod, cls = _FACTORIES[name]
    try:
        m = importlib.import_module(mod)
    except ImportError as e:
        extra = {"openai": "openai", "google": "google"}.get(name)
        hint = f" (install it with `uv sync --extra {extra}`)" if extra else ""
        raise ProviderError(f"the {name} SDK is not installed{hint}: {e}") from None
    return getattr(m, cls)()


__all__ = ["ModelSpec", "Provider", "ProviderError", "Reply", "ToolCall", "Usage", "make_provider", "parse_spec",
           "PROVIDERS"]
