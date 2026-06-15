"""The living model registry: aliases, endpoint metadata, and lookups.

Mofu treats model names as first-class objects, not dumb strings. A *concrete*
id is whatever LiteLLM routes on (``anthropic/claude-sonnet-4-5``). A Mofu
*alias* is a stable, curated name (``anthropic/claude-sonnet-latest``) that the
registry maps to a concrete id. Users override the map via ``registry.aliases``
in their config, or just use concrete ids directly.

The built-in ALIASES below are best-guess seeds (early-2026 knowledge). They are
designed to be replaced by a refreshed/eval-backed registry over time — and the
user can override any of them without touching code.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from mofu.registry.capabilities import default_capabilities
from mofu.registry.pricing import empty_pricing, pricing

# --- Alias map: Mofu alias -> concrete LiteLLM id --------------------------
# Seeded with current model ids as of June 2026 (verified against provider docs).
# Override via config `registry.aliases`. Unknown names pass through unchanged,
# so any LiteLLM-supported id works out of the box.
ALIASES: dict[str, str] = {
    # frontier coders
    "anthropic/claude-opus-latest": "anthropic/claude-opus-4-8",
    "anthropic/claude-sonnet-latest": "anthropic/claude-sonnet-4-6",
    "openai/gpt-latest": "openai/gpt-5.5",
    "openai/codex-latest": "openai/gpt-5.3-codex",
    "google/gemini-pro-latest": "gemini/gemini-3.1-pro",
    # fast tier
    "openai/gpt-mini-latest": "openai/gpt-5.4-mini",
    "anthropic/claude-haiku-latest": "anthropic/claude-haiku-4-5",
    "google/gemini-flash-latest": "gemini/gemini-3.5-flash",
    # chinese coders (native ids where LiteLLM support is first-class; OpenRouter
    # for the rest. Swap native<->openrouter freely.)
    "deepseek/latest": "deepseek/deepseek-v4-flash",
    "qwen/latest": "openrouter/qwen/qwen3-coder",
    "kimi/latest": "moonshot/kimi-k2.6",
    "minimax/latest": "openrouter/minimax/minimax-m2",
    "glm/latest": "openrouter/z-ai/glm-5",
    # local
    "ollama/qwen-coder": "ollama/qwen3-coder",
    "ollama/deepseek-coder": "ollama/deepseek-coder-v2",
    "lmstudio/local-default": "lm_studio/local-model",
    "vllm/local-default": "hosted_vllm/local-model",
}

# Providers Mofu treats as local (no API key, runs on the user's machine).
LOCAL_PROVIDERS: frozenset[str] = frozenset(
    {"ollama", "ollama_chat", "lm_studio", "lmstudio", "hosted_vllm", "vllm", "local"}
)

_DEFAULT_CONTEXT = 200_000
_DEFAULT_MAX_OUTPUT = 8192

# Light seed metadata for a few known concrete ids (June 2026). Everything else
# gets sane defaults. Pricing is per-Mtok USD (approximate).
_SEED: dict[str, dict] = {
    "anthropic/claude-opus-4-8": {"context": 200_000, "tags": ["frontier", "coder"], "price": pricing(5, 25)},
    "anthropic/claude-sonnet-4-6": {"context": 200_000, "tags": ["frontier", "coder"], "price": pricing(3, 15)},
    "anthropic/claude-haiku-4-5": {"context": 200_000, "tags": ["fast"], "price": pricing(1, 5)},
    "openai/gpt-5.5": {"context": 400_000, "tags": ["frontier", "coder"], "price": pricing(1.25, 10)},
    "openai/gpt-5.3-codex": {"context": 400_000, "tags": ["frontier", "coder"], "price": pricing(1.25, 10)},
    "openai/gpt-5.4-mini": {"context": 400_000, "tags": ["fast"], "price": pricing(0.25, 2)},
    "gemini/gemini-3.1-pro": {"context": 2_000_000, "tags": ["frontier", "large_context"], "price": pricing(1.25, 10)},
    "gemini/gemini-3.5-flash": {"context": 1_000_000, "tags": ["fast", "large_context"], "price": pricing(0.3, 2.5)},
    "deepseek/deepseek-v4-flash": {"context": 128_000, "tags": ["chinese", "coder", "cheap"], "price": pricing(0.28, 0.42)},
    "moonshot/kimi-k2.6": {"context": 256_000, "tags": ["chinese", "coder"], "price": pricing(0.6, 2.5)},
    "openrouter/z-ai/glm-5": {"context": 200_000, "tags": ["chinese", "coder", "cheap"], "price": pricing(0.8, 2.56)},
}


class ModelEndpoint(BaseModel):
    """Metadata about a concrete backend model."""

    id: str
    provider: str
    model: str
    capabilities: dict[str, bool] = Field(default_factory=default_capabilities)
    limits: dict[str, int] = Field(default_factory=dict)
    pricing: dict[str, float] = Field(default_factory=empty_pricing)
    health: dict[str, object] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)

    @property
    def is_local(self) -> bool:
        return self.provider in LOCAL_PROVIDERS


def provider_of(model: str) -> str:
    """The provider prefix of a concrete/alias id (text before the first '/')."""
    return model.split("/", 1)[0] if "/" in model else model


def is_local_model(model: str) -> bool:
    return provider_of(model) in LOCAL_PROVIDERS


class Registry:
    """Resolves aliases and serves endpoint metadata.

    Pure/static: it knows facts about models but nothing about which API keys
    are present or which models are currently healthy — that lives in routing.
    """

    def __init__(self, alias_overrides: dict[str, str] | None = None) -> None:
        self._aliases = dict(ALIASES)
        if alias_overrides:
            self._aliases.update(alias_overrides)

    def resolve_alias(self, name: str) -> str:
        """Map a Mofu alias to a concrete id; pass through unknown ids."""
        return self._aliases.get(name, name)

    @property
    def aliases(self) -> dict[str, str]:
        return dict(self._aliases)

    def get_endpoint(self, model: str) -> ModelEndpoint:
        """Build a :class:`ModelEndpoint` for a concrete id (resolving aliases)."""
        concrete = self.resolve_alias(model)
        provider = provider_of(concrete)
        local = provider in LOCAL_PROVIDERS
        seed = _SEED.get(concrete, {})
        context = int(seed.get("context", _DEFAULT_CONTEXT))
        caps = default_capabilities(
            local=local,
            api_key_backed=not local,
            large_context=context >= 400_000,
            tools=True,
        )
        return ModelEndpoint(
            id=concrete,
            provider=provider,
            model=concrete.split("/", 1)[1] if "/" in concrete else concrete,
            capabilities=caps,
            limits={
                "context_tokens": context,
                "max_output_tokens": int(seed.get("max_output", _DEFAULT_MAX_OUTPUT)),
            },
            pricing=dict(seed.get("price", empty_pricing())),
            health={},
            tags=list(seed.get("tags", ["local"] if local else [])),
        )
