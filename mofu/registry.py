"""The model registry: aliases, pricing, and channel selection.

Mofu treats model names as resolvable, not as dumb strings. A *concrete* id is
whatever LiteLLM routes on (``anthropic/claude-sonnet-4-6``). A Mofu *alias* is a
stable, curated name (``anthropic/claude-sonnet-latest``) the registry maps to a
concrete id. Users override the map via ``registry.aliases`` in config, or use
concrete ids directly. The ALIASES are seeded with current ids (June 2026) and
are meant to be refreshed; unknown names pass through unchanged.
"""

from __future__ import annotations

from typing import Callable

from mofu.config import ChannelConfig

# --- Alias map: Mofu alias -> concrete LiteLLM id --------------------------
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

# Concrete id -> (input, output) USD per million tokens. Approximate; for traces.
_PRICING: dict[str, tuple[float, float]] = {
    "anthropic/claude-opus-4-8": (5, 25),
    "anthropic/claude-sonnet-4-6": (3, 15),
    "anthropic/claude-haiku-4-5": (1, 5),
    "openai/gpt-5.5": (1.25, 10),
    "openai/gpt-5.3-codex": (1.25, 10),
    "openai/gpt-5.4-mini": (0.25, 2),
    "gemini/gemini-3.1-pro": (1.25, 10),
    "gemini/gemini-3.5-flash": (0.3, 2.5),
    "deepseek/deepseek-v4-flash": (0.28, 0.42),
    "moonshot/kimi-k2.6": (0.6, 2.5),
    "openrouter/z-ai/glm-5": (0.8, 2.56),
}


def provider_of(model: str) -> str:
    """The provider prefix of a concrete/alias id (text before the first '/')."""
    return model.split("/", 1)[0] if "/" in model else model


def is_local_model(model: str) -> bool:
    return provider_of(model) in LOCAL_PROVIDERS


class Registry:
    """Resolves aliases and estimates cost. Static: it knows facts about models
    but nothing about which keys are present or what's healthy (that's routing)."""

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

    def estimate_cost(self, model: str, usage: dict) -> float:
        """Rough USD cost from a usage dict; 0 if the model has no pricing seed."""
        in_rate, out_rate = _PRICING.get(self.resolve_alias(model), (0.0, 0.0))
        prompt = usage.get("prompt_tokens", 0) or 0
        completion = usage.get("completion_tokens", 0) or 0
        return round(prompt / 1_000_000 * in_rate + completion / 1_000_000 * out_rate, 6)


def select_channel_candidates(
    channel: ChannelConfig,
    registry: Registry,
    is_available: Callable[[str], bool],
    is_cooled: Callable[[str], bool] = lambda _m: False,
) -> list[str]:
    """Return concrete model ids for a channel, best-first.

    Resolves each candidate, drops ones whose provider key is missing or which are
    in cooldown, dedupes, and keeps the curated config order as the ranking (with
    a tweak: ``local_preferred`` floats local models first).
    """
    resolved: list[str] = []
    seen: set[str] = set()
    for candidate in channel.candidates:
        concrete = registry.resolve_alias(candidate)
        if concrete in seen:
            continue
        seen.add(concrete)
        if is_cooled(concrete) or not is_available(concrete):
            continue
        resolved.append(concrete)

    if channel.strategy == "local_preferred":
        resolved.sort(key=lambda m: (not is_local_model(m),))
    return resolved
