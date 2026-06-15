from __future__ import annotations

from mofu.config import ChannelConfig
from mofu.registry import Registry, is_local_model, provider_of, select_channel_candidates


def test_alias_resolution_and_passthrough():
    reg = Registry()
    # known alias resolves to a concrete id
    assert reg.resolve_alias("openai/gpt-latest") != "openai/gpt-latest"
    # unknown id passes through unchanged
    assert reg.resolve_alias("acme/custom-model") == "acme/custom-model"


def test_alias_override_wins():
    reg = Registry({"openai/gpt-latest": "openai/my-pinned"})
    assert reg.resolve_alias("openai/gpt-latest") == "openai/my-pinned"


def test_provider_and_local_detection():
    assert provider_of("anthropic/claude-x") == "anthropic"
    assert provider_of("openrouter/z-ai/glm-4.6") == "openrouter"
    assert is_local_model("ollama/qwen2.5-coder")
    assert not is_local_model("openai/gpt-5.1")


def test_estimate_cost_uses_alias_pricing():
    reg = Registry()
    # 1M prompt + 1M completion of gpt-latest -> gpt-5.5 priced (1.25, 10)
    cost = reg.estimate_cost(
        "openai/gpt-latest",
        {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
    )
    assert cost == round(1.25 + 10, 6)


def test_estimate_cost_unknown_model_is_zero():
    assert Registry().estimate_cost("acme/unknown", {"prompt_tokens": 999}) == 0.0


def test_channel_selection_filters_unavailable_and_cooled():
    reg = Registry()
    channel = ChannelConfig(candidates=["test/a", "test/b", "test/c"])
    available = {"test/b", "test/c"}
    chosen = select_channel_candidates(
        channel, reg,
        is_available=lambda m: m in available,
        is_cooled=lambda m: m == "test/c",
    )
    assert chosen == ["test/b"]


def test_channel_dedupes_after_alias_resolution():
    reg = Registry({"x/one": "concrete/same", "x/two": "concrete/same"})
    channel = ChannelConfig(candidates=["x/one", "x/two"])
    chosen = select_channel_candidates(channel, reg, is_available=lambda m: True)
    assert chosen == ["concrete/same"]


def test_local_preferred_orders_local_first():
    reg = Registry()
    channel = ChannelConfig(
        strategy="local_preferred",
        candidates=["openai/gpt-5.1", "ollama/qwen2.5-coder"],
    )
    chosen = select_channel_candidates(channel, reg, is_available=lambda m: True)
    assert chosen[0] == "ollama/qwen2.5-coder"
