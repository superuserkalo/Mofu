"""doctor's key check must see every concrete model the config can route to —
not just channel candidates (the old blind spot that hid inline panel models)."""

from __future__ import annotations

from mofu.cli import referenced_concrete_models
from mofu.config import MofuConfig
from mofu.registry import Registry
from tests.conftest import TEST_CONFIG_DICT


def _referenced(cfg_dict: dict) -> set[str]:
    cfg = MofuConfig.model_validate(cfg_dict)
    return referenced_concrete_models(cfg, Registry(cfg.registry.aliases))


def test_includes_fusion_panel_judge_and_synth_via_channels():
    models = _referenced(TEST_CONFIG_DICT)
    assert "test/delta" in models   # inline panel member of mofu/fusion
    assert "test/alpha" in models   # channel:alpha (panel + synthesizer)
    assert "test/gamma" in models   # judge:best -> channel:gamma, and panel
    assert "test/beta" in models    # mofu/fusion-budget panel/synth channel:beta


def test_includes_inline_opencode_panel_without_channels():
    # The user's real shape: fusion models reference concrete opencode ids inline,
    # with no `channels` block at all.
    models = _referenced({
        "server": {"api_key": "x"},
        "models": {
            "mofu/chinese-coder": {
                "type": "fusion",
                "panel": ["opencode/glm-5.2", "opencode/kimi-k2.7-code"],
                "judge": "opencode/deepseek-v4-pro",
                "synthesizer": "opencode/glm-5.2",
            },
        },
    })
    assert models == {
        "opencode/glm-5.2",
        "opencode/kimi-k2.7-code",
        "opencode/deepseek-v4-pro",
    }


def test_includes_direct_model():
    models = _referenced({
        "server": {"api_key": "x"},
        "models": {"mofu/go": {"type": "direct", "model": "opencode/minimax-m3"}},
    })
    assert "opencode/minimax-m3" in models
