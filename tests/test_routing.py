from __future__ import annotations

import pytest

from mofu.routing import (
    DirectPlan,
    FusionPlan,
    NoBackendAvailableError,
    Resolver,
    UnknownModelError,
)
from tests.conftest import FakeBackend


def test_direct_plan_resolves_channel(test_config):
    resolver = Resolver(test_config, FakeBackend())
    plan = resolver.resolve("mofu/fast")
    assert isinstance(plan, DirectPlan)
    assert plan.model == "test/beta"


def test_fusion_plan_one_model_per_entry(test_config):
    resolver = Resolver(test_config, FakeBackend())
    plan = resolver.resolve("mofu/fusion")
    assert isinstance(plan, FusionPlan)
    # channel:alpha -> test/alpha, channel:gamma -> test/gamma, test/delta
    assert plan.panel == ["test/alpha", "test/gamma", "test/delta"]
    assert plan.judge == "test/gamma"
    assert plan.synthesizer == "test/alpha"


def test_preset_does_not_trim_panel(test_config):
    resolver = Resolver(test_config, FakeBackend())
    plan = resolver.resolve("mofu/fusion-budget")
    assert isinstance(plan, FusionPlan)
    assert plan.panel == ["test/alpha", "test/beta", "test/gamma"]


def test_channel_falls_through_to_available_candidate(test_config):
    # test/alpha unavailable -> alpha channel should pick test/alpha2
    backend = FakeBackend(unavailable={"test/alpha"})
    resolver = Resolver(test_config, backend)
    plan = resolver.resolve("mofu/fusion")
    assert plan.panel[0] == "test/alpha2"


def test_passthrough_unknown_model_with_slash(test_config):
    resolver = Resolver(test_config, FakeBackend())
    plan = resolver.resolve("anthropic/claude-sonnet-4-5")
    assert isinstance(plan, DirectPlan)
    assert plan.model == "anthropic/claude-sonnet-4-5"


def test_unknown_bare_model_raises(test_config):
    resolver = Resolver(test_config, FakeBackend())
    with pytest.raises(UnknownModelError):
        resolver.resolve("not-a-real-model")


def test_no_backend_available_raises(test_config):
    backend = FakeBackend(unavailable={"test/beta"})
    resolver = Resolver(test_config, backend)
    with pytest.raises(NoBackendAvailableError):
        resolver.resolve("mofu/fast")


def test_fusion_plan_carries_output_mode():
    from mofu.config import MofuConfig
    from mofu.routing import Resolver
    from tests.conftest import FakeBackend, TEST_CONFIG_DICT

    cfg_dict = {**TEST_CONFIG_DICT}
    cfg_dict["models"] = {**cfg_dict["models"]}
    cfg_dict["models"]["mofu/merged"] = {
        "type": "fusion", "preset": "quality", "output": "merged",
        "panel": ["channel:alpha", "test/delta"], "judge": "judge:best",
        "synthesizer": "channel:alpha",
    }
    cfg = MofuConfig.model_validate(cfg_dict)
    backend = FakeBackend()
    resolver = Resolver(cfg, backend)
    assert resolver.resolve("mofu/merged").output == "merged"
    assert resolver.resolve("mofu/fusion").output == "synthesize"  # default


def test_fusion_plan_carries_quorum_fields():
    from mofu.config import MofuConfig
    from mofu.routing import Resolver
    from tests.conftest import FakeBackend, TEST_CONFIG_DICT

    cfg_dict = {**TEST_CONFIG_DICT}
    cfg_dict["models"] = {**cfg_dict["models"]}
    cfg_dict["models"]["mofu/quorum"] = {
        "type": "fusion", "preset": "quality",
        "panel": ["channel:alpha", "test/delta"], "judge": "judge:best",
        "synthesizer": "channel:alpha", "min_panel": 0.5,
        "straggler_grace_seconds": 3.0,
    }
    cfg = MofuConfig.model_validate(cfg_dict)
    plan = Resolver(cfg, FakeBackend()).resolve("mofu/quorum")
    assert plan.min_panel == 0.5
    assert plan.straggler_grace_seconds == 3.0
    default = Resolver(cfg, FakeBackend()).resolve("mofu/fusion")
    assert default.min_panel == 1.0
    assert default.straggler_grace_seconds == 0.0


def test_fusion_plan_carries_model_and_stage_options():
    from mofu.config import MofuConfig
    from mofu.routing import Resolver
    from tests.conftest import FakeBackend, TEST_CONFIG_DICT

    cfg_dict = {**TEST_CONFIG_DICT}
    cfg_dict["models"] = {**cfg_dict["models"]}
    cfg_dict["models"]["mofu/options"] = {
        "type": "fusion",
        "preset": "quality",
        "panel": [
            {
                "model": "test/alpha",
                "options": {"temperature": 1.0, "thinking": "high"},
            },
            "test/delta",
        ],
        "options": {
            "test/delta": {"temperature": 0.0, "reasoning_effort": "high"},
        },
        "stages": {
            "panel": {"top_p": 0.9},
            "synth": {"thinking": "medium"},
        },
        "judge": {
            "model": "judge:best",
            "options": {"temperature": 0.0},
        },
        "synthesizer": {
            "model": "channel:alpha",
            "temperature": 0.2,
        },
    }

    plan = Resolver(MofuConfig.model_validate(cfg_dict), FakeBackend()).resolve("mofu/options")

    assert plan.panel == ["test/alpha", "test/delta"]
    assert plan.panel_options == [
        {"temperature": 1.0, "thinking": "high"},
        {"temperature": 0.0, "reasoning_effort": "high"},
    ]
    assert plan.stage_options["panel"] == {"top_p": 0.9}
    assert plan.stage_options["synth"] == {"thinking": "medium"}
    assert plan.judge_options == {"temperature": 0.0}
    assert plan.synthesizer_options == {"temperature": 0.2}
