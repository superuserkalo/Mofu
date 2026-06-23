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


def test_budget_preset_trims_panel(test_config):
    resolver = Resolver(test_config, FakeBackend())
    plan = resolver.resolve("mofu/fusion-budget")
    assert isinstance(plan, FusionPlan)
    assert len(plan.panel) == 2  # budget preset caps at 2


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
