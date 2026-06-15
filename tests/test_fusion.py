from __future__ import annotations

import pytest

from mofu.fusion.planner import AllPanelFailedError, run_fusion
from mofu.routing.resolver import Resolver
from tests.conftest import FakeBackend

MESSAGES = [{"role": "user", "content": "Write a function to dedupe a list."}]


def _plan(test_config, backend):
    return Resolver(test_config, backend).resolve("mofu/fusion")


async def test_fusion_happy_path(test_config):
    backend = FakeBackend()
    plan = _plan(test_config, backend)
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"
    assert result.content.startswith("FINAL")
    assert len(result.context.successes) == 3
    assert result.context.judge.parsed is True


async def test_one_panel_failure_still_completes(test_config):
    backend = FakeBackend(fail_models={"test/delta"})
    plan = _plan(test_config, backend)
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"
    assert len(result.context.successes) == 2
    assert any("panel models failed" in w for w in result.warnings)


async def test_all_panel_failure_raises(test_config):
    backend = FakeBackend(fail_models={"test/alpha", "test/gamma", "test/delta"})
    plan = _plan(test_config, backend)
    with pytest.raises(AllPanelFailedError):
        await run_fusion(backend, plan, MESSAGES)


async def test_judge_bad_json_still_synthesizes(test_config):
    backend = FakeBackend(judge_valid_json=False)
    plan = _plan(test_config, backend)
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"
    assert result.content.startswith("FINAL")
    assert result.context.judge.ok is True
    assert result.context.judge.parsed is False
    assert any("not valid JSON" in w for w in result.warnings)


async def test_synthesizer_failure_returns_best_panel(test_config):
    backend = FakeBackend(fail_stage="synth")
    plan = _plan(test_config, backend)
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "degraded"
    assert result.content.startswith("PANEL")
    assert any("Synthesizer failed" in w for w in result.warnings)
