"""Fusion over tools: panels receive client tools, propose tool calls, and an
action turn selects one verbatim instead of synthesizing prose."""

from __future__ import annotations

from fastapi.testclient import TestClient

import asyncio

import pytest

from mofu.fusion import (
    FusionTimeoutError,
    PanelOutput,
    _quorum_needed,
    canonical_key,
    find_consensus,
    run_fusion,
    run_panel,
    select_action,
)
from mofu.routing import Resolver
from mofu.server import create_app
from tests.conftest import FakeBackend

MESSAGES = [{"role": "user", "content": "read main.py then fix the bug"}]
TOOLS = [{"type": "function", "function": {"name": "read_file"}}]

READ_MAIN = [{
    "id": "call_a", "type": "function",
    "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
}]


async def test_panel_member_returning_tool_calls_is_success():
    backend = FakeBackend(panel_tool_calls={"test/alpha": READ_MAIN})
    outputs = await run_panel(
        backend, ["test/alpha"], MESSAGES,
        max_tokens=128, temperature=0.2, timeout=30,
    )
    out = outputs[0]
    assert out.ok is True
    assert out.tool_calls == READ_MAIN


async def test_run_panel_forwards_client_tools():
    backend = FakeBackend()
    await run_panel(
        backend, ["test/alpha"], MESSAGES,
        max_tokens=128, temperature=0.2, timeout=30, tools=TOOLS,
    )
    assert backend.seen_kwargs
    assert backend.seen_kwargs[0].get("tools") == TOOLS


# --- action selection: canonicalization + consensus ------------------------
def _proposer(label: str, model: str, calls: list[dict]) -> PanelOutput:
    return PanelOutput(label, model, ok=True, content=None, latency_ms=1, tool_calls=calls)


def _call(name: str, args: str) -> list[dict]:
    return [{"id": "x", "type": "function", "function": {"name": name, "arguments": args}}]


def test_canonical_key_ignores_arg_key_order():
    a = _call("edit", '{"path": "a.py", "text": "x"}')
    b = _call("edit", '{"text": "x", "path": "a.py"}')
    assert canonical_key(a) == canonical_key(b)


def test_canonical_key_differs_on_different_args():
    assert canonical_key(_call("read_file", '{"path": "a.py"}')) != canonical_key(
        _call("read_file", '{"path": "b.py"}')
    )


def test_consensus_single_proposer():
    p = _proposer("A", "test/alpha", _call("read_file", '{"path": "main.py"}'))
    assert find_consensus([p]) is p


def test_consensus_two_identical_returns_first():
    a = _proposer("A", "test/alpha", _call("read_file", '{"path": "main.py"}'))
    b = _proposer("B", "test/gamma", _call("read_file", '{"path": "main.py"}'))
    assert find_consensus([a, b]) is a


def test_no_consensus_when_two_differ():
    a = _proposer("A", "test/alpha", _call("read_file", '{"path": "main.py"}'))
    b = _proposer("B", "test/gamma", _call("run_bash", '{"cmd": "pytest"}'))
    assert find_consensus([a, b]) is None


def test_consensus_majority_of_three():
    a = _proposer("A", "test/alpha", _call("read_file", '{"path": "main.py"}'))
    b = _proposer("B", "test/gamma", _call("read_file", '{"path": "main.py"}'))
    c = _proposer("C", "test/delta", _call("run_bash", '{"cmd": "ls"}'))
    assert find_consensus([a, b, c]) is a


def test_no_consensus_three_way_split():
    a = _proposer("A", "test/alpha", _call("read_file", '{"path": "a.py"}'))
    b = _proposer("B", "test/gamma", _call("read_file", '{"path": "b.py"}'))
    c = _proposer("C", "test/delta", _call("run_bash", '{"cmd": "ls"}'))
    assert find_consensus([a, b, c]) is None


# --- action selection: judge tiebreak --------------------------------------
def _agree():
    a = _proposer("A", "test/alpha", _call("read_file", '{"path": "main.py"}'))
    b = _proposer("B", "test/gamma", _call("read_file", '{"path": "main.py"}'))
    return a, b


def _diverge():
    a = _proposer("A", "test/alpha", _call("read_file", '{"path": "a.py"}'))
    b = _proposer("B", "test/gamma", _call("run_bash", '{"cmd": "pytest"}'))
    return a, b


async def test_action_consensus_skips_judge():
    backend = FakeBackend()
    a, b = _agree()
    res = await select_action(backend, "test/gamma", "task", [a, b], max_tokens=256, timeout=30)
    assert res.method == "consensus"
    assert res.tool_calls == a.tool_calls
    assert not any(stage == "action_judge" for stage, _ in backend.calls)


async def test_action_judge_breaks_tie():
    backend = FakeBackend(judge_pick_label="B")
    a, b = _diverge()
    res = await select_action(backend, "test/gamma", "task", [a, b], max_tokens=256, timeout=30)
    assert res.method == "judge"
    assert res.tool_calls == b.tool_calls
    assert any(stage == "action_judge" for stage, _ in backend.calls)


async def test_action_judge_failure_falls_back_to_top():
    backend = FakeBackend(fail_stage="action_judge")
    a, b = _diverge()
    res = await select_action(backend, "test/gamma", "task", [a, b], max_tokens=256, timeout=30)
    assert res.method == "fallback"
    assert res.tool_calls == a.tool_calls


async def test_action_no_judge_configured_uses_top():
    backend = FakeBackend()
    a, b = _diverge()
    res = await select_action(backend, None, "task", [a, b], max_tokens=256, timeout=30)
    assert res.method == "fallback"
    assert res.tool_calls == a.tool_calls


# --- planner + server integration ------------------------------------------
AUTH = {"Authorization": "Bearer mofu-local"}
ALL_PANEL_READ = {m: READ_MAIN for m in ("test/alpha", "test/gamma", "test/delta")}


def _fusion_plan(test_config, backend):
    return Resolver(test_config, backend).resolve("mofu/fusion")


async def test_run_fusion_action_turn_returns_tool_calls(test_config):
    backend = FakeBackend(panel_tool_calls=ALL_PANEL_READ)
    plan = _fusion_plan(test_config, backend)
    result = await run_fusion(backend, plan, MESSAGES, tools=TOOLS)
    assert result.final_status == "ok"
    assert result.content == ""
    assert result.tool_calls == READ_MAIN
    # consensus must skip the answer-synthesizer entirely
    assert not any(stage == "synth" for stage, _ in backend.calls)


async def test_run_fusion_answer_turn_still_synthesizes(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    result = await run_fusion(backend, plan, MESSAGES, tools=TOOLS)
    assert result.tool_calls is None
    assert result.content.startswith("FINAL")


def test_fusion_endpoint_action_turn_round_trip(test_config):
    backend = FakeBackend(panel_tool_calls=ALL_PANEL_READ)
    client = TestClient(create_app(test_config, backend=backend, trace_store=False))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "tools": TOOLS},
    )
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"] == READ_MAIN


class _SlowBackend(FakeBackend):
    def __init__(self, delay: float, **kw):
        super().__init__(**kw)
        self.delay = delay

    async def complete(self, model, messages, **kwargs):
        await asyncio.sleep(self.delay)
        return await super().complete(model, messages, **kwargs)


async def test_request_timeout_caps_runaway_fusion(test_config):
    backend = _SlowBackend(delay=0.2)
    plan = _fusion_plan(test_config, backend)
    plan.request_timeout_seconds = 0.05  # cap below a single stage's latency
    with pytest.raises(FusionTimeoutError):
        await run_fusion(backend, plan, MESSAGES)


async def test_no_request_timeout_completes(test_config):
    # Cap unset (None) => behaves exactly as before, no global deadline.
    backend = _SlowBackend(delay=0.01)
    plan = _fusion_plan(test_config, backend)
    assert plan.request_timeout_seconds is None
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"


def test_fusion_action_turn_meta_reports_consensus(test_config):
    backend = FakeBackend(panel_tool_calls=ALL_PANEL_READ)
    client = TestClient(create_app(test_config, backend=backend, trace_store=False))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "tools": TOOLS},
    )
    meta = resp.json()["mofu"]
    assert meta["turn"] == "action"
    assert meta["action_method"] == "consensus"


def test_fusion_action_turn_trace_written(test_config, tmp_path):
    from mofu.traces import TraceStore

    store = TraceStore(tmp_path / "traces.sqlite")
    backend = FakeBackend(panel_tool_calls=ALL_PANEL_READ)
    client = TestClient(create_app(test_config, backend=backend, trace_store=store))
    client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "tools": TOOLS},
    )
    traces = store.recent()
    assert len(traces) == 1
    assert traces[0]["mode"] == "fusion"
    assert traces[0]["final_status"] == "ok"


async def test_merged_mode_skips_judge_and_synthesizes(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    plan.output = "merged"
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"
    assert result.content.startswith("FINAL")          # synthesizer ran
    assert result.context.judge is None                # judge skipped
    assert not any(stage == "judge" for stage, _ in backend.calls)


async def test_pick_mode_returns_top_member_no_judge_no_synth(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    plan.output = "pick"
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"
    assert result.content.startswith("PANEL")          # a raw panel answer
    assert result.synth is None
    assert not any(stage in ("judge", "synth") for stage, _ in backend.calls)


async def test_synthesize_mode_unchanged(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    assert plan.output == "synthesize"
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.content.startswith("FINAL")
    assert result.context.judge is not None


def test_fusion_streaming_action_turn_emits_tool_calls(test_config):
    backend = FakeBackend(panel_tool_calls=ALL_PANEL_READ)
    client = TestClient(create_app(test_config, backend=backend, trace_store=False))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "tools": TOOLS, "stream": True},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "tool_calls" in resp.text
    assert "read_file" in resp.text
    assert "[DONE]" in resp.text


def test_pick_mode_streaming_emits_top_member(test_config):
    cfg = test_config.model_copy(deep=True)
    cfg.models["mofu/fusion"].output = "pick"
    backend = FakeBackend()
    client = TestClient(create_app(cfg, backend=backend, trace_store=False))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "stream": True},
    )
    assert resp.status_code == 200
    assert "PANEL" in resp.text
    assert "[DONE]" in resp.text
    assert not any(stage in ("judge", "synth", "stream:synth") for stage, _ in backend.calls)


def test_merged_mode_streaming_emits_synthesis(test_config):
    cfg = test_config.model_copy(deep=True)
    cfg.models["mofu/fusion"].output = "merged"
    backend = FakeBackend()
    client = TestClient(create_app(cfg, backend=backend, trace_store=False))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "stream": True},
    )
    assert resp.status_code == 200
    assert "FINAL" in resp.text
    assert "[DONE]" in resp.text
    assert not any(stage == "judge" for stage, _ in backend.calls)


class _PerModelSlow(FakeBackend):
    def __init__(self, delays, **kw):
        super().__init__(**kw)
        self.delays = delays

    async def complete(self, model, messages, **kwargs):
        await asyncio.sleep(self.delays.get(model, 0.0))
        return await super().complete(model, messages, **kwargs)


def test_quorum_needed_math():
    assert _quorum_needed(3, 1.0) == 3
    assert _quorum_needed(3, 0.66) == 2
    assert _quorum_needed(2, 0.5) == 2
    assert _quorum_needed(1, 0.5) == 1
    assert _quorum_needed(5, 0.6) == 3


async def test_run_panel_drops_slowest_straggler():
    models = ["test/a", "test/b", "test/c"]
    backend = _PerModelSlow({"test/c": 0.3})
    outs = await run_panel(
        backend, models, MESSAGES,
        max_tokens=64, temperature=0.2, timeout=30, min_panel=0.66,
    )
    got = [out.model for out in outs]
    assert "test/c" not in got
    assert got == ["test/a", "test/b"]


async def test_run_panel_full_when_min_panel_one():
    backend = _PerModelSlow({"test/c": 0.05})
    outs = await run_panel(
        backend, ["test/a", "test/b", "test/c"], MESSAGES,
        max_tokens=64, temperature=0.2, timeout=30,
    )
    assert [out.model for out in outs] == ["test/a", "test/b", "test/c"]


async def test_quorum_counts_successes_not_completions():
    backend = _PerModelSlow({"test/c": 0.2}, fail_models={"test/b"})
    outs = await run_panel(
        backend, ["test/a", "test/b", "test/c"], MESSAGES,
        max_tokens=64, temperature=0.2, timeout=30, min_panel=0.66,
    )
    ok = [out.model for out in outs if out.ok]
    assert set(ok) == {"test/a", "test/c"}


async def test_run_fusion_honors_plan_quorum(test_config):
    backend = _PerModelSlow({"test/delta": 0.3})
    plan = _fusion_plan(test_config, backend)
    plan.min_panel = 0.66
    result = await run_fusion(backend, plan, MESSAGES)
    panel_models = [p.model for p in result.context.panel_outputs]
    assert "test/delta" not in panel_models
    assert result.final_status == "ok"


async def test_run_fusion_applies_model_and_stage_options(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    plan.panel_options = [
        {"temperature": 1.0, "thinking": "high"},
        {"temperature": 0.0},
        {"reasoning_effort": "medium"},
    ]
    plan.stage_options = {
        "panel": {"top_p": 0.9},
        "judge": {"thinking": "max"},
        "synth": {"reasoning_effort": "high"},
    }
    plan.judge_options = {"temperature": 0.0}
    plan.synthesizer_options = {"temperature": 0.2}

    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"

    calls = {
        (stage, model): kwargs
        for (stage, model), kwargs in zip(backend.calls, backend.seen_kwargs)
    }
    assert calls[("panel", "test/alpha")]["temperature"] == 1.0
    assert calls[("panel", "test/alpha")]["thinking"] == "high"
    assert calls[("panel", "test/alpha")]["top_p"] == 0.9
    assert calls[("panel", "test/gamma")]["temperature"] == 0.0
    assert calls[("panel", "test/delta")]["reasoning_effort"] == "medium"
    assert calls[("judge", "test/gamma")]["temperature"] == 0.0
    assert calls[("judge", "test/gamma")]["thinking"] == "max"
    assert calls[("synth", "test/alpha")]["temperature"] == 0.2
    assert calls[("synth", "test/alpha")]["reasoning_effort"] == "high"
