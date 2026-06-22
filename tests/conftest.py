"""Shared test fixtures: a deterministic fake backend and a small test config."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import pytest

from mofu.config import MofuConfig
from mofu.backend import CompletionResult, LLMBackend

_JUDGE_JSON = json.dumps(
    {
        "consensus": ["use a hash map"],
        "contradictions": [],
        "unique_insights": [{"model": "Model A", "insight": "handle empty input"}],
        "risks_or_blind_spots": ["off-by-one"],
        "recommended_answer_plan": ["validate input", "use a dict", "return result"],
        "confidence": "high",
    }
)


def _stage(messages: list[dict]) -> str:
    system = ""
    if messages and messages[0].get("role") == "system":
        system = str(messages[0].get("content", ""))
    if "final author" in system:
        return "synth"
    if "best next action" in system:
        return "action_judge"
    if "technical judge" in system:
        return "judge"
    if "panel" in system:
        return "panel"
    return "direct"


class FakeBackend(LLMBackend):
    """A scripted backend. No network, fully deterministic."""

    def __init__(
        self,
        *,
        fail_models: set[str] | None = None,
        unavailable: set[str] | None = None,
        judge_valid_json: bool = True,
        fail_stage: str | None = None,
        panel_tool_calls: dict[str, list[dict]] | None = None,
        judge_pick_label: str | None = None,
    ) -> None:
        self.fail_models = fail_models or set()
        self.unavailable = unavailable or set()
        self.judge_valid_json = judge_valid_json
        self.fail_stage = fail_stage
        # model id -> tool_calls the panel member should return (action turn).
        self.panel_tool_calls = panel_tool_calls or {}
        # When set, an action-judge returns this label as the winning option.
        self.judge_pick_label = judge_pick_label
        self.calls: list[tuple[str, str]] = []  # (stage, model)
        self.seen_kwargs: list[dict] = []  # kwargs of every complete() call

    def _content(self, model: str, messages: list[dict]) -> str:
        stage = _stage(messages)
        if stage == "action_judge":
            return json.dumps({"choice": self.judge_pick_label or "A"})
        if stage == "judge":
            return _JUDGE_JSON if self.judge_valid_json else "not json at all, sorry"
        if stage == "synth":
            return "FINAL: synthesized answer combining the panel."
        if stage == "panel":
            return f"PANEL[{model}]: here is my independent solution."
        return f"DIRECT[{model}]: answer."

    async def complete(
        self, model: str, messages: list[dict], **kwargs: Any
    ) -> CompletionResult:
        stage = _stage(messages)
        self.calls.append((stage, model))
        self.seen_kwargs.append(kwargs)
        if model in self.fail_models or stage == self.fail_stage:
            raise RuntimeError(f"simulated failure for {model} ({stage})")
        if stage == "panel" and model in self.panel_tool_calls:
            return CompletionResult(
                content="", model=model, finish_reason="tool_calls",
                tool_calls=self.panel_tool_calls[model],
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )
        return CompletionResult(
            content=self._content(model, messages),
            model=model,
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    async def stream(
        self, model: str, messages: list[dict], **kwargs: Any
    ) -> AsyncIterator[str]:
        stage = _stage(messages)
        self.calls.append((f"stream:{stage}", model))
        if model in self.fail_models or stage == self.fail_stage:
            raise RuntimeError(f"simulated stream failure for {model}")
        for token in self._content(model, messages).split(" "):
            yield token + " "

    def keys_present(self, model: str) -> bool:
        return model not in self.unavailable


TEST_CONFIG_DICT = {
    "server": {"host": "127.0.0.1", "port": 8799, "api_key": "mofu-local"},
    "channels": {
        "alpha": {"strategy": "latest_best_available", "candidates": ["test/alpha", "test/alpha2"]},
        "beta": {"strategy": "latest_fast_available", "candidates": ["test/beta"]},
        "gamma": {"strategy": "best_recent_coding_eval", "candidates": ["test/gamma"]},
    },
    "models": {
        "mofu/fast": {"type": "direct", "model": "channel:beta"},
        "mofu/fusion": {
            "type": "fusion",
            "preset": "quality",
            "panel": ["channel:alpha", "channel:gamma", "test/delta"],
            "judge": "judge:best",
            "synthesizer": "channel:alpha",
            "max_panel_tokens": 1024,
            "max_final_tokens": 2048,
            "timeout_seconds": 30,
        },
        "mofu/fusion-budget": {
            "type": "fusion",
            "preset": "budget",
            "panel": ["channel:alpha", "channel:beta", "channel:gamma"],
            "judge": "judge:cheap",
            "synthesizer": "channel:beta",
        },
    },
    "judges": {
        "judge:best": {"model": "channel:gamma", "use_for": ["hard"]},
        "judge:cheap": {"model": "channel:beta", "use_for": ["routing"]},
    },
}


@pytest.fixture
def test_config() -> MofuConfig:
    return MofuConfig.model_validate(TEST_CONFIG_DICT)


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()
