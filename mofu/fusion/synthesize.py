"""Synthesis stage: produce the final user-facing answer."""

from __future__ import annotations

import time
from dataclasses import dataclass

from mofu.fusion.panel import PanelOutput
from mofu.fusion.prompts import build_synthesis_messages
from mofu.providers.base import LLMBackend, empty_usage


@dataclass
class SynthResult:
    model: str
    ok: bool
    content: str | None
    usage: dict
    latency_ms: int
    error: str | None = None


async def run_synthesis(
    backend: LLMBackend,
    synth_model: str,
    task_text: str,
    successes: list[PanelOutput],
    judge_text: str | None,
    *,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> SynthResult:
    candidates = [(p.label, p.content or "") for p in successes]
    messages = build_synthesis_messages(task_text, candidates, judge_text)
    start = time.perf_counter()
    try:
        result = await backend.complete(
            synth_model,
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = int((time.perf_counter() - start) * 1000)
        return SynthResult(
            synth_model, ok=False, content=None, usage=empty_usage(),
            latency_ms=elapsed, error=str(exc) or type(exc).__name__,
        )
    elapsed = int((time.perf_counter() - start) * 1000)
    content = (result.content or "").strip()
    if not content:
        return SynthResult(
            synth_model, ok=False, content=None, usage=result.usage,
            latency_ms=elapsed, error="empty response",
        )
    return SynthResult(synth_model, ok=True, content=content, usage=result.usage, latency_ms=elapsed)
