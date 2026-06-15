"""Panel stage: run panel models independently, in parallel, fault-tolerant."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from mofu.fusion.prompts import build_panel_messages
from mofu.providers.base import LLMBackend, empty_usage
from mofu.routing.fallbacks import classify_error

# Labels keep judge comparison provider-agnostic (reduces brand bias).
_LABELS = [f"Model {chr(ord('A') + i)}" for i in range(26)]


def label_for(index: int) -> str:
    return _LABELS[index] if index < len(_LABELS) else f"Model {index + 1}"


@dataclass
class PanelOutput:
    label: str
    model: str
    ok: bool
    content: str | None
    latency_ms: int
    usage: dict = field(default_factory=empty_usage)
    error: str | None = None
    error_reason: str | None = None


async def _run_one(
    backend: LLMBackend,
    index: int,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> PanelOutput:
    label = label_for(index)
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            backend.complete(
                model,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
            ),
            timeout=timeout + 5,
        )
        elapsed = int((time.perf_counter() - start) * 1000)
        content = (result.content or "").strip()
        if not content:
            return PanelOutput(
                label, model, False, None, elapsed, result.usage,
                error="empty response", error_reason="provider_error",
            )
        return PanelOutput(label, model, True, content, elapsed, result.usage)
    except Exception as exc:  # noqa: BLE001 - one panel failing must not kill fusion
        elapsed = int((time.perf_counter() - start) * 1000)
        reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else classify_error(exc)
        return PanelOutput(
            label, model, False, None, elapsed,
            error=str(exc) or type(exc).__name__, error_reason=reason,
        )


async def run_panel(
    backend: LLMBackend,
    models: list[str],
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> list[PanelOutput]:
    """Run every panel model in parallel. Failures are captured, not raised."""
    panel_messages = build_panel_messages(messages)
    tasks = [
        _run_one(
            backend, i, model, panel_messages,
            max_tokens=max_tokens, temperature=temperature, timeout=timeout,
        )
        for i, model in enumerate(models)
    ]
    return list(await asyncio.gather(*tasks))
