"""Fusion planner: orchestrate panel -> judge -> synthesis with graceful
degradation.

Failure ladder (per spec):
  * one panel model fails        -> continue with the others
  * all panel models fail        -> raise (request cannot complete)
  * judge fails / bad JSON       -> synthesize from raw panel outputs
  * synthesizer fails            -> return best panel answer + warning
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import AsyncIterator

from mofu.fusion.judge import JudgeResult, run_judge
from mofu.fusion.panel import PanelOutput, run_panel
from mofu.fusion.prompts import build_synthesis_messages, render_conversation
from mofu.fusion.synthesize import SynthResult, run_synthesis
from mofu.providers.base import LLMBackend, empty_usage
from mofu.routing.fallbacks import HealthTracker
from mofu.routing.resolver import FusionPlan

DEFAULT_TEMPERATURE = 0.2


class AllPanelFailedError(Exception):
    """Every panel model failed; the request cannot be completed."""


@dataclass
class FusionContext:
    plan: FusionPlan
    task_text: str
    panel_outputs: list[PanelOutput]
    successes: list[PanelOutput]
    judge: JudgeResult | None
    judge_text: str | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class FusionResult:
    content: str
    context: FusionContext
    synth: SynthResult | None
    usage: dict
    warnings: list[str]
    final_status: str  # "ok" | "degraded"

    @property
    def synthesizer_model(self) -> str | None:
        return self.synth.model if self.synth else None


def _judge_text(judge: JudgeResult | None) -> str | None:
    if judge is None or not judge.ok:
        return None
    if judge.parsed and judge.analysis is not None:
        return json.dumps(judge.analysis.model_dump(), indent=2)
    return judge.raw


async def prepare_fusion(
    backend: LLMBackend,
    plan: FusionPlan,
    messages: list[dict],
    *,
    temperature: float | None = None,
    health: HealthTracker | None = None,
) -> FusionContext:
    """Run panel + judge. Raises :class:`AllPanelFailedError` if no panel
    member produced an answer."""
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature
    task_text = render_conversation(messages)
    warnings: list[str] = []

    panel_outputs = await run_panel(
        backend,
        plan.panel,
        messages,
        max_tokens=plan.max_panel_tokens,
        temperature=temp,
        timeout=plan.timeout_seconds,
    )
    if health:
        for p in panel_outputs:
            if p.ok:
                health.record_success(p.model)
            else:
                health.record_failure(p.model, p.error_reason or "provider_error")

    successes = [p for p in panel_outputs if p.ok]
    if not successes:
        raise AllPanelFailedError(
            "All panel models failed: "
            + "; ".join(f"{p.model} ({p.error})" for p in panel_outputs)
        )
    if len(successes) < len(panel_outputs):
        warnings.append(
            f"{len(panel_outputs) - len(successes)} of {len(panel_outputs)} "
            "panel models failed; continued with the rest."
        )

    judge: JudgeResult | None = None
    if plan.judge:
        judge = await run_judge(
            backend,
            plan.judge,
            task_text,
            successes,
            max_tokens=min(plan.max_panel_tokens, 2048),
            timeout=plan.timeout_seconds,
        )
        if health and judge.model:
            (health.record_success if judge.ok else health.record_failure)(judge.model)
        if not judge.ok:
            warnings.append("Judge call failed; synthesizing from raw panel outputs.")
        elif not judge.parsed:
            warnings.append("Judge output was not valid JSON; used raw judge text.")

    return FusionContext(
        plan=plan,
        task_text=task_text,
        panel_outputs=panel_outputs,
        successes=successes,
        judge=judge,
        judge_text=_judge_text(judge),
        warnings=warnings,
    )


async def run_fusion(
    backend: LLMBackend,
    plan: FusionPlan,
    messages: list[dict],
    *,
    temperature: float | None = None,
    health: HealthTracker | None = None,
) -> FusionResult:
    ctx = await prepare_fusion(
        backend, plan, messages, temperature=temperature, health=health
    )
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature

    synth = await run_synthesis(
        backend,
        plan.synthesizer or ctx.successes[0].model,
        ctx.task_text,
        ctx.successes,
        ctx.judge_text,
        max_tokens=plan.max_final_tokens,
        temperature=temp,
        timeout=plan.timeout_seconds,
    )
    if health:
        (health.record_success if synth.ok else health.record_failure)(synth.model)

    warnings = list(ctx.warnings)
    if synth.ok and synth.content:
        return FusionResult(
            content=synth.content,
            context=ctx,
            synth=synth,
            usage=synth.usage,
            warnings=warnings,
            final_status="ok",
        )

    # Synthesizer failed -> return the best available panel answer.
    warnings.append(
        f"Synthesizer failed ({synth.error}); returned best panel answer."
    )
    best = ctx.successes[0]
    return FusionResult(
        content=best.content or "",
        context=ctx,
        synth=synth,
        usage=best.usage or empty_usage(),
        warnings=warnings,
        final_status="degraded",
    )


async def stream_synthesis(
    backend: LLMBackend,
    plan: FusionPlan,
    ctx: FusionContext,
    *,
    temperature: float | None = None,
    health: HealthTracker | None = None,
) -> AsyncIterator[str]:
    """Stream synthesis tokens for an already-prepared fusion context.

    Falls back to the best panel answer if synthesis streaming fails. Callers
    should run :func:`prepare_fusion` first so that an all-panel failure surfaces
    as a normal error *before* any streaming response is committed.
    """
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature
    synth_messages = build_synthesis_messages(
        ctx.task_text,
        [(p.label, p.content or "") for p in ctx.successes],
        ctx.judge_text,
    )
    synth_model = plan.synthesizer or ctx.successes[0].model
    emitted = False
    try:
        async for delta in backend.stream(
            synth_model,
            synth_messages,
            max_tokens=plan.max_final_tokens,
            temperature=temp,
            timeout=plan.timeout_seconds,
        ):
            emitted = True
            yield delta
        if health:
            health.record_success(synth_model)
    except Exception:  # noqa: BLE001 - degrade to best panel answer
        if health:
            health.record_failure(synth_model)
        if not emitted:
            yield ctx.successes[0].content or ""


async def stream_fusion(
    backend: LLMBackend,
    plan: FusionPlan,
    messages: list[dict],
    *,
    temperature: float | None = None,
    health: HealthTracker | None = None,
) -> AsyncIterator[str]:
    """Run panel + judge non-streaming, then stream synthesis tokens.

    Note: an all-panel failure raises :class:`AllPanelFailedError` on first
    iteration. Prefer ``prepare_fusion`` + ``stream_synthesis`` when you need the
    failure to land before a streaming HTTP response is committed.
    """
    ctx = await prepare_fusion(
        backend, plan, messages, temperature=temperature, health=health
    )
    async for delta in stream_synthesis(
        backend, plan, ctx, temperature=temperature, health=health
    ):
        yield delta
