"""The Fusion engine: panel -> judge -> synthesis.

Read top to bottom — it follows the pipeline: the judge schema, the prompts, then
each stage (panel, judge, synthesis), then the planner that orchestrates them.

Failure ladder (graceful degradation):
  * one panel model fails        -> continue with the others
  * all panel models fail        -> raise AllPanelFailedError
  * judge fails / bad JSON       -> synthesize from raw panel outputs
  * synthesizer fails            -> return best panel answer + warning
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from pydantic import BaseModel, Field

from mofu.backend import LLMBackend, empty_usage
from mofu.routing import FusionPlan, HealthTracker, classify_error

DEFAULT_TEMPERATURE = 0.2
_MANAGED_OPTION_KEYS = {"max_tokens", "temperature", "timeout"}


def _merge_options(*options: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for opt in options:
        if opt:
            merged.update({k: v for k, v in opt.items() if v is not None})
    return merged


def _stage_options(plan: FusionPlan, *names: str) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for name in names:
        merged.update(plan.stage_options.get(name, {}))
    return merged


def _call_kwargs(
    *, max_tokens: int, temperature: float, timeout: float,
    options: dict[str, Any] | None = None, extra: dict[str, Any] | None = None,
) -> tuple[int, float, float, dict[str, Any]]:
    opts = _merge_options(options)
    call_max_tokens = int(opts.pop("max_tokens", max_tokens))
    call_temperature = float(opts.pop("temperature", temperature))
    call_timeout = float(opts.pop("timeout", timeout))
    call_extra = {k: v for k, v in opts.items() if k not in _MANAGED_OPTION_KEYS}
    call_extra.update(extra or {})
    return call_max_tokens, call_temperature, call_timeout, call_extra


# --- Judge schema ----------------------------------------------------------
class Position(BaseModel):
    model: str = ""
    claim: str = ""


class Contradiction(BaseModel):
    topic: str = ""
    positions: list[Position] = Field(default_factory=list)


class UniqueInsight(BaseModel):
    model: str = ""
    insight: str = ""


class JudgeAnalysis(BaseModel):
    consensus: list[str] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    unique_insights: list[UniqueInsight] = Field(default_factory=list)
    risks_or_blind_spots: list[str] = Field(default_factory=list)
    recommended_answer_plan: list[str] = Field(default_factory=list)
    confidence: str = "medium"


_JUDGE_JSON_SCHEMA = """\
{
  "consensus": ["..."],
  "contradictions": [
    { "topic": "...", "positions": [ { "model": "...", "claim": "..." } ] }
  ],
  "unique_insights": [ { "model": "...", "insight": "..." } ],
  "risks_or_blind_spots": ["..."],
  "recommended_answer_plan": ["..."],
  "confidence": "low | medium | high"
}"""


# --- Prompts ---------------------------------------------------------------
PANEL_SYSTEM = (
    "You are one of several expert models independently solving the same task. "
    "Solve the user's request directly and completely on your own. Be explicit "
    "about your assumptions, edge cases, risks, and anything you are uncertain "
    "about. For coding tasks, give practical, working implementation details and "
    "real code. Do not mention that you are part of a panel."
)

JUDGE_SYSTEM = (
    "You are a meticulous technical judge. You are given a task and several "
    "candidate answers from different AI models. Compare them carefully. "
    "Identify points of consensus, genuine contradictions, unique insights, "
    "blind spots, and risks. Pay special attention to subtle correctness bugs "
    "and security issues. Do NOT write the final user-facing answer.\n\n"
    "Respond with ONLY a single JSON object, no prose, matching this schema:\n"
    f"{_JUDGE_JSON_SCHEMA}"
)

SYNTH_SYSTEM = (
    "You are the final author. Using the user's original request, the candidate "
    "answers, and the judge's analysis, write the single best final answer. "
    "Prioritize correctness and practicality. Resolve contradictions sensibly, "
    "incorporate the strongest unique insights, and avoid the noted blind spots "
    "and risks. Do not mention the panel, the judge, or that multiple models "
    "were involved unless the user explicitly asked."
)


def render_conversation(messages: list[dict]) -> str:
    """Render the OpenAI messages list into plain text for judge/synth context."""
    lines: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).upper()
        content = msg.get("content") or ""  # None (e.g. tool-call turns) -> ""
        if isinstance(content, list):  # multimodal content parts -> text only
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        lines.append(f"[{role}]\n{content}")
    return "\n\n".join(lines)


def build_panel_messages(messages: list[dict]) -> list[dict]:
    return [{"role": "system", "content": PANEL_SYSTEM}, *messages]


def _format_candidates(candidates: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"=== {label} ===\n{content}" for label, content in candidates)


def build_judge_messages(task_text: str, candidates: list[tuple[str, str]]) -> list[dict]:
    user = (
        f"TASK:\n{task_text}\n\n"
        f"CANDIDATE ANSWERS:\n{_format_candidates(candidates)}\n\n"
        "Compare the candidate answers and respond with ONLY the JSON object."
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def build_synthesis_messages(
    task_text: str, candidates: list[tuple[str, str]], judge_text: str | None,
) -> list[dict]:
    parts = ["ORIGINAL REQUEST:", task_text, "", "CANDIDATE ANSWERS:", _format_candidates(candidates)]
    if judge_text:
        parts += ["", "JUDGE ANALYSIS:", judge_text]
    parts += ["", "Write the best possible final answer to the original request now."]
    return [{"role": "system", "content": SYNTH_SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


# --- Panel stage -----------------------------------------------------------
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
    tool_calls: list[dict] | None = None


async def _run_panel_one(
    backend: LLMBackend, index: int, model: str, messages: list[dict],
    *, max_tokens: int, temperature: float, timeout: float,
    options: dict[str, Any] | None = None, extra: dict | None = None,
) -> PanelOutput:
    label = label_for(index)
    start = time.perf_counter()
    try:
        call_max_tokens, call_temperature, call_timeout, call_extra = _call_kwargs(
            max_tokens=max_tokens, temperature=temperature, timeout=timeout,
            options=options, extra=extra,
        )
        result = await asyncio.wait_for(
            backend.complete(
                model, messages, max_tokens=call_max_tokens,
                temperature=call_temperature, timeout=call_timeout, **call_extra,
            ),
            timeout=call_timeout + 5,
        )
        elapsed = int((time.perf_counter() - start) * 1000)
        content = (result.content or "").strip()
        # A proposed tool call is a valid panel answer even with empty content.
        if result.tool_calls:
            return PanelOutput(label, model, True, content or None, elapsed, result.usage,
                               tool_calls=result.tool_calls)
        if not content:
            return PanelOutput(label, model, False, None, elapsed, result.usage,
                               error="empty response", error_reason="provider_error")
        return PanelOutput(label, model, True, content, elapsed, result.usage)
    except Exception as exc:  # noqa: BLE001 - one panel failing must not kill fusion
        elapsed = int((time.perf_counter() - start) * 1000)
        reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else classify_error(exc)
        return PanelOutput(label, model, False, None, elapsed,
                           error=str(exc) or type(exc).__name__, error_reason=reason)


async def run_panel(
    backend: LLMBackend, models: list[str], messages: list[dict],
    *, max_tokens: int, temperature: float, timeout: float,
    tools: list[dict] | None = None, tool_choice: Any | None = None,
    model_options: list[dict[str, Any]] | None = None,
    stage_options: dict[str, Any] | None = None,
    min_panel: float = 1.0, straggler_grace: float = 0.0,
) -> list[PanelOutput]:
    """Run panel models in parallel. Failures are captured, not raised.

    When the client supplied ``tools``, they are forwarded to each panel member so
    members can propose a tool call (an *action turn*). With ``min_panel`` below
    1.0, Mofu proceeds after enough successes and cancels pending stragglers."""
    panel_messages = build_panel_messages(messages)
    extra: dict[str, Any] = {}
    if tools is not None:
        extra["tools"] = tools
    if tool_choice is not None:
        extra["tool_choice"] = tool_choice
    resolved_model_options = model_options or []
    tasks: dict[asyncio.Task[PanelOutput], int] = {
        asyncio.create_task(
            _run_panel_one(
                backend, i, model, panel_messages,
                max_tokens=max_tokens, temperature=temperature, timeout=timeout,
                options=_merge_options(
                    stage_options,
                    resolved_model_options[i] if i < len(resolved_model_options) else {},
                ),
                extra=extra,
            )
        ): i
        for i, model in enumerate(models)
    }
    needed = _quorum_needed(len(models), min_panel)
    by_index: dict[int, PanelOutput] = {}
    successes = 0
    pending = set(tasks)

    while pending and successes < needed:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            out = task.result()
            by_index[tasks[task]] = out
            if out.ok:
                successes += 1

    if pending and straggler_grace > 0:
        done, pending = await asyncio.wait(pending, timeout=straggler_grace)
        for task in done:
            by_index[tasks[task]] = task.result()

    for task in pending:
        task.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    return [by_index[i] for i in sorted(by_index)]


def _quorum_needed(n: int, min_panel: float) -> int:
    """Return the number of successful panel members needed before proceeding."""
    floor = min(2, n)
    needed = max(floor, math.ceil(min_panel * n))
    return min(needed, n)


# --- Action selection (tool turns) -----------------------------------------
def _canonical_call(call: dict) -> tuple[str, str]:
    fn = call.get("function") or {}
    name = fn.get("name") or ""
    raw_args = fn.get("arguments") or ""
    try:
        parsed = json.loads(raw_args) if raw_args else {}
        args_key = json.dumps(parsed, sort_keys=True)
    except (json.JSONDecodeError, TypeError):
        args_key = raw_args.strip()
    return (name, args_key)


def canonical_key(tool_calls: list[dict] | None) -> str:
    """A stable key for a proposed action: tool name(s) + argument values,
    insensitive to JSON key ordering/whitespace. Equal keys = identical action."""
    return json.dumps([_canonical_call(c) for c in (tool_calls or [])])


def find_consensus(proposers: list[PanelOutput]) -> PanelOutput | None:
    """Return the highest-priority proposer whose action a strict majority of
    proposers share, or ``None`` if no action exceeds half the proposers.

    Panel order encodes priority, so the first member of the winning group wins.
    A single proposer trivially has consensus (the single-driver case)."""
    if not proposers:
        return None
    groups: dict[str, list[PanelOutput]] = {}
    for p in proposers:
        groups.setdefault(canonical_key(p.tool_calls), []).append(p)
    best = max(groups.values(), key=len)
    if len(best) * 2 > len(proposers):
        return best[0]
    return None


_OPTION_LABELS = [chr(ord("A") + i) for i in range(26)]

ACTION_JUDGE_SYSTEM = (
    "You are selecting the single best next action for a coding agent. You are "
    "given the task and several candidate tool calls, each proposed by a different "
    "model. Pick the one most likely to be correct, safe, and helpful right now. "
    'Respond with ONLY a JSON object: {"choice": "A"} where A is the option label.'
)


def render_tool_calls(tool_calls: list[dict] | None) -> str:
    lines = []
    for c in tool_calls or []:
        fn = c.get("function") or {}
        lines.append(f"{fn.get('name', '')}({fn.get('arguments', '')})")
    return "\n".join(lines)


def build_action_judge_messages(task_text: str, rendered: list[str]) -> list[dict]:
    options = "\n\n".join(
        f"=== Option {_OPTION_LABELS[i]} ===\n{text}" for i, text in enumerate(rendered)
    )
    user = (
        f"TASK:\n{task_text}\n\n"
        f"CANDIDATE ACTIONS:\n{options}\n\n"
        "Return ONLY the JSON object naming the best option."
    )
    return [{"role": "system", "content": ACTION_JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_action_choice(text: str, n: int) -> int | None:
    """Parse the judge's option label into a 0-based index, or ``None``."""
    candidate = ""
    extracted = _extract_json(text)
    if extracted:
        try:
            candidate = str(json.loads(extracted).get("choice", "")).strip().upper()
        except Exception:
            candidate = ""
    candidate = candidate.replace("OPTION", "").strip()
    for i in range(min(n, len(_OPTION_LABELS))):
        if candidate == _OPTION_LABELS[i]:
            return i
    up = text.upper()  # fallback: scan raw text for "OPTION X"
    for i in range(min(n, len(_OPTION_LABELS))):
        if f"OPTION {_OPTION_LABELS[i]}" in up:
            return i
    return None


@dataclass
class ActionResult:
    tool_calls: list[dict]
    model: str
    method: str  # "consensus" | "judge" | "fallback"
    judge: "JudgeResult | None" = None


async def select_action(
    backend: LLMBackend, judge_model: str | None, task_text: str,
    proposers: list[PanelOutput], *, max_tokens: int, timeout: float,
    options: dict[str, Any] | None = None,
) -> ActionResult:
    """Pick one proposed action verbatim. Consensus short-circuits the judge; a
    divergent turn asks the judge; a missing/failed judge falls back to the
    highest-priority proposer. ``proposers`` are successful panel members that
    returned tool calls, in priority order."""
    winner = find_consensus(proposers)
    if winner is not None:
        return ActionResult(winner.tool_calls or [], winner.model, "consensus")

    top = proposers[0]
    if not judge_model:
        return ActionResult(top.tool_calls or [], top.model, "fallback")

    rendered = [render_tool_calls(p.tool_calls) for p in proposers]
    messages = build_action_judge_messages(task_text, rendered)
    start = time.perf_counter()
    try:
        call_max_tokens, call_temperature, call_timeout, call_extra = _call_kwargs(
            max_tokens=max_tokens, temperature=0.0, timeout=timeout, options=options,
        )
        result = await backend.complete(
            judge_model, messages, max_tokens=call_max_tokens,
            temperature=call_temperature, timeout=call_timeout, **call_extra,
        )
    except Exception as exc:  # noqa: BLE001 - judge failing must not kill the turn
        elapsed = int((time.perf_counter() - start) * 1000)
        judge = JudgeResult(judge_model, ok=False, parsed=False, analysis=None, raw=None,
                            usage=empty_usage(), latency_ms=elapsed,
                            error=str(exc) or type(exc).__name__)
        return ActionResult(top.tool_calls or [], top.model, "fallback", judge=judge)
    elapsed = int((time.perf_counter() - start) * 1000)
    raw = (result.content or "").strip()
    idx = parse_action_choice(raw, len(proposers))
    judge = JudgeResult(judge_model, ok=True, parsed=idx is not None, analysis=None,
                        raw=raw, usage=result.usage, latency_ms=elapsed)
    if idx is None:
        return ActionResult(top.tool_calls or [], top.model, "fallback", judge=judge)
    picked = proposers[idx]
    return ActionResult(picked.tool_calls or [], picked.model, "judge", judge=judge)


# --- Judge stage -----------------------------------------------------------
@dataclass
class JudgeResult:
    model: str | None
    ok: bool        # call succeeded (regardless of JSON validity)
    parsed: bool    # JSON parsed into JudgeAnalysis
    analysis: JudgeAnalysis | None
    raw: str | None
    usage: dict
    latency_ms: int
    error: str | None = None


def _extract_json(text: str) -> str | None:
    """Best-effort extraction of a JSON object from model text."""
    s = text.strip()
    if s.startswith("```"):
        parts = s.split("```", 2)
        s = parts[1] if len(parts) > 1 else text
        if s.lstrip().lower().startswith("json"):
            s = s.lstrip()[4:]
        s = s.strip().rstrip("`").strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return s[start:end + 1]


def parse_judge(text: str) -> JudgeAnalysis | None:
    candidate = _extract_json(text)
    if candidate is None:
        return None
    try:
        return JudgeAnalysis.model_validate(json.loads(candidate))
    except Exception:
        return None


async def run_judge(
    backend: LLMBackend, judge_model: str, task_text: str, successes: list[PanelOutput],
    *, max_tokens: int, timeout: float, options: dict[str, Any] | None = None,
) -> JudgeResult:
    messages = build_judge_messages(task_text, [(p.label, p.content or "") for p in successes])
    start = time.perf_counter()
    try:
        call_max_tokens, call_temperature, call_timeout, call_extra = _call_kwargs(
            max_tokens=max_tokens, temperature=0.0, timeout=timeout, options=options,
        )
        result = await backend.complete(
            judge_model, messages, max_tokens=call_max_tokens,
            temperature=call_temperature, timeout=call_timeout, **call_extra,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = int((time.perf_counter() - start) * 1000)
        return JudgeResult(judge_model, ok=False, parsed=False, analysis=None, raw=None,
                           usage=empty_usage(), latency_ms=elapsed, error=str(exc) or type(exc).__name__)
    elapsed = int((time.perf_counter() - start) * 1000)
    raw = (result.content or "").strip()
    analysis = parse_judge(raw)
    return JudgeResult(judge_model, ok=True, parsed=analysis is not None,
                       analysis=analysis, raw=raw, usage=result.usage, latency_ms=elapsed)


# --- Synthesis stage -------------------------------------------------------
@dataclass
class SynthResult:
    model: str
    ok: bool
    content: str | None
    usage: dict
    latency_ms: int
    error: str | None = None


async def run_synthesis(
    backend: LLMBackend, synth_model: str, task_text: str,
    successes: list[PanelOutput], judge_text: str | None,
    *, max_tokens: int, temperature: float, timeout: float,
    options: dict[str, Any] | None = None,
) -> SynthResult:
    messages = build_synthesis_messages(
        task_text, [(p.label, p.content or "") for p in successes], judge_text
    )
    start = time.perf_counter()
    try:
        call_max_tokens, call_temperature, call_timeout, call_extra = _call_kwargs(
            max_tokens=max_tokens, temperature=temperature, timeout=timeout, options=options,
        )
        result = await backend.complete(
            synth_model, messages, max_tokens=call_max_tokens,
            temperature=call_temperature, timeout=call_timeout, **call_extra,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = int((time.perf_counter() - start) * 1000)
        return SynthResult(synth_model, ok=False, content=None, usage=empty_usage(),
                           latency_ms=elapsed, error=str(exc) or type(exc).__name__)
    elapsed = int((time.perf_counter() - start) * 1000)
    content = (result.content or "").strip()
    if not content:
        return SynthResult(synth_model, ok=False, content=None, usage=result.usage,
                           latency_ms=elapsed, error="empty response")
    return SynthResult(synth_model, ok=True, content=content, usage=result.usage, latency_ms=elapsed)


# --- Planner ---------------------------------------------------------------
class AllPanelFailedError(Exception):
    """Every panel model failed; the request cannot be completed."""


class FusionTimeoutError(Exception):
    """The whole fusion pipeline exceeded the configured global wall-clock cap."""


@dataclass
class FusionContext:
    plan: FusionPlan
    task_text: str
    panel_outputs: list[PanelOutput]
    successes: list[PanelOutput]
    judge: JudgeResult | None
    judge_text: str | None
    warnings: list[str] = field(default_factory=list)
    action: ActionResult | None = None  # set on tool/action turns


@dataclass
class FusionResult:
    content: str
    context: FusionContext
    synth: SynthResult | None
    usage: dict
    warnings: list[str]
    final_status: str  # "ok" | "degraded"
    tool_calls: list[dict] | None = None

    @property
    def synthesizer_model(self) -> str | None:
        if self.context.action is not None:
            return self.context.action.model
        return self.synth.model if self.synth else None


def _judge_text(judge: JudgeResult | None) -> str | None:
    if judge is None or not judge.ok:
        return None
    if judge.parsed and judge.analysis is not None:
        return json.dumps(judge.analysis.model_dump(), indent=2)
    return judge.raw


async def prepare_fusion(
    backend: LLMBackend, plan: FusionPlan, messages: list[dict],
    *, temperature: float | None = None, health: HealthTracker | None = None,
    tools: list[dict] | None = None, tool_choice: Any | None = None,
) -> FusionContext:
    """Run the panel, then either select an action (tool turn) or run the judge
    (answer turn). Raises :class:`AllPanelFailedError` if no panel member produced
    an answer."""
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature
    task_text = render_conversation(messages)
    warnings: list[str] = []

    panel_outputs = await run_panel(
        backend, plan.panel, messages,
        max_tokens=plan.max_panel_tokens, temperature=temp, timeout=plan.timeout_seconds,
        tools=tools, tool_choice=tool_choice,
        model_options=plan.panel_options,
        stage_options=_stage_options(plan, "panel"),
        min_panel=plan.min_panel, straggler_grace=plan.straggler_grace_seconds,
    )
    if health:
        for p in panel_outputs:
            (health.record_success(p.model) if p.ok
             else health.record_failure(p.model, p.error_reason or "provider_error"))

    successes = [p for p in panel_outputs if p.ok]
    if not successes:
        raise AllPanelFailedError(
            "All panel models failed: " + "; ".join(f"{p.model} ({p.error})" for p in panel_outputs)
        )
    if len(successes) < len(panel_outputs):
        warnings.append(
            f"{len(panel_outputs) - len(successes)} of {len(panel_outputs)} "
            "panel models failed; continued with the rest."
        )

    # Action turn: at least one member proposed a tool call -> select one verbatim.
    proposers = [p for p in successes if p.tool_calls]
    if proposers:
        action = await select_action(
            backend, plan.judge, task_text, proposers,
            max_tokens=min(plan.max_panel_tokens, 2048), timeout=plan.timeout_seconds,
            options=_merge_options(
                _stage_options(plan, "judge", "action_judge"),
                plan.judge_options,
            ),
        )
        if health and action.judge and action.judge.model:
            (health.record_success if action.judge.ok else health.record_failure)(action.judge.model)
        if action.method == "fallback" and plan.judge:
            warnings.append("Action judge failed; used the best panel proposal.")
        return FusionContext(
            plan=plan, task_text=task_text, panel_outputs=panel_outputs,
            successes=successes, judge=None, judge_text=None, warnings=warnings, action=action,
        )

    judge: JudgeResult | None = None
    if plan.output == "synthesize" and plan.judge:
        judge = await run_judge(
            backend, plan.judge, task_text, successes,
            max_tokens=min(plan.max_panel_tokens, 2048), timeout=plan.timeout_seconds,
            options=_merge_options(_stage_options(plan, "judge"), plan.judge_options),
        )
        if health and judge.model:
            (health.record_success if judge.ok else health.record_failure)(judge.model)
        if not judge.ok:
            warnings.append("Judge call failed; synthesizing from raw panel outputs.")
        elif not judge.parsed:
            warnings.append("Judge output was not valid JSON; used raw judge text.")

    return FusionContext(
        plan=plan, task_text=task_text, panel_outputs=panel_outputs,
        successes=successes, judge=judge, judge_text=_judge_text(judge), warnings=warnings,
    )


async def run_fusion(
    backend: LLMBackend, plan: FusionPlan, messages: list[dict],
    *, temperature: float | None = None, health: HealthTracker | None = None,
    tools: list[dict] | None = None, tool_choice: Any | None = None,
) -> FusionResult:
    """Run a fusion request. If ``plan.request_timeout_seconds`` is set, the whole
    panel+judge+synth pipeline is bounded by that wall-clock cap (a ceiling that
    only fires on a runaway; it never adds latency to a normal request)."""
    coro = _run_fusion(
        backend, plan, messages, temperature=temperature, health=health,
        tools=tools, tool_choice=tool_choice,
    )
    if not plan.request_timeout_seconds:
        return await coro
    try:
        return await asyncio.wait_for(coro, timeout=plan.request_timeout_seconds)
    except asyncio.TimeoutError:
        raise FusionTimeoutError(
            f"Fusion exceeded the {plan.request_timeout_seconds}s request cap "
            f"for {plan.virtual_model}."
        )


async def _run_fusion(
    backend: LLMBackend, plan: FusionPlan, messages: list[dict],
    *, temperature: float | None = None, health: HealthTracker | None = None,
    tools: list[dict] | None = None, tool_choice: Any | None = None,
) -> FusionResult:
    ctx = await prepare_fusion(
        backend, plan, messages, temperature=temperature, health=health,
        tools=tools, tool_choice=tool_choice,
    )
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature

    # Action turn: return the selected tool call verbatim, no synthesis.
    if ctx.action is not None:
        degraded = bool(plan.judge) and ctx.action.method == "fallback"
        return FusionResult(
            content="", context=ctx, synth=None, usage=empty_usage(),
            warnings=list(ctx.warnings), final_status="degraded" if degraded else "ok",
            tool_calls=ctx.action.tool_calls,
        )

    # pick: no authoring — return the highest-priority panel member verbatim.
    if plan.output == "pick":
        best = ctx.successes[0]
        return FusionResult(
            content=best.content or "", context=ctx, synth=None,
            usage=best.usage or empty_usage(), warnings=list(ctx.warnings),
            final_status="ok",
        )

    synth = await run_synthesis(
        backend, plan.synthesizer or ctx.successes[0].model, ctx.task_text,
        ctx.successes, ctx.judge_text,
        max_tokens=plan.max_final_tokens, temperature=temp, timeout=plan.timeout_seconds,
        options=_merge_options(
            _stage_options(plan, "synth", "synthesizer"),
            plan.synthesizer_options,
        ),
    )
    if health:
        (health.record_success if synth.ok else health.record_failure)(synth.model)

    warnings = list(ctx.warnings)
    if synth.ok and synth.content:
        return FusionResult(content=synth.content, context=ctx, synth=synth,
                            usage=synth.usage, warnings=warnings, final_status="ok")

    # Synthesizer failed -> return the best available panel answer.
    warnings.append(f"Synthesizer failed ({synth.error}); returned best panel answer.")
    best = ctx.successes[0]
    return FusionResult(content=best.content or "", context=ctx, synth=synth,
                        usage=best.usage or empty_usage(), warnings=warnings, final_status="degraded")


async def stream_synthesis(
    backend: LLMBackend, plan: FusionPlan, ctx: FusionContext,
    *, temperature: float | None = None, health: HealthTracker | None = None,
) -> AsyncIterator[str]:
    """Stream synthesis tokens for an already-prepared context. Callers should run
    :func:`prepare_fusion` first so an all-panel failure surfaces as a normal error
    *before* any streaming response is committed."""
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature
    synth_messages = build_synthesis_messages(
        ctx.task_text, [(p.label, p.content or "") for p in ctx.successes], ctx.judge_text
    )
    synth_model = plan.synthesizer or ctx.successes[0].model
    emitted = False
    try:
        call_max_tokens, call_temperature, call_timeout, call_extra = _call_kwargs(
            max_tokens=plan.max_final_tokens, temperature=temp, timeout=plan.timeout_seconds,
            options=_merge_options(
                _stage_options(plan, "synth", "synthesizer"),
                plan.synthesizer_options,
            ),
        )
        async for delta in backend.stream(
            synth_model, synth_messages,
            max_tokens=call_max_tokens, temperature=call_temperature,
            timeout=call_timeout, **call_extra,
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
    backend: LLMBackend, plan: FusionPlan, messages: list[dict],
    *, temperature: float | None = None, health: HealthTracker | None = None,
) -> AsyncIterator[str]:
    """Run panel + judge non-streaming, then stream synthesis. Prefer
    ``prepare_fusion`` + ``stream_synthesis`` when the all-panel failure must land
    before a streaming HTTP response is committed."""
    ctx = await prepare_fusion(backend, plan, messages, temperature=temperature, health=health)
    async for delta in stream_synthesis(backend, plan, ctx, temperature=temperature, health=health):
        yield delta
