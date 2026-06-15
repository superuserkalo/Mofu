"""Judge stage: compare panel outputs and emit structured analysis.

Robust by design: if the judge call fails or returns malformed JSON, we keep
whatever raw text we have and let synthesis proceed. The judge never fails the
whole request.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from mofu.fusion.panel import PanelOutput
from mofu.fusion.prompts import build_judge_messages
from mofu.fusion.schemas import JudgeAnalysis
from mofu.providers.base import LLMBackend, empty_usage


@dataclass
class JudgeResult:
    model: str | None
    ok: bool                      # call succeeded (regardless of JSON validity)
    parsed: bool                  # JSON parsed into JudgeAnalysis
    analysis: JudgeAnalysis | None
    raw: str | None
    usage: dict
    latency_ms: int
    error: str | None = None


def _extract_json(text: str) -> str | None:
    """Best-effort extraction of a JSON object from model text."""
    s = text.strip()
    if s.startswith("```"):
        # strip a ```json ... ``` fence
        s = s.split("```", 2)
        s = s[1] if len(s) > 1 else text
        if s.lstrip().lower().startswith("json"):
            s = s.lstrip()[4:]
        s = s.strip().rstrip("`").strip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return s[start : end + 1]


def parse_judge(text: str) -> JudgeAnalysis | None:
    candidate = _extract_json(text)
    if candidate is None:
        return None
    try:
        data = json.loads(candidate)
        return JudgeAnalysis.model_validate(data)
    except Exception:
        return None


async def run_judge(
    backend: LLMBackend,
    judge_model: str,
    task_text: str,
    successes: list[PanelOutput],
    *,
    max_tokens: int,
    timeout: float,
) -> JudgeResult:
    candidates = [(p.label, p.content or "") for p in successes]
    messages = build_judge_messages(task_text, candidates)
    start = time.perf_counter()
    try:
        result = await backend.complete(
            judge_model,
            messages,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = int((time.perf_counter() - start) * 1000)
        return JudgeResult(
            judge_model, ok=False, parsed=False, analysis=None, raw=None,
            usage=empty_usage(), latency_ms=elapsed, error=str(exc) or type(exc).__name__,
        )
    elapsed = int((time.perf_counter() - start) * 1000)
    raw = (result.content or "").strip()
    analysis = parse_judge(raw)
    return JudgeResult(
        judge_model, ok=True, parsed=analysis is not None,
        analysis=analysis, raw=raw, usage=result.usage, latency_ms=elapsed,
    )
