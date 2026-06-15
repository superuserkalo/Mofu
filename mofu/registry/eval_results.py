"""Placeholder for curated eval scores.

v0.1 ships no real evals — this module just defines the shape so routing and the
registry can consult scores later without a refactor. Populate ``EVAL_SCORES``
from a future eval harness keyed by concrete model id.
"""

from __future__ import annotations

EVAL_DIMENSIONS: tuple[str, ...] = (
    "coding_patch_quality",
    "debugging",
    "architecture_planning",
    "tool_use_readiness",
    "structured_output_reliability",
    "latency",
    "cost",
    "large_context_behavior",
    "code_review_quality",
    "security_review_quality",
    "local_model_performance",
)

# model id -> {dimension: score 0..1}
EVAL_SCORES: dict[str, dict[str, float]] = {}


def eval_score(model: str, dimension: str) -> float | None:
    return EVAL_SCORES.get(model, {}).get(dimension)
