"""Seed pricing data and a rough cost estimator.

Numbers are USD per million tokens (per-Mtok) and are *approximate seeds* — the
living registry is meant to refresh these. Missing entries simply yield a 0.0
estimate (Mofu never blocks on cost in v0.1).
"""

from __future__ import annotations

PRICING_FIELDS: tuple[str, ...] = (
    "input_per_mtok",
    "output_per_mtok",
    "reasoning_per_mtok",
    "cache_read_per_mtok",
    "cache_write_per_mtok",
    "per_request",
)


def empty_pricing() -> dict[str, float]:
    return {field: 0.0 for field in PRICING_FIELDS}


def pricing(input_per_mtok: float = 0.0, output_per_mtok: float = 0.0) -> dict[str, float]:
    p = empty_pricing()
    p["input_per_mtok"] = input_per_mtok
    p["output_per_mtok"] = output_per_mtok
    return p


def estimate_cost(price: dict[str, float], usage: dict[str, int]) -> float:
    """Rough cost estimate from a pricing dict + a usage dict."""
    if not price:
        return 0.0
    prompt = usage.get("prompt_tokens", 0) or 0
    completion = usage.get("completion_tokens", 0) or 0
    cost = (
        prompt / 1_000_000 * price.get("input_per_mtok", 0.0)
        + completion / 1_000_000 * price.get("output_per_mtok", 0.0)
        + price.get("per_request", 0.0)
    )
    return round(cost, 6)
