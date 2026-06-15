"""In-memory health tracking + simple fallback classification.

v0.1 keeps health state in process memory: a model that fails (esp. rate-limit)
gets a short cooldown and is skipped by channel selection until it expires.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

RATE_LIMIT_COOLDOWN_S = 60.0
ERROR_COOLDOWN_S = 15.0


def classify_error(exc: BaseException) -> str:
    """Bucket an exception into a fallback reason."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "ratelimit" in name or "rate limit" in text or "429" in text:
        return "rate_limit"
    if "timeout" in name or "timeout" in text or "timed out" in text:
        return "timeout"
    return "provider_error"


@dataclass
class _ModelHealth:
    last_success_at: float | None = None
    last_error_at: float | None = None
    cooldown_until: float = 0.0
    failures: int = 0
    successes: int = 0


@dataclass
class HealthTracker:
    """Tracks per-model health and cooldowns in memory."""

    _models: dict[str, _ModelHealth] = field(default_factory=dict)

    def _get(self, model: str) -> _ModelHealth:
        return self._models.setdefault(model, _ModelHealth())

    def record_success(self, model: str) -> None:
        h = self._get(model)
        h.last_success_at = time.time()
        h.successes += 1
        h.cooldown_until = 0.0

    def record_failure(self, model: str, reason: str = "provider_error") -> None:
        h = self._get(model)
        now = time.time()
        h.last_error_at = now
        h.failures += 1
        cooldown = RATE_LIMIT_COOLDOWN_S if reason == "rate_limit" else ERROR_COOLDOWN_S
        h.cooldown_until = now + cooldown

    def is_cooled(self, model: str) -> bool:
        h = self._models.get(model)
        return bool(h and h.cooldown_until > time.time())

    def snapshot(self, model: str) -> dict[str, object]:
        h = self._models.get(model)
        if not h:
            return {}
        return {
            "last_success_at": h.last_success_at,
            "last_error_at": h.last_error_at,
            "cooldown_until": h.cooldown_until or None,
            "failures": h.failures,
            "successes": h.successes,
        }
