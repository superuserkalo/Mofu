"""Routing: resolve virtual models to concrete execution plans."""

from mofu.routing.fallbacks import HealthTracker, classify_error
from mofu.routing.policy import PRESETS, get_preset
from mofu.routing.resolver import (
    DirectPlan,
    FusionPlan,
    NoBackendAvailableError,
    Resolver,
    UnknownModelError,
)

__all__ = [
    "HealthTracker",
    "classify_error",
    "PRESETS",
    "get_preset",
    "DirectPlan",
    "FusionPlan",
    "NoBackendAvailableError",
    "Resolver",
    "UnknownModelError",
]
