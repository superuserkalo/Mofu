"""Mofu model registry: aliases, capabilities, pricing, evals, channels."""

from mofu.registry.channels import select_channel_candidates
from mofu.registry.models import (
    ALIASES,
    LOCAL_PROVIDERS,
    ModelEndpoint,
    Registry,
    is_local_model,
    provider_of,
)

__all__ = [
    "ALIASES",
    "LOCAL_PROVIDERS",
    "ModelEndpoint",
    "Registry",
    "is_local_model",
    "provider_of",
    "select_channel_candidates",
]
