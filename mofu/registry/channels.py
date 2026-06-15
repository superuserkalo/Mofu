"""Channel candidate selection.

A channel is an ordered, curated candidate list. Selection resolves each
candidate to a concrete id, drops ones whose provider key is missing or which
are in cooldown, and orders by strategy. v0.1 keeps the curated config order as
the preference signal (the list *is* the ranking), with a small tweak for
``local_preferred``.
"""

from __future__ import annotations

from typing import Callable, Protocol

from mofu.config.schema import ChannelConfig
from mofu.registry.models import is_local_model


class _Resolver(Protocol):
    def resolve_alias(self, name: str) -> str: ...


def select_channel_candidates(
    channel: ChannelConfig,
    registry: _Resolver,
    is_available: Callable[[str], bool],
    is_cooled: Callable[[str], bool] = lambda _m: False,
) -> list[str]:
    """Return concrete model ids for a channel, best-first.

    ``is_available`` should return True when the model's provider key is present
    (or it's a local model). ``is_cooled`` returns True when a model is in a
    health cooldown and should be skipped.
    """
    resolved: list[str] = []
    seen: set[str] = set()
    for candidate in channel.candidates:
        concrete = registry.resolve_alias(candidate)
        if concrete in seen:
            continue
        seen.add(concrete)
        if is_cooled(concrete):
            continue
        if not is_available(concrete):
            continue
        resolved.append(concrete)

    if channel.strategy == "local_preferred":
        resolved.sort(key=lambda m: (not is_local_model(m),))

    return resolved
