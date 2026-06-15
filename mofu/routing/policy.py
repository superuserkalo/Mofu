"""Preset policies.

Presets are coarse knobs over a fusion model: how many panel members to run and
the general cost/quality posture. The config still owns the specifics; presets
just bound them so a ``budget`` model can't accidentally fan out to 6 frontier
models.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    max_panel_models: int


PRESETS: dict[str, Preset] = {
    "quality": Preset("quality", "Best available models, best judge, higher cost.", 4),
    "budget": Preset("budget", "Cheaper models, fewer panel calls, cheaper judge.", 2),
    "fast": Preset("fast", "Direct or tiny panel, latency optimized.", 1),
    "local-private": Preset("local-private", "Local models only.", 3),
    "custom": Preset("custom", "User-configured.", 8),
}


def get_preset(name: str) -> Preset:
    return PRESETS.get(name, PRESETS["custom"])
