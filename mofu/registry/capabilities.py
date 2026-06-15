"""Capability vocabulary for the model registry.

Capabilities are descriptive metadata Mofu can route on (e.g. "needs tools" or
"needs large_context"). v0.1 records them but only lightly routes on them.
"""

from __future__ import annotations

CAPABILITY_KEYS: tuple[str, ...] = (
    "streaming",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "json_mode",
    "structured_outputs",
    "reasoning",
    "reasoning_visible",
    "images",
    "files",
    "prompt_caching",
    "large_context",
    "local",
    "subscription_backed",
    "api_key_backed",
)


def default_capabilities(**overrides: bool) -> dict[str, bool]:
    """A capability dict with everything off except sensible API defaults."""
    caps = {key: False for key in CAPABILITY_KEYS}
    caps["streaming"] = True
    caps["api_key_backed"] = True
    caps.update({k: v for k, v in overrides.items() if k in caps})
    return caps
