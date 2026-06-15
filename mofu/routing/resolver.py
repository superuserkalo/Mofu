"""Resolve a requested model name into a concrete execution plan.

This is where config + registry + availability + health meet. A virtual model
name like ``mofu/fusion-coder`` becomes a :class:`FusionPlan` of concrete
backend ids; ``mofu/fast`` becomes a :class:`DirectPlan`. Channel references are
expanded to the best *available* candidate (provider key present, not in
cooldown), so partial key setups still resolve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from mofu.config.schema import (
    DirectModelConfig,
    FusionModelConfig,
    MofuConfig,
)
from mofu.providers.base import LLMBackend
from mofu.registry.channels import select_channel_candidates
from mofu.registry.models import Registry, is_local_model
from mofu.routing.fallbacks import HealthTracker
from mofu.routing.policy import get_preset

CHANNEL_PREFIX = "channel:"
JUDGE_PREFIX = "judge:"


class UnknownModelError(Exception):
    """Requested model is neither a configured virtual model nor a usable id."""


class NoBackendAvailableError(Exception):
    """A plan could not find any available backend (e.g. no keys set)."""


@dataclass
class DirectPlan:
    virtual_model: str
    model: str
    candidates: list[str] = field(default_factory=list)
    mode: str = "direct"


@dataclass
class FusionPlan:
    virtual_model: str
    preset: str
    panel: list[str]
    judge: str | None
    synthesizer: str | None
    max_panel_tokens: int
    max_final_tokens: int
    timeout_seconds: int
    panel_sources: list[str] = field(default_factory=list)
    mode: str = "fusion"


class Resolver:
    def __init__(
        self,
        config: MofuConfig,
        backend: LLMBackend,
        registry: Registry | None = None,
        health: HealthTracker | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.registry = registry or Registry(config.registry.aliases)
        self.health = health or HealthTracker()

    # --- availability -----------------------------------------------------
    def _available(self, concrete: str) -> bool:
        if is_local_model(concrete):
            return True
        return self.backend.keys_present(concrete)

    def _cooled(self, concrete: str) -> bool:
        return self.health.is_cooled(concrete)

    def _usable(self, concrete: str) -> bool:
        return self._available(concrete) and not self._cooled(concrete)

    # --- reference resolution --------------------------------------------
    def resolve_channel(self, name: str) -> list[str]:
        """Return ordered available concrete ids for a channel name."""
        channel = self.config.channels.get(name)
        if channel is None:
            return []
        return select_channel_candidates(
            channel, self.registry, self._available, self._cooled
        )

    def resolve_ref(self, ref: str) -> list[str]:
        """Resolve a single config reference to ordered available concrete ids.

        Handles ``channel:NAME``, ``judge:NAME``, Mofu aliases, and concrete ids.
        """
        if ref.startswith(CHANNEL_PREFIX):
            return self.resolve_channel(ref[len(CHANNEL_PREFIX):])
        if ref.startswith(JUDGE_PREFIX):
            # Judge keys in config carry the "judge:" prefix (e.g. "judge:best").
            # Match the full ref first, then fall back to the stripped name.
            judge = self.config.judges.get(ref) or self.config.judges.get(
                ref[len(JUDGE_PREFIX):]
            )
            if judge is None:
                return []
            return self.resolve_ref(judge.model)
        concrete = self.registry.resolve_alias(ref)
        return [concrete] if self._usable(concrete) else []

    def _first(self, ref: str) -> str | None:
        resolved = self.resolve_ref(ref)
        return resolved[0] if resolved else None

    def _candidate_hint(self, ref: str) -> str:
        """Concrete candidate ids for a ref, ignoring availability — used to tell
        the user which API key would unblock a model."""
        if ref.startswith(CHANNEL_PREFIX):
            channel = self.config.channels.get(ref[len(CHANNEL_PREFIX):])
            cands = channel.candidates if channel else []
        elif ref.startswith(JUDGE_PREFIX):
            judge = self.config.judges.get(ref) or self.config.judges.get(
                ref[len(JUDGE_PREFIX):]
            )
            return self._candidate_hint(judge.model) if judge else ref
        else:
            cands = [ref]
        concrete = [self.registry.resolve_alias(c) for c in cands[:4]]
        return ", ".join(concrete) if concrete else ref

    # --- top-level resolution --------------------------------------------
    def resolve(self, model_name: str) -> DirectPlan | FusionPlan:
        spec = self.config.models.get(model_name)
        if spec is None:
            return self._passthrough(model_name)
        if isinstance(spec, DirectModelConfig):
            return self._direct_plan(model_name, spec)
        if isinstance(spec, FusionModelConfig):
            return self._fusion_plan(model_name, spec)
        raise UnknownModelError(model_name)  # pragma: no cover

    def _passthrough(self, model_name: str) -> DirectPlan:
        """Allow Mofu to act as a thin proxy for any backend id with a '/'."""
        if "/" not in model_name:
            raise UnknownModelError(
                f"Unknown model '{model_name}'. Not a configured Mofu model "
                f"and not a recognizable backend id."
            )
        concrete = self.registry.resolve_alias(model_name)
        return DirectPlan(virtual_model=model_name, model=concrete, candidates=[concrete])

    def _direct_plan(self, name: str, spec: DirectModelConfig) -> DirectPlan:
        candidates = self.resolve_ref(spec.model)
        if not candidates:
            raise NoBackendAvailableError(
                f"No available backend for '{name}'. Set an API key for one of: "
                f"{self._candidate_hint(spec.model)}."
            )
        return DirectPlan(virtual_model=name, model=candidates[0], candidates=candidates)

    def _fusion_plan(self, name: str, spec: FusionModelConfig) -> FusionPlan:
        preset = get_preset(spec.preset)
        panel: list[str] = []
        sources: list[str] = []
        for entry in spec.panel:
            top = self._first(entry)
            if top and top not in panel:
                panel.append(top)
                sources.append(entry)
            if len(panel) >= preset.max_panel_models:
                break

        if not panel:
            hints = ", ".join(self._candidate_hint(e) for e in spec.panel[:2])
            raise NoBackendAvailableError(
                f"No available panel models for '{name}'. Set at least one "
                f"provider API key for its panel (e.g. {hints})."
            )

        judge = self._first(spec.judge) if spec.judge else None
        synthesizer = self._first(spec.synthesizer) if spec.synthesizer else None
        if synthesizer is None:
            # Fall back to the strongest available panel member.
            synthesizer = panel[0]

        return FusionPlan(
            virtual_model=name,
            preset=spec.preset,
            panel=panel,
            judge=judge,
            synthesizer=synthesizer,
            max_panel_tokens=spec.max_panel_tokens,
            max_final_tokens=spec.max_final_tokens,
            timeout_seconds=spec.timeout_seconds,
            panel_sources=sources,
        )
