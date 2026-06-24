"""Routing: turn a requested model name into a concrete execution plan.

This is where config + registry + availability + health meet. A virtual model
name like ``mofu/fusion-coder`` becomes a :class:`FusionPlan` of concrete backend
ids; ``mofu/fast`` becomes a :class:`DirectPlan`. Channel references expand to the
best *available* candidate (provider key present, not in cooldown), so partial-key
setups still resolve. Also holds routing metadata and in-memory health logic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from mofu.backend import LLMBackend
from mofu.config import (
    DirectModelConfig,
    FusionModelConfig,
    ModelRefConfig,
    MofuConfig,
    model_ref_name,
    model_ref_options,
)
from mofu.registry import Registry, is_local_model, select_channel_candidates

CHANNEL_PREFIX = "channel:"
JUDGE_PREFIX = "judge:"

# --- Health / fallbacks ----------------------------------------------------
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
    """Per-model health and cooldowns, kept in process memory."""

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
        h.cooldown_until = now + (RATE_LIMIT_COOLDOWN_S if reason == "rate_limit" else ERROR_COOLDOWN_S)

    def is_cooled(self, model: str) -> bool:
        h = self._models.get(model)
        return bool(h and h.cooldown_until > time.time())


# --- Plans + resolver ------------------------------------------------------
class UnknownModelError(Exception):
    """Requested model is neither a configured virtual model nor a usable id."""


class NoBackendAvailableError(Exception):
    """A plan could not find any available backend (e.g. no keys set)."""


@dataclass
class DirectPlan:
    virtual_model: str
    model: str
    candidates: list[str] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)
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
    request_timeout_seconds: int | None = None
    panel_sources: list[str] = field(default_factory=list)
    panel_options: list[dict[str, Any]] = field(default_factory=list)
    judge_options: dict[str, Any] = field(default_factory=dict)
    synthesizer_options: dict[str, Any] = field(default_factory=dict)
    stage_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    output: str = "synthesize"
    min_panel: float = 1.0
    straggler_grace_seconds: float = 0.0
    mode: str = "fusion"


class Resolver:
    def __init__(
        self, config: MofuConfig, backend: LLMBackend,
        registry: Registry | None = None, health: HealthTracker | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.registry = registry or Registry(config.registry.aliases)
        self.health = health or HealthTracker()

    # availability ---------------------------------------------------------
    def _available(self, concrete: str) -> bool:
        return is_local_model(concrete) or self.backend.keys_present(concrete)

    def _usable(self, concrete: str) -> bool:
        return self._available(concrete) and not self.health.is_cooled(concrete)

    # reference resolution -------------------------------------------------
    def resolve_channel(self, name: str) -> list[str]:
        channel = self.config.channels.get(name)
        if channel is None:
            return []
        return select_channel_candidates(
            channel, self.registry, self._available, self.health.is_cooled
        )

    def resolve_ref(self, ref: str) -> list[str]:
        """Resolve a single config reference (``channel:``, ``judge:``, alias, or
        concrete id) to ordered available concrete ids."""
        if ref.startswith(CHANNEL_PREFIX):
            return self.resolve_channel(ref[len(CHANNEL_PREFIX):])
        if ref.startswith(JUDGE_PREFIX):
            # Judge keys in config carry the "judge:" prefix; match the full ref
            # first, then fall back to the stripped name.
            judge = self.config.judges.get(ref) or self.config.judges.get(ref[len(JUDGE_PREFIX):])
            return self.resolve_ref(judge.model) if judge else []
        concrete = self.registry.resolve_alias(ref)
        return [concrete] if self._usable(concrete) else []

    def _first(self, ref: str) -> str | None:
        resolved = self.resolve_ref(ref)
        return resolved[0] if resolved else None

    def _candidate_hint(self, ref: str | ModelRefConfig) -> str:
        """Concrete candidate ids for a ref, ignoring availability — used to tell
        the user which API key would unblock a model."""
        ref = model_ref_name(ref) if not isinstance(ref, str) else ref
        if ref.startswith(CHANNEL_PREFIX):
            channel = self.config.channels.get(ref[len(CHANNEL_PREFIX):])
            cands = channel.candidates if channel else []
        elif ref.startswith(JUDGE_PREFIX):
            judge = self.config.judges.get(ref) or self.config.judges.get(ref[len(JUDGE_PREFIX):])
            return self._candidate_hint(judge.model) if judge else ref
        else:
            cands = [ref]
        concrete = [self.registry.resolve_alias(c) for c in cands[:4]]
        return ", ".join(concrete) if concrete else ref

    # top-level resolution -------------------------------------------------
    def resolve(self, model_name: str) -> DirectPlan | FusionPlan:
        spec = self.config.models.get(model_name)
        if spec is None:
            return self._passthrough(model_name)
        if isinstance(spec, DirectModelConfig):
            return self._direct_plan(model_name, spec)
        return self._fusion_plan(model_name, spec)

    def _passthrough(self, model_name: str) -> DirectPlan:
        """Allow Mofu to act as a thin proxy for any backend id with a '/'."""
        if "/" not in model_name:
            raise UnknownModelError(
                f"Unknown model '{model_name}'. Not a configured Mofu model and "
                f"not a recognizable backend id."
            )
        concrete = self.registry.resolve_alias(model_name)
        return DirectPlan(virtual_model=model_name, model=concrete, candidates=[concrete])

    def _direct_plan(self, name: str, spec: DirectModelConfig) -> DirectPlan:
        ref = model_ref_name(spec.model)
        candidates = self.resolve_ref(ref)
        if not candidates:
            raise NoBackendAvailableError(
                f"No available backend for '{name}'. Set an API key for one of: "
                f"{self._candidate_hint(ref)}."
            )
        options = {**spec.options.to_kwargs(), **model_ref_options(spec.model)}
        return DirectPlan(virtual_model=name, model=candidates[0], candidates=candidates, options=options)

    def _model_options(self, spec: FusionModelConfig, source: str, concrete: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if source in spec.options:
            out.update(spec.options[source].to_kwargs())
        if concrete in spec.options:
            out.update(spec.options[concrete].to_kwargs())
        return out

    def _fusion_plan(self, name: str, spec: FusionModelConfig) -> FusionPlan:
        panel: list[str] = []
        sources: list[str] = []
        panel_options: list[dict[str, Any]] = []
        for entry in spec.panel:
            ref = model_ref_name(entry)
            top = self._first(ref)
            if top and top not in panel:
                panel.append(top)
                sources.append(ref)
                panel_options.append({
                    **self._model_options(spec, ref, top),
                    **model_ref_options(entry),
                })

        if not panel:
            hints = ", ".join(self._candidate_hint(e) for e in spec.panel[:2])
            raise NoBackendAvailableError(
                f"No available panel models for '{name}'. Set at least one provider "
                f"API key for its panel (e.g. {hints})."
            )

        judge_ref = model_ref_name(spec.judge) if spec.judge else ""
        judge = self._first(judge_ref) if judge_ref else None
        judge_options = (
            {**self._model_options(spec, judge_ref, judge), **model_ref_options(spec.judge)}
            if judge else {}
        )
        synth_ref = model_ref_name(spec.synthesizer) if spec.synthesizer else ""
        synthesizer = self._first(synth_ref) if synth_ref else None
        synthesizer_options = (
            {**self._model_options(spec, synth_ref, synthesizer), **model_ref_options(spec.synthesizer)}
            if synthesizer else {}
        )
        if synthesizer is None:
            synthesizer = panel[0]  # fall back to the strongest available panel member
            synthesizer_options = dict(panel_options[0])

        return FusionPlan(
            virtual_model=name, preset=spec.preset, panel=panel,
            judge=judge, synthesizer=synthesizer,
            max_panel_tokens=spec.max_panel_tokens, max_final_tokens=spec.max_final_tokens,
            timeout_seconds=spec.timeout_seconds,
            request_timeout_seconds=spec.request_timeout_seconds, panel_sources=sources,
            panel_options=panel_options,
            judge_options=judge_options,
            synthesizer_options=synthesizer_options,
            stage_options={k: v.to_kwargs() for k, v in spec.stages.items()},
            output=spec.output,
            min_panel=spec.min_panel,
            straggler_grace_seconds=spec.straggler_grace_seconds,
        )
