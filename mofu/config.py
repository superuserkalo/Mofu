"""Mofu configuration: schema, default file, and loading.

The config is provider-agnostic: a channel candidate, a model reference, a judge,
or a synthesizer can be *any* string LiteLLM understands — a native provider id
(``anthropic/claude-...``), an OpenRouter id (``openrouter/...``), a local id
(``ollama/...``), or a Mofu alias the registry resolves. Nothing is hardcoded to
one provider.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mofu.env import load_env


# --- Schema ----------------------------------------------------------------
class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8787
    api_key: str = "mofu-local"


class PrivacyConfig(BaseModel):
    log_prompts: bool = False
    log_outputs: bool = False
    local_first: bool = True


class LiteLLMProviderConfig(BaseModel):
    enabled: bool = True


class ProvidersConfig(BaseModel):
    litellm: LiteLLMProviderConfig = Field(default_factory=LiteLLMProviderConfig)


class ChannelConfig(BaseModel):
    """An ordered, curated list of candidate models for a role. Mofu picks the
    first candidate whose provider key is present and which is not in cooldown."""

    strategy: str = "latest_best_available"
    candidates: list[str] = Field(default_factory=list)


class ModelOptionsConfig(BaseModel):
    """Provider call options. Known fields are documented; extra fields are
    preserved for provider-specific passthrough."""

    model_config = ConfigDict(extra="allow")

    temperature: float | None = None
    top_p: float | None = None
    stop: Any | None = None
    response_format: dict[str, Any] | None = None
    reasoning_effort: Any | None = None
    thinking: Any | None = None
    max_tokens: int | None = None
    timeout: float | None = None

    def to_kwargs(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        data.update({k: v for k, v in (self.model_extra or {}).items() if v is not None})
        return data


class ModelCallConfig(BaseModel):
    """A concrete or resolvable model reference plus call options.

    This is the call primitive used by current `fusion` and future
    `fusion_graph`. A plain string is still accepted everywhere this appears.
    """

    model_config = ConfigDict(extra="allow")

    model: str
    options: ModelOptionsConfig = Field(default_factory=ModelOptionsConfig)

    @model_validator(mode="before")
    @classmethod
    def _collect_inline_options(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"model": value}
        if not isinstance(value, dict):
            return value
        data = dict(value)
        options = dict(data.get("options") or {})
        for key in list(data):
            if key not in {"model", "options"}:
                options[key] = data.pop(key)
        data["options"] = options
        return data


ModelRefConfig = Union[str, ModelCallConfig]


def model_ref_name(ref: ModelRefConfig) -> str:
    return ref if isinstance(ref, str) else ref.model


def model_ref_options(ref: ModelRefConfig) -> dict[str, Any]:
    return {} if isinstance(ref, str) else ref.options.to_kwargs()


class DirectModelConfig(BaseModel):
    type: Literal["direct"] = "direct"
    model: ModelRefConfig
    options: ModelOptionsConfig = Field(default_factory=ModelOptionsConfig)


class FusionModelConfig(BaseModel):
    type: Literal["fusion"] = "fusion"
    preset: str = "quality"
    panel: list[ModelRefConfig] = Field(default_factory=list)
    judge: ModelRefConfig = "judge:best"
    synthesizer: ModelRefConfig = ""
    output: Literal["synthesize", "merged", "pick"] = "synthesize"
    # Per-concrete-model defaults, keyed by model id or source ref.
    options: dict[str, ModelOptionsConfig] = Field(default_factory=dict)
    # Per-stage defaults: panel, judge, action_judge, synth/synthesizer.
    stages: dict[str, ModelOptionsConfig] = Field(default_factory=dict)
    min_panel: float = 1.0
    straggler_grace_seconds: float = 0.0
    max_panel_tokens: int = 4096
    max_final_tokens: int = 8192
    timeout_seconds: int = 120
    # Optional hard wall-clock cap on the whole panel+judge+synth pipeline.
    # None = no global cap (per-stage timeout_seconds still applies).
    request_timeout_seconds: int | None = None


ModelConfig = Annotated[
    Union[DirectModelConfig, FusionModelConfig],
    Field(discriminator="type"),
]


class JudgeConfig(BaseModel):
    model: str
    use_for: list[str] = Field(default_factory=list)


class FallbacksConfig(BaseModel):
    allow: bool = True
    on: list[str] = Field(default_factory=lambda: ["rate_limit", "timeout", "provider_error"])
    max_attempts_per_model: int = 1


class RegistryOverrides(BaseModel):
    """User overrides for the registry: ``aliases`` maps a Mofu alias to a
    concrete LiteLLM id, keeping curated channel names while pointing them at
    whatever model is currently best."""

    aliases: dict[str, str] = Field(default_factory=dict)


class MofuConfig(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    channels: dict[str, ChannelConfig] = Field(default_factory=dict)
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    judges: dict[str, JudgeConfig] = Field(default_factory=dict)
    fallbacks: FallbacksConfig = Field(default_factory=FallbacksConfig)
    registry: RegistryOverrides = Field(default_factory=RegistryOverrides)

    def model_names(self) -> list[str]:
        return list(self.models.keys())


# --- Default config file ---------------------------------------------------
# A *living* registry seed (not stale hardcoded models). Channel candidates use
# Mofu aliases the registry resolves to concrete ids. The cheapest working fusion
# is `mofu/fusion-budget`.
DEFAULT_CONFIG_YAML = """\
# Mofu config — a local fusion router for coding agents.
# Edit freely. Channel candidates can be ANY model string LiteLLM understands:
#   native:     anthropic/claude-sonnet-4-6, openai/gpt-5.5, gemini/gemini-3.5-flash
#   openrouter: openrouter/deepseek/deepseek-v4-flash, openrouter/z-ai/glm-5
#   opencode:   opencode/deepseek-v4-pro (set OPENCODE_API_KEY)
#   local:      ollama/qwen3-coder, ollama/deepseek-coder
# Mofu aliases (e.g. openai/gpt-latest) resolve to concrete ids via the registry;
# override them under `registry.aliases` below or just use concrete ids directly.

server:
  host: 127.0.0.1
  port: 8787
  api_key: mofu-local

privacy:
  log_prompts: false      # never store prompts in traces by default
  log_outputs: false      # never store model outputs in traces by default
  local_first: true

providers:
  litellm:
    enabled: true

# Provider keys can live in a local .env file, ~/.mofu/.env, or your shell env.

# --- Channels: curated, ordered candidate lists per role -------------------
# Mofu picks the first candidate whose provider key is set (and not in cooldown).
# So you only need ONE of these keys per channel for it to resolve.
channels:
  frontier_coder:
    strategy: latest_best_available
    candidates:
      - anthropic/claude-opus-latest
      - anthropic/claude-sonnet-latest
      - openai/gpt-latest
      - openai/codex-latest
      - google/gemini-pro-latest

  frontier_fast:
    strategy: latest_fast_available
    candidates:
      - openai/gpt-mini-latest
      - anthropic/claude-haiku-latest
      - google/gemini-flash-latest

  chinese_coder:
    strategy: best_recent_coding_eval
    candidates:
      - deepseek/latest
      - qwen/latest
      - kimi/latest
      - minimax/latest
      - glm/latest

  local_private:
    strategy: local_preferred
    candidates:
      - ollama/qwen-coder
      - ollama/deepseek-coder
      - lmstudio/local-default

# --- Virtual models: what your agents actually request ---------------------
models:
  # Single backend model, latency optimized.
  mofu/fast:
    type: direct
    model: channel:frontier_fast

  # The flagship fusion model. Multiple panel models -> judge -> synthesizer.
  # Optional: output: synthesize (default) | merged | pick  (see docs/config/output-modes.md)
  # Optional: per-model/stage options for temperature/thinking (see docs/config/options.md)
  # Optional latency lever: min_panel (1.0=all) + straggler_grace_seconds (see docs/config/quorum.md)
  mofu/fusion-coder:
    type: fusion
    preset: quality
    panel:
      - channel:frontier_coder
      - channel:chinese_coder
      - channel:frontier_fast
    judge: judge:best
    synthesizer: channel:frontier_coder
    max_panel_tokens: 4096
    max_final_tokens: 8192
    timeout_seconds: 120

  # Heavier panel for architecture / multi-file reasoning.
  mofu/fusion-architect:
    type: fusion
    preset: quality
    panel:
      - channel:frontier_coder
      - channel:chinese_coder
      - google/gemini-pro-latest
      - anthropic/claude-opus-latest
    judge: judge:best
    synthesizer: channel:frontier_coder
    max_panel_tokens: 8192
    max_final_tokens: 12000
    timeout_seconds: 180

  # CHEAPEST working fusion — start here for your first live test.
  mofu/fusion-budget:
    type: fusion
    preset: budget
    panel:
      - channel:chinese_coder
      - channel:frontier_fast
    judge: judge:balanced
    synthesizer: channel:chinese_coder
    max_panel_tokens: 2048
    max_final_tokens: 4096
    timeout_seconds: 90

  # Local-only, never leaves your machine.
  mofu/local-private:
    type: direct
    model: channel:local_private

# --- Judges: strong/balanced/cheap tiers -----------------------------------
judges:
  judge:best:
    model: channel:frontier_coder
    use_for:
      - hard coding
      - architecture
      - security
      - debugging
      - multi-file reasoning

  judge:balanced:
    model: channel:frontier_fast
    use_for:
      - normal coding
      - budget fusion
      - quick comparisons

  judge:cheap:
    model: channel:frontier_fast
    use_for:
      - routing
      - classification
      - JSON repair
      - simple ranking

# --- Fallbacks --------------------------------------------------------------
fallbacks:
  allow: true
  on:
    - rate_limit
    - timeout
    - provider_error
  max_attempts_per_model: 1

# --- Registry alias overrides (optional) ------------------------------------
# Point Mofu aliases at whatever concrete model you want. Uncomment & edit:
# registry:
#   aliases:
#     openai/gpt-latest: openai/gpt-5.5
#     anthropic/claude-opus-latest: anthropic/claude-opus-4-8
#     deepseek/latest: opencode/deepseek-v4-pro
#     kimi/latest: opencode/kimi-k2.7-code
#     minimax/latest: opencode/minimax-m3
"""


# --- Loading ---------------------------------------------------------------
class ConfigError(Exception):
    """Raised for user-facing config problems (missing file, bad YAML)."""


def default_config_path() -> Path:
    """Return the config path, honoring ``MOFU_CONFIG`` if set."""
    load_env()
    override = os.environ.get("MOFU_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".mofu" / "config.yaml"


def config_exists(path: Path | None = None) -> bool:
    return (path or default_config_path()).exists()


def write_default_config(path: Path | None = None, *, overwrite: bool = False) -> Path:
    """Write the default config to ``path``. Returns the path written."""
    target = path or default_config_path()
    if target.exists() and not overwrite:
        raise ConfigError(f"Config already exists at {target} (use --force to overwrite)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
    return target


def default_config() -> MofuConfig:
    """The in-memory default config (no file required)."""
    data = yaml.safe_load(DEFAULT_CONFIG_YAML) or {}
    return MofuConfig.model_validate(data)


def load_config(path: Path | None = None) -> MofuConfig:
    """Load and validate the config file, with actionable errors."""
    target = path or default_config_path()
    if not target.exists():
        raise ConfigError(f"No config found at {target}. Run `mofu init` to create one.")
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"Could not parse {target}: {exc}") from exc
    try:
        return MofuConfig.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError -> friendly
        raise ConfigError(f"Invalid config at {target}:\n{exc}") from exc
