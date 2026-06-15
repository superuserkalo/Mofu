"""Pydantic models describing the Mofu config file (``~/.mofu/config.yaml``).

The config is intentionally provider-agnostic: a channel candidate, a model
reference, a judge model, or a synthesizer can be *any* string LiteLLM
understands — a native provider id (``anthropic/claude-...``), an OpenRouter id
(``openrouter/...``), a local id (``ollama/...``), or a Mofu alias that the
registry resolves to a concrete id. Nothing is hardcoded to one provider.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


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
    """An ordered, curated list of candidate models for a role.

    ``candidates`` is in preference order. Mofu picks the first candidate whose
    provider key is present and which is not in cooldown.
    """

    strategy: str = "latest_best_available"
    candidates: list[str] = Field(default_factory=list)


class DirectModelConfig(BaseModel):
    type: Literal["direct"] = "direct"
    model: str


class FusionModelConfig(BaseModel):
    type: Literal["fusion"] = "fusion"
    preset: str = "quality"
    panel: list[str] = Field(default_factory=list)
    judge: str = "judge:best"
    synthesizer: str = ""
    max_panel_tokens: int = 4096
    max_final_tokens: int = 8192
    timeout_seconds: int = 120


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
    """Optional user overrides for the living model registry.

    ``aliases`` maps a Mofu alias (e.g. ``openai/gpt-latest``) to a concrete
    LiteLLM model id, letting users keep the curated channel names while
    pointing them at whatever model is currently best for them.
    """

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
