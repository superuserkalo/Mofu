"""Generic OpenAI-compatible export."""

from __future__ import annotations

from mofu.config.schema import MofuConfig


def base_url(config: MofuConfig) -> str:
    host = "localhost" if config.server.host in ("127.0.0.1", "0.0.0.0") else config.server.host
    return f"http://{host}:{config.server.port}/v1"


def render(config: MofuConfig, model: str = "mofu/fusion-coder") -> str:
    return (
        "Configure any OpenAI-compatible client with these values:\n\n"
        f"  Base URL: {base_url(config)}\n"
        f"  API key:  {config.server.api_key}\n"
        f"  Model:    {model}\n\n"
        "Available Mofu models:\n"
        + "\n".join(f"  - {name}" for name in config.model_names())
    )
