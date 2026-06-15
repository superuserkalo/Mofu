"""Agent/client setup exporters — each returns printable setup instructions."""

from __future__ import annotations

import json

from mofu.config import MofuConfig


def base_url(config: MofuConfig) -> str:
    host = "localhost" if config.server.host in ("127.0.0.1", "0.0.0.0") else config.server.host
    return f"http://{host}:{config.server.port}/v1"


def generic_openai(config: MofuConfig, model: str = "mofu/fusion-coder") -> str:
    return (
        "Configure any OpenAI-compatible client with these values:\n\n"
        f"  Base URL: {base_url(config)}\n"
        f"  API key:  {config.server.api_key}\n"
        f"  Model:    {model}\n\n"
        "Available Mofu models:\n"
        + "\n".join(f"  - {name}" for name in config.model_names())
    )


def _provider_block(config: MofuConfig, model_entry: dict) -> str:
    conf = {
        "providers": {
            "mofu": {
                "baseUrl": base_url(config),
                "api": "openai-completions",
                "apiKey": config.server.api_key,
                "models": [model_entry],
            }
        }
    }
    return json.dumps(conf, indent=2)


def openclaw(config: MofuConfig) -> str:
    block = _provider_block(
        config,
        {"id": "fusion-coder", "name": "Mofu Fusion Coder",
         "contextWindow": 200000, "maxTokens": 8192},
    )
    return (
        "Add Mofu to OpenClaw as a custom OpenAI-compatible provider.\n\n"
        "1. Make sure `mofu serve` is running.\n"
        "2. Add this provider block to your OpenClaw config:\n\n"
        f"{block}\n\n"
        "3. Select model `mofu/fusion-coder` (provider: mofu) in OpenClaw."
    )


def pi(config: MofuConfig) -> str:
    block = _provider_block(
        config,
        {"id": "fusion-coder", "name": "Mofu Fusion Coder", "input": ["text"],
         "contextWindow": 200000, "maxTokens": 8192},
    )
    return (
        "Add Mofu to Pi Agent as a custom OpenAI-compatible provider.\n\n"
        "1. Make sure `mofu serve` is running.\n"
        "2. Add this provider block to your Pi config:\n\n"
        f"{block}\n\n"
        "3. Select model `mofu/fusion-coder` (provider: mofu) in Pi."
    )
