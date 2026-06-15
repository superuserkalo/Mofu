"""Pi Agent export: add Mofu as a custom OpenAI-compatible provider."""

from __future__ import annotations

import json

from mofu.config.schema import MofuConfig
from mofu.exporters.generic_openai import base_url


def render(config: MofuConfig) -> str:
    conf = {
        "providers": {
            "mofu": {
                "baseUrl": base_url(config),
                "api": "openai-completions",
                "apiKey": config.server.api_key,
                "models": [
                    {
                        "id": "fusion-coder",
                        "name": "Mofu Fusion Coder",
                        "input": ["text"],
                        "contextWindow": 200000,
                        "maxTokens": 8192,
                    }
                ],
            }
        }
    }
    return (
        "Add Mofu to Pi Agent as a custom OpenAI-compatible provider.\n\n"
        "1. Make sure `mofu serve` is running.\n"
        "2. Add this provider block to your Pi config:\n\n"
        f"{json.dumps(conf, indent=2)}\n\n"
        f"3. Select model `mofu/fusion-coder` (provider: mofu) in Pi."
    )
