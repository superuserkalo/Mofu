"""Probe whether a model caches a repeated prompt prefix.

Usage:
    uv run python scripts/probe_caching.py opencode/deepseek-v4-flash
    uv run python scripts/probe_caching.py --prompt-caching --timeout 120 opencode/qwen3.7-plus

Sends two calls sharing a large system prefix and prints each usage object.
Look for cached_tokens, cache_creation_input_tokens, cache_read_input_tokens,
or prompt_tokens_details.cached_tokens in the second call.
"""

from __future__ import annotations

import argparse
import asyncio

from mofu.backend import LiteLLMBackend


BIG_PREFIX = "You are a coding assistant.\n" + ("# context line\n" * 800)


async def main(model: str, *, prompt_caching: bool, timeout: float) -> None:
    backend = LiteLLMBackend(prompt_caching=prompt_caching)
    messages = [
        {"role": "system", "content": BIG_PREFIX},
        {"role": "user", "content": "Reply with exactly OK and nothing else."},
    ]
    for i in (1, 2):
        try:
            response = await backend.complete(model, messages, max_tokens=8, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - probe should report concise failures
            print(f"call {i} error: {type(exc).__name__}: {exc}")
            continue
        usage = getattr(response.raw, "usage", None)
        print(f"call {i} usage:", usage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probe provider prompt-cache usage fields.")
    parser.add_argument("model", nargs="?", default="opencode/deepseek-v4-flash")
    parser.add_argument(
        "--prompt-caching",
        action="store_true",
        help="enable Mofu's cache_control injection for Anthropic-routed models",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    asyncio.run(main(args.model, prompt_caching=args.prompt_caching, timeout=args.timeout))
