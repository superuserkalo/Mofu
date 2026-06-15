"""Provider backends. Mofu code depends on ``LLMBackend``, not on LiteLLM."""

from mofu.providers.base import CompletionResult, LLMBackend, empty_usage

__all__ = ["CompletionResult", "LLMBackend", "empty_usage", "get_default_backend"]


def get_default_backend() -> LLMBackend:
    """Construct the default backend (LiteLLM). Imported lazily so the rest of
    Mofu (config, registry, tests) doesn't require litellm to be installed."""
    from mofu.providers.litellm_backend import LiteLLMBackend

    return LiteLLMBackend()
