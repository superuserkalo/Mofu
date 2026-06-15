"""Backend abstraction + LiteLLM implementation.

The rest of Mofu talks to ``LLMBackend``, never to LiteLLM (or any provider SDK)
directly. This keeps room for future native adapters (Codex/Claude local modes,
OpenRouter direct, Ollama direct, …) and makes the whole system testable with a
fake backend.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator


def empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@dataclass
class CompletionResult:
    content: str
    model: str
    usage: dict[str, int] = field(default_factory=empty_usage)
    finish_reason: str = "stop"
    raw: Any = None


class LLMBackend(ABC):
    """Minimal async chat backend."""

    @abstractmethod
    async def complete(self, model: str, messages: list[dict], **kwargs: Any) -> CompletionResult:
        """Run a non-streaming completion and return a normalized result."""
        raise NotImplementedError

    @abstractmethod
    def stream(self, model: str, messages: list[dict], **kwargs: Any) -> AsyncIterator[str]:
        """Yield text deltas for a streaming completion."""
        raise NotImplementedError

    def keys_present(self, model: str) -> bool:
        """Whether this model is usable now (provider key set, or local).

        Default is permissive: unknown models are assumed usable and the runtime
        decides. Backends that can introspect the environment should override."""
        return True


def _usage_to_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return empty_usage()
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    prompt = get("prompt_tokens") or 0
    completion = get("completion_tokens") or 0
    total = get("total_tokens") or (prompt + completion)
    return {"prompt_tokens": int(prompt), "completion_tokens": int(completion), "total_tokens": int(total)}


class LiteLLMBackend(LLMBackend):
    def __init__(self) -> None:
        import litellm

        # Be forgiving: silently drop params a model doesn't support; don't phone home.
        litellm.drop_params = True
        litellm.telemetry = False
        try:
            litellm.suppress_debug_info = True
        except Exception:  # pragma: no cover
            pass
        self._litellm = litellm
        self._env_cache: dict[str, bool] = {}

    def _call_kwargs(
        self, *, max_tokens: int | None, temperature: float | None,
        timeout: float | None, extra: dict[str, Any],
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"num_retries": 0}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
        if timeout is not None:
            kwargs["timeout"] = timeout
        for key in ("tools", "tool_choice", "response_format", "top_p", "stop"):
            if extra.get(key) is not None:
                kwargs[key] = extra[key]
        return kwargs

    async def complete(
        self, model: str, messages: list[dict], *,
        max_tokens: int | None = None, temperature: float | None = None,
        timeout: float | None = None, **kwargs: Any,
    ) -> CompletionResult:
        call_kwargs = self._call_kwargs(
            max_tokens=max_tokens, temperature=temperature, timeout=timeout, extra=kwargs
        )
        resp = await self._litellm.acompletion(model=model, messages=messages, **call_kwargs)
        choice = resp.choices[0]
        content = getattr(choice.message, "content", None) or ""
        finish = getattr(choice, "finish_reason", None) or "stop"
        return CompletionResult(
            content=content, model=model,
            usage=_usage_to_dict(getattr(resp, "usage", None)),
            finish_reason=finish, raw=resp,
        )

    async def stream(
        self, model: str, messages: list[dict], *,
        max_tokens: int | None = None, temperature: float | None = None,
        timeout: float | None = None, **kwargs: Any,
    ) -> AsyncIterator[str]:
        call_kwargs = self._call_kwargs(
            max_tokens=max_tokens, temperature=temperature, timeout=timeout, extra=kwargs
        )
        resp = await self._litellm.acompletion(model=model, messages=messages, stream=True, **call_kwargs)
        async for chunk in resp:
            try:
                text = getattr(chunk.choices[0].delta, "content", None)
            except (IndexError, AttributeError):
                text = None
            if text:
                yield text

    def keys_present(self, model: str) -> bool:
        if model in self._env_cache:
            return self._env_cache[model]
        try:
            info = self._litellm.validate_environment(model=model)
            present = bool(info.get("keys_in_environment", True))
        except Exception:
            present = True  # unknown/custom id — assume usable, let the call decide
        self._env_cache[model] = present
        return present


def get_default_backend() -> LLMBackend:
    """The default backend (LiteLLM). Constructed lazily so config/registry/tests
    don't require litellm to be importable."""
    return LiteLLMBackend()
