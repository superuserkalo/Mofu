"""Backend abstraction + LiteLLM implementation.

The rest of Mofu talks to ``LLMBackend``, never to LiteLLM (or any provider SDK)
directly. This keeps room for future native adapters (Codex/Claude local modes,
OpenRouter direct, Ollama direct, …) and makes the whole system testable with a
fake backend.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from mofu.env import load_env


OPENCODE_PREFIX = "opencode/"
OPENCODE_DEFAULT_API_BASE = "https://opencode.ai/zen/go/v1"
OPENCODE_DEFAULT_MESSAGES_API_BASE = "https://opencode.ai/zen/go"
OPENCODE_MESSAGES_MODELS = frozenset(
    {
        "minimax-m3",
        "minimax-m2.7",
        "minimax-m2.5",
        "qwen3.7-max",
        "qwen3.7-plus",
        "qwen3.6-plus",
        "qwen3.5-plus",
    }
)
OPENCODE_KEY_ENVS = ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY")
OPENCODE_BASE_ENVS = (
    "OPENCODE_API_BASE",
    "OPENCODE_BASE_URL",
    "OPENCODE_GO_API_BASE",
)


def empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@dataclass
class CompletionResult:
    content: str
    model: str
    usage: dict[str, int] = field(default_factory=empty_usage)
    finish_reason: str = "stop"
    tool_calls: list[dict] | None = None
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


def _tool_calls_to_list(tool_calls: Any) -> list[dict] | None:
    """Normalize provider tool_calls into plain OpenAI-shaped dicts (or None)."""
    if not tool_calls:
        return None
    out: list[dict] = []
    for tc in tool_calls:
        get = (lambda k, o=tc: o.get(k)) if isinstance(tc, dict) else (lambda k, o=tc: getattr(o, k, None))
        fn = get("function")
        fn_get = (lambda k: fn.get(k)) if isinstance(fn, dict) else (lambda k: getattr(fn, k, None))
        out.append({
            "id": get("id") or f"call_{len(out)}",
            "type": get("type") or "function",
            "function": {
                "name": fn_get("name") or "",
                "arguments": fn_get("arguments") or "",
            },
        })
    return out or None


def _usage_to_dict(usage: Any) -> dict[str, int]:
    if usage is None:
        return empty_usage()
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    prompt = get("prompt_tokens") or 0
    completion = get("completion_tokens") or 0
    total = get("total_tokens") or (prompt + completion)
    return {"prompt_tokens": int(prompt), "completion_tokens": int(completion), "total_tokens": int(total)}


class LiteLLMBackend(LLMBackend):
    def __init__(self, prompt_caching: bool = False) -> None:
        self.prompt_caching = prompt_caching
        load_env()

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

    def _opencode_env(self) -> tuple[str | None, str | None]:
        api_key = next(
            (os.environ.get(name) for name in OPENCODE_KEY_ENVS if os.environ.get(name)),
            None,
        )
        api_base = next(
            (os.environ.get(name) for name in OPENCODE_BASE_ENVS if os.environ.get(name)),
            OPENCODE_DEFAULT_API_BASE,
        )
        return api_key, api_base

    def _opencode_messages_base(self, api_base: str) -> str:
        base = api_base.rstrip("/")
        for suffix in ("/chat/completions", "/messages", "/v1"):
            if base.endswith(suffix):
                return base[: -len(suffix)]
        return base or OPENCODE_DEFAULT_MESSAGES_API_BASE

    def _resolve_model_call(self, model: str) -> tuple[str, dict[str, Any]]:
        if not model.startswith(OPENCODE_PREFIX):
            return model, {}

        api_key, api_base = self._opencode_env()
        if not api_key:
            raise RuntimeError(
                "Set OPENCODE_API_KEY to use opencode/... models."
            )
        model_id = model[len(OPENCODE_PREFIX):]
        if model_id in OPENCODE_MESSAGES_MODELS:
            return f"anthropic/{model_id}", {
                "api_key": api_key,
                "api_base": self._opencode_messages_base(api_base),
            }
        return f"openai/{model_id}", {
            "api_key": api_key,
            "api_base": api_base,
        }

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
        for key, value in extra.items():
            if value is not None:
                kwargs[key] = value
        return kwargs

    def _with_cache_control(self, messages: list[dict]) -> list[dict]:
        """Mark the last system message as a cache breakpoint."""
        out = [dict(message) for message in messages]
        for message in reversed(out):
            if message.get("role") != "system":
                continue
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            elif isinstance(content, list) and content:
                last = dict(content[-1])
                last["cache_control"] = {"type": "ephemeral"}
                message["content"] = [*content[:-1], last]
            break
        return out

    async def complete(
        self, model: str, messages: list[dict], *,
        max_tokens: int | None = None, temperature: float | None = None,
        timeout: float | None = None, **kwargs: Any,
    ) -> CompletionResult:
        call_model, provider_kwargs = self._resolve_model_call(model)
        if self.prompt_caching and call_model.startswith("anthropic/"):
            messages = self._with_cache_control(messages)
        call_kwargs = self._call_kwargs(
            max_tokens=max_tokens, temperature=temperature, timeout=timeout, extra=kwargs
        )
        call_kwargs.update(provider_kwargs)
        resp = await self._litellm.acompletion(model=call_model, messages=messages, **call_kwargs)
        choice = resp.choices[0]
        content = getattr(choice.message, "content", None) or ""
        finish = getattr(choice, "finish_reason", None) or "stop"
        tool_calls = _tool_calls_to_list(getattr(choice.message, "tool_calls", None))
        return CompletionResult(
            content=content, model=model,
            usage=_usage_to_dict(getattr(resp, "usage", None)),
            finish_reason=finish, tool_calls=tool_calls, raw=resp,
        )

    async def stream(
        self, model: str, messages: list[dict], *,
        max_tokens: int | None = None, temperature: float | None = None,
        timeout: float | None = None, **kwargs: Any,
    ) -> AsyncIterator[str]:
        call_model, provider_kwargs = self._resolve_model_call(model)
        call_kwargs = self._call_kwargs(
            max_tokens=max_tokens, temperature=temperature, timeout=timeout, extra=kwargs
        )
        call_kwargs.update(provider_kwargs)
        resp = await self._litellm.acompletion(
            model=call_model, messages=messages, stream=True, **call_kwargs
        )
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
        if model.startswith(OPENCODE_PREFIX):
            api_key, _api_base = self._opencode_env()
            present = bool(api_key)
            self._env_cache[model] = present
            return present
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
