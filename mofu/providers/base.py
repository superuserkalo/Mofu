"""Backend abstraction. The rest of Mofu talks to ``LLMBackend``, never to
LiteLLM (or any provider SDK) directly. This keeps room for future native
adapters (Codex/Claude local modes, OpenRouter direct, Ollama direct, …).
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
    async def complete(
        self,
        model: str,
        messages: list[dict],
        **kwargs: Any,
    ) -> CompletionResult:
        """Run a non-streaming completion and return a normalized result."""
        raise NotImplementedError

    @abstractmethod
    def stream(
        self,
        model: str,
        messages: list[dict],
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Yield text deltas for a streaming completion."""
        raise NotImplementedError

    def keys_present(self, model: str) -> bool:
        """Whether this model is usable now (provider key set, or local).

        Default is permissive (True): unknown models are assumed usable and the
        runtime decides. Backends that can introspect the environment should
        override this.
        """
        return True
