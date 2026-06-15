"""OpenAI-compatible request/response shapes and builders."""

from __future__ import annotations

import time
import uuid
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatCompletionRequest(BaseModel):
    """Minimum OpenAI chat-completions request shape (extra fields allowed)."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, Any]]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    top_p: float | None = None
    stop: Any | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    response_format: dict[str, Any] | None = None

    def passthrough_kwargs(self) -> dict[str, Any]:
        """Optional params safe to forward to a *direct* backend call."""
        out: dict[str, Any] = {}
        for key in ("top_p", "stop", "tools", "tool_choice", "response_format"):
            value = getattr(self, key, None)
            if value is not None:
                out[key] = value
        return out


class FusionRequest(BaseModel):
    """Body for POST /v1/fusion. Like a chat request but always runs fusion."""

    model_config = ConfigDict(extra="allow")

    model: str = "mofu/fusion-coder"
    messages: list[dict[str, Any]]
    temperature: float | None = None
    max_tokens: int | None = None
    stream: bool = False


def new_completion_id() -> str:
    return f"chatcmpl_mofu_{uuid.uuid4().hex}"


def build_chat_completion(
    model: str,
    content: str,
    usage: dict[str, int],
    *,
    completion_id: str | None = None,
    finish_reason: str = "stop",
    mofu_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": completion_id or new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }
    if mofu_meta:
        body["mofu"] = mofu_meta
    return body


def build_models_list(model_names: list[str]) -> dict[str, Any]:
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": created, "owned_by": "mofu"}
            for name in model_names
        ],
    }


def build_chunk(
    completion_id: str,
    model: str,
    *,
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta or {},
                "finish_reason": finish_reason,
            }
        ],
    }
