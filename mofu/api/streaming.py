"""SSE helpers for OpenAI-compatible streaming responses."""

from __future__ import annotations

import json
from typing import AsyncIterator

from mofu.api.openai_compat import build_chunk, new_completion_id


def _sse(data: dict | str) -> str:
    if isinstance(data, str):
        return f"data: {data}\n\n"
    return f"data: {json.dumps(data)}\n\n"


async def stream_completion(
    model: str,
    deltas: AsyncIterator[str],
    *,
    completion_id: str | None = None,
) -> AsyncIterator[str]:
    """Wrap a stream of text deltas into OpenAI chat.completion.chunk SSE events."""
    cid = completion_id or new_completion_id()
    # Opening chunk announces the assistant role.
    yield _sse(build_chunk(cid, model, delta={"role": "assistant"}))
    try:
        async for text in deltas:
            if text:
                yield _sse(build_chunk(cid, model, delta={"content": text}))
    finally:
        yield _sse(build_chunk(cid, model, delta={}, finish_reason="stop"))
        yield _sse("[DONE]")
