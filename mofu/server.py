"""The Mofu HTTP layer: OpenAI-compatible API, request/response shapes, SSE
streaming, error handling, and the FastAPI app factory.

Request flow:  resolve(model) -> DirectPlan | FusionPlan -> backend (via fusion
planner for fusion plans, _execute_direct for direct) -> OpenAI-shaped response.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from time import perf_counter
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict

from mofu import __version__
from mofu.backend import CompletionResult, LLMBackend, get_default_backend
from mofu.config import ConfigError, MofuConfig, default_config, load_config
from mofu.fusion import (
    AllPanelFailedError,
    FusionResult,
    FusionTimeoutError,
    prepare_fusion,
    run_fusion,
    stream_synthesis,
)
from mofu.registry import Registry
from mofu.routing import (
    DirectPlan,
    FusionPlan,
    HealthTracker,
    NoBackendAvailableError,
    Resolver,
    UnknownModelError,
    classify_error,
)
from mofu.traces import Trace, TraceStore

DEFAULT_DIRECT_TIMEOUT = 120.0
_MANAGED_OPTION_KEYS = {"max_tokens", "temperature", "timeout"}


# --- OpenAI-compatible request/response shapes -----------------------------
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
        for key, value in (self.model_extra or {}).items():
            if key not in out and value is not None:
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
    model: str, content: str, usage: dict[str, int], *,
    completion_id: str | None = None, finish_reason: str = "stop",
    tool_calls: list[dict] | None = None, mofu_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant"}
    if tool_calls:
        # OpenAI tool-call shape: content is null, calls carried in tool_calls.
        message["content"] = None
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
    else:
        message["content"] = content
    body: dict[str, Any] = {
        "id": completion_id or new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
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
        "data": [{"id": n, "object": "model", "created": created, "owned_by": "mofu"} for n in model_names],
    }


def _build_chunk(completion_id: str, model: str, *, delta: dict | None = None, finish_reason: str | None = None) -> dict:
    return {
        "id": completion_id, "object": "chat.completion.chunk",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}],
    }


def _sse(data: dict | str) -> str:
    return f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n"


async def stream_completion(
    model: str, deltas: AsyncIterator[str], *, completion_id: str | None = None,
) -> AsyncIterator[str]:
    """Wrap a stream of text deltas into OpenAI chat.completion.chunk SSE events."""
    cid = completion_id or new_completion_id()
    yield _sse(_build_chunk(cid, model, delta={"role": "assistant"}))
    try:
        async for text in deltas:
            if text:
                yield _sse(_build_chunk(cid, model, delta={"content": text}))
    finally:
        yield _sse(_build_chunk(cid, model, delta={}, finish_reason="stop"))
        yield _sse("[DONE]")


async def stream_tool_calls(
    model: str, tool_calls: list[dict], *, completion_id: str | None = None,
) -> AsyncIterator[str]:
    """Emit a selected tool call as SSE chunks (one buffered tool-call delta, then
    a tool_calls finish). Streaming per-token tool-call deltas is out of scope."""
    cid = completion_id or new_completion_id()
    indexed = [{**tc, "index": i} for i, tc in enumerate(tool_calls)]
    yield _sse(_build_chunk(cid, model, delta={"role": "assistant", "tool_calls": indexed}))
    yield _sse(_build_chunk(cid, model, delta={}, finish_reason="tool_calls"))
    yield _sse("[DONE]")


# --- Errors ----------------------------------------------------------------
class AuthError(Exception):
    """Invalid or missing API key."""


def _error_response(status: int, message: str, err_type: str, code: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": err_type, "code": code}})


def _install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AuthError)
    async def _auth(_r: Request, exc: AuthError) -> JSONResponse:
        return _error_response(401, str(exc) or "Invalid API key.", "authentication_error", "invalid_api_key")

    @app.exception_handler(UnknownModelError)
    async def _unknown(_r: Request, exc: UnknownModelError) -> JSONResponse:
        return _error_response(404, str(exc), "invalid_request_error", "model_not_found")

    @app.exception_handler(NoBackendAvailableError)
    async def _no_backend(_r: Request, exc: NoBackendAvailableError) -> JSONResponse:
        return _error_response(503, str(exc), "service_unavailable", "no_backend_available")

    @app.exception_handler(AllPanelFailedError)
    async def _all_panel(_r: Request, exc: AllPanelFailedError) -> JSONResponse:
        return _error_response(502, str(exc), "upstream_error", "all_panel_failed")

    @app.exception_handler(FusionTimeoutError)
    async def _fusion_timeout(_r: Request, exc: FusionTimeoutError) -> JSONResponse:
        return _error_response(504, str(exc), "timeout_error", "fusion_timeout")

    @app.exception_handler(ConfigError)
    async def _config(_r: Request, exc: ConfigError) -> JSONResponse:
        return _error_response(500, str(exc), "server_error", "config_error")


# --- App state + helpers ---------------------------------------------------
@dataclass
class AppState:
    config: MofuConfig
    backend: LLMBackend
    registry: Registry
    health: HealthTracker
    resolver: Resolver
    trace_store: TraceStore | None

    def cost(self, model: str, usage: dict) -> float:
        try:
            return self.registry.estimate_cost(model, usage)
        except Exception:
            return 0.0


def _require_auth(request: Request) -> None:
    state: AppState = request.app.state.mofu
    expected = state.config.server.api_key
    if not expected:
        return
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else request.headers.get("x-api-key", "").strip()
    if token != expected:
        raise AuthError("Invalid API key. Use the api_key from your Mofu config.")


async def _execute_direct(
    state: AppState, plan: DirectPlan, messages: list[dict],
    *, temperature: float | None, max_tokens: int | None, timeout: float, extra: dict[str, Any],
) -> tuple[CompletionResult, list[dict]]:
    """Run a direct completion with simple fallback across candidates."""
    candidates = plan.candidates or [plan.model]
    attempts: list[dict] = []
    last_exc: Exception | None = None
    for model in candidates:
        start = perf_counter()
        try:
            result = await state.backend.complete(
                model, messages, max_tokens=max_tokens, temperature=temperature,
                timeout=timeout, **extra,
            )
            state.health.record_success(model)
            attempts.append({"model": model, "ok": True, "latency_ms": int((perf_counter() - start) * 1000)})
            return result, attempts
        except Exception as exc:  # noqa: BLE001
            reason = classify_error(exc)
            state.health.record_failure(model, reason)
            attempts.append({"model": model, "ok": False, "latency_ms": int((perf_counter() - start) * 1000),
                             "reason": reason, "error": str(exc)})
            last_exc = exc
            if not (state.config.fallbacks.allow and reason in state.config.fallbacks.on):
                break
    raise last_exc or NoBackendAvailableError(f"No backend succeeded for {plan.virtual_model}")


def _direct_trace(plan: DirectPlan, attempts: list[dict], latency_ms: int) -> Trace:
    used = next((a["model"] for a in attempts if a.get("ok")), plan.model)
    ok = any(a.get("ok") for a in attempts)
    return Trace(
        request_id=f"req_{uuid.uuid4().hex}", timestamp=time.time(),
        virtual_model=plan.virtual_model, mode="direct", panel_models=[],
        synthesizer_model=used, latency_ms=latency_ms, per_model=attempts,
        final_status="ok" if ok else "error",
        error_summary=None if ok else "; ".join(a.get("error", "") for a in attempts if not a.get("ok")),
    )


def _fusion_trace(state: AppState, result: FusionResult, latency_ms: int) -> Trace:
    ctx = result.context
    per_model: list[dict] = []
    cost = 0.0
    for p in ctx.panel_outputs:
        per_model.append({"role": "panel", "model": p.model, "ok": p.ok,
                          "latency_ms": p.latency_ms, "reason": p.error_reason})
        if p.ok:
            cost += state.cost(p.model, p.usage)
    if ctx.judge:
        per_model.append({"role": "judge", "model": ctx.judge.model, "ok": ctx.judge.ok,
                          "latency_ms": ctx.judge.latency_ms, "parsed": ctx.judge.parsed})
        cost += state.cost(ctx.judge.model or "", ctx.judge.usage)
    if ctx.action and ctx.action.judge:
        aj = ctx.action.judge
        per_model.append({"role": "action_judge", "model": aj.model, "ok": aj.ok,
                          "latency_ms": aj.latency_ms, "parsed": aj.parsed})
        cost += state.cost(aj.model or "", aj.usage)
    if result.synth:
        per_model.append({"role": "synthesizer", "model": result.synth.model,
                          "ok": result.synth.ok, "latency_ms": result.synth.latency_ms})
        cost += state.cost(result.synth.model, result.synth.usage)
    return Trace(
        request_id=f"req_{uuid.uuid4().hex}", timestamp=time.time(),
        virtual_model=ctx.plan.virtual_model, mode="fusion",
        panel_models=[p.model for p in ctx.panel_outputs],
        judge_model=ctx.judge.model if ctx.judge else None,
        synthesizer_model=result.synthesizer_model, latency_ms=latency_ms,
        per_model=per_model, approx_cost=round(cost, 6),
        final_status=result.final_status, error_summary="; ".join(result.warnings) or None,
    )


def _save_trace(state: AppState, trace: Trace) -> None:
    if state.trace_store is None:
        return
    try:
        state.trace_store.write(trace)
    except Exception:  # pragma: no cover - tracing must never break a request
        pass


def _fusion_meta(result: FusionResult) -> dict[str, Any]:
    ctx = result.context
    action = ctx.action
    return {
        "mode": "fusion", "virtual_model": ctx.plan.virtual_model,
        "turn": "action" if action else "answer",
        "panel_models": [p.model for p in ctx.panel_outputs],
        "panel_ok": [p.model for p in ctx.successes],
        "judge_model": (action.judge.model if action and action.judge else None)
                       if action else (ctx.judge.model if ctx.judge else None),
        "synthesizer_model": result.synthesizer_model,
        "action_method": action.method if action else None,
        "final_status": result.final_status, "warnings": result.warnings,
    }


# --- App factory -----------------------------------------------------------
def create_app(
    config: MofuConfig | None = None, *,
    backend: LLMBackend | None = None, trace_store: TraceStore | None | bool = None,
) -> FastAPI:
    """Build the Mofu app. ``config`` defaults to the loaded file (or built-in
    defaults); ``backend`` defaults to LiteLLM; pass ``trace_store=False`` to
    disable tracing (used in tests)."""
    if config is None:
        try:
            config = load_config()
        except Exception:
            config = default_config()
    if backend is None:
        backend = get_default_backend()

    if trace_store is False:
        store: TraceStore | None = None
    elif isinstance(trace_store, TraceStore):
        store = trace_store
    else:
        try:
            store = TraceStore()
        except Exception:
            store = None

    registry = Registry(config.registry.aliases)
    health = HealthTracker()
    resolver = Resolver(config, backend, registry=registry, health=health)
    state = AppState(config=config, backend=backend, registry=registry,
                     health=health, resolver=resolver, trace_store=store)

    app = FastAPI(title="Mofu", version=__version__)
    app.state.mofu = state
    _install_exception_handlers(app)

    @app.get("/health")
    async def health_check() -> dict:
        return {"status": "ok", "version": __version__, "models": config.model_names()}

    @app.get("/v1/models", dependencies=[Depends(_require_auth)])
    async def list_models() -> dict:
        return build_models_list(config.model_names())

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
    async def chat_completions(req: ChatCompletionRequest):
        plan = state.resolver.resolve(req.model)
        if isinstance(plan, FusionPlan):
            return await _handle_fusion(state, plan, req.messages,
                                        temperature=req.temperature, stream=req.stream, include_meta=True,
                                        tools=req.tools, tool_choice=req.tool_choice)
        return await _handle_direct(state, plan, req)

    @app.post("/v1/fusion", dependencies=[Depends(_require_auth)])
    async def fusion_endpoint(req: FusionRequest):
        plan = state.resolver.resolve(req.model)
        if not isinstance(plan, FusionPlan):
            return JSONResponse(status_code=400, content={"error": {
                "message": f"'{req.model}' is not a fusion model. "
                           f"Use a fusion virtual model (e.g. mofu/fusion-coder).",
                "type": "invalid_request_error", "code": "not_a_fusion_model"}})
        return await _handle_fusion(state, plan, req.messages,
                                    temperature=req.temperature, stream=req.stream, include_meta=True)

    @app.get("/mofu/traces", dependencies=[Depends(_require_auth)])
    async def get_traces(limit: int = 50) -> dict:
        return {"traces": state.trace_store.recent(limit) if state.trace_store else []}

    @app.get("/mofu/registry", dependencies=[Depends(_require_auth)])
    async def get_registry() -> dict:
        channels = {name: state.resolver.resolve_channel(name) for name in config.channels}
        return {"aliases": registry.aliases, "channels_resolved": channels}

    return app


async def _handle_direct(state: AppState, plan: DirectPlan, req: ChatCompletionRequest):
    config_options = dict(plan.options)
    extra = {k: v for k, v in config_options.items() if k not in _MANAGED_OPTION_KEYS}
    extra.update(req.passthrough_kwargs())
    temperature = (
        req.temperature if req.temperature is not None
        else config_options.get("temperature")
    )
    max_tokens = (
        req.max_tokens if req.max_tokens is not None
        else config_options.get("max_tokens")
    )
    timeout = float(config_options.get("timeout", DEFAULT_DIRECT_TIMEOUT))
    if req.stream:
        async def deltas():
            async for d in state.backend.stream(
                plan.model, req.messages, max_tokens=max_tokens,
                temperature=temperature, timeout=timeout, **extra,
            ):
                yield d
        return StreamingResponse(stream_completion(plan.virtual_model, deltas()), media_type="text/event-stream")

    start = perf_counter()
    result, attempts = await _execute_direct(
        state, plan, req.messages, temperature=temperature, max_tokens=max_tokens,
        timeout=timeout, extra=extra,
    )
    trace = _direct_trace(plan, attempts, int((perf_counter() - start) * 1000))
    trace.approx_cost = state.cost(result.model, result.usage)
    _save_trace(state, trace)
    return build_chat_completion(
        plan.virtual_model, result.content, result.usage,
        finish_reason=result.finish_reason, tool_calls=result.tool_calls,
    )


async def _handle_fusion(
    state: AppState, plan: FusionPlan, messages: list[dict],
    *, temperature: float | None, stream: bool, include_meta: bool,
    tools: list[dict] | None = None, tool_choice: Any | None = None,
):
    if stream:
        # Run panel + (judge | action selection) eagerly so an all-panel failure
        # surfaces as a normal error response *before* the streaming body is
        # committed.
        ctx = await prepare_fusion(
            state.backend, plan, messages, temperature=temperature, health=state.health,
            tools=tools, tool_choice=tool_choice,
        )
        if ctx.action is not None:
            # Action turn: emit the selected tool call as one buffered chunk.
            return StreamingResponse(
                stream_tool_calls(plan.virtual_model, ctx.action.tool_calls),
                media_type="text/event-stream",
            )
        if plan.output == "pick":
            async def _one() -> AsyncIterator[str]:
                yield ctx.successes[0].content or ""

            return StreamingResponse(
                stream_completion(plan.virtual_model, _one()),
                media_type="text/event-stream",
            )
        return StreamingResponse(
            stream_completion(
                plan.virtual_model,
                stream_synthesis(state.backend, plan, ctx, temperature=temperature, health=state.health),
            ),
            media_type="text/event-stream",
        )

    start = perf_counter()
    result = await run_fusion(
        state.backend, plan, messages, temperature=temperature, health=state.health,
        tools=tools, tool_choice=tool_choice,
    )
    trace = _fusion_trace(state, result, int((perf_counter() - start) * 1000))
    _save_trace(state, trace)
    return build_chat_completion(
        plan.virtual_model, result.content, result.usage,
        completion_id=new_completion_id(), tool_calls=result.tool_calls,
        mofu_meta=_fusion_meta(result) if include_meta else None,
    )
