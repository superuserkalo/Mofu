"""The Mofu FastAPI server: OpenAI-compatible northbound API."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from mofu import __version__
from mofu.api.errors import AuthError, install_exception_handlers
from mofu.api.openai_compat import (
    ChatCompletionRequest,
    FusionRequest,
    build_chat_completion,
    build_models_list,
    new_completion_id,
)
from mofu.api.streaming import stream_completion
from mofu.config.loader import default_config, load_config
from mofu.config.schema import MofuConfig
from mofu.fusion.planner import (
    FusionResult,
    prepare_fusion,
    run_fusion,
    stream_synthesis,
)
from mofu.providers.base import CompletionResult, LLMBackend
from mofu.registry.models import Registry
from mofu.registry.pricing import estimate_cost
from mofu.routing.fallbacks import HealthTracker, classify_error
from mofu.routing.resolver import (
    DirectPlan,
    FusionPlan,
    NoBackendAvailableError,
    Resolver,
)
from mofu.traces.schema import Trace
from mofu.traces.store import TraceStore

DEFAULT_DIRECT_TIMEOUT = 120.0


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
            return estimate_cost(self.registry.get_endpoint(model).pricing, usage)
        except Exception:
            return 0.0


# --- helpers ---------------------------------------------------------------
def _require_auth(request: Request) -> None:
    state: AppState = request.app.state.mofu
    expected = state.config.server.api_key
    if not expected:
        return
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
    else:
        token = request.headers.get("x-api-key", "").strip()
    if token != expected:
        raise AuthError("Invalid API key. Use the api_key from your Mofu config.")


async def _execute_direct(
    state: AppState,
    plan: DirectPlan,
    messages: list[dict],
    *,
    temperature: float | None,
    max_tokens: int | None,
    extra: dict[str, Any],
) -> tuple[CompletionResult, list[dict]]:
    """Run a direct completion with simple fallback across candidates."""
    candidates = plan.candidates or [plan.model]
    attempts: list[dict] = []
    last_exc: Exception | None = None
    for model in candidates:
        start = perf_counter()
        try:
            result = await state.backend.complete(
                model,
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=DEFAULT_DIRECT_TIMEOUT,
                **extra,
            )
            elapsed = int((perf_counter() - start) * 1000)
            state.health.record_success(model)
            attempts.append({"model": model, "ok": True, "latency_ms": elapsed})
            return result, attempts
        except Exception as exc:  # noqa: BLE001
            elapsed = int((perf_counter() - start) * 1000)
            reason = classify_error(exc)
            state.health.record_failure(model, reason)
            attempts.append(
                {"model": model, "ok": False, "latency_ms": elapsed,
                 "reason": reason, "error": str(exc)}
            )
            last_exc = exc
            if not (state.config.fallbacks.allow and reason in state.config.fallbacks.on):
                break
    raise last_exc or NoBackendAvailableError(f"No backend succeeded for {plan.virtual_model}")


def _direct_trace(state: AppState, plan: DirectPlan, attempts: list[dict], latency_ms: int) -> Trace:
    used = next((a["model"] for a in attempts if a.get("ok")), plan.model)
    ok = any(a.get("ok") for a in attempts)
    return Trace(
        request_id=f"req_{uuid.uuid4().hex}",
        timestamp=time.time(),
        virtual_model=plan.virtual_model,
        mode="direct",
        panel_models=[],
        judge_model=None,
        synthesizer_model=used,
        latency_ms=latency_ms,
        per_model=attempts,
        approx_cost=0.0,
        final_status="ok" if ok else "error",
        error_summary=None if ok else "; ".join(a.get("error", "") for a in attempts if not a.get("ok")),
    )


def _fusion_trace(state: AppState, result: FusionResult, latency_ms: int) -> Trace:
    ctx = result.context
    per_model: list[dict] = []
    cost = 0.0
    for p in ctx.panel_outputs:
        per_model.append(
            {"role": "panel", "model": p.model, "ok": p.ok,
             "latency_ms": p.latency_ms, "reason": p.error_reason}
        )
        if p.ok:
            cost += state.cost(p.model, p.usage)
    if ctx.judge:
        per_model.append(
            {"role": "judge", "model": ctx.judge.model, "ok": ctx.judge.ok,
             "latency_ms": ctx.judge.latency_ms, "parsed": ctx.judge.parsed}
        )
        cost += state.cost(ctx.judge.model or "", ctx.judge.usage)
    if result.synth:
        per_model.append(
            {"role": "synthesizer", "model": result.synth.model,
             "ok": result.synth.ok, "latency_ms": result.synth.latency_ms}
        )
        cost += state.cost(result.synth.model, result.synth.usage)
    return Trace(
        request_id=f"req_{uuid.uuid4().hex}",
        timestamp=time.time(),
        virtual_model=ctx.plan.virtual_model,
        mode="fusion",
        panel_models=[p.model for p in ctx.panel_outputs],
        judge_model=ctx.judge.model if ctx.judge else None,
        synthesizer_model=result.synthesizer_model,
        latency_ms=latency_ms,
        per_model=per_model,
        approx_cost=round(cost, 6),
        final_status=result.final_status,
        error_summary="; ".join(result.warnings) or None,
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
    return {
        "mode": "fusion",
        "virtual_model": ctx.plan.virtual_model,
        "panel_models": [p.model for p in ctx.panel_outputs],
        "panel_ok": [p.model for p in ctx.successes],
        "judge_model": ctx.judge.model if ctx.judge else None,
        "synthesizer_model": result.synthesizer_model,
        "final_status": result.final_status,
        "warnings": result.warnings,
    }


# --- app factory -----------------------------------------------------------
def create_app(
    config: MofuConfig | None = None,
    *,
    backend: LLMBackend | None = None,
    trace_store: TraceStore | None | bool = None,
) -> FastAPI:
    """Build the Mofu app.

    ``config`` defaults to the loaded config file (or built-in defaults if none).
    ``backend`` defaults to the LiteLLM backend. Pass ``trace_store=False`` to
    disable tracing (used in tests).
    """
    if config is None:
        try:
            config = load_config()
        except Exception:
            config = default_config()
    if backend is None:
        from mofu.providers import get_default_backend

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
    state = AppState(
        config=config, backend=backend, registry=registry,
        health=health, resolver=resolver, trace_store=store,
    )

    app = FastAPI(title="Mofu", version=__version__)
    app.state.mofu = state
    install_exception_handlers(app)

    @app.get("/health")
    async def health_check() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "models": config.model_names(),
        }

    @app.get("/v1/models", dependencies=[Depends(_require_auth)])
    async def list_models() -> dict:
        return build_models_list(config.model_names())

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
    async def chat_completions(req: ChatCompletionRequest):
        plan = state.resolver.resolve(req.model)
        if isinstance(plan, FusionPlan):
            return await _handle_fusion(
                state, plan, req.messages,
                temperature=req.temperature, stream=req.stream,
                include_meta=True,
            )
        return await _handle_direct(state, plan, req)

    @app.post("/v1/fusion", dependencies=[Depends(_require_auth)])
    async def fusion_endpoint(req: FusionRequest):
        plan = state.resolver.resolve(req.model)
        if not isinstance(plan, FusionPlan):
            return JSONResponse(
                status_code=400,
                content={"error": {
                    "message": f"'{req.model}' is not a fusion model. "
                               f"Use a fusion virtual model (e.g. mofu/fusion-coder).",
                    "type": "invalid_request_error", "code": "not_a_fusion_model"}},
            )
        return await _handle_fusion(
            state, plan, req.messages,
            temperature=req.temperature, stream=req.stream, include_meta=True,
        )

    @app.get("/mofu/traces", dependencies=[Depends(_require_auth)])
    async def get_traces(limit: int = 50) -> dict:
        if state.trace_store is None:
            return {"traces": []}
        return {"traces": state.trace_store.recent(limit)}

    @app.get("/mofu/registry", dependencies=[Depends(_require_auth)])
    async def get_registry() -> dict:
        channels = {
            name: state.resolver.resolve_channel(name)
            for name in config.channels
        }
        return {"aliases": registry.aliases, "channels_resolved": channels}

    return app


async def _handle_direct(state: AppState, plan: DirectPlan, req: ChatCompletionRequest):
    extra = req.passthrough_kwargs()
    if req.stream:
        async def deltas():
            async for d in state.backend.stream(
                plan.model, req.messages,
                max_tokens=req.max_tokens, temperature=req.temperature,
                timeout=DEFAULT_DIRECT_TIMEOUT, **extra,
            ):
                yield d
        return StreamingResponse(
            stream_completion(plan.virtual_model, deltas()),
            media_type="text/event-stream",
        )

    start = perf_counter()
    result, attempts = await _execute_direct(
        state, plan, req.messages,
        temperature=req.temperature, max_tokens=req.max_tokens, extra=extra,
    )
    latency = int((perf_counter() - start) * 1000)
    trace = _direct_trace(state, plan, attempts, latency)
    trace.approx_cost = state.cost(result.model, result.usage)
    _save_trace(state, trace)
    return build_chat_completion(
        plan.virtual_model, result.content, result.usage,
        finish_reason=result.finish_reason,
    )


async def _handle_fusion(
    state: AppState,
    plan: FusionPlan,
    messages: list[dict],
    *,
    temperature: float | None,
    stream: bool,
    include_meta: bool,
):
    if stream:
        # Run panel + judge eagerly so an all-panel failure surfaces as a normal
        # error response *before* the streaming body is committed.
        ctx = await prepare_fusion(
            state.backend, plan, messages,
            temperature=temperature, health=state.health,
        )
        return StreamingResponse(
            stream_completion(
                plan.virtual_model,
                stream_synthesis(
                    state.backend, plan, ctx,
                    temperature=temperature, health=state.health,
                ),
            ),
            media_type="text/event-stream",
        )

    start = perf_counter()
    result = await run_fusion(
        state.backend, plan, messages,
        temperature=temperature, health=state.health,
    )
    latency = int((perf_counter() - start) * 1000)
    trace = _fusion_trace(state, result, latency)
    _save_trace(state, trace)
    completion_id = new_completion_id()
    return build_chat_completion(
        plan.virtual_model, result.content, result.usage,
        completion_id=completion_id,
        mofu_meta=_fusion_meta(result) if include_meta else None,
    )
