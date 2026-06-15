"""OpenAI-compatible error responses and exception handlers."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from mofu.config.loader import ConfigError
from mofu.fusion.planner import AllPanelFailedError
from mofu.routing.resolver import NoBackendAvailableError, UnknownModelError


class AuthError(Exception):
    """Invalid or missing API key."""


def error_body(message: str, err_type: str, code: str | None = None) -> dict:
    return {"error": {"message": message, "type": err_type, "code": code}}


def error_response(status: int, message: str, err_type: str, code: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content=error_body(message, err_type, code))


def install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AuthError)
    async def _auth_error(_req: Request, exc: AuthError) -> JSONResponse:
        return error_response(401, str(exc) or "Invalid API key.", "authentication_error", "invalid_api_key")

    @app.exception_handler(UnknownModelError)
    async def _unknown_model(_req: Request, exc: UnknownModelError) -> JSONResponse:
        return error_response(404, str(exc), "invalid_request_error", "model_not_found")

    @app.exception_handler(NoBackendAvailableError)
    async def _no_backend(_req: Request, exc: NoBackendAvailableError) -> JSONResponse:
        return error_response(503, str(exc), "service_unavailable", "no_backend_available")

    @app.exception_handler(AllPanelFailedError)
    async def _all_panel_failed(_req: Request, exc: AllPanelFailedError) -> JSONResponse:
        return error_response(502, str(exc), "upstream_error", "all_panel_failed")

    @app.exception_handler(ConfigError)
    async def _config_error(_req: Request, exc: ConfigError) -> JSONResponse:
        return error_response(500, str(exc), "server_error", "config_error")
