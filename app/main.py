"""FastAPI application factory and entrypoint for Multi-Model AI Gateway."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from app.auth import GatewayAPIError
from app.clients import InferenceClient
from app.config import ModelsFileConfig, Settings, get_settings, load_models_config
from app.continuation import ConversationSessionStore
from app.rate_limit import SlidingWindowRateLimiter
from app.router import ModelRouter
from app.routes import admin, chat, health, models
from app.web_ui import WEB_CHAT_HTML


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def create_app(
    settings: Optional[Settings] = None,
    models_cfg: Optional[ModelsFileConfig] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> FastAPI:
    """Create and wire the FastAPI gateway application."""
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)
    logger = logging.getLogger("gateway")

    loaded_models = models_cfg or load_models_config(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_client = http_client is None
        client = http_client or httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(
                connect=cfg.connect_timeout_seconds,
                read=cfg.request_timeout_seconds,
                write=30.0,
                pool=10.0,
            ),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        app.state.settings = cfg
        app.state.models_cfg = loaded_models
        app.state.model_router = ModelRouter(loaded_models, cfg)
        app.state.rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit_rpm)
        app.state.session_store = ConversationSessionStore()
        app.state.http_client = client
        app.state.inference_client = InferenceClient(client)

        if not cfg.parsed_api_keys() and not cfg.allow_anonymous:
            logger.warning(
                "API_KEYS is empty and ALLOW_ANONYMOUS=false. "
                "All authenticated endpoints will reject requests until API_KEYS is set."
            )
        logger.info(
            "Gateway ready | default_model=%s | backends=%s | aliases=%d",
            loaded_models.default_model,
            list(app.state.model_router.enabled_backends().keys()),
            len(app.state.model_router.configured_aliases()),
        )
        try:
            yield
        finally:
            if owns_client:
                await client.aclose()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "OpenAI-compatible multi-model Q&A gateway for self-hosted Ollama / vLLM "
            "models on a GPU VPS."
        ),
        lifespan=lifespan,
    )

    cors_origins = cfg.parsed_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[
                "X-Model-Used",
                "X-Model-Backend",
                "X-Upstream-Model",
                "X-Fallback-From",
                "X-Continued-By",
                "X-Models-Chain",
                "X-Format-Mode",
                "X-Response-Time-Ms",
            ],
        )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = int((time.perf_counter() - start) * 1000)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = str(duration_ms)
        rate_headers = getattr(request.state, "rate_limit_headers", None)
        if isinstance(rate_headers, dict):
            for k, v in rate_headers.items():
                response.headers.setdefault(k, v)

        logger.info(
            "%s %s -> %s (%dms) [req=%s]",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response

    @app.exception_handler(GatewayAPIError)
    async def gateway_error_handler(_request: Request, exc: GatewayAPIError):
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_payload(),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "Invalid request payload.",
                    "type": "invalid_request_error",
                    "code": "validation_error",
                    "details": exc.errors(),
                }
            },
        )

    @app.get("/", tags=["health"], response_model=None)
    async def root(request: Request):
        accept = (request.headers.get("accept") or "").lower()
        if "text/html" in accept and "application/json" not in accept:
            return HTMLResponse(content=WEB_CHAT_HTML)
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "web_ui": "/chat",
            "docs": "/docs",
            "endpoints": {
                "health": "GET /health",
                "list_models": "GET /v1/models (or GET /m for compact text list)",
                "chat_completions": "POST /v1/chat/completions",
                "simple_ask": "POST /v1/ask",
                "quick_text": "POST /q or /q/{model} (e.g. /q/1, /q/ds, /q/fast)",
            },
        }

    @app.get("/chat", tags=["web"], response_class=HTMLResponse)
    async def web_chat_page():
        return HTMLResponse(content=WEB_CHAT_HTML)

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(models.quick_router)
    app.include_router(chat.router)
    app.include_router(chat.quick_router)
    app.include_router(admin.router)

    return app


app = create_app()
