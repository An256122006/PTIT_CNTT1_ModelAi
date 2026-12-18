"""Health check endpoint."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.clients import InferenceClient
from app.router import ModelRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> JSONResponse:
    """Report gateway and upstream backend status."""
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client
    backends = model_router.enabled_backends()

    checks = await asyncio.gather(
        *(client.check_backend_health(cfg) for cfg in backends.values())
    )
    backend_status = dict(zip(backends.keys(), checks))
    all_ok = all(item.get("status") == "ok" for item in backend_status.values())

    payload = {
        "status": "ok" if all_ok else "degraded",
        "default_model": model_router.default_model,
        "backends": backend_status,
    }
    return JSONResponse(status_code=200 if all_ok else 503, content=payload)
