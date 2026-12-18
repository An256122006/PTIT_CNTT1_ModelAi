"""Admin endpoints for managing Ollama models via curl (protected by ADMIN_API_KEY)."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.auth import GatewayAPIError, require_admin_key
from app.clients import InferenceClient
from app.config import BackendConfig
from app.router import ModelRouter
from app.schemas import PullModelRequest

router = APIRouter(prefix="/admin/models", tags=["admin"])


def _get_ollama_backend(request: Request) -> BackendConfig:
    model_router: ModelRouter = request.app.state.model_router
    backend = model_router.enabled_backends().get("ollama")
    if backend is None:
        raise GatewayAPIError(
            message="Ollama backend is not enabled.",
            status_code=503,
            error_type="server_error",
            code="ollama_disabled",
        )
    return backend


@router.get("/running")
async def list_running_models(
    request: Request,
    _: str = Depends(require_admin_key),
) -> Dict[str, Any]:
    """List models currently loaded in GPU VRAM on Ollama."""
    client: InferenceClient = request.app.state.inference_client
    backend = _get_ollama_backend(request)
    return await client.list_ollama_running(backend)


@router.post("/pull", response_model=None)
async def pull_model(
    body: PullModelRequest,
    request: Request,
    _: str = Depends(require_admin_key),
):
    """Download/pull a new model into Ollama on the VPS."""
    client: InferenceClient = request.app.state.inference_client
    backend = _get_ollama_backend(request)

    if body.stream:
        stream_iter = await client.open_pull_stream(backend, body.model)
        return StreamingResponse(
            stream_iter,
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    result = await client.pull_ollama_model(backend, body.model)
    return {"model": body.model, "result": result}


@router.delete("/{model_name:path}")
async def delete_model(
    model_name: str,
    request: Request,
    _: str = Depends(require_admin_key),
) -> Dict[str, Any]:
    """Remove a downloaded model from Ollama."""
    client: InferenceClient = request.app.state.inference_client
    backend = _get_ollama_backend(request)
    await client.delete_ollama_model(backend, model_name)
    return {"deleted": model_name, "status": "ok"}
