"""OpenAI-compatible /v1/chat/completions and simple /v1/ask Q&A endpoints."""

from __future__ import annotations

import time
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import GatewayAPIError, require_api_key
from app.clients import InferenceClient
from app.router import ModelRouter, ResolvedModel
from app.schemas import ChatCompletionRequest, SimpleAskRequest, SimpleAskResponse

router = APIRouter(prefix="/v1", tags=["chat"])


def _inject_default_system_prompt(
    messages: List[Dict[str, Any]],
    resolved: ResolvedModel,
) -> List[Dict[str, Any]]:
    if not resolved.default_system_prompt:
        return messages
    has_system = any(m.get("role") in ("system", "developer") for m in messages)
    if has_system:
        return messages
    return [{"role": "system", "content": resolved.default_system_prompt}, *messages]


@router.post("/chat/completions", response_model=None)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    _: str = Depends(require_api_key),
):
    """OpenAI-compatible chat completion endpoint supporting streaming (SSE) and multi-model routing."""
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    resolved = model_router.resolve(body.model)
    payload = body.model_dump(exclude_none=True)
    payload["messages"] = _inject_default_system_prompt(payload["messages"], resolved)

    extra_headers = {
        "X-Model-Backend": resolved.backend_name,
        "X-Upstream-Model": resolved.upstream_model,
    }

    if body.stream:
        _, byte_stream = await client.open_chat_stream(resolved, payload)
        return StreamingResponse(
            byte_stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                **extra_headers,
            },
        )

    result = await client.chat_completion(resolved, payload)
    return JSONResponse(content=result, headers=extra_headers)


@router.post("/ask", response_model=SimpleAskResponse)
async def simple_ask(
    body: SimpleAskRequest,
    request: Request,
    _: str = Depends(require_api_key),
) -> SimpleAskResponse:
    """Simplified single-turn Q&A endpoint designed for quick curl commands."""
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    resolved = model_router.resolve(body.model)
    messages: List[Dict[str, Any]] = []
    if body.system:
        messages.append({"role": "system", "content": body.system})
    messages.append({"role": "user", "content": body.question})
    messages = _inject_default_system_prompt(messages, resolved)

    payload: Dict[str, Any] = {
        "messages": messages,
        "stream": False,
    }
    if body.temperature is not None:
        payload["temperature"] = body.temperature
    if body.max_tokens is not None:
        payload["max_tokens"] = body.max_tokens

    start = time.perf_counter()
    result = await client.chat_completion(resolved, payload)
    latency_ms = int((time.perf_counter() - start) * 1000)

    choices = result.get("choices") or []
    if not choices:
        raise GatewayAPIError(
            message="Backend returned an empty choices list.",
            status_code=502,
            error_type="server_error",
            code="empty_completion",
        )

    message_obj = choices[0].get("message") or {}
    answer = message_obj.get("content") or ""

    return SimpleAskResponse(
        model=resolved.requested_id,
        backend=resolved.backend_name,
        answer=answer,
        usage=result.get("usage"),
        latency_ms=latency_ms,
    )
