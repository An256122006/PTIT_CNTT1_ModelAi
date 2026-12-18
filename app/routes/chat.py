"""OpenAI-compatible /v1/chat/completions and simple /v1/ask Q&A endpoints."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from app.auth import GatewayAPIError, require_api_key
from app.clients import InferenceClient
from app.config import Settings
from app.router import ModelRouter, ResolvedModel
from app.schemas import ChatCompletionRequest, SimpleAskRequest, SimpleAskResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["chat"])
quick_router = APIRouter(tags=["quick"])

_FALLBACK_STATUS_CODES = {429, 502, 503, 504}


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


def _should_allow_fallback(request: Request, settings: Settings) -> bool:
    if not settings.auto_fallback:
        return False
    disable_hdr = (request.headers.get("X-Disable-Fallback") or "").strip().lower()
    return disable_hdr not in ("1", "true", "yes")


@router.post("/chat/completions", response_model=None)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    _: str = Depends(require_api_key),
):
    """OpenAI-compatible chat completion endpoint supporting streaming (SSE), multi-model routing, and fallback."""
    settings: Settings = request.app.state.settings
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    allow_fb = _should_allow_fallback(request, settings)
    chain = model_router.resolve_chain(body.model, allow_fallback=allow_fb)
    primary = chain[0]
    base_payload = body.model_dump(exclude_none=True)

    last_error: GatewayAPIError | None = None
    for idx, candidate in enumerate(chain):
        payload = {
            **base_payload,
            "messages": _inject_default_system_prompt(base_payload["messages"], candidate),
        }
        extra_headers = {
            "X-Model-Backend": candidate.backend_name,
            "X-Upstream-Model": candidate.upstream_model,
        }
        if idx > 0:
            extra_headers["X-Fallback-From"] = primary.requested_id

        try:
            if body.stream:
                _, byte_stream = await client.open_chat_stream(candidate, payload)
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

            attempt_timeout = (
                settings.fallback_attempt_timeout_seconds
                if idx + 1 < len(chain) and settings.fallback_attempt_timeout_seconds > 0
                else None
            )
            result = await client.chat_completion(candidate, payload, timeout=attempt_timeout)
            return JSONResponse(content=result, headers=extra_headers)
        except GatewayAPIError as exc:
            last_error = exc
            has_next = idx + 1 < len(chain)
            if has_next and exc.status_code in _FALLBACK_STATUS_CODES:
                logger.warning(
                    "Model '%s' (%s) returned %s; falling back to '%s'",
                    candidate.requested_id,
                    candidate.backend_name,
                    exc.status_code,
                    chain[idx + 1].requested_id,
                )
                continue
            raise

    assert last_error is not None
    raise last_error


@router.post("/ask", response_model=SimpleAskResponse)
async def simple_ask(
    body: SimpleAskRequest,
    request: Request,
    _: str = Depends(require_api_key),
) -> SimpleAskResponse:
    """Simplified single-turn Q&A endpoint designed for quick curl commands."""
    settings: Settings = request.app.state.settings
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    allow_fb = _should_allow_fallback(request, settings)
    chain = model_router.resolve_chain(body.model, allow_fallback=allow_fb)

    base_messages: List[Dict[str, Any]] = []
    if body.system:
        base_messages.append({"role": "system", "content": body.system})
    base_messages.append({"role": "user", "content": body.question})

    start = time.perf_counter()
    result: Dict[str, Any] | None = None
    chosen: ResolvedModel = chain[0]
    last_error: GatewayAPIError | None = None

    for idx, candidate in enumerate(chain):
        payload: Dict[str, Any] = {
            "messages": _inject_default_system_prompt(base_messages, candidate),
            "stream": False,
        }
        if body.temperature is not None:
            payload["temperature"] = body.temperature
        if body.max_tokens is not None:
            payload["max_tokens"] = body.max_tokens

        attempt_timeout = (
            settings.fallback_attempt_timeout_seconds
            if idx + 1 < len(chain) and settings.fallback_attempt_timeout_seconds > 0
            else None
        )
        try:
            result = await client.chat_completion(candidate, payload, timeout=attempt_timeout)
            chosen = candidate
            break
        except GatewayAPIError as exc:
            last_error = exc
            has_next = idx + 1 < len(chain)
            if has_next and exc.status_code in _FALLBACK_STATUS_CODES:
                logger.warning(
                    "/v1/ask model '%s' (%s) returned %s; falling back to '%s'",
                    candidate.requested_id,
                    candidate.backend_name,
                    exc.status_code,
                    chain[idx + 1].requested_id,
                )
                continue
            raise

    if result is None:
        assert last_error is not None
        raise last_error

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
    reasoning = message_obj.get("reasoning_content") or message_obj.get("reasoning")

    return SimpleAskResponse(
        model=chosen.requested_id,
        backend=chosen.backend_name,
        answer=answer,
        reasoning=reasoning,
        usage=result.get("usage"),
        latency_ms=latency_ms,
    )


async def _run_quick_question(
    request: Request,
    question: str,
    model: Optional[str],
    system: Optional[str],
) -> PlainTextResponse:
    """Shared handler for ultra-short plain-text /q Q&A endpoint."""
    clean_q = question.strip()
    if not clean_q:
        raise GatewayAPIError(
            message="Question cannot be empty. Pass plain text body (-d 'your question') or ?q=...",
            status_code=422,
            error_type="invalid_request_error",
            code="empty_question",
        )

    settings: Settings = request.app.state.settings
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    allow_fb = _should_allow_fallback(request, settings)
    chain = model_router.resolve_chain(model, allow_fallback=allow_fb)
    primary = chain[0]

    base_messages: List[Dict[str, Any]] = []
    if system and system.strip():
        base_messages.append({"role": "system", "content": system.strip()})
    base_messages.append({"role": "user", "content": clean_q})

    result: Dict[str, Any] | None = None
    chosen: ResolvedModel = primary
    last_error: GatewayAPIError | None = None

    for idx, candidate in enumerate(chain):
        payload: Dict[str, Any] = {
            "messages": _inject_default_system_prompt(base_messages, candidate),
            "stream": False,
        }
        attempt_timeout = (
            settings.fallback_attempt_timeout_seconds
            if idx + 1 < len(chain) and settings.fallback_attempt_timeout_seconds > 0
            else None
        )
        try:
            result = await client.chat_completion(candidate, payload, timeout=attempt_timeout)
            chosen = candidate
            break
        except GatewayAPIError as exc:
            last_error = exc
            if idx + 1 < len(chain) and exc.status_code in _FALLBACK_STATUS_CODES:
                continue
            raise

    if result is None:
        assert last_error is not None
        raise last_error

    choices = result.get("choices") or []
    if not choices:
        raise GatewayAPIError(
            message="Backend returned an empty choices list.",
            status_code=502,
            error_type="server_error",
            code="empty_completion",
        )

    msg = choices[0].get("message") or {}
    answer = (msg.get("content") or "").strip()
    if not answer:
        answer = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

    headers = {
        "X-Model-Used": chosen.requested_id,
        "X-Model-Backend": chosen.backend_name,
        "X-Upstream-Model": chosen.upstream_model,
    }
    if chosen != primary:
        headers["X-Fallback-From"] = primary.requested_id

    return PlainTextResponse(content=f"{answer}\n", headers=headers)


def _parse_quick_post_body(
    raw: str,
    model: Optional[str],
    system: Optional[str],
) -> tuple[str, Optional[str], Optional[str]]:
    question = raw
    resolved_model = model
    resolved_system = system
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                question = str(data.get("q") or data.get("question") or "")
                resolved_model = resolved_model or data.get("m") or data.get("model")
                resolved_system = resolved_system or data.get("s") or data.get("system")
        except json.JSONDecodeError:
            pass
    return question, resolved_model, resolved_system


@quick_router.post("/q", response_class=PlainTextResponse)
async def quick_post(
    request: Request,
    m: Optional[str] = Query(default=None, description="Short model alias or rank: 1, 2, pro, neon, ds, fast, lite"),
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    _: str = Depends(require_api_key),
) -> PlainTextResponse:
    """Ultra-short Q&A: accepts raw plain text body (or JSON) and returns plain text answer."""
    raw = (await request.body()).decode("utf-8", errors="replace").strip()
    question, model, system = _parse_quick_post_body(raw, model=m, system=s)
    return await _run_quick_question(request, question=question, model=model, system=system)


@quick_router.post("/q/{model:path}", response_class=PlainTextResponse)
async def quick_post_with_model(
    model: str,
    request: Request,
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    _: str = Depends(require_api_key),
) -> PlainTextResponse:
    """Ultra-short path-based Q&A: curl -s -u :$K $U/q/ds -d 'Hello' (or /q/1, /q/pro)."""
    raw = (await request.body()).decode("utf-8", errors="replace").strip()
    question, resolved_model, system = _parse_quick_post_body(raw, model=model.strip() or None, system=s)
    return await _run_quick_question(request, question=question, model=resolved_model, system=system)


@quick_router.get("/q", response_class=PlainTextResponse)
async def quick_get(
    request: Request,
    q: str = Query(..., min_length=1, description="Question text"),
    m: Optional[str] = Query(default=None, description="Short model alias or rank: 1, 2, pro, neon, ds, fast, lite"),
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    _: str = Depends(require_api_key),
) -> PlainTextResponse:
    """Ultra-short GET Q&A: curl -G -u :$K --data-urlencode 'q=...' $U/q"""
    return await _run_quick_question(request, question=q, model=m, system=s)


@quick_router.get("/q/{model:path}", response_class=PlainTextResponse)
async def quick_get_with_model(
    model: str,
    request: Request,
    q: str = Query(..., min_length=1, description="Question text"),
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    _: str = Depends(require_api_key),
) -> PlainTextResponse:
    """Ultra-short GET Q&A with model in path: curl -G -u :$K --data-urlencode 'q=...' $U/q/ds"""
    return await _run_quick_question(request, question=q, model=model.strip() or None, system=s)
