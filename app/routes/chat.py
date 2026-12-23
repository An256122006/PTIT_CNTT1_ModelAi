"""OpenAI-compatible /v1/chat/completions, /v1/ask, and /q endpoints with seamless continuation."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from app.auth import GatewayAPIError, require_api_key
from app.clients import InferenceClient
from app.config import Settings
from app.continuation import (
    ConversationSessionStore,
    build_continuation_messages,
    merge_usage,
    stitch_continuation,
)
from app.formatter import (
    FormatMode,
    QUICK_CLEAN_SYSTEM_PROMPT,
    QUICK_MD_SYSTEM_PROMPT,
    format_terminal_text,
)
from app.router import ModelRouter, ResolvedModel
from app.schemas import ChatCompletionRequest, SimpleAskRequest, SimpleAskResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["chat"])
quick_router = APIRouter(tags=["quick"])

_FALLBACK_STATUS_CODES = {429, 502, 503, 504}


def _is_retryable_error(exc: GatewayAPIError, candidate: ResolvedModel) -> bool:
    if exc.status_code in _FALLBACK_STATUS_CODES:
        return True
    # Tool-only models (e.g. scaledown/toolcall-fast:free) reject text-only calls with HTTP 400
    if exc.status_code == 400 and "non-empty 'tools' array" in exc.message:
        return True
    return False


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


@dataclass
class HandoffCompletionResult:
    """Merged completion result after optional failover and mid-response continuation."""

    response_data: Dict[str, Any]
    primary: ResolvedModel
    final_model: ResolvedModel
    used_models: List[ResolvedModel] = field(default_factory=list)
    continued_by: List[str] = field(default_factory=list)
    fell_back_before_output: bool = False

    def build_headers(self) -> Dict[str, str]:
        headers = {
            "X-Model-Used": self.final_model.requested_id,
            "X-Model-Backend": self.final_model.backend_name,
            "X-Upstream-Model": self.final_model.upstream_model,
        }
        if self.fell_back_before_output:
            headers["X-Fallback-From"] = self.primary.requested_id
        if self.continued_by:
            headers["X-Continued-By"] = ",".join(self.continued_by)
        if len(self.used_models) > 1:
            headers["X-Models-Chain"] = ",".join(m.requested_id for m in self.used_models)
        return headers


async def _complete_with_handoff(
    chain: List[ResolvedModel],
    base_messages: List[Dict[str, Any]],
    base_payload: Dict[str, Any],
    client: InferenceClient,
    settings: Settings,
    allow_continue: bool,
) -> HandoffCompletionResult:
    """Execute non-streaming chat completion with seamless fallback & token-limit continuation."""
    primary = chain[0]
    accumulated_text = ""
    accumulated_reasoning = ""
    merged_usage: Optional[Dict[str, Any]] = None
    last_response: Optional[Dict[str, Any]] = None
    used_models: List[ResolvedModel] = []
    continued_by: List[str] = []
    last_error: Optional[GatewayAPIError] = None
    handoff_count = 0
    lift_max_tokens = False

    for idx, candidate in enumerate(chain):
        is_continuation = bool(accumulated_text)
        messages_for_hop = (
            build_continuation_messages(base_messages, accumulated_text)
            if is_continuation
            else list(base_messages)
        )
        payload = {
            **base_payload,
            "messages": _inject_default_system_prompt(messages_for_hop, candidate),
            "stream": False,
        }
        # On continuation/handoff hops after hitting token cap, lift max_tokens so the next model can finish
        if (is_continuation or lift_max_tokens) and "max_tokens" in payload:
            payload.pop("max_tokens", None)

        has_next = idx + 1 < len(chain)
        attempt_timeout = (
            settings.fallback_attempt_timeout_seconds
            if has_next and settings.fallback_attempt_timeout_seconds > 0
            else None
        )

        try:
            result = await client.chat_completion(candidate, payload, timeout=attempt_timeout)
        except GatewayAPIError as exc:
            last_error = exc
            if has_next and _is_retryable_error(exc, candidate):
                logger.warning(
                    "Model '%s' (%s) returned %s; handing off to '%s' (accumulated=%d chars)",
                    candidate.requested_id,
                    candidate.backend_name,
                    exc.status_code,
                    chain[idx + 1].requested_id,
                    len(accumulated_text),
                )
                continue
            if accumulated_text and last_response is not None:
                # Return partial response gathered so far rather than throwing away everything
                break
            raise

        choices = result.get("choices") or []
        if not choices:
            last_error = GatewayAPIError(
                message="Backend returned an empty choices list.",
                status_code=502,
                error_type="server_error",
                code="empty_completion",
            )
            if has_next:
                continue
            if accumulated_text and last_response is not None:
                break
            raise last_error

        choice0 = choices[0]
        msg = choice0.get("message") or {}
        content_piece = msg.get("content") or ""
        reasoning_piece = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls")
        finish_reason = choice0.get("finish_reason")

        # Empty answer content (including reasoning models that hit finish_reason="length" during thinking)
        if not content_piece and not tool_calls and has_next:
            if finish_reason == "length":
                if not allow_continue:
                    pass
                else:
                    lift_max_tokens = True
                    logger.info(
                        "Model '%s' exhausted token budget before emitting content (finish_reason=length); "
                        "handing off full context to '%s'",
                        candidate.requested_id,
                        chain[idx + 1].requested_id,
                    )
                    continue
            elif not reasoning_piece:
                logger.warning(
                    "Model '%s' returned empty content; handing off to '%s'",
                    candidate.requested_id,
                    chain[idx + 1].requested_id,
                )
                continue

        last_response = result
        used_models.append(candidate)
        if is_continuation:
            continued_by.append(candidate.requested_id)

        accumulated_text = stitch_continuation(accumulated_text, content_piece)
        if reasoning_piece:
            accumulated_reasoning = (
                f"{accumulated_reasoning}\n{reasoning_piece}".strip()
                if accumulated_reasoning
                else reasoning_piece
            )
        merged_usage = merge_usage(merged_usage, result.get("usage"))

        # Check if model ran out of tokens mid-answer (finish_reason == "length")
        truncated = finish_reason == "length" and bool(accumulated_text) and not tool_calls
        if (
            truncated
            and allow_continue
            and has_next
            and handoff_count < settings.max_continuations
        ):
            handoff_count += 1
            lift_max_tokens = True
            logger.info(
                "Model '%s' hit token limit (finish_reason=length, %d chars); "
                "continuing seamlessly with '%s' (hop %d/%d)",
                candidate.requested_id,
                len(accumulated_text),
                chain[idx + 1].requested_id,
                handoff_count,
                settings.max_continuations,
            )
            continue

        break

    if last_response is None or not used_models:
        if last_error is not None:
            raise last_error
        raise GatewayAPIError(
            message="No model in the fallback chain produced a response.",
            status_code=502,
            error_type="server_error",
            code="empty_completion",
        )

    final_model = used_models[-1]
    final_data = dict(last_response)
    final_choices = list(final_data.get("choices") or [])
    if final_choices:
        first_choice = dict(final_choices[0])
        first_msg = dict(first_choice.get("message") or {})
        if accumulated_text or not first_msg.get("tool_calls"):
            first_msg["content"] = accumulated_text
        if accumulated_reasoning and "reasoning_content" in first_msg:
            first_msg["reasoning_content"] = accumulated_reasoning
        first_choice["message"] = first_msg
        final_choices[0] = first_choice
        final_data["choices"] = final_choices
    if merged_usage is not None:
        final_data["usage"] = merged_usage
    final_data["model"] = final_model.requested_id

    fell_back_before_output = (
        used_models[0].backend_name != primary.backend_name
        or used_models[0].upstream_model != primary.upstream_model
    )

    return HandoffCompletionResult(
        response_data=final_data,
        primary=primary,
        final_model=final_model,
        used_models=used_models,
        continued_by=continued_by,
        fell_back_before_output=fell_back_before_output,
    )


async def _open_first_available_stream(
    chain: List[ResolvedModel],
    base_messages: List[Dict[str, Any]],
    base_payload: Dict[str, Any],
    client: InferenceClient,
    settings: Settings,
) -> Tuple[int, ResolvedModel, httpx.Response]:
    """Open the first working upstream stream across the chain before HTTP headers are sent."""
    last_error: Optional[GatewayAPIError] = None
    for idx, candidate in enumerate(chain):
        payload = {
            **base_payload,
            "messages": _inject_default_system_prompt(base_messages, candidate),
            "stream": True,
        }
        has_next = idx + 1 < len(chain)
        attempt_timeout = (
            settings.fallback_attempt_timeout_seconds
            if has_next and settings.fallback_attempt_timeout_seconds > 0
            else None
        )
        try:
            resp = await client.open_chat_stream_response(candidate, payload, timeout=attempt_timeout)
            return idx, candidate, resp
        except GatewayAPIError as exc:
            last_error = exc
            if has_next and _is_retryable_error(exc, candidate):
                logger.warning(
                    "Stream open failed on '%s' (%s); falling back to '%s'",
                    candidate.requested_id,
                    exc.status_code,
                    chain[idx + 1].requested_id,
                )
                continue
            raise
    assert last_error is not None
    raise last_error


def _build_seamless_stream_iterator(
    chain: List[ResolvedModel],
    start_idx: int,
    initial_response: httpx.Response,
    base_messages: List[Dict[str, Any]],
    base_payload: Dict[str, Any],
    client: InferenceClient,
    settings: Settings,
    allow_continue: bool,
    plain_text_mode: bool = False,
    on_complete: Optional[Any] = None,
) -> AsyncIterator[bytes]:
    """Stream SSE (or plain text) chunks with automatic mid-stream failover & continuation."""

    async def _gen() -> AsyncIterator[bytes]:
        accumulated_text = ""
        current_idx = start_idx
        current_resp: Optional[httpx.Response] = initial_response
        handoff_count = 0

        try:
            while current_resp is not None:
                candidate = chain[current_idx]
                saw_done = False
                finish_reason: Optional[str] = None
                stream_error: Optional[Exception] = None

                try:
                    async for raw_line in current_resp.aiter_lines():
                        line = raw_line.strip()
                        if not line:
                            continue
                        if not line.startswith("data:"):
                            continue

                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            saw_done = True
                            break

                        try:
                            chunk_obj = json.loads(data_str)
                        except json.JSONDecodeError:
                            if not plain_text_mode:
                                yield f"data: {data_str}\n\n".encode("utf-8")
                            continue

                        choices = chunk_obj.get("choices") or []
                        delta_text = ""
                        chunk_finish: Optional[str] = None
                        if choices:
                            c0 = choices[0]
                            delta = c0.get("delta") or {}
                            delta_text = delta.get("content") or ""
                            chunk_finish = c0.get("finish_reason")
                            if chunk_finish:
                                finish_reason = chunk_finish

                        if delta_text:
                            accumulated_text += delta_text
                            if plain_text_mode:
                                yield delta_text.encode("utf-8")

                        if not plain_text_mode:
                            # If hitting token limit AND we can hand off to a lower-ranked model,
                            # suppress finish_reason="length" so clients keep reading the continuation.
                            will_continue_length = (
                                chunk_finish == "length"
                                and allow_continue
                                and handoff_count < settings.max_continuations
                                and current_idx + 1 < len(chain)
                            )
                            if will_continue_length and choices:
                                patched = dict(chunk_obj)
                                patched_choices = [dict(choices[0]), *choices[1:]]
                                patched_choices[0]["finish_reason"] = None
                                patched["choices"] = patched_choices
                                yield f"data: {json.dumps(patched, ensure_ascii=False)}\n\n".encode("utf-8")
                            else:
                                yield f"data: {data_str}\n\n".encode("utf-8")
                except (httpx.HTTPError, httpx.TimeoutException) as exc:
                    stream_error = exc
                    logger.warning(
                        "Stream interrupted mid-generation on '%s' after %d chars: %s",
                        candidate.requested_id,
                        len(accumulated_text),
                        exc,
                    )
                finally:
                    await current_resp.aclose()
                    current_resp = None

                # Determine whether we finished cleanly or need to hand off to a lower-ranked model
                interrupted = stream_error is not None
                hit_token_limit = finish_reason == "length"
                premature_eof = (
                    not saw_done
                    and finish_reason not in ("stop", "tool_calls", "content_filter")
                )
                needs_handoff = interrupted or hit_token_limit or premature_eof

                if not needs_handoff:
                    break

                if not allow_continue or handoff_count >= settings.max_continuations:
                    break

                # Try opening continuation stream on subsequent models ranked below current_idx
                next_opened = False
                for next_idx in range(current_idx + 1, len(chain)):
                    next_candidate = chain[next_idx]
                    next_messages = (
                        build_continuation_messages(base_messages, accumulated_text)
                        if accumulated_text
                        else list(base_messages)
                    )
                    next_payload = {
                        **base_payload,
                        "messages": _inject_default_system_prompt(next_messages, next_candidate),
                        "stream": True,
                    }
                    if (accumulated_text or hit_token_limit) and "max_tokens" in next_payload:
                        next_payload.pop("max_tokens", None)

                    has_more = next_idx + 1 < len(chain)
                    attempt_timeout = (
                        settings.fallback_attempt_timeout_seconds
                        if has_more and settings.fallback_attempt_timeout_seconds > 0
                        else None
                    )
                    try:
                        logger.info(
                            "Mid-stream handoff (%s) from '%s' -> '%s' preserving %d chars",
                            "length" if hit_token_limit else "interrupted",
                            candidate.requested_id,
                            next_candidate.requested_id,
                            len(accumulated_text),
                        )
                        current_resp = await client.open_chat_stream_response(
                            next_candidate,
                            next_payload,
                            timeout=attempt_timeout,
                        )
                        current_idx = next_idx
                        handoff_count += 1
                        next_opened = True
                        break
                    except GatewayAPIError as exc:
                        if has_more and _is_retryable_error(exc, next_candidate):
                            continue
                        break

                if not next_opened:
                    break

            if plain_text_mode:
                if accumulated_text and not accumulated_text.endswith("\n"):
                    yield b"\n"
            else:
                yield b"data: [DONE]\n\n"

            if on_complete is not None and accumulated_text.strip():
                on_complete(accumulated_text.strip())
        finally:
            if current_resp is not None:
                await current_resp.aclose()

    return _gen()


@router.post("/chat/completions", response_model=None)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    _: str = Depends(require_api_key),
):
    """OpenAI-compatible chat completion endpoint with multi-model routing & seamless continuation."""
    settings: Settings = request.app.state.settings
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    allow_fb = _should_allow_fallback(request, settings)
    chain = model_router.resolve_chain(body.model, allow_fallback=allow_fb)
    primary = chain[0]
    base_payload = body.model_dump(exclude_none=True)
    base_messages = base_payload["messages"]

    if body.stream:
        start_idx, chosen, initial_resp = await _open_first_available_stream(
            chain=chain,
            base_messages=base_messages,
            base_payload=base_payload,
            client=client,
            settings=settings,
        )
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Model-Used": chosen.requested_id,
            "X-Model-Backend": chosen.backend_name,
            "X-Upstream-Model": chosen.upstream_model,
        }
        if start_idx > 0:
            headers["X-Fallback-From"] = primary.requested_id

        stream_iter = _build_seamless_stream_iterator(
            chain=chain,
            start_idx=start_idx,
            initial_response=initial_resp,
            base_messages=base_messages,
            base_payload=base_payload,
            client=client,
            settings=settings,
            allow_continue=allow_fb,
            plain_text_mode=False,
        )
        return StreamingResponse(
            stream_iter,
            media_type="text/event-stream",
            headers=headers,
        )

    outcome = await _complete_with_handoff(
        chain=chain,
        base_messages=base_messages,
        base_payload=base_payload,
        client=client,
        settings=settings,
        allow_continue=allow_fb,
    )
    return JSONResponse(content=outcome.response_data, headers=outcome.build_headers())


@router.post("/ask", response_model=SimpleAskResponse)
async def simple_ask(
    body: SimpleAskRequest,
    request: Request,
    _: str = Depends(require_api_key),
) -> SimpleAskResponse:
    """Simplified single-turn Q&A endpoint with automatic fallback & token-limit continuation."""
    settings: Settings = request.app.state.settings
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    allow_fb = _should_allow_fallback(request, settings)
    chain = model_router.resolve_chain(body.model, allow_fallback=allow_fb)

    base_messages: List[Dict[str, Any]] = []
    if body.system:
        base_messages.append({"role": "system", "content": body.system})
    base_messages.append({"role": "user", "content": body.question})

    base_payload: Dict[str, Any] = {"stream": False}
    if body.temperature is not None:
        base_payload["temperature"] = body.temperature
    if body.max_tokens is not None:
        base_payload["max_tokens"] = body.max_tokens

    start = time.perf_counter()
    outcome = await _complete_with_handoff(
        chain=chain,
        base_messages=base_messages,
        base_payload=base_payload,
        client=client,
        settings=settings,
        allow_continue=allow_fb,
    )
    latency_ms = int((time.perf_counter() - start) * 1000)

    choices = outcome.response_data.get("choices") or []
    message_obj = choices[0].get("message") if choices else {}
    answer = (message_obj or {}).get("content") or ""
    reasoning = (message_obj or {}).get("reasoning_content") or (message_obj or {}).get("reasoning")

    return SimpleAskResponse(
        model=outcome.final_model.requested_id,
        backend=outcome.final_model.backend_name,
        answer=answer,
        reasoning=reasoning,
        continued_by=outcome.continued_by or None,
        models_chain=[m.requested_id for m in outcome.used_models] if len(outcome.used_models) > 1 else None,
        usage=outcome.response_data.get("usage"),
        latency_ms=latency_ms,
    )


async def _run_quick_question(
    request: Request,
    question: str,
    model: Optional[str],
    system: Optional[str],
    sid: Optional[str] = None,
    stream: bool = False,
    fmt: Optional[str] = None,
):
    """Shared handler for ultra-short plain-text /q Q&A with optional session, formatting & streaming."""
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
    session_store: Optional[ConversationSessionStore] = getattr(
        request.app.state, "session_store", None
    )

    raw_fmt = (fmt or settings.quick_default_format or "clean").strip().lower()
    active_fmt: FormatMode = raw_fmt if raw_fmt in ("clean", "color", "md", "raw") else "clean"  # type: ignore[assignment]

    allow_fb = _should_allow_fallback(request, settings)
    chain = model_router.resolve_chain(model, allow_fallback=allow_fb)
    primary = chain[0]

    base_messages: List[Dict[str, Any]] = []
    if system and system.strip():
        base_messages.append({"role": "system", "content": system.strip()})
    elif active_fmt in ("clean", "color"):
        base_messages.append({"role": "system", "content": QUICK_CLEAN_SYSTEM_PROMPT})
    elif active_fmt == "md":
        base_messages.append({"role": "system", "content": QUICK_MD_SYSTEM_PROMPT})

    clean_sid = (sid or "").strip()
    if clean_sid and session_store is not None:
        base_messages.extend(session_store.get_history(clean_sid))
    base_messages.append({"role": "user", "content": clean_q})

    if stream:
        start_idx, chosen, initial_resp = await _open_first_available_stream(
            chain=chain,
            base_messages=base_messages,
            base_payload={"stream": True},
            client=client,
            settings=settings,
        )
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Model-Used": chosen.requested_id,
            "X-Model-Backend": chosen.backend_name,
            "X-Upstream-Model": chosen.upstream_model,
            "X-Format-Mode": active_fmt,
        }
        if start_idx > 0:
            headers["X-Fallback-From"] = primary.requested_id

        def _save_turn(full_answer: str) -> None:
            if clean_sid and session_store is not None:
                session_store.append_turn(clean_sid, clean_q, full_answer)

        stream_iter = _build_seamless_stream_iterator(
            chain=chain,
            start_idx=start_idx,
            initial_response=initial_resp,
            base_messages=base_messages,
            base_payload={"stream": True},
            client=client,
            settings=settings,
            allow_continue=allow_fb,
            plain_text_mode=True,
            on_complete=_save_turn if clean_sid else None,
        )
        return StreamingResponse(
            stream_iter,
            media_type="text/plain; charset=utf-8",
            headers=headers,
        )

    outcome = await _complete_with_handoff(
        chain=chain,
        base_messages=base_messages,
        base_payload={"stream": False},
        client=client,
        settings=settings,
        allow_continue=allow_fb,
    )

    choices = outcome.response_data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    answer = (msg.get("content") or "").strip()
    if not answer:
        answer = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

    if clean_sid and session_store is not None and answer:
        session_store.append_turn(clean_sid, clean_q, answer)

    formatted_answer = format_terminal_text(answer, mode=active_fmt)
    headers = outcome.build_headers()
    headers["X-Format-Mode"] = active_fmt

    return PlainTextResponse(content=f"{formatted_answer}\n", headers=headers)


def _parse_quick_post_body(
    raw: str,
    model: Optional[str],
    system: Optional[str],
    sid: Optional[str] = None,
    fmt: Optional[str] = None,
) -> tuple[str, Optional[str], Optional[str], Optional[str], Optional[str]]:
    question = raw
    resolved_model = model
    resolved_system = system
    resolved_sid = sid
    resolved_fmt = fmt
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                question = str(data.get("q") or data.get("question") or "")
                resolved_model = resolved_model or data.get("m") or data.get("model")
                resolved_system = resolved_system or data.get("s") or data.get("system")
                resolved_sid = resolved_sid or data.get("sid")
                resolved_fmt = resolved_fmt or data.get("fmt")
        except json.JSONDecodeError:
            pass
    return question, resolved_model, resolved_system, resolved_sid, resolved_fmt


@quick_router.delete("/q/session/{sid}")
async def clear_quick_session(
    sid: str,
    request: Request,
    _: str = Depends(require_api_key),
) -> Dict[str, Any]:
    """Reset stored conversation history for a /q?sid=<id> session."""
    session_store: Optional[ConversationSessionStore] = getattr(
        request.app.state, "session_store", None
    )
    cleared = session_store.clear(sid) if session_store is not None else False
    return {"sid": sid, "cleared": cleared}


@quick_router.post("/q", response_model=None)
async def quick_post(
    request: Request,
    m: Optional[str] = Query(default=None, description="Short model alias or rank: 1, 2, groq, lite, fast, pro"),
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    sid: Optional[str] = Query(default=None, description="Optional session ID to preserve multi-turn context"),
    fmt: Optional[str] = Query(default=None, description="Output format: clean (default), color (ANSI), md, raw"),
    stream: bool = Query(default=False, description="Set true/1 to stream plain text tokens in real time"),
    _: str = Depends(require_api_key),
):
    """Ultra-short Q&A: accepts raw plain text body (or JSON) and returns cleanly formatted text."""
    raw = (await request.body()).decode("utf-8", errors="replace").strip()
    question, model, system, resolved_sid, resolved_fmt = _parse_quick_post_body(
        raw, model=m, system=s, sid=sid, fmt=fmt
    )
    return await _run_quick_question(
        request,
        question=question,
        model=model,
        system=system,
        sid=resolved_sid,
        stream=stream,
        fmt=resolved_fmt,
    )


@quick_router.post("/q/{model:path}", response_model=None)
async def quick_post_with_model(
    model: str,
    request: Request,
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    sid: Optional[str] = Query(default=None, description="Optional session ID to preserve multi-turn context"),
    fmt: Optional[str] = Query(default=None, description="Output format: clean (default), color (ANSI), md, raw"),
    stream: bool = Query(default=False, description="Set true/1 to stream plain text tokens in real time"),
    _: str = Depends(require_api_key),
):
    """Ultra-short path-based Q&A: curl -s $U/q/1 -d 'Hello' (or /q/groq, /q/lite, /q/fast)."""
    raw = (await request.body()).decode("utf-8", errors="replace").strip()
    question, resolved_model, system, resolved_sid, resolved_fmt = _parse_quick_post_body(
        raw, model=model.strip() or None, system=s, sid=sid, fmt=fmt
    )
    return await _run_quick_question(
        request,
        question=question,
        model=resolved_model,
        system=system,
        sid=resolved_sid,
        stream=stream,
        fmt=resolved_fmt,
    )


@quick_router.get("/q", response_model=None)
async def quick_get(
    request: Request,
    q: str = Query(..., min_length=1, description="Question text"),
    m: Optional[str] = Query(default=None, description="Short model alias or rank: 1, 2, groq, lite, fast, pro"),
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    sid: Optional[str] = Query(default=None, description="Optional session ID to preserve multi-turn context"),
    fmt: Optional[str] = Query(default=None, description="Output format: clean (default), color (ANSI), md, raw"),
    stream: bool = Query(default=False, description="Set true/1 to stream plain text tokens in real time"),
    _: str = Depends(require_api_key),
):
    """Ultra-short GET Q&A: curl -G --data-urlencode 'q=...' $U/q"""
    return await _run_quick_question(
        request, question=q, model=m, system=s, sid=sid, stream=stream, fmt=fmt
    )


@quick_router.get("/q/{model:path}", response_model=None)
async def quick_get_with_model(
    model: str,
    request: Request,
    q: str = Query(..., min_length=1, description="Question text"),
    s: Optional[str] = Query(default=None, description="Optional system prompt"),
    sid: Optional[str] = Query(default=None, description="Optional session ID to preserve multi-turn context"),
    fmt: Optional[str] = Query(default=None, description="Output format: clean (default), color (ANSI), md, raw"),
    stream: bool = Query(default=False, description="Set true/1 to stream plain text tokens in real time"),
    _: str = Depends(require_api_key),
):
    """Ultra-short GET path-based Q&A: curl -G --data-urlencode 'q=...' $U/q/2"""
    return await _run_quick_question(
        request, question=q, model=model.strip() or None, system=s, sid=sid, stream=stream, fmt=fmt
    )
