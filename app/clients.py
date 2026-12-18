"""Async HTTP client wrappers for Gemini, Ollama, and OpenAI-compatible (vLLM) backends."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from app.auth import GatewayAPIError
from app.config import BackendConfig
from app.router import ResolvedModel

logger = logging.getLogger(__name__)


def _upstream_headers(backend: BackendConfig) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    return headers


def _chat_completions_url(backend: BackendConfig) -> str:
    base = backend.base_url.rstrip("/")
    if backend.type == "gemini" or base.endswith(("/v1", "/openai")):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _models_url(backend: BackendConfig) -> str:
    base = backend.base_url.rstrip("/")
    if backend.type == "gemini" or base.endswith(("/v1", "/openai")):
        return f"{base}/models"
    return f"{base}/v1/models"


def _extract_error_message(response: httpx.Response, body_bytes: Optional[bytes] = None) -> str:
    """Extract a readable message from Gemini, Ollama, or OpenAI error JSON."""
    raw = body_bytes if body_bytes is not None else response.content
    try:
        data = json.loads(raw.decode("utf-8"))
        # Gemini OpenAI-compatible API sometimes wraps errors in a single-element list
        if isinstance(data, list) and data and isinstance(data[0], dict):
            data = data[0]
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str) and err:
                return err
            if data.get("message"):
                return str(data["message"])
            if data.get("detail"):
                return str(data["detail"])
    except Exception:
        pass
    text = raw.decode("utf-8", errors="replace").strip()
    return text or f"Upstream returned HTTP {response.status_code}"


def _raise_for_upstream_error(
    response: httpx.Response,
    resolved: ResolvedModel,
    body_bytes: Optional[bytes] = None,
) -> None:
    msg = _extract_error_message(response, body_bytes=body_bytes)
    status_code = response.status_code

    if status_code == 404:
        hint = ""
        if resolved.backend.type == "ollama":
            hint = (
                f" Model '{resolved.upstream_model}' may not be pulled yet on Ollama. "
                f"Run: docker compose exec ollama ollama pull {resolved.upstream_model}"
            )
        raise GatewayAPIError(
            message=f"{msg}.{hint}".strip(),
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
        )

    if status_code == 429:
        raise GatewayAPIError(
            message=f"Upstream quota/rate limit exceeded on '{resolved.backend_name}': {msg}",
            status_code=429,
            error_type="rate_limit_error",
            code="upstream_rate_limit",
        )

    if 400 <= status_code < 500:
        raise GatewayAPIError(
            message=msg,
            status_code=status_code,
            error_type="invalid_request_error",
            code="upstream_client_error",
        )

    if status_code == 503:
        raise GatewayAPIError(
            message=f"Backend '{resolved.backend_name}' temporarily overloaded: {msg}",
            status_code=503,
            error_type="server_error",
            code="upstream_overloaded",
        )

    raise GatewayAPIError(
        message=f"Backend '{resolved.backend_name}' error: {msg}",
        status_code=502,
        error_type="server_error",
        code="upstream_error",
    )


class InferenceClient:
    """Proxies chat completions and model management calls to inference backends."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self.http = http_client

    async def chat_completion(
        self,
        resolved: ResolvedModel,
        payload: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Forward a non-streaming chat completion request."""
        url = _chat_completions_url(resolved.backend)
        upstream_payload = {**payload, "model": resolved.upstream_model, "stream": False}
        req_kwargs: Dict[str, Any] = {
            "json": upstream_payload,
            "headers": _upstream_headers(resolved.backend),
        }
        if timeout is not None and timeout > 0:
            req_kwargs["timeout"] = httpx.Timeout(
                connect=min(10.0, timeout),
                read=timeout,
                write=30.0,
                pool=10.0,
            )
        try:
            response = await self.http.post(url, **req_kwargs)
        except httpx.TimeoutException as exc:
            raise GatewayAPIError(
                message=f"Backend '{resolved.backend_name}' timed out while generating response.",
                status_code=504,
                error_type="server_error",
                code="upstream_timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise GatewayAPIError(
                message=f"Unable to reach backend '{resolved.backend_name}' at {resolved.backend.base_url}.",
                status_code=502,
                error_type="server_error",
                code="upstream_unreachable",
            ) from exc

        if response.status_code >= 400:
            _raise_for_upstream_error(response, resolved)

        data = response.json()
        if isinstance(data, dict):
            data["model"] = resolved.requested_id
        return data

    async def open_chat_stream_response(
        self,
        resolved: ResolvedModel,
        payload: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> httpx.Response:
        """Open a streaming chat completion HTTP response and validate status upfront."""
        url = _chat_completions_url(resolved.backend)
        upstream_payload = {**payload, "model": resolved.upstream_model, "stream": True}
        req_kwargs: Dict[str, Any] = {
            "json": upstream_payload,
            "headers": _upstream_headers(resolved.backend),
        }
        if timeout is not None and timeout > 0:
            req_kwargs["timeout"] = httpx.Timeout(
                connect=min(10.0, timeout),
                read=timeout,
                write=30.0,
                pool=10.0,
            )
        req = self.http.build_request("POST", url, **req_kwargs)
        try:
            response = await self.http.send(req, stream=True)
        except httpx.TimeoutException as exc:
            raise GatewayAPIError(
                message=f"Backend '{resolved.backend_name}' timed out before streaming started.",
                status_code=504,
                error_type="server_error",
                code="upstream_timeout",
            ) from exc
        except httpx.RequestError as exc:
            raise GatewayAPIError(
                message=f"Unable to reach backend '{resolved.backend_name}' at {resolved.backend.base_url}.",
                status_code=502,
                error_type="server_error",
                code="upstream_unreachable",
            ) from exc

        if response.status_code >= 400:
            try:
                body = await response.aread()
            finally:
                await response.aclose()
            _raise_for_upstream_error(response, resolved, body_bytes=body)

        return response

    async def open_chat_stream(
        self,
        resolved: ResolvedModel,
        payload: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Tuple[httpx.Response, AsyncIterator[bytes]]:
        """Open a streaming chat completion SSE response and return (response, byte_iterator)."""
        response = await self.open_chat_stream_response(resolved, payload, timeout=timeout)

        async def _iterator() -> AsyncIterator[bytes]:
            try:
                async for chunk in response.aiter_bytes():
                    if chunk:
                        yield chunk
            except httpx.HTTPError as exc:
                logger.warning("Stream interrupted from %s: %s", resolved.backend_name, exc)
            finally:
                await response.aclose()

        return response, _iterator()

    async def list_ollama_models(self, backend: BackendConfig) -> List[Dict[str, Any]]:
        """Query Ollama GET /api/tags to discover installed models."""
        try:
            resp = await self.http.get(
                f"{backend.base_url}/api/tags",
                headers=_upstream_headers(backend),
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("models", []) if isinstance(data, dict) else []
        except Exception as exc:
            logger.warning("Could not list Ollama models from %s: %s", backend.base_url, exc)
            return []

    async def list_openai_models(self, backend: BackendConfig) -> List[Dict[str, Any]]:
        """Query OpenAI-compatible GET /models (Gemini, vLLM, etc.)."""
        try:
            resp = await self.http.get(
                _models_url(backend),
                headers=_upstream_headers(backend),
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("data", []) if isinstance(data, dict) else []
        except Exception as exc:
            logger.warning("Could not list models from %s: %s", backend.base_url, exc)
            return []

    async def check_backend_health(self, backend: BackendConfig) -> Dict[str, Any]:
        """Check reachability and credentials of a single backend."""
        probe_url = (
            f"{backend.base_url}/api/version"
            if backend.type == "ollama"
            else _models_url(backend)
        )
        try:
            resp = await self.http.get(
                probe_url,
                headers=_upstream_headers(backend),
                timeout=8.0,
            )
            ok = resp.status_code < 400
            info: Dict[str, Any] = {
                "status": "ok" if ok else "error",
                "type": backend.type,
                "status_code": resp.status_code,
            }
            if ok and backend.type == "ollama":
                try:
                    info["version"] = resp.json().get("version")
                except Exception:
                    pass
            if ok and backend.type in ("gemini", "openai"):
                try:
                    models_list = resp.json().get("data", [])
                    info["available_models"] = len(models_list)
                except Exception:
                    pass
            return info
        except Exception as exc:
            return {
                "status": "unreachable",
                "type": backend.type,
                "error": str(exc),
            }

    async def list_ollama_running(self, backend: BackendConfig) -> Dict[str, Any]:
        """Query Ollama GET /api/ps to inspect models loaded in GPU VRAM."""
        try:
            resp = await self.http.get(
                f"{backend.base_url}/api/ps",
                headers=_upstream_headers(backend),
                timeout=10.0,
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            raise GatewayAPIError(
                message=f"Failed to query running Ollama models: {exc}",
                status_code=502,
                error_type="server_error",
                code="upstream_error",
            ) from exc

    async def pull_ollama_model(
        self,
        backend: BackendConfig,
        model: str,
    ) -> Dict[str, Any]:
        """Pull a model into Ollama (non-streaming)."""
        try:
            resp = await self.http.post(
                f"{backend.base_url}/api/pull",
                json={"name": model, "stream": False},
                headers=_upstream_headers(backend),
                timeout=httpx.Timeout(connect=10.0, read=1800.0, write=30.0, pool=10.0),
            )
            if resp.status_code >= 400:
                raise GatewayAPIError(
                    message=_extract_error_message(resp),
                    status_code=resp.status_code if resp.status_code < 500 else 502,
                    error_type="server_error",
                    code="pull_failed",
                )
            return resp.json()
        except GatewayAPIError:
            raise
        except httpx.HTTPError as exc:
            raise GatewayAPIError(
                message=f"Failed to pull model '{model}': {exc}",
                status_code=502,
                error_type="server_error",
                code="pull_failed",
            ) from exc

    async def open_pull_stream(
        self,
        backend: BackendConfig,
        model: str,
    ) -> AsyncIterator[bytes]:
        """Stream NDJSON download progress from Ollama POST /api/pull."""
        req = self.http.build_request(
            "POST",
            f"{backend.base_url}/api/pull",
            json={"name": model, "stream": True},
            headers=_upstream_headers(backend),
        )
        try:
            resp = await self.http.send(req, stream=True)
        except httpx.HTTPError as exc:
            raise GatewayAPIError(
                message=f"Unable to reach Ollama to pull '{model}': {exc}",
                status_code=502,
                error_type="server_error",
                code="upstream_unreachable",
            ) from exc

        if resp.status_code >= 400:
            try:
                body = await resp.aread()
            finally:
                await resp.aclose()
            raise GatewayAPIError(
                message=_extract_error_message(resp, body_bytes=body),
                status_code=resp.status_code if resp.status_code < 500 else 502,
                error_type="server_error",
                code="pull_failed",
            )

        async def _iter() -> AsyncIterator[bytes]:
            try:
                async for line in resp.aiter_bytes():
                    if line:
                        yield line
            finally:
                await resp.aclose()

        return _iter()

    async def delete_ollama_model(self, backend: BackendConfig, model: str) -> None:
        """Delete a model from Ollama to reclaim disk space."""
        try:
            resp = await self.http.request(
                "DELETE",
                f"{backend.base_url}/api/delete",
                json={"name": model},
                headers=_upstream_headers(backend),
                timeout=30.0,
            )
            if resp.status_code == 404:
                raise GatewayAPIError(
                    message=f"Model '{model}' not found in Ollama.",
                    status_code=404,
                    error_type="invalid_request_error",
                    code="model_not_found",
                )
            if resp.status_code >= 400:
                raise GatewayAPIError(
                    message=_extract_error_message(resp),
                    status_code=502,
                    error_type="server_error",
                    code="delete_failed",
                )
        except GatewayAPIError:
            raise
        except httpx.HTTPError as exc:
            raise GatewayAPIError(
                message=f"Failed to delete model '{model}': {exc}",
                status_code=502,
                error_type="server_error",
                code="delete_failed",
            ) from exc
