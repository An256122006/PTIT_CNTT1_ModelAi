"""API Key authentication and OpenAI-formatted error helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
from typing import Optional

from fastapi import Header, Request, status

from app.config import Settings


class GatewayAPIError(Exception):
    """Structured OpenAI-compatible API error."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
        code: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.headers = headers or {}

    def to_payload(self) -> dict:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": None,
                "code": self.code,
            }
        }


def extract_api_key(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> Optional[str]:
    """Extract key from Bearer, HTTP Basic ('curl -u :KEY' / 'curl -u KEY:'), or X-API-Key."""
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2:
            scheme = parts[0].lower()
            credential = parts[1].strip()
            if scheme == "bearer" and credential:
                return credential
            if scheme == "basic" and credential:
                try:
                    decoded = base64.b64decode(credential).decode("utf-8")
                except Exception:
                    decoded = ""
                if ":" in decoded:
                    user, _, password = decoded.partition(":")
                    token = (password or user).strip()
                    if token:
                        return token
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    return None


def _key_matches(candidate: str, allowed_keys: list[str]) -> bool:
    matched = False
    for key in allowed_keys:
        if hmac.compare_digest(candidate, key):
            matched = True
    return matched


def key_fingerprint(api_key: str) -> str:
    """Short non-reversible fingerprint for logging and rate-limit buckets."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


async def require_api_key(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    """FastAPI dependency enforcing API key authentication + rate limiting."""
    settings: Settings = request.app.state.settings
    valid_keys = settings.parsed_api_keys()
    token = extract_api_key(authorization=authorization, x_api_key=x_api_key)

    if not valid_keys:
        if settings.allow_anonymous:
            principal = "anonymous"
        else:
            raise GatewayAPIError(
                message=(
                    "Server API keys are not configured. "
                    "Set API_KEYS in .env before calling the gateway."
                ),
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                error_type="server_error",
                code="api_keys_not_configured",
            )
    else:
        if not token or not _key_matches(token, valid_keys):
            raise GatewayAPIError(
                message="Invalid or missing API key. Provide 'Authorization: Bearer <API_KEY>'.",
                status_code=status.HTTP_401_UNAUTHORIZED,
                error_type="authentication_error",
                code="invalid_api_key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        principal = key_fingerprint(token)

    rate_limiter = request.app.state.rate_limiter
    allowed, limit, remaining, retry_after = rate_limiter.check(principal)
    request.state.rate_limit_headers = (
        {
            "X-RateLimit-Limit": str(limit),
            "X-RateLimit-Remaining": str(remaining),
        }
        if limit > 0
        else {}
    )
    if not allowed:
        raise GatewayAPIError(
            message=f"Rate limit exceeded ({limit} requests/minute). Try again in {retry_after}s.",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": "0",
            },
        )

    request.state.principal = principal
    return principal


async def require_admin_key(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    """FastAPI dependency protecting /admin/* endpoints with ADMIN_API_KEY."""
    settings: Settings = request.app.state.settings
    admin_key = settings.admin_api_key.strip()
    if not admin_key:
        raise GatewayAPIError(
            message="Admin endpoints are disabled. Set ADMIN_API_KEY in .env to enable.",
            status_code=status.HTTP_403_FORBIDDEN,
            error_type="permission_error",
            code="admin_disabled",
        )

    token = extract_api_key(authorization=authorization, x_api_key=x_api_key)
    if not token or not hmac.compare_digest(token, admin_key):
        raise GatewayAPIError(
            message="Invalid or missing admin API key.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_type="authentication_error",
            code="invalid_admin_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return "admin"
