"""OpenAI-compatible GET /v1/models endpoint."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Set

from fastapi import APIRouter, Depends, Request

from app.auth import require_api_key
from app.clients import InferenceClient
from app.config import Settings
from app.router import ModelRouter

router = APIRouter(prefix="/v1", tags=["models"])


@router.get("/models")
async def list_models(
    request: Request,
    _: str = Depends(require_api_key),
) -> Dict[str, Any]:
    """List configured model aliases and dynamically discovered backend models."""
    settings: Settings = request.app.state.settings
    model_router: ModelRouter = request.app.state.model_router
    client: InferenceClient = request.app.state.inference_client

    now_ts = int(time.time())
    enabled = model_router.enabled_backends()

    ollama_installed: Dict[str, Dict[str, Any]] = {}
    if "ollama" in enabled:
        for item in await client.list_ollama_models(enabled["ollama"]):
            name = item.get("name")
            if name:
                ollama_installed[name] = item

    data: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    mapped_ollama_tags: Set[str] = set()
    mapped_upstream_ids: Set[str] = set()

    # 1. Configured aliases from config/models.yaml
    for alias in model_router.configured_aliases():
        installed: bool | None = None
        if alias.backend == "ollama":
            installed = (
                alias.upstream_model in ollama_installed
                or f"{alias.upstream_model}:latest" in ollama_installed
            )
            mapped_ollama_tags.add(alias.upstream_model)
            mapped_ollama_tags.add(f"{alias.upstream_model}:latest")

        mapped_upstream_ids.add(alias.upstream_model)
        mapped_upstream_ids.add(f"models/{alias.upstream_model}")

        entry: Dict[str, Any] = {
            "id": alias.id,
            "object": "model",
            "created": now_ts,
            "owned_by": alias.backend,
            "upstream_model": alias.upstream_model,
            "description": alias.description,
        }
        if alias.aliases:
            entry["aliases"] = alias.aliases
        if installed is not None:
            entry["installed"] = installed
        data.append(entry)
        seen_ids.add(alias.id)

    # 2. Extra models installed directly in Ollama (when dynamic routing is enabled)
    if "ollama" in enabled and settings.allow_dynamic_ollama_models:
        for name, meta in sorted(ollama_installed.items()):
            if name in seen_ids or name in mapped_ollama_tags:
                continue
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "ollama",
                    "upstream_model": name,
                    "installed": True,
                    "size_bytes": meta.get("size"),
                }
            )
            seen_ids.add(name)

    # 3. Extra models served by enabled Gemini / OpenAI-compatible backends (e.g., vLLM)
    for backend_name, backend_cfg in enabled.items():
        if backend_cfg.type not in ("openai", "gemini"):
            continue
        if not backend_cfg.discover_models:
            continue
        if backend_cfg.type == "gemini" and not settings.allow_dynamic_gemini_models:
            continue
        for item in await client.list_openai_models(backend_cfg):
            raw_id = item.get("id")
            if not raw_id:
                continue
            clean_id = raw_id.removeprefix("models/")
            if raw_id in mapped_upstream_ids or clean_id in mapped_upstream_ids:
                continue
            qualified_id = f"{backend_name}/{clean_id}" if clean_id in seen_ids else clean_id
            if qualified_id in seen_ids:
                continue
            data.append(
                {
                    "id": qualified_id,
                    "object": "model",
                    "created": item.get("created", now_ts),
                    "owned_by": backend_name,
                    "upstream_model": clean_id,
                }
            )
            seen_ids.add(qualified_id)

    return {"object": "list", "data": data}
