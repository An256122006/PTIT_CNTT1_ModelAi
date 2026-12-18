"""Model routing: resolves client model IDs to an upstream backend + model name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from app.auth import GatewayAPIError
from app.config import BackendConfig, ModelAliasConfig, ModelsFileConfig, Settings


@dataclass(frozen=True)
class ResolvedModel:
    """Result of resolving a requested model name."""

    requested_id: str
    backend_name: str
    backend: BackendConfig
    upstream_model: str
    default_system_prompt: str = ""
    description: str = ""
    fallback_models: tuple[str, ...] = ()


class ModelRouter:
    """Resolves model aliases from config/models.yaml and dynamic Gemini/Ollama models."""

    def __init__(self, models_cfg: ModelsFileConfig, settings: Settings) -> None:
        self.models_cfg = models_cfg
        self.settings = settings
        self._aliases: Dict[str, ModelAliasConfig] = {}
        for m in models_cfg.models:
            self._aliases[m.id] = m
            for short_name in m.aliases:
                self._aliases[short_name] = m
        self._by_upstream: Dict[str, ModelAliasConfig] = {
            m.upstream_model: m for m in models_cfg.models
        }

    @property
    def default_model(self) -> str:
        return self.models_cfg.default_model

    def enabled_backends(self) -> Dict[str, BackendConfig]:
        return {
            name: cfg for name, cfg in self.models_cfg.backends.items() if cfg.enabled
        }

    def configured_aliases(self) -> List[ModelAliasConfig]:
        enabled = self.enabled_backends()
        return [m for m in self.models_cfg.models if m.backend in enabled]

    def resolve(self, model_name: Optional[str]) -> ResolvedModel:
        requested = (model_name or "").strip() or self.default_model
        enabled = self.enabled_backends()

        # 1. Exact alias or upstream match in models.yaml
        alias = self._aliases.get(requested) or self._by_upstream.get(requested)
        if alias is not None:
            backend = enabled.get(alias.backend)
            if backend is None:
                raise GatewayAPIError(
                    message=(
                        f"Model '{requested}' is mapped to backend '{alias.backend}', "
                        "which is currently disabled or not configured."
                    ),
                    status_code=503,
                    error_type="server_error",
                    code="backend_disabled",
                )
            return ResolvedModel(
                requested_id=requested,
                backend_name=alias.backend,
                backend=backend,
                upstream_model=alias.upstream_model,
                default_system_prompt=alias.default_system_prompt,
                description=alias.description,
                fallback_models=tuple(alias.fallback_models),
            )

        # 1b. Numeric strength rank (1 = strongest enabled model, 2 = second, ...)
        if requested.isdigit():
            enabled_aliases = self.configured_aliases()
            rank_idx = int(requested)
            if 1 <= rank_idx <= len(enabled_aliases):
                ranked = enabled_aliases[rank_idx - 1]
                return ResolvedModel(
                    requested_id=ranked.id,
                    backend_name=ranked.backend,
                    backend=enabled[ranked.backend],
                    upstream_model=ranked.upstream_model,
                    default_system_prompt=ranked.default_system_prompt,
                    description=ranked.description,
                    fallback_models=tuple(ranked.fallback_models),
                )
            raise GatewayAPIError(
                message=(
                    f"Model rank '{requested}' out of range. "
                    f"Valid ranks: 1..{len(enabled_aliases)}."
                    if enabled_aliases
                    else "No enabled models configured."
                ),
                status_code=404,
                error_type="invalid_request_error",
                code="model_not_found",
            )

        # 2. Explicit backend prefix syntax: "backend/model_name", e.g. "gemini/gemini-4-neon"
        if "/" in requested:
            prefix, rest = requested.split("/", 1)
            if prefix in enabled and rest.strip():
                backend = enabled[prefix]
                if backend.type == "ollama" and not self.settings.allow_dynamic_ollama_models:
                    raise GatewayAPIError(
                        message=f"Model '{requested}' is not in the allowed models list.",
                        status_code=404,
                        error_type="invalid_request_error",
                        code="model_not_found",
                    )
                if backend.type == "gemini" and not self.settings.allow_dynamic_gemini_models:
                    raise GatewayAPIError(
                        message=f"Model '{requested}' is not in the allowed models list.",
                        status_code=404,
                        error_type="invalid_request_error",
                        code="model_not_found",
                    )
                return ResolvedModel(
                    requested_id=requested,
                    backend_name=prefix,
                    backend=backend,
                    upstream_model=rest.strip(),
                )

        # 3. Dynamic Gemini pass-through for gemini-* / gemma-* (or when Gemini is the sole dynamic backend)
        gemini_backend = enabled.get("gemini")
        ollama_backend = enabled.get("ollama")
        looks_like_google_model = requested.startswith(("gemini-", "gemma-", "models/gemini-", "models/gemma-"))
        if (
            self.settings.allow_dynamic_gemini_models
            and gemini_backend is not None
            and (looks_like_google_model or ollama_backend is None)
        ):
            clean_upstream = requested.removeprefix("models/")
            return ResolvedModel(
                requested_id=requested,
                backend_name="gemini",
                backend=gemini_backend,
                upstream_model=clean_upstream,
            )

        # 4. Dynamic Ollama pass-through (allows calling any pulled Ollama tag directly)
        if self.settings.allow_dynamic_ollama_models and ollama_backend is not None:
            return ResolvedModel(
                requested_id=requested,
                backend_name="ollama",
                backend=ollama_backend,
                upstream_model=requested,
            )

        available = ", ".join(m.id for m in self.configured_aliases()) or "(none)"
        raise GatewayAPIError(
            message=f"Model '{requested}' not found. Available models: {available}",
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
        )

    def resolve_chain(
        self,
        model_name: Optional[str],
        allow_fallback: bool = True,
    ) -> List[ResolvedModel]:
        """Resolve primary model plus fallback models and lower-ranked enabled models in order."""
        primary = self.resolve(model_name)
        chain: List[ResolvedModel] = [primary]
        if not allow_fallback:
            return chain

        seen = {(primary.backend_name, primary.upstream_model)}

        # 1. Explicit fallback_models configured on the primary alias
        for fb_id in primary.fallback_models:
            try:
                candidate = self.resolve(fb_id)
            except GatewayAPIError:
                continue
            key = (candidate.backend_name, candidate.upstream_model)
            if key not in seen:
                seen.add(key)
                chain.append(candidate)

        # 2. Automatic cascade down models ranked below primary in config/models.yaml
        #    (skips specialized tool-only models so general chat handoffs stay clean)
        enabled_aliases = self.configured_aliases()
        primary_pos = -1
        for idx, m in enumerate(enabled_aliases):
            if m.backend == primary.backend_name and m.upstream_model == primary.upstream_model:
                primary_pos = idx
                break

        if primary_pos >= 0:
            for lower in enabled_aliases[primary_pos + 1 :]:
                if lower.tier == "specialized":
                    continue
                try:
                    candidate = self.resolve(lower.id)
                except GatewayAPIError:
                    continue
                key = (candidate.backend_name, candidate.upstream_model)
                if key not in seen:
                    seen.add(key)
                    chain.append(candidate)

        return chain
