"""Configuration loading for the Multi-Model AI Gateway."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?)|:(.*?))?\}")


def _expand_env_vars(value: str, fallback: Optional[Dict[str, str]] = None) -> str:
    """Expand ${VAR}, ${VAR:default}, or ${VAR:-default} placeholders."""
    fallback = fallback or {}

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_if_empty = match.group(2)
        default_if_unset = match.group(3)
        env_val = os.environ.get(var_name)
        if env_val is None:
            env_val = fallback.get(var_name)
        if default_if_empty is not None:
            return env_val if env_val else default_if_empty
        if default_if_unset is not None:
            return env_val if env_val is not None else default_if_unset
        return env_val if env_val is not None else ""

    return _ENV_PATTERN.sub(_replace, value)


class BackendConfig(BaseModel):
    """Upstream inference backend definition (Gemini, Ollama, or OpenAI-compatible/vLLM/NVIDIA/OpenCode)."""

    type: Literal["ollama", "openai", "gemini"] = "ollama"
    base_url: str
    api_key: str = ""
    enabled: bool = True
    discover_models: bool = True

    @field_validator("base_url")
    @classmethod
    def _strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")


class ModelAliasConfig(BaseModel):
    """Named model alias exposed through the gateway."""

    id: str
    aliases: List[str] = Field(default_factory=list)
    backend: str = "nvidia_kimi"
    upstream_model: str
    tier: str = ""
    description: str = ""
    default_system_prompt: str = ""
    fallback_models: List[str] = Field(default_factory=list)

    @field_validator("aliases", mode="before")
    @classmethod
    def _stringify_aliases(cls, v):
        if isinstance(v, list):
            return [str(item) for item in v]
        return v


class ModelsFileConfig(BaseModel):
    """Schema of config/models.yaml."""

    default_model: str = "gpt-oss-120b"
    backends: Dict[str, BackendConfig] = Field(default_factory=dict)
    models: List[ModelAliasConfig] = Field(default_factory=list)


class Settings(BaseSettings):
    """Application settings sourced from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Multi-Model AI Gateway"
    app_version: str = "1.1.0"
    log_level: str = "INFO"

    # Security
    api_keys: str = ""
    admin_api_key: str = ""
    allow_anonymous: bool = False
    cors_origins: str = "*"

    # Rate limiting (requests per minute per API key; 0 disables)
    rate_limit_rpm: int = 60

    # Routing & Upstreams
    models_config_path: str = "config/models.yaml"
    auto_fallback: bool = True
    max_continuations: int = 2
    quick_default_format: Literal["clean", "color", "md", "raw"] = "clean"

    # Groq API (OpenAI-compatible — ultra-fast LPU inference)
    groq_enabled: Optional[bool] = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_api_key: str = ""

    # OpenRouter API (OpenAI-compatible — 400+ models including toolcall-fast:free)
    openrouter_enabled: Optional[bool] = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_api_key: str = ""

    # NVIDIA NIM API backends (independent API key per model)
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_kimi_enabled: bool = False
    nvidia_kimi_api_key: str = ""
    nvidia_glm_enabled: bool = False
    nvidia_glm_api_key: str = ""

    # OpenCode Inference API (OpenAI-compatible)
    opencode_enabled: Optional[bool] = None
    opencode_base_url: str = "https://opencode.ai/inference/openai/v1"
    opencode_api_key: str = ""

    # Google Gemini API (OpenAI-compatible endpoint)
    gemini_enabled: bool = True
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_api_key: str = ""
    allow_dynamic_gemini_models: bool = True

    # Self-hosted Ollama (enabled on GPU VPS / Docker Compose)
    ollama_enabled: bool = False
    ollama_base_url: str = "http://ollama:11434"
    allow_dynamic_ollama_models: bool = True

    # Optional vLLM backend
    vllm_enabled: bool = False
    vllm_base_url: str = "http://vllm:8001"
    vllm_api_key: str = ""

    request_timeout_seconds: float = 300.0
    fallback_attempt_timeout_seconds: float = 15.0
    connect_timeout_seconds: float = 10.0

    def parsed_api_keys(self) -> List[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    def parsed_cors_origins(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def template_env(self) -> Dict[str, str]:
        groq_on = (
            self.groq_enabled
            if self.groq_enabled is not None
            else bool(self.groq_api_key.strip())
        )
        openrouter_on = (
            self.openrouter_enabled
            if self.openrouter_enabled is not None
            else bool(self.openrouter_api_key.strip())
        )
        kimi_on = self.nvidia_kimi_enabled or bool(self.nvidia_kimi_api_key.strip())
        glm_on = self.nvidia_glm_enabled or bool(self.nvidia_glm_api_key.strip())
        opencode_on = (
            self.opencode_enabled
            if self.opencode_enabled is not None
            else bool(self.opencode_api_key.strip())
        )
        return {
            "GROQ_ENABLED": "true" if groq_on else "false",
            "GROQ_BASE_URL": self.groq_base_url,
            "GROQ_API_KEY": self.groq_api_key,
            "OPENROUTER_ENABLED": "true" if openrouter_on else "false",
            "OPENROUTER_BASE_URL": self.openrouter_base_url,
            "OPENROUTER_API_KEY": self.openrouter_api_key,
            "NVIDIA_BASE_URL": self.nvidia_base_url,
            "NVIDIA_KIMI_ENABLED": "true" if kimi_on else "false",
            "NVIDIA_KIMI_API_KEY": self.nvidia_kimi_api_key,
            "NVIDIA_GLM_ENABLED": "true" if glm_on else "false",
            "NVIDIA_GLM_API_KEY": self.nvidia_glm_api_key,
            "OPENCODE_ENABLED": "true" if opencode_on else "false",
            "OPENCODE_BASE_URL": self.opencode_base_url,
            "OPENCODE_API_KEY": self.opencode_api_key,
            "GEMINI_ENABLED": "true" if self.gemini_enabled else "false",
            "GEMINI_BASE_URL": self.gemini_base_url,
            "GEMINI_API_KEY": self.gemini_api_key,
            "OLLAMA_ENABLED": "true" if self.ollama_enabled else "false",
            "OLLAMA_BASE_URL": self.ollama_base_url,
            "VLLM_ENABLED": "true" if self.vllm_enabled else "false",
            "VLLM_BASE_URL": self.vllm_base_url,
            "VLLM_API_KEY": self.vllm_api_key,
        }


def _expand_nested(obj, fallback: Optional[Dict[str, str]] = None):
    if isinstance(obj, str):
        return _expand_env_vars(obj, fallback=fallback)
    if isinstance(obj, list):
        return [_expand_nested(item, fallback=fallback) for item in obj]
    if isinstance(obj, dict):
        return {k: _expand_nested(v, fallback=fallback) for k, v in obj.items()}
    return obj


def load_models_config(settings: Settings) -> ModelsFileConfig:
    """Load config/models.yaml or fall back to sensible defaults."""
    path = Path(settings.models_config_path)
    if not path.is_file():
        backends: Dict[str, BackendConfig] = {}
        if settings.gemini_enabled:
            backends["gemini"] = BackendConfig(
                type="gemini",
                base_url=settings.gemini_base_url,
                api_key=settings.gemini_api_key,
                enabled=True,
            )
        if settings.ollama_enabled:
            backends["ollama"] = BackendConfig(
                type="ollama",
                base_url=settings.ollama_base_url,
                enabled=True,
            )
        return ModelsFileConfig(
            default_model="gemini-4-neon" if settings.gemini_enabled else "qwen2.5:7b",
            backends=backends,
            models=[],
        )

    raw_text = path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text) or {}
    expanded = _expand_nested(raw_data, fallback=settings.template_env())
    return ModelsFileConfig.model_validate(expanded)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
