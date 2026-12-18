"""Shared pytest fixtures for the Multi-Model AI Gateway."""

from __future__ import annotations

import httpx
import pytest
import pytest_asyncio

from app.config import BackendConfig, ModelAliasConfig, ModelsFileConfig, Settings
from app.main import create_app


@pytest.fixture
def sample_models_cfg() -> ModelsFileConfig:
    return ModelsFileConfig(
        default_model="qwen2.5-7b",
        backends={
            "ollama": BackendConfig(
                type="ollama",
                base_url="http://ollama.test:11434",
                enabled=True,
            ),
            "vllm": BackendConfig(
                type="openai",
                base_url="http://vllm.test:8001",
                api_key="vllm-secret",
                enabled=True,
            ),
        },
        models=[
            ModelAliasConfig(
                id="qwen2.5-7b",
                backend="ollama",
                upstream_model="qwen2.5:7b",
                description="Qwen 2.5 7B",
                default_system_prompt="Always answer concisely.",
            ),
            ModelAliasConfig(
                id="deepseek-r1-8b",
                backend="ollama",
                upstream_model="deepseek-r1:8b",
                description="DeepSeek R1 8B",
            ),
            ModelAliasConfig(
                id="vllm-qwen",
                backend="vllm",
                upstream_model="Qwen/Qwen2.5-7B-Instruct",
                description="vLLM Qwen",
            ),
        ],
    )


@pytest.fixture
def sample_settings() -> Settings:
    return Settings(
        api_keys="sk-test-1,sk-test-2",
        admin_api_key="sk-admin-secret",
        allow_anonymous=False,
        rate_limit_rpm=60,
        ollama_base_url="http://ollama.test:11434",
        allow_dynamic_ollama_models=True,
    )


@pytest_asyncio.fixture
async def client(sample_settings: Settings, sample_models_cfg: ModelsFileConfig):
    upstream_http = httpx.AsyncClient()
    app = create_app(
        settings=sample_settings,
        models_cfg=sample_models_cfg,
        http_client=upstream_http,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://gateway.test",
        ) as ac:
            yield ac
    await upstream_http.aclose()
