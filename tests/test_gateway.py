"""Unit and integration tests for the Multi-Model AI Gateway."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.config import ModelsFileConfig, Settings
from app.main import create_app

AUTH_HEADER = {"Authorization": "Bearer sk-test-1"}
ADMIN_HEADER = {"Authorization": "Bearer sk-admin-secret"}


@pytest.mark.asyncio
@respx.mock
async def test_root_and_health_ok(client: httpx.AsyncClient):
    respx.get("http://ollama.test:11434/api/version").mock(
        return_value=httpx.Response(200, json={"version": "0.6.2"})
    )
    respx.get("http://vllm.test:8001/v1/models").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": []})
    )

    root_resp = await client.get("/")
    assert root_resp.status_code == 200
    assert root_resp.json()["endpoints"]["chat_completions"] == "POST /v1/chat/completions"

    health_resp = await client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["backends"]["ollama"]["version"] == "0.6.2"
    assert body["backends"]["vllm"]["status"] == "ok"


@pytest.mark.asyncio
@respx.mock
async def test_health_degraded_when_backend_down(client: httpx.AsyncClient):
    respx.get("http://ollama.test:11434/api/version").mock(
        side_effect=httpx.ConnectError("connection refused")
    )
    respx.get("http://vllm.test:8001/v1/models").mock(
        return_value=httpx.Response(200, json={"data": []})
    )

    resp = await client.get("/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["backends"]["ollama"]["status"] == "unreachable"


@pytest.mark.asyncio
async def test_auth_rejects_missing_or_wrong_key(client: httpx.AsyncClient):
    r1 = await client.get("/v1/models")
    assert r1.status_code == 401
    assert r1.json()["error"]["code"] == "invalid_api_key"

    r2 = await client.get("/v1/models", headers={"Authorization": "Bearer wrong-key"})
    assert r2.status_code == 401


@pytest.mark.asyncio
@respx.mock
async def test_auth_accepts_x_api_key_header(client: httpx.AsyncClient):
    respx.get("http://ollama.test:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": []})
    )
    respx.get("http://vllm.test:8001/v1/models").mock(
        return_value=httpx.Response(200, json={"data": []})
    )

    resp = await client.get("/v1/models", headers={"X-API-Key": "sk-test-2"})
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_fail_closed_when_api_keys_empty(sample_models_cfg: ModelsFileConfig):
    settings = Settings(api_keys="", allow_anonymous=False)
    app = create_app(settings=settings, models_cfg=sample_models_cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            resp = await ac.get("/v1/models")
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "api_keys_not_configured"


@pytest.mark.asyncio
@respx.mock
async def test_rate_limiting_enforced(sample_models_cfg: ModelsFileConfig):
    settings = Settings(api_keys="sk-rl", rate_limit_rpm=2)
    respx.get("http://ollama.test:11434/api/tags").mock(
        return_value=httpx.Response(200, json={"models": []})
    )
    respx.get("http://vllm.test:8001/v1/models").mock(
        return_value=httpx.Response(200, json={"data": []})
    )

    app = create_app(settings=settings, models_cfg=sample_models_cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"Authorization": "Bearer sk-rl"}
            r1 = await ac.get("/v1/models", headers=h)
            r2 = await ac.get("/v1/models", headers=h)
            r3 = await ac.get("/v1/models", headers=h)

            assert r1.status_code == 200
            assert r1.headers["X-RateLimit-Remaining"] == "1"
            assert r2.status_code == 200
            assert r2.headers["X-RateLimit-Remaining"] == "0"
            assert r3.status_code == 429
            assert r3.json()["error"]["code"] == "rate_limit_exceeded"
            assert int(r3.headers["Retry-After"]) >= 1


@pytest.mark.asyncio
@respx.mock
async def test_list_models_merges_aliases_and_installed(client: httpx.AsyncClient):
    respx.get("http://ollama.test:11434/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen2.5:7b", "size": 4700000000},
                    {"name": "mistral:7b", "size": 4100000000},
                ]
            },
        )
    )
    respx.get("http://vllm.test:8001/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"id": "Qwen/Qwen2.5-7B-Instruct", "created": 1700000000},
                    {"id": "meta-llama/Llama-3.1-8B-Instruct", "created": 1700000000},
                ]
            },
        )
    )

    resp = await client.get("/v1/models", headers=AUTH_HEADER)
    assert resp.status_code == 200
    items = {m["id"]: m for m in resp.json()["data"]}

    assert items["qwen2.5-7b"]["installed"] is True
    assert items["deepseek-r1-8b"]["installed"] is False
    assert "mistral:7b" in items
    assert items["mistral:7b"]["owned_by"] == "ollama"
    assert "vllm-qwen" in items
    assert "Qwen/Qwen2.5-7B-Instruct" not in items  # deduplicated by alias
    assert "meta-llama/Llama-3.1-8B-Instruct" in items


@pytest.mark.asyncio
@respx.mock
async def test_chat_completions_non_streaming_and_default_system_prompt(
    client: httpx.AsyncClient,
):
    route = respx.post("http://ollama.test:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen2.5:7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Xin chào!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "qwen2.5-7b",
            "messages": [{"role": "user", "content": "Chào bạn"}],
            "temperature": 0.5,
        },
    )

    assert resp.status_code == 200
    assert resp.headers["X-Model-Backend"] == "ollama"
    assert resp.headers["X-Upstream-Model"] == "qwen2.5:7b"

    sent_payload = json.loads(route.calls.last.request.content.decode("utf-8"))
    assert sent_payload["model"] == "qwen2.5:7b"
    assert sent_payload["messages"][0]["role"] == "system"
    assert sent_payload["messages"][0]["content"] == "Always answer concisely."

    body = resp.json()
    assert body["model"] == "qwen2.5-7b"
    assert body["choices"][0]["message"]["content"] == "Xin chào!"


@pytest.mark.asyncio
@respx.mock
async def test_chat_completions_streaming_sse(client: httpx.AsyncClient):
    sse_chunks = (
        b'data: {"id":"1","choices":[{"delta":{"content":"Xin "}}]}\n\n'
        b'data: {"id":"1","choices":[{"delta":{"content":"chao"}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    respx.post("http://ollama.test:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            content=sse_chunks,
            headers={"Content-Type": "text/event-stream"},
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "deepseek-r1-8b",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert resp.headers["X-Accel-Buffering"] == "no"
    assert b"Xin " in resp.content
    assert b"[DONE]" in resp.content


@pytest.mark.asyncio
@respx.mock
async def test_streaming_upstream_404_returns_helpful_json_error(
    client: httpx.AsyncClient,
):
    respx.post("http://ollama.test:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            404,
            json={"error": "model 'phi4:latest' not found"},
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "phi4:latest",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
    )

    assert resp.status_code == 404
    err = resp.json()["error"]
    assert err["code"] == "model_not_found"
    assert "ollama pull phi4:latest" in err["message"]


@pytest.mark.asyncio
@respx.mock
async def test_routes_to_vllm_backend_with_upstream_api_key(client: httpx.AsyncClient):
    route = respx.post("http://vllm.test:8001/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-vllm",
                "object": "chat.completion",
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Served by vLLM"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH_HEADER,
        json={
            "model": "vllm-qwen",
            "messages": [{"role": "user", "content": "Ping"}],
        },
    )

    assert resp.status_code == 200
    assert resp.headers["X-Model-Backend"] == "vllm"
    assert route.calls.last.request.headers["Authorization"] == "Bearer vllm-secret"
    assert resp.json()["choices"][0]["message"]["content"] == "Served by vLLM"


@pytest.mark.asyncio
async def test_strict_mode_blocks_unknown_model(sample_models_cfg: ModelsFileConfig):
    settings = Settings(api_keys="sk-strict", allow_dynamic_ollama_models=False)
    app = create_app(settings=settings, models_cfg=sample_models_cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            resp = await ac.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-strict"},
                json={
                    "model": "unlisted-model:7b",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert resp.status_code == 404
            assert resp.json()["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
@respx.mock
async def test_simple_ask_endpoint(client: httpx.AsyncClient):
    respx.post("http://ollama.test:11434/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-ask",
                "model": "qwen2.5:7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hà Nội"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            },
        )
    )

    resp = await client.post(
        "/v1/ask",
        headers=AUTH_HEADER,
        json={"question": "Thủ đô Việt Nam là gì?"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "qwen2.5-7b"
    assert body["backend"] == "ollama"
    assert body["answer"] == "Hà Nội"
    assert body["usage"]["total_tokens"] == 16
    assert isinstance(body["latency_ms"], int)


@pytest.mark.asyncio
@respx.mock
async def test_admin_endpoints(client: httpx.AsyncClient):
    # Regular client API key must be rejected on /admin/*
    denied = await client.get("/admin/models/running", headers=AUTH_HEADER)
    assert denied.status_code == 401

    respx.get("http://ollama.test:11434/api/ps").mock(
        return_value=httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:7b", "size_vram": 5100000000}]},
        )
    )
    respx.post("http://ollama.test:11434/api/pull").mock(
        return_value=httpx.Response(200, json={"status": "success"})
    )
    respx.delete("http://ollama.test:11434/api/delete").mock(
        return_value=httpx.Response(200, text="")
    )

    running = await client.get("/admin/models/running", headers=ADMIN_HEADER)
    assert running.status_code == 200
    assert running.json()["models"][0]["name"] == "qwen2.5:7b"

    pulled = await client.post(
        "/admin/models/pull",
        headers=ADMIN_HEADER,
        json={"model": "gemma3:4b", "stream": False},
    )
    assert pulled.status_code == 200
    assert pulled.json()["result"]["status"] == "success"

    deleted = await client.delete("/admin/models/gemma3:4b", headers=ADMIN_HEADER)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] == "gemma3:4b"


@pytest.mark.asyncio
@respx.mock
async def test_admin_pull_streaming_and_disabled(sample_models_cfg: ModelsFileConfig):
    # When ADMIN_API_KEY is empty, admin endpoints return 403
    disabled_app = create_app(
        settings=Settings(api_keys="sk-1", admin_api_key=""),
        models_cfg=sample_models_cfg,
    )
    async with disabled_app.router.lifespan_context(disabled_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=disabled_app),
            base_url="http://gateway.test",
        ) as ac:
            resp = await ac.get("/admin/models/running", headers=ADMIN_HEADER)
            assert resp.status_code == 403
            assert resp.json()["error"]["code"] == "admin_disabled"

    # Streaming pull proxies NDJSON progress lines
    respx.post("http://ollama.test:11434/api/pull").mock(
        return_value=httpx.Response(
            200,
            content=b'{"status":"pulling manifest"}\n{"status":"success"}\n',
            headers={"Content-Type": "application/x-ndjson"},
        )
    )
    enabled_app = create_app(
        settings=Settings(api_keys="sk-1", admin_api_key="sk-admin-secret"),
        models_cfg=sample_models_cfg,
    )
    async with enabled_app.router.lifespan_context(enabled_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=enabled_app),
            base_url="http://gateway.test",
        ) as ac:
            resp = await ac.post(
                "/admin/models/pull",
                headers=ADMIN_HEADER,
                json={"model": "qwen2.5:7b", "stream": True},
            )
            assert resp.status_code == 200
            assert b"pulling manifest" in resp.content
            assert b'"success"' in resp.content


def test_real_models_yaml_loads_and_expands_env():
    from app.config import load_models_config

    settings = Settings(
        models_config_path="config/models.yaml",
        groq_api_key="gsk_fake",
        openrouter_api_key="sk-or-fake",
        nvidia_kimi_api_key="nvapi-kimi-fake",
        nvidia_glm_api_key="nvapi-glm-fake",
        opencode_api_key="oc_sk_fake",
        gemini_enabled=True,
        gemini_api_key="test-gemini-key",
        ollama_enabled=False,
        ollama_base_url="http://custom-ollama:11434",
        vllm_enabled=False,
    )
    cfg = load_models_config(settings)
    assert cfg.default_model == "gpt-oss-120b"
    assert cfg.backends["groq"].enabled is True
    assert cfg.backends["groq"].api_key == "gsk_fake"
    assert cfg.backends["groq"].base_url == "https://api.groq.com/openai/v1"
    assert cfg.backends["openrouter"].enabled is True
    assert cfg.backends["openrouter"].api_key == "sk-or-fake"
    assert cfg.backends["openrouter"].base_url == "https://openrouter.ai/api/v1"
    assert cfg.backends["nvidia_kimi"].enabled is True
    assert cfg.backends["nvidia_kimi"].api_key == "nvapi-kimi-fake"
    assert cfg.backends["nvidia_kimi"].discover_models is False
    assert cfg.backends["nvidia_glm"].enabled is True
    assert cfg.backends["nvidia_glm"].api_key == "nvapi-glm-fake"
    assert cfg.backends["opencode"].enabled is True
    assert cfg.backends["opencode"].base_url == "https://opencode.ai/inference/openai/v1"
    assert cfg.backends["opencode"].api_key == "oc_sk_fake"
    assert cfg.backends["opencode"].discover_models is False
    assert cfg.backends["gemini"].enabled is True
    assert cfg.backends["gemini"].api_key == "test-gemini-key"
    assert cfg.backends["ollama"].base_url == "http://custom-ollama:11434"
    assert cfg.backends["ollama"].enabled is False
    assert cfg.backends["vllm"].enabled is False
    alias_ids = [m.id for m in cfg.models]
    expected_cloud_order = [
        "gpt-oss-120b",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "glm-5.3-flash",
        "gemini-3.5-flash",
        "deepseek-v4.1-flash-free",
        "gemma-4-26b-a4b-it",
        "gemini-4-hydrogen",
        "gemma-4-31b-it",
        "gemini-4-argon",
        "gemini-4-carbon",
        "gemini-4-neon",
        "kimi-k3.1-pro",
        "toolcall-fast",
    ]
    assert alias_ids[: len(expected_cloud_order)] == expected_cloud_order
    assert {"gemma3-4b", "qwen2.5-7b", "llama3.1-8b", "deepseek-r1-8b"}.issubset(set(alias_ids))

    disabled_opencode = load_models_config(
        Settings(
            models_config_path="config/models.yaml",
            opencode_enabled=False,
            opencode_api_key="oc_sk_fake",
        )
    )
    assert disabled_opencode.backends["opencode"].enabled is False


@pytest.mark.asyncio
@respx.mock
async def test_nvidia_kimi_and_glm_independent_keys_and_fallback():
    from app.config import BackendConfig, ModelAliasConfig

    nv_cfg = ModelsFileConfig(
        default_model="kimi-k3.1-pro",
        backends={
            "nvidia_kimi": BackendConfig(
                type="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key="nvapi-kimi-test",
                enabled=True,
                discover_models=False,
            ),
            "nvidia_glm": BackendConfig(
                type="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key="nvapi-glm-test",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="kimi-k3.1-pro",
                backend="nvidia_kimi",
                upstream_model="moonshotai/kimi-k3.1-pro",
                fallback_models=["glm-5.3-flash"],
            ),
            ModelAliasConfig(
                id="glm-5.3-flash",
                backend="nvidia_glm",
                upstream_model="z-ai/glm-5.3-flash",
                fallback_models=["kimi-k3.1-pro"],
            ),
        ],
    )
    settings = Settings(api_keys="sk-client", auto_fallback=True, gemini_enabled=False, ollama_enabled=False)

    route = respx.post("https://integrate.api.nvidia.com/v1/chat/completions").mock(
        side_effect=[
            # 1. Direct default call -> Kimi succeeds
            httpx.Response(
                200,
                json={
                    "id": "cmpl-kimi",
                    "model": "moonshotai/kimi-k3.1-pro",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Hello from Kimi K3.1 Pro",
                                "reasoning_content": "Short thought",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            ),
            # 2. Direct full-ID call to z-ai/glm-5.3-flash -> GLM key used
            httpx.Response(
                200,
                json={
                    "id": "cmpl-glm",
                    "model": "z-ai/glm-5.3-flash",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Hello from GLM"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            ),
            # 3a. Kimi 503 overloaded -> triggers fallback to GLM
            httpx.Response(
                503,
                json={"message": "queue max_wait_ms limit reached", "type": "Overloaded", "code": 503},
            ),
            # 3b. Fallback GLM succeeds
            httpx.Response(
                200,
                json={
                    "id": "cmpl-glm-fb",
                    "model": "z-ai/glm-5.3-flash",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Fallback from GLM"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            ),
            # 4. Kimi 503 with X-Disable-Fallback: true -> returns 503 directly
            httpx.Response(
                503,
                json={"message": "queue max_wait_ms limit reached", "type": "Overloaded", "code": 503},
            ),
        ]
    )

    app = create_app(settings=settings, models_cfg=nv_cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"Authorization": "Bearer sk-client"}

            # 1. Default model uses Kimi key and exposes reasoning in /v1/ask
            r1 = await ac.post("/v1/ask", headers=h, json={"question": "Hi"})
            assert r1.status_code == 200
            assert r1.json()["model"] == "kimi-k3.1-pro"
            assert r1.json()["backend"] == "nvidia_kimi"
            assert r1.json()["answer"] == "Hello from Kimi K3.1 Pro"
            assert r1.json()["reasoning"] == "Short thought"
            assert route.calls[0].request.headers["Authorization"] == "Bearer nvapi-kimi-test"

            # 2. Full upstream name z-ai/glm-5.3-flash uses GLM key
            r2 = await ac.post(
                "/v1/chat/completions",
                headers=h,
                json={"model": "z-ai/glm-5.3-flash", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r2.status_code == 200
            assert r2.headers["X-Model-Backend"] == "nvidia_glm"
            assert route.calls[1].request.headers["Authorization"] == "Bearer nvapi-glm-test"

            # 3. Kimi 503 automatically falls back to GLM with transparency header
            r3 = await ac.post(
                "/v1/chat/completions",
                headers=h,
                json={"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r3.status_code == 200
            assert r3.headers["X-Fallback-From"] == "kimi-k3.1-pro"
            assert r3.headers["X-Model-Backend"] == "nvidia_glm"
            assert r3.headers["X-Upstream-Model"] == "z-ai/glm-5.3-flash"
            assert r3.json()["choices"][0]["message"]["content"] == "Fallback from GLM"
            assert route.calls[2].request.headers["Authorization"] == "Bearer nvapi-kimi-test"
            assert route.calls[3].request.headers["Authorization"] == "Bearer nvapi-glm-test"

            # 4. X-Disable-Fallback: true surfaces upstream 503 directly
            r4 = await ac.post(
                "/v1/chat/completions",
                headers={**h, "X-Disable-Fallback": "true"},
                json={"model": "kimi-k3.1-pro", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r4.status_code == 503
            assert r4.json()["error"]["code"] == "upstream_overloaded"
            assert "queue max_wait_ms limit reached" in r4.json()["error"]["message"]


@pytest.mark.asyncio
@respx.mock
async def test_gemini_backend_routing_and_list_error_parsing():
    from app.config import BackendConfig, ModelAliasConfig

    gemini_cfg = ModelsFileConfig(
        default_model="gemini-4-neon",
        backends={
            "gemini": BackendConfig(
                type="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="AQ.test-key",
                enabled=True,
            )
        },
        models=[
            ModelAliasConfig(
                id="gemini-4-neon",
                backend="gemini",
                upstream_model="gemini-4-neon",
                description="Gemini 4 Neon",
            )
        ],
    )
    settings = Settings(api_keys="sk-client", gemini_enabled=True, ollama_enabled=False)

    route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    ).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "chatcmpl-gem",
                    "object": "chat.completion",
                    "model": "gemini-4-neon",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Hello from Neon!"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            ),
            httpx.Response(
                429,
                json=[{"error": {"code": 429, "message": "Quota exceeded on free tier"}}],
            ),
        ]
    )

    app = create_app(settings=settings, models_cfg=gemini_cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            ok = await ac.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-client"},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
            assert ok.status_code == 200
            assert ok.headers["X-Model-Backend"] == "gemini"
            assert ok.headers["X-Upstream-Model"] == "gemini-4-neon"
            assert route.calls[0].request.headers["Authorization"] == "Bearer AQ.test-key"
            assert ok.json()["choices"][0]["message"]["content"] == "Hello from Neon!"

            rl = await ac.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-client"},
                json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert rl.status_code == 429
            assert rl.json()["error"]["code"] == "upstream_rate_limit"
            assert "Quota exceeded on free tier" in rl.json()["error"]["message"]


@pytest.mark.asyncio
@respx.mock
async def test_quick_q_endpoint_and_short_aliases():
    from app.config import BackendConfig, ModelAliasConfig

    cfg = ModelsFileConfig(
        default_model="kimi-k3.1-pro",
        backends={
            "nvidia_kimi": BackendConfig(
                type="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key="nvapi-k",
                enabled=True,
                discover_models=False,
            ),
            "nvidia_glm": BackendConfig(
                type="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key="nvapi-g",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="kimi-k3.1-pro",
                aliases=["pro", "kimi"],
                backend="nvidia_kimi",
                upstream_model="moonshotai/kimi-k3.1-pro",
                fallback_models=["glm-5.3-flash"],
            ),
            ModelAliasConfig(
                id="glm-5.3-flash",
                aliases=["fast", "glm"],
                backend="nvidia_glm",
                upstream_model="z-ai/glm-5.3-flash",
            ),
        ],
    )
    settings = Settings(api_keys="sk-quick", gemini_enabled=False, ollama_enabled=False)

    respx.post("https://integrate.api.nvidia.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "Ha Noi"}}],
                },
            ),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "Fast OK"}}],
                },
            ),
        ]
    )

    app = create_app(settings=settings, models_cfg=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"X-API-Key": "sk-quick"}
            r1 = await ac.post("/q", headers=h, content="Thu do VN la gi?")
            assert r1.status_code == 200
            assert r1.text == "Ha Noi\n"
            assert r1.headers["X-Model-Backend"] == "nvidia_kimi"

            r2 = await ac.get("/q", headers=h, params={"q": "Hi", "m": "fast"})
            assert r2.status_code == 200
            assert r2.text == "Fast OK\n"
            assert r2.headers["X-Model-Backend"] == "nvidia_glm"
            assert r2.headers["X-Upstream-Model"] == "z-ai/glm-5.3-flash"


@pytest.mark.asyncio
@respx.mock
async def test_opencode_deepseek_routing_aliases_and_fallback():
    from app.config import BackendConfig, ModelAliasConfig

    oc_cfg = ModelsFileConfig(
        default_model="kimi-k3.1-pro",
        backends={
            "opencode": BackendConfig(
                type="openai",
                base_url="https://opencode.ai/inference/openai/v1",
                api_key="oc_sk_test",
                enabled=True,
                discover_models=False,
            ),
            "nvidia_kimi": BackendConfig(
                type="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key="nvapi-k",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="deepseek-v4.1-flash-free",
                aliases=["deepseek", "ds"],
                backend="opencode",
                upstream_model="deepseek-v4.1-flash-free",
                fallback_models=["kimi-k3.1-pro"],
            ),
            ModelAliasConfig(
                id="kimi-k3.1-pro",
                aliases=["pro", "kimi"],
                backend="nvidia_kimi",
                upstream_model="moonshotai/kimi-k3.1-pro",
            ),
        ],
    )
    settings = Settings(api_keys="sk-oc", auto_fallback=True, gemini_enabled=False, ollama_enabled=False)

    respx.get("https://opencode.ai/inference/openai/v1/models").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": [{"id": "deepseek-v4.1-flash-free"}]})
    )
    respx.get("https://integrate.api.nvidia.com/v1/models").mock(
        return_value=httpx.Response(200, json={"object": "list", "data": []})
    )

    oc_route = respx.post("https://opencode.ai/inference/openai/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "id": "cmpl-ds-1",
                    "model": "deepseek-v4.1-flash-free",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from DeepSeek"}}],
                },
            ),
            httpx.Response(
                200,
                json={
                    "id": "cmpl-ds-2",
                    "model": "deepseek-v4.1-flash-free",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Short alias OK"}}],
                },
            ),
            httpx.Response(
                429,
                json={
                    "type": "error",
                    "error": {
                        "type": "FreeUsageLimitError",
                        "message": "Free usage limit reached.",
                    },
                },
            ),
            httpx.Response(
                429,
                json={
                    "type": "error",
                    "error": {
                        "type": "FreeUsageLimitError",
                        "message": "Free usage limit reached.",
                    },
                },
            ),
        ]
    )
    nv_route = respx.post("https://integrate.api.nvidia.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-kimi-fb",
                "model": "moonshotai/kimi-k3.1-pro",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Fallback Kimi"}}],
            },
        )
    )

    app = create_app(settings=settings, models_cfg=oc_cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"Authorization": "Bearer sk-oc"}

            # 1. Health check verifies OpenCode /models
            health = await ac.get("/health")
            assert health.status_code == 200
            assert health.json()["backends"]["opencode"]["status"] == "ok"
            assert health.json()["backends"]["opencode"]["available_models"] == 1

            # 2. Direct model call sends Bearer token and routes to OpenCode
            r1 = await ac.post(
                "/v1/chat/completions",
                headers=h,
                json={
                    "model": "deepseek-v4.1-flash-free",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-Model-Backend"] == "opencode"
            assert r1.headers["X-Upstream-Model"] == "deepseek-v4.1-flash-free"
            assert oc_route.calls[0].request.headers["Authorization"] == "Bearer oc_sk_test"
            assert r1.json()["choices"][0]["message"]["content"] == "Hello from DeepSeek"

            # 3. Quick /q short alias (ds)
            r2 = await ac.get("/q", headers=h, params={"q": "Ping", "m": "ds"})
            assert r2.status_code == 200
            assert r2.text == "Short alias OK\n"
            assert r2.headers["X-Model-Backend"] == "opencode"

            # 4. 429 on OpenCode falls back automatically to Kimi
            r3 = await ac.post(
                "/v1/chat/completions",
                headers=h,
                json={"model": "deepseek", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r3.status_code == 200
            assert r3.headers["X-Fallback-From"] == "deepseek"
            assert r3.headers["X-Model-Backend"] == "nvidia_kimi"
            assert r3.json()["choices"][0]["message"]["content"] == "Fallback Kimi"
            assert nv_route.call_count == 1

            # 5. X-Disable-Fallback: true surfaces 429 FreeUsageLimitError directly
            r4 = await ac.post(
                "/v1/chat/completions",
                headers={**h, "X-Disable-Fallback": "true"},
                json={"model": "deepseek-v4.1-flash-free", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert r4.status_code == 429
            assert r4.json()["error"]["code"] == "upstream_rate_limit"
            assert "Free usage limit reached." in r4.json()["error"]["message"]


@pytest.mark.asyncio
@respx.mock
async def test_short_curl_basic_auth_path_model_rank_and_models_text():
    from app.config import BackendConfig, ModelAliasConfig

    cfg = ModelsFileConfig(
        default_model="kimi-k3.1-pro",
        backends={
            "nvidia_kimi": BackendConfig(
                type="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key="nvapi-k",
                enabled=True,
                discover_models=False,
            ),
            "opencode": BackendConfig(
                type="openai",
                base_url="https://opencode.ai/inference/openai/v1",
                api_key="oc_sk_k",
                enabled=True,
                discover_models=False,
            ),
            "nvidia_glm": BackendConfig(
                type="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key="nvapi-g",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="kimi-k3.1-pro",
                aliases=["pro", "kimi"],
                backend="nvidia_kimi",
                upstream_model="moonshotai/kimi-k3.1-pro",
                tier="flagship",
                description="[Flagship] Kimi K3.1 Pro",
            ),
            ModelAliasConfig(
                id="deepseek-v4.1-flash-free",
                aliases=["ds", "deepseek"],
                backend="opencode",
                upstream_model="deepseek-v4.1-flash-free",
                tier="balanced",
                description="[Balanced] DeepSeek V4.1 Flash Free",
            ),
            ModelAliasConfig(
                id="glm-5.3-flash",
                aliases=["glm", "fast"],
                backend="nvidia_glm",
                upstream_model="z-ai/glm-5.3-flash",
                tier="balanced",
                description="[Fast] GLM 5.3 Flash",
            ),
        ],
    )
    settings = Settings(api_keys="sk-short", gemini_enabled=False, ollama_enabled=False)

    respx.post("https://integrate.api.nvidia.com/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "From #1 Kimi"}}]}),
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "From #3 GLM"}}]}),
        ]
    )
    respx.post("https://opencode.ai/inference/openai/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "From DS Path"}}]}),
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "From DS GET"}}]}),
        ]
    )

    app = create_app(settings=settings, models_cfg=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            # 1. GET /m requires auth and lists models in strongest -> weakest order
            unauth = await ac.get("/m")
            assert unauth.status_code == 401

            # curl -u :sk-short  (empty username, password=key)
            m_resp = await ac.get("/m", auth=("", "sk-short"))
            assert m_resp.status_code == 200
            lines = m_resp.text.strip().splitlines()
            assert "fastest -> slowest" in lines[0]
            assert "1. kimi-k3.1-pro [1, pro, kimi]" in lines[1]
            assert "2. deepseek-v4.1-flash-free [2, ds, deepseek]" in lines[2]
            assert "3. glm-5.3-flash [3, glm, fast]" in lines[3]

            # GET /v1/models exposes rank, tier, and numeric alias
            v1_models = await ac.get("/v1/models", auth=("sk-short", ""))
            assert v1_models.status_code == 200
            model_list = v1_models.json()["data"]
            assert [m["id"] for m in model_list] == [
                "kimi-k3.1-pro",
                "deepseek-v4.1-flash-free",
                "glm-5.3-flash",
            ]
            assert [m["rank"] for m in model_list] == [1, 2, 3]
            assert model_list[0]["tier"] == "flagship"
            assert "1" in model_list[0]["aliases"]

            # 2. POST /q/1 with Basic auth (curl -u :sk-short) -> strongest model
            r1 = await ac.post("/q/1", auth=("", "sk-short"), content="Hello")
            assert r1.status_code == 200
            assert r1.text == "From #1 Kimi\n"
            assert r1.headers["X-Model-Backend"] == "nvidia_kimi"

            # 3. POST /q/ds with Basic auth (curl -u sk-short:) -> OpenCode DeepSeek
            r2 = await ac.post("/q/ds", auth=("sk-short", ""), content="Hello")
            assert r2.status_code == 200
            assert r2.text == "From DS Path\n"
            assert r2.headers["X-Model-Backend"] == "opencode"

            # 4. GET /q/2?q=Hi -> 2nd strongest enabled model (DeepSeek)
            r3 = await ac.get("/q/2", auth=("", "sk-short"), params={"q": "Hi"})
            assert r3.status_code == 200
            assert r3.text == "From DS GET\n"
            assert r3.headers["X-Model-Backend"] == "opencode"

            # 5. POST /q/3 -> 3rd strongest enabled model (GLM)
            r4 = await ac.post("/q/3", auth=("", "sk-short"), content="Hi")
            assert r4.status_code == 200
            assert r4.text == "From #3 GLM\n"
            assert r4.headers["X-Model-Backend"] == "nvidia_glm"

            # 6. Out-of-range rank -> 404 model_not_found
            r_bad = await ac.post("/q/99", auth=("", "sk-short"), content="Hi")
            assert r_bad.status_code == 404
            assert r_bad.json()["error"]["code"] == "model_not_found"

            # 7. Wrong Basic auth key -> 401
            r_wrong = await ac.post("/q/1", auth=("", "wrong-key"), content="Hi")
            assert r_wrong.status_code == 401


@pytest.mark.asyncio
@respx.mock
async def test_non_streaming_token_cutoff_continuation_preserves_context():
    from app.config import BackendConfig, ModelAliasConfig

    cfg = ModelsFileConfig(
        default_model="gpt-oss-120b",
        backends={
            "groq": BackendConfig(
                type="openai",
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk-test",
                enabled=True,
                discover_models=False,
            ),
            "gemini": BackendConfig(
                type="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="gem-test",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="gpt-oss-120b",
                aliases=["groq", "oss"],
                backend="groq",
                upstream_model="openai/gpt-oss-120b",
                tier="ultra_fast",
            ),
            ModelAliasConfig(
                id="gemini-3.1-flash-lite",
                aliases=["lite31"],
                backend="gemini",
                upstream_model="gemini-3.1-flash-lite",
                tier="ultra_fast",
            ),
        ],
    )
    settings = Settings(api_keys="sk-cont", auto_fallback=True, max_continuations=2, ollama_enabled=False)

    groq_route = respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-groq-1",
                "model": "openai/gpt-oss-120b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Bước 1: Cài Docker.\nBước 2: Tạo"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            },
        )
    )
    gemini_route = respx.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-gem-2",
                "model": "gemini-3.1-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Bước 2: Tạo Dockerfile và chạy docker compose up.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 45, "completion_tokens": 20, "total_tokens": 65},
            },
        )
    )

    app = create_app(settings=settings, models_cfg=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"Authorization": "Bearer sk-cont"}
            resp = await ac.post(
                "/v1/chat/completions",
                headers=h,
                json={
                    "messages": [
                        {"role": "system", "content": "Trả lời tiếng Việt"},
                        {"role": "user", "content": "Hướng dẫn deploy Docker 2 bước"},
                    ],
                    "max_tokens": 15,
                },
            )
            assert resp.status_code == 200
            assert resp.headers["X-Continued-By"] == "gemini-3.1-flash-lite"
            assert resp.headers["X-Models-Chain"] == "gpt-oss-120b,gemini-3.1-flash-lite"

            body = resp.json()
            # Overlap "Bước 2: Tạo" should be deduplicated cleanly
            assert (
                body["choices"][0]["message"]["content"]
                == "Bước 1: Cài Docker.\nBước 2: Tạo Dockerfile và chạy docker compose up."
            )
            assert body["usage"]["total_tokens"] == 100

            # Verify Model #2 received full conversation context + partial assistant output, without tiny max_tokens cap
            sent_to_gem = json.loads(gemini_route.calls[0].request.content.decode("utf-8"))
            assert "max_tokens" not in sent_to_gem
            assert sent_to_gem["messages"][0]["content"] == "Trả lời tiếng Việt"
            assert sent_to_gem["messages"][1]["content"] == "Hướng dẫn deploy Docker 2 bước"
            assert sent_to_gem["messages"][2] == {
                "role": "assistant",
                "content": "Bước 1: Cài Docker.\nBước 2: Tạo",
            }
            assert sent_to_gem["messages"][3]["role"] == "user"
            assert groq_route.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_streaming_mid_response_drop_and_length_handoff_preserves_context():
    from app.config import BackendConfig, ModelAliasConfig

    cfg = ModelsFileConfig(
        default_model="gpt-oss-120b",
        backends={
            "groq": BackendConfig(
                type="openai",
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk-test",
                enabled=True,
                discover_models=False,
            ),
            "gemini": BackendConfig(
                type="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="gem-test",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="gpt-oss-120b",
                aliases=["groq"],
                backend="groq",
                upstream_model="openai/gpt-oss-120b",
                tier="ultra_fast",
            ),
            ModelAliasConfig(
                id="gemini-3.1-flash-lite",
                aliases=["lite31"],
                backend="gemini",
                upstream_model="gemini-3.1-flash-lite",
                tier="ultra_fast",
            ),
        ],
    )
    settings = Settings(api_keys="sk-stream", auto_fallback=True, max_continuations=2, ollama_enabled=False)

    # Case 1: Groq stream drops prematurely (no [DONE], no finish_reason)
    # Case 2: Groq stream hits token limit (finish_reason="length") on /q?stream=1
    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                content=b'data: {"id":"1","choices":[{"delta":{"content":"Phan 1: "},"finish_reason":null}]}\n\n',
                headers={"Content-Type": "text/event-stream"},
            ),
            httpx.Response(
                200,
                content=(
                    b'data: {"id":"2","choices":[{"delta":{"content":"Xin "},"finish_reason":null}]}\n\n'
                    b'data: {"id":"2","choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
                headers={"Content-Type": "text/event-stream"},
            ),
        ]
    )
    gem_route = respx.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").mock(
        side_effect=[
            httpx.Response(
                200,
                content=(
                    b'data: {"id":"g1","choices":[{"delta":{"content":"Phan 2 hoan chinh."},"finish_reason":null}]}\n\n'
                    b'data: {"id":"g1","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
                headers={"Content-Type": "text/event-stream"},
            ),
            httpx.Response(
                200,
                content=(
                    b'data: {"id":"g2","choices":[{"delta":{"content":"chao Viet Nam!"},"finish_reason":null}]}\n\n'
                    b'data: {"id":"g2","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
                headers={"Content-Type": "text/event-stream"},
            ),
        ]
    )

    app = create_app(settings=settings, models_cfg=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"Authorization": "Bearer sk-stream"}

            # 1. SSE /v1/chat/completions recovers seamlessly from premature drop
            r1 = await ac.post(
                "/v1/chat/completions",
                headers=h,
                json={"messages": [{"role": "user", "content": "Viet 2 phan"}], "stream": True},
            )
            assert r1.status_code == 200
            text1 = r1.text
            assert "Phan 1: " in text1
            assert "Phan 2 hoan chinh." in text1
            assert text1.count("data: [DONE]") == 1
            sent1 = json.loads(gem_route.calls[0].request.content.decode("utf-8"))
            assert sent1["messages"][1] == {"role": "assistant", "content": "Phan 1:"}

            # 2. Plain-text streaming /q?stream=1 continues seamlessly on finish_reason="length"
            r2 = await ac.post("/q", headers=h, params={"stream": "1"}, content="Chao hoi")
            assert r2.status_code == 200
            assert r2.text == "Xin chao Viet Nam!\n"
            sent2 = json.loads(gem_route.calls[1].request.content.decode("utf-8"))
            assert sent2["messages"][0]["role"] == "system"
            assert {"role": "assistant", "content": "Xin"} in sent2["messages"]


@pytest.mark.asyncio
@respx.mock
async def test_quick_session_context_and_openrouter_toolcall_fallback():
    from app.config import BackendConfig, ModelAliasConfig

    cfg = ModelsFileConfig(
        default_model="gpt-oss-120b",
        backends={
            "groq": BackendConfig(
                type="openai",
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk-test",
                enabled=True,
                discover_models=False,
            ),
            "gemini": BackendConfig(
                type="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="gem-test",
                enabled=True,
                discover_models=False,
            ),
            "openrouter": BackendConfig(
                type="openai",
                base_url="https://openrouter.ai/api/v1",
                api_key="sk-or-test",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="gpt-oss-120b",
                aliases=["groq"],
                backend="groq",
                upstream_model="openai/gpt-oss-120b",
                tier="ultra_fast",
            ),
            ModelAliasConfig(
                id="gemini-3.1-flash-lite",
                aliases=["lite31"],
                backend="gemini",
                upstream_model="gemini-3.1-flash-lite",
                tier="ultra_fast",
            ),
            ModelAliasConfig(
                id="toolcall-fast",
                aliases=["toolcall", "or"],
                backend="openrouter",
                upstream_model="scaledown/toolcall-fast:free",
                tier="specialized",
                fallback_models=["gpt-oss-120b"],
            ),
        ],
    )
    settings = Settings(api_keys="sk-sess", auto_fallback=True, ollama_enabled=False)

    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Chào An!"}}]}),
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Fallback from Groq"}}]}),
        ]
    )
    gem_route = respx.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Bạn tên là An."}}]},
        )
    )
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            400,
            json={"error": {"message": "The toolcall model requires a non-empty 'tools' array", "code": 400}},
        )
    )

    app = create_app(settings=settings, models_cfg=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"X-API-Key": "sk-sess"}

            # Turn 1 on model #1 (Groq) with session id
            t1 = await ac.post("/q/1", headers=h, params={"sid": "an"}, content="Tôi tên là An")
            assert t1.status_code == 200
            assert t1.text == "Chào An!\n"

            # Turn 2 switches to model #2 (Gemini) and keeps Turn 1 context
            t2 = await ac.post("/q/2", headers=h, params={"sid": "an"}, content="Tôi tên gì?")
            assert t2.status_code == 200
            assert t2.text == "Bạn tên là An.\n"
            sent = json.loads(gem_route.calls[0].request.content.decode("utf-8"))
            assert sent["messages"][0]["role"] == "system"
            assert sent["messages"][1:] == [
                {"role": "user", "content": "Tôi tên là An"},
                {"role": "assistant", "content": "Chào An!"},
                {"role": "user", "content": "Tôi tên gì?"},
            ]

            # Clear session
            cleared = await ac.delete("/q/session/an", headers=h)
            assert cleared.status_code == 200
            assert cleared.json()["cleared"] is True

            # Calling toolcall-fast without tools gracefully falls back to Groq
            fb = await ac.post("/q/toolcall", headers=h, content="Xin chào")
            assert fb.status_code == 200
            assert fb.text == "Fallback from Groq\n"
            assert fb.headers["X-Fallback-From"] == "toolcall"
            assert fb.headers["X-Model-Backend"] == "groq"


@pytest.mark.asyncio
@respx.mock
async def test_reasoning_model_exhausting_tokens_before_content_hands_off_cleanly():
    from app.config import BackendConfig, ModelAliasConfig

    cfg = ModelsFileConfig(
        default_model="gpt-oss-120b",
        backends={
            "groq": BackendConfig(
                type="openai",
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk-test",
                enabled=True,
                discover_models=False,
            ),
            "gemini": BackendConfig(
                type="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key="gem-test",
                enabled=True,
                discover_models=False,
            ),
        },
        models=[
            ModelAliasConfig(
                id="gpt-oss-120b",
                backend="groq",
                upstream_model="openai/gpt-oss-120b",
            ),
            ModelAliasConfig(
                id="gemini-3.1-flash-lite",
                backend="gemini",
                upstream_model="gemini-3.1-flash-lite",
            ),
        ],
    )
    settings = Settings(api_keys="sk-r", auto_fallback=True, ollama_enabled=False)

    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-r1",
                "model": "openai/gpt-oss-120b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "", "reasoning": "Thinking..."},
                        "finish_reason": "length",
                    }
                ],
            },
        )
    )
    gem_route = respx.post("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-g2",
                "model": "gemini-3.1-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Complete answer from #2"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )

    app = create_app(settings=settings, models_cfg=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            resp = await ac.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer sk-r"},
                json={"messages": [{"role": "user", "content": "Liệt kê 5 ý"}], "max_tokens": 35},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Fallback-From"] == "gpt-oss-120b"
            assert resp.headers["X-Model-Used"] == "gemini-3.1-flash-lite"
            assert resp.json()["choices"][0]["message"]["content"] == "Complete answer from #2"
            sent = json.loads(gem_route.calls[0].request.content.decode("utf-8"))
            assert "max_tokens" not in sent


@pytest.mark.asyncio
@respx.mock
async def test_quick_output_formatting_clean_color_and_md():
    from app.config import BackendConfig, ModelAliasConfig
    from app.formatter import format_terminal_text

    sample_md = (
        "### Giới thiệu Docker\n"
        "**Docker** giúp đóng gói `container` nhanh.\n\n"
        "* Nhẹ hơn **VM**\n"
        "* Dễ deploy\n\n"
        "| Tên | Tốc độ |\n"
        "|---|---|\n"
        "| Groq | **0.75s** |\n\n"
        "```python\n"
        "print('**keep_inside_code**')\n"
        "```\n"
    )
    cleaned = format_terminal_text(sample_md, mode="clean")
    assert "[Giới thiệu Docker]" in cleaned
    assert "Docker giúp đóng gói container nhanh." in cleaned
    assert "**Docker**" not in cleaned
    assert "- Nhẹ hơn VM" in cleaned
    assert "Groq  |  0.75s" in cleaned
    assert "  print('**keep_inside_code**')" in cleaned

    colored = format_terminal_text(sample_md, mode="color")
    assert "\033[1;36mGiới thiệu Docker\033[0m" in colored
    assert "\033[1mDocker\033[0m" in colored
    assert "\033[33mcontainer\033[0m" in colored

    assert format_terminal_text(sample_md, mode="md") == sample_md

    # Verify /q endpoint applies fmt=clean by default and supports fmt=color / fmt=md
    cfg = ModelsFileConfig(
        default_model="gpt-oss-120b",
        backends={
            "groq": BackendConfig(
                type="openai",
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk-test",
                enabled=True,
                discover_models=False,
            )
        },
        models=[
            ModelAliasConfig(
                id="gpt-oss-120b",
                backend="groq",
                upstream_model="openai/gpt-oss-120b",
            )
        ],
    )
    settings = Settings(api_keys="sk-fmt", gemini_enabled=False, ollama_enabled=False)
    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "### Tiêu đề\n- **Ý 1**: Rõ ràng"}}]},
        )
    )

    app = create_app(settings=settings, models_cfg=cfg)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as ac:
            h = {"X-API-Key": "sk-fmt"}
            r_clean = await ac.post("/q", headers=h, content="Test")
            assert r_clean.status_code == 200
            assert r_clean.headers["X-Format-Mode"] == "clean"
            assert "[Tiêu đề]" in r_clean.text
            assert "- Ý 1: Rõ ràng" in r_clean.text
            assert "**" not in r_clean.text

            r_color = await ac.post("/q", headers=h, params={"fmt": "color"}, content="Test")
            assert r_color.status_code == 200
            assert r_color.headers["X-Format-Mode"] == "color"
            assert "\033[1;36mTiêu đề\033[0m" in r_color.text

            r_md = await ac.post("/q", headers=h, params={"fmt": "md"}, content="Test")
            assert r_md.status_code == 200
            assert r_md.headers["X-Format-Mode"] == "md"
            assert "### Tiêu đề" in r_md.text
            assert "**Ý 1**" in r_md.text


@pytest.mark.asyncio
async def test_web_chat_ui_and_content_negotiation(client: httpx.AsyncClient):
    # API / curl default Accept -> JSON
    api_resp = await client.get("/")
    assert api_resp.status_code == 200
    assert "application/json" in api_resp.headers["content-type"]
    assert api_resp.json()["web_ui"] == "/chat"

    # Browser Accept: text/html -> Web Chat HTML UI
    browser_resp = await client.get(
        "/",
        headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
    )
    assert browser_resp.status_code == 200
    assert "text/html" in browser_resp.headers["content-type"]
    assert "TrongAn AI" in browser_resp.text
    assert "/q/${encodeURIComponent(model)}?stream=1" in browser_resp.text

    # Direct /chat always returns Web Chat HTML UI
    chat_resp = await client.get("/chat")
    assert chat_resp.status_code == 200
    assert "text/html" in chat_resp.headers["content-type"]
    assert "TrongAn AI" in chat_resp.text

