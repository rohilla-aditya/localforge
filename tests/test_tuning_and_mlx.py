"""Unit & integration tests for Pillar 1: Runtime Auto-Tuning, MLX Backend, Smart Router & Bench."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from src.backends.base import GenerationStats, ModelNotFoundError, StreamChunk, UnsupportedFeatureError
from src.backends.mlx import MLXBackend
from src.backends.ollama import OllamaBackend
from src.cli import build_parser
from src.engine.engine import InferenceEngine
from src.engine.router import classify_prompt_role, route_smart_model
from src.hardware import HardwareProfile
from src.main import app
from src.tuning import (
    bucket_num_ctx,
    estimate_tokens,
    get_model_sampling_profile,
    load_tuning_config,
    recommend_tuning,
    save_tuning_config,
)


def _hw(tier: str = "24gb", ram: float = 24.0, vendor: str | None = "apple") -> HardwareProfile:
    return HardwareProfile(
        platform="Darwin" if vendor == "apple" else "Linux",
        arch="arm64" if vendor == "apple" else "x86_64",
        chip="Apple M4 Pro" if vendor == "apple" else "AMD Ryzen 9",
        total_ram_gb=ram,
        available_ram_gb=ram * 0.6,
        used_ram_percent=40.0,
        free_disk_gb=120.0,
        gpu_vendor=vendor,
        gpu_name="Apple M4 Pro (Metal)" if vendor == "apple" else None,
        gpu_vram_gb=ram * 0.75 if vendor == "apple" else None,
        tier=tier,
    )


# ── Tuning & Context Bucketing ──────────────────────────────────────────────

def test_recommend_tuning_per_tier():
    t8 = recommend_tuning(_hw("8gb", 8.0, "apple"))
    assert t8.env["OLLAMA_FLASH_ATTENTION"] == "1"
    assert t8.env["OLLAMA_KV_CACHE_TYPE"] == "q4_0"
    assert t8.max_ctx_bucket == 8192
    assert t8.mlx_recommended is True
    assert "mlx_lm.server" in (t8.mlx_hint or "")

    t24 = recommend_tuning(_hw("24gb", 24.0, "nvidia"))
    assert t24.env["OLLAMA_KV_CACHE_TYPE"] == "q8_0"
    assert t24.max_ctx_bucket == 32768
    assert t24.mlx_recommended is False
    assert t24.mlx_hint is None


def test_bucket_num_ctx_stable_tiers():
    assert bucket_num_ctx(200, max_tokens=512, tier="24gb") == 4096
    assert bucket_num_ctx(4500, max_tokens=1024, tier="24gb") == 8192
    assert bucket_num_ctx(9000, max_tokens=1024, tier="16gb") == 16384
    assert bucket_num_ctx(25000, max_tokens=1024, tier="8gb") == 8192  # capped by 8gb tier


def test_estimate_tokens_and_sampling_profile():
    est = estimate_tokens(messages=[{"role": "user", "content": "Hello world " * 40}])
    assert est > 100
    qwen_prof = get_model_sampling_profile("ollama/qwen3:8b")
    assert qwen_prof["top_k"] == 20
    assert qwen_prof["top_p"] == 0.9
    gemma_prof = get_model_sampling_profile("gemma4:12b")
    assert gemma_prof["top_k"] == 64


def test_tuning_config_roundtrip_and_ollama_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path))
    assert load_tuning_config() == {}
    saved = save_tuning_config({
        "tier": "16gb",
        "default_keep_alive": "15m",
        "bucket_ctx_enabled": True,
        "apply_sampling_profiles": True,
    })
    assert saved["default_keep_alive"] == "15m"
    assert load_tuning_config()["bucket_ctx_enabled"] is True

    backend = OllamaBackend()
    payload = backend._generate_payload(
        prompt="Write a hello world script",
        model="qwen3:8b",
        temperature=0.7,
        max_tokens=512,
        system=None,
        think=None,
    )
    assert payload["keep_alive"] == "15m"
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["top_k"] == 20


# ── Smart Complexity Router ─────────────────────────────────────────────────

def test_classify_prompt_role_heuristics():
    role, _ = classify_prompt_role(prompt="What is the capital of Japan?")
    assert role == "fast"

    role, _ = classify_prompt_role(prompt="Debug this Python traceback in def parse():")
    assert role == "code"

    role, _ = classify_prompt_role(prompt="Compare the trade-offs of Raft vs Paxos step by step")
    assert role == "reasoning"

    role, _ = classify_prompt_role(prompt="hi", has_tools=True)
    assert role == "code"

    role, _ = classify_prompt_role(prompt="Return user profile", has_json_schema=True)
    assert role == "reasoning"


def test_route_smart_model_prefers_pulled_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path))
    # Only qwen2.5:7b is pulled, fast alias would otherwise point to unpulled llama3.2:3b
    decision = route_smart_model(
        pulled_ids={"ollama/qwen2.5:7b"},
        profile=_hw("24gb", 24.0, "apple"),
        prompt="Hi!",
    )
    assert decision.resolved_model == "ollama/qwen2.5:7b"
    assert "fallback" in decision.reason


@pytest.mark.asyncio
async def test_engine_resolves_smart_and_mlx_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path))
    engine = InferenceEngine()
    backend, bare = engine._resolve("mlx/mlx-community/Qwen3-8B-4bit")
    assert isinstance(backend, MLXBackend)
    assert bare == "mlx-community/Qwen3-8B-4bit"

    engine.list_all_models = AsyncMock(return_value=[])
    resolved = await engine.resolve_model("smart", prompt="Debug this Python exception")
    assert resolved  # resolves to a concrete catalog model for 'code'
    assert engine.last_route_reason and "smart->code" in engine.last_route_reason


# ── MLX Backend (Mocked HTTP Transport) ─────────────────────────────────────

@pytest.mark.asyncio
async def test_mlx_backend_chat_and_stream():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "mlx-community/Qwen3-8B-4bit", "owned_by": "mlx"}]})
        body = json.loads(request.content.decode())
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"MLX!"},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Hi from MLX"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 3},
                "timings": {"prompt_ms": 18.5, "predicted_ms": 40.0},
            },
        )

    mlx = MLXBackend(base_url="http://mlx.test/v1")
    mlx._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://mlx.test/v1")

    assert await mlx.health_check() is True
    models = await mlx.list_models()
    assert len(models) == 1 and models[0].id == "mlx/mlx-community/Qwen3-8B-4bit"

    res = await mlx.generate("hi", model="mlx-community/Qwen3-8B-4bit")
    assert res.text == "Hi from MLX"
    assert res.stats.decode_tps == 75.0  # 3 / 0.040s

    chunks = []
    final_stats = None
    async for ch in mlx.stream("hi", model="mlx-community/Qwen3-8B-4bit"):
        if ch.text:
            chunks.append(ch.text)
        if ch.stats:
            final_stats = ch.stats
    assert "".join(chunks) == "Hello MLX!"
    assert final_stats is not None and final_stats.completion_tokens == 2

    with pytest.raises(UnsupportedFeatureError):
        await mlx.embed(["hello"], model="mlx-community/Qwen3-8B-4bit")

    await mlx.close()


@pytest.mark.asyncio
async def test_mlx_backend_404_raises_model_not_found():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "not loaded"}})

    mlx = MLXBackend(base_url="http://mlx.test/v1")
    mlx._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://mlx.test/v1")
    with pytest.raises(ModelNotFoundError):
        await mlx.generate("hi", model="missing-model")
    await mlx.close()


# ── API Endpoints: /v1/system/tuning & /v1/bench ────────────────────────────

@pytest.mark.asyncio
async def test_system_tuning_and_bench_endpoints():
    engine = MagicMock()
    mlx_mock = MagicMock()
    mlx_mock.health_check = AsyncMock(return_value=False)
    engine.backends = {"mlx": mlx_mock}
    engine.resolve_model = AsyncMock(side_effect=lambda m: m)

    async def fake_stream(model, messages, **kwargs):
        tps_eval = 100.0 if "fast" in model else 200.0
        yield StreamChunk(text="Flash ")
        yield StreamChunk(text="Attention")
        yield StreamChunk(
            stats=GenerationStats(
                prompt_tokens=20,
                completion_tokens=10,
                finish_reason="stop",
                prompt_eval_ms=25.0,
                eval_ms=tps_eval,
            )
        )

    engine.chat_stream = fake_stream
    app.state.engine = engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_tune = await client.get("/v1/system/tuning")
        assert r_tune.status_code == 200
        body = r_tune.json()
        assert body["recommended"]["env"]["OLLAMA_FLASH_ATTENTION"] == "1"
        assert body["mlx_running"] is False

        r_bench = await client.post("/v1/bench", json={"models": ["ollama/fast:3b", "ollama/slow:12b"]})
        assert r_bench.status_code == 200
        b = r_bench.json()
        assert b["fastest_model"] == "ollama/fast:3b"
        assert len(b["results"]) == 2
        assert b["results"][0]["decode_tps"] == 100.0
        assert b["results"][1]["decode_tps"] == 50.0


def test_cli_parses_tune_and_bench():
    parser = build_parser()
    a1 = parser.parse_args(["tune", "--apply", "--json"])
    assert a1.command == "tune" and a1.apply is True and a1.json is True
    a2 = parser.parse_args(["bench", "ollama/qwen3:8b", "--max-tokens", "128"])
    assert a2.command == "bench" and a2.models == ["ollama/qwen3:8b"] and a2.max_tokens == 128
