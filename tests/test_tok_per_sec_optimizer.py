"""Unit & integration tests for the tok/s optimizer: roofline, sticky ctx, adaptive thinking & LlamaCppBackend."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from src.backends.base import GenerationResult, GenerationStats, StreamChunk
from src.backends.llamacpp import LlamaCppBackend
from src.backends.ollama import OllamaBackend
from src.cli import build_parser
from src.engine.engine import InferenceEngine
from src.engine.router import recommend_think_for_role
from src.hardware import (
    bandwidth_efficiency_pct,
    detect_hardware,
    estimate_memory_bandwidth_gbps,
    estimate_roofline_tps,
)
from src.main import app
from src.tuning import (
    canonicalize_tools,
    estimate_system_keep_tokens,
    get_model_active_weights_gb,
    reset_sticky_ctx,
    save_tuning_config,
    sticky_num_ctx,
)


# ── Hardware Bandwidth Roofline & MoE Active Weights ────────────────────────

def test_bandwidth_roofline_and_moe_active_weights():
    assert estimate_memory_bandwidth_gbps("Apple M4 Pro", "Apple M4 Pro (Metal)") == 273.0
    assert estimate_memory_bandwidth_gbps("Apple M4 Max", None) == 546.0
    assert estimate_memory_bandwidth_gbps("AMD", "NVIDIA GeForce RTX 4090") == 1008.0

    # MoE qwen3:30b-a3b reads only 2.2 GB active weights per decode token -> high roofline!
    moe_active = get_model_active_weights_gb("ollama/qwen3:30b-a3b")
    assert moe_active == 2.2
    roof_moe = estimate_roofline_tps(moe_active, 273.0)
    assert roof_moe and roof_moe > 100.0
    assert bandwidth_efficiency_pct(75.0, roof_moe) == pytest.approx(71.1, abs=0.5)

    hw = detect_hardware()
    assert hw.perf_cores is None or hw.perf_cores >= 1


# ── Sticky num_ctx, num_keep, P-core num_thread, num_batch & Tool Prefix ────

def test_sticky_num_ctx_prevents_kv_shrink_thrashing():
    reset_sticky_ctx()
    assert sticky_num_ctx("qwen3:8b", 300, max_tokens=512, tier="24gb") == 4096
    # Long turn steps up to 8192
    assert sticky_num_ctx("qwen3:8b", 4600, max_tokens=1024, tier="24gb") == 8192
    # Shorter follow-up stays sticky at 8192 instead of shrinking back to 4096!
    assert sticky_num_ctx("qwen3:8b", 200, max_tokens=512, tier="24gb") == 8192
    reset_sticky_ctx("qwen3:8b")
    assert sticky_num_ctx("qwen3:8b", 200, max_tokens=512, tier="24gb") == 4096


def test_canonicalize_tools_and_ollama_tuning_options(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path))
    reset_sticky_ctx()
    save_tuning_config({
        "tier": "24gb",
        "bucket_ctx_enabled": True,
        "num_batch": 1024,
        "num_thread": 10,
        "pin_perf_cores": True,
        "default_keep_alive": "15m",
    })

    tools_a = [
        {"type": "function", "function": {"name": "z_tool", "parameters": {"b": 2, "a": 1}}},
        {"type": "function", "function": {"name": "a_tool", "parameters": {"x": 1}}},
    ]
    tools_b = [
        {"type": "function", "function": {"parameters": {"x": 1}, "name": "a_tool"}},
        {"type": "function", "function": {"parameters": {"a": 1, "b": 2}, "name": "z_tool"}},
    ]
    assert json.dumps(canonicalize_tools(tools_a)) == json.dumps(canonicalize_tools(tools_b))

    payload = OllamaBackend._chat_payload(
        messages=[{"role": "user", "content": "Hello"}],
        model="qwen3:8b",
        options={"temperature": 0.2, "num_predict": 256},
        system="You are a precise coding assistant.",
        think=None,
        tools=tools_a,
    )
    assert payload["options"]["num_batch"] == 1024
    assert payload["options"]["num_thread"] == 10
    assert payload["options"]["num_keep"] == estimate_system_keep_tokens(system="You are a precise coding assistant.")
    assert payload["tools"][0]["function"]["name"] == "a_tool"


# ── Adaptive Thinking Controller in Smart Mode ──────────────────────────────

def test_recommend_think_for_role_skips_thinking_on_simple_prompts():
    assert recommend_think_for_role("fast", latest_text="Capital of France?") is False
    assert recommend_think_for_role("code", latest_text="Write a 1-line lambda") is False
    assert recommend_think_for_role("code", latest_text="Analyze and architect a distributed lock") is True
    assert recommend_think_for_role("reasoning", latest_text="Prove sqrt(2) is irrational") is True


@pytest.mark.asyncio
async def test_openai_compat_applies_adaptive_think_for_smart_mode_without_overriding_explicit():
    engine = MagicMock()
    engine.resolve_model = AsyncMock(return_value="ollama/qwen3:8b")
    engine.backend_name_for = MagicMock(return_value="ollama")
    engine.last_route_reason = "smart->fast: short, straightforward prompt"
    engine.last_recommended_think = False
    engine.last_queue_wait_ms = 0.0
    engine.response_cache = None
    engine.chat = AsyncMock(return_value=GenerationResult(
        text="Paris",
        stats=GenerationStats(prompt_tokens=6, completion_tokens=1, eval_ms=10.0),
    ))
    app.state.engine = engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Adaptive think=False applied automatically when caller omits think
        r1 = await client.post("/v1/chat/completions", json={
            "model": "smart",
            "messages": [{"role": "user", "content": "Capital of France?"}],
        })
        assert r1.status_code == 200
        assert r1.headers.get("x-localforge-think") == "off"
        assert engine.chat.call_args.kwargs["think"] is False

        # Explicit think=True is ALWAYS respected
        r2 = await client.post("/v1/chat/completions", json={
            "model": "smart",
            "think": True,
            "messages": [{"role": "user", "content": "Capital of France?"}],
        })
        assert r2.status_code == 200
        assert "x-localforge-think" not in r2.headers
        assert engine.chat.call_args.kwargs["think"] is True


# ── Native LlamaCppBackend (llama-server) ───────────────────────────────────

@pytest.mark.asyncio
async def test_llamacpp_backend_cache_prompt_timings_stream_and_embed():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen3-8B-Q4_K_M"}]})
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]})
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"delta":{"content":"Fast "},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"llama!"},"finish_reason":"stop"}],'
                '"timings":{"prompt_n":12,"predicted_n":4,"prompt_ms":15.0,"predicted_ms":40.0}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "Cached reply"}, "finish_reason": "stop"}],
            "timings": {"prompt_n": 10, "predicted_n": 5, "prompt_ms": 12.0, "predicted_ms": 50.0},
        })

    llama = LlamaCppBackend(base_url="http://llama.test/v1")
    llama._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://llama.test/v1")

    assert await llama.health_check() is True
    models = await llama.list_models()
    assert len(models) == 1 and models[0].id == "llamacpp/Qwen3-8B-Q4_K_M"

    res = await llama.generate("hi", model="Qwen3-8B-Q4_K_M")
    assert res.text == "Cached reply"
    assert res.stats.decode_tps == 100.0  # 5 / 0.05s
    assert seen_payloads[0]["cache_prompt"] is True

    chunks = []
    stats = None
    async for ch in llama.stream("hi", model="Qwen3-8B-Q4_K_M"):
        if ch.text:
            chunks.append(ch.text)
        if ch.stats:
            stats = ch.stats
    assert "".join(chunks) == "Fast llama!"
    assert stats is not None and stats.decode_tps == 100.0

    vecs = await llama.embed(["hello"], model="Qwen3-8B-Q4_K_M")
    assert vecs == [[0.5, 0.5]]

    # Engine prefix routing
    eng = InferenceEngine()
    b, bare = eng._resolve("llamacpp/Qwen3-8B-Q4_K_M")
    assert isinstance(b, LlamaCppBackend) and bare == "Qwen3-8B-Q4_K_M"
    await llama.close()


@pytest.mark.asyncio
async def test_llamacpp_probe_cooldown_short_circuits():
    attempts = 0
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("refused")

    llama = LlamaCppBackend(base_url="http://llama.down/v1", probe_cooldown_s=30.0)
    llama._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://llama.down/v1")
    assert await llama.list_models() == []
    assert await llama.health_check() is False
    assert attempts == 1
    await llama.close()


def test_cli_parses_sweep_save_and_warmup():
    p = build_parser()
    a1 = p.parse_args(["bench", "ollama/qwen3:8b", "--sweep", "--save"])
    assert a1.sweep is True and a1.save is True
    a2 = p.parse_args(["serve", "--warmup", "--port", "8002"])
    assert a2.warmup is True and a2.port == 8002
