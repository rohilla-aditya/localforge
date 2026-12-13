"""
Concurrency, parallelization, caching, and hot-path performance tests for the control plane.

Covers:
  - ModelAffinityScheduler: affinity ordering, parallel same-model slots, exclusive switch,
    anti-starvation drain gate, and mid-queue cancellation safety.
  - EmbeddingBatcher: micro-batch coalescing, partial cache hits, and sibling cancellation isolation.
  - Deterministic ResponseCache & Cache-Control bypass.
  - Parallel TTL-cached model discovery + MLX unreachable cooldown.
  - Non-blocking batched SQLite request logging.
  - Packed float32 BLOB vector storage in knowledge RAG.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from src.api import request_log
from src.backends.base import GenerationResult, GenerationStats
from src.backends.mlx import MLXBackend
from src.db import logger as db_logger
from src.engine.cache import TTLLRUCache
from src.engine.engine import InferenceEngine
from src.engine.scheduler import EmbeddingBatcher, ModelAffinityScheduler
from src.hardware import detect_hardware, get_hardware_tier
from src.knowledge import _pack_vector, _unpack_vector, index_path, search_collection
from src.main import app
from src.models.schemas import ModelInfo


# ── ModelAffinityScheduler ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scheduler_prefers_model_affinity_to_avoid_vram_thrashing():
    """With max_concurrent=1, queued A requests batch together before switching to B."""
    sched = ModelAffinityScheduler(max_concurrent=1, single_model_exclusive=True, starvation_window_s=60.0)
    gate = asyncio.Event()
    order: list[str] = []

    async def worker(tag: str, model: str, wait_gate: bool = False):
        async with sched.acquire(model):
            order.append(f"{tag}:{model}")
            if wait_gate:
                await gate.wait()
            else:
                await asyncio.sleep(0.005)

    t0 = asyncio.create_task(worker("0", "A", wait_gate=True))
    await asyncio.sleep(0.01)

    # Enqueue interleaved B, A, B, A while A is active.
    queued = [
        asyncio.create_task(worker("1", "B")),
        asyncio.create_task(worker("2", "A")),
        asyncio.create_task(worker("3", "B")),
        asyncio.create_task(worker("4", "A")),
    ]
    await asyncio.sleep(0.015)
    gate.set()
    await asyncio.gather(t0, *queued)

    # All A jobs run before switching to B -> only 1 model switch instead of 4!
    models_order = [item.split(":")[1] for item in order]
    assert models_order == ["A", "A", "A", "B", "B"]
    snap = sched.snapshot()
    assert snap["model_switches"] == 1
    assert snap["affinity_hits"] == 3
    assert snap["active_count"] == 0 and snap["queued_count"] == 0


@pytest.mark.asyncio
async def test_scheduler_runs_same_model_in_parallel_and_drains_before_switch():
    """max_concurrent=2 runs 2 A requests concurrently, then drains both before starting B."""
    sched = ModelAffinityScheduler(max_concurrent=2, single_model_exclusive=True, starvation_window_s=60.0)
    both_running = asyncio.Event()
    release_a = asyncio.Event()
    active_a = 0
    peak_a = 0
    b_saw_active_a = False

    async def run_a():
        nonlocal active_a, peak_a
        async with sched.acquire("A"):
            active_a += 1
            peak_a = max(peak_a, active_a)
            if active_a == 2:
                both_running.set()
            await release_a.wait()
            active_a -= 1

    async def run_b():
        nonlocal b_saw_active_a
        async with sched.acquire("B"):
            b_saw_active_a = active_a > 0

    ta1 = asyncio.create_task(run_a())
    ta2 = asyncio.create_task(run_a())
    await asyncio.wait_for(both_running.wait(), timeout=1.0)
    assert peak_a == 2

    tb = asyncio.create_task(run_b())
    await asyncio.sleep(0.02)
    assert not tb.done()  # B must wait for A slots to drain

    release_a.set()
    await asyncio.gather(ta1, ta2, tb)
    assert b_saw_active_a is False
    assert sched.snapshot()["active_count"] == 0


@pytest.mark.asyncio
async def test_scheduler_anti_starvation_drain_gate_promotes_cold_model():
    """Once cold waiter B ages past starvation_window_s, newly arriving A waiters yield to B."""
    sched = ModelAffinityScheduler(max_concurrent=2, single_model_exclusive=True, starvation_window_s=0.04)
    release_first = asyncio.Event()
    order: list[str] = []

    async def first_a():
        async with sched.acquire("A"):
            order.append("A0")
            await release_first.wait()

    async def job(label: str, model: str):
        async with sched.acquire(model):
            order.append(label)
            await asyncio.sleep(0.005)

    t_a0 = asyncio.create_task(first_a())
    await asyncio.sleep(0.005)

    # Enqueue B and let it age past starvation_window_s (0.04s).
    t_b = asyncio.create_task(job("B_starving", "B"))
    await asyncio.sleep(0.06)

    # Now a new same-model A1 arrives; drain gate must hold A1 so starving B runs first.
    t_a1 = asyncio.create_task(job("A1_late", "A"))
    await asyncio.sleep(0.01)
    assert "A1_late" not in order  # held behind drain gate!

    release_first.set()
    await asyncio.gather(t_a0, t_b, t_a1)
    assert order == ["A0", "B_starving", "A1_late"]


@pytest.mark.asyncio
async def test_scheduler_cancellation_does_not_leak_slots_or_deadlock():
    sched = ModelAffinityScheduler(max_concurrent=1, single_model_exclusive=True, starvation_window_s=0.03)
    release = asyncio.Event()
    ran = []

    async def holder():
        async with sched.acquire("A"):
            await release.wait()

    async def waiter(name: str, model: str):
        async with sched.acquire(model):
            ran.append(name)

    t_hold = asyncio.create_task(holder())
    await asyncio.sleep(0.005)

    t_cancel = asyncio.create_task(waiter("B_cancel", "B"))
    await asyncio.sleep(0.04)  # becomes starving holder of drain gate
    t_survivor = asyncio.create_task(waiter("A_survivor", "A"))
    await asyncio.sleep(0.005)

    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel

    release.set()
    await asyncio.gather(t_hold, t_survivor)
    assert ran == ["A_survivor"]
    snap = sched.snapshot()
    assert snap["active_count"] == 0 and snap["queued_count"] == 0


# ── EmbeddingBatcher & EmbeddingCache ───────────────────────────────────────

@pytest.mark.asyncio
async def test_embedding_batcher_coalesces_concurrent_calls_and_isolates_cancellation():
    batcher = EmbeddingBatcher(window_ms=20.0, max_batch_size=32)
    backend_batches: list[list[str]] = []

    async def fake_embed(texts: list[str]) -> list[list[float]]:
        backend_batches.append(list(texts))
        await asyncio.sleep(0.005)
        return [[float(len(t))] for t in texts]

    c1 = asyncio.create_task(batcher.submit("nomic", ["hi", "abc"], fake_embed))
    c2 = asyncio.create_task(batcher.submit("nomic", ["hello"], fake_embed))
    c_cancel = asyncio.create_task(batcher.submit("nomic", ["dropme"], fake_embed))
    await asyncio.sleep(0.002)
    c_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await c_cancel

    r1, r2 = await asyncio.gather(c1, c2)
    assert r1 == [[2.0], [3.0]]
    assert r2 == [[5.0]]
    # Coalesced into a single backend call, excluding the cancelled item!
    assert backend_batches == [["hi", "abc", "hello"]]
    assert batcher.batches_dispatched == 1
    assert batcher.requests_coalesced == 2


@pytest.mark.asyncio
async def test_engine_embed_uses_cache_for_partial_and_full_hits():
    engine = InferenceEngine()
    calls: list[list[str]] = []

    fake_backend = MagicMock()
    async def _embed(texts, model):
        calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]
    fake_backend.embed = _embed
    engine.backends["ollama"] = fake_backend

    v1 = await engine.embed(["alpha", "beta"], model="ollama/nomic-embed-text")
    assert v1 == [[5.0, 1.0], [4.0, 1.0]]
    assert calls == [["alpha", "beta"]]

    # Partial hit: only "gamma" should reach the backend!
    v2 = await engine.embed(["alpha", "gamma"], model="ollama/nomic-embed-text")
    assert v2 == [[5.0, 1.0], [5.0, 1.0]]
    assert calls == [["alpha", "beta"], ["gamma"]]
    assert engine.embedding_cache.hits >= 1


# ── Parallel TTL Model Discovery & MLX Cooldown ─────────────────────────────

@pytest.mark.asyncio
async def test_engine_list_all_models_runs_in_parallel_and_caches_with_ttl():
    engine = InferenceEngine()
    call_counts = {"a": 0, "b": 0, "c": 0}

    def _make_slow_backend(name: str):
        b = MagicMock()
        async def _list():
            call_counts[name] += 1
            await asyncio.sleep(0.05)
            return [ModelInfo(id=f"{name}/m1", backend=name)]
        b.list_models = _list
        return b

    engine.backends = {"a": _make_slow_backend("a"), "b": _make_slow_backend("b"), "c": _make_slow_backend("c")}
    engine._model_cache_ttl_s = 10.0

    t0 = time.perf_counter()
    models = await engine.list_all_models()
    elapsed = time.perf_counter() - t0
    assert len(models) == 3
    # 3 x 50ms in parallel should be well under 130ms (serial would be >=150ms)
    assert elapsed < 0.13

    # 2nd call hits TTL cache (zero backend invocations)
    models2 = await engine.list_all_models()
    assert len(models2) == 3
    assert call_counts == {"a": 1, "b": 1, "c": 1}

    # Explicit invalidation refreshes cleanly
    engine.invalidate_model_cache()
    await engine.list_all_models()
    assert call_counts == {"a": 2, "b": 2, "c": 2}


@pytest.mark.asyncio
async def test_mlx_backend_probe_cooldown_short_circuits_when_unreachable():
    attempts = 0
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused")

    mlx = MLXBackend(base_url="http://mlx.down/v1", probe_cooldown_s=30.0)
    mlx._client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://mlx.down/v1")

    assert await mlx.list_models() == []
    assert await mlx.health_check() is False
    assert await mlx.list_models() == []
    # Only 1 actual TCP attempt; subsequent probes short-circuited during cooldown!
    assert attempts == 1
    await mlx.close()


# ── Deterministic Response Cache on /v1/chat/completions ────────────────────

@pytest.mark.asyncio
async def test_chat_completions_deterministic_cache_hit_and_no_cache_bypass():
    engine = MagicMock()
    engine.resolve_model = AsyncMock(return_value="ollama/qwen3:8b")
    engine.backend_name_for = MagicMock(return_value="ollama")
    engine.last_route_reason = None
    engine.last_queue_wait_ms = 0.0
    engine.response_cache = TTLLRUCache(max_entries=16, ttl_seconds=60.0)
    engine.chat = AsyncMock(return_value=GenerationResult(
        text="42",
        stats=GenerationStats(prompt_tokens=8, completion_tokens=2, eval_ms=50.0),
    ))
    app.state.engine = engine

    body = {"model": "ollama/qwen3:8b", "temperature": 0.0, "messages": [{"role": "user", "content": "6*7?"}]}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r1 = await client.post("/v1/chat/completions", json=body)
        assert r1.status_code == 200 and r1.headers.get("x-localforge-cache") == "MISS"

        r2 = await client.post("/v1/chat/completions", json=body)
        assert r2.status_code == 200 and r2.headers.get("x-localforge-cache") == "HIT"
        assert r2.json()["choices"][0]["message"]["content"] == "42"
        assert engine.chat.await_count == 1  # 2nd request served from cache!

        # Cache-Control: no-cache bypasses cache
        r3 = await client.post("/v1/chat/completions", json=body, headers={"Cache-Control": "no-cache"})
        assert r3.status_code == 200 and "x-localforge-cache" not in r3.headers
        assert engine.chat.await_count == 2


# ── Non-Blocking Batched SQLite Telemetry & Packed RAG BLOBs ────────────────

@pytest.mark.asyncio
async def test_request_log_batcher_flushes_multiple_rows_in_single_transaction():
    await db_logger.init_db()
    batcher = request_log._RequestLogBatcher(max_batch=10, flush_interval_s=0.05)
    for i in range(6):
        batcher.enqueue(dict(
            endpoint="/v1/chat/completions",
            model=f"ollama/m{i}",
            backend="ollama",
            latency_ms=12.5,
            prompt_tokens=10,
            completion_tokens=5,
            success=True,
            status_code=200,
            finish_reason="stop",
        ))
    await batcher.flush()
    rows = await db_logger.get_recent_logs(limit=20)
    assert len(rows) >= 6


@pytest.mark.asyncio
async def test_packed_float32_blob_vectors_and_cached_hardware_tier(tmp_path, monkeypatch):
    vec = [0.25, -0.5, 0.75, 1.0]
    blob = _pack_vector(vec)
    assert len(blob) == 16  # 4 x float32
    assert list(_unpack_vector(blob)) == pytest.approx(vec)

    # Cached static hardware tier + fast detect_hardware
    tier = get_hardware_tier()
    assert tier in ("8gb", "16gb", "24gb", "32gb+")
    hw = detect_hardware(include_disk=False)
    assert hw.tier == tier and hw.free_disk_gb == 0.0

    # End-to-end RAG search with packed BLOBs + in-memory vector cache
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path / "home"))
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "perf.md").write_text("Model affinity scheduling prevents GPU VRAM thrashing.\n", encoding="utf-8")

    eng = MagicMock()
    eng.resolve_model = AsyncMock(return_value="ollama/nomic-embed-text")
    eng.embed = AsyncMock(return_value=[[1.0, 0.0, 0.0, 0.0]])
    info = await index_path("perf", docs, engine=eng, use_embeddings=True)
    assert info["mode"] == "hybrid_fts5_vector"
    hits = await search_collection("perf", "VRAM thrashing", top_k=2, engine=eng)
    assert hits and hits[0]["file_path"] == "perf.md"
