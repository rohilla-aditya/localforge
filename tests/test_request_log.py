"""End-to-end request logging: real engine + middleware, fake backend, log writes captured."""

from __future__ import annotations

import asyncio
import json

import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch

from src.main import app
from src.api import request_log
from src.backends.base import (
    Backend,
    GenerationResult,
    GenerationStats,
    ModelNotFoundError,
    StreamChunk,
)
from src.engine.engine import InferenceEngine

STATS = GenerationStats(
    prompt_tokens=21, completion_tokens=738, finish_reason="stop",
    load_ms=12130.59, prompt_eval_ms=12139.73, eval_ms=116218.44,
)


class FakeBackend(Backend):
    def __init__(self, fail: Exception | None = None, hang_after_first: bool = False):
        self.fail = fail
        self.hang_after_first = hang_after_first
        self.calls: list[dict] = []
        self.stream_closed = False

    async def generate(self, prompt, model, temperature=0.7, max_tokens=4096, system=None, think=None):
        self.calls.append({"model": model, "think": think})
        if self.fail:
            raise self.fail
        return GenerationResult(text="Hi there, friend!", thinking="User wants a greeting.", stats=STATS)

    async def stream(self, prompt, model, temperature=0.7, max_tokens=4096, system=None, think=None):
        self.calls.append({"model": model, "think": think})
        try:
            if self.fail:
                raise self.fail
            yield StreamChunk(thinking="Greeting.")
            if self.hang_after_first:
                await asyncio.sleep(30)
            yield StreamChunk(text="Hi")
            yield StreamChunk(text=" there")
            yield StreamChunk(stats=STATS)
        finally:
            self.stream_closed = True  # proves cancellation reaches the backend (Ollama stops generating)

    async def embed(self, texts, model):
        return [[0.0, 1.0] for _ in texts]

    async def list_models(self):
        return []

    async def health_check(self):
        return True


def install(backend: FakeBackend, name: str = "gemma4") -> InferenceEngine:
    engine = InferenceEngine()
    engine.backends[name] = backend
    app.state.engine = engine
    return engine


@pytest.fixture
def log_mock():
    with patch.object(request_log, "log_request", new_callable=AsyncMock) as m:
        yield m


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def sse(body: str) -> list:
    out = []
    for line in body.splitlines():
        if line.startswith("data: "):
            data = line[len("data: "):]
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


@pytest.mark.asyncio
async def test_stream_emits_thinking_text_and_usage_and_logs(client, log_mock):
    backend = FakeBackend()
    install(backend)
    r = await client.post("/v1/inference/stream", json={"prompt": "hi", "model": "gemma4:26b", "think": True})

    events = sse(r.text)
    assert events[0] == {"thinking": "Greeting."}
    assert [e["text"] for e in events if isinstance(e, dict) and "text" in e] == ["Hi", " there"]
    done = events[-2]
    assert done["done"] is True and done["finish_reason"] == "stop"
    assert done["usage"] == {"prompt_tokens": 21, "completion_tokens": 738, "total_tokens": 759}
    assert done["timings"]["decode_tps"] == 6.35
    assert events[-1] == "[DONE]"
    assert backend.calls == [{"model": "gemma4:26b", "think": True}]

    log_mock.assert_awaited_once()
    kw = log_mock.call_args.kwargs
    assert kw["endpoint"] == "/v1/inference/stream"
    assert kw["backend"] == "gemma4" and kw["model"] == "gemma4:26b"
    assert kw["stream"] is True and kw["success"] is True
    assert kw["finish_reason"] == "stop" and kw["status_code"] == 200
    assert (kw["prompt_tokens"], kw["completion_tokens"]) == (21, 738)
    assert kw["load_ms"] == 12130.59 and kw["decode_tps"] == 6.35
    assert kw["ttft_ms"] is not None and kw["ttft_ms"] <= kw["latency_ms"]


@pytest.mark.asyncio
async def test_non_stream_returns_thinking_and_real_usage(client, log_mock):
    install(FakeBackend())
    r = await client.post("/v1/inference", json={"prompt": "hi", "think": False})
    assert r.status_code == 200
    data = r.json()
    assert data["text"] == "Hi there, friend!"
    assert data["thinking"] == "User wants a greeting."
    assert data["usage"]["completion_tokens"] == 738
    assert data["timings"]["load_ms"] == 12130.59
    assert data["finish_reason"] == "stop"

    kw = log_mock.call_args.kwargs
    assert kw["stream"] is False and kw["success"] is True
    assert kw["completion_tokens"] == 738 and kw["ttft_ms"] is None


@pytest.mark.asyncio
async def test_stream_backend_error_is_logged(client, log_mock):
    install(FakeBackend(fail=ConnectionError("Cannot reach Ollama")))
    r = await client.post("/v1/inference/stream", json={"prompt": "hi"})
    events = sse(r.text)
    assert events[0] == {"error": "Cannot reach Ollama"}
    assert events[-1] == "[DONE]"

    kw = log_mock.call_args.kwargs
    assert kw["success"] is False and kw["finish_reason"] == "error"
    assert kw["error"] == "Cannot reach Ollama"


@pytest.mark.asyncio
async def test_missing_model_is_404_and_logged(client, log_mock):
    install(FakeBackend(fail=ModelNotFoundError("Model 'nope' is not available in Ollama")), "ollama")
    r = await client.post("/v1/inference", json={"prompt": "hi", "model": "ollama/nope"})
    assert r.status_code == 404
    kw = log_mock.call_args.kwargs
    assert kw["status_code"] == 404 and kw["finish_reason"] == "error"
    assert "not available" in kw["error"]
    assert kw["backend"] == "ollama"


@pytest.mark.asyncio
async def test_app_endpoints_are_logged(client, log_mock):
    install(FakeBackend())
    r = await client.post("/v1/apps/code", json={"code": "x = 1", "task": "explain"})
    assert r.status_code == 200
    kw = log_mock.call_args.kwargs
    assert kw["endpoint"] == "/v1/apps/code"
    assert kw["completion_tokens"] == 738 and kw["success"] is True


@pytest.mark.asyncio
async def test_summarizer_disables_thinking(client, log_mock):
    backend = FakeBackend()
    install(backend)
    r = await client.post("/v1/apps/summarize", json={"text": "long text " * 50})
    assert r.status_code == 200
    assert backend.calls[0]["think"] is False


@pytest.mark.asyncio
async def test_health_is_not_logged(client, log_mock):
    install(FakeBackend())
    await client.get("/health")
    await client.get("/v1/models")
    log_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_client_disconnect_is_logged_and_stops_backend(log_mock):
    """Drive the ASGI app directly so the client can vanish mid-stream."""
    backend = FakeBackend(hang_after_first=True)
    install(backend)
    first_chunk_sent = asyncio.Event()
    body = json.dumps({"prompt": "hi"}).encode()
    requests = iter([{"type": "http.request", "body": body, "more_body": False}])

    async def receive():
        try:
            return next(requests)
        except StopIteration:
            await first_chunk_sent.wait()
            return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            first_chunk_sent.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/inference/stream", "raw_path": b"/v1/inference/stream",
        "root_path": "", "query_string": b"", "headers": [(b"content-type", b"application/json")],
        "client": ("test", 1), "server": ("test", 80), "state": {},
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)

    kw = log_mock.call_args.kwargs
    assert kw["finish_reason"] == "cancelled" and kw["success"] is False
    assert kw["error"] == "client disconnected"
    assert kw["ttft_ms"] is not None
    await asyncio.sleep(0)  # let the cancelled backend generator finalize
    assert backend.stream_closed


@pytest.mark.parametrize("model, backend, bare", [
    ("ollama/qwen2.5:7b", "ollama", "qwen2.5:7b"),
    ("hf/sentence-transformers/all-MiniLM-L6-v2", "huggingface", "sentence-transformers/all-MiniLM-L6-v2"),
    ("huggingface/gpt2", "huggingface", "gpt2"),
    ("gemma4:26b", "gemma4", "gemma4:26b"),
    ("my-model", "gemma4", "my-model"),
])
def test_routing_prefix_is_stripped(model, backend, bare):
    engine = InferenceEngine()
    resolved, name = engine._resolve(model)
    assert engine._backend_name(resolved) == backend
    assert name == bare


@pytest.mark.asyncio
async def test_init_db_migrates_old_schema(tmp_path, monkeypatch):
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine
    from src.db import logger as db

    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'old.db'}")
    async with test_engine.begin() as conn:
        # Table as it existed in the first commit.
        await conn.execute(text(
            "CREATE TABLE requestlog (id INTEGER PRIMARY KEY, timestamp DATETIME, model VARCHAR, "
            "backend VARCHAR, prompt_tokens INTEGER, completion_tokens INTEGER, latency_ms FLOAT, "
            "success BOOLEAN, error VARCHAR)"
        ))
    monkeypatch.setattr(db, "engine", test_engine)

    await db.init_db()
    await db.init_db()  # idempotent

    async with test_engine.connect() as conn:
        cols = {row[1] for row in await conn.execute(text("PRAGMA table_info(requestlog)"))}
        indexes = {row[1] for row in await conn.execute(text("PRAGMA index_list(requestlog)"))}
    assert set(db._ADDED_COLUMNS) <= cols
    assert {"ix_requestlog_timestamp", "ix_requestlog_model"} <= indexes
    await test_engine.dispose()


@pytest.mark.asyncio
async def test_sqlite_wal_pragma_is_applied(tmp_path):
    from sqlalchemy import event, text
    from sqlalchemy.ext.asyncio import create_async_engine
    from src.db import logger as db

    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'wal.db'}")
    event.listen(test_engine.sync_engine, "connect", db._configure_sqlite)
    async with test_engine.connect() as conn:
        mode = (await conn.execute(text("PRAGMA journal_mode"))).scalar_one()
    assert str(mode).lower() == "wal"
    await test_engine.dispose()


@pytest.mark.asyncio
async def test_cors_options_preflight_is_not_logged(client, log_mock):
    install(FakeBackend())
    r = await client.options(
        "/v1/chat/completions",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert r.status_code == 200
    log_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_engine_shutdown_closes_all_backends():
    engine = InferenceEngine()
    engine.backends["ollama"].close = AsyncMock()
    engine.backends["gemma4"].close = AsyncMock()
    engine.backends["huggingface"].close = AsyncMock()

    await engine.shutdown()

    engine.backends["ollama"].close.assert_awaited_once()
    engine.backends["gemma4"].close.assert_awaited_once()
    engine.backends["huggingface"].close.assert_awaited_once()
