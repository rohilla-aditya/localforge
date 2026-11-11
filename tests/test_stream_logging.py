from __future__ import annotations

import asyncio
import json

import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch

from src.main import app
from src.api import inference as inference_api


def make_engine(stream_fn) -> MagicMock:
    engine = MagicMock()
    engine.backend_name_for = MagicMock(return_value="gemma4")
    engine.stream = stream_fn
    app.state.engine = engine
    return engine


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.fixture
def log_mock():
    with patch.object(inference_api, "log_request", new_callable=AsyncMock) as m:
        yield m


def sse_events(body: str) -> list[str]:
    return [line[len("data: "):] for line in body.splitlines() if line.startswith("data: ")]


@pytest.mark.asyncio
async def test_stream_success_is_logged(client, log_mock):
    async def stream(**_):
        await asyncio.sleep(0.01)
        yield "Hello"
        yield ", world"

    make_engine(stream)
    response = await client.post("/v1/inference/stream", json={"prompt": "hi"})

    events = sse_events(response.text)
    assert [json.loads(e)["text"] for e in events[:-1]] == ["Hello", ", world"]
    assert events[-1] == "[DONE]"

    log_mock.assert_awaited_once()
    kw = log_mock.call_args.kwargs
    assert kw["stream"] is True
    assert kw["success"] is True
    assert kw["backend"] == "gemma4"
    assert kw["ttft_ms"] >= 10
    assert kw["latency_ms"] >= kw["ttft_ms"]


@pytest.mark.asyncio
async def test_stream_backend_error_is_logged(client, log_mock):
    async def stream(**_):
        raise ConnectionError("Ollama not reachable")
        yield  # pragma: no cover  (makes this an async generator)

    make_engine(stream)
    response = await client.post("/v1/inference/stream", json={"prompt": "hi"})

    events = sse_events(response.text)
    assert json.loads(events[0])["error"] == "Ollama not reachable"
    assert events[-1] == "[DONE]"

    kw = log_mock.call_args.kwargs
    assert kw["success"] is False
    assert kw["error"] == "Ollama not reachable"
    assert kw["ttft_ms"] is None


@pytest.mark.asyncio
async def test_stream_client_disconnect_is_logged(log_mock):
    async def stream(**_):
        yield "first"
        await asyncio.sleep(10)  # client leaves while we wait
        yield "never sent"

    make_engine(stream)
    from src.models.schemas import InferenceRequest
    resp = await inference_api.inference_stream(InferenceRequest(prompt="hi"), MagicMock(app=app))
    gen = resp.body_iterator
    assert "first" in await gen.__anext__()
    await gen.aclose()  # what Starlette does when the client disconnects

    kw = log_mock.call_args.kwargs
    assert kw["success"] is False
    assert kw["error"] == "client disconnected"
    assert kw["ttft_ms"] is not None


@pytest.mark.asyncio
async def test_init_db_migrates_old_schema(tmp_path, monkeypatch):
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine
    from src.db import logger as db

    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'old.db'}")
    async with test_engine.begin() as conn:
        # Table as it existed before stream/ttft_ms were added.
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
    assert {"stream", "ttft_ms"} <= cols
    await test_engine.dispose()


def test_ollama_base_url_from_env(monkeypatch):
    import importlib
    import src.backends.ollama as ollama_mod
    import src.backends.gemma4 as gemma4_mod

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434/")
    try:
        importlib.reload(ollama_mod)
        importlib.reload(gemma4_mod)
        assert ollama_mod.OllamaBackend().base_url == "http://ollama:11434"
        assert gemma4_mod.Gemma4Backend().base_url == "http://ollama:11434"
    finally:
        monkeypatch.delenv("OLLAMA_BASE_URL")
        importlib.reload(ollama_mod)
        importlib.reload(gemma4_mod)
