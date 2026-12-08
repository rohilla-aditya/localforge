from __future__ import annotations

import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock

from src.main import app
from src.models.schemas import InferenceResponse, UsageInfo


def make_response(text: str) -> InferenceResponse:
    return InferenceResponse(
        text=f"  {text}  ",
        model="gemma4:e4b",
        usage=UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        latency_ms=50.0,
        backend="gemma4",
    )


@pytest.fixture
def mock_engine():
    engine = MagicMock()
    engine.infer = AsyncMock(return_value=make_response("It adds two numbers."))
    app.state.engine = engine
    return engine


@pytest.fixture
async def client(mock_engine):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["explain", "review", "complete"])
async def test_code_assist_tasks(client, mock_engine, task):
    response = await client.post(
        "/v1/apps/code",
        json={"code": "def add(a, b): return a + b", "task": task, "model": "gemma4:e4b"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["result"] == "It adds two numbers."  # whitespace stripped
    assert data["task"] == task
    assert data["model"] == "gemma4:e4b"
    assert data["latency_ms"] >= 0

    kwargs = mock_engine.infer.call_args.kwargs
    assert kwargs["model"] == "gemma4:e4b"
    assert "def add(a, b)" in kwargs["prompt"]


@pytest.mark.asyncio
async def test_code_assist_rejects_unknown_task(client):
    response = await client.post("/v1/apps/code", json={"code": "x = 1", "task": "delete"})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_code_assist_rejects_empty_code(client):
    response = await client.post("/v1/apps/code", json={"code": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_code_assist_backend_unavailable(client, mock_engine):
    mock_engine.infer.side_effect = ConnectionError("Ollama not reachable")
    response = await client.post("/v1/apps/code", json={"code": "x = 1"})
    assert response.status_code == 503


@pytest.mark.asyncio
async def test_apps_embeddings_preserves_ollama_prefix(client, mock_engine):
    mock_engine.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    r1 = await client.post("/v1/apps/embeddings", json={"model": "ollama/nomic-embed-text", "input": "hello"})
    assert r1.status_code == 200
    assert r1.json()["dimensions"] == 3
    assert mock_engine.embed.call_args.kwargs == {"texts": ["hello"], "model": "ollama/nomic-embed-text"}

    r2 = await client.post("/v1/apps/embeddings", json={"model": "sentence-transformers/all-MiniLM-L6-v2", "input": ["a"]})
    assert r2.status_code == 200
    assert mock_engine.embed.call_args.kwargs == {
        "texts": ["a"],
        "model": "hf/sentence-transformers/all-MiniLM-L6-v2",
    }
