from __future__ import annotations

import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch, MagicMock

from src.main import app
from src.models.schemas import InferenceResponse, UsageInfo


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def make_mock_response():
    return InferenceResponse(
        text="Hello, world!",
        model="ollama/llama3.2",
        usage=UsageInfo(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        latency_ms=123.4,
        backend="ollama",
    )


@pytest.mark.asyncio
async def test_inference_non_streaming(client):
    mock_engine = MagicMock()
    mock_engine.infer = AsyncMock(return_value=make_mock_response())
    app.state.engine = mock_engine

    response = await client.post(
        "/v1/inference",
        json={"model": "ollama/llama3.2", "prompt": "Say hello", "stream": False},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "Hello, world!"
    assert data["model"] == "ollama/llama3.2"
    assert "usage" in data
    assert "latency_ms" in data


@pytest.mark.asyncio
async def test_inference_missing_prompt(client):
    response = await client.post(
        "/v1/inference",
        json={"model": "ollama/llama3.2"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_inference_connection_error(client):
    mock_engine = MagicMock()
    mock_engine.infer = AsyncMock(side_effect=ConnectionError("Ollama not running"))
    app.state.engine = mock_engine

    response = await client.post(
        "/v1/inference",
        json={"model": "ollama/llama3.2", "prompt": "hello"},
    )
    assert response.status_code == 503
