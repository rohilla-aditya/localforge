from __future__ import annotations

import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock

from src.main import app
from src.models.schemas import ModelInfo


@pytest.fixture
def mock_engine():
    # ASGITransport does not run the app lifespan, so install a mock engine directly.
    engine = MagicMock()
    engine.health_all = AsyncMock(return_value={"ollama": False, "huggingface": True})
    engine.list_all_models = AsyncMock(return_value=[])
    app.state.engine = engine
    return engine


@pytest.fixture
async def client(mock_engine):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_root(client):
    response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "localforge"


@pytest.mark.asyncio
async def test_health_endpoint(client):
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["backends"] == {"ollama": False, "huggingface": True}


@pytest.mark.asyncio
async def test_health_degraded_when_all_backends_down(client, mock_engine):
    mock_engine.health_all.return_value = {"ollama": False, "huggingface": False}
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"


@pytest.mark.asyncio
async def test_models_endpoint(client):
    response = await client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert isinstance(data["models"], list)
