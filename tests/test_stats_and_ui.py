"""Tests for Phase 3: /v1/stats/summary, /v1/stats/logs, /v1/system, and /ui static serving."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.api import request_log
from src.backends.ollama import OllamaBackend
from src.db import logger as db_logger
from src.db.logger import RequestLog
from src.main import app


@pytest.fixture
async def stats_db(tmp_path, monkeypatch):
    """Isolated SQLite DB for stats and request-log query tests."""
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'stats_test.db'}")
    test_session = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(db_logger, "engine", test_engine)
    monkeypatch.setattr(db_logger, "AsyncSessionLocal", test_session)
    await db_logger.init_db()
    yield test_session
    await test_engine.dispose()


@pytest.fixture
async def client(stats_db):
    mock_ollama = MagicMock()
    mock_ollama.list_running_models = AsyncMock(return_value=[
        {"name": "gemma4:12b", "size_gb": 8.0, "vram_gb": 8.0, "gpu_percent": 100.0, "expires_at": None}
    ])
    mock_engine = MagicMock()
    mock_engine.health_all = AsyncMock(return_value={"ollama": True, "gemma4": True, "huggingface": False})
    mock_engine.backends = {"ollama": mock_ollama}
    app.state.engine = mock_engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


async def _seed_logs(session_factory):
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows = [
        RequestLog(
            timestamp=now - timedelta(minutes=10),
            endpoint="/v1/chat/completions",
            model="gemma4:12b",
            backend="gemma4",
            stream=True,
            status_code=200,
            success=True,
            finish_reason="stop",
            prompt_tokens=20,
            completion_tokens=100,
            latency_ms=2000.0,
            ttft_ms=250.0,
            load_ms=100.0,
            prompt_eval_ms=150.0,
            eval_ms=1750.0,
            decode_tps=57.14,
        ),
        RequestLog(
            timestamp=now - timedelta(minutes=5),
            endpoint="/v1/inference",
            model="ollama/qwen2.5:7b",
            backend="ollama",
            stream=False,
            status_code=200,
            success=True,
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=40,
            latency_ms=1000.0,
            ttft_ms=None,
            load_ms=50.0,
            prompt_eval_ms=100.0,
            eval_ms=850.0,
            decode_tps=47.06,
        ),
        RequestLog(
            timestamp=now - timedelta(minutes=2),
            endpoint="/v1/chat/completions",
            model="gemma4:12b",
            backend="gemma4",
            stream=True,
            status_code=200,
            success=False,
            finish_reason="cancelled",
            error="client disconnected",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=500.0,
            ttft_ms=200.0,
        ),
        RequestLog(
            timestamp=now - timedelta(minutes=1),
            endpoint="/v1/chat/completions",
            model="ollama/missing",
            backend="ollama",
            stream=False,
            status_code=404,
            success=False,
            finish_reason="error",
            error="Model 'missing' not found",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=15.0,
        ),
        # Older row outside the 1-hour window
        RequestLog(
            timestamp=now - timedelta(hours=5),
            endpoint="/v1/inference",
            model="gemma4:26b",
            backend="gemma4",
            stream=False,
            status_code=200,
            success=True,
            finish_reason="stop",
            prompt_tokens=30,
            completion_tokens=60,
            latency_ms=6000.0,
            decode_tps=10.0,
        ),
    ]
    async with session_factory() as session:
        session.add_all(rows)
        await session.commit()


# ── /v1/stats/summary ───────────────────────────────────────────────────────

async def test_stats_summary_empty_db(client):
    r = await client.get("/v1/stats/summary")
    assert r.status_code == 200
    d = r.json()
    assert d["total_requests"] == 0
    assert d["success_rate"] == 0.0
    assert d["by_model"] == []


async def test_stats_summary_aggregations_and_window(client, stats_db):
    await _seed_logs(stats_db)

    # 1-hour window excludes the 5-hour-old row
    r1 = await client.get("/v1/stats/summary?hours=1")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["total_requests"] == 4
    assert d1["success_count"] == 2
    assert d1["cancelled_count"] == 1
    assert d1["error_count"] == 1
    assert d1["success_rate"] == 0.5
    assert d1["total_prompt_tokens"] == 30
    assert d1["total_completion_tokens"] == 140
    assert d1["p50_ttft_ms"] == 250.0
    assert len(d1["recent_series"]) == 2
    assert {m["model"] for m in d1["by_model"]} == {"gemma4:12b", "ollama/qwen2.5:7b", "ollama/missing"}

    # hours=0 (all time) includes the 5-hour-old row
    r_all = await client.get("/v1/stats/summary?hours=0")
    assert r_all.status_code == 200
    assert r_all.json()["total_requests"] == 5


# ── /v1/stats/logs ──────────────────────────────────────────────────────────

async def test_stats_logs_filtering_and_pagination(client, stats_db):
    await _seed_logs(stats_db)

    # Pagination
    r_page = await client.get("/v1/stats/logs?limit=2&offset=1")
    assert r_page.status_code == 200
    d_page = r_page.json()
    assert d_page["total"] == 5
    assert len(d_page["logs"]) == 2

    # Filter by model
    r_model = await client.get("/v1/stats/logs?model=gemma4:12b")
    assert r_model.json()["total"] == 2

    # Filter by status
    assert (await client.get("/v1/stats/logs?status=success")).json()["total"] == 3
    assert (await client.get("/v1/stats/logs?status=cancelled")).json()["total"] == 1
    assert (await client.get("/v1/stats/logs?status=error")).json()["total"] == 1

    # Filter by endpoint
    assert (await client.get("/v1/stats/logs?endpoint=/v1/inference")).json()["total"] == 2


# ── /v1/system & Ollama /api/ps ─────────────────────────────────────────────

async def test_system_status_returns_host_and_loaded_models(client):
    r = await client.get("/v1/system")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert d["host"]["total_ram_gb"] > 0
    assert d["backends"]["ollama"] is True
    assert d["loaded_models"] == [
        {"name": "gemma4:12b", "size_gb": 8.0, "vram_gb": 8.0, "gpu_percent": 100.0, "expires_at": None}
    ]


async def test_ollama_list_running_models_parses_vram_ratio():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/ps"
        return httpx.Response(200, json={
            "models": [
                {"name": "gemma4:12b", "size": 8 * 1024**3, "size_vram": 6 * 1024**3, "expires_at": "2026-12-08T00:00:00Z"}
            ]
        })

    b = OllamaBackend(base_url="http://ollama.test")
    b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    running = await b.list_running_models()
    assert running == [
        {"name": "gemma4:12b", "size_gb": 8.0, "vram_gb": 6.0, "gpu_percent": 75.0, "expires_at": "2026-12-08T00:00:00Z"}
    ]


# ── /ui serving & middleware exclusion ──────────────────────────────────────

async def test_ui_and_static_assets_are_served_and_not_logged(client):
    with patch.object(request_log, "log_request", new_callable=AsyncMock) as log_mock:
        r_html = await client.get("/ui")
        assert r_html.status_code == 200
        assert "text/html" in r_html.headers["content-type"]
        assert "localforge" in r_html.text
        assert "/ui/static/app.js" in r_html.text

        r_slash = await client.get("/ui/")
        assert r_slash.status_code == 200

        r_css = await client.get("/ui/static/styles.css")
        assert r_css.status_code == 200
        assert "text/css" in r_css.headers["content-type"]

        r_js = await client.get("/ui/static/app.js")
        assert r_js.status_code == 200
        assert "javascript" in r_js.headers["content-type"]

        await client.get("/v1/stats/summary")
        await client.get("/v1/system")
        log_mock.assert_not_awaited()
