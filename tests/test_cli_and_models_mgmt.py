"""Tests for Milestones A & B: smart defaults, RAM alignment, model pull/unload/recommendations, and CLI."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src import cli
from src.api.models_mgmt import build_recommendations
from src.backends.gemma4 import Gemma4Backend, select_variant_for_ram
from src.backends.ollama import OllamaBackend
from src.db import logger as db_logger
from src.engine.engine import InferenceEngine
from src.main import app
from src.models.schemas import Gemma4Variant, ModelInfo


# ── RAM thresholds & smart model defaults ───────────────────────────────────

@pytest.mark.parametrize("ram_gb, expected", [
    (8.0, Gemma4Variant.E4B),
    (11.9, Gemma4Variant.E4B),
    (12.0, Gemma4Variant.B12),
    (16.0, Gemma4Variant.B12),
    (24.0, Gemma4Variant.B12),
    (31.9, Gemma4Variant.B12),
    (32.0, Gemma4Variant.B26),
    (64.0, Gemma4Variant.B26),
])
def test_select_variant_for_ram_thresholds(ram_gb, expected):
    assert select_variant_for_ram(ram_gb) is expected


async def test_resolve_model_priority_order(monkeypatch):
    engine = InferenceEngine()
    engine._gemma4.variant = Gemma4Variant.B12

    # 1. Explicit model passes through unchanged
    assert await engine.resolve_model("ollama/qwen2.5:7b") == "ollama/qwen2.5:7b"

    # 2. DEFAULT_MODEL env overrides auto-detection
    monkeypatch.setenv("DEFAULT_MODEL", "ollama/llama3.2:3b")
    assert await engine.resolve_model("auto") == "ollama/llama3.2:3b"
    monkeypatch.delenv("DEFAULT_MODEL")

    # 3. Auto prefers RAM-selected gemma4 variant when pulled
    engine.list_all_models = AsyncMock(return_value=[
        ModelInfo(id="ollama/qwen2.5:7b", backend="ollama"),
        ModelInfo(id="gemma4:12b", backend="gemma4"),
    ])
    assert await engine.resolve_model("auto") == "gemma4:12b"

    # 4. Auto falls back to any pulled gemma4 variant
    engine.list_all_models = AsyncMock(return_value=[
        ModelInfo(id="ollama/qwen2.5:7b", backend="ollama"),
        ModelInfo(id="gemma4:e4b", backend="gemma4"),
    ])
    assert await engine.resolve_model("auto") == "gemma4:e4b"

    # 5. Auto skips oversized gemma4:26b on a 12b-tier machine and picks fitting chat model
    engine.list_all_models = AsyncMock(return_value=[
        ModelInfo(id="gemma4:26b", backend="gemma4"),
        ModelInfo(id="ollama/nomic-embed-text", backend="ollama"),
        ModelInfo(id="ollama/qwen2.5:7b", backend="ollama"),
    ])
    assert await engine.resolve_model("auto") == "ollama/qwen2.5:7b"

    # 6. Auto falls back to RAM-selected Gemma 4 variant when nothing is pulled
    engine.list_all_models = AsyncMock(return_value=[])
    assert await engine.resolve_model("auto") == "gemma4:12b"


async def test_gemma4_and_ollama_model_listing_deduplicates_cleanly():
    tags_payload = {
        "models": [
            {"name": "gemma4:12b", "size": 8_000_000_000, "details": {"family": "gemma4"}},
            {"name": "qwen2.5:7b", "size": 4_700_000_000, "details": {"family": "qwen2"}},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=tags_payload)

    engine = InferenceEngine()
    for key in ("gemma4", "ollama"):
        b = engine.backends[key]
        b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))

    models = await engine.list_all_models()
    assert [(m.id, m.backend) for m in models] == [
        ("gemma4:12b", "gemma4"),
        ("ollama/qwen2.5:7b", "ollama"),
    ]


# ── Model lifecycle APIs & Ollama helpers ───────────────────────────────────

def test_build_recommendations_marks_ram_fit_and_starters():
    recs_16 = {m["id"]: m for m in build_recommendations(16.0, {"gemma4:12b"})}
    assert recs_16["gemma4:12b"]["fits_ram"] is True
    assert recs_16["gemma4:12b"]["pulled"] is True
    assert recs_16["gemma4:12b"]["recommended"] is True
    assert recs_16["ollama/qwen2.5:7b"]["recommended"] is True
    assert recs_16["gemma4:26b"]["fits_ram"] is False

    recs_8 = {m["id"]: m for m in build_recommendations(8.0, set())}
    assert recs_8["gemma4:e4b"]["recommended"] is True
    assert recs_8["ollama/llama3.2:3b"]["recommended"] is True
    assert recs_8["gemma4:12b"]["fits_ram"] is False


async def test_ollama_pull_stream_and_unload():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/api/pull":
            lines = [
                json.dumps({"status": "pulling manifest"}),
                json.dumps({"status": "downloading", "completed": 50, "total": 100}),
                json.dumps({"status": "success"}),
            ]
            return httpx.Response(200, content="\n".join(lines))
        return httpx.Response(200, json={"done": True})

    b = OllamaBackend(base_url="http://ollama.test")
    b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))

    events = [ev async for ev in b.pull_model_stream("qwen2.5:7b")]
    assert events[1]["percent"] == 50.0
    assert events[-1]["status"] == "success"

    await b.unload_model("qwen2.5:7b")
    assert seen[-1] == ("/api/generate", {"model": "qwen2.5:7b", "keep_alive": 0})


async def test_models_mgmt_endpoints():
    mock_ollama = MagicMock()

    async def fake_pull(model: str):
        yield {"status": "downloading", "completed": 10, "total": 20, "percent": 50.0, "digest": None}
        yield {"status": "success", "completed": 20, "total": 20, "percent": 100.0, "digest": None}

    mock_ollama.pull_model_stream = fake_pull
    mock_ollama.unload_model = AsyncMock()

    mock_engine = MagicMock()
    mock_engine.backends = {"ollama": mock_ollama}
    mock_engine.list_all_models = AsyncMock(return_value=[ModelInfo(id="gemma4:12b", backend="gemma4")])
    app.state.engine = mock_engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Recommended
        r_rec = await client.get("/v1/models/recommended")
        assert r_rec.status_code == 200
        d_rec = r_rec.json()
        assert d_rec["total_ram_gb"] > 0
        g12 = next(m for m in d_rec["models"] if m["id"] == "gemma4:12b")
        assert g12["pulled"] is True

        # Pull SSE
        r_pull = await client.post("/v1/models/pull", json={"model": "ollama/qwen2.5:7b"})
        assert r_pull.status_code == 200
        assert r_pull.headers["content-type"].startswith("text/event-stream")
        lines = [l[6:] for l in r_pull.text.splitlines() if l.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        assert json.loads(lines[-2]) == {"done": True, "model": "ollama/qwen2.5:7b"}

        # Unload
        r_unload = await client.post("/v1/models/unload", json={"model": "ollama/qwen2.5:7b"})
        assert r_unload.status_code == 200
        assert r_unload.json() == {"unloaded": True, "model": "ollama/qwen2.5:7b"}
        mock_ollama.unload_model.assert_awaited_once_with("qwen2.5:7b")

        # UI contains new Playground, Models, and Connect features
        r_ui = await client.get("/ui")
        assert "panel-playground" in r_ui.text
        assert "models-modal" in r_ui.text
        assert "connect-modal" in r_ui.text


# ── CLI doctor & stats ──────────────────────────────────────────────────────

async def test_doctor_detects_rosetta_and_cpu_only_offload(monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/local/bin/ollama")
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cli, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(cli, "_running_ollama_daemon", lambda: None)
    monkeypatch.setattr(cli, "_ollama_binary_arch", lambda path: "Mach-O 64-bit executable x86_64")

    monkeypatch.setattr(OllamaBackend, "health_check", AsyncMock(return_value=True))
    monkeypatch.setattr(
        OllamaBackend,
        "list_models",
        AsyncMock(return_value=[ModelInfo(id="ollama/gemma4:12b", backend="ollama")]),
    )
    monkeypatch.setattr(
        OllamaBackend,
        "list_running_models",
        AsyncMock(return_value=[{"name": "gemma4:12b", "size_gb": 8.0, "vram_gb": 0.0, "gpu_percent": 0.0}]),
    )

    report = await cli.run_doctor_checks(base_url="http://ollama.test")
    assert report["overall"] == "warn"
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["ollama_binary"]["status"] == "warn"
    assert "Rosetta" in by_name["ollama_binary"]["message"]
    assert by_name["models"]["status"] == "warn"  # 1 model -> prompts for 2nd Arena model
    assert by_name["gpu_offload"]["status"] == "warn"  # 0% VRAM


async def test_doctor_detects_rosetta_running_daemon_even_when_cli_is_universal(monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/local/bin/ollama")
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cli, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        cli, "_running_ollama_daemon", lambda: (23635, "/usr/local/Cellar/ollama/0.20.4/bin/ollama")
    )

    def fake_arch(path: str) -> str:
        if "Cellar" in path:
            return "Mach-O 64-bit executable x86_64"
        return "Mach-O universal binary with 2 architectures: [x86_64] [arm64]"

    monkeypatch.setattr(cli, "_ollama_binary_arch", fake_arch)
    monkeypatch.setattr(OllamaBackend, "health_check", AsyncMock(return_value=True))
    monkeypatch.setattr(
        OllamaBackend,
        "list_models",
        AsyncMock(return_value=[
            ModelInfo(id="ollama/gemma4:12b", backend="ollama"),
            ModelInfo(id="ollama/qwen2.5:7b", backend="ollama"),
        ]),
    )
    monkeypatch.setattr(OllamaBackend, "list_running_models", AsyncMock(return_value=[]))

    report = await cli.run_doctor_checks(base_url="http://ollama.test")
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["ollama_binary"]["status"] == "warn"
    assert "PID 23635" in by_name["ollama_binary"]["message"]
    assert "arch -arm64 /usr/local/bin/ollama serve" in by_name["ollama_binary"]["hint"]


def test_cli_stats_json_uses_isolated_db(tmp_path, monkeypatch, capsys):
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'cli_stats.db'}")
    test_session = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(db_logger, "engine", test_engine)
    monkeypatch.setattr(db_logger, "AsyncSessionLocal", test_session)

    rc = cli.main(["stats", "--hours", "24", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_requests"] == 0
    assert out["window_hours"] == 24


async def test_ensure_optimal_ollama_replaces_rosetta_daemon_with_native_arm64(monkeypatch):
    stopped = []
    spawned = []

    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cli, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(cli, "_find_best_ollama_binary", lambda: "/usr/local/bin/ollama")
    monkeypatch.setattr(
        cli, "_running_ollama_daemon", lambda: (23635, "/usr/local/Cellar/ollama/0.20.4/bin/ollama")
    )
    monkeypatch.setattr(
        cli,
        "_ollama_binary_arch",
        lambda path: "Mach-O 64-bit executable x86_64" if "Cellar" in path else "Mach-O universal [x86_64] [arm64]",
    )
    monkeypatch.setattr(cli, "_stop_ollama_daemon", lambda pid, exe: stopped.append((pid, exe)))
    monkeypatch.setattr(cli, "_spawn_ollama_daemon", lambda path, apple_silicon: spawned.append((path, apple_silicon)))
    monkeypatch.setattr(OllamaBackend, "health_check", AsyncMock(return_value=True))

    res = await cli.ensure_optimal_ollama(base_url="http://localhost:11434")
    assert res["action"] == "restarted_native"
    assert stopped == [(23635, "/usr/local/Cellar/ollama/0.20.4/bin/ollama")]
    assert spawned == [("/usr/local/bin/ollama", True)]


async def test_ensure_optimal_ollama_starts_when_down_and_skips_remote(monkeypatch):
    spawned = []
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cli, "_is_apple_silicon", lambda: True)
    monkeypatch.setattr(cli, "_find_best_ollama_binary", lambda: "/usr/local/bin/ollama")
    monkeypatch.setattr(cli, "_running_ollama_daemon", lambda: None)
    monkeypatch.setattr(cli, "_ollama_binary_arch", lambda path: "Mach-O 64-bit executable arm64")
    monkeypatch.setattr(cli, "_spawn_ollama_daemon", lambda path, apple_silicon: spawned.append((path, apple_silicon)))
    monkeypatch.setattr(OllamaBackend, "health_check", AsyncMock(side_effect=[False, True]))

    # Local stopped -> starts native arm64
    res = await cli.ensure_optimal_ollama(base_url="http://127.0.0.1:11434")
    assert res["action"] == "started"
    assert spawned == [("/usr/local/bin/ollama", True)]

    # Remote URL -> untouched
    res_remote = await cli.ensure_optimal_ollama(base_url="http://ollama:11434")
    assert res_remote["action"] == "skipped"
