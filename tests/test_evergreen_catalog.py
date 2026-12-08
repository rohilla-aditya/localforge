"""Tests for the Evergreen Local Model Stack: hardware profiler, versioned catalog, upgrades, role aliases, init/upgrade CLI."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from src import cli
from src.backends.ollama import OllamaBackend
from src.catalog import registry
from src.engine.engine import InferenceEngine
from src.hardware import HardwareProfile, classify_tier
from src.main import app
from src.models.schemas import ModelInfo


def _hw(ram_gb: float = 24.0, free_disk_gb: float = 100.0) -> HardwareProfile:
    return HardwareProfile(
        platform="Darwin",
        arch="arm64",
        chip="Apple M4 Pro",
        total_ram_gb=ram_gb,
        available_ram_gb=ram_gb * 0.6,
        used_ram_percent=40.0,
        free_disk_gb=free_disk_gb,
        gpu_vendor="apple",
        gpu_name="Apple M4 Pro (Metal)",
        gpu_vram_gb=round(ram_gb * 0.75, 1),
        tier=classify_tier(ram_gb),
    )


@pytest.fixture(autouse=True)
def _isolated_localforge_home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path / ".localforge"))


# ── Hardware & Catalog Recommendations ──────────────────────────────────────

@pytest.mark.parametrize("ram, tier", [(8.0, "8gb"), (16.0, "16gb"), (24.0, "24gb"), (32.0, "32gb+"), (64.0, "32gb+")])
def test_hardware_tier_classification(ram, tier):
    assert classify_tier(ram) == tier


def test_catalog_detects_upgrade_and_enforces_disk_headroom():
    # User has older qwen2.5:7b installed on a 24 GB Mac -> qwen3:8b supersedes it
    rec = registry.recommend_for_hardware(_hw(24.0, free_disk_gb=50.0), {"ollama/qwen2.5:7b"})
    upgrades = rec["upgrades"]
    assert len(upgrades) == 1
    assert upgrades[0]["current_model"] == "ollama/qwen2.5:7b"
    assert upgrades[0]["suggested_model"] == "ollama/qwen3:8b"
    assert upgrades[0]["fits_disk"] is True

    # Low free disk (3.0 GB) marks fits_disk=False for 5.2 GB model
    rec_tight = registry.recommend_for_hardware(_hw(24.0, free_disk_gb=3.0), {"ollama/qwen2.5:7b"})
    assert rec_tight["upgrades"][0]["fits_disk"] is False

    # Already having qwen3:8b produces zero upgrades for it
    rec_up_to_date = registry.recommend_for_hardware(_hw(24.0, free_disk_gb=50.0), {"ollama/qwen3:8b"})
    assert rec_up_to_date["upgrades"] == []


def test_newer_cached_catalog_overrides_bundled(tmp_path):
    bundled = registry.load_bundled_catalog()
    newer = {
        **bundled,
        "catalog_version": "2099.01.0",
        "models": [
            *bundled["models"],
            {
                "id": "gemma5:12b",
                "ollama_name": "gemma5:12b",
                "family": "gemma",
                "roles": ["general", "reasoning"],
                "disk_gb": 8.0,
                "size_label": "~8.0 GB",
                "min_ram_gb": 12,
                "quality_rank": 96,
                "released": "2099-01",
                "supports_thinking": True,
                "supports_tools": True,
                "supersedes": ["gemma4:12b"],
                "description": "Future Gemma 5 12B.",
            },
        ],
    }
    home = registry.localforge_home()
    home.mkdir(parents=True, exist_ok=True)
    (home / "catalog.json").write_text(json.dumps(newer))

    loaded = registry.load_catalog()
    assert loaded["catalog_version"] == "2099.01.0"
    rec = registry.recommend_for_hardware(_hw(24.0), {"gemma4:12b"}, catalog=loaded)
    assert any(u["current_model"] == "gemma4:12b" and u["suggested_model"] == "gemma5:12b" for u in rec["upgrades"])


# ── Role Aliases ────────────────────────────────────────────────────────────

async def test_engine_resolves_role_aliases_and_user_pins(monkeypatch):
    monkeypatch.setattr("src.engine.engine.detect_hardware", lambda: _hw(24.0))
    engine = InferenceEngine()
    engine.list_all_models = AsyncMock(return_value=[
        ModelInfo(id="gemma4:12b", backend="gemma4"),
        ModelInfo(id="ollama/qwen3:8b", backend="ollama"),
    ])

    assert await engine.resolve_model("general") == "gemma4:12b"
    assert await engine.resolve_model("code") == "ollama/qwen3:8b"

    # Explicit user pin overrides dynamic selection
    registry.set_alias("code", "ollama/deepseek-r1:8b")
    assert await engine.resolve_model("code") == "ollama/deepseek-r1:8b"


# ── Ollama delete & API endpoints ───────────────────────────────────────────

async def test_ollama_delete_model_and_api_routes(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"status": "success"})

    b = OllamaBackend(base_url="http://ollama.test")
    b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    await b.delete_model("qwen2.5:7b")
    assert seen == [("DELETE", "/api/delete", {"name": "qwen2.5:7b"})]

    # API routes: aliases GET/PUT, DELETE /v1/models/{id}, catalog refresh
    mock_ollama = MagicMock()
    mock_ollama.delete_model = AsyncMock()
    mock_engine = MagicMock()
    mock_engine.backends = {"ollama": mock_ollama}
    mock_engine.list_all_models = AsyncMock(return_value=[ModelInfo(id="ollama/qwen2.5:7b", backend="ollama")])
    app.state.engine = mock_engine
    monkeypatch.setattr("src.api.models_mgmt.detect_hardware", lambda: _hw(24.0))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # GET /v1/models/recommended includes upgrades & aliases
        rec = (await client.get("/v1/models/recommended")).json()
        assert rec["upgrades"][0]["suggested_model"] == "ollama/qwen3:8b"
        assert "code" in rec["aliases"]

        # PUT /v1/models/aliases persists pin
        r_put = await client.put("/v1/models/aliases", json={"aliases": {"code": "ollama/qwen3:8b"}})
        assert r_put.status_code == 200
        assert r_put.json()["pinned"] == {"code": "ollama/qwen3:8b"}
        assert r_put.json()["effective"]["code"] == "ollama/qwen3:8b"

        # Invalid alias rejected with 400
        r_bad = await client.put("/v1/models/aliases", json={"aliases": {"invalid_role": "x"}})
        assert r_bad.status_code == 400

        # DELETE /v1/models/{id}
        r_del = await client.delete("/v1/models/ollama/qwen2.5:7b")
        assert r_del.status_code == 200
        assert r_del.json() == {"deleted": True, "model": "ollama/qwen2.5:7b"}
        mock_ollama.delete_model.assert_awaited_once_with("qwen2.5:7b")


# ── Consent-First CLI: init & upgrade ───────────────────────────────────────

async def test_init_respects_user_decline_and_downloads_nothing(monkeypatch):
    pulled = []

    async def fake_pull(self, model: str, insecure: bool = False):
        pulled.append(model)
        yield {"status": "success", "percent": 100.0}

    monkeypatch.setattr(cli, "ensure_optimal_ollama", AsyncMock(return_value={"action": "already_running"}))
    monkeypatch.setattr(cli, "detect_hardware", lambda: _hw(24.0, free_disk_gb=80.0))
    monkeypatch.setattr(OllamaBackend, "health_check", AsyncMock(return_value=True))
    monkeypatch.setattr(OllamaBackend, "list_models", AsyncMock(return_value=[]))
    monkeypatch.setattr(OllamaBackend, "pull_model_stream", fake_pull)

    # Decline -> zero downloads!
    res = await cli.run_init_flow(base_url="http://ollama.test", confirm_fn=lambda msg, default=False: False)
    assert res["status"] == "declined"
    assert pulled == []

    # Approve -> pulls starter stack and sets aliases
    res_ok = await cli.run_init_flow(base_url="http://ollama.test", confirm_fn=lambda msg, default=False: True)
    assert res_ok["status"] == "ok"
    assert set(pulled) == {"gemma4:12b", "qwen3:8b"}
    assert registry.load_aliases()["general"] == "gemma4:12b"
    assert registry.load_aliases()["code"] == "ollama/qwen3:8b"


async def test_init_blocks_when_disk_space_is_insufficient(monkeypatch):
    monkeypatch.setattr(cli, "ensure_optimal_ollama", AsyncMock(return_value={"action": "already_running"}))
    monkeypatch.setattr(cli, "detect_hardware", lambda: _hw(24.0, free_disk_gb=4.0))
    monkeypatch.setattr(OllamaBackend, "health_check", AsyncMock(return_value=True))
    monkeypatch.setattr(OllamaBackend, "list_models", AsyncMock(return_value=[]))

    res = await cli.run_init_flow(base_url="http://ollama.test", yes=True)
    assert res["status"] == "insufficient_disk"
    assert res["pulled"] == []


async def test_upgrade_flow_requires_consent_updates_aliases_and_optionally_deletes(monkeypatch):
    pulled = []
    deleted = []

    async def fake_pull(self, model: str, insecure: bool = False):
        pulled.append(model)
        yield {"status": "success", "percent": 100.0}

    async def fake_delete(self, model: str):
        deleted.append(model)

    monkeypatch.setattr(cli, "detect_hardware", lambda: _hw(24.0, free_disk_gb=80.0))
    monkeypatch.setattr(
        OllamaBackend,
        "list_models",
        AsyncMock(return_value=[ModelInfo(id="ollama/qwen2.5:7b", backend="ollama")]),
    )
    monkeypatch.setattr(OllamaBackend, "pull_model_stream", fake_pull)
    monkeypatch.setattr(OllamaBackend, "delete_model", fake_delete)

    # Check-only mode downloads nothing
    r_check = await cli.run_upgrade_flow(base_url="http://ollama.test", check_only=True)
    assert len(r_check["upgrades"]) == 1
    assert pulled == []

    # Approve download, decline deletion
    answers = iter([True, False])
    r_upg = await cli.run_upgrade_flow(
        base_url="http://ollama.test",
        confirm_fn=lambda msg, default=False: next(answers),
    )
    assert pulled == ["qwen3:8b"]
    assert deleted == []
    assert r_upg["upgraded"] == [{"from": "ollama/qwen2.5:7b", "to": "ollama/qwen3:8b"}]
    assert registry.load_aliases()["code"] == "ollama/qwen3:8b"
