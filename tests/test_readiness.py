"""/livez, /readyz, keep_alive, startup preload, and the DEFAULT_MODEL / LOG_LEVEL env vars."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from httpx import AsyncClient, ASGITransport

from src.main import app
from src.backends.gemma4 import Gemma4Backend
from src.backends.ollama import LOAD_OPTIONS, OllamaBackend, parse_keep_alive
from src.engine.engine import InferenceEngine
from src.models.schemas import DEFAULT_MODEL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ps_entry(name: str, size: int, size_vram: int) -> dict:
    # Shape captured from Ollama 0.20.4 /api/ps.
    return {"name": name, "model": name, "size": size, "size_vram": size_vram,
            "expires_at": "2026-12-06T21:00:27.259639-08:00", "context_length": 4096}


class FakeOllama:
    """An Ollama server: /api/tags, /api/ps, and /api/generate used as a loader."""

    def __init__(self, pulled=(), loaded=(), down=False, gpu=True):
        self.pulled, self.loaded, self.down, self.gpu = set(pulled), set(loaded), down, gpu
        self.requests: list[tuple[str, dict | None]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.url.path, body))
        if self.down:
            raise httpx.ConnectError("connection refused")
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in sorted(self.pulled)]})
        if request.url.path == "/api/ps":
            size = 4_487_999_488
            return httpx.Response(200, json={"models": [
                ps_entry(n, size, size if self.gpu else 0) for n in sorted(self.loaded)]})
        if request.url.path == "/api/generate":
            if body["model"] not in self.pulled:
                return httpx.Response(404, json={"error": f"model '{body['model']}' not found"})
            self.loaded.add(body["model"])
            return httpx.Response(200, json={"model": body["model"], "response": "", "done": True, "done_reason": "load"})
        return httpx.Response(404)


def engine_with(ollama: FakeOllama, keep_alive=None) -> InferenceEngine:
    engine = InferenceEngine()
    for name in ("ollama", "gemma4"):
        backend = engine.backends[name]
        backend.keep_alive = keep_alive
        backend._client = httpx.AsyncClient(base_url=backend.base_url, transport=httpx.MockTransport(ollama))
    app.state.engine = engine
    return engine


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


# ── /livez ──────────────────────────────────────────────────────────────────

async def test_livez_never_touches_backends(client):
    ollama = FakeOllama(down=True)
    engine_with(ollama)
    r = await client.get("/livez")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert ollama.requests == []


# ── /readyz ─────────────────────────────────────────────────────────────────

async def test_ready_when_default_model_pulled(client):
    engine_with(FakeOllama(pulled={DEFAULT_MODEL}))
    r = await client.get("/readyz")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ready" and data["default_model"] == DEFAULT_MODEL
    assert data["checks"]["ollama"] == {"ok": True}
    [check] = data["checks"]["models"]
    assert check == {"model": DEFAULT_MODEL, "backend": "gemma4", "pulled": True, "loaded": False, "ok": True}


async def test_not_ready_when_default_model_missing(client):
    engine_with(FakeOllama(pulled={"qwen2.5:7b"}))
    r = await client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "not_ready"
    assert r.json()["checks"]["models"][0]["pulled"] is False


async def test_not_ready_when_ollama_down(client):
    engine_with(FakeOllama(down=True))
    r = await client.get("/readyz")
    assert r.status_code == 503
    ollama = r.json()["checks"]["ollama"]
    assert ollama["ok"] is False and "Cannot reach Ollama" in ollama["error"]


async def test_preloaded_models_must_be_in_memory(client):
    ollama = FakeOllama(pulled={DEFAULT_MODEL, "qwen2.5:7b"})
    engine = engine_with(ollama)
    engine.preload_status["ollama/qwen2.5:7b"] = "loading"

    r = await client.get("/readyz")
    assert r.status_code == 503
    qwen = r.json()["checks"]["models"][1]
    assert qwen == {"model": "ollama/qwen2.5:7b", "backend": "ollama", "pulled": True, "loaded": False,
                    "preload": "loading", "ok": False}

    ollama.loaded.add("qwen2.5:7b")
    engine.preload_status["ollama/qwen2.5:7b"] = "loaded"
    r = await client.get("/readyz")
    assert r.status_code == 200
    qwen = r.json()["checks"]["models"][1]
    assert qwen["loaded"] is True and qwen["gpu_percent"] == 100 and qwen["expires_at"]
    assert sum(path == "/api/tags" for path, _ in ollama.requests) == 2  # one per /readyz, not per model


async def test_gpu_percent_exposes_cpu_only_models(client):
    engine_with(FakeOllama(pulled={DEFAULT_MODEL}, loaded={DEFAULT_MODEL}, gpu=False))
    check = (await client.get("/readyz")).json()["checks"]["models"][0]
    assert check["loaded"] is True and check["gpu_percent"] == 0


async def test_untagged_names_match_latest(client):
    engine = engine_with(FakeOllama(pulled={DEFAULT_MODEL, "llama3.2:latest"}, loaded={"llama3.2:latest"}))
    engine.preload_status["ollama/llama3.2"] = "loaded"
    assert (await client.get("/readyz")).status_code == 200


async def test_huggingface_models_are_not_checked():
    engine = engine_with(FakeOllama(pulled={DEFAULT_MODEL}))
    ok, checks = await engine.check_models({DEFAULT_MODEL: False, "hf/gpt2": True})
    assert ok and checks[1] == {"model": "hf/gpt2", "backend": "huggingface", "ok": True, "checked": False}


# ── Preload ─────────────────────────────────────────────────────────────────

async def test_preload_loads_without_generating_and_sends_keep_alive():
    ollama = FakeOllama(pulled={"gemma4:12b", "qwen2.5:7b"})
    engine = engine_with(ollama, keep_alive="30m")
    await engine.preload(["gemma4:12b", "ollama/qwen2.5:7b", "ollama/nope", "hf/gpt2"])

    load = {"options": LOAD_OPTIONS, "keep_alive": "30m"}
    assert [b for p, b in ollama.requests if p == "/api/generate"] == [
        {"model": "gemma4:12b", **load},
        {"model": "qwen2.5:7b", **load},
        {"model": "nope", **load},
    ]
    assert engine.preload_status["gemma4:12b"] == "loaded"
    assert engine.preload_status["ollama/qwen2.5:7b"] == "loaded"
    assert engine.preload_status["ollama/nope"].startswith("failed: Model 'nope' is not available")
    assert engine.preload_status["hf/gpt2"].startswith("skipped")


async def test_startup_preloads_models_from_env(monkeypatch):
    monkeypatch.setenv("PRELOAD_MODELS", " gemma4:12b , ollama/qwen2.5:7b ,")
    with patch("src.main.init_db", new=AsyncMock()), \
         patch.object(InferenceEngine, "preload", new=AsyncMock()) as preload:
        async with app.router.lifespan_context(app):
            assert app.state.engine.preload_status == {"gemma4:12b": "pending", "ollama/qwen2.5:7b": "pending"}
            await asyncio.sleep(0)  # let the background preload task start
    preload.assert_awaited_once_with(["gemma4:12b", "ollama/qwen2.5:7b"])


# ── keep_alive ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, parsed", [
    (None, None), ("", None), ("  ", None), ("30m", "30m"), ("-1", -1), ("0", 0), ("300", 300), (" 2h ", "2h"),
])
def test_parse_keep_alive(raw, parsed):
    assert parse_keep_alive(raw) == parsed


@pytest.mark.parametrize("keep_alive", [None, -1])
@pytest.mark.parametrize("stream", [False, True])
async def test_keep_alive_sent_with_generation_requests(keep_alive, stream):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}, "done": True})

    b = Gemma4Backend(base_url="http://ollama.test", keep_alive=keep_alive)
    b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    messages = [{"role": "user", "content": "hi"}]
    if stream:
        [c async for c in b.chat_completion_stream(messages, "gemma4:12b")]
    else:
        await b.chat_completion(messages, "gemma4:12b")
    assert seen[0].get("keep_alive", "unset") == ("unset" if keep_alive is None else keep_alive)


async def test_requests_use_the_same_load_options_as_preload():
    """Different load options make Ollama reload the model (measured: 2.9 s vs 0.1 s)."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}, "response": "ok", "done": True})

    for cls in (OllamaBackend, Gemma4Backend):
        b = cls(base_url="http://ollama.test")
        b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
        await b.load("m")
        await b.generate("hi", "m")
        await b.chat_completion([{"role": "user", "content": "hi"}], "m")
    for body in seen:
        assert {k: body["options"][k] for k in LOAD_OPTIONS} == LOAD_OPTIONS


# ── Env vars read at import (checked in a fresh interpreter) ────────────────

def run_python(code: str, **env) -> str:
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                            env={**os.environ, **env}, check=True)
    return result.stdout.strip()


def test_default_model_from_env():
    code = "from src.models.schemas import DEFAULT_MODEL, InferenceRequest; print(DEFAULT_MODEL, InferenceRequest(prompt='x').model)"
    assert run_python(code, DEFAULT_MODEL="ollama/qwen2.5:7b") == "ollama/qwen2.5:7b ollama/qwen2.5:7b"
    assert run_python(code, DEFAULT_MODEL="") == "gemma4:26b gemma4:26b"


def test_log_level_and_keep_alive_from_env():
    code = ("import logging, src.main; from src.backends.ollama import OllamaBackend; "
            "print(logging.getLevelName(logging.getLogger().level), OllamaBackend().keep_alive)")
    assert run_python(code, LOG_LEVEL="debug", OLLAMA_KEEP_ALIVE="-1") == "DEBUG -1"
    assert run_python(code, LOG_LEVEL="nonsense", OLLAMA_KEEP_ALIVE="") == "INFO None"
