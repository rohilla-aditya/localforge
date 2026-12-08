"""Ollama response parsing, using lines captured from a real gemma4:26b stream."""

from __future__ import annotations

import importlib
import json

import httpx
import pytest

from src.backends.base import ModelNotFoundError
from src.backends.gemma4 import Gemma4Backend
from src.backends.ollama import OllamaBackend, _stats

# Captured from Ollama 0.20.4, /api/chat, gemma4:26b, default thinking.
CHAT_LINES = [
    {"model": "gemma4:26b", "message": {"role": "assistant", "content": "", "thinking": "*"}, "done": False},
    {"model": "gemma4:26b", "message": {"role": "assistant", "content": "", "thinking": "   Input"}, "done": False},
    {"model": "gemma4:26b", "message": {"role": "assistant", "content": "Hi"}, "done": False},
    {"model": "gemma4:26b", "message": {"role": "assistant", "content": " there"}, "done": False},
    {"model": "gemma4:26b", "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
     "total_duration": 141451858833, "load_duration": 12130594000, "prompt_eval_count": 21,
     "prompt_eval_duration": 12139730625, "eval_count": 738, "eval_duration": 116218444119},
]


def backend_with(handler, cls=OllamaBackend):
    b = cls(base_url="http://ollama.test")
    b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return b


def test_stats_from_real_final_message():
    s = _stats(CHAT_LINES[-1])
    assert (s.prompt_tokens, s.completion_tokens, s.finish_reason) == (21, 738, "stop")
    assert s.load_ms == 12130.59
    assert s.eval_ms == 116218.44
    assert s.decode_tps == 6.35


@pytest.mark.asyncio
async def test_gemma4_stream_separates_thinking_and_passes_think():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(path=request.url.path, body=json.loads(request.content))
        return httpx.Response(200, content="\n".join(json.dumps(l) for l in CHAT_LINES))

    b = backend_with(handler, Gemma4Backend)
    chunks = [c async for c in b.stream("Say hi", model="gemma4:26b", think=False)]

    assert seen["path"] == "/api/chat"
    assert seen["body"]["think"] is False and seen["body"]["stream"] is True
    assert seen["body"]["options"]["top_k"] == 64  # Gemma 4 defaults still applied
    assert "".join(c.thinking for c in chunks) == "*   Input"
    assert "".join(c.text for c in chunks) == "Hi there"
    assert chunks[-1].stats.completion_tokens == 738


@pytest.mark.asyncio
async def test_think_omitted_when_none():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"response": "ok", "done": True, "eval_count": 1})

    await backend_with(handler).generate("hi", model="qwen2.5:7b")
    assert "think" not in seen["body"]


@pytest.mark.asyncio
async def test_generate_returns_thinking_and_real_counts():
    def handler(request):
        return httpx.Response(200, json={**CHAT_LINES[-1], "message": {"content": "Hi!", "thinking": "Greet."}})

    r = await backend_with(handler, Gemma4Backend).generate("Say hi")
    assert (r.text, r.thinking) == ("Hi!", "Greet.")
    assert r.stats.prompt_tokens == 21  # real token count, not a word count of the prompt


@pytest.mark.asyncio
async def test_missing_model_raises_model_not_found():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'ollama/qwen2.5:7b' not found"})

    b = backend_with(handler)
    with pytest.raises(ModelNotFoundError, match="not found"):
        await b.generate("hi", model="ollama/qwen2.5:7b")
    with pytest.raises(ModelNotFoundError):
        [c async for c in b.stream("hi", model="ollama/qwen2.5:7b")]


@pytest.mark.asyncio
async def test_in_band_stream_error_is_raised():
    def handler(request):
        return httpx.Response(200, content=json.dumps(CHAT_LINES[2]) + "\n" + json.dumps({"error": "out of memory"}))

    with pytest.raises(RuntimeError, match="out of memory"):
        [c async for c in backend_with(handler, Gemma4Backend).stream("hi")]


def test_ollama_base_url_from_env(monkeypatch):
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


@pytest.mark.asyncio
async def test_embed_uses_batch_api_and_maps_missing_model():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    vecs = await backend_with(handler).embed(["a", "b"], model="nomic-embed-text")
    assert seen == {"path": "/api/embed", "body": {"model": "nomic-embed-text", "input": ["a", "b"]}}
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]

    def missing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'nope' not found"})

    with pytest.raises(ModelNotFoundError):
        await backend_with(missing_handler).embed(["a"], model="nope")


@pytest.mark.asyncio
async def test_embed_falls_back_to_legacy_endpoint():
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/embed":
            return httpx.Response(404, text="404 page not found")
        return httpx.Response(200, json={"embedding": [1.0, 2.0]})

    vecs = await backend_with(handler).embed(["hello"], model="nomic-embed-text")
    assert paths == ["/api/embed", "/api/embeddings"]
    assert vecs == [[1.0, 2.0]]


@pytest.mark.asyncio
async def test_timeout_raises_timeout_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(TimeoutError, match="timed out"):
        await backend_with(handler).generate("hi", model="qwen2.5:7b")


def test_stats_handles_null_token_counts():
    s = _stats({"prompt_eval_count": None, "eval_count": None, "done_reason": "stop"})
    assert (s.prompt_tokens, s.completion_tokens) == (0, 0)


@pytest.mark.asyncio
async def test_pull_model_raises_on_in_band_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps({"error": "pull model manifest: file does not exist"}) + "\n")

    with pytest.raises(RuntimeError, match="file does not exist"):
        await backend_with(handler).pull_model("nonexistent:latest")
