"""POST /v1/chat/completions: OpenAI wire format, up-front errors, logging, backend chat plumbing."""

from __future__ import annotations

import asyncio
import json

import httpx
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
    flatten_messages,
)
from src.backends.gemma4 import INDIC_SYSTEM_PROMPT, Gemma4Backend
from src.backends.ollama import OllamaBackend
from src.engine.engine import InferenceEngine
from src.models.schemas import ModelInfo

STATS = GenerationStats(prompt_tokens=12, completion_tokens=30, finish_reason="stop", eval_ms=1000.0)


class ChatBackend(Backend):
    """Fake backend with a native chat API. Behaves like Ollama: an empty 'accepted' chunk first."""

    def __init__(self, fail: Exception | None = None, fail_midstream: Exception | None = None,
                 stats: GenerationStats = STATS, hang: bool = False, tool_calls: list[dict] | None = None,
                 embeddings: list[list[float]] | None = None):
        self.fail, self.fail_midstream, self.stats, self.hang = fail, fail_midstream, stats, hang
        self.tool_calls = tool_calls
        self.embeddings = embeddings
        self.calls: list[dict] = []
        self.embed_calls: list[dict] = []
        self.stream_closed = False

    async def chat_completion(
        self, messages, model, temperature=0.7, max_tokens=4096, think=None,
        stop=None, response_format=None, tools=None,
    ):
        self.calls.append(dict(
            messages=messages, model=model, temperature=temperature, max_tokens=max_tokens,
            think=think, stop=stop, response_format=response_format, tools=tools,
        ))
        if self.fail:
            raise self.fail
        if self.tool_calls:
            stats = GenerationStats(prompt_tokens=12, completion_tokens=15, finish_reason="tool_calls", eval_ms=500.0)
            return GenerationResult(text="", tool_calls=self.tool_calls, stats=stats)
        return GenerationResult(text="Paris.", thinking="Capital of France.", stats=self.stats)

    async def chat_completion_stream(
        self, messages, model, temperature=0.7, max_tokens=4096, think=None,
        stop=None, response_format=None, tools=None,
    ):
        self.calls.append(dict(
            messages=messages, model=model, think=think,
            stop=stop, response_format=response_format, tools=tools,
        ))
        try:
            if self.fail:
                raise self.fail
            yield StreamChunk()  # accepted
            if self.tool_calls:
                yield StreamChunk(tool_calls=self.tool_calls)
                stats = GenerationStats(prompt_tokens=12, completion_tokens=15, finish_reason="tool_calls", eval_ms=500.0)
                yield StreamChunk(stats=stats)
                return
            yield StreamChunk(thinking="Capital of France.")
            if self.hang:
                await asyncio.sleep(30)
            yield StreamChunk(text="Par")
            if self.fail_midstream:
                raise self.fail_midstream
            yield StreamChunk(text="is.")
            yield StreamChunk(stats=self.stats)
        finally:
            self.stream_closed = True

    async def generate(self, *a, **k):
        raise AssertionError("chat should not fall back to generate")

    def stream(self, *a, **k):
        raise AssertionError("chat should not fall back to stream")

    async def embed(self, texts, model):
        self.embed_calls.append({"texts": texts, "model": model})
        if self.fail:
            raise self.fail
        if self.embeddings is not None:
            return self.embeddings
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def list_models(self):
        return [ModelInfo(id="ollama/gemma4:12b", backend="ollama")]

    async def health_check(self):
        return True


def install(backend: Backend, name: str = "gemma4") -> None:
    engine = InferenceEngine()
    engine.backends[name] = backend
    app.state.engine = engine


@pytest.fixture
def log_mock():
    with patch.object(request_log, "log_request", new_callable=AsyncMock) as m:
        yield m


@pytest.fixture
async def client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def sse(body: str) -> list:
    return [l[6:] if l == "data: [DONE]" else json.loads(l[6:]) for l in body.splitlines() if l.startswith("data: ")]


ASK = {"model": "gemma4:12b", "messages": [{"role": "user", "content": "Capital of France?"}]}


# ── Responses ───────────────────────────────────────────────────────────────

async def test_non_stream_matches_openai_shape(client, log_mock):
    backend = ChatBackend()
    install(backend)
    r = await client.post("/v1/chat/completions", json=ASK)

    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion" and data["id"].startswith("chatcmpl-")
    assert data["model"] == "gemma4:12b" and isinstance(data["created"], int)
    assert data["choices"] == [{
        "index": 0,
        "message": {"role": "assistant", "content": "Paris.", "reasoning_content": "Capital of France."},
        "finish_reason": "stop",
    }]
    assert data["usage"] == {"prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42}
    assert data["timings"]["decode_tps"] == 30.0

    kw = log_mock.call_args.kwargs
    assert kw["endpoint"] == "/v1/chat/completions" and kw["backend"] == "gemma4"
    assert kw["success"] is True and kw["completion_tokens"] == 30 and kw["stream"] is False


async def test_request_fields_are_translated(client, log_mock):
    backend = ChatBackend()
    install(backend)
    await client.post("/v1/chat/completions", json={
        "model": "gemma4:12b",
        "messages": [
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Capital "}, {"type": "text", "text": "of France?"}]},
            {"role": "assistant", "content": "Paris."},
            {"role": "user", "content": "And Spain?"},
        ],
        "temperature": 0.2,
        "max_tokens": 100,
        "max_completion_tokens": 200,
        "reasoning_effort": "none",
        "user": "ignored", "seed": 1, "top_p": 0.9,  # unknown/unused fields are accepted
    })
    call = backend.calls[0]
    assert call["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And Spain?"},
    ]
    assert (call["temperature"], call["max_tokens"], call["think"]) == (0.2, 200, False)


@pytest.mark.parametrize("extra, think", [({}, None), ({"reasoning_effort": "high"}, True),
                                          ({"think": False, "reasoning_effort": "high"}, False)])
async def test_think_mapping(client, log_mock, extra, think):
    backend = ChatBackend()
    install(backend)
    await client.post("/v1/chat/completions", json={**ASK, **extra})
    assert backend.calls[0]["think"] is think


async def test_length_finish_reason(client, log_mock):
    install(ChatBackend(stats=GenerationStats(completion_tokens=5, finish_reason="length")))
    r = await client.post("/v1/chat/completions", json=ASK)
    assert r.json()["choices"][0]["finish_reason"] == "length"


async def test_stream_matches_openai_chunks(client, log_mock):
    install(ChatBackend())
    r = await client.post("/v1/chat/completions", json={**ASK, "stream": True, "stream_options": {"include_usage": True}})

    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse(r.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    assert {c["id"] for c in chunks} == {chunks[0]["id"]}
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert deltas[0] == {"role": "assistant", "content": ""}
    assert deltas[1] == {"reasoning_content": "Capital of France."}
    assert "".join(d.get("content", "") for d in deltas) == "Paris."
    assert chunks[-2]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["total_tokens"] == 42

    kw = log_mock.call_args.kwargs
    assert kw["stream"] is True and kw["success"] is True and kw["ttft_ms"] is not None


async def test_stream_without_include_usage_has_no_usage_chunk(client, log_mock):
    install(ChatBackend())
    r = await client.post("/v1/chat/completions", json={**ASK, "stream": True})
    assert all(c["choices"] for c in sse(r.text)[:-1])


# ── Errors are real HTTP statuses, decided before the stream starts ─────────

@pytest.mark.parametrize("stream", [False, True])
async def test_missing_model_is_404_even_when_streaming(client, log_mock, stream):
    install(ChatBackend(fail=ModelNotFoundError("Model 'nope' is not available in Ollama")), "ollama")
    r = await client.post("/v1/chat/completions", json={**ASK, "model": "ollama/nope", "stream": stream})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found" and r.json()["error"]["param"] == "model"
    kw = log_mock.call_args.kwargs
    assert kw["status_code"] == 404 and kw["finish_reason"] == "error" and kw["backend"] == "ollama"


@pytest.mark.parametrize("stream", [False, True])
async def test_ollama_down_is_503(client, log_mock, stream):
    install(ChatBackend(fail=ConnectionError("Cannot reach Ollama")))
    r = await client.post("/v1/chat/completions", json={**ASK, "stream": stream})
    assert r.status_code == 503
    assert r.json()["error"] == {"message": "Cannot reach Ollama", "type": "server_error",
                                 "param": None, "code": "backend_unavailable"}


async def test_midstream_failure_is_reported_in_band(client, log_mock):
    install(ChatBackend(fail_midstream=RuntimeError("Ollama error: out of memory")))
    r = await client.post("/v1/chat/completions", json={**ASK, "stream": True})
    assert r.status_code == 200
    events = sse(r.text)
    assert events[-2] == {"error": {"message": "Ollama error: out of memory", "type": "server_error",
                                    "param": None, "code": None}}
    assert events[-1] == "[DONE]"
    kw = log_mock.call_args.kwargs
    assert kw["finish_reason"] == "error" and "out of memory" in kw["error"]


@pytest.mark.parametrize("body, param", [
    ({"messages": []}, "messages"),
    ({"model": "gemma4:12b"}, "messages"),
    ({**ASK, "temperature": 5}, "temperature"),
    ({"messages": [{"role": "robot", "content": "hi"}]}, "messages.0.role"),
])
async def test_invalid_requests_are_openai_400s(client, log_mock, body, param):
    install(ChatBackend())
    r = await client.post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and err["param"] == param and err["message"]
    assert log_mock.call_args.kwargs["error"] == err["message"]


@pytest.mark.parametrize("extra, param", [
    ({"n": 2}, "n"),
    ({"response_format": {"type": "xml"}}, "response_format"),
    ({"response_format": {"type": "json_schema", "json_schema": {"name": "bad"}}}, "response_format"),
    ({"tool_choice": "required"}, "tool_choice"),
    ({"tools": [{"type": "invalid"}]}, "tools.0"),
    ({"stop": ["a", "b", "c", "d", "e"]}, "stop"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "messages.0.content"),
])
async def test_unsupported_features_are_rejected_not_ignored(client, log_mock, extra, param):
    backend = ChatBackend()
    install(backend)
    r = await client.post("/v1/chat/completions", json={**ASK, **extra})
    assert r.status_code == 400 and r.json()["error"]["param"] == param
    assert backend.calls == []
    kw = log_mock.call_args.kwargs
    assert kw["model"] == "gemma4:12b" and kw["error"] == r.json()["error"]["message"]


# ── Phase 1: stop, JSON mode / json_schema, tool calling, /v1/embeddings ───

@pytest.mark.parametrize("stop_in, expected", [("END", ["END"]), (["\n", "STOP"], ["\n", "STOP"])])
async def test_stop_sequences_are_forwarded(client, log_mock, stop_in, expected):
    backend = ChatBackend()
    install(backend)
    r = await client.post("/v1/chat/completions", json={**ASK, "stop": stop_in})
    assert r.status_code == 200
    assert backend.calls[0]["stop"] == expected


async def test_response_format_json_object_and_json_schema(client, log_mock):
    backend = ChatBackend()
    install(backend)
    r1 = await client.post(
        "/v1/chat/completions",
        json={**ASK, "response_format": {"type": "json_object"}},
        headers={"X-Localforge-Repair": "false"},
    )
    assert r1.status_code == 200
    assert backend.calls[0]["response_format"] == "json"

    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    r2 = await client.post("/v1/chat/completions", json={
        **ASK,
        "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}},
    }, headers={"X-Localforge-Repair": "false"})
    assert r2.status_code == 200
    assert backend.calls[1]["response_format"] == schema


SAMPLE_TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}]
SAMPLE_CALLS = [{"id": "call_abc123", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}}]


async def test_tool_calling_non_stream_and_multi_turn(client, log_mock):
    backend = ChatBackend(tool_calls=SAMPLE_CALLS)
    install(backend)
    r = await client.post("/v1/chat/completions", json={**ASK, "tools": SAMPLE_TOOLS, "tool_choice": "auto"})
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == SAMPLE_CALLS
    assert backend.calls[0]["tools"] == SAMPLE_TOOLS

    # Second turn: assistant tool_calls + tool response, with tool_choice="none"
    backend2 = ChatBackend()
    install(backend2)
    r2 = await client.post("/v1/chat/completions", json={
        "model": "gemma4:12b",
        "tools": SAMPLE_TOOLS,
        "tool_choice": "none",
        "messages": [
            {"role": "user", "content": "Weather in Tokyo?"},
            {"role": "assistant", "content": None, "tool_calls": SAMPLE_CALLS},
            {"role": "tool", "tool_call_id": "call_abc123", "name": "get_weather", "content": '{"temp_c": 22}'},
        ],
    })
    assert r2.status_code == 200
    assert backend2.calls[0]["tools"] is None
    assert backend2.calls[0]["messages"][1]["tool_calls"] == SAMPLE_CALLS
    assert backend2.calls[0]["messages"][2] == {
        "role": "tool", "content": '{"temp_c": 22}', "tool_call_id": "call_abc123", "name": "get_weather",
    }


async def test_tool_calling_streaming(client, log_mock):
    backend = ChatBackend(tool_calls=SAMPLE_CALLS)
    install(backend)
    r = await client.post("/v1/chat/completions", json={**ASK, "tools": SAMPLE_TOOLS, "stream": True})
    assert r.status_code == 200
    events = sse(r.text)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    tool_deltas = [c["choices"][0]["delta"]["tool_calls"] for c in chunks if "tool_calls" in c["choices"][0]["delta"]]
    assert len(tool_deltas) == 1
    assert tool_deltas[0][0]["index"] == 0
    assert tool_deltas[0][0]["id"] == "call_abc123"
    assert tool_deltas[0][0]["function"] == {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


async def test_timeout_error_is_504(client, log_mock):
    install(ChatBackend(fail=TimeoutError("Ollama timed out")))
    r = await client.post("/v1/chat/completions", json=ASK)
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "backend_timeout"


async def test_tools_on_prompt_only_backend_returns_400(client, log_mock):
    class PromptOnly(Backend):
        async def generate(self, prompt, model, temperature=0.7, max_tokens=4096, system=None, think=None, **kw):
            return GenerationResult(text="ok", stats=STATS)
        async def stream(self, *a, **k):
            yield StreamChunk(stats=STATS)
        async def embed(self, texts, model):
            return []
        async def list_models(self):
            return []
        async def health_check(self):
            return True

    install(PromptOnly(), "huggingface")
    r = await client.post("/v1/chat/completions", json={
        "model": "hf/gpt2",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": SAMPLE_TOOLS,
    })
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "unsupported"


async def test_openai_embeddings_ollama_and_hf_routing(client, log_mock):
    ollama_backend = ChatBackend(embeddings=[[1.0, 2.0]])
    hf_backend = ChatBackend(embeddings=[[0.5, 0.6], [0.7, 0.8]])
    engine = InferenceEngine()
    engine.backends["ollama"] = ollama_backend
    engine.backends["huggingface"] = hf_backend
    app.state.engine = engine

    # Explicit ollama/ model routes to Ollama
    r1 = await client.post("/v1/embeddings", json={"model": "ollama/nomic-embed-text", "input": "hello"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["object"] == "list" and d1["model"] == "ollama/nomic-embed-text"
    assert d1["data"] == [{"object": "embedding", "index": 0, "embedding": [1.0, 2.0]}]
    assert ollama_backend.embed_calls == [{"texts": ["hello"], "model": "nomic-embed-text"}]
    assert log_mock.call_args.kwargs["endpoint"] == "/v1/embeddings"
    assert log_mock.call_args.kwargs["backend"] == "ollama"

    # Bare sentence-transformers model routes to HuggingFace
    r2 = await client.post("/v1/embeddings", json={
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "input": ["a", "b"],
    })
    assert r2.status_code == 200
    d2 = r2.json()
    assert len(d2["data"]) == 2 and d2["data"][1]["index"] == 1
    assert hf_backend.embed_calls == [{"texts": ["a", "b"], "model": "sentence-transformers/all-MiniLM-L6-v2"}]
    assert log_mock.call_args.kwargs["model"] == "sentence-transformers/all-MiniLM-L6-v2"


@pytest.mark.parametrize("body, param", [
    ({"model": "ollama/nomic-embed-text", "input": "hi", "encoding_format": "base64"}, "encoding_format"),
    ({"model": "ollama/nomic-embed-text", "input": []}, "input"),
    ({"input": "hi"}, "model"),
])
async def test_openai_embeddings_validation_errors(client, log_mock, body, param):
    install(ChatBackend(), "ollama")
    r = await client.post("/v1/embeddings", json=body)
    assert r.status_code == 400
    assert r.json()["error"]["param"] == param


async def test_openai_embeddings_missing_model_is_404(client, log_mock):
    install(ChatBackend(fail=ModelNotFoundError("not pulled")), "ollama")
    r = await client.post("/v1/embeddings", json={"model": "ollama/missing", "input": "hi"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


async def test_ollama_chat_payload_translates_stop_format_and_tools():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
            },
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 5,
        })

    schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
    res = await ollama_with(handler).chat_completion(
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": SAMPLE_CALLS},
            {"role": "tool", "name": "get_weather", "content": "22C"},
        ],
        model="qwen2.5:7b",
        stop=["END"],
        response_format=schema,
        tools=SAMPLE_TOOLS,
    )
    assert seen["options"]["stop"] == ["END"]
    assert seen["format"] == schema
    assert seen["tools"] == SAMPLE_TOOLS
    # Assistant tool_call arguments were converted from JSON string to dict for Ollama
    assert seen["messages"][1]["tool_calls"] == [{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]
    assert seen["messages"][2] == {"role": "tool", "content": "22C", "tool_name": "get_weather"}
    # Returned tool_calls normalized to OpenAI wire format with stringified arguments and call_ id
    assert res.stats.finish_reason == "tool_calls"
    assert res.tool_calls[0]["id"].startswith("call_")
    assert res.tool_calls[0]["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}


async def test_other_routes_keep_fastapi_validation_errors(client, log_mock):
    install(ChatBackend())
    r = await client.post("/v1/inference", json={})
    assert r.status_code == 422 and "detail" in r.json()


async def test_disconnect_stops_generation_and_is_logged(log_mock):
    backend = ChatBackend(hang=True)
    install(backend)
    first_token_sent = asyncio.Event()
    requests = iter([{"type": "http.request", "body": json.dumps({**ASK, "stream": True}).encode(), "more_body": False}])

    async def receive():
        try:
            return next(requests)
        except StopIteration:
            await first_token_sent.wait()
            return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and b"reasoning_content" in message.get("body", b""):
            first_token_sent.set()

    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
        "root_path": "", "query_string": b"", "headers": [(b"content-type", b"application/json")],
        "client": ("test", 1), "server": ("test", 80), "state": {},
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)

    assert log_mock.call_args.kwargs["finish_reason"] == "cancelled"
    await asyncio.sleep(0)
    assert backend.stream_closed


async def test_models_list_is_openai_shaped_and_deduplicated(client):
    engine = InferenceEngine()
    engine.backends = {"ollama": ChatBackend(), "gemma4": ChatBackend()}
    app.state.engine = engine
    data = (await client.get("/v1/models")).json()
    assert data["object"] == "list"
    assert [m["id"] for m in data["data"]] == ["ollama/gemma4:12b"]
    assert data["data"][0]["object"] == "model" and data["models"] == data["data"]


# ── Backend chat plumbing ───────────────────────────────────────────────────

def test_flatten_messages():
    assert flatten_messages([{"role": "user", "content": "hi"}]) == (None, "hi")
    system, prompt = flatten_messages([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    ])
    assert system == "Be brief."
    assert prompt == "User: hi\n\nAssistant: hello\n\nUser: bye\n\nAssistant:"


async def test_backends_without_chat_api_fall_back_to_generate():
    class PromptOnly(ChatBackend):
        async def generate(self, prompt, model, temperature=0.7, max_tokens=4096, system=None, think=None):
            return GenerationResult(text=f"{system}|{prompt}", stats=STATS)

    r = await Backend.chat_completion(PromptOnly(), [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}], "m")
    assert r.text == "S|Q"


def ollama_with(handler, cls=OllamaBackend):
    b = cls(base_url="http://ollama.test")
    b._client = httpx.AsyncClient(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return b


@pytest.mark.parametrize("messages, expected_system", [
    ([{"role": "user", "content": "hi"}], INDIC_SYSTEM_PROMPT),
    ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}], "Be brief."),
])
async def test_gemma4_chat_adds_default_system_prompt_only_when_missing(messages, expected_system):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}, "done": True})

    await ollama_with(handler, Gemma4Backend).chat_completion(messages, "gemma4:12b", max_tokens=50, think=False)
    sent = seen["messages"]
    assert [m["content"] for m in sent if m["role"] == "system"] == [expected_system]
    assert sent[-1] == {"role": "user", "content": "hi"}
    assert seen["options"]["top_k"] == 64 and seen["options"]["num_predict"] == 50 and seen["think"] is False


async def test_ollama_stream_signals_acceptance_before_tokens():
    lines = [{"message": {"content": "Hi"}, "done": False}, {"message": {"content": ""}, "done": True, "eval_count": 1}]

    def handler(request):
        assert request.url.path == "/api/chat"
        return httpx.Response(200, content="\n".join(json.dumps(l) for l in lines))

    chunks = [c async for c in ollama_with(handler).chat_completion_stream([{"role": "user", "content": "hi"}], "qwen2.5:7b")]
    assert chunks[0] == StreamChunk()
    assert chunks[1].text == "Hi" and chunks[-1].stats.completion_tokens == 1
