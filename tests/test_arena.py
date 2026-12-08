"""End-to-end tests for the LLM-as-a-Judge Arena: blind scoring, SSE streaming, resilience, and leaderboard."""

from __future__ import annotations

import json
import re

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.backends.base import (
    Backend,
    GenerationResult,
    GenerationStats,
    ModelNotFoundError,
    StreamChunk,
    UnsupportedFeatureError,
)
from src.db import logger as db_logger
from src.engine.engine import InferenceEngine
from src.main import app


class FakeArenaBackend(Backend):
    """Programmable backend simulating multiple candidate models and a judge model."""

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        thinking: dict[str, str] | None = None,
        failures: dict[str, Exception] | None = None,
        stats_by_model: dict[str, GenerationStats] | None = None,
        judge_fn=None,
        reject_response_format: bool = False,
    ) -> None:
        self.responses = responses or {}
        self.thinking = thinking or {}
        self.failures = failures or {}
        self.stats_by_model = stats_by_model or {}
        self.judge_fn = judge_fn
        self.reject_response_format = reject_response_format
        self.stream_calls: list[dict] = []
        self.chat_calls: list[dict] = []

    async def chat_completion_stream(
        self, messages, model, temperature=0.7, max_tokens=4096, think=None,
        stop=None, response_format=None, tools=None,
    ):
        self.stream_calls.append(dict(model=model, messages=messages, think=think))
        if model in self.failures:
            raise self.failures[model]
        yield StreamChunk()  # accepted
        if model in self.thinking:
            yield StreamChunk(thinking=self.thinking[model])
        text = self.responses.get(model, f"Answer from {model}")
        mid = max(1, len(text) // 2)
        yield StreamChunk(text=text[:mid])
        if len(text) > mid:
            yield StreamChunk(text=text[mid:])
        stats = self.stats_by_model.get(
            model,
            GenerationStats(prompt_tokens=20, completion_tokens=40, finish_reason="stop", eval_ms=1000.0),
        )
        yield StreamChunk(stats=stats)

    async def chat_completion(
        self, messages, model, temperature=0.7, max_tokens=4096, think=None,
        stop=None, response_format=None, tools=None,
    ):
        self.chat_calls.append(dict(
            model=model, messages=messages, think=think, response_format=response_format
        ))
        if self.reject_response_format and response_format is not None:
            raise UnsupportedFeatureError("No JSON schema support")
        if model in self.failures:
            raise self.failures[model]
        if self.judge_fn is not None:
            text, judge_thinking = self.judge_fn(messages, response_format)
        else:
            text, judge_thinking = "{}", None
        return GenerationResult(
            text=text,
            thinking=judge_thinking,
            stats=GenerationStats(prompt_tokens=100, completion_tokens=80, finish_reason="stop", eval_ms=800.0),
        )

    async def generate(self, *a, **k):
        raise AssertionError("Arena should use chat_completion / chat_completion_stream")

    def stream(self, *a, **k):
        raise AssertionError("Arena should use chat_completion_stream")

    async def embed(self, texts, model):
        return []

    async def list_models(self):
        return []

    async def health_check(self):
        return True


def _extract_blind_answers(judge_messages: list[dict]) -> dict[str, str]:
    """Parse '### Candidate X\\n...' blocks from the judge prompt so fake judges score by content."""
    user_content = judge_messages[-1]["content"]
    blocks = re.findall(r"### Candidate ([A-Z])\n(.*?)(?=\n\n### Candidate |\n\n## Output Instructions|\Z)", user_content, re.S)
    return {label: body.strip() for label, body in blocks}


def _smart_judge(preferred_substring: str, fenced: bool = False):
    """Judge that scores whichever blind candidate contains preferred_substring higher."""
    def _fn(messages, response_format):
        answers = _extract_blind_answers(messages)
        evaluations = []
        winner = None
        best_score = -1.0
        for label, body in answers.items():
            is_best = preferred_substring in body
            score = 9.5 if is_best else 6.0
            scores = {
                "accuracy": 10 if is_best else 6,
                "completeness": 9 if is_best else 6,
                "clarity": 9.5 if is_best else 6,
                "instruction_following": 9.5 if is_best else 6,
            }
            if response_format and isinstance(response_format, dict):
                # Honor custom rubric keys if present in schema
                item_props = response_format["properties"]["evaluations"]["items"]["properties"]["scores"]["properties"]
                scores = {k: (10 if is_best else 6) for k in item_props}
            evaluations.append({
                "label": label,
                "scores": scores,
                "overall_score": 15.0 if (is_best and fenced) else score,  # tests clamping when fenced=True
                "feedback": f"{'Strong' if is_best else 'Basic'} answer.",
            })
            if score > best_score:
                best_score = score
                winner = label
        payload = json.dumps({
            "evaluations": evaluations,
            "winner": winner,
            "summary": f"Candidate {winner} was clearly more accurate and thorough.",
        })
        if fenced:
            payload = f"Here is my verdict:\n```json\n{payload}\n```"
        return payload, "Weighed accuracy and clarity."
    return _fn


@pytest.fixture
async def arena_db(tmp_path, monkeypatch):
    """Isolated SQLite database in tmp_path with real Arena tables."""
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'arena_test.db'}")
    test_session = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    monkeypatch.setattr(db_logger, "engine", test_engine)
    monkeypatch.setattr(db_logger, "AsyncSessionLocal", test_session)
    await db_logger.init_db()
    yield
    await test_engine.dispose()


@pytest.fixture
async def client(arena_db):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


def _install(backend: FakeArenaBackend) -> None:
    engine = InferenceEngine()
    engine.backends["gemma4"] = backend
    engine.backends["ollama"] = backend
    engine.backends["huggingface"] = backend
    app.state.engine = engine


def _parse_sse(body: str) -> list:
    out = []
    for line in body.splitlines():
        if line.startswith("data: "):
            raw = line[6:]
            out.append(raw if raw == "[DONE]" else json.loads(raw))
    return out


# ── Core Arena execution & blind judging ────────────────────────────────────

async def test_arena_run_blind_judging_and_persistence(client):
    backend = FakeArenaBackend(
        responses={
            "gemma4:12b": "KV-cache stores past key/value tensors so decoding avoids recomputation.",
            "qwen2.5:7b": "It is a kind of cache.",
        },
        thinking={"gemma4:12b": "Explain transformer attention caching."},
        stats_by_model={
            "gemma4:12b": GenerationStats(prompt_tokens=15, completion_tokens=50, finish_reason="stop", eval_ms=1000.0),
            "qwen2.5:7b": GenerationStats(prompt_tokens=15, completion_tokens=20, finish_reason="stop", eval_ms=400.0),
        },
        judge_fn=_smart_judge("key/value tensors"),
    )
    _install(backend)

    r = await client.post("/v1/arena/runs", json={
        "prompt": "Explain KV-cache in one sentence.",
        "candidates": ["ollama/qwen2.5:7b", "gemma4:12b"],
        "judge_model": "gemma4:26b",
        "expected_answer": "Caches key and value projections across decoding steps.",
        "seed": 42,
    })
    assert r.status_code == 200
    data = r.json()

    assert data["id"].startswith("arena-")
    assert data["status"] == "completed"
    assert data["winner_model"] == "gemma4:12b"
    assert data["judge_model"] == "gemma4:26b"
    assert data["judge_thinking"] == "Weighed accuracy and clarity."
    assert data["candidates"][0]["model"] == "gemma4:12b"
    assert data["candidates"][0]["rank"] == 1
    assert data["candidates"][0]["overall_score"] == 9.5
    assert data["candidates"][0]["thinking_text"] == "Explain transformer attention caching."
    assert data["candidates"][0]["timings"]["decode_tps"] == 50.0
    assert data["candidates"][0]["ttft_ms"] is not None
    assert data["candidates"][1]["model"] == "ollama/qwen2.5:7b"
    assert data["candidates"][1]["rank"] == 2

    # Blindness check: judge prompt must NOT leak candidate model names
    judge_user_prompt = backend.chat_calls[0]["messages"][-1]["content"]
    assert "gemma4:12b" not in judge_user_prompt
    assert "qwen2.5:7b" not in judge_user_prompt
    assert "Caches key and value projections" in judge_user_prompt  # expected_answer shown to judge

    # Candidate prompts must NOT receive expected_answer
    for call in backend.stream_calls:
        assert "Caches key and value projections" not in json.dumps(call["messages"])

    # Judge received structured JSON schema response_format
    assert backend.chat_calls[0]["response_format"]["type"] == "object"
    assert "evaluations" in backend.chat_calls[0]["response_format"]["properties"]

    # Persisted and retrievable via GET
    detail = await client.get(f"/v1/arena/runs/{data['id']}")
    assert detail.status_code == 200
    assert detail.json()["winner_model"] == "gemma4:12b"


async def test_arena_blind_unmapping_is_invariant_to_shuffle_order(client):
    backend = FakeArenaBackend(
        responses={"model-a": "DETAILED_WINNER_CONTENT", "model-b": "short"},
        judge_fn=_smart_judge("DETAILED_WINNER_CONTENT"),
    )
    _install(backend)

    labels_seen = set()
    for seed in range(1, 15):
        r = await client.post("/v1/arena/runs", json={
            "prompt": "Test shuffle",
            "candidates": ["ollama/model-a", "ollama/model-b"],
            "judge_model": "gemma4:26b",
            "seed": seed,
        })
        assert r.status_code == 200
        d = r.json()
        assert d["winner_model"] == "ollama/model-a"
        winner_entry = next(c for c in d["candidates"] if c["model"] == "ollama/model-a")
        labels_seen.add(winner_entry["blind_label"])
        if labels_seen == {"A", "B"}:
            break
    assert labels_seen == {"A", "B"}  # confirmed shuffled into both positions and still won


# ── SSE streaming ───────────────────────────────────────────────────────────

async def test_arena_run_stream_emits_lifecycle_events(client):
    backend = FakeArenaBackend(
        responses={"m1": "Great answer!", "m2": "Okay."},
        thinking={"m1": "Thinking..."},
        judge_fn=_smart_judge("Great answer!"),
    )
    _install(backend)

    r = await client.post("/v1/arena/runs/stream", json={
        "prompt": "Hi",
        "candidates": ["ollama/m1", "ollama/m2"],
        "judge_model": "gemma4:26b",
        "seed": 7,
    })
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.text)
    assert events[-1] == "[DONE]"

    kinds = [e["event"] for e in events[:-1]]
    assert kinds[0] == "run_start"
    assert kinds.count("candidate_start") == 2
    assert kinds.count("candidate_done") == 2
    assert "candidate_chunk" in kinds
    assert "judge_start" in kinds
    assert "judge_done" in kinds
    assert kinds[-1] == "run_complete"
    assert events[-2]["run"]["winner_model"] == "ollama/m1"


# ── Fallback parsing & failure resilience ───────────────────────────────────

async def test_arena_judge_retries_without_schema_and_parses_fenced_json(client):
    backend = FakeArenaBackend(
        responses={"m1": "BEST_ANSWER", "m2": "meh"},
        judge_fn=_smart_judge("BEST_ANSWER", fenced=True),
        reject_response_format=True,
    )
    _install(backend)

    r = await client.post("/v1/arena/runs", json={
        "prompt": "Compare",
        "candidates": ["ollama/m1", "ollama/m2"],
        "judge_model": "hf/local-judge",
        "seed": 1,
    })
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "completed"
    assert d["winner_model"] == "ollama/m1"
    # Score 15.0 in fake fenced response was clamped to 10.0
    assert d["candidates"][0]["overall_score"] == 10.0
    # Judge was called twice: first with schema (rejected), then without schema
    assert len(backend.chat_calls) == 2
    assert backend.chat_calls[0]["response_format"] is not None
    assert backend.chat_calls[1]["response_format"] is None


async def test_arena_partial_candidate_failure_still_judges_survivor(client):
    backend = FakeArenaBackend(
        responses={"m1": "Valid answer"},
        failures={"m2": ModelNotFoundError("Model 'm2' not pulled")},
        judge_fn=_smart_judge("Valid answer"),
    )
    _install(backend)

    r = await client.post("/v1/arena/runs", json={
        "prompt": "Hello",
        "candidates": ["ollama/m1", "ollama/m2"],
        "judge_model": "gemma4:26b",
    })
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "partial"
    assert d["winner_model"] == "ollama/m1"
    failed = next(c for c in d["candidates"] if c["model"] == "ollama/m2")
    assert "not pulled" in failed["error"]
    assert failed["rank"] is None


async def test_arena_all_candidates_failed_skips_judge(client):
    backend = FakeArenaBackend(
        failures={"m1": ConnectionError("down"), "m2": ConnectionError("down")},
    )
    _install(backend)

    r = await client.post("/v1/arena/runs", json={
        "prompt": "Hello",
        "candidates": ["ollama/m1", "ollama/m2"],
        "judge_model": "gemma4:26b",
    })
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "failed"
    assert d["winner_model"] is None
    assert "No candidate models succeeded" in d["judge_error"]
    assert backend.chat_calls == []


async def test_arena_judge_failure_preserves_candidate_outputs(client):
    backend = FakeArenaBackend(
        responses={"m1": "A1", "m2": "A2"},
        failures={"gemma4:26b": ConnectionError("Judge unreachable")},
    )
    _install(backend)

    r = await client.post("/v1/arena/runs", json={
        "prompt": "Hello",
        "candidates": ["ollama/m1", "ollama/m2"],
        "judge_model": "gemma4:26b",
    })
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "partial"
    assert "Judge unreachable" in d["judge_error"]
    assert {c["response_text"] for c in d["candidates"]} == {"A1", "A2"}


# ── Custom rubric, history CRUD, leaderboard, validation ───────────────────

async def test_custom_rubric_history_delete_and_leaderboard(client):
    backend = FakeArenaBackend(
        responses={"fast": "WINNER_TAG fast response", "slow": "slow response"},
        stats_by_model={
            "fast": GenerationStats(prompt_tokens=10, completion_tokens=60, finish_reason="stop", eval_ms=1000.0),
            "slow": GenerationStats(prompt_tokens=10, completion_tokens=20, finish_reason="stop", eval_ms=1000.0),
        },
        judge_fn=_smart_judge("WINNER_TAG"),
    )
    _install(backend)

    rubric = [
        {"name": "code_quality", "description": "Clean idiomatic Python"},
        {"name": "safety", "description": "No security bugs"},
    ]
    r1 = await client.post("/v1/arena/runs", json={
        "prompt": "Write a parser",
        "candidates": ["ollama/fast", "ollama/slow"],
        "judge_model": "gemma4:26b",
        "rubric": rubric,
    })
    assert r1.status_code == 200
    assert set(r1.json()["candidates"][0]["scores"].keys()) == {"code_quality", "safety"}

    # Second run with a different judge to verify judge_model filtering
    r2 = await client.post("/v1/arena/runs", json={
        "prompt": "Write a lexer",
        "candidates": ["ollama/fast", "ollama/slow"],
        "judge_model": "ollama/qwen2.5:14b",
        "rubric": rubric,
    })
    assert r2.status_code == 200

    # List runs
    runs = (await client.get("/v1/arena/runs")).json()
    assert len(runs) == 2
    assert runs[0]["id"] == r2.json()["id"]  # newest first

    # Leaderboard across all judges
    lb = (await client.get("/v1/arena/leaderboard")).json()
    assert lb["total_runs"] == 2
    assert lb["entries"][0]["model"] == "ollama/fast"
    assert lb["entries"][0]["wins"] == 2
    assert lb["entries"][0]["win_rate"] == 1.0
    assert lb["entries"][0]["avg_decode_tps"] == 60.0
    assert lb["entries"][0]["score_by_criterion"] == {"code_quality": 10.0, "safety": 10.0}

    # Leaderboard filtered by judge_model
    lb_filtered = (await client.get("/v1/arena/leaderboard", params={"judge_model": "gemma4:26b"})).json()
    assert lb_filtered["total_runs"] == 1
    assert lb_filtered["judge_model_filter"] == "gemma4:26b"

    # Delete run
    del_r = await client.delete(f"/v1/arena/runs/{r1.json()['id']}")
    assert del_r.status_code == 200 and del_r.json()["deleted"] is True
    assert (await client.get(f"/v1/arena/runs/{r1.json()['id']}")).status_code == 404
    assert (await client.delete("/v1/arena/runs/nonexistent")).status_code == 404

    # Default rubric endpoint
    rubric_resp = await client.get("/v1/arena/rubric")
    assert rubric_resp.status_code == 200
    assert len(rubric_resp.json()) == 4


@pytest.mark.parametrize("payload", [
    {"prompt": "hi", "candidates": ["gemma4:12b"]},  # < 2 candidates
    {"prompt": "hi", "candidates": ["gemma4:12b", "gemma4:12b"]},  # duplicate candidates
    {"prompt": "hi", "candidates": ["a", "b"], "rubric": []},  # empty rubric
    {
        "prompt": "hi",
        "candidates": ["a", "b"],
        "rubric": [{"name": "x", "description": "1"}, {"name": "x", "description": "2"}],
    },  # duplicate rubric names
])
async def test_arena_request_validation(client, payload):
    r = await client.post("/v1/arena/runs", json=payload)
    assert r.status_code == 422
