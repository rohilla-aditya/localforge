"""Unit & integration tests for Pillar 2: Self-Healing JSON/Tool Repair & Verified Test-Time Compute."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from src.backends.base import GenerationResult, GenerationStats
from src.engine.repair import (
    extract_json_text,
    validate_json_schema,
    validate_structured_text,
    validate_tool_calls,
)
from src.engine.verified import verify_code_blocks_syntax
from src.main import app


# ── Pure-Python JSON Schema & Extraction ────────────────────────────────────

def test_extract_json_text_handles_markdown_fences_and_preamble():
    fenced = 'Sure! Here is the JSON:\n```json\n{"name": "localforge", "stars": 10}\n```'
    assert json.loads(extract_json_text(fenced)) == {"name": "localforge", "stars": 10}

    prose = 'Answer: {"ok": true, "items": [1, 2]} Hope this helps!'
    assert json.loads(extract_json_text(prose)) == {"ok": True, "items": [1, 2]}


def test_validate_json_schema_checks_types_required_enum_and_bounds():
    schema = {
        "type": "object",
        "required": ["language", "score"],
        "additionalProperties": False,
        "properties": {
            "language": {"type": "string", "enum": ["python", "rust"]},
            "score": {"type": "integer", "minimum": 1, "maximum": 10},
        },
    }
    assert validate_json_schema({"language": "python", "score": 9}, schema) == []

    errs = validate_json_schema({"language": "go", "score": 15, "extra": 1}, schema)
    assert any("enum" in e for e in errs)
    assert any("maximum" in e for e in errs)
    assert any("unexpected property" in e for e in errs)


def test_validate_structured_text_and_tool_calls():
    norm, errs = validate_structured_text('```json\n{"a": 1}\n```', "json")
    assert errs == [] and norm == '{"a": 1}'

    _, errs2 = validate_structured_text("[1, 2, 3]", "json")
    assert errs2 and "JSON object" in errs2[0]

    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "required": ["city"],
                "properties": {"city": {"type": "string"}},
            },
        },
    }]
    ok_calls = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"SF"}'}}]
    assert validate_tool_calls(ok_calls, tools) == []

    bad_calls = [{"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]
    tc_errs = validate_tool_calls(bad_calls, tools)
    assert tc_errs and "city" in tc_errs[0]


def test_verify_code_blocks_syntax_python_and_json():
    good = "```python\ndef add(a, b):\n    return a + b\n```\n```json\n{\"ok\": true}\n```"
    checked, errs = verify_code_blocks_syntax(good)
    assert checked == 2 and errs == []

    bad = "```python\ndef broken(:\n    pass\n```"
    checked2, errs2 = verify_code_blocks_syntax(bad)
    assert checked2 == 1 and len(errs2) == 1 and "Python block #1" in errs2[0]


# ── End-to-End API Integration Tests ────────────────────────────────────────

@pytest.mark.asyncio
async def test_chat_completions_self_heals_invalid_json_schema():
    engine = MagicMock()
    engine.resolve_model = AsyncMock(return_value="ollama/qwen3:8b")
    engine.backend_name_for = MagicMock(return_value="ollama")
    engine.last_route_reason = None

    # Pass 1 misses required "score", Pass 2 returns valid schema JSON
    engine.chat = AsyncMock(side_effect=[
        GenerationResult(text='{"language": "python"}', stats=GenerationStats(prompt_tokens=10, completion_tokens=5)),
        GenerationResult(text='{"language": "python", "score": 9}', stats=GenerationStats(prompt_tokens=20, completion_tokens=8)),
    ])
    app.state.engine = engine

    schema = {
        "type": "object",
        "required": ["language", "score"],
        "properties": {"language": {"type": "string"}, "score": {"type": "integer"}},
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "ollama/qwen3:8b",
                "messages": [{"role": "user", "content": "Rate Python"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "rating", "schema": schema}},
            },
        )
    assert resp.status_code == 200
    assert resp.headers.get("x-localforge-verification") == "json-repaired"
    data = resp.json()
    assert json.loads(data["choices"][0]["message"]["content"]) == {"language": "python", "score": 9}
    assert data["usage"]["completion_tokens"] == 13  # merged pass 1 + repair pass 2


@pytest.mark.asyncio
async def test_chat_completions_code_verified_fixes_syntax_error():
    engine = MagicMock()
    engine.resolve_model = AsyncMock(return_value="ollama/qwen3:8b")
    engine.backend_name_for = MagicMock(return_value="ollama")
    engine.last_route_reason = None

    engine.chat = AsyncMock(side_effect=[
        GenerationResult(
            text="```python\ndef fib(n)\n    return n\n```",
            stats=GenerationStats(prompt_tokens=15, completion_tokens=10),
        ),
        GenerationResult(
            text="```python\ndef fib(n):\n    return n\n```",
            stats=GenerationStats(prompt_tokens=30, completion_tokens=12),
        ),
    ])
    app.state.engine = engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "code-verified",
                "messages": [{"role": "user", "content": "Write fib(n) in Python"}],
            },
        )
    assert resp.status_code == 200
    assert resp.headers.get("x-localforge-verification") == "syntax-repaired"
    assert "def fib(n):" in resp.json()["choices"][0]["message"]["content"]


@pytest.mark.asyncio
async def test_chat_completions_verified_mode_streaming():
    engine = MagicMock()
    engine.resolve_model = AsyncMock(return_value="gemma4:12b")
    engine.backend_name_for = MagicMock(return_value="gemma4")
    engine.last_route_reason = None

    engine.chat = AsyncMock(side_effect=[
        GenerationResult(text="Draft answer", stats=GenerationStats(prompt_tokens=10, completion_tokens=4)),
        GenerationResult(text="Refined verified answer", stats=GenerationStats(prompt_tokens=20, completion_tokens=6)),
    ])
    app.state.engine = engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "verified",
                "stream": True,
                "messages": [{"role": "user", "content": "Explain KV cache"}],
            },
        )
    assert resp.status_code == 200
    assert resp.headers.get("x-localforge-verification") == "self-verified"
    assert "Refined verified answer" in resp.text
    assert "data: [DONE]" in resp.text
