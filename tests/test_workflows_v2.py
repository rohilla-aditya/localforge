"""Unit & integration tests for Pillar 3: Personal Evals, Zero-Infra Local Hybrid RAG & Git Review."""

from __future__ import annotations

import subprocess
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from src.backends.base import GenerationResult, GenerationStats
from src.cli import build_parser
from src.evals import evaluate_checks, get_suite, list_suites, load_eval_runs, save_suite
from src.knowledge import chunk_text_lines, delete_collection, index_path, list_collections, search_collection
from src.main import app
from src.review import collect_git_diff, review_diff


# ── Personal Eval Suites ────────────────────────────────────────────────────

def test_eval_checks_engine():
    ok, errs = evaluate_checks(
        "```python\ndef fib(n):\n    return n\n```",
        {"python_syntax": True, "contains": ["def fib"], "not_contains": ["TODO"]},
    )
    assert ok is True and errs == []

    ok2, errs2 = evaluate_checks(
        "```python\ndef broken(:\n    pass\n```",
        {"python_syntax": True},
    )
    assert ok2 is False and errs2

    ok3, errs3 = evaluate_checks(
        '{"runtime": "ollama", "local": true}',
        {
            "json_schema": {
                "type": "object",
                "required": ["runtime", "local"],
                "properties": {"runtime": {"type": "string"}, "local": {"type": "boolean"}},
            }
        },
    )
    assert ok3 is True and errs3 == []


@pytest.mark.asyncio
async def test_eval_suites_and_run_api(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path))

    engine = MagicMock()
    engine.resolve_model = AsyncMock(side_effect=lambda m: m)

    async def fake_chat(model, messages, **kwargs):
        if "good" in model:
            return GenerationResult(
                text='{"ok": true}',
                stats=GenerationStats(prompt_tokens=10, completion_tokens=5, eval_ms=100.0),
            )
        return GenerationResult(
            text="not json at all",
            stats=GenerationStats(prompt_tokens=10, completion_tokens=5, eval_ms=200.0),
        )

    engine.chat = fake_chat
    app.state.engine = engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_list = await client.get("/v1/evals/suites")
        assert r_list.status_code == 200
        assert any(s["name"] == "starter" for s in r_list.json()["suites"])

        r_create = await client.post("/v1/evals/suites", json={
            "name": "my-json-check",
            "description": "Checks JSON output",
            "cases": [{
                "id": "c1",
                "prompt": "Return {\"ok\": true}",
                "checks": {
                    "json_schema": {
                        "type": "object",
                        "required": ["ok"],
                        "properties": {"ok": {"type": "boolean"}},
                    }
                },
            }],
        })
        assert r_create.status_code == 200

        r_run = await client.post("/v1/evals/suites/my-json-check/run", json={
            "models": ["ollama/bad:7b", "ollama/good:8b"],
        })
        assert r_run.status_code == 200
        data = r_run.json()
        assert data["winner"] == "ollama/good:8b"
        assert "Promote ollama/good:8b" in data["recommendation"]

        r_runs = await client.get("/v1/evals/runs")
        assert r_runs.status_code == 200
        assert len(r_runs.json()["runs"]) == 1


# ── Zero-Infra Local Hybrid RAG (SQLite FTS5 + Embeddings) ──────────────────

def test_chunk_text_lines_tracks_line_numbers():
    text = "\n".join(f"line {i}: some content here" for i in range(1, 120))
    chunks = chunk_text_lines(text, max_chars=400, overlap_lines=2)
    assert len(chunks) > 2
    assert chunks[0][0] == 1
    assert chunks[0][1] < 120
    # Overlap means chunk 2 starts before chunk 1 ended
    assert chunks[1][0] <= chunks[0][1]


@pytest.mark.asyncio
async def test_knowledge_index_search_ask_and_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALFORGE_HOME", str(tmp_path / "home"))
    docs = tmp_path / "repo"
    docs.mkdir()
    (docs / "kv_cache.md").write_text(
        "# KV Cache\nKV cache stores attention keys and values so decode avoids recomputing past tokens.\n",
        encoding="utf-8",
    )
    (docs / "router.py").write_text(
        "def route_smart(prompt):\n    return 'code' if 'python' in prompt else 'fast'\n",
        encoding="utf-8",
    )

    engine = MagicMock()
    engine.resolve_model = AsyncMock(side_effect=lambda m, **kw: "ollama/qwen3:8b" if m != "embed" else "ollama/nomic-embed-text")
    engine.embed = AsyncMock(side_effect=lambda texts, model: [[1.0, 0.0] if "KV" in t else [0.0, 1.0] for t in texts])
    engine.chat = AsyncMock(return_value=GenerationResult(
        text="KV cache stores attention keys and values [kv_cache.md#L1-L2].",
        stats=GenerationStats(prompt_tokens=30, completion_tokens=12, eval_ms=250.0),
    ))
    app.state.engine = engine

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_idx = await client.post("/v1/knowledge/index", json={
            "collection": "my-repo",
            "path": str(docs),
            "use_embeddings": True,
        })
        assert r_idx.status_code == 200
        idx_data = r_idx.json()
        assert idx_data["files_indexed"] == 2
        assert idx_data["mode"] == "hybrid_fts5_vector"

        r_cols = await client.get("/v1/knowledge/collections")
        assert r_cols.status_code == 200
        assert r_cols.json()["collections"][0]["collection"] == "my-repo"

        r_search = await client.post("/v1/knowledge/search", json={
            "collection": "my-repo",
            "query": "How does KV cache work?",
            "top_k": 2,
        })
        assert r_search.status_code == 200
        hits = r_search.json()["hits"]
        assert hits[0]["file_path"] == "kv_cache.md"

        r_ask = await client.post("/v1/knowledge/ask", json={
            "collection": "my-repo",
            "question": "How does KV cache work?",
        })
        assert r_ask.status_code == 200
        assert "kv_cache.md#L1-L2" in r_ask.json()["citations"]

        r_del = await client.delete("/v1/knowledge/collections/my-repo")
        assert r_del.status_code == 200 and r_del.json()["deleted"] is True


# ── Offline Private Git Diff Reviewer ───────────────────────────────────────

@pytest.mark.asyncio
async def test_collect_git_diff_and_review(tmp_path):
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=repo, check=True)
    f = repo / "calc.py"
    f.write_text("def avg(nums):\n    return sum(nums) / len(nums)\n", encoding="utf-8")
    subprocess.run(["git", "add", "calc.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    f.write_text("def avg(nums=[]):\n    return sum(nums) / len(nums)\n", encoding="utf-8")
    diff_text, truncated = collect_git_diff(repo)
    assert truncated is False
    assert "def avg(nums=[]):" in diff_text

    engine = MagicMock()
    engine.resolve_model = AsyncMock(return_value="ollama/qwen3:8b")
    engine.chat = AsyncMock(return_value=GenerationResult(
        text="High: mutable default argument `nums=[]` and ZeroDivisionError on empty list.",
        stats=GenerationStats(prompt_tokens=40, completion_tokens=15, eval_ms=300.0),
    ))
    res = await review_diff(engine, diff_text, model="code")
    assert res["empty"] is False
    assert "mutable default" in res["review"]


def test_cli_parses_v2_workflow_commands():
    parser = build_parser()
    a1 = parser.parse_args(["eval", "run", "starter", "--models", "a,b"])
    assert a1.command == "eval" and a1.eval_action == "run" and a1.models == "a,b"
    a2 = parser.parse_args(["index", ".", "--name", "docs", "--no-embeddings"])
    assert a2.command == "index" and a2.name == "docs" and a2.no_embeddings is True
    a3 = parser.parse_args(["ask", "What does router do?", "-c", "docs"])
    assert a3.command == "ask" and a3.collection == "docs"
    a4 = parser.parse_args(["review", "--staged", "--model", "code-verified"])
    assert a4.command == "review" and a4.staged is True and a4.model == "code-verified"
