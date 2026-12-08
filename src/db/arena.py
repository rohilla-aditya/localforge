"""SQLite persistence and leaderboard aggregation for the LLM-as-a-Judge Arena."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import delete
from sqlmodel import Field, SQLModel, select

from src.db import logger as db_logger

logger = logging.getLogger(__name__)


class ArenaRun(SQLModel, table=True):
    """One Arena evaluation run comparing multiple candidate models under a judge."""

    id: str = Field(primary_key=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), index=True)
    prompt: str
    system_prompt: Optional[str] = Field(default=None)
    expected_answer: Optional[str] = Field(default=None)
    rubric_json: str
    judge_model: str = Field(index=True)
    judge_summary: Optional[str] = Field(default=None)
    judge_thinking: Optional[str] = Field(default=None)
    judge_error: Optional[str] = Field(default=None)
    winner_model: Optional[str] = Field(default=None, index=True)
    shuffle_seed: int
    status: str = Field(default="completed")  # completed | partial | failed
    total_latency_ms: float = Field(default=0.0)


class ArenaCandidate(SQLModel, table=True):
    """Per-candidate generation output, hardware timings, and judge scorecard for an ArenaRun."""

    id: Optional[int] = Field(default=None, primary_key=True)
    run_id: str = Field(foreign_key="arenarun.id", index=True)
    model: str = Field(index=True)
    backend: str
    blind_label: str
    presentation_order: int = Field(default=0)
    response_text: str = Field(default="")
    thinking_text: Optional[str] = Field(default=None)
    error: Optional[str] = Field(default=None)
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    ttft_ms: Optional[float] = Field(default=None)
    load_ms: Optional[float] = Field(default=None)
    prompt_eval_ms: Optional[float] = Field(default=None)
    eval_ms: Optional[float] = Field(default=None)
    decode_tps: Optional[float] = Field(default=None)
    latency_ms: float = Field(default=0.0)
    finish_reason: Optional[str] = Field(default=None)
    scores_json: Optional[str] = Field(default=None)
    overall_score: Optional[float] = Field(default=None)
    rank: Optional[int] = Field(default=None)
    judge_feedback: Optional[str] = Field(default=None)


async def save_arena_run(run: ArenaRun, candidates: list[ArenaCandidate]) -> None:
    """Persist an ArenaRun and all of its ArenaCandidate rows atomically."""
    async with db_logger.AsyncSessionLocal() as session:
        session.add(run)
        for cand in candidates:
            session.add(cand)
        await session.commit()


async def get_arena_run(run_id: str) -> tuple[ArenaRun, list[ArenaCandidate]] | None:
    """Fetch a single ArenaRun and its candidates ordered by rank (unranked last)."""
    async with db_logger.AsyncSessionLocal() as session:
        run = await session.get(ArenaRun, run_id)
        if run is None:
            return None
        res = await session.execute(
            select(ArenaCandidate)
            .where(ArenaCandidate.run_id == run_id)
            .order_by(ArenaCandidate.presentation_order)
        )
        candidates = list(res.scalars().all())
        candidates.sort(key=lambda c: (c.rank is None, c.rank or 9999, c.presentation_order))
        return run, candidates


async def list_arena_runs(
    limit: int = 20, offset: int = 0
) -> list[tuple[ArenaRun, list[ArenaCandidate]]]:
    """List recent Arena runs newest-first along with their candidate rows."""
    async with db_logger.AsyncSessionLocal() as session:
        res = await session.execute(
            select(ArenaRun)
            .order_by(ArenaRun.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        runs = list(res.scalars().all())
        if not runs:
            return []
        run_ids = [r.id for r in runs]
        cand_res = await session.execute(
            select(ArenaCandidate).where(ArenaCandidate.run_id.in_(run_ids))  # type: ignore[union-attr]
        )
        by_run: dict[str, list[ArenaCandidate]] = defaultdict(list)
        for c in cand_res.scalars().all():
            by_run[c.run_id].append(c)
        return [(r, by_run.get(r.id, [])) for r in runs]


async def delete_arena_run(run_id: str) -> bool:
    """Delete an ArenaRun and its candidates. Returns True if the run existed."""
    async with db_logger.AsyncSessionLocal() as session:
        run = await session.get(ArenaRun, run_id)
        if run is None:
            return False
        await session.execute(delete(ArenaCandidate).where(ArenaCandidate.run_id == run_id))
        await session.delete(run)
        await session.commit()
        return True


async def get_arena_leaderboard(judge_model: str | None = None) -> tuple[int, list[dict]]:
    """
    Aggregate Arena results per candidate model across completed/partial runs.

    Returns (total_runs_counted, entries_sorted_by_quality).
    """
    async with db_logger.AsyncSessionLocal() as session:
        run_stmt = select(ArenaRun).where(ArenaRun.status != "failed")
        if judge_model:
            run_stmt = run_stmt.where(ArenaRun.judge_model == judge_model)
        runs = list((await session.execute(run_stmt)).scalars().all())
        if not runs:
            return 0, []

        run_map = {r.id: r for r in runs}
        cand_res = await session.execute(
            select(ArenaCandidate).where(ArenaCandidate.run_id.in_(list(run_map.keys())))  # type: ignore[union-attr]
        )
        candidates = list(cand_res.scalars().all())

    buckets: dict[str, dict] = {}
    for c in candidates:
        if c.error is not None or c.overall_score is None:
            continue
        b = buckets.setdefault(
            c.model,
            {
                "runs": 0,
                "wins": 0,
                "scores": [],
                "tps": [],
                "ttft": [],
                "latency": [],
                "criteria": defaultdict(list),
            },
        )
        b["runs"] += 1
        if run_map[c.run_id].winner_model == c.model:
            b["wins"] += 1
        b["scores"].append(c.overall_score)
        if c.decode_tps is not None:
            b["tps"].append(c.decode_tps)
        if c.ttft_ms is not None:
            b["ttft"].append(c.ttft_ms)
        b["latency"].append(c.latency_ms)
        if c.scores_json:
            try:
                parsed = json.loads(c.scores_json)
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        if isinstance(v, (int, float)):
                            b["criteria"][k].append(float(v))
            except json.JSONDecodeError:
                pass

    entries: list[dict] = []
    for model, b in buckets.items():
        n = b["runs"]
        entries.append({
            "model": model,
            "runs": n,
            "wins": b["wins"],
            "win_rate": round(b["wins"] / n, 4),
            "avg_score": round(sum(b["scores"]) / n, 2),
            "avg_decode_tps": round(sum(b["tps"]) / len(b["tps"]), 2) if b["tps"] else None,
            "avg_ttft_ms": round(sum(b["ttft"]) / len(b["ttft"]), 2) if b["ttft"] else None,
            "avg_latency_ms": round(sum(b["latency"]) / n, 2),
            "score_by_criterion": {
                k: round(sum(vals) / len(vals), 2) for k, vals in b["criteria"].items()
            },
        })

    entries.sort(
        key=lambda e: (e["avg_score"], e["win_rate"], e["avg_decode_tps"] or 0.0),
        reverse=True,
    )
    return len(runs), entries
