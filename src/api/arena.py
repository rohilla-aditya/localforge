"""HTTP and SSE routes for the LLM-as-a-Judge local Arena."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from src.apps.arena import ArenaRunner, run_to_response
from src.db.arena import (
    delete_arena_run,
    get_arena_leaderboard,
    get_arena_run,
    list_arena_runs,
)
from src.models.arena import (
    DEFAULT_RUBRIC,
    ArenaRunRequest,
    ArenaRunResponse,
    ArenaRunSummary,
    LeaderboardEntry,
    LeaderboardResponse,
    RubricCriterion,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/arena", tags=["arena"])


@router.get("/rubric", response_model=list[RubricCriterion])
async def default_rubric() -> list[RubricCriterion]:
    """Return the default evaluation rubric criteria."""
    return list(DEFAULT_RUBRIC)


@router.post("/runs", response_model=ArenaRunResponse)
async def create_arena_run(body: ArenaRunRequest, request: Request) -> ArenaRunResponse:
    """Run all candidate models sequentially, judge them blindly, persist, and return results."""
    runner = ArenaRunner(request.app.state.engine)
    return await runner.run(body)


@router.post("/runs/stream")
async def stream_arena_run(body: ArenaRunRequest, request: Request) -> StreamingResponse:
    """
    Stream Arena evaluation progress over Server-Sent Events:
      run_start -> candidate_start / candidate_chunk / candidate_done -> judge_start / judge_done -> run_complete -> [DONE]
    """
    runner = ArenaRunner(request.app.state.engine)

    async def event_generator():
        stream = runner.stream_events(body)
        try:
            async for event in stream:
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.exception("Arena stream error")
            yield f"data: {json.dumps({'event': 'error', 'error': str(e)})}\n\n"
        finally:
            await stream.aclose()
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/runs", response_model=list[ArenaRunSummary])
async def get_runs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> list[ArenaRunSummary]:
    """List past Arena runs, newest first."""
    rows = await list_arena_runs(limit=limit, offset=offset)
    return [
        ArenaRunSummary(
            id=run.id,
            created_at=run.created_at,
            prompt=run.prompt,
            judge_model=run.judge_model,
            winner_model=run.winner_model,
            candidate_models=[c.model for c in cands],
            status=run.status,  # type: ignore[arg-type]
            total_latency_ms=run.total_latency_ms,
        )
        for run, cands in rows
    ]


@router.get("/runs/{run_id}", response_model=ArenaRunResponse)
async def get_run_detail(run_id: str) -> ArenaRunResponse:
    """Fetch a single persisted Arena run with full responses, timings, and judge scorecard."""
    found = await get_arena_run(run_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"Arena run '{run_id}' not found.")
    run, candidates = found
    return run_to_response(run, candidates)


@router.delete("/runs/{run_id}")
async def remove_run(run_id: str) -> dict:
    """Delete a persisted Arena run from local history."""
    deleted = await delete_arena_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Arena run '{run_id}' not found.")
    return {"deleted": True, "id": run_id}


@router.get("/leaderboard", response_model=LeaderboardResponse)
async def leaderboard(
    judge_model: str | None = Query(default=None, description="Optionally filter by judge model"),
) -> LeaderboardResponse:
    """Aggregate quality scores, win rates, and decode speed across Arena runs."""
    total_runs, entries = await get_arena_leaderboard(judge_model=judge_model)
    return LeaderboardResponse(
        total_runs=total_runs,
        judge_model_filter=judge_model,
        entries=[LeaderboardEntry(**e) for e in entries],
    )
