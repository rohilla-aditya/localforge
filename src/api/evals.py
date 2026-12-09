"""REST endpoints for Personal Eval Suites & Upgrade Regression Gate (/v1/evals/*)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.evals import get_suite, list_suites, load_eval_runs, run_eval_suite, save_suite

router = APIRouter(prefix="/v1/evals", tags=["evals"])


class EvalSuiteCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    description: Optional[str] = None
    cases: list[dict[str, Any]] = Field(..., min_length=1, max_length=50)


class EvalRunRequest(BaseModel):
    models: list[str] = Field(..., min_length=1, max_length=4)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=32, le=4096)


@router.get("/suites")
async def get_eval_suites() -> dict:
    return {"suites": list_suites()}


@router.post("/suites")
async def create_eval_suite(body: EvalSuiteCreateRequest) -> dict:
    try:
        saved = save_suite(body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"suite": saved}


@router.post("/suites/{suite_name}/run")
async def execute_eval_suite(suite_name: str, body: EvalRunRequest, request: Request) -> dict:
    suite = get_suite(suite_name)
    if suite is None:
        raise HTTPException(status_code=404, detail=f"Eval suite '{suite_name}' not found.")
    engine = request.app.state.engine
    return await run_eval_suite(
        engine,
        suite,
        body.models,
        temperature=body.temperature,
        max_tokens=body.max_tokens,
    )


@router.get("/runs")
async def get_eval_runs(limit: int = Query(default=20, ge=1, le=50)) -> dict:
    return {"runs": load_eval_runs(limit=limit)}
