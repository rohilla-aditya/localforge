"""Observability statistics, request-log querying, and local hardware/system status APIs."""

from __future__ import annotations

import inspect
from typing import Literal, Optional

from fastapi import APIRouter, Query, Request

from src.catalog.registry import recommend_for_hardware
from src.db import logger as db_logger
from src.hardware import detect_hardware

router = APIRouter(prefix="/v1", tags=["observability"])


@router.get("/stats/summary")
async def stats_summary(
    hours: int = Query(
        default=24,
        ge=0,
        le=8760,
        description="Lookback window in hours (0 = all time)",
    ),
) -> dict:
    """Aggregated inference KPIs, per-model speed/latency breakdowns, and recent series."""
    return await db_logger.get_stats_summary(hours=hours)


@router.get("/stats/logs")
async def stats_logs(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    model: Optional[str] = Query(default=None),
    endpoint: Optional[str] = Query(default=None),
    status: Optional[Literal["success", "error", "cancelled"]] = Query(default=None),
) -> dict:
    """Paginated, filterable view of the SQLite request log."""
    total, rows = await db_logger.query_request_logs(
        limit=limit,
        offset=offset,
        model=model,
        endpoint=endpoint,
        status=status,
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "logs": [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat(),
                "endpoint": r.endpoint,
                "model": r.model,
                "backend": r.backend,
                "stream": r.stream,
                "status_code": r.status_code,
                "success": r.success,
                "finish_reason": r.finish_reason,
                "error": r.error,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_ms": r.latency_ms,
                "ttft_ms": r.ttft_ms,
                "load_ms": r.load_ms,
                "prompt_eval_ms": r.prompt_eval_ms,
                "eval_ms": r.eval_ms,
                "decode_tps": r.decode_tps,
            }
            for r in rows
        ],
    }


@router.get("/system")
async def system_status(request: Request) -> dict:
    """Host memory/CPU status, backend health, active default model, and loaded Ollama models (RAM vs VRAM)."""
    engine = request.app.state.engine
    backends = await engine.health_all()

    loaded_models: list[dict] = []
    ollama = engine.backends.get("ollama") if hasattr(engine, "backends") else None
    if ollama is not None and hasattr(ollama, "list_running_models"):
        loaded_models = await ollama.list_running_models()

    default_model = None
    resolve_fn = getattr(engine, "resolve_model", None)
    if inspect.iscoroutinefunction(resolve_fn):
        default_model = await resolve_fn("auto")

    profile = detect_hardware()
    pulled_ids: set[str] = set()
    list_fn = getattr(engine, "list_all_models", None)
    if inspect.iscoroutinefunction(list_fn):
        try:
            pulled_ids = {m.id for m in await list_fn()}
        except Exception:
            pulled_ids = set()
    rec = recommend_for_hardware(profile, pulled_ids)

    return {
        "status": "ok" if any(backends.values()) else "degraded",
        "version": "0.1.0",
        "default_model": default_model,
        "upgrades_available": len(rec["upgrades"]),
        "catalog_version": rec["catalog_version"],
        "host": profile.to_dict(),
        "backends": backends,
        "loaded_models": loaded_models,
    }
