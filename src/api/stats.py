"""Observability statistics, request-log querying, and local hardware/system status APIs."""

from __future__ import annotations

import inspect
import time
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.catalog.registry import recommend_for_hardware
from src.db import logger as db_logger
from src.hardware import bandwidth_efficiency_pct, detect_hardware, estimate_roofline_tps
from src.tuning import get_model_active_weights_gb, load_tuning_config, recommend_tuning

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

    perf = engine.performance_snapshot() if hasattr(engine, "performance_snapshot") else None
    return {
        "status": "ok" if any(backends.values()) else "degraded",
        "version": "0.2.0",
        "default_model": default_model,
        "upgrades_available": len(rec["upgrades"]),
        "catalog_version": rec["catalog_version"],
        "host": profile.to_dict(),
        "backends": backends,
        "loaded_models": loaded_models,
        "performance": perf,
    }


@router.get("/system/tuning")
async def system_tuning(request: Request) -> dict:
    """Return hardware-tailored Ollama & MLX tuning recommendations plus active persisted config."""
    profile = detect_hardware()
    rec = recommend_tuning(profile)
    engine = request.app.state.engine
    mlx_backend = engine.backends.get("mlx") if hasattr(engine, "backends") else None
    mlx_healthy = await mlx_backend.health_check() if mlx_backend is not None else False
    llama_backend = engine.backends.get("llamacpp") if hasattr(engine, "backends") else None
    llama_healthy = await llama_backend.health_check() if llama_backend is not None else False
    perf = engine.performance_snapshot() if hasattr(engine, "performance_snapshot") else None
    return {
        "host": profile.to_dict(),
        "recommended": rec.to_dict(),
        "active_config": load_tuning_config(),
        "mlx_running": mlx_healthy,
        "llamacpp_running": llama_healthy,
        "performance": perf,
    }


DEFAULT_BENCH_PROMPT = (
    "Explain in 4 concise bullet points how Flash Attention and KV-cache quantization "
    "speed up local LLM inference on a laptop."
)


class BenchRequest(BaseModel):
    models: list[str] = Field(..., min_length=1, max_length=6, description="Models to benchmark (e.g. ollama/qwen3:8b, mlx/...)")
    prompt: str = Field(default=DEFAULT_BENCH_PROMPT, min_length=1)
    max_tokens: int = Field(default=160, ge=16, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


@router.post("/bench")
async def run_benchmark(body: BenchRequest, request: Request) -> dict:
    """Run a standardized streaming TTFT + decode tok/s benchmark across one or more models/runtimes."""
    engine = request.app.state.engine
    profile = detect_hardware()
    results: list[dict] = []

    for req_model in body.models:
        t0 = time.perf_counter()
        t_first: float | None = None
        chunks = 0
        final_stats = None
        error: str | None = None
        resolved = req_model
        try:
            resolve_fn = getattr(engine, "resolve_model", None)
            if inspect.iscoroutinefunction(resolve_fn):
                resolved = await resolve_fn(req_model)
            async for chunk in engine.chat_stream(
                model=resolved,
                messages=[{"role": "user", "content": body.prompt}],
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                think=False,
            ):
                if chunk.text or chunk.thinking:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                if chunk.stats is not None:
                    final_stats = chunk.stats
        except Exception as e:
            error = str(e)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ttft_ms = round((t_first - t0) * 1000.0, 2) if t_first is not None else None
        prompt_tokens = final_stats.prompt_tokens if final_stats else 0
        completion_tokens = (final_stats.completion_tokens if final_stats else 0) or chunks
        decode_tps = final_stats.decode_tps if final_stats else None
        if decode_tps is None and completion_tokens and t_first is not None:
            decode_s = max(0.001, (time.perf_counter() - t_first))
            decode_tps = round(completion_tokens / decode_s, 2)
        prefill_tps = (
            round(prompt_tokens / (final_stats.prompt_eval_ms / 1000.0), 1)
            if final_stats and final_stats.prompt_eval_ms and prompt_tokens
            else None
        )
        active_w_gb = get_model_active_weights_gb(resolved)
        roofline_tps = estimate_roofline_tps(active_w_gb, profile.memory_bandwidth_gbps)
        bw_eff = bandwidth_efficiency_pct(decode_tps, roofline_tps)
        results.append({
            "requested_model": req_model,
            "model": resolved,
            "success": error is None,
            "error": error,
            "ttft_ms": ttft_ms,
            "load_ms": final_stats.load_ms if final_stats else None,
            "prompt_eval_ms": final_stats.prompt_eval_ms if final_stats else None,
            "eval_ms": final_stats.eval_ms if final_stats else None,
            "total_ms": total_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prefill_tps": prefill_tps,
            "decode_tps": decode_tps,
            "active_weights_gb": active_w_gb,
            "roofline_tps": roofline_tps,
            "bandwidth_efficiency_pct": bw_eff,
        })

    succeeded = [r for r in results if r["success"] and r["decode_tps"] is not None]
    fastest = max(succeeded, key=lambda r: r["decode_tps"])["model"] if succeeded else None
    return {
        "host": profile.to_dict(),
        "prompt": body.prompt,
        "max_tokens": body.max_tokens,
        "fastest_model": fastest,
        "results": results,
    }
