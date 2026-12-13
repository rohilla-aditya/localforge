from __future__ import annotations

import logging
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlmodel import SQLModel, Field, select
from sqlalchemy import event, func, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

logger = logging.getLogger(__name__)

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite+aiosqlite:///./localforge.db")

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


def _configure_sqlite(dbapi_conn, _connection_record) -> None:
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA temp_store=MEMORY")
        cursor.execute("PRAGMA mmap_size=268435456")
        cursor.execute("PRAGMA busy_timeout=5000")
    finally:
        cursor.close()


if DATABASE_URL.startswith("sqlite"):
    event.listen(engine.sync_engine, "connect", _configure_sqlite)


class RequestLog(SQLModel, table=True):
    """Persists every inference request for observability."""

    id: Optional[int] = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), index=True)
    model: str = Field(index=True)
    backend: str
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    latency_ms: float
    success: bool = Field(default=True)
    error: Optional[str] = Field(default=None)
    stream: bool = Field(default=False)
    ttft_ms: Optional[float] = Field(default=None)  # time to first token, thinking included (streaming only)
    endpoint: Optional[str] = Field(default=None)
    status_code: Optional[int] = Field(default=None)
    finish_reason: Optional[str] = Field(default=None)  # stop | length | cancelled | error
    load_ms: Optional[float] = Field(default=None)  # model load into memory (cold start)
    prompt_eval_ms: Optional[float] = Field(default=None)  # prefill
    eval_ms: Optional[float] = Field(default=None)  # decode
    decode_tps: Optional[float] = Field(default=None)  # completion tokens / decode seconds


# Columns added after the table was first created. create_all() never alters an
# existing table, so add these to older databases on startup.
_ADDED_COLUMNS = {
    "stream": "BOOLEAN NOT NULL DEFAULT 0",
    "ttft_ms": "FLOAT",
    "endpoint": "VARCHAR",
    "status_code": "INTEGER",
    "finish_reason": "VARCHAR",
    "load_ms": "FLOAT",
    "prompt_eval_ms": "FLOAT",
    "eval_ms": "FLOAT",
    "decode_tps": "FLOAT",
}


async def init_db() -> None:
    """Create tables on startup and add any columns or indexes missing from older databases."""
    # Ensure Arena SQLModel tables are registered in SQLModel.metadata before create_all().
    import src.db.arena  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
        rows = await conn.execute(text("PRAGMA table_info(requestlog)"))
        existing = {row[1] for row in rows}
        for name, ddl in _ADDED_COLUMNS.items():
            if name not in existing:
                await conn.execute(text(f"ALTER TABLE requestlog ADD COLUMN {name} {ddl}"))
                logger.info("Migrated requestlog: added column '%s'", name)
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_requestlog_timestamp ON requestlog (timestamp)"))
        await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_requestlog_model ON requestlog (model)"))


async def close_db() -> None:
    """Dispose the database connection pool cleanly on shutdown."""
    await engine.dispose()


async def log_request(
    model: str,
    backend: str,
    latency_ms: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    success: bool = True,
    error: str | None = None,
    stream: bool = False,
    ttft_ms: float | None = None,
    endpoint: str | None = None,
    status_code: int | None = None,
    finish_reason: str | None = None,
    load_ms: float | None = None,
    prompt_eval_ms: float | None = None,
    eval_ms: float | None = None,
    decode_tps: float | None = None,
) -> None:
    """Write a single request record to the database."""
    record = RequestLog(
        model=model,
        backend=backend,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        success=success,
        error=error,
        stream=stream,
        ttft_ms=ttft_ms,
        endpoint=endpoint,
        status_code=status_code,
        finish_reason=finish_reason,
        load_ms=load_ms,
        prompt_eval_ms=prompt_eval_ms,
        eval_ms=eval_ms,
        decode_tps=decode_tps,
    )
    try:
        async with AsyncSessionLocal() as session:
            session.add(record)
            await session.commit()
    except Exception as e:
        logger.error("Failed to log request to DB: %s", e)


async def log_requests_batch(entries: list[dict]) -> None:
    """Persist multiple request log dicts in a single SQLite transaction."""
    if not entries:
        return
    records = [RequestLog(**item) for item in entries]
    try:
        async with AsyncSessionLocal() as session:
            session.add_all(records)
            await session.commit()
    except Exception as e:
        logger.error("Failed to batch-log %d requests to DB: %s", len(records), e)


async def get_recent_logs(limit: int = 100) -> list[RequestLog]:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(RequestLog).order_by(RequestLog.timestamp.desc()).limit(limit)
        )
        return list(result.scalars().all())


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (len(ordered) - 1) * pct
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


async def get_stats_summary(hours: int = 24) -> dict:
    """Aggregate KPIs, per-model speed/latency breakdowns, and recent series from requestlog."""
    stmt = select(RequestLog).order_by(RequestLog.id.asc())
    if hours > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        # SQLite stores naive UTC timestamps from SQLAlchemy; strip tzinfo for safe comparison.
        stmt = stmt.where(RequestLog.timestamp >= cutoff.replace(tzinfo=None))

    async with AsyncSessionLocal() as session:
        rows = list((await session.execute(stmt)).scalars().all())

    total = len(rows)
    success_rows = [r for r in rows if r.success]
    cancelled_rows = [r for r in rows if r.finish_reason == "cancelled"]
    error_rows = [r for r in rows if not r.success and r.finish_reason != "cancelled"]

    latencies = [r.latency_ms for r in rows if r.latency_ms is not None]
    ttfts = [r.ttft_ms for r in success_rows if r.ttft_ms is not None]
    tps_vals = [r.decode_tps for r in success_rows if r.decode_tps is not None]

    model_buckets: dict[str, list[RequestLog]] = defaultdict(list)
    endpoint_buckets: dict[str, list[RequestLog]] = defaultdict(list)
    for r in rows:
        model_buckets[r.model].append(r)
        endpoint_buckets[r.endpoint or "unknown"].append(r)

    by_model = []
    for model_name, items in model_buckets.items():
        ok_items = [i for i in items if i.success]
        by_model.append({
            "model": model_name,
            "backend": items[-1].backend,
            "requests": len(items),
            "success_rate": round(len(ok_items) / len(items), 4),
            "avg_decode_tps": _mean([i.decode_tps for i in ok_items if i.decode_tps is not None]),
            "avg_ttft_ms": _mean([i.ttft_ms for i in ok_items if i.ttft_ms is not None]),
            "avg_load_ms": _mean([i.load_ms for i in ok_items if i.load_ms is not None]),
            "avg_prompt_eval_ms": _mean([i.prompt_eval_ms for i in ok_items if i.prompt_eval_ms is not None]),
            "avg_eval_ms": _mean([i.eval_ms for i in ok_items if i.eval_ms is not None]),
            "avg_latency_ms": _mean([i.latency_ms for i in items]),
            "total_completion_tokens": sum(i.completion_tokens for i in ok_items),
        })
    by_model.sort(key=lambda m: (m["requests"], m["avg_decode_tps"] or 0.0), reverse=True)

    by_endpoint = []
    for ep, items in endpoint_buckets.items():
        by_endpoint.append({
            "endpoint": ep,
            "requests": len(items),
            "error_count": sum(1 for i in items if not i.success),
            "avg_latency_ms": _mean([i.latency_ms for i in items]),
        })
    by_endpoint.sort(key=lambda e: e["requests"], reverse=True)

    recent_series = [
        {
            "id": r.id,
            "timestamp": r.timestamp.isoformat(),
            "model": r.model,
            "decode_tps": r.decode_tps,
            "ttft_ms": r.ttft_ms,
            "load_ms": r.load_ms,
            "prompt_eval_ms": r.prompt_eval_ms,
            "eval_ms": r.eval_ms,
            "latency_ms": r.latency_ms,
        }
        for r in success_rows[-30:]
    ]

    return {
        "window_hours": hours,
        "total_requests": total,
        "success_count": len(success_rows),
        "error_count": len(error_rows),
        "cancelled_count": len(cancelled_rows),
        "success_rate": round(len(success_rows) / total, 4) if total else 0.0,
        "total_prompt_tokens": sum(r.prompt_tokens for r in rows),
        "total_completion_tokens": sum(r.completion_tokens for r in rows),
        "avg_latency_ms": _mean(latencies),
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "avg_ttft_ms": _mean(ttfts),
        "p50_ttft_ms": _percentile(ttfts, 0.50),
        "p95_ttft_ms": _percentile(ttfts, 0.95),
        "avg_decode_tps": _mean(tps_vals),
        "by_model": by_model,
        "by_endpoint": by_endpoint,
        "recent_series": recent_series,
    }


async def query_request_logs(
    limit: int = 50,
    offset: int = 0,
    model: str | None = None,
    endpoint: str | None = None,
    status: str | None = None,
) -> tuple[int, list[RequestLog]]:
    """Return (total_matching, paginated_rows) newest-first with optional filters."""
    conditions = []
    if model:
        conditions.append(RequestLog.model == model)
    if endpoint:
        conditions.append(RequestLog.endpoint == endpoint)
    if status == "success":
        conditions.append(RequestLog.success == True)  # noqa: E712
    elif status == "cancelled":
        conditions.append(RequestLog.finish_reason == "cancelled")
    elif status == "error":
        conditions.append(RequestLog.success == False)  # noqa: E712
        conditions.append((RequestLog.finish_reason.is_(None)) | (RequestLog.finish_reason != "cancelled"))  # type: ignore[union-attr]

    async with AsyncSessionLocal() as session:
        count_stmt = select(func.count()).select_from(RequestLog)
        rows_stmt = select(RequestLog).order_by(RequestLog.id.desc()).offset(offset).limit(limit)
        for cond in conditions:
            count_stmt = count_stmt.where(cond)
            rows_stmt = rows_stmt.where(cond)

        total = int((await session.execute(count_stmt)).scalar_one())
        rows = list((await session.execute(rows_stmt)).scalars().all())
        return total, rows
