from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

from sqlmodel import SQLModel, Field, select
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

logger = logging.getLogger(__name__)

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite+aiosqlite:///./localforge.db")

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


def _configure_sqlite(dbapi_conn, _connection_record) -> None:
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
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


async def get_recent_logs(limit: int = 100) -> list[RequestLog]:
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(RequestLog).order_by(RequestLog.timestamp.desc()).limit(limit)
        )
        return list(result.scalars().all())
