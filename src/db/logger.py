from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from sqlmodel import SQLModel, Field, select
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

DATABASE_URL = "sqlite+aiosqlite:///./localforge.db"

engine = create_async_engine(DATABASE_URL, echo=False)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class RequestLog(SQLModel, table=True):
    """Persists every inference request for observability."""

    id: Optional[int] = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    model: str
    backend: str
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    latency_ms: float
    success: bool = Field(default=True)
    error: Optional[str] = Field(default=None)


async def init_db() -> None:
    """Create tables on startup."""
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)


async def log_request(
    model: str,
    backend: str,
    latency_ms: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    success: bool = True,
    error: str | None = None,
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
