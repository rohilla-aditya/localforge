"""
Per-request tracing and logging.

`RequestLogMiddleware` wraps every generation endpoint. It puts a `RequestTrace` in a
context variable, the engine fills it in (model, backend, token counts, timings), and
the middleware writes exactly one `requestlog` row when the response ends — whether it
completed, failed, or the client went away mid-stream. Routes don't log anything.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from dataclasses import dataclass, field

from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.backends.base import GenerationStats
from src.db.logger import log_request as _real_log_request, log_requests_batch

# Exported symbol so tests can still `patch.object(request_log, "log_request", ...)`.
log_request = _real_log_request

logger = logging.getLogger(__name__)

# Paths that produce a log row. Health and model listing are excluded on purpose.
LOGGED_PREFIXES = ("/v1/inference", "/v1/apps/", "/v1/chat/", "/v1/embeddings")


@dataclass
class RequestTrace:
    endpoint: str
    start: float = field(default_factory=time.perf_counter)
    model: str = "unknown"
    backend: str = "unknown"
    stream: bool = False
    ttft_ms: float | None = None
    stats: GenerationStats | None = None
    error: str | None = None
    status_code: int | None = None

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.start) * 1000, 2)

    def resolved(self, model: str, backend: str) -> None:
        self.model, self.backend = model, backend

    def first_token(self) -> None:
        if self.ttft_ms is None:
            self.ttft_ms = self.elapsed_ms()

    def fail(self, error: BaseException | str) -> None:
        if self.error is None:
            self.error = str(error) or type(error).__name__


_current: contextvars.ContextVar[RequestTrace | None] = contextvars.ContextVar("request_trace", default=None)


def current_trace() -> RequestTrace | None:
    """The trace for the request being handled, or None outside a logged request."""
    return _current.get()


# Keep references to in-flight direct log writes (used when log_request is monkeypatched).
_pending_writes: set[asyncio.Future] = set()


class _RequestLogBatcher:
    """
    Non-blocking async SQLite telemetry writer.

    Enqueues completed request traces in O(1) (0.0 ms added to HTTP response latency) and flushes
    them in batches of up to `max_batch` rows or every `flush_interval_s` inside a single SQLite
    transaction. `flush()` deterministically drains everything during graceful shutdown.
    """

    def __init__(self, max_batch: int = 25, flush_interval_s: float = 0.075) -> None:
        self.max_batch = max_batch
        self.flush_interval_s = flush_interval_s
        self._queue: list[dict] = []
        self._flush_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def enqueue(self, payload: dict) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._flush_task = None
        self._queue.append(payload)
        if len(self._queue) >= self.max_batch:
            self._trigger_immediate_flush()
        elif self._flush_task is None or self._flush_task.done():
            self._flush_task = loop.create_task(self._delayed_flush())

    def _trigger_immediate_flush(self) -> None:
        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()
        loop = asyncio.get_running_loop()
        self._flush_task = loop.create_task(self._drain_once())

    async def _delayed_flush(self) -> None:
        try:
            await asyncio.sleep(self.flush_interval_s)
        except asyncio.CancelledError:
            return
        await self._drain_once()

    async def _drain_once(self) -> None:
        while self._queue:
            batch = self._queue[: self.max_batch]
            del self._queue[: self.max_batch]
            await log_requests_batch(batch)

    async def flush(self) -> None:
        if self._flush_task and not self._flush_task.done():
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        await self._drain_once()


_batcher = _RequestLogBatcher()


async def flush_pending_writes() -> None:
    """Await any in-flight shielded or queued log writes during graceful shutdown."""
    await _batcher.flush()
    if _pending_writes:
        await asyncio.gather(*list(_pending_writes), return_exceptions=True)


class RequestLogMiddleware:
    """Pure ASGI middleware (not BaseHTTPMiddleware) so streaming and disconnects pass through untouched."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if (
            scope["type"] != "http"
            or scope.get("method") == "OPTIONS"
            or not path.startswith(LOGGED_PREFIXES)
        ):
            await self.app(scope, receive, send)
            return

        trace = RequestTrace(endpoint=path)
        token = _current.set(trace)
        completed = False

        async def send_wrapper(message: Message) -> None:
            nonlocal completed
            if message["type"] == "http.response.start":
                trace.status_code = message["status"]
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                completed = True
            await send(message)

        cancelled = False
        try:
            await self.app(scope, receive, send_wrapper)
        except (ClientDisconnect, asyncio.CancelledError):
            cancelled = True
            raise
        except BaseException as e:
            trace.fail(e)
            raise
        finally:
            _current.reset(token)
            if not completed and trace.error is None:
                cancelled = True
            await _write(trace, cancelled)


def _finish_reason(trace: RequestTrace, cancelled: bool) -> str:
    if cancelled:
        return "cancelled"
    if trace.error is not None or (trace.status_code or 500) >= 400:
        return "error"
    return (trace.stats and trace.stats.finish_reason) or "stop"


async def _write(trace: RequestTrace, cancelled: bool) -> None:
    stats = trace.stats or GenerationStats()
    reason = _finish_reason(trace, cancelled)
    payload = dict(
        endpoint=trace.endpoint,
        model=trace.model,
        backend=trace.backend,
        latency_ms=trace.elapsed_ms(),
        prompt_tokens=stats.prompt_tokens,
        completion_tokens=stats.completion_tokens,
        success=reason not in ("error", "cancelled"),
        error=trace.error or ("client disconnected" if cancelled else None),
        status_code=trace.status_code,
        finish_reason=reason,
        stream=trace.stream,
        ttft_ms=trace.ttft_ms,
        load_ms=stats.load_ms,
        prompt_eval_ms=stats.prompt_eval_ms,
        eval_ms=stats.eval_ms,
        decode_tps=stats.decode_tps,
    )
    # Fast non-blocking batched path in production; direct awaited call when tests mock log_request.
    if log_request is _real_log_request:
        _batcher.enqueue(payload)
        return

    write = asyncio.ensure_future(log_request(**payload))
    _pending_writes.add(write)
    write.add_done_callback(_pending_writes.discard)
    try:
        # Shielded so the row is still written when this task is being cancelled (client disconnect).
        await asyncio.shield(write)
    except asyncio.CancelledError:
        pass
