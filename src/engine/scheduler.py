"""
Control-plane concurrency primitives: ModelAffinityScheduler & EmbeddingBatcher.

Why this exists:
  On a 16-24 GB laptop, running 2-3 concurrent requests targeting *different* models causes
  Ollama/llama.cpp to evict and cold-reload multi-GB weights back-to-back (5x-10x slowdown).
  `ModelAffinityScheduler` keeps throughput high by:
    1. Bounding in-flight generation concurrency to hardware capacity.
    2. Prioritizing queued requests that match the *already-loaded* model (model affinity).
    3. Optionally draining active slots before switching models on <=24 GB unified-memory hosts
       (`single_model_exclusive=True`) so two models never thrash VRAM simultaneously.
    4. Enforcing an anti-starvation aging window (`starvation_window_s`): once a queued waiter
       for a different model ages past the threshold, a drain gate pauses new same-model entries
       until the cold model gets its turn — preventing starvation under continuous load.
    5. Cleaning up cancelled waiters safely in `finally` without leaking slots or deadlocking.

`EmbeddingBatcher` coalesces concurrent `/v1/embeddings` calls targeting the same model within
a short micro-batch window (default 10 ms) into a single batched backend `/api/embed` call.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass
class _Waiter:
    model: str
    seq: int
    enqueued_at: float = field(default_factory=time.monotonic)


class ModelAffinityScheduler:
    """
    Async concurrency limiter with model-affinity scheduling and anti-starvation aging.

    Usage:
        async with scheduler.acquire(model) as wait_ms:
            result = await backend.chat_completion(...)
    """

    def __init__(
        self,
        max_concurrent: int = 2,
        *,
        single_model_exclusive: bool = True,
        starvation_window_s: float = 10.0,
    ) -> None:
        self.max_concurrent = max(0, int(max_concurrent))
        self.single_model_exclusive = single_model_exclusive
        self.starvation_window_s = max(0.0, float(starvation_window_s))

        self._cond: asyncio.Condition | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_total = 0
        self._active_by_model: Counter[str] = Counter()
        self._last_model: str | None = None
        self._waiters: list[_Waiter] = []
        self._seq = 0

        # Telemetry counters
        self.total_admitted = 0
        self.affinity_hits = 0
        self.model_switches = 0
        self.total_wait_ms = 0.0

    def _get_condition(self) -> asyncio.Condition:
        """Lazily bind asyncio.Condition to the active event loop (safe across pytest loops)."""
        loop = asyncio.get_running_loop()
        if self._cond is None or self._loop is not loop:
            self._cond = asyncio.Condition()
            self._loop = loop
            self._active_total = 0
            self._active_by_model.clear()
            self._waiters.clear()
        return self._cond

    def _can_model_run_now(self, model: str) -> bool:
        if self._active_total >= self.max_concurrent:
            return False
        if not self.single_model_exclusive or self._active_total == 0:
            return True
        return self._active_by_model.get(model, 0) > 0

    def _select_next_waiter(self, now: float) -> _Waiter | None:
        """
        Choose which queued waiter should be admitted next.

        Policy:
          1. Anti-starvation: if any waiter has waited >= `starvation_window_s`, it has strict
             priority. If that waiter targets a different model while another model is active
             under `single_model_exclusive`, return None so active slots drain (drain gate)
             instead of admitting newly arrived same-model requests indefinitely.
          2. Model affinity: among runnable waiters, prefer those matching the active model
             or `_last_model` (FIFO within the matching group).
          3. Fallback: earliest runnable waiter (FIFO).
        """
        if not self._waiters or self._active_total >= self.max_concurrent:
            return None

        starving = [w for w in self._waiters if (now - w.enqueued_at) >= self.starvation_window_s]
        if starving:
            oldest_starving = min(starving, key=lambda w: w.seq)
            if self._can_model_run_now(oldest_starving.model):
                return oldest_starving
            # Drain gate: hold back new same-model admissions while active slots drain for the starving model.
            return None

        preferred_models = set(m for m, cnt in self._active_by_model.items() if cnt > 0)
        if not preferred_models and self._last_model is not None:
            preferred_models = {self._last_model}

        affinity_candidates = [
            w for w in self._waiters
            if w.model in preferred_models and self._can_model_run_now(w.model)
        ]
        if affinity_candidates:
            return min(affinity_candidates, key=lambda w: w.seq)

        runnable = [w for w in self._waiters if self._can_model_run_now(w.model)]
        if runnable:
            return min(runnable, key=lambda w: w.seq)
        return None

    @asynccontextmanager
    async def acquire(self, model: str):
        """Acquire an execution slot for `model`, yielding queue wait time in milliseconds."""
        if self.max_concurrent <= 0:
            yield 0.0
            return

        cond = self._get_condition()
        t_start = time.monotonic()

        async with cond:
            self._seq += 1
            waiter = _Waiter(model=model, seq=self._seq, enqueued_at=t_start)
            self._waiters.append(waiter)
            try:
                while True:
                    chosen = self._select_next_waiter(time.monotonic())
                    if chosen is waiter:
                        self._waiters.remove(waiter)
                        self._admit(model, t_start)
                        break
                    # If another waiter can run right now (e.g., we just entered), wake everyone.
                    if chosen is not None:
                        cond.notify_all()
                    await cond.wait()
            except BaseException:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
                cond.notify_all()
                raise

        wait_ms = round((time.monotonic() - t_start) * 1000.0, 2)
        try:
            yield wait_ms
        finally:
            async with cond:
                self._active_total = max(0, self._active_total - 1)
                if self._active_by_model[model] > 1:
                    self._active_by_model[model] -= 1
                else:
                    self._active_by_model.pop(model, None)
                cond.notify_all()

    def _admit(self, model: str, t_start: float) -> None:
        self._active_total += 1
        self._active_by_model[model] += 1
        self.total_admitted += 1
        if self._last_model is not None:
            if self._last_model == model:
                self.affinity_hits += 1
            else:
                self.model_switches += 1
        self._last_model = model
        self.total_wait_ms += (time.monotonic() - t_start) * 1000.0

    def snapshot(self) -> dict[str, Any]:
        avg_wait = round(self.total_wait_ms / self.total_admitted, 2) if self.total_admitted else 0.0
        return {
            "max_concurrent": self.max_concurrent,
            "single_model_exclusive": self.single_model_exclusive,
            "starvation_window_s": self.starvation_window_s,
            "active_count": self._active_total,
            "active_models": dict(self._active_by_model),
            "queued_count": len(self._waiters),
            "last_loaded_model": self._last_model,
            "total_admitted": self.total_admitted,
            "affinity_hits": self.affinity_hits,
            "model_switches": self.model_switches,
            "avg_queue_wait_ms": avg_wait,
        }


@dataclass
class _EmbedItem:
    texts: list[str]
    future: asyncio.Future


class EmbeddingBatcher:
    """
    Micro-batcher that coalesces concurrent `embed(texts, model)` calls targeting the same model
    within a short time window into a single batched backend call.
    """

    def __init__(self, window_ms: float = 10.0, max_batch_size: int = 64) -> None:
        self.window_s = max(0.0, window_ms / 1000.0)
        self.max_batch_size = max(1, int(max_batch_size))
        self._pending: dict[str, list[_EmbedItem]] = {}
        self._flush_tasks: dict[str, asyncio.Task] = {}
        self._backend_fns: dict[str, Callable[[list[str]], Awaitable[list[list[float]]]]] = {}
        self.batches_dispatched = 0
        self.requests_coalesced = 0

    async def submit(
        self,
        model: str,
        texts: list[str],
        backend_fn: Callable[[list[str]], Awaitable[list[list[float]]]],
    ) -> list[list[float]]:
        if not texts:
            return []
        if self.window_s <= 0 or len(texts) >= self.max_batch_size:
            self.batches_dispatched += 1
            return await backend_fn(texts)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        bucket = self._pending.setdefault(model, [])
        bucket.append(_EmbedItem(texts=list(texts), future=fut))
        self._backend_fns[model] = backend_fn

        queued_texts = sum(len(item.texts) for item in bucket)
        if queued_texts >= self.max_batch_size:
            existing_task = self._flush_tasks.pop(model, None)
            if existing_task and not existing_task.done():
                existing_task.cancel()
            asyncio.create_task(self._flush_model(model))
        elif model not in self._flush_tasks or self._flush_tasks[model].done():
            self._flush_tasks[model] = asyncio.create_task(self._delayed_flush(model))

        return await fut

    async def _delayed_flush(self, model: str) -> None:
        try:
            await asyncio.sleep(self.window_s)
        except asyncio.CancelledError:
            return
        await self._flush_model(model)

    async def _flush_model(self, model: str) -> None:
        items = self._pending.pop(model, [])
        self._flush_tasks.pop(model, None)
        backend_fn = self._backend_fns.pop(model, None)
        if not items or backend_fn is None:
            return

        # Filter out callers that already cancelled while waiting in the micro-batch window.
        live_items = [it for it in items if not it.future.cancelled()]
        if not live_items:
            return

        self.batches_dispatched += 1
        if len(live_items) > 1:
            self.requests_coalesced += len(live_items)

        combined: list[str] = []
        slices: list[tuple[int, int]] = []
        for it in live_items:
            start = len(combined)
            combined.extend(it.texts)
            slices.append((start, len(combined)))

        try:
            vectors = await backend_fn(combined)
        except Exception as exc:
            for it in live_items:
                if not it.future.done():
                    it.future.set_exception(exc)
            return

        for it, (start, end) in zip(live_items, slices):
            if not it.future.done():
                it.future.set_result(vectors[start:end])

    def stats(self) -> dict[str, Any]:
        return {
            "window_ms": round(self.window_s * 1000.0, 2),
            "max_batch_size": self.max_batch_size,
            "batches_dispatched": self.batches_dispatched,
            "requests_coalesced": self.requests_coalesced,
        }
