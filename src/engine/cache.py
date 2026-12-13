"""
Bounded in-memory TTL + LRU caches for deterministic responses and embedding vectors.

Turns repeated low-temperature calls, IDE autocomplete retries, eval repeats, and RAG
embedding lookups from seconds into <1 ms with zero external dependencies.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any, Generic, TypeVar

from src.backends.base import GenerationResult, GenerationStats

V = TypeVar("V")


class TTLLRUCache(Generic[V]):
    """O(1) bounded LRU cache with per-entry TTL expiration and hit/miss counters."""

    def __init__(self, max_entries: int = 256, ttl_seconds: float = 300.0) -> None:
        self.max_entries = max(0, max_entries)
        self.ttl_seconds = max(0.0, ttl_seconds)
        self._data: OrderedDict[str, tuple[float, V]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> V | None:
        if self.max_entries <= 0:
            self.misses += 1
            return None
        entry = self._data.get(key)
        if entry is None:
            self.misses += 1
            return None
        expires_at, value = entry
        if self.ttl_seconds > 0 and time.monotonic() > expires_at:
            self._data.pop(key, None)
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def set(self, key: str, value: V) -> None:
        if self.max_entries <= 0:
            return
        expires_at = time.monotonic() + self.ttl_seconds if self.ttl_seconds > 0 else float("inf")
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (expires_at, value)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._data),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round((self.hits / total) * 100.0, 1) if total else 0.0,
        }


def make_chat_cache_key(
    *,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    think: bool | None = None,
    stop: list[str] | None = None,
    response_format: str | dict | None = None,
    tools: list[dict] | None = None,
) -> str:
    payload = {
        "m": model,
        "msgs": messages,
        "t": round(float(temperature), 4),
        "max": max_tokens,
        "think": think,
        "stop": stop,
        "rf": response_format,
        "tools": tools,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_embedding_cache_key(model: str, text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{model}:{h}"


def clone_cached_result(res: GenerationResult) -> GenerationResult:
    """Return a zero-latency clone of a cached GenerationResult (preserving token counts)."""
    return GenerationResult(
        text=res.text,
        thinking=res.thinking,
        tool_calls=[dict(tc) for tc in res.tool_calls] if res.tool_calls else None,
        stats=GenerationStats(
            prompt_tokens=res.stats.prompt_tokens,
            completion_tokens=res.stats.completion_tokens,
            finish_reason=res.stats.finish_reason,
            load_ms=0.0,
            prompt_eval_ms=0.0,
            eval_ms=0.0,
        ),
    )
