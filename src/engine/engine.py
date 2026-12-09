from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import AsyncIterator

from src.api.request_log import current_trace
from src.backends.base import Backend, GenerationResult, GenerationStats, StreamChunk
from src.backends.ollama import OllamaBackend
from src.backends.huggingface import HuggingFaceBackend
from src.backends.gemma4 import Gemma4Backend
from src.backends.mlx import MLXBackend
from src.catalog.registry import ROLE_ALIASES, resolve_role_alias
from src.engine.router import route_smart_model
from src.hardware import detect_hardware
from src.models.schemas import DEFAULT_MODEL, InferenceResponse, ModelInfo, Timings, UsageInfo

logger = logging.getLogger(__name__)

# Model name prefix → backend name
PREFIX_MAP = {
    "ollama/": "ollama",
    "mlx/": "mlx",
    "hf/": "huggingface",
    "huggingface/": "huggingface",
    "gemma4": "gemma4",   # gemma4:e4b / gemma4:12b / gemma4:26b
}


class InferenceEngine:
    """
    Routes inference requests to the appropriate backend based on model name prefix.

    Supported prefixes / names:
        gemma4:<variant>       → Gemma4Backend (default)
        ollama/<model>         → OllamaBackend
        hf/<model>             → HuggingFaceBackend
        huggingface/<model>    → HuggingFaceBackend
    """

    def __init__(self) -> None:
        self._gemma4 = Gemma4Backend()
        self.backends: dict[str, Backend] = {
            "gemma4":      self._gemma4,
            "ollama":      OllamaBackend(),
            "mlx":         MLXBackend(),
            "huggingface": HuggingFaceBackend(),
        }
        self.last_route_reason: str | None = None

    async def resolve_model(
        self,
        model: str | None,
        *,
        prompt: str | None = None,
        messages: list[dict] | None = None,
        has_tools: bool = False,
        has_json_schema: bool = False,
    ) -> str:
        """
        Resolve 'auto', 'smart' (complexity router), or role aliases
        ('general', 'code', 'fast', 'reasoning', 'embed') to a concrete model name:
          1. 'smart' classifies prompt complexity (<1ms) -> fast / code / reasoning / general
          2. Role aliases resolve via ~/.localforge/config.json -> best pulled -> best fitting
          3. 'auto' checks DEFAULT_MODEL env -> best pulled model fitting RAM -> RAM-selected Gemma 4
        """
        cleaned = (model or "").strip()
        lower = cleaned.lower()
        self.last_route_reason = None

        if lower == "smart":
            try:
                pulled_ids = {m.id for m in await self.list_all_models()}
            except Exception:
                pulled_ids = set()
            decision = route_smart_model(
                pulled_ids=pulled_ids,
                profile=detect_hardware(),
                prompt=prompt,
                messages=messages,
                has_tools=has_tools,
                has_json_schema=has_json_schema,
            )
            self.last_route_reason = f"smart->{decision.target_role}: {decision.reason}"
            return decision.resolved_model

        if lower in ROLE_ALIASES:
            try:
                pulled_ids = {m.id for m in await self.list_all_models()}
            except Exception:
                pulled_ids = set()
            resolved = resolve_role_alias(lower, pulled_ids, detect_hardware())
            if resolved:
                return resolved

        if cleaned and lower != "auto":
            return cleaned

        env_default = os.environ.get("DEFAULT_MODEL", "").strip()
        if env_default and env_default.lower() != "auto":
            return env_default

        preferred = self._gemma4.model_name
        try:
            pulled = await self.list_all_models()
        except Exception:
            pulled = []

        if pulled:
            ids = [m.id for m in pulled]
            if preferred in ids:
                return preferred
            # Prefer pulled Gemma 4 variants that fit within this machine's RAM tier
            allowed_gemma = _fitting_gemma_variants(preferred)
            for mid in ids:
                if mid in allowed_gemma:
                    return mid
            # Next prefer any pulled non-embedding chat model that fits comfortably
            for mid in ids:
                low = mid.lower()
                if mid.startswith("gemma4:") and mid not in allowed_gemma:
                    continue
                if not any(tok in low for tok in ("embed", "minilm", "bge-")):
                    return mid
            return ids[0]

        return preferred

    def _resolve(self, model: str) -> tuple[Backend, str]:
        """Return (backend, model name as that backend knows it)."""
        for prefix, backend_name in PREFIX_MAP.items():
            if model.startswith(prefix):
                # Routing prefixes like "ollama/" are ours, not part of the backend's model
                # name. "gemma4" is the exception: it is the start of the real name.
                bare = model if backend_name == "gemma4" else model[len(prefix):]
                return self.backends[backend_name], bare
        # Default to Gemma4 when no prefix given
        return self.backends["gemma4"], model

    def _trace(self, model: str, backend: Backend):
        trace = current_trace()
        if trace is not None:
            trace.resolved(model, self._backend_name(backend))
        return trace

    async def warmup(self, model: str = DEFAULT_MODEL) -> None:
        """Pre-load a model into memory by sending a short probe prompt on startup."""
        logger.info("Warming up model '%s'…", model)
        try:
            await self.infer(model=model, prompt="Hello", temperature=0.0, max_tokens=1)
            logger.info("Warmup complete for '%s'.", model)
        except Exception as e:
            logger.warning("Warmup failed for '%s' (Ollama may not be running yet): %s", model, e)

    async def _traced_generate(
        self, model: str, call, *, resolve_ctx: dict | None = None
    ) -> tuple[GenerationResult, str, float, str]:
        """Run a non-streaming backend call, recording model/backend/stats/errors on the request trace."""
        resolved_model = await self.resolve_model(model, **(resolve_ctx or {}))
        backend, bare_model = self._resolve(resolved_model)
        trace = self._trace(resolved_model, backend)
        start = time.perf_counter()
        try:
            result = await call(backend, bare_model)
        except Exception as e:
            if trace is not None:
                trace.fail(e)
            raise
        if trace is not None:
            trace.stats = result.stats
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return result, self._backend_name(backend), latency_ms, resolved_model

    async def _traced_stream(
        self, model: str, call, *, resolve_ctx: dict | None = None
    ) -> AsyncIterator[StreamChunk]:
        """Run a streaming backend call, recording time to first token, stats and errors on the trace."""
        resolved_model = await self.resolve_model(model, **(resolve_ctx or {}))
        backend, bare_model = self._resolve(resolved_model)
        trace = self._trace(resolved_model, backend)
        if trace is not None:
            trace.stream = True
        try:
            async for chunk in call(backend, bare_model):
                if trace is not None:
                    if chunk.text or chunk.thinking or chunk.tool_calls:
                        trace.first_token()
                    if chunk.stats is not None:
                        trace.stats = chunk.stats
                yield chunk
        except Exception as e:
            if trace is not None:
                trace.fail(e)
            raise

    async def infer(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> InferenceResponse:
        extra = _optional_kwargs(stop=stop, response_format=response_format)
        result, backend_name, latency_ms, resolved_model = await self._traced_generate(
            model,
            lambda backend, bare: backend.generate(
                prompt=prompt, model=bare, temperature=temperature,
                max_tokens=max_tokens, system=system, think=think, **extra,
            ),
            resolve_ctx={"prompt": prompt, "has_json_schema": isinstance(response_format, dict)},
        )
        stats = result.stats
        return InferenceResponse(
            text=result.text,
            thinking=result.thinking,
            model=resolved_model,
            usage=UsageInfo(
                prompt_tokens=stats.prompt_tokens,
                completion_tokens=stats.completion_tokens,
                total_tokens=stats.prompt_tokens + stats.completion_tokens,
            ),
            timings=_timings(stats),
            finish_reason=stats.finish_reason,
            latency_ms=latency_ms,
            backend=backend_name,
        )

    def stream(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> AsyncIterator[StreamChunk]:
        extra = _optional_kwargs(stop=stop, response_format=response_format)
        return self._traced_stream(
            model,
            lambda backend, bare: backend.stream(
                prompt=prompt, model=bare, temperature=temperature,
                max_tokens=max_tokens, system=system, think=think, **extra,
            ),
            resolve_ctx={"prompt": prompt, "has_json_schema": isinstance(response_format, dict)},
        )

    async def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> GenerationResult:
        """Multi-turn chat. messages: [{"role": "system"|"user"|"assistant"|"tool", "content": str, ...}]."""
        extra = _optional_kwargs(stop=stop, response_format=response_format, tools=tools)
        result, _, _, _ = await self._traced_generate(
            model,
            lambda backend, bare: backend.chat_completion(
                messages=messages, model=bare, temperature=temperature,
                max_tokens=max_tokens, think=think, **extra,
            ),
            resolve_ctx={
                "messages": messages,
                "has_tools": bool(tools),
                "has_json_schema": isinstance(response_format, dict),
            },
        )
        return result

    def chat_stream(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        extra = _optional_kwargs(stop=stop, response_format=response_format, tools=tools)
        return self._traced_stream(
            model,
            lambda backend, bare: backend.chat_completion_stream(
                messages=messages, model=bare, temperature=temperature,
                max_tokens=max_tokens, think=think, **extra,
            ),
            resolve_ctx={
                "messages": messages,
                "has_tools": bool(tools),
                "has_json_schema": isinstance(response_format, dict),
            },
        )

    async def embed(
        self,
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        backend, bare_model = self._resolve(model)
        trace = self._trace(model, backend)
        try:
            return await backend.embed(texts=texts, model=bare_model)
        except Exception as e:
            if trace is not None:
                trace.fail(e)
            raise

    async def list_all_models(self) -> list[ModelInfo]:
        all_models: list[ModelInfo] = []
        seen_ids: set[str] = set()
        seen_bare: set[str] = set()
        for backend in self.backends.values():
            try:
                models = await backend.list_models()
                for m in models:
                    bare = m.id.removeprefix("ollama/")
                    if m.id in seen_ids or (m.backend == "ollama" and bare in seen_bare):
                        continue
                    all_models.append(m)
                    seen_ids.add(m.id)
                    seen_bare.add(bare)
            except Exception as e:
                logger.warning("Failed to list models from backend: %s", e)
        return all_models

    async def health_all(self) -> dict[str, bool]:
        names = list(self.backends.keys())

        async def _check(backend: Backend) -> bool:
            try:
                return await backend.health_check()
            except Exception:
                return False

        checks = await asyncio.gather(*(_check(self.backends[n]) for n in names))
        return dict(zip(names, checks))

    async def shutdown(self) -> None:
        for backend in self.backends.values():
            await backend.close()

    def backend_name_for(self, model: str) -> str:
        """Name of the backend a model string routes to (e.g. 'gemma4', 'ollama')."""
        backend, _ = self._resolve(model)
        return self._backend_name(backend)

    def _backend_name(self, backend: Backend) -> str:
        for name, b in self.backends.items():
            if b is backend:
                return name
        return "unknown"


def _fitting_gemma_variants(preferred: str) -> set[str]:
    """Gemma 4 variants at or below the machine's RAM-recommended tier."""
    tiers = ["gemma4:e4b", "gemma4:12b", "gemma4:26b"]
    if preferred in tiers:
        return set(tiers[: tiers.index(preferred) + 1])
    return {preferred}


def _optional_kwargs(**kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if v is not None}


def _timings(stats: GenerationStats) -> Timings | None:
    if stats.load_ms is None and stats.prompt_eval_ms is None and stats.eval_ms is None:
        return None
    return Timings(
        load_ms=stats.load_ms,
        prompt_eval_ms=stats.prompt_eval_ms,
        eval_ms=stats.eval_ms,
        decode_tps=stats.decode_tps,
    )
