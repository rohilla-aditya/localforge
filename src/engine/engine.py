from __future__ import annotations

import time
import logging
from typing import AsyncIterator

from src.api.request_log import current_trace
from src.backends.base import Backend, GenerationStats, StreamChunk
from src.backends.ollama import OllamaBackend
from src.backends.huggingface import HuggingFaceBackend
from src.backends.gemma4 import Gemma4Backend
from src.models.schemas import DEFAULT_MODEL, InferenceResponse, ModelInfo, Timings, UsageInfo

logger = logging.getLogger(__name__)

# Model name prefix → backend name
PREFIX_MAP = {
    "ollama/": "ollama",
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
            "ollama":      OllamaBackend(),
            "huggingface": HuggingFaceBackend(),
            "gemma4":      self._gemma4,
        }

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

    async def infer(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
    ) -> InferenceResponse:
        backend, bare_model = self._resolve(model)
        backend_name = self._backend_name(backend)
        trace = self._trace(model, backend)

        start = time.perf_counter()
        try:
            result = await backend.generate(
                prompt=prompt,
                model=bare_model,
                temperature=temperature,
                max_tokens=max_tokens,
                system=system,
                think=think,
            )
        except Exception as e:
            if trace is not None:
                trace.fail(e)
            raise
        latency_ms = (time.perf_counter() - start) * 1000
        if trace is not None:
            trace.stats = result.stats

        stats = result.stats
        return InferenceResponse(
            text=result.text,
            thinking=result.thinking,
            model=model,
            usage=UsageInfo(
                prompt_tokens=stats.prompt_tokens,
                completion_tokens=stats.completion_tokens,
                total_tokens=stats.prompt_tokens + stats.completion_tokens,
            ),
            timings=_timings(stats),
            finish_reason=stats.finish_reason,
            latency_ms=round(latency_ms, 2),
            backend=backend_name,
        )

    async def stream(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        backend, bare_model = self._resolve(model)
        trace = self._trace(model, backend)
        if trace is not None:
            trace.stream = True
        try:
            async for chunk in backend.stream(
                prompt=prompt,
                model=bare_model,
                temperature=temperature,
                max_tokens=max_tokens,
                system=system,
                think=think,
            ):
                if trace is not None:
                    if chunk.text or chunk.thinking:
                        trace.first_token()
                    if chunk.stats is not None:
                        trace.stats = chunk.stats
                yield chunk
        except Exception as e:
            if trace is not None:
                trace.fail(e)
            raise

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
        for backend in self.backends.values():
            try:
                models = await backend.list_models()
                all_models.extend(models)
            except Exception as e:
                logger.warning("Failed to list models from backend: %s", e)
        return all_models

    async def health_all(self) -> dict[str, bool]:
        results = {}
        for name, backend in self.backends.items():
            try:
                results[name] = await backend.health_check()
            except Exception:
                results[name] = False
        return results

    async def shutdown(self) -> None:
        ollama: OllamaBackend = self.backends["ollama"]  # type: ignore[assignment]
        await ollama.close()

    def backend_name_for(self, model: str) -> str:
        """Name of the backend a model string routes to (e.g. 'gemma4', 'ollama')."""
        backend, _ = self._resolve(model)
        return self._backend_name(backend)

    def _backend_name(self, backend: Backend) -> str:
        for name, b in self.backends.items():
            if b is backend:
                return name
        return "unknown"


def _timings(stats: GenerationStats) -> Timings | None:
    if stats.load_ms is None and stats.prompt_eval_ms is None and stats.eval_ms is None:
        return None
    return Timings(
        load_ms=stats.load_ms,
        prompt_eval_ms=stats.prompt_eval_ms,
        eval_ms=stats.eval_ms,
        decode_tps=stats.decode_tps,
    )
