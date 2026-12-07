from __future__ import annotations

import time
import logging
from typing import AsyncIterator

from src.api.request_log import current_trace
from src.backends.base import Backend, GenerationResult, GenerationStats, StreamChunk
from src.backends.ollama import OllamaBackend
from src.backends.huggingface import HuggingFaceBackend
from src.backends.gemma4 import Gemma4Backend
from src.models.schemas import InferenceResponse, ModelInfo, Timings, UsageInfo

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
        self.preload_status: dict[str, str] = {}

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

    # ── Readiness ────────────────────────────────────────────────────────────

    async def preload(self, models: list[str]) -> None:
        """
        Load models into memory ahead of the first request (run at startup, in the background).
        Progress is kept in `preload_status` for /readyz: loading | loaded | failed: … | skipped: ….
        """
        for model in models:
            backend, bare = self._resolve(model)
            if not isinstance(backend, OllamaBackend):
                self.preload_status[model] = "skipped: only Ollama models can be preloaded"
                continue
            self.preload_status[model] = "loading"
            start = time.perf_counter()
            try:
                await backend.load(bare)
            except Exception as e:
                self.preload_status[model] = f"failed: {e}"
                logger.warning("Preloading '%s' failed: %s", model, e)
                continue
            self.preload_status[model] = "loaded"
            logger.info("Preloaded '%s' in %.1fs", model, time.perf_counter() - start)

    async def check_models(self, required: dict[str, bool]) -> tuple[bool, list[dict]]:
        """
        For /readyz. `required` maps model name → whether it must already be in memory.
        A model must always be pulled. Each Ollama server is asked once (/api/tags, /api/ps);
        if one can't be reached, ConnectionError propagates.
        """
        cache: dict[str, tuple[set[str], dict[str, dict]]] = {}
        checks, all_ok = [], True
        for model, must_be_loaded in required.items():
            backend, bare = self._resolve(model)
            check: dict = {"model": model, "backend": self._backend_name(backend)}
            if not isinstance(backend, OllamaBackend):
                check.update(ok=True, checked=False)  # HF models load lazily in-process
                checks.append(check)
                continue
            if backend.base_url not in cache:
                cache[backend.base_url] = (await backend.pulled_models(), await backend.loaded_models())
            pulled, loaded = cache[backend.base_url]
            name = _with_tag(bare)
            check.update(pulled=name in pulled, loaded=name in loaded)
            if name in loaded:
                info = loaded[name]
                check["gpu_percent"] = round(100 * info["size_vram"] / info["size"]) if info["size"] else None
                check["expires_at"] = info["expires_at"]
            if model in self.preload_status:
                check["preload"] = self.preload_status[model]
            check["ok"] = check["pulled"] and (check["loaded"] or not must_be_loaded)
            all_ok = all_ok and check["ok"]
            checks.append(check)
        return all_ok, checks

    async def _traced_generate(self, model: str, call) -> tuple[GenerationResult, str, float]:
        """Run a non-streaming backend call, recording model/backend/stats/errors on the request trace."""
        backend, bare_model = self._resolve(model)
        trace = self._trace(model, backend)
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
        return result, self._backend_name(backend), latency_ms

    async def _traced_stream(self, model: str, call) -> AsyncIterator[StreamChunk]:
        """Run a streaming backend call, recording time to first token, stats and errors on the trace."""
        backend, bare_model = self._resolve(model)
        trace = self._trace(model, backend)
        if trace is not None:
            trace.stream = True
        try:
            async for chunk in call(backend, bare_model):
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

    async def infer(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
    ) -> InferenceResponse:
        result, backend_name, latency_ms = await self._traced_generate(
            model,
            lambda backend, bare: backend.generate(
                prompt=prompt, model=bare, temperature=temperature,
                max_tokens=max_tokens, system=system, think=think,
            ),
        )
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
    ) -> AsyncIterator[StreamChunk]:
        return self._traced_stream(
            model,
            lambda backend, bare: backend.stream(
                prompt=prompt, model=bare, temperature=temperature,
                max_tokens=max_tokens, system=system, think=think,
            ),
        )

    async def chat(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
    ) -> GenerationResult:
        """Multi-turn chat. messages: [{"role": "system"|"user"|"assistant", "content": str}]."""
        result, _, _ = await self._traced_generate(
            model,
            lambda backend, bare: backend.chat_completion(
                messages=messages, model=bare, temperature=temperature, max_tokens=max_tokens, think=think,
            ),
        )
        return result

    def chat_stream(
        self,
        model: str,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        return self._traced_stream(
            model,
            lambda backend, bare: backend.chat_completion_stream(
                messages=messages, model=bare, temperature=temperature, max_tokens=max_tokens, think=think,
            ),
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
        seen: set[str] = set()  # the Gemma 4 backend lists Ollama models the Ollama backend lists too
        for backend in self.backends.values():
            try:
                models = await backend.list_models()
                all_models.extend(m for m in models if m.id not in seen)
                seen.update(m.id for m in models)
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
        for backend in self.backends.values():
            if isinstance(backend, OllamaBackend):  # Gemma4Backend too: it has its own HTTP client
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


def _with_tag(name: str) -> str:
    """Ollama lists untagged models with ':latest' (llama3.2 → llama3.2:latest)."""
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def _timings(stats: GenerationStats) -> Timings | None:
    if stats.load_ms is None and stats.prompt_eval_ms is None and stats.eval_ms is None:
        return None
    return Timings(
        load_ms=stats.load_ms,
        prompt_eval_ms=stats.prompt_eval_ms,
        eval_ms=stats.eval_ms,
        decode_tps=stats.decode_tps,
    )
