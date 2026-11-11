from __future__ import annotations

import time
import logging
from typing import AsyncIterator

from src.backends.base import Backend
from src.backends.ollama import OllamaBackend
from src.backends.huggingface import HuggingFaceBackend
from src.backends.gemma4 import Gemma4Backend
from src.models.schemas import DEFAULT_MODEL, InferenceResponse, ModelInfo, UsageInfo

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
        """Return (backend, bare_model_name) for a model string."""
        for prefix, backend_name in PREFIX_MAP.items():
            if model.startswith(prefix):
                return self.backends[backend_name], model
        # Default to Gemma4 when no prefix given
        return self.backends["gemma4"], model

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
    ) -> InferenceResponse:
        backend, bare_model = self._resolve(model)
        backend_name = self._backend_name(backend)

        start = time.perf_counter()
        text, prompt_tokens, completion_tokens = await backend.generate(
            prompt=prompt,
            model=bare_model,
            temperature=temperature,
            max_tokens=max_tokens,
            system=system,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        return InferenceResponse(
            text=text,
            model=model,
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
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
    ) -> AsyncIterator[str]:
        backend, bare_model = self._resolve(model)
        async for chunk in backend.stream(
            prompt=prompt,
            model=bare_model,
            temperature=temperature,
            max_tokens=max_tokens,
            system=system,
        ):
            yield chunk

    async def embed(
        self,
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        backend, bare_model = self._resolve(model)
        return await backend.embed(texts=texts, model=bare_model)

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
