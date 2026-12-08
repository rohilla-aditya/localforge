from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import AsyncIterator

from src.backends.base import (
    Backend,
    GenerationResult,
    GenerationStats,
    StreamChunk,
    UnsupportedFeatureError,
)
from src.models.schemas import ModelInfo

logger = logging.getLogger(__name__)


class HuggingFaceBackend(Backend):
    """
    HuggingFace Transformers backend.

    Focuses on embeddings via sentence-transformers with lazy model loading.
    Text generation is also supported but slower than Ollama for local use.
    """

    def __init__(self) -> None:
        self._embedding_models: dict = {}
        self._pipeline_models: dict = {}
        self._load_lock = threading.Lock()

    def _get_embedding_model(self, model_name: str):
        with self._load_lock:
            if model_name not in self._embedding_models:
                try:
                    from sentence_transformers import SentenceTransformer
                    logger.info("Loading embedding model: %s", model_name)
                    self._embedding_models[model_name] = SentenceTransformer(model_name)
                except ImportError:
                    raise ImportError(
                        "sentence-transformers is required for embeddings. "
                        "Install it with: pip install sentence-transformers"
                    )
            return self._embedding_models[model_name]

    def _get_pipeline(self, model_name: str):
        with self._load_lock:
            if model_name not in self._pipeline_models:
                try:
                    from transformers import pipeline
                    logger.info("Loading HuggingFace pipeline: %s", model_name)
                    self._pipeline_models[model_name] = pipeline(
                        "text-generation", model=model_name, device_map="auto"
                    )
                except ImportError:
                    raise ImportError("transformers is required. Install it with: pip install transformers")
            return self._pipeline_models[model_name]

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        system: str | None = None,
        think: bool | None = None,  # no thinking mode; ignored
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> GenerationResult:
        if response_format is not None:
            raise UnsupportedFeatureError("Structured output / JSON mode is not supported by the HuggingFace backend.")

        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        def _run():
            pipe = self._get_pipeline(model)
            gen_kwargs: dict = {
                "max_new_tokens": max_tokens,
                "do_sample": temperature > 0,
                "return_full_text": False,
            }
            if temperature > 0:
                gen_kwargs["temperature"] = temperature

            start = time.perf_counter()
            results = pipe(full_prompt, **gen_kwargs)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            text = results[0]["generated_text"]
            stopped = False
            if stop:
                text, stopped = _apply_stop_sequences(text, stop)
            prompt_tokens = len(pipe.tokenizer.encode(full_prompt)) if pipe.tokenizer else 0
            completion_tokens = (
                len(pipe.tokenizer.encode(text, add_special_tokens=False)) if pipe.tokenizer else 0
            )
            finish_reason = "stop" if stopped else ("length" if completion_tokens >= max_tokens else "stop")
            return text, prompt_tokens, completion_tokens, finish_reason, elapsed_ms

        text, prompt_tokens, completion_tokens, finish_reason, elapsed_ms = (
            await asyncio.get_running_loop().run_in_executor(None, _run)
        )
        return GenerationResult(
            text=text,
            stats=GenerationStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason=finish_reason,
                eval_ms=elapsed_ms,  # prefill + decode; the pipeline doesn't split them
            ),
        )

    async def stream(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        system: str | None = None,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> AsyncIterator[StreamChunk]:
        # HF pipelines have no native async streaming — generate fully, then replay word by word.
        result = await self.generate(
            prompt, model, temperature, max_tokens, system, stop=stop, response_format=response_format
        )
        if result.text:
            words = result.text.split(" ")
            for i, word in enumerate(words):
                yield StreamChunk(text=word if i == 0 else " " + word)
        yield StreamChunk(stats=result.stats)

    async def embed(
        self,
        texts: list[str],
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> list[list[float]]:
        if not texts:
            return []

        def _encode():
            st_model = self._get_embedding_model(model)
            return st_model.encode(texts, convert_to_numpy=True).tolist()

        return await asyncio.get_running_loop().run_in_executor(None, _encode)

    async def list_models(self) -> list[ModelInfo]:
        models = []
        for name in self._embedding_models:
            models.append(ModelInfo(id=f"hf/{name}", backend="huggingface", description="Loaded embedding model"))
        for name in self._pipeline_models:
            models.append(ModelInfo(id=f"hf/{name}", backend="huggingface", description="Loaded generation model"))
        return models

    async def health_check(self) -> bool:
        try:
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False


def _apply_stop_sequences(text: str, stop: list[str]) -> tuple[str, bool]:
    earliest = len(text)
    for seq in stop:
        if not seq:
            continue
        idx = text.find(seq)
        if idx != -1 and idx < earliest:
            earliest = idx
    if earliest < len(text):
        return text[:earliest], True
    return text, False
