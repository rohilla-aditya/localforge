from __future__ import annotations

import logging
from typing import AsyncIterator

from src.backends.base import Backend, GenerationResult, GenerationStats, StreamChunk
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

    def _get_embedding_model(self, model_name: str):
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
    ) -> GenerationResult:
        import asyncio
        import time

        pipe = self._get_pipeline(model)
        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        def _run():
            results = pipe(
                full_prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                return_full_text=False,
            )
            return results[0]["generated_text"]

        start = time.perf_counter()
        text = await asyncio.get_running_loop().run_in_executor(None, _run)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        completion_tokens = len(pipe.tokenizer.encode(text, add_special_tokens=False))
        return GenerationResult(
            text=text,
            stats=GenerationStats(
                prompt_tokens=len(pipe.tokenizer.encode(full_prompt)),
                completion_tokens=completion_tokens,
                finish_reason="length" if completion_tokens >= max_tokens else "stop",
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
    ) -> AsyncIterator[StreamChunk]:
        # HF pipelines have no native async streaming — generate fully, then replay word by word.
        result = await self.generate(prompt, model, temperature, max_tokens, system)
        for word in result.text.split(" "):
            yield StreamChunk(text=word + " ")
        yield StreamChunk(stats=result.stats)

    async def embed(
        self,
        texts: list[str],
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> list[list[float]]:
        import asyncio

        st_model = self._get_embedding_model(model)

        def _encode():
            return st_model.encode(texts, convert_to_numpy=True).tolist()

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _encode)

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
