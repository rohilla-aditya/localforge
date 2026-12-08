from __future__ import annotations

from src.engine.engine import InferenceEngine
from src.models.schemas import EmbeddingRequest, EmbeddingResponse


class EmbeddingApp:
    def __init__(self, engine: InferenceEngine) -> None:
        self.engine = engine

    async def embed(self, req: EmbeddingRequest) -> EmbeddingResponse:
        texts = req.input if isinstance(req.input, list) else [req.input]

        # Default bare names (e.g. sentence-transformers/*) to HuggingFace, but preserve explicit ollama/ routing
        model = req.model
        if not model.startswith(("hf/", "huggingface/", "ollama/")):
            model = f"hf/{model}"

        embeddings = await self.engine.embed(texts=texts, model=model)

        dimensions = len(embeddings[0]) if embeddings else 0
        return EmbeddingResponse(
            embeddings=embeddings,
            model=req.model,
            dimensions=dimensions,
        )
