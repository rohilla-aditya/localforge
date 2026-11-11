from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator

from src.models.schemas import ModelInfo


class Backend(ABC):
    """Abstract base class for all inference backends."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
    ) -> tuple[str, int, int]:
        """
        Generate a completion for the given prompt.

        Returns:
            Tuple of (generated_text, prompt_tokens, completion_tokens)
        """
        ...

    @abstractmethod
    async def stream(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """
        Stream completion tokens for the given prompt.

        Yields:
            Text chunks as they are generated.
        """
        ...

    @abstractmethod
    async def embed(
        self,
        texts: list[str],
        model: str,
    ) -> list[list[float]]:
        """
        Generate embeddings for a list of texts.

        Returns:
            List of embedding vectors.
        """
        ...

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """List all models available on this backend."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if the backend is reachable and ready."""
        ...
