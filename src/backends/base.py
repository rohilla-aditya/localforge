from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator

from src.models.schemas import ModelInfo


@dataclass
class GenerationStats:
    """What the backend reports about a finished generation. Durations are in ms; None = unknown."""

    prompt_tokens: int = 0
    completion_tokens: int = 0  # includes thinking tokens for thinking models
    finish_reason: str | None = None  # "stop" | "length" | backend-specific
    load_ms: float | None = None  # time spent loading the model into memory
    prompt_eval_ms: float | None = None  # prefill
    eval_ms: float | None = None  # decode

    @property
    def decode_tps(self) -> float | None:
        if self.eval_ms and self.completion_tokens:
            return round(self.completion_tokens / (self.eval_ms / 1000), 2)
        return None


@dataclass
class GenerationResult:
    text: str
    stats: GenerationStats
    thinking: str | None = None


@dataclass
class StreamChunk:
    """One streamed piece of output. The last chunk of a stream carries `stats`."""

    text: str = ""
    thinking: str = ""
    stats: GenerationStats | None = None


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
        think: bool | None = None,
    ) -> GenerationResult:
        """
        Generate a completion for the given prompt.

        think: enable/disable reasoning for thinking models; None = the model's default.
        Backends without a thinking mode ignore it.
        """
        ...

    @abstractmethod
    def stream(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a completion. Yields text/thinking chunks as they are generated,
        then a final chunk carrying `stats`.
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


class ModelNotFoundError(LookupError):
    """The backend does not have the requested model (e.g. not pulled into Ollama)."""
