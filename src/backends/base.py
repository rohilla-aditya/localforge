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
    tool_calls: list[dict] | None = None


@dataclass
class StreamChunk:
    """
    One streamed piece of output. The last chunk of a stream carries `stats`.

    A backend may yield one empty chunk as soon as it has accepted the request (before any
    tokens). Consumers skip empty chunks; the chat route uses it to report errors such as a
    missing model as a proper HTTP status instead of mid-stream.
    """

    text: str = ""
    thinking: str = ""
    tool_calls: list[dict] | None = None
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
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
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
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """
        Stream a completion. Yields text/thinking chunks as they are generated,
        then a final chunk carrying `stats`.
        """
        ...

    # ── Multi-turn chat ──────────────────────────────────────────────────────
    # messages are {"role": "system" | "user" | "assistant" | "tool", "content": str, ...}.
    # The defaults flatten the conversation into one prompt so every backend supports chat;
    # backends with a native chat API (Ollama) override them.

    async def chat_completion(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> GenerationResult:
        if tools:
            raise UnsupportedFeatureError("Tool calling is not supported by this backend.")
        if response_format is not None:
            raise UnsupportedFeatureError("Structured output / JSON mode is not supported by this backend.")
        system, prompt = flatten_messages(messages)
        kwargs = {"stop": stop} if stop else {}
        return await self.generate(prompt, model, temperature, max_tokens, system, think, **kwargs)

    async def chat_completion_stream(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        if tools:
            raise UnsupportedFeatureError("Tool calling is not supported by this backend.")
        if response_format is not None:
            raise UnsupportedFeatureError("Structured output / JSON mode is not supported by this backend.")
        system, prompt = flatten_messages(messages)
        kwargs = {"stop": stop} if stop else {}
        async for chunk in self.stream(prompt, model, temperature, max_tokens, system, think, **kwargs):
            yield chunk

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

    async def close(self) -> None:
        """Release any open network connections or resources on shutdown."""


class ModelNotFoundError(LookupError):
    """The backend does not have the requested model (e.g. not pulled into Ollama)."""


class UnsupportedFeatureError(ValueError):
    """The backend does not support a requested feature (e.g. tools or JSON mode)."""


def flatten_messages(messages: list[dict]) -> tuple[str | None, str]:
    """
    Turn a chat into (system prompt, single prompt) for backends without a chat API.
    A lone user message is passed through as-is; longer conversations become a transcript.
    """
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
    turns = [m for m in messages if m["role"] != "system"]
    if len(turns) == 1 and turns[0]["role"] == "user":
        return system, turns[0]["content"]
    lines = [f"{m['role'].capitalize()}: {m['content']}" for m in turns]
    return system, "\n\n".join(lines) + "\n\nAssistant:"
