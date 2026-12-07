from __future__ import annotations

import json
import logging
import os
from typing import AsyncIterator

import httpx

from src.backends.base import (
    Backend,
    GenerationResult,
    GenerationStats,
    ModelNotFoundError,
    StreamChunk,
)
from src.models.schemas import ModelInfo

logger = logging.getLogger(__name__)

# Overridable so the API can reach Ollama in another container (see docker-compose.yml).
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


def parse_keep_alive(value: str | None) -> str | int | None:
    """
    How long Ollama keeps a model in memory after a request: a duration ("30m", "2h"), seconds
    ("300"), -1 to keep it loaded forever, or 0 to unload right away. None = Ollama's default (5m).
    """
    if value is None or not value.strip():
        return None
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        return value


# Options that decide how Ollama loads a model, as opposed to how it samples. A request whose
# load options differ from the loaded model's makes Ollama reload it (seconds), so every request,
# and the preload, must send exactly these.
LOAD_OPTIONS: dict = {
    "num_gpu": 99,  # offload all layers to GPU (Metal on Apple Silicon)
}

# Same name and format as the Ollama server's own setting, sent with every request.
OLLAMA_KEEP_ALIVE = parse_keep_alive(os.environ.get("OLLAMA_KEEP_ALIVE"))


class OllamaBackend(Backend):
    """Ollama backend — calls the Ollama REST API at localhost:11434."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        timeout: float = 120.0,
        keep_alive: str | int | None = OLLAMA_KEEP_ALIVE,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.keep_alive = keep_alive
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout),
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Request helpers
    # ------------------------------------------------------------------

    def _connection_error(self, e: Exception) -> ConnectionError:
        logger.error("Ollama connection error: %s", e)
        return ConnectionError(f"Cannot reach Ollama at {self.base_url}: {e}")

    @staticmethod
    def _raise_for_status(response: httpx.Response, model: str) -> None:
        if response.is_success:
            return
        try:
            message = response.json().get("error", response.text)
        except ValueError:
            message = response.text
        if response.status_code == 404:
            raise ModelNotFoundError(f"Model '{model}' is not available in Ollama: {message}")
        raise RuntimeError(f"Ollama returned HTTP {response.status_code}: {message}")

    def _with_keep_alive(self, payload: dict) -> dict:
        if self.keep_alive is not None:
            return {**payload, "keep_alive": self.keep_alive}
        return payload

    @staticmethod
    def _options(temperature: float, max_tokens: int, extra: dict | None = None) -> dict:
        return {
            **(extra or {}),
            "temperature": temperature,
            "num_predict": max_tokens,
            **LOAD_OPTIONS,
        }

    async def _complete(self, path: str, payload: dict, extract) -> GenerationResult:
        client = await self._get_client()
        try:
            response = await client.post(path, json=self._with_keep_alive({**payload, "stream": False}))
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        self._raise_for_status(response, payload["model"])
        data = response.json()
        text, thinking = extract(data)
        return GenerationResult(text=text, thinking=thinking or None, stats=_stats(data))

    async def _stream(self, path: str, payload: dict, extract) -> AsyncIterator[StreamChunk]:
        client = await self._get_client()
        try:
            async with client.stream("POST", path, json=self._with_keep_alive({**payload, "stream": True})) as response:
                if not response.is_success:
                    await response.aread()
                    self._raise_for_status(response, payload["model"])
                yield StreamChunk()  # accepted: model exists, generation started (see StreamChunk)
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in data:  # Ollama reports mid-stream failures in-band
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    text, thinking = extract(data)
                    if text or thinking:
                        yield StreamChunk(text=text, thinking=thinking)
                    if data.get("done"):
                        yield StreamChunk(stats=_stats(data))
                        return
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e

    # ------------------------------------------------------------------
    # Backend interface (/api/generate)
    # ------------------------------------------------------------------

    def _generate_payload(self, prompt, model, temperature, max_tokens, system, think) -> dict:
        payload: dict = {"model": model, "prompt": prompt, "options": self._options(temperature, max_tokens)}
        if system:
            payload["system"] = system
        if think is not None:
            payload["think"] = think
        return payload

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
    ) -> GenerationResult:
        payload = self._generate_payload(prompt, model, temperature, max_tokens, system, think)
        return await self._complete("/api/generate", payload, _generate_parts)

    async def stream(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        payload = self._generate_payload(prompt, model, temperature, max_tokens, system, think)
        async for chunk in self._stream("/api/generate", payload, _generate_parts):
            yield chunk

    async def embed(
        self,
        texts: list[str],
        model: str = "nomic-embed-text",
    ) -> list[list[float]]:
        client = await self._get_client()
        embeddings: list[list[float]] = []
        for text in texts:
            payload = {"model": model, "prompt": text}
            try:
                response = await client.post("/api/embeddings", json=payload)
                response.raise_for_status()
                data = response.json()
                embeddings.append(data["embedding"])
            except httpx.ConnectError as e:
                raise ConnectionError(f"Cannot reach Ollama at {self.base_url}: {e}") from e
        return embeddings

    async def list_models(self) -> list[ModelInfo]:
        client = await self._get_client()
        try:
            response = await client.get("/api/tags")
            response.raise_for_status()
            data = response.json()
            models = []
            for m in data.get("models", []):
                size_bytes = m.get("size", 0)
                size_str = f"{size_bytes / 1e9:.1f}GB" if size_bytes else None
                models.append(
                    ModelInfo(
                        id=f"ollama/{m['name']}",
                        backend="ollama",
                        size=size_str,
                        description=m.get("details", {}).get("family"),
                    )
                )
            return models
        except (httpx.ConnectError, httpx.HTTPStatusError):
            return []

    async def health_check(self) -> bool:
        client = await self._get_client()
        try:
            response = await client.get("/", timeout=5.0)
            return response.status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Model residency: what's pulled, what's in memory, loading ahead of time
    # ------------------------------------------------------------------

    async def _get_json(self, path: str) -> dict:
        client = await self._get_client()
        try:
            response = await client.get(path, timeout=5.0)
        except httpx.HTTPError as e:
            raise self._connection_error(e) from e
        self._raise_for_status(response, "")
        return response.json()

    async def pulled_models(self) -> set[str]:
        """Names of models downloaded into Ollama, e.g. {"gemma4:26b", "llama3.2:latest"}."""
        data = await self._get_json("/api/tags")
        return {m["name"] for m in data.get("models", [])}

    async def loaded_models(self) -> dict[str, dict]:
        """Models currently in memory: name → {"size", "size_vram", "expires_at"}."""
        data = await self._get_json("/api/ps")
        return {
            m["name"]: {"size": m.get("size", 0), "size_vram": m.get("size_vram", 0), "expires_at": m.get("expires_at")}
            for m in data.get("models", [])
        }

    async def load(self, model: str) -> None:
        """
        Load a model into memory without generating anything (and keep it for keep_alive).
        Uses LOAD_OPTIONS so the first real request doesn't trigger a reload.
        """
        client = await self._get_client()
        payload = {"model": model, "options": dict(LOAD_OPTIONS)}
        try:
            response = await client.post("/api/generate", json=self._with_keep_alive(payload))
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        self._raise_for_status(response, model)

    async def pull_model(self, model: str, insecure: bool = False) -> None:
        """Pull a model from the Ollama registry. Streams progress logs."""
        client = await self._get_client()
        payload = {"name": model, "insecure": insecure, "stream": True}
        logger.info("Pulling model '%s' from Ollama registry…", model)
        try:
            async with client.stream(
                "POST", "/api/pull", json=payload,
                timeout=httpx.Timeout(600.0),  # pulls can take a while
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        status = data.get("status", "")
                        if status:
                            logger.info("[pull] %s", status)
                    except json.JSONDecodeError:
                        continue
        except httpx.ConnectError as e:
            raise ConnectionError(f"Cannot reach Ollama at {self.base_url}: {e}") from e

    # ------------------------------------------------------------------
    # Chat API (/api/chat) — preferred for Gemma 4 and instruction-tuned models
    # ------------------------------------------------------------------

    @staticmethod
    def _chat_payload(messages: list[dict], model: str, options: dict | None, system: str | None, think: bool | None) -> dict:
        all_messages = [{"role": "system", "content": system}] if system else []
        all_messages.extend(messages)
        payload: dict = {"model": model, "messages": all_messages, "options": options or {}}
        if think is not None:
            payload["think"] = think
        return payload

    async def chat_generate(
        self,
        messages: list[dict],
        model: str,
        options: dict | None = None,
        system: str | None = None,
        think: bool | None = None,
    ) -> GenerationResult:
        payload = self._chat_payload(messages, model, options, system, think)
        return await self._complete("/api/chat", payload, _chat_parts)

    async def chat_stream(
        self,
        messages: list[dict],
        model: str,
        options: dict | None = None,
        system: str | None = None,
        think: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        payload = self._chat_payload(messages, model, options, system, think)
        async for chunk in self._stream("/api/chat", payload, _chat_parts):
            yield chunk

    async def chat(
        self,
        messages: list[dict],
        model: str,
        options: dict | None = None,
        system: str | None = None,
        think: bool | None = None,
    ) -> str:
        """Convenience wrapper: answer text only (thinking and stats dropped)."""
        result = await self.chat_generate(messages, model, options, system, think)
        return result.text

    # Backend chat interface: native /api/chat instead of the flattened default.

    async def chat_completion(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
    ) -> GenerationResult:
        return await self.chat_generate(messages, model, self._options(temperature, max_tokens), None, think)

    async def chat_completion_stream(
        self,
        messages: list[dict],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        think: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        async for chunk in self.chat_stream(messages, model, self._options(temperature, max_tokens), None, think):
            yield chunk


# ── Ollama response parsing ───────────────────────────────────────────────────

def _ns_to_ms(value) -> float | None:
    return round(value / 1e6, 2) if isinstance(value, (int, float)) else None


def _stats(data: dict) -> GenerationStats:
    """Ollama's final message carries real token counts and nanosecond timings."""
    return GenerationStats(
        prompt_tokens=data.get("prompt_eval_count", 0),
        completion_tokens=data.get("eval_count", 0),
        finish_reason=data.get("done_reason"),
        load_ms=_ns_to_ms(data.get("load_duration")),
        prompt_eval_ms=_ns_to_ms(data.get("prompt_eval_duration")),
        eval_ms=_ns_to_ms(data.get("eval_duration")),
    )


def _generate_parts(data: dict) -> tuple[str, str]:
    return data.get("response", ""), data.get("thinking") or ""


def _chat_parts(data: dict) -> tuple[str, str]:
    message = data.get("message") or {}
    return message.get("content", ""), message.get("thinking") or ""
