from __future__ import annotations

import json
import logging
import os
from typing import AsyncIterator

import httpx

from src.backends.base import Backend
from src.models.schemas import ModelInfo

logger = logging.getLogger(__name__)

# Overridable so the API can reach Ollama in another container (see docker-compose.yml).
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


class OllamaBackend(Backend):
    """Ollama backend — calls the Ollama REST API at localhost:11434."""

    def __init__(self, base_url: str = OLLAMA_BASE_URL, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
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
    # Backend interface
    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
    ) -> tuple[str, int, int]:
        client = await self._get_client()
        payload: dict = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_gpu": 99,  # offload all layers to GPU (Metal on Apple Silicon)
            },
        }
        if system:
            payload["system"] = system

        try:
            response = await client.post("/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
            text = data.get("response", "")
            prompt_tokens = data.get("prompt_eval_count", 0)
            completion_tokens = data.get("eval_count", 0)
            return text, prompt_tokens, completion_tokens
        except httpx.ConnectError as e:
            logger.error("Ollama connection error: %s", e)
            raise ConnectionError(f"Cannot reach Ollama at {self.base_url}: {e}") from e
        except httpx.HTTPStatusError as e:
            logger.error("Ollama HTTP error %s: %s", e.response.status_code, e.response.text)
            raise

    async def stream(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        system: str | None = None,
    ) -> AsyncIterator[str]:
        client = await self._get_client()
        payload: dict = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_gpu": 99,  # offload all layers to GPU (Metal on Apple Silicon)
            },
        }
        if system:
            payload["system"] = system

        try:
            async with client.stream("POST", "/api/generate", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("response", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        except httpx.ConnectError as e:
            logger.error("Ollama stream connection error: %s", e)
            raise ConnectionError(f"Cannot reach Ollama at {self.base_url}: {e}") from e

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

    async def chat(
        self,
        messages: list[dict],
        model: str,
        options: dict | None = None,
        system: str | None = None,
        stream: bool = False,
    ) -> str | AsyncIterator[str]:
        """
        Call Ollama's /api/chat endpoint.
        Preferred for Gemma 4 and instruction-tuned models.

        messages: list of {"role": "user"|"assistant"|"system", "content": "..."}
        Returns the full response text (or an async iterator if stream=True).
        """
        client = await self._get_client()

        all_messages = []
        if system:
            all_messages.append({"role": "system", "content": system})
        all_messages.extend(messages)

        payload: dict = {
            "model": model,
            "messages": all_messages,
            "stream": stream,
            "options": options or {},
        }

        try:
            if not stream:
                response = await client.post("/api/chat", json=payload)
                response.raise_for_status()
                data = response.json()
                return data.get("message", {}).get("content", "")
            else:
                return self._chat_stream(client, payload)
        except httpx.ConnectError as e:
            raise ConnectionError(f"Cannot reach Ollama at {self.base_url}: {e}") from e

    async def gemma4_chat(
        self,
        prompt: str,
        model: str = "gemma4:26b",
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 64,
        repeat_penalty: float = 1.1,
        max_tokens: int = 4096,
        system: str | None = None,
    ) -> tuple[str, int, int]:
        """
        Convenience wrapper for Gemma 4 via /api/chat with recommended defaults.
        Returns (text, prompt_tokens, completion_tokens).
        """
        options = {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
            "num_predict": max_tokens,
            "num_gpu": 99,  # offload all layers to GPU (Metal on Apple Silicon)
        }
        text = await self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            options=options,
            system=system,
            stream=False,
        )
        prompt_tokens = len(prompt.split())
        completion_tokens = len(str(text).split())
        return str(text), prompt_tokens, completion_tokens

    async def _chat_stream(
        self, client: httpx.AsyncClient, payload: dict
    ) -> AsyncIterator[str]:
        async with client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
                except json.JSONDecodeError:
                    continue
