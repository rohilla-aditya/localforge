"""
Native llama.cpp server (`llama-server`) backend — prefix `llamacpp/<model>`.

Connects to an OpenAI-compatible `llama-server` endpoint (`LLAMACPP_BASE_URL`, default
`http://localhost:8081/v1`) and unlocks:
  - `cache_prompt: true` (native KV-cache prefix reuse across multi-turn conversations)
  - Speculative decoding (`--model-draft`) & continuous batching configured on `llama-server`
  - Exact prefill (`prompt_ms`) and decode (`predicted_ms`) timings reported by `llama-server`
  - 15s unreachable probe cooldown so discovery never stalls when `llama-server` isn't running.
"""

from __future__ import annotations

import json
import logging
import os
import time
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

LLAMACPP_BASE_URL = os.environ.get("LLAMACPP_BASE_URL", "http://localhost:8081/v1").rstrip("/")


class LlamaCppBackend(Backend):
    """Backend for local `llama-server` (`llama.cpp`) with native KV prefix caching & timings."""

    def __init__(self, base_url: str | None = None, timeout: float = 120.0, probe_cooldown_s: float = 15.0) -> None:
        resolved = base_url if base_url is not None else os.environ.get("LLAMACPP_BASE_URL", LLAMACPP_BASE_URL)
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout
        self.probe_cooldown_s = probe_cooldown_s
        self._unreachable_until: float = 0.0
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(connect=5.0, read=self.timeout, write=30.0, pool=10.0),
                limits=httpx.Limits(
                    max_keepalive_connections=16,
                    max_connections=32,
                    keepalive_expiry=60.0,
                ),
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def _connection_error(self, e: Exception) -> ConnectionError:
        return ConnectionError(
            f"Cannot reach llama-server at {self.base_url}. "
            f"Start one with `llama-server -hf Qwen/Qwen3-8B-GGUF:Q4_K_M --model-draft-hf Qwen/Qwen3-0.6B-GGUF:Q8_0 "
            f"-fa on -ctk q8_0 -ctv q8_0 --port 8081`: {e}"
        )

    @staticmethod
    def _raise_for_status(response: httpx.Response, model: str) -> None:
        if response.is_success:
            return
        try:
            body = response.json()
            err = body.get("error", body)
            message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        except ValueError:
            message = response.text
        if response.status_code == 404:
            raise ModelNotFoundError(f"Model '{model}' is not loaded in llama-server: {message}")
        raise RuntimeError(f"llama-server returned HTTP {response.status_code}: {message}")

    @staticmethod
    def _build_payload(
        messages: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
        stream: bool,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> dict:
        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
            "cache_prompt": True,  # native llama-server KV-cache prefix reuse
        }
        if stream:
            payload["timings_per_token"] = False
            payload["stream_options"] = {"include_usage": True}
        if stop:
            payload["stop"] = list(stop)
        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}
        elif isinstance(response_format, dict):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "schema", "schema": response_format},
            }
        if tools:
            payload["tools"] = tools
        return payload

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
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self.chat_completion(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            stop=stop,
            response_format=response_format,
        )

    async def stream(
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
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        async for chunk in self.chat_completion_stream(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            think=think,
            stop=stop,
            response_format=response_format,
        ):
            yield chunk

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
        client = await self._get_client()
        payload = self._build_payload(
            messages, model, temperature, max_tokens, stream=False,
            stop=stop, response_format=response_format, tools=tools,
        )
        t0 = time.perf_counter()
        try:
            response = await client.post("/chat/completions", json=payload)
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise TimeoutError(f"llama-server timed out at {self.base_url}: {e}") from e
        self._raise_for_status(response, model)
        self._unreachable_until = 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        data = response.json()

        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        thinking = msg.get("reasoning_content") or None
        tool_calls = msg.get("tool_calls") or None

        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        prompt_eval_ms = timings.get("prompt_ms")
        eval_ms = timings.get("predicted_ms") or (elapsed_ms if completion_tokens else None)

        stats = GenerationStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            finish_reason=choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop"),
            prompt_eval_ms=round(float(prompt_eval_ms), 2) if prompt_eval_ms is not None else None,
            eval_ms=round(float(eval_ms), 2) if eval_ms is not None else None,
        )
        return GenerationResult(text=text, thinking=thinking, tool_calls=tool_calls, stats=stats)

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
        client = await self._get_client()
        payload = self._build_payload(
            messages, model, temperature, max_tokens, stream=True,
            stop=stop, response_format=response_format, tools=tools,
        )
        t_start = time.perf_counter()
        t_first: float | None = None
        prompt_tokens = 0
        completion_tokens = 0
        emitted_chunks = 0
        finish_reason: str | None = None
        server_timings: dict | None = None

        try:
            async with client.stream("POST", "/chat/completions", json=payload) as response:
                if not response.is_success:
                    await response.aread()
                    self._raise_for_status(response, model)
                self._unreachable_until = 0.0
                yield StreamChunk()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[len("data:"):].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        chunk_data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(chunk_data.get("timings"), dict):
                        server_timings = chunk_data["timings"]
                    usage = chunk_data.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                        completion_tokens = int(usage.get("completion_tokens") or completion_tokens)

                    choices = chunk_data.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    delta = ch.get("delta") or {}
                    text = delta.get("content") or ""
                    thinking = delta.get("reasoning_content") or ""
                    tc = delta.get("tool_calls") or None
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]

                    if text or thinking or tc:
                        if t_first is None:
                            t_first = time.perf_counter()
                        emitted_chunks += 1
                        yield StreamChunk(text=text, thinking=thinking, tool_calls=tc)
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise TimeoutError(f"llama-server timed out at {self.base_url}: {e}") from e

        t_end = time.perf_counter()
        if server_timings:
            prompt_tokens = int(server_timings.get("prompt_n") or prompt_tokens)
            completion_tokens = int(server_timings.get("predicted_n") or completion_tokens)
            prompt_eval_ms = (
                round(float(server_timings["prompt_ms"]), 2)
                if server_timings.get("prompt_ms") is not None
                else None
            )
            eval_ms = (
                round(float(server_timings["predicted_ms"]), 2)
                if server_timings.get("predicted_ms") is not None
                else None
            )
        else:
            if completion_tokens == 0 and emitted_chunks > 0:
                completion_tokens = emitted_chunks
            prompt_eval_ms = round((t_first - t_start) * 1000.0, 2) if t_first is not None else None
            eval_ms = round((t_end - t_first) * 1000.0, 2) if t_first is not None and t_end > t_first else None

        yield StreamChunk(
            stats=GenerationStats(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason=finish_reason or "stop",
                prompt_eval_ms=prompt_eval_ms,
                eval_ms=eval_ms,
            )
        )

    async def embed(self, texts: list[str], model: str) -> list[list[float]]:
        if not texts:
            return []
        client = await self._get_client()
        try:
            resp = await client.post("/embeddings", json={"model": model, "input": texts})
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise TimeoutError(f"llama-server embeddings timed out at {self.base_url}: {e}") from e
        self._raise_for_status(resp, model)
        data = resp.json().get("data") or []
        return [item["embedding"] for item in sorted(data, key=lambda d: d.get("index", 0))]

    async def list_models(self) -> list[ModelInfo]:
        if time.monotonic() < self._unreachable_until:
            return []
        try:
            client = await self._get_client()
            resp = await client.get("/models", timeout=1.0)
            if not resp.is_success:
                self._unreachable_until = time.monotonic() + self.probe_cooldown_s
                return []
            self._unreachable_until = 0.0
            items = resp.json().get("data") or []
            return [
                ModelInfo(
                    id=f"llamacpp/{item['id']}" if not str(item["id"]).startswith("llamacpp/") else str(item["id"]),
                    backend="llamacpp",
                    details={"owned_by": item.get("owned_by", "llamacpp")},
                )
                for item in items
                if isinstance(item, dict) and item.get("id")
            ]
        except Exception:
            self._unreachable_until = time.monotonic() + self.probe_cooldown_s
            return []

    async def health_check(self) -> bool:
        if time.monotonic() < self._unreachable_until:
            return False
        try:
            client = await self._get_client()
            resp = await client.get("/models", timeout=1.0)
            ok = resp.is_success
            self._unreachable_until = 0.0 if ok else (time.monotonic() + self.probe_cooldown_s)
            return ok
        except Exception:
            self._unreachable_until = time.monotonic() + self.probe_cooldown_s
            return False
