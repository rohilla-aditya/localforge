from __future__ import annotations

import json
import logging
import os
import uuid
from typing import AsyncIterator

import httpx

from src.backends.base import (
    Backend,
    GenerationResult,
    GenerationStats,
    ModelNotFoundError,
    StreamChunk,
)
from src.hardware import get_hardware_tier, get_perf_cores
from src.models.schemas import ModelInfo
from src.tuning import (
    canonicalize_tools,
    estimate_system_keep_tokens,
    estimate_tokens,
    get_model_sampling_profile,
    load_tuning_config,
    recommended_num_batch,
    sticky_num_ctx,
)

logger = logging.getLogger(__name__)

# Overridable so the API can reach Ollama in another container (see docker-compose.yml).
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


class OllamaBackend(Backend):
    """Ollama backend — calls the Ollama REST API at localhost:11434."""

    def __init__(self, base_url: str | None = None, timeout: float = 120.0) -> None:
        resolved = base_url if base_url is not None else os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(connect=10.0, read=self.timeout, write=30.0, pool=10.0),
                limits=httpx.Limits(
                    max_keepalive_connections=20,
                    max_connections=50,
                    keepalive_expiry=60.0,
                ),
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

    def _timeout_error(self, e: Exception) -> TimeoutError:
        logger.error("Ollama timeout error: %s", e)
        return TimeoutError(f"Ollama timed out at {self.base_url}: {e}")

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

    @staticmethod
    def _options(
        temperature: float,
        max_tokens: int,
        extra: dict | None = None,
        stop: list[str] | None = None,
    ) -> dict:
        opts = {
            **(extra or {}),
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        if stop:
            opts["stop"] = list(stop)
        return opts

    async def _complete(self, path: str, payload: dict, extract) -> GenerationResult:
        client = await self._get_client()
        try:
            response = await client.post(path, json={**payload, "stream": False})
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise self._timeout_error(e) from e
        self._raise_for_status(response, payload["model"])
        data = response.json()
        text, thinking, tool_calls = extract(data)
        stats = _stats(data)
        if tool_calls and stats.finish_reason in (None, "stop"):
            stats.finish_reason = "tool_calls"
        return GenerationResult(
            text=text,
            thinking=thinking or None,
            tool_calls=tool_calls,
            stats=stats,
        )

    async def _stream(self, path: str, payload: dict, extract) -> AsyncIterator[StreamChunk]:
        client = await self._get_client()
        saw_tool_calls = False
        try:
            async with client.stream("POST", path, json={**payload, "stream": True}) as response:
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
                    text, thinking, tool_calls = extract(data)
                    if tool_calls:
                        saw_tool_calls = True
                    if text or thinking or tool_calls:
                        yield StreamChunk(text=text, thinking=thinking, tool_calls=tool_calls)
                    if data.get("done"):
                        stats = _stats(data)
                        if saw_tool_calls and stats.finish_reason in (None, "stop"):
                            stats.finish_reason = "tool_calls"
                        yield StreamChunk(stats=stats)
                        return
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise self._timeout_error(e) from e

    # ------------------------------------------------------------------
    # Backend interface (/api/generate)
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_tuning(
        payload: dict,
        model: str,
        *,
        messages: list[dict] | None = None,
        prompt: str | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> dict:
        """Apply opt-in runtime tuning (keep_alive, bucketed num_ctx, family sampling defaults)."""
        cfg = load_tuning_config()
        keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE") or cfg.get("default_keep_alive")
        if keep_alive and "keep_alive" not in payload:
            payload["keep_alive"] = keep_alive

        auto_ctx = os.environ.get("LOCALFORGE_AUTO_CTX") == "1" or bool(cfg.get("bucket_ctx_enabled"))
        opts = payload.setdefault("options", {})
        if auto_ctx and "num_ctx" not in opts:
            tier = cfg.get("tier") or get_hardware_tier()
            est = estimate_tokens(messages=messages, prompt=prompt, system=system)
            opts["num_ctx"] = sticky_num_ctx(model, est, max_tokens=max_tokens, tier=tier)

        num_batch = cfg.get("num_batch")
        if num_batch is None and cfg.get("bucket_ctx_enabled"):
            num_batch = recommended_num_batch(cfg.get("tier") or get_hardware_tier())
        if num_batch and "num_batch" not in opts:
            opts["num_batch"] = int(num_batch)

        if cfg.get("pin_perf_cores") and "num_thread" not in opts:
            p_cores = cfg.get("num_thread") or get_perf_cores()
            if p_cores:
                opts["num_thread"] = int(p_cores)

        if auto_ctx and "num_keep" not in opts:
            keep = estimate_system_keep_tokens(messages=messages, system=system)
            if keep:
                opts["num_keep"] = keep

        if payload.get("tools"):
            payload["tools"] = canonicalize_tools(payload["tools"])

        if cfg.get("apply_sampling_profiles"):
            profile = get_model_sampling_profile(model)
            for key in ("top_p", "top_k", "repeat_penalty"):
                if key in profile and key not in opts:
                    opts[key] = profile[key]
        return payload

    def _generate_payload(
        self,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        system: str | None,
        think: bool | None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> dict:
        payload: dict = {
            "model": model,
            "prompt": prompt,
            "options": self._options(temperature, max_tokens, stop=stop),
        }
        if system:
            payload["system"] = system
        if think is not None:
            payload["think"] = think
        if response_format is not None:
            payload["format"] = response_format
        return self._apply_tuning(payload, model, prompt=prompt, system=system, max_tokens=max_tokens)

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
        payload = self._generate_payload(
            prompt, model, temperature, max_tokens, system, think, stop=stop, response_format=response_format
        )
        return await self._complete("/api/generate", payload, _generate_parts)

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
        payload = self._generate_payload(
            prompt, model, temperature, max_tokens, system, think, stop=stop, response_format=response_format
        )
        async for chunk in self._stream("/api/generate", payload, _generate_parts):
            yield chunk

    async def embed(
        self,
        texts: list[str],
        model: str = "nomic-embed-text",
    ) -> list[list[float]]:
        if not texts:
            return []
        client = await self._get_client()
        try:
            response = await client.post("/api/embed", json={"model": model, "input": texts})
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise self._timeout_error(e) from e

        # Fall back to legacy /api/embeddings for older Ollama daemons that don't expose /api/embed.
        if response.status_code == 404 and "page not found" in response.text.lower():
            return await self._embed_legacy(client, texts, model)

        self._raise_for_status(response, model)
        return response.json()["embeddings"]

    async def _embed_legacy(
        self, client: httpx.AsyncClient, texts: list[str], model: str
    ) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for text in texts:
            try:
                response = await client.post("/api/embeddings", json={"model": model, "prompt": text})
            except httpx.ConnectError as e:
                raise self._connection_error(e) from e
            except httpx.TimeoutException as e:
                raise self._timeout_error(e) from e
            self._raise_for_status(response, model)
            embeddings.append(response.json()["embedding"])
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
        except (httpx.ConnectError, httpx.HTTPStatusError, httpx.TimeoutException):
            return []

    async def health_check(self) -> bool:
        client = await self._get_client()
        try:
            response = await client.get("/", timeout=5.0)
            return response.status_code == 200
        except Exception:
            return False

    async def list_running_models(self) -> list[dict]:
        """Query Ollama /api/ps for currently loaded models and their RAM/VRAM allocation."""
        client = await self._get_client()
        try:
            response = await client.get("/api/ps", timeout=5.0)
            response.raise_for_status()
            data = response.json()
        except Exception:
            return []
        running = []
        for m in data.get("models", []):
            size = m.get("size") or 0
            vram = m.get("size_vram") or 0
            gpu_pct = round((vram / size) * 100, 1) if size else 0.0
            running.append({
                "name": m.get("name", ""),
                "size_gb": round(size / (1024**3), 2),
                "vram_gb": round(vram / (1024**3), 2),
                "gpu_percent": gpu_pct,
                "expires_at": m.get("expires_at"),
            })
        return running

    async def pull_model_stream(self, model: str, insecure: bool = False) -> AsyncIterator[dict]:
        """Pull a model from the Ollama registry and yield structured progress dicts."""
        client = await self._get_client()
        payload = {"name": model, "insecure": insecure, "stream": True}
        logger.info("Pulling model '%s' from Ollama registry…", model)
        try:
            async with client.stream(
                "POST", "/api/pull", json=payload,
                timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0),
            ) as response:
                self._raise_for_status(response, model)
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in data:
                        raise RuntimeError(f"Ollama pull error: {data['error']}")
                    total = data.get("total")
                    completed = data.get("completed")
                    percent = (
                        round((completed / total) * 100, 1)
                        if isinstance(total, (int, float)) and total > 0 and isinstance(completed, (int, float))
                        else None
                    )
                    yield {
                        "status": data.get("status", ""),
                        "digest": data.get("digest"),
                        "completed": completed,
                        "total": total,
                        "percent": percent,
                    }
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise self._timeout_error(e) from e

    async def pull_model(self, model: str, insecure: bool = False) -> None:
        """Pull a model from the Ollama registry. Streams progress logs."""
        async for ev in self.pull_model_stream(model, insecure=insecure):
            if ev.get("status"):
                logger.info("[pull] %s", ev["status"])

    async def unload_model(self, model: str) -> None:
        """Ask Ollama to immediately evict a loaded model from RAM/VRAM (keep_alive=0)."""
        client = await self._get_client()
        try:
            response = await client.post("/api/generate", json={"model": model, "keep_alive": 0})
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise self._timeout_error(e) from e
        self._raise_for_status(response, model)

    async def delete_model(self, model: str) -> None:
        """Remove a downloaded model from local Ollama storage to reclaim disk space."""
        client = await self._get_client()
        try:
            response = await client.request("DELETE", "/api/delete", json={"name": model})
        except httpx.ConnectError as e:
            raise self._connection_error(e) from e
        except httpx.TimeoutException as e:
            raise self._timeout_error(e) from e
        self._raise_for_status(response, model)

    # ------------------------------------------------------------------
    # Chat API (/api/chat) — preferred for Gemma 4 and instruction-tuned models
    # ------------------------------------------------------------------

    @staticmethod
    def _chat_payload(
        messages: list[dict],
        model: str,
        options: dict | None,
        system: str | None,
        think: bool | None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> dict:
        all_messages = [{"role": "system", "content": system}] if system else []
        all_messages.extend(_to_ollama_message(m) for m in messages)
        payload: dict = {"model": model, "messages": all_messages, "options": options or {}}
        if think is not None:
            payload["think"] = think
        if response_format is not None:
            payload["format"] = response_format
        if tools:
            payload["tools"] = tools
        max_tokens = int((options or {}).get("num_predict", 4096))
        return OllamaBackend._apply_tuning(
            payload, model, messages=all_messages, system=None, max_tokens=max_tokens
        )

    async def chat_generate(
        self,
        messages: list[dict],
        model: str,
        options: dict | None = None,
        system: str | None = None,
        think: bool | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> GenerationResult:
        payload = self._chat_payload(
            messages, model, options, system, think, response_format=response_format, tools=tools
        )
        return await self._complete("/api/chat", payload, _chat_parts)

    async def chat_stream(
        self,
        messages: list[dict],
        model: str,
        options: dict | None = None,
        system: str | None = None,
        think: bool | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        payload = self._chat_payload(
            messages, model, options, system, think, response_format=response_format, tools=tools
        )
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
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> GenerationResult:
        return await self.chat_generate(
            messages,
            model,
            self._options(temperature, max_tokens, stop=stop),
            None,
            think,
            response_format=response_format,
            tools=tools,
        )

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
        async for chunk in self.chat_stream(
            messages,
            model,
            self._options(temperature, max_tokens, stop=stop),
            None,
            think,
            response_format=response_format,
            tools=tools,
        ):
            yield chunk


# ── Ollama request/response translation ──────────────────────────────────────

def _to_ollama_message(message: dict) -> dict:
    """Convert an OpenAI-style chat message into the shape Ollama's /api/chat expects."""
    out: dict = {"role": message["role"], "content": message.get("content", "")}
    if message.get("tool_calls"):
        ollama_calls = []
        for tc in message["tool_calls"]:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed_args = {}
            else:
                parsed_args = raw_args
            ollama_calls.append({
                "function": {"name": fn.get("name", ""), "arguments": parsed_args}
            })
        out["tool_calls"] = ollama_calls
    if message.get("name") and message["role"] == "tool":
        out["tool_name"] = message["name"]
    return out


def _normalize_tool_calls(raw_calls: list[dict] | None) -> list[dict] | None:
    """Normalize Ollama tool_calls into OpenAI's wire format (stringified JSON arguments + call IDs)."""
    if not raw_calls:
        return None
    normalized = []
    for tc in raw_calls:
        fn = tc.get("function") or {}
        args = fn.get("arguments", {})
        args_str = args if isinstance(args, str) else json.dumps(args)
        normalized.append({
            "id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": fn.get("name", ""),
                "arguments": args_str,
            },
        })
    return normalized


def _ns_to_ms(value) -> float | None:
    return round(value / 1e6, 2) if isinstance(value, (int, float)) else None


def _stats(data: dict) -> GenerationStats:
    """Ollama's final message carries real token counts and nanosecond timings."""
    return GenerationStats(
        prompt_tokens=data.get("prompt_eval_count") or 0,
        completion_tokens=data.get("eval_count") or 0,
        finish_reason=data.get("done_reason"),
        load_ms=_ns_to_ms(data.get("load_duration")),
        prompt_eval_ms=_ns_to_ms(data.get("prompt_eval_duration")),
        eval_ms=_ns_to_ms(data.get("eval_duration")),
    )


def _generate_parts(data: dict) -> tuple[str, str, list[dict] | None]:
    return data.get("response", ""), data.get("thinking") or "", None


def _chat_parts(data: dict) -> tuple[str, str, list[dict] | None]:
    message = data.get("message") or {}
    return (
        message.get("content", ""),
        message.get("thinking") or "",
        _normalize_tool_calls(message.get("tool_calls")),
    )
