"""
OpenAI-compatible Chat Completions: POST /v1/chat/completions.

Lets OpenAI SDKs and tools use localforge by changing only the base URL:

    OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

Everything is checked before the response starts, so a bad request, a model that isn't
pulled, or Ollama being down comes back as a real HTTP status with an OpenAI-style error
body, even when streaming. Only failures after generation has started arrive in-stream.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from src.api.request_log import current_trace
from src.backends.base import GenerationStats, ModelNotFoundError, StreamChunk
from src.engine.engine import _timings
from src.models.openai import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionRequest,
    ChatMessage,
    Choice,
    Usage,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["openai"])

PREFIX = "/v1/chat/"
DEFAULT_MAX_TOKENS = 4096  # generous because thinking tokens count against it


# ── Errors ──────────────────────────────────────────────────────────────────

class OpenAIError(Exception):
    """Rendered as {"error": {"message", "type", "param", "code"}}, like the OpenAI API."""

    def __init__(self, status: int, message: str, *, type: str = "invalid_request_error",
                 param: str | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status, self.message, self.type, self.param, self.code = status, message, type, param, code

    def body(self) -> dict:
        return {"error": {"message": self.message, "type": self.type, "param": self.param, "code": self.code}}


def backend_error(e: Exception) -> OpenAIError:
    if isinstance(e, ModelNotFoundError):
        return OpenAIError(404, str(e), param="model", code="model_not_found")
    if isinstance(e, ConnectionError):
        return OpenAIError(503, str(e), type="server_error", code="backend_unavailable")
    logger.exception("Chat completion error")
    return OpenAIError(500, str(e), type="server_error")


def _record(message: str) -> None:
    trace = current_trace()
    if trace is not None:
        trace.fail(message)  # so rejected requests have their reason in the request log


async def openai_error_handler(request: Request, exc: OpenAIError) -> JSONResponse:
    _record(exc.message)
    return JSONResponse(exc.body(), status_code=exc.status)


async def validation_error_handler(request: Request, exc: RequestValidationError):
    """OpenAI-style 400 for chat routes; FastAPI's default 422 everywhere else."""
    if not request.url.path.startswith(PREFIX):
        return await request_validation_exception_handler(request, exc)
    first = exc.errors()[0]
    loc = [str(p) for p in first.get("loc", ()) if p != "body"]
    message = f"{'.'.join(loc)}: {first.get('msg')}" if loc else str(first.get("msg"))
    _record(message)
    return JSONResponse(OpenAIError(400, message, param=".".join(loc) or None).body(), status_code=400)


# ── Request checks ──────────────────────────────────────────────────────────

def _text(message: ChatMessage, index: int) -> str:
    if message.content is None:
        return ""
    if isinstance(message.content, str):
        return message.content
    parts = []
    for part in message.content:
        if part.type != "text":
            raise OpenAIError(400, f"Content type '{part.type}' is not supported; only text is.",
                              param=f"messages.{index}.content", code="unsupported_content")
        parts.append(part.text or "")
    return "".join(parts)


def _messages(body: ChatCompletionRequest) -> list[dict]:
    out = []
    for i, m in enumerate(body.messages):
        if m.role == "tool":
            raise OpenAIError(400, "Tool messages are not supported.", param=f"messages.{i}.role", code="unsupported")
        role = "system" if m.role == "developer" else m.role
        out.append({"role": role, "content": _text(m, i)})
    return out


def _check_supported(body: ChatCompletionRequest) -> None:
    if body.n != 1:
        raise OpenAIError(400, "Only n=1 is supported.", param="n", code="unsupported")
    if body.tools:
        raise OpenAIError(400, "Tool calling is not supported yet.", param="tools", code="unsupported")
    if body.response_format and body.response_format.get("type", "text") != "text":
        raise OpenAIError(400, "Only the 'text' response format is supported.", param="response_format", code="unsupported")


def _think(body: ChatCompletionRequest) -> bool | None:
    if body.think is not None:
        return body.think
    if body.reasoning_effort is not None:
        return body.reasoning_effort != "none"
    return None


def _finish_reason(stats: GenerationStats | None) -> str:
    return "length" if stats is not None and stats.finish_reason == "length" else "stop"


def _usage(stats: GenerationStats) -> Usage:
    return Usage(
        prompt_tokens=stats.prompt_tokens,
        completion_tokens=stats.completion_tokens,
        total_tokens=stats.prompt_tokens + stats.completion_tokens,
    )


# ── Route ───────────────────────────────────────────────────────────────────

@router.post("/chat/completions", response_model=ChatCompletion, response_model_exclude_none=True)
async def chat_completions(body: ChatCompletionRequest, request: Request):
    engine = request.app.state.engine
    trace = current_trace()
    if trace is not None:  # log the model even if the request is rejected below
        trace.resolved(body.model, engine.backend_name_for(body.model))
    _check_supported(body)
    args = dict(
        model=body.model,
        messages=_messages(body),
        temperature=0.7 if body.temperature is None else body.temperature,
        max_tokens=body.max_completion_tokens or body.max_tokens or DEFAULT_MAX_TOKENS,
        think=_think(body),
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    if not body.stream:
        try:
            result = await engine.chat(**args)
        except Exception as e:
            raise backend_error(e) from e
        timings = _timings(result.stats)
        return ChatCompletion(
            id=completion_id,
            created=created,
            model=body.model,
            choices=[Choice(
                message=AssistantMessage(content=result.text, reasoning_content=result.thinking),
                finish_reason=_finish_reason(result.stats),
            )],
            usage=_usage(result.stats),
            timings=timings.model_dump() if timings else None,
        )

    # Wait until the backend accepts the request (Ollama yields an empty chunk once it has
    # the model), so errors become HTTP statuses rather than events in a 200 stream.
    chunks = engine.chat_stream(**args)
    try:
        first = await anext(chunks)
    except StopAsyncIteration:
        first = StreamChunk()
    except Exception as e:
        raise backend_error(e) from e

    include_usage = bool(body.stream_options and body.stream_options.include_usage)
    events = _stream_events(chunks, first, completion_id, created, body.model, include_usage)
    return StreamingResponse(events, media_type="text/event-stream")


def _sse(payload: dict | str) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


async def _stream_events(
    chunks: AsyncIterator[StreamChunk], first: StreamChunk,
    completion_id: str, created: int, model: str, include_usage: bool,
) -> AsyncIterator[str]:
    def event(delta: dict, finish_reason: str | None = None) -> str:
        return _sse({
            "id": completion_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        })

    def deltas(chunk: StreamChunk):
        if chunk.thinking:
            yield event({"reasoning_content": chunk.thinking})
        if chunk.text:
            yield event({"content": chunk.text})

    stats = first.stats
    try:
        yield event({"role": "assistant", "content": ""})
        for e in deltas(first):
            yield e
        async for chunk in chunks:
            for e in deltas(chunk):
                yield e
            if chunk.stats is not None:
                stats = chunk.stats
    except Exception as e:
        # Generation failed after the 200 was sent; the engine recorded it on the request trace.
        if not isinstance(e, (ConnectionError, ModelNotFoundError)):
            logger.exception("Chat stream error")
        yield _sse({"error": {"message": str(e), "type": "server_error", "param": None, "code": None}})
        yield _sse("[DONE]")
        return
    finally:
        await chunks.aclose()  # stops generation in the backend if the client went away

    yield event({}, _finish_reason(stats))
    if include_usage and stats is not None:
        yield _sse({
            "id": completion_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [], "usage": _usage(stats).model_dump(),
        })
    yield _sse("[DONE]")
