"""
OpenAI-compatible endpoints: POST /v1/chat/completions and POST /v1/embeddings.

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
from src.backends.base import (
    GenerationStats,
    ModelNotFoundError,
    StreamChunk,
    UnsupportedFeatureError,
)
from src.engine.cache import clone_cached_result, make_chat_cache_key
from src.engine.engine import _timings
from src.engine.repair import heal_structured_output, heal_tool_calls
from src.engine.verified import VERIFIED_MODES, run_verified_chat
from src.models.openai import (
    AssistantMessage,
    ChatCompletion,
    ChatCompletionRequest,
    ChatMessage,
    Choice,
    EmbeddingData,
    EmbeddingUsage,
    OpenAIEmbeddingRequest,
    OpenAIEmbeddingResponse,
    ToolCall,
    Usage,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["openai"])

OPENAI_PREFIXES = ("/v1/chat/", "/v1/embeddings")
DEFAULT_MAX_TOKENS = 4096  # generous because thinking tokens count against it
MAX_STOP_SEQUENCES = 4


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
    if isinstance(e, UnsupportedFeatureError):
        return OpenAIError(400, str(e), code="unsupported")
    if isinstance(e, ModelNotFoundError):
        return OpenAIError(404, str(e), param="model", code="model_not_found")
    if isinstance(e, ConnectionError):
        return OpenAIError(503, str(e), type="server_error", code="backend_unavailable")
    if isinstance(e, TimeoutError):
        return OpenAIError(504, str(e), type="server_error", code="backend_timeout")
    logger.exception("OpenAI-compatible endpoint error")
    return OpenAIError(500, str(e), type="server_error")


def _record(message: str) -> None:
    trace = current_trace()
    if trace is not None:
        trace.fail(message)  # so rejected requests have their reason in the request log


async def openai_error_handler(request: Request, exc: OpenAIError) -> JSONResponse:
    _record(exc.message)
    return JSONResponse(exc.body(), status_code=exc.status)


async def validation_error_handler(request: Request, exc: RequestValidationError):
    """OpenAI-style 400 for OpenAI-compatible routes; FastAPI's default 422 everywhere else."""
    if not request.url.path.startswith(OPENAI_PREFIXES):
        return await request_validation_exception_handler(request, exc)
    first = exc.errors()[0]
    loc = [str(p) for p in first.get("loc", ()) if p != "body"]
    message = f"{'.'.join(loc)}: {first.get('msg')}" if loc else str(first.get("msg"))
    _record(message)
    return JSONResponse(OpenAIError(400, message, param=".".join(loc) or None).body(), status_code=400)


# ── Request checks & translation ────────────────────────────────────────────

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
        role = "system" if m.role == "developer" else m.role
        msg: dict = {"role": role, "content": _text(m, i)}
        if role == "assistant" and m.tool_calls:
            msg["tool_calls"] = [tc.model_dump() for tc in m.tool_calls]
        if role == "tool":
            if m.tool_call_id:
                msg["tool_call_id"] = m.tool_call_id
            if m.name:
                msg["name"] = m.name
        out.append(msg)
    return out


def _stop(body: ChatCompletionRequest) -> list[str] | None:
    if body.stop is None:
        return None
    stops = [body.stop] if isinstance(body.stop, str) else list(body.stop)
    if len(stops) > MAX_STOP_SEQUENCES:
        raise OpenAIError(400, f"At most {MAX_STOP_SEQUENCES} stop sequences are supported.",
                          param="stop", code="invalid_value")
    stops = [s for s in stops if s]
    return stops or None


def _response_format(body: ChatCompletionRequest) -> str | dict | None:
    rf = body.response_format
    if not rf:
        return None
    rf_type = rf.get("type", "text")
    if rf_type == "text":
        return None
    if rf_type == "json_object":
        return "json"
    if rf_type == "json_schema":
        js = rf.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else None
        if not isinstance(schema, dict) or not schema:
            raise OpenAIError(
                400,
                "response_format.json_schema.schema must be a non-empty JSON Schema object.",
                param="response_format",
                code="invalid_value",
            )
        return schema
    raise OpenAIError(
        400,
        f"Response format '{rf_type}' is not supported; use 'text', 'json_object', or 'json_schema'.",
        param="response_format",
        code="unsupported",
    )


def _tools(body: ChatCompletionRequest) -> list[dict] | None:
    if body.tool_choice is not None and body.tool_choice not in ("auto", "none"):
        raise OpenAIError(
            400,
            "Only tool_choice 'auto' and 'none' are supported.",
            param="tool_choice",
            code="unsupported",
        )
    if body.tool_choice == "none" or not body.tools:
        return None
    for i, tool in enumerate(body.tools):
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict) or not tool["function"].get("name"):
            raise OpenAIError(
                400,
                "Each tool must have type='function' and a function object with a 'name'.",
                param=f"tools.{i}",
                code="invalid_value",
            )
    return body.tools


def _check_supported(body: ChatCompletionRequest) -> None:
    if body.n != 1:
        raise OpenAIError(400, "Only n=1 is supported.", param="n", code="unsupported")


def _think(body: ChatCompletionRequest) -> bool | None:
    if body.think is not None:
        return body.think
    if body.reasoning_effort is not None:
        return body.reasoning_effort != "none"
    return None


def _finish_reason(stats: GenerationStats | None, has_tool_calls: bool = False) -> str:
    if has_tool_calls or (stats is not None and stats.finish_reason == "tool_calls"):
        return "tool_calls"
    return "length" if stats is not None and stats.finish_reason == "length" else "stop"


def _usage(stats: GenerationStats) -> Usage:
    return Usage(
        prompt_tokens=stats.prompt_tokens,
        completion_tokens=stats.completion_tokens,
        total_tokens=stats.prompt_tokens + stats.completion_tokens,
    )


# ── Chat Completions route ──────────────────────────────────────────────────

@router.post("/chat/completions", response_model=ChatCompletion, response_model_exclude_none=True)
async def chat_completions(body: ChatCompletionRequest, request: Request):
    engine = request.app.state.engine
    raw_model = (body.model or "").strip()
    lower_model = raw_model.lower()
    hdr_quality = (request.headers.get("x-localforge-quality") or "").strip().lower()
    quality_mode: str | None = None
    if lower_model in VERIFIED_MODES:
        quality_mode = lower_model
        resolve_target = "code" if quality_mode == "code-verified" else "general"
    else:
        if hdr_quality in VERIFIED_MODES:
            quality_mode = hdr_quality
        resolve_target = raw_model

    trace = current_trace()
    resolved_model: str
    if resolve_target.lower() != "smart":
        resolved_model = await engine.resolve_model(resolve_target)
        if trace is not None:  # log the model even if the request is rejected below
            trace.resolved(resolved_model, engine.backend_name_for(resolved_model))

    _check_supported(body)
    messages = _messages(body)
    rf = _response_format(body)
    tools = _tools(body)

    if resolve_target.lower() == "smart":
        resolved_model = await engine.resolve_model(
            resolve_target,
            messages=messages,
            has_tools=bool(tools),
            has_json_schema=isinstance(rf, dict),
        )
        if trace is not None:
            trace.resolved(resolved_model, engine.backend_name_for(resolved_model))

    explicit_think = _think(body)
    effective_think = explicit_think
    adaptive_think_applied = False
    if effective_think is None and resolve_target.lower() == "smart":
        rec_think = getattr(engine, "last_recommended_think", None)
        if isinstance(rec_think, bool):
            effective_think = rec_think
            adaptive_think_applied = True

    args = dict(
        model=resolved_model,
        messages=messages,
        temperature=0.7 if body.temperature is None else body.temperature,
        max_tokens=body.max_completion_tokens or body.max_tokens or DEFAULT_MAX_TOKENS,
        think=effective_think,
        stop=_stop(body),
        response_format=rf,
        tools=tools,
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    repair_enabled = (request.headers.get("x-localforge-repair") or "true").strip().lower() != "false"

    if not body.stream:
        verification_badge: str | None = None
        cache_status: str | None = None
        cache_ctrl = (request.headers.get("cache-control") or "").lower()
        cache_obj = getattr(engine, "response_cache", None)
        cacheable = (
            cache_obj is not None
            and args["temperature"] <= 0.05
            and quality_mode is None
            and "no-cache" not in cache_ctrl
            and "no-store" not in cache_ctrl
        )
        cache_key = (
            make_chat_cache_key(
                model=resolved_model,
                messages=args["messages"],
                temperature=args["temperature"],
                max_tokens=args["max_tokens"],
                think=args["think"],
                stop=args["stop"],
                response_format=args["response_format"],
                tools=args["tools"],
            )
            if cacheable
            else None
        )
        cached_hit = cache_obj.get(cache_key) if cache_key is not None else None

        try:
            if cached_hit is not None:
                result = clone_cached_result(cached_hit)
                cache_status = "HIT"
                if trace is not None:
                    trace.stats = result.stats
            else:
                if cache_key is not None:
                    cache_status = "MISS"
                if quality_mode:
                    result, verification_badge = await run_verified_chat(engine, args, mode=quality_mode)
                else:
                    result = await engine.chat(**args)
                if repair_enabled and rf is not None:
                    result, rf_badge = await heal_structured_output(engine, args, result, rf)
                    verification_badge = rf_badge or verification_badge
                if repair_enabled and tools and result.tool_calls:
                    result, tc_badge = await heal_tool_calls(engine, args, result, tools)
                    verification_badge = tc_badge or verification_badge
                if cache_key is not None and not result.tool_calls:
                    cache_obj.set(cache_key, result)
        except Exception as e:
            raise backend_error(e) from e
        timings = _timings(result.stats)
        parsed_tool_calls = [ToolCall(**tc) for tc in result.tool_calls] if result.tool_calls else None
        comp = ChatCompletion(
            id=completion_id,
            created=created,
            model=resolved_model,
            choices=[Choice(
                message=AssistantMessage(
                    content=result.text,
                    reasoning_content=result.thinking,
                    tool_calls=parsed_tool_calls,
                ),
                finish_reason=_finish_reason(result.stats, has_tool_calls=bool(parsed_tool_calls)),
            )],
            usage=_usage(result.stats),
            timings=timings.model_dump() if timings else None,
        )
        headers = {"X-Localforge-Resolved-Model": resolved_model}
        if verification_badge:
            headers["X-Localforge-Verification"] = verification_badge
        if cache_status:
            headers["X-Localforge-Cache"] = cache_status
        if getattr(engine, "last_route_reason", None):
            headers["X-Localforge-Route"] = str(engine.last_route_reason)
        if adaptive_think_applied:
            headers["X-Localforge-Think"] = "on" if effective_think else "off"
        q_wait = getattr(engine, "last_queue_wait_ms", 0.0)
        if isinstance(q_wait, (int, float)) and q_wait > 0:
            headers["X-Localforge-Queue-Wait-Ms"] = f"{q_wait:.2f}"
        return JSONResponse(comp.model_dump(exclude_none=True), headers=headers)

    include_usage = bool(body.stream_options and body.stream_options.include_usage)
    if quality_mode:
        try:
            result, verification_badge = await run_verified_chat(engine, args, mode=quality_mode)
            if repair_enabled and rf is not None:
                result, rf_badge = await heal_structured_output(engine, args, result, rf)
                verification_badge = rf_badge or verification_badge
        except Exception as e:
            raise backend_error(e) from e

        async def _verified_stream_chunks() -> AsyncIterator[StreamChunk]:
            yield StreamChunk(text=result.text, thinking=result.thinking or "", tool_calls=result.tool_calls)
            yield StreamChunk(stats=result.stats)

        v_chunks = _verified_stream_chunks()
        first_v = await anext(v_chunks)
        headers = {
            "X-Localforge-Resolved-Model": resolved_model,
            "X-Localforge-Verification": verification_badge,
        }
        return StreamingResponse(
            _stream_events(v_chunks, first_v, completion_id, created, resolved_model, include_usage),
            media_type="text/event-stream",
            headers=headers,
        )

    # Wait until the backend accepts the request (Ollama yields an empty chunk once it has
    # the model), so errors become HTTP statuses rather than events in a 200 stream.
    chunks = engine.chat_stream(**args)
    try:
        first = await anext(chunks)
    except StopAsyncIteration:
        first = StreamChunk()
    except Exception as e:
        await chunks.aclose()
        raise backend_error(e) from e
    except BaseException:
        await chunks.aclose()
        raise

    events = _stream_events(chunks, first, completion_id, created, resolved_model, include_usage)
    headers = {"X-Localforge-Resolved-Model": resolved_model}
    if getattr(engine, "last_route_reason", None):
        headers["X-Localforge-Route"] = str(engine.last_route_reason)
    if adaptive_think_applied:
        headers["X-Localforge-Think"] = "on" if effective_think else "off"
    return StreamingResponse(events, media_type="text/event-stream", headers=headers)


def _sse(payload: dict | str) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload, separators=(',', ':'))}\n\n"


async def _stream_events(
    chunks: AsyncIterator[StreamChunk], first: StreamChunk,
    completion_id: str, created: int, model: str, include_usage: bool,
) -> AsyncIterator[str]:
    # Pre-serialize the invariant SSE JSON prefix once per stream to cut per-token CPU overhead at 100-250 tok/s.
    envelope_prefix = (
        f'data: {{"id":{json.dumps(completion_id)},"object":"chat.completion.chunk",'
        f'"created":{created},"model":{json.dumps(model)},"choices":[{{"index":0,"delta":'
    )

    def event(delta: dict, finish_reason: str | None = None) -> str:
        delta_s = json.dumps(delta, separators=(",", ":"))
        fr_s = "null" if finish_reason is None else json.dumps(finish_reason)
        return f'{envelope_prefix}{delta_s},"finish_reason":{fr_s}}}]}}\n\n'

    tool_call_index = 0
    saw_tool_calls = False

    def deltas(chunk: StreamChunk):
        nonlocal tool_call_index, saw_tool_calls
        if chunk.thinking:
            yield event({"reasoning_content": chunk.thinking})
        if chunk.text:
            yield event({"content": chunk.text})
        if chunk.tool_calls:
            saw_tool_calls = True
            indexed = []
            for tc in chunk.tool_calls:
                indexed.append({
                    "index": tool_call_index,
                    "id": tc["id"],
                    "type": tc.get("type", "function"),
                    "function": tc["function"],
                })
                tool_call_index += 1
            yield event({"tool_calls": indexed})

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

    yield event({}, _finish_reason(stats, has_tool_calls=saw_tool_calls))
    if include_usage and stats is not None:
        yield _sse({
            "id": completion_id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [], "usage": _usage(stats).model_dump(),
        })
    yield _sse("[DONE]")


# ── Embeddings route ────────────────────────────────────────────────────────

@router.post("/embeddings", response_model=OpenAIEmbeddingResponse)
async def create_embeddings(body: OpenAIEmbeddingRequest, request: Request) -> OpenAIEmbeddingResponse:
    engine = request.app.state.engine
    raw_model = body.model.strip()
    if raw_model.lower() in ("embed", "auto") and hasattr(engine, "resolve_model"):
        raw_model = await engine.resolve_model("embed")
    routed_model = raw_model
    if not routed_model.startswith(("hf/", "huggingface/", "ollama/")):
        routed_model = f"hf/{routed_model}"

    trace = current_trace()
    if trace is not None:
        trace.resolved(body.model, engine.backend_name_for(routed_model))

    if body.encoding_format != "float":
        raise OpenAIError(
            400,
            "Only encoding_format='float' is supported.",
            param="encoding_format",
            code="unsupported",
        )

    texts = [body.input] if isinstance(body.input, str) else list(body.input)
    if not texts:
        raise OpenAIError(400, "input must contain at least one string.", param="input", code="invalid_value")

    try:
        vectors = await engine.embed(texts=texts, model=routed_model)
    except Exception as e:
        raise backend_error(e) from e

    # Restore caller's model name on the trace (engine.embed sets the routed_model with hf/ prefix).
    if trace is not None:
        trace.model = body.model

    return OpenAIEmbeddingResponse(
        data=[EmbeddingData(index=i, embedding=vec) for i, vec in enumerate(vectors)],
        model=body.model,
        usage=EmbeddingUsage(),
    )
