from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse

from src.backends.base import ModelNotFoundError, UnsupportedFeatureError
from src.models.schemas import InferenceRequest, InferenceResponse, UsageInfo

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["inference"])

# Logging happens in RequestLogMiddleware (src/api/request_log.py); routes don't log.


def http_error(e: Exception) -> HTTPException:
    """Map backend failures to HTTP status codes. Shared by all generation routes."""
    if isinstance(e, UnsupportedFeatureError):
        return HTTPException(status_code=400, detail=str(e))
    if isinstance(e, ModelNotFoundError):
        return HTTPException(status_code=404, detail=str(e))
    if isinstance(e, ConnectionError):
        return HTTPException(status_code=503, detail=str(e))
    if isinstance(e, TimeoutError):
        return HTTPException(status_code=504, detail=str(e))
    logger.exception("Inference error")
    return HTTPException(status_code=500, detail=str(e))


@router.post("/inference", response_model=InferenceResponse)
async def inference(body: InferenceRequest, request: Request) -> InferenceResponse:
    engine = request.app.state.engine
    try:
        return await engine.infer(
            model=body.model,
            prompt=body.prompt,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            system=body.system,
            think=body.think,
        )
    except Exception as e:
        raise http_error(e) from e


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@router.post("/inference/stream")
async def inference_stream(body: InferenceRequest, request: Request) -> StreamingResponse:
    """
    Server-sent events, in order:
      data: {"thinking": "..."}   reasoning tokens (thinking models; may be many)
      data: {"text": "..."}       answer tokens
      data: {"done": true, "finish_reason": ..., "usage": {...}, "timings": {...}}
      data: {"error": "..."}      instead of the done event, if generation fails
      data: [DONE]
    """
    engine = request.app.state.engine

    async def event_generator():
        try:
            async for chunk in engine.stream(
                model=body.model,
                prompt=body.prompt,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                system=body.system,
                think=body.think,
            ):
                if chunk.thinking:
                    yield _sse({"thinking": chunk.thinking})
                if chunk.text:
                    yield _sse({"text": chunk.text})
                if chunk.stats is not None:
                    s = chunk.stats
                    usage = UsageInfo(
                        prompt_tokens=s.prompt_tokens,
                        completion_tokens=s.completion_tokens,
                        total_tokens=s.prompt_tokens + s.completion_tokens,
                    )
                    yield _sse({
                        "done": True,
                        "finish_reason": s.finish_reason,
                        "usage": usage.model_dump(),
                        "timings": {
                            "load_ms": s.load_ms,
                            "prompt_eval_ms": s.prompt_eval_ms,
                            "eval_ms": s.eval_ms,
                            "decode_tps": s.decode_tps,
                        },
                    })
        except Exception as e:
            # The engine already recorded the error on the request trace.
            if not isinstance(e, (ConnectionError, ModelNotFoundError)):
                logger.exception("Stream error")
            yield _sse({"error": str(e)})
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
