from __future__ import annotations

import asyncio
import json
import logging
import time

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse

from src.models.schemas import InferenceRequest, InferenceResponse
from src.db.logger import log_request

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["inference"])

# Keep references to in-flight log writes so they are not garbage-collected.
_pending_logs: set[asyncio.Future] = set()


@router.post("/inference", response_model=InferenceResponse)
async def inference(body: InferenceRequest, request: Request) -> InferenceResponse:
    engine = request.app.state.engine
    try:
        result = await engine.infer(
            model=body.model,
            prompt=body.prompt,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            system=body.system,
        )
        await log_request(
            model=body.model,
            backend=result.backend,
            latency_ms=result.latency_ms,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            success=True,
        )
        return result
    except ConnectionError as e:
        await log_request(model=body.model, backend="unknown", latency_ms=0, success=False, error=str(e))
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Inference error")
        await log_request(model=body.model, backend="unknown", latency_ms=0, success=False, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/inference/stream")
async def inference_stream(body: InferenceRequest, request: Request) -> StreamingResponse:
    engine = request.app.state.engine
    backend_name = engine.backend_name_for(body.model)

    async def event_generator():
        start = time.perf_counter()
        ttft_ms: float | None = None
        error: str | None = None
        try:
            async for chunk in engine.stream(
                model=body.model,
                prompt=body.prompt,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                system=body.system,
            ):
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - start) * 1000, 2)
                yield f"data: {json.dumps({'text': chunk})}\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            # Client went away mid-stream. Can't yield any more; just record it.
            error = "client disconnected"
            raise
        except ConnectionError as e:
            error = str(e)
            yield f"data: {json.dumps({'error': error})}\n\n"
        except Exception as e:
            logger.exception("Stream error")
            error = str(e)
            yield f"data: {json.dumps({'error': error})}\n\n"
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            # Shield so the DB write survives the task being cancelled on disconnect.
            log = asyncio.ensure_future(log_request(
                model=body.model,
                backend=backend_name,
                latency_ms=latency_ms,
                success=error is None,
                error=error,
                stream=True,
                ttft_ms=ttft_ms,
            ))
            _pending_logs.add(log)
            log.add_done_callback(_pending_logs.discard)
            try:
                await asyncio.shield(log)
            except asyncio.CancelledError:
                pass
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
