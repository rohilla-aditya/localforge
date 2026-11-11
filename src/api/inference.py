from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse

from src.models.schemas import InferenceRequest, InferenceResponse
from src.db.logger import log_request

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["inference"])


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

    async def event_generator():
        try:
            async for chunk in engine.stream(
                model=body.model,
                prompt=body.prompt,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                system=body.system,
            ):
                yield f"data: {json.dumps({'text': chunk})}\n\n"
        except ConnectionError as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        except Exception as e:
            logger.exception("Stream error")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
