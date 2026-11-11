from __future__ import annotations

import time

from fastapi import APIRouter, Request, HTTPException

from src.models.schemas import (
    SummarizeRequest,
    SummarizeResponse,
    EmbeddingRequest,
    EmbeddingResponse,
    CodeAssistRequest,
    CodeAssistResponse,
)
from src.apps.summarizer import Summarizer
from src.apps.embeddings import EmbeddingApp
from src.apps.code_assistant import CodeAssistant

router = APIRouter(prefix="/v1/apps", tags=["apps"])


@router.post("/summarize", response_model=SummarizeResponse)
async def summarize(body: SummarizeRequest, request: Request) -> SummarizeResponse:
    engine = request.app.state.engine
    app = Summarizer(engine)
    try:
        return await app.summarize(body)
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/embeddings", response_model=EmbeddingResponse)
async def embeddings(body: EmbeddingRequest, request: Request) -> EmbeddingResponse:
    engine = request.app.state.engine
    app = EmbeddingApp(engine)
    try:
        return await app.embed(body)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/code", response_model=CodeAssistResponse)
async def code_assist(body: CodeAssistRequest, request: Request) -> CodeAssistResponse:
    engine = request.app.state.engine
    assistant = CodeAssistant(engine)
    handler = getattr(assistant, body.task.value)  # explain / review / complete
    start = time.perf_counter()
    try:
        result = await handler(body.code, model=body.model)
    except ConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return CodeAssistResponse(
        result=result,
        task=body.task,
        model=body.model,
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )
