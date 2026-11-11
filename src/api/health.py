from __future__ import annotations

from fastapi import APIRouter, Request
from src.models.schemas import HealthResponse, ModelsResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    engine = request.app.state.engine
    backends = await engine.health_all()
    overall = "ok" if any(backends.values()) else "degraded"
    return HealthResponse(status=overall, backends=backends)


@router.get("/v1/models", response_model=ModelsResponse)
async def list_models(request: Request) -> ModelsResponse:
    engine = request.app.state.engine
    models = await engine.list_all_models()
    return ModelsResponse(models=models)
