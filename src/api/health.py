from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.models.schemas import DEFAULT_MODEL, HealthResponse, ModelsResponse

router = APIRouter(tags=["health"])


@router.get("/livez")
async def livez() -> dict:
    """Liveness: the process is up and serving. Never touches a backend."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> JSONResponse:
    """
    Readiness: 200 when a request to the default model can be served right now, else 503.
      - Ollama is reachable
      - the default model is pulled
      - every PRELOAD_MODELS model is pulled and in memory
    Loaded models also report gpu_percent (0 means running on the CPU).
    """
    engine = request.app.state.engine
    required = {DEFAULT_MODEL: False}
    for model in engine.preload_status:
        required[model] = True
    try:
        ok, models = await engine.check_models(required)
        ollama = {"ok": True}
    except ConnectionError as e:
        ok, models, ollama = False, [], {"ok": False, "error": str(e)}
    body = {"status": "ready" if ok else "not_ready", "default_model": DEFAULT_MODEL,
            "checks": {"ollama": ollama, "models": models}}
    return JSONResponse(body, status_code=200 if ok else 503)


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
