"""Model lifecycle, hardware-aware catalog recommendations, upgrades, aliases, pull/unload/delete."""

from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.inference import http_error
from src.catalog.registry import (
    ROLE_ALIASES,
    load_aliases,
    recommend_for_hardware,
    refresh_catalog,
    save_aliases,
)
from src.hardware import HardwareProfile, classify_tier, detect_hardware
from src.tuning import reset_sticky_ctx

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/models", tags=["models"])


class ModelActionRequest(BaseModel):
    model: str = Field(..., min_length=1, description="Model name, e.g. 'gemma4:12b' or 'ollama/qwen3:8b'")


class CatalogRefreshRequest(BaseModel):
    url: Optional[str] = Field(default=None, description="Optional override catalog JSON URL")


class AliasesUpdateRequest(BaseModel):
    aliases: dict[str, str] = Field(..., description=f"Role aliases mapping ({', '.join(ROLE_ALIASES)})")


def build_recommendations(ram_gb: float, pulled_ids: set[str], free_disk_gb: float = 100.0) -> list[dict]:
    """Compatibility helper: return annotated catalog models for a given RAM/disk budget."""
    profile = HardwareProfile(
        platform="Unknown",
        arch="unknown",
        chip="unknown",
        total_ram_gb=ram_gb,
        available_ram_gb=ram_gb,
        used_ram_percent=0.0,
        free_disk_gb=free_disk_gb,
        gpu_vendor=None,
        gpu_name=None,
        gpu_vram_gb=None,
        tier=classify_tier(ram_gb),
    )
    return recommend_for_hardware(profile, pulled_ids)["models"]


@router.get("/recommended")
async def recommended_models(request: Request) -> dict:
    """Return hardware-tailored model recommendations, starter stack, upgrades, and role aliases."""
    engine = request.app.state.engine
    profile = detect_hardware()
    pulled = await engine.list_all_models()
    pulled_ids = {m.id for m in pulled}
    return recommend_for_hardware(profile, pulled_ids)


@router.post("/catalog/refresh")
async def refresh_model_catalog(
    request: Request,
    body: Optional[CatalogRefreshRequest] = None,
) -> dict:
    """Explicit opt-in fetch of the latest open-source model catalog JSON."""
    url = body.url if body else None
    try:
        catalog = await refresh_catalog(url=url)
    except Exception as e:
        logger.warning("Catalog refresh failed: %s", e)
        raise HTTPException(status_code=502, detail=f"Failed to refresh model catalog: {e}") from e

    engine = request.app.state.engine
    profile = detect_hardware()
    pulled_ids = {m.id for m in await engine.list_all_models()}
    rec = recommend_for_hardware(profile, pulled_ids, catalog=catalog)
    return {
        "refreshed": True,
        "catalog_version": rec["catalog_version"],
        "catalog_updated_at": rec["catalog_updated_at"],
        "upgrades": rec["upgrades"],
        "model_count": len(rec["models"]),
    }


@router.get("/aliases")
async def get_aliases(request: Request) -> dict:
    """Return effective role aliases (general, code, fast, reasoning, embed) and user pins."""
    engine = request.app.state.engine
    profile = detect_hardware()
    pulled_ids = {m.id for m in await engine.list_all_models()}
    rec = recommend_for_hardware(profile, pulled_ids)
    return {
        "effective": rec["aliases"],
        "pinned": load_aliases(),
        "supported_roles": list(ROLE_ALIASES),
    }


@router.put("/aliases")
async def update_aliases(body: AliasesUpdateRequest, request: Request) -> dict:
    """Persist user-pinned role aliases in ~/.localforge/config.json."""
    unknown = [k for k in body.aliases if k not in ROLE_ALIASES]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown alias role(s): {', '.join(unknown)}. Valid roles: {', '.join(ROLE_ALIASES)}.",
        )
    pinned = save_aliases(body.aliases)
    engine = request.app.state.engine
    pulled_ids = {m.id for m in await engine.list_all_models()}
    rec = recommend_for_hardware(detect_hardware(), pulled_ids)
    return {"pinned": pinned, "effective": rec["aliases"]}


def _strip_ollama_prefix(model: str) -> str:
    return model.strip().removeprefix("ollama/")


@router.post("/pull")
async def pull_model(body: ModelActionRequest, request: Request) -> StreamingResponse:
    """Pull a model into Ollama and stream progress over SSE (only called on explicit user consent)."""
    engine = request.app.state.engine
    ollama = engine.backends.get("ollama") if hasattr(engine, "backends") else None
    if ollama is None or not hasattr(ollama, "pull_model_stream"):
        raise HTTPException(status_code=503, detail="Ollama backend is not configured.")

    bare = _strip_ollama_prefix(body.model)

    async def event_generator():
        stream = ollama.pull_model_stream(bare)
        try:
            async for ev in stream:
                yield f"data: {json.dumps(ev)}\n\n"
            if hasattr(engine, "invalidate_model_cache"):
                engine.invalidate_model_cache()
            yield f"data: {json.dumps({'done': True, 'model': body.model})}\n\n"
        except Exception as e:
            logger.warning("Model pull failed for '%s': %s", bare, e)
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            await stream.aclose()
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/unload")
async def unload_model(body: ModelActionRequest, request: Request) -> dict:
    """Immediately evict a loaded model from Ollama RAM/VRAM (keep_alive=0)."""
    engine = request.app.state.engine
    ollama = engine.backends.get("ollama") if hasattr(engine, "backends") else None
    if ollama is None or not hasattr(ollama, "unload_model"):
        raise HTTPException(status_code=503, detail="Ollama backend is not configured.")

    bare = _strip_ollama_prefix(body.model)
    try:
        await ollama.unload_model(bare)
    except Exception as e:
        raise http_error(e) from e
    if hasattr(engine, "invalidate_model_cache"):
        engine.invalidate_model_cache()
    reset_sticky_ctx(bare)
    return {"unloaded": True, "model": body.model}


@router.delete("/{model_id:path}")
async def delete_model(model_id: str, request: Request) -> dict:
    """Delete a downloaded Ollama model to reclaim SSD space."""
    engine = request.app.state.engine
    ollama = engine.backends.get("ollama") if hasattr(engine, "backends") else None
    if ollama is None or not hasattr(ollama, "delete_model"):
        raise HTTPException(status_code=503, detail="Ollama backend is not configured.")

    bare = _strip_ollama_prefix(model_id)
    try:
        await ollama.delete_model(bare)
    except Exception as e:
        raise http_error(e) from e
    if hasattr(engine, "invalidate_model_cache"):
        engine.invalidate_model_cache()
    return {"deleted": True, "model": model_id}
