"""Model lifecycle & hardware-aware recommendations: pull (SSE), unload (VRAM), recommended catalog."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import psutil
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.inference import http_error
from src.backends.gemma4 import select_variant_for_ram

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/models", tags=["models"])


@dataclass(frozen=True)
class ModelCatalogEntry:
    id: str
    ollama_name: str
    size_label: str
    min_ram_gb: int
    category: str  # chat | code | reasoning | embedding
    description: str


RECOMMENDED_CATALOG: tuple[ModelCatalogEntry, ...] = (
    ModelCatalogEntry(
        id="gemma4:e4b",
        ollama_name="gemma4:e4b",
        size_label="~4 GB",
        min_ram_gb=8,
        category="chat",
        description="Fast Gemma 4 variant with reasoning & Indic support — great for 8 GB laptops.",
    ),
    ModelCatalogEntry(
        id="gemma4:12b",
        ollama_name="gemma4:12b",
        size_label="~8 GB",
        min_ram_gb=12,
        category="chat",
        description="Balanced Gemma 4 default for 16–24 GB MacBooks and Linux workstations.",
    ),
    ModelCatalogEntry(
        id="gemma4:26b",
        ollama_name="gemma4:26b",
        size_label="~16 GB",
        min_ram_gb=32,
        category="reasoning",
        description="High-quality Gemma 4 MoE (~3.8B active params) — strong Arena judge on 32 GB+ RAM.",
    ),
    ModelCatalogEntry(
        id="ollama/qwen2.5:7b",
        ollama_name="qwen2.5:7b",
        size_label="~4.7 GB",
        min_ram_gb=12,
        category="code",
        description="Fast coding & general chat model — ideal Arena opponent alongside Gemma 4.",
    ),
    ModelCatalogEntry(
        id="ollama/llama3.2:3b",
        ollama_name="llama3.2:3b",
        size_label="~2.0 GB",
        min_ram_gb=8,
        category="chat",
        description="Ultra-fast lightweight model — great Arena opponent for 8 GB machines.",
    ),
    ModelCatalogEntry(
        id="ollama/deepseek-r1:8b",
        ollama_name="deepseek-r1:8b",
        size_label="~4.9 GB",
        min_ram_gb=12,
        category="reasoning",
        description="Open-weights reasoning specialist — fun head-to-head against Gemma 4 thinking.",
    ),
    ModelCatalogEntry(
        id="ollama/nomic-embed-text",
        ollama_name="nomic-embed-text",
        size_label="~0.3 GB",
        min_ram_gb=4,
        category="embedding",
        description="Fast local embeddings for /v1/embeddings and RAG without installing PyTorch.",
    ),
)


class ModelActionRequest(BaseModel):
    model: str = Field(..., min_length=1, description="Model name, e.g. 'gemma4:12b' or 'ollama/qwen2.5:7b'")


def build_recommendations(ram_gb: float, pulled_ids: set[str]) -> list[dict]:
    """Annotate the recommended catalog with hardware fit, pulled status, and starter picks."""
    primary_gemma = select_variant_for_ram(ram_gb).value
    arena_opponent = "ollama/qwen2.5:7b" if ram_gb >= 12 else "ollama/llama3.2:3b"
    pulled_bare = {pid.removeprefix("ollama/") for pid in pulled_ids}

    items = []
    for entry in RECOMMENDED_CATALOG:
        is_pulled = entry.id in pulled_ids or entry.ollama_name in pulled_bare
        items.append({
            "id": entry.id,
            "ollama_name": entry.ollama_name,
            "size_label": entry.size_label,
            "min_ram_gb": entry.min_ram_gb,
            "category": entry.category,
            "description": entry.description,
            "fits_ram": ram_gb >= entry.min_ram_gb,
            "pulled": is_pulled,
            "recommended": entry.id in (primary_gemma, arena_opponent),
        })
    return items


@router.get("/recommended")
async def recommended_models(request: Request) -> dict:
    """Return hardware-tailored model recommendations and whether each is already pulled."""
    engine = request.app.state.engine
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    pulled = await engine.list_all_models()
    pulled_ids = {m.id for m in pulled}
    return {
        "total_ram_gb": ram_gb,
        "recommended_default": select_variant_for_ram(ram_gb).value,
        "models": build_recommendations(ram_gb, pulled_ids),
    }


def _strip_ollama_prefix(model: str) -> str:
    return model.strip().removeprefix("ollama/")


@router.post("/pull")
async def pull_model(body: ModelActionRequest, request: Request) -> StreamingResponse:
    """Pull a model into Ollama and stream progress over SSE."""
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
    return {"unloaded": True, "model": body.model}
