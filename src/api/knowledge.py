"""REST endpoints for Zero-Infra Local Hybrid RAG (/v1/knowledge/*)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from src.knowledge import (
    ask_collection,
    delete_collection,
    index_path,
    list_collections,
    search_collection,
)

router = APIRouter(prefix="/v1/knowledge", tags=["knowledge"])


class IndexRequest(BaseModel):
    collection: str = Field(..., min_length=1, max_length=64)
    path: str = Field(..., min_length=1, description="Local file or folder path to index")
    use_embeddings: bool = Field(default=True, description="Also compute local embeddings if available")


class SearchRequest(BaseModel):
    collection: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(BaseModel):
    collection: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    model: str = Field(default="auto")
    top_k: int = Field(default=5, ge=1, le=15)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


@router.get("/collections")
async def get_collections() -> dict:
    return {"collections": list_collections()}


@router.post("/index")
async def index_local_path(body: IndexRequest, request: Request) -> dict:
    engine = request.app.state.engine
    try:
        return await index_path(
            body.collection,
            body.path,
            engine=engine,
            use_embeddings=body.use_embeddings,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/search")
async def search_knowledge(body: SearchRequest, request: Request) -> dict:
    engine = request.app.state.engine
    hits = await search_collection(body.collection, body.query, top_k=body.top_k, engine=engine)
    return {"collection": body.collection, "query": body.query, "hits": hits}


@router.post("/ask")
async def ask_knowledge(body: AskRequest, request: Request) -> dict:
    engine = request.app.state.engine
    try:
        return await ask_collection(
            engine,
            body.collection,
            body.question,
            model=body.model,
            top_k=body.top_k,
            temperature=body.temperature,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.delete("/collections/{collection_name}")
async def remove_collection(collection_name: str) -> dict:
    deleted = delete_collection(collection_name)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found.")
    return {"deleted": True, "collection": collection_name}
