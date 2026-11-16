from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.engine.engine import InferenceEngine
from src.db.logger import init_db
from src.api import health, inference, apps
from src.api.request_log import RequestLogMiddleware

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting localforge…")
    engine = InferenceEngine()
    app.state.engine = engine
    await init_db()
    logger.info("Database initialised.")
    yield
    # Shutdown
    logger.info("Shutting down localforge…")
    await engine.shutdown()


app = FastAPI(
    title="localforge",
    description="Local-first ML inference platform — Ollama + HuggingFace + ONNX",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Outermost of our middleware: one requestlog row per generation request.
app.add_middleware(RequestLogMiddleware)

app.include_router(health.router)
app.include_router(inference.router)
app.include_router(apps.router)


@app.get("/")
async def root():
    return {"service": "localforge", "version": "0.1.0", "docs": "/docs"}
