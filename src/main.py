from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.engine.engine import InferenceEngine
from src.db.logger import close_db, init_db
from src.api import health, inference, apps, openai_compat, arena, stats, models_mgmt, evals, knowledge
from src.api.request_log import RequestLogMiddleware, flush_pending_writes

_log_level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _log_level_name, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting localforge…")
    engine = InferenceEngine()
    app.state.engine = engine
    await init_db()
    logger.info("Database initialised.")
    warmup_task: asyncio.Task | None = None
    if os.environ.get("LOCALFORGE_WARMUP") == "1":
        warmup_task = asyncio.create_task(engine.warmup())
    yield
    # Shutdown
    logger.info("Shutting down localforge…")
    if warmup_task is not None and not warmup_task.done():
        warmup_task.cancel()
        try:
            await warmup_task
        except asyncio.CancelledError:
            pass
    await engine.shutdown()
    await flush_pending_writes()
    await close_db()


app = FastAPI(
    title="localforge",
    description="Private inferencing workbench — OpenAI-compatible local gateway, tuning, evals, RAG & Arena",
    version="0.2.0",
    lifespan=lifespan,
)

_cors_origins_env = os.environ.get("CORS_ALLOW_ORIGINS")
_cors_kwargs = (
    {"allow_origins": [o.strip() for o in _cors_origins_env.split(",") if o.strip()]}
    if _cors_origins_env
    else {"allow_origin_regex": r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"}
)
app.add_middleware(
    CORSMiddleware,
    **_cors_kwargs,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Outermost of our middleware: one requestlog row per generation request.
app.add_middleware(RequestLogMiddleware)

app.include_router(health.router)
app.include_router(models_mgmt.router)
app.include_router(inference.router)
app.include_router(apps.router)
app.include_router(openai_compat.router)
app.include_router(arena.router)
app.include_router(stats.router)
app.include_router(evals.router)
app.include_router(knowledge.router)

app.add_exception_handler(openai_compat.OpenAIError, openai_compat.openai_error_handler)
app.add_exception_handler(RequestValidationError, openai_compat.validation_error_handler)

_UI_DIR = Path(__file__).resolve().parent / "ui"
app.mount("/ui/static", StaticFiles(directory=_UI_DIR / "static"), name="ui-static")


@app.get("/ui", include_in_schema=False)
@app.get("/ui/", include_in_schema=False)
async def ui_index() -> FileResponse:
    return FileResponse(_UI_DIR / "index.html", media_type="text/html")


@app.get("/")
async def root():
    return {"service": "localforge", "version": "0.2.0", "docs": "/docs", "ui": "/ui"}
