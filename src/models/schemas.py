from __future__ import annotations

import os
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


# ── Gemma 4 variants ─────────────────────────────────────────────────────────

class Gemma4Variant(str, Enum):
    E4B = "gemma4:e4b"   # ~3 GB — fastest, great for CPU
    B12 = "gemma4:12b"   # ~8 GB — balanced
    B26 = "gemma4:26b"   # ~16 GB MoE — best quality (recommended)


# Used when a request doesn't name a model. Any localforge model name works.
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "").strip() or Gemma4Variant.B26.value


# ── Inference ─────────────────────────────────────────────────────────────────

class InferenceRequest(BaseModel):
    model: str = Field(default=DEFAULT_MODEL, description="Model identifier, e.g. 'gemma4:26b' or 'ollama/llama3.2'")
    options: Optional[dict[str, Any]] = Field(default=None, description="Backend-specific generation options (temperature, top_p, etc.)")
    prompt: str = Field(..., description="Input prompt text")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=32768)  # 4096 to accommodate thinking models like gemma4
    stream: bool = Field(default=False)
    system: Optional[str] = Field(default=None, description="Optional system prompt")
    think: Optional[bool] = Field(
        default=None,
        description="Turn reasoning on/off for thinking models such as Gemma 4. Omit to use the model's default (on for Gemma 4).",
    )


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class Timings(BaseModel):
    """Backend-reported timings (Ollama). None when the backend doesn't report them."""
    load_ms: Optional[float] = Field(default=None, description="Loading the model into memory (cold start)")
    prompt_eval_ms: Optional[float] = Field(default=None, description="Processing the prompt (prefill)")
    eval_ms: Optional[float] = Field(default=None, description="Generating output (decode)")
    decode_tps: Optional[float] = Field(default=None, description="Output tokens per second")


class InferenceResponse(BaseModel):
    text: str
    thinking: Optional[str] = Field(default=None, description="The model's reasoning, for thinking models")
    model: str
    usage: UsageInfo
    timings: Optional[Timings] = None
    finish_reason: Optional[str] = Field(default=None, description="stop | length")
    latency_ms: float
    backend: str


class EmbeddingRequest(BaseModel):
    model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    input: str | list[str] = Field(..., description="Text or list of texts to embed")


class EmbeddingResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    dimensions: int


class HealthResponse(BaseModel):
    status: str
    backends: dict[str, bool]
    version: str = "0.1.0"


class ModelInfo(BaseModel):
    id: str
    backend: str
    size: Optional[str] = None
    description: Optional[str] = None
    # OpenAI model-object fields, so OpenAI clients can list models too.
    object: str = "model"
    created: int = 0
    owned_by: str = "localforge"


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    # OpenAI list shape: same models under "data".
    object: str = "list"
    data: list[ModelInfo] = Field(default_factory=list)

    def model_post_init(self, __context: Any) -> None:
        if not self.data:
            self.data = self.models


class SummarizeRequest(BaseModel):
    model: str = Field(default=DEFAULT_MODEL)
    text: str = Field(..., description="Text to summarize")
    max_words: int = Field(default=150, ge=10, le=1000)
    bullet_points: bool = Field(default=False)


class SummarizeResponse(BaseModel):
    summary: str
    model: str
    original_length: int
    summary_length: int
    latency_ms: float


# ── Code assistant ────────────────────────────────────────────────────────────

class CodeTask(str, Enum):
    EXPLAIN = "explain"
    REVIEW = "review"
    COMPLETE = "complete"


class CodeAssistRequest(BaseModel):
    model: str = Field(default=DEFAULT_MODEL)
    code: str = Field(..., min_length=1, description="Source code to operate on")
    task: CodeTask = Field(default=CodeTask.EXPLAIN)


class CodeAssistResponse(BaseModel):
    result: str
    task: CodeTask
    model: str
    latency_ms: float
