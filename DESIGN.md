# Localforge — Design Document

> **Keep this file up to date** whenever the architecture, data flow, APIs, or backends change.

---

## Overview

Localforge is a local-first ML inference platform. It exposes a unified REST API in front of multiple model backends (Ollama, HuggingFace, Gemma 4), logs every request to SQLite for observability, and ships higher-level app endpoints (summarizer, embeddings, code assistant) on top of the core inference layer.

**Goals**
- One API surface regardless of which backend a model lives on
- No cloud dependency for inference — runs fully offline
- Pluggable backends: add a new one by implementing `Backend` ABC
- Full request observability out of the box

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        HTTP Clients                              │
│              (curl / app / downstream services)                  │
└────────────────────────────┬─────────────────────────────────────┘
                             │  REST (port 8000)
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                     FastAPI Application                          │
│  ┌────────────┐  ┌──────────────────────┐  ┌─────────────────┐  │
│  │  /health   │  │   /v1/inference       │  │   /v1/apps      │  │
│  │  /v1/models│  │   /v1/inference/stream│  │  summarize      │  │
│  └────────────┘  └──────────┬───────────┘  │  embeddings     │  │
│                             │              │  code_assistant  │  │
│                             │              └────────┬────────┘  │
│                             └───────────────────────┘           │
│                                           │                      │
│                                           ▼                      │
│  ┌───────────────────────────────────────────────────────────┐   │
│  │                    InferenceEngine                        │   │
│  │  Resolves model prefix → backend, measures latency        │   │
│  │                                                           │   │
│  │  PREFIX_MAP                                               │   │
│  │  "gemma4:…"       → Gemma4Backend (default)              │   │
│  │  "ollama/…"       → OllamaBackend                        │   │
│  │  "hf/…"           → HuggingFaceBackend                   │   │
│  │  "huggingface/…"  → HuggingFaceBackend                   │   │
│  │  (no prefix)      → Gemma4Backend                        │   │
│  └──────┬──────────────────┬───────────────────┬────────────┘   │
│         │                  │                   │                 │
│         ▼                  ▼                   ▼                 │
│  ┌────────────┐   ┌──────────────┐   ┌──────────────────────┐   │
│  │Gemma4      │   │ OllamaBackend│   │ HuggingFaceBackend   │   │
│  │Backend     │   │              │   │                      │   │
│  │(default)   │   │ HTTP → Ollama│   │ sentence-transformers│   │
│  │auto-selects│   │ daemon       │   │ IndicTrans2          │   │
│  │e4b/12b/26b │   │ :11434       │   │ local model files    │   │
│  └────────────┘   └──────────────┘   └──────────────────────┘   │
│                                                                  │
│  ┌───────────────────────────────────┐                           │
│  │  RequestLogger (SQLite / aiosqlite│                           │
│  │  logs every request: model,       │                           │
│  │  backend, tokens, latency, errors │                           │
│  └───────────────────────────────────┘                           │
└──────────────────────────────────────────────────────────────────┘

External services (Docker Compose)
  ollama  →  ollama/ollama image, port 11434, volume: ollama_models
```

---

## Component Breakdown

### `src/main.py`
FastAPI app entrypoint. Registers routers, sets up CORS, and manages startup/shutdown via `lifespan`:
- Instantiates `InferenceEngine` and attaches it to `app.state`
- Calls `init_db()` to create SQLite tables

### `src/engine/engine.py` — `InferenceEngine`
Central routing layer. All API handlers call into this.

| Method | Description |
|--------|-------------|
| `infer(...)` | Non-streaming completion, returns `InferenceResponse` with latency |
| `stream(...)` | Async generator of text chunks (SSE) |
| `embed(...)` | Delegates to backend's `embed()` |
| `warmup(model)` | Sends a 1-token probe at startup to pre-load model |
| `list_all_models()` | Aggregates model lists from all backends |
| `health_all()` | Returns per-backend health booleans |

### `src/backends/` — Backend Adapters
All backends implement `src/backends/base.py::Backend` (ABC):

```
generate(prompt, model, temperature, max_tokens, system) → (text, prompt_tokens, completion_tokens)
stream(...)  → AsyncIterator[str]
embed(texts, model) → list[list[float]]
list_models() → list[ModelInfo]
health_check() → bool
```

| Backend | File | Notes |
|---------|------|-------|
| `Gemma4Backend` | `gemma4.py` | Default. Auto-selects e4b/12b/26b based on available RAM via `psutil` |
| `OllamaBackend` | `ollama.py` | HTTP client to local Ollama daemon (`OLLAMA_BASE_URL`, default `:11434`) |
| `HuggingFaceBackend` | `huggingface.py` | Loads models locally; `sentence-transformers` for embeddings, IndicTrans2 for translation |

### `src/api/` — Route Handlers

| Router | File | Endpoints |
|--------|------|-----------|
| Health | `health.py` | `GET /health`, `GET /v1/models` |
| Inference | `inference.py` | `POST /v1/inference`, `POST /v1/inference/stream` |
| Apps | `apps.py` | `POST /v1/apps/summarize`, `POST /v1/apps/embeddings`, `POST /v1/apps/code` |

### `src/apps/` — High-Level App Layer
Thin wrappers around `InferenceEngine` that add prompt engineering and response shaping:

| Module | Purpose |
|--------|---------|
| `summarizer.py` | Builds summarization prompt, enforces word limit, supports bullet mode |
| `embeddings.py` | Normalises input to list, calls `engine.embed()` |
| `code_assistant.py` | Code-focused prompts for `explain` / `review` / `complete`, routes to engine |

### `src/models/schemas.py` — Pydantic Models
All request/response types live here. Notable defaults:
- `DEFAULT_MODEL = "gemma4:26b"`
- `max_tokens` capped at 32768 (accommodates thinking models)

### `src/db/logger.py` — Observability
Async SQLite via `aiosqlite` + `sqlmodel`. Schema:

| Column | Type | Notes |
|--------|------|-------|
| `id` | int PK | auto |
| `timestamp` | datetime | UTC |
| `model` | str | as passed by caller |
| `backend` | str | resolved backend name |
| `prompt_tokens` | int | |
| `completion_tokens` | int | |
| `latency_ms` | float | end-to-end wall time |
| `success` | bool | |
| `error` | str? | populated on failure; `client disconnected` for aborted streams |
| `stream` | bool | true for `/v1/inference/stream` requests |
| `ttft_ms` | float? | time to first token (streaming only; null if no token was produced) |

Columns added after the table was first created are listed in `_ADDED_COLUMNS` and added
to existing databases by `init_db()` on startup (`ALTER TABLE ... ADD COLUMN`). There is no
other migration tooling — destructive schema changes need a manual step.

Streaming requests log 0 for `prompt_tokens` / `completion_tokens`: backends yield only text
chunks, not usage counts.

---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Backend health + version |
| GET | `/v1/models` | All available models across backends |
| POST | `/v1/inference` | Non-streaming completion |
| POST | `/v1/inference/stream` | SSE streaming completion |
| POST | `/v1/apps/summarize` | Summarization (prompt-engineered) |
| POST | `/v1/apps/embeddings` | Text embeddings |
| POST | `/v1/apps/code` | Code assistant (`task`: explain / review / complete) |

Full interactive docs at `http://localhost:8000/docs`.

### Model Routing (prefix map)

| Prefix | Backend | Example |
|--------|---------|---------|
| `gemma4:…` | Gemma4 | `gemma4:26b` |
| `ollama/` | Ollama | `ollama/llama3.2` |
| `hf/` or `huggingface/` | HuggingFace | `hf/gpt2` |
| _(none)_ | Gemma4 (default) | `my-model` |

---

## Data Flow

### Non-streaming inference (`POST /v1/inference`)
```
Client
  → POST /v1/inference {model, prompt, temperature, max_tokens}
  → inference.py router
  → InferenceEngine.infer()
      → _resolve(model) → (backend, bare_model)
      → backend.generate(prompt, bare_model, ...)
      → measure latency
      → log_request() → SQLite (fire-and-forget)
  ← InferenceResponse {text, model, usage, latency_ms, backend}
```

### Streaming (`POST /v1/inference/stream`)
```
Client
  → POST /v1/inference/stream
  → inference.py router → EventSourceResponse
  → InferenceEngine.stream() → AsyncIterator[chunk]
  ← SSE: data: {"text": <chunk>}\n\n  (per token; first one stamps ttft_ms)
  ← SSE: data: {"error": ...}\n\n     (on backend failure)
  ← SSE: data: [DONE]\n\n
  → log_request(stream=True, latency_ms, ttft_ms, success/error)
      written in `finally`, shielded from cancellation so client
      disconnects are logged too
```

Gemma 4 is a thinking model and its thinking tokens are not streamed, so `ttft_ms` is
dominated by the thinking phase (~60 s for `gemma4:26b` on a short prompt). A small
`max_tokens` can be fully consumed by thinking, producing an empty stream.

---

## Deployment

### Local dev (uv)
```bash
uv sync
ollama serve          # in a separate terminal
uv run uvicorn src.main:app --reload --port 8000
```

### Docker Compose
```bash
docker compose up --build
# First time — pull Gemma 4:
docker compose run --rm pull-gemma4
```

Services:
- `api` — FastAPI app, port 8000
- `ollama` — Ollama daemon, port 11434, persists models in `ollama_models` volume
- `pull-gemma4` — one-shot helper (profile: `setup`)

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama daemon URL (read by `OllamaBackend` and `Gemma4Backend`) |
| `DEFAULT_MODEL` | `gemma4:26b` | Model used when none specified |
| `LOG_LEVEL` | `info` | Uvicorn log level |

---

## Gemma 4 Variants

| Variant | RAM | Best for |
|---------|-----|----------|
| `gemma4:e4b` | ~4 GB | CPU inference, prototyping |
| `gemma4:12b` | ~8 GB | Balanced quality/speed |
| `gemma4:26b` | ~16 GB | Best quality (MoE, ~3.8B active params) — **default** |

The `Gemma4Backend` auto-selects based on `psutil.virtual_memory()` at startup.

---

## Adding a New Backend

1. Create `src/backends/mybackend.py` implementing `Backend` ABC (all 5 methods)
2. Register it in `InferenceEngine.__init__`: `self.backends["mybackend"] = MyBackend()`
3. Add prefix entries to `PREFIX_MAP` in `engine.py`
4. Update this doc: backends table, prefix map table, arch diagram

---

## Known Issues / TODOs

- `DEFAULT_MODEL` and `LOG_LEVEL` env vars are set in docker-compose but not read by the code
- Streaming requests don't record token counts
- Thinking tokens aren't streamed, so clients see nothing during Gemma 4's thinking phase
- No authentication / API key layer
