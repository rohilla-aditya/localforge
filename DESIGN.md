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
│  │  RequestLogMiddleware → SQLite    │                           │
│  │  one row per generation request:  │                           │
│  │  tokens, timings, finish reason   │                           │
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
| `infer(...)` | Non-streaming completion → `InferenceResponse` (text, thinking, usage, timings) |
| `stream(...)` | Async generator of `StreamChunk`s (thinking / text, then a final chunk with stats) |
| `chat(model, messages, ...)` | Multi-turn chat → `GenerationResult` |
| `chat_stream(model, messages, ...)` | Multi-turn chat as `StreamChunk`s |
| `embed(...)` | Delegates to backend's `embed()` |
| `preload(models)` | Loads models into Ollama's memory at startup; progress in `preload_status` |
| `check_models(required)` | For `/readyz`: pulled / loaded / GPU share per model |
| `list_all_models()` | Aggregates model lists from all backends |
| `health_all()` | Returns per-backend health booleans |

`_resolve(model)` strips routing prefixes (`ollama/`, `hf/`, `huggingface/`) before calling the
backend; `gemma4…` names are passed through whole. Every call goes through `_traced_generate`
or `_traced_stream`, which record model, backend, time to first token, stats and errors onto
the current `RequestTrace` (see Observability).

### `src/backends/` — Backend Adapters
All backends implement `src/backends/base.py::Backend` (ABC):

```
generate(prompt, model, temperature, max_tokens, system, think) → GenerationResult(text, thinking, stats)
stream(...)  → AsyncIterator[StreamChunk(text, thinking, stats)]   # stats only on the last chunk
chat_completion(messages, model, temperature, max_tokens, think) → GenerationResult
chat_completion_stream(...) → AsyncIterator[StreamChunk]
embed(texts, model) → list[list[float]]
list_models() → list[ModelInfo]
health_check() → bool
```

| Backend | File | Notes |
|---------|------|-------|
| `Gemma4Backend` | `gemma4.py` | Default. Auto-selects e4b/12b/26b based on available RAM via `psutil` |
| `OllamaBackend` | `ollama.py` | HTTP client to local Ollama daemon (`OLLAMA_BASE_URL`, default `:11434`) |
| `HuggingFaceBackend` | `huggingface.py` | Loads models locally; `sentence-transformers` for embeddings, IndicTrans2 for translation |

`GenerationStats` holds real token counts (`completion_tokens` includes thinking tokens), the
finish reason, and backend timings (`load_ms`, `prompt_eval_ms`, `eval_ms`, derived `decode_tps`).
Ollama reports all of these; the HF backend counts tokens with its tokenizer and reports one
combined duration. `think` (bool | None) turns reasoning on/off for thinking models; `None` keeps
the model's default. A model missing from Ollama raises `ModelNotFoundError` (→ HTTP 404).

`chat_completion*` take `[{"role": "system"|"user"|"assistant", "content": str}]`. The base class
implements them by flattening the conversation into one prompt (`flatten_messages`), so every
backend supports chat. `OllamaBackend` overrides them to use Ollama's native `/api/chat`.
`Gemma4Backend` adds its sampling defaults and adds its multilingual system prompt only when the
conversation has no system message.

A streaming backend may yield one empty `StreamChunk` as soon as it has accepted the request.
Ollama does this once `/api/chat` answers 200, before any tokens. Consumers skip empty chunks,
and the chat route waits for this one so it can return a missing model as a 404 rather than an
error event inside a 200 stream.

### `src/api/` — Route Handlers

| Router | File | Endpoints |
|--------|------|-----------|
| Health | `health.py` | `GET /health`, `GET /livez`, `GET /readyz`, `GET /v1/models` |
| Inference | `inference.py` | `POST /v1/inference`, `POST /v1/inference/stream` |
| OpenAI | `openai_compat.py` | `POST /v1/chat/completions` (schemas in `src/models/openai.py`) |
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

### `src/api/request_log.py` + `src/db/logger.py` — Observability
`RequestLogMiddleware` (pure ASGI, so streaming passes through untouched) wraps every
`/v1/chat/*`, `/v1/inference*` and `/v1/apps/*` request. It puts a `RequestTrace` in a context variable,
the engine fills it in, and the middleware writes exactly one row when the response ends —
completed, failed, or abandoned by the client. Routes never log. The write is shielded from
cancellation so disconnects are recorded. `/health` and `/v1/models` are not logged.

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
| `success` | bool | false for errors and cancellations |
| `error` | str? | populated on failure; `client disconnected` for aborted requests |
| `endpoint` | str? | request path |
| `status_code` | int? | HTTP status |
| `finish_reason` | str? | `stop`, `length`, `cancelled` or `error` |
| `stream` | bool | true for streamed responses |
| `ttft_ms` | float? | time to first token, thinking included (streaming only) |
| `load_ms` | float? | model load into memory — large values mean a cold start |
| `prompt_eval_ms` | float? | prompt processing (prefill) |
| `eval_ms` | float? | output generation (decode) |
| `decode_tps` | float? | `completion_tokens / eval_ms` |

Columns added after the table was first created are listed in `_ADDED_COLUMNS` and added
to existing databases by `init_db()` on startup (`ALTER TABLE ... ADD COLUMN`). There is no
other migration tooling — destructive schema changes need a manual step.


---

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Backend health + version |
| GET | `/livez` | Liveness: process is up (no backend calls) |
| GET | `/readyz` | Readiness: Ollama reachable, default model pulled, preloaded models in memory (200/503) |
| GET | `/v1/models` | All available models across backends (`models`, plus OpenAI-style `object`/`data`) |
| POST | `/v1/chat/completions` | OpenAI-compatible chat completion, streaming or not |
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
  → InferenceEngine.stream() → AsyncIterator[StreamChunk]
  ← SSE: data: {"thinking": ...}\n\n   (reasoning tokens, thinking models only)
  ← SSE: data: {"text": ...}\n\n       (answer tokens)
  ← SSE: data: {"done": true, "finish_reason", "usage", "timings"}\n\n
     or data: {"error": ...}\n\n       (on backend failure)
  ← SSE: data: [DONE]\n\n
  → RequestLogMiddleware writes the row when the response ends
```

Gemma 4 thinks by default: on a short prompt it produced ~450-740 thinking tokens before a
5-token answer. Streaming those as `thinking` events means clients see output after
prefill (~15 s on the dev machine) instead of after thinking finishes (~75 s). Pass
`"think": false` when reasoning isn't needed: it cut the same request from 141 s to 5 s.
`completion_tokens` and `max_tokens` include thinking tokens, so a small `max_tokens` with
thinking on can end before any answer text (`finish_reason: "length"`). The summarizer
sends `think: false` for this reason.

### OpenAI-compatible chat (`POST /v1/chat/completions`)
```
Client (OpenAI SDK, base_url=http://localhost:8000/v1)
  → POST /v1/chat/completions {model, messages, stream, ...}
  → pydantic validation               ── invalid → 400 {"error": {...}}
  → openai_compat.py: _check_supported ── n>1, tools, images, JSON mode → 400
  → _messages(): developer→system, text parts joined
  → stream=false: InferenceEngine.chat() → ChatCompletion
  → stream=true:  InferenceEngine.chat_stream(), then await the first chunk
                  (the backend's "accepted" chunk) ── missing model → 404, Ollama down → 503
  ← SSE chat.completion.chunk events: role, reasoning_content / content deltas,
    an empty delta with finish_reason, an optional usage chunk, then [DONE]
```

Errors are OpenAI's shape (`{"error": {"message", "type", "param", "code"}}`) so SDKs raise their
normal exceptions. `OpenAIError` is the exception, and `validation_error_handler` turns FastAPI
validation errors into 400s on `/v1/chat/*` only; other routes keep FastAPI's 422s. Unknown
request fields are ignored, because SDKs send many optional ones. Fields that would change the
answer and can't be honoured are rejected rather than ignored. Only failures after generation
has started arrive in-stream, as `data: {"error": {...}}` followed by `[DONE]`.

Reasoning is returned as `reasoning_content`, the convention DeepSeek and vLLM use. `reasoning_effort:
"none"` maps to `think: false`, any other value to `think: true`, and the `think` extension
overrides both.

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
| `DEFAULT_MODEL` | `gemma4:26b` | Model used when none specified (read in `schemas.py` at import) |
| `OLLAMA_KEEP_ALIVE` | unset (Ollama's 5m) | Sent as `keep_alive` with every Ollama request and preload |
| `PRELOAD_MODELS` | unset | Comma-separated models loaded in a background task at startup |
| `LOG_LEVEL` | `info` | Root log level; invalid values fall back to `info` |

### Readiness and model residency

`/livez` answers without touching anything. `/readyz` asks each Ollama server once for
`/api/tags` (pulled) and `/api/ps` (in memory, `size_vram`). It's ready when Ollama answers, the
default model is pulled, and every `PRELOAD_MODELS` entry is in memory. Untagged names are matched
as `:latest`, and HuggingFace models are reported as not checked.

Preloading posts `/api/generate` with only `model`, `options` and `keep_alive`, which loads the
model without generating anything. The options must be `LOAD_OPTIONS` (`ollama.py`), the same
load-affecting options every request sends. Ollama reloads a model whose load options differ from
the request's: measured, a preload without `num_gpu` made the first request reload for 2.9 s, against
0.1 s when they matched. Sampling options (temperature, top_k, ...) don't cause reloads.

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

- Default `gemma4:26b` (~16 GB) on a 24 GB machine swaps heavily. `_select_variant()` picks 26b
  for anything over 16 GB RAM; set `DEFAULT_MODEL=gemma4:12b` on such machines
- `LOAD_OPTIONS` forces `num_gpu: 99` (every layer on the GPU). On a machine whose GPU memory
  can't hold the model, Ollama's own automatic split might do better; worth measuring
- The timings quoted in this document came from a dev machine whose Ollama turned out to be an
  x86_64 build running under Rosetta, CPU only. Re-measure on a native arm64 Ollama with Metal
- `/v1/chat/completions` has no tool calling, image input, JSON mode or `n` > 1 (all rejected with 400)
- No authentication / API key layer
