# localforge

A local-first ML inference platform built on FastAPI, Ollama, and HuggingFace Transformers.
Defaults to **Gemma 4** — Google's latest open model with multilingual and Indic language support.

## ⚡ Quick Start with Gemma 4

**3 steps, no cloud required.**

```bash
# 1. Install Ollama
brew install ollama          # macOS
# curl -fsSL https://ollama.ai/install.sh | sh   # Linux

# 2. Run the setup script (auto-detects your RAM, pulls the right Gemma 4 variant)
bash scripts/setup_gemma4.sh

# 3. Start the server
uv sync && uv run uvicorn src.main:app --reload --port 8000
```

Test it:

```bash
# English
curl -s -X POST http://localhost:8000/v1/inference \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain KV-cache in one sentence."}' | jq .text

# Hindi
curl -s -X POST http://localhost:8000/v1/inference \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "नमस्ते! KV-cache क्या होता है?"}' | jq .text
```

---

## Features

- **Gemma 4 default** — auto-selects e4b / 12b / 26b based on your available RAM
- **Ollama backend** — low-latency local inference, no GPU required for smaller variants
- **HuggingFace backend** — sentence-transformers for embeddings, IndicTrans2 for translation
- **Streaming** — SSE token streaming via `/v1/inference/stream`
- **App layer** — summarizer, embeddings, code assistant endpoints
- **Indic language support** — multilingual system prompt, routes to right model per script
- **Observability** — every request logged to SQLite with latency metrics
- **OpenAPI docs** — auto-generated at `/docs`

## Gemma 4 Variants

| Variant | RAM needed | Best for |
|---------|-----------|---------|
| `gemma4:e4b` | ~4 GB | Fast CPU inference, prototyping |
| `gemma4:12b` | ~8 GB | Balanced quality/speed |
| `gemma4:26b` | ~16 GB | Best quality (MoE, ~3.8B active params) |

The setup script picks the right one automatically.

## Prerequisites

- [Docker & Docker Compose](https://docs.docker.com/get-docker/)
- [Ollama](https://ollama.com/) (for local dev without Docker)
- Python 3.11+ and [uv](https://github.com/astral-sh/uv) (for local dev)

## Quick Start — Docker Compose

```bash
# Start both the API and Ollama
docker compose up --build

# Pull Gemma 4 (first time only)
docker compose run --rm pull-gemma4
```

The API will be available at `http://localhost:8000`.

## Quick Start — Local Dev (uv)

```bash
# Install dependencies
uv pip install -e ".[dev]"

# Start Ollama separately (must be running)
ollama serve

# Pull a model
ollama pull llama3.2

# Run the API
uvicorn src.main:app --reload --port 8000
```

## Example Requests

### Health check

```bash
curl http://localhost:8000/health
```

### List available models

```bash
curl http://localhost:8000/v1/models
```

### Non-streaming inference

```bash
curl -X POST http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama/llama3.2",
    "prompt": "Explain the difference between TCP and UDP in one paragraph.",
    "temperature": 0.7,
    "max_tokens": 256
  }'
```

### Streaming inference (SSE)

```bash
curl -X POST http://localhost:8000/v1/inference/stream \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama/llama3.2",
    "prompt": "Write a haiku about distributed systems.",
    "stream": true
  }'
```

The stream sends `{"thinking": ...}` events (reasoning, for thinking models like Gemma 4),
then `{"text": ...}` events, then a `{"done": true, ...}` event with token usage and timings,
then `[DONE]`.

### Thinking

Gemma 4 reasons before answering by default, which takes most of the response time. Responses
include the reasoning in a separate `thinking` field. Turn it off when you don't need it:

```bash
curl -X POST http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Say hi in 3 words", "think": false}'
```

`max_tokens` counts thinking tokens too, so keep it generous (the default is 4096) when thinking is on.

### Summarize text

```bash
curl -X POST http://localhost:8000/v1/apps/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ollama/llama3.2",
    "text": "Paste your long text here...",
    "max_words": 100,
    "bullet_points": false
  }'
```

### Ask the code assistant

```bash
curl -X POST http://localhost:8000/v1/apps/code \
  -H "Content-Type: application/json" \
  -d '{"code": "def add(a, b): return a + b", "task": "review"}'
```

### Generate embeddings

```bash
curl -X POST http://localhost:8000/v1/apps/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "input": ["The quick brown fox", "jumps over the lazy dog"]
  }'
```

## API Reference

Full interactive docs: `http://localhost:8000/docs`

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Backend health status |
| GET | `/v1/models` | List all available models |
| POST | `/v1/inference` | Non-streaming inference |
| POST | `/v1/inference/stream` | SSE streaming inference |
| POST | `/v1/apps/summarize` | Summarization |
| POST | `/v1/apps/embeddings` | Text embeddings |
| POST | `/v1/apps/code` | Code assistant (explain / review / complete) |

## Model Routing

Models are routed by prefix:

| Prefix | Backend | Example |
|--------|---------|---------|
| `gemma4:…` | Gemma4 (default) | `gemma4:26b` |
| `ollama/` | Ollama | `ollama/llama3.2` |
| `hf/` | HuggingFace | `hf/gpt2` |
| `huggingface/` | HuggingFace | `huggingface/gpt2` |
| _(none)_ | Gemma4 (default) | `llama3.2` routes to Gemma4Backend |

## Project Structure

```
src/
├── api/          # FastAPI routers
├── apps/         # High-level app layer (summarizer, embeddings, code)
├── backends/     # Backend adapters (Ollama, HuggingFace)
├── db/           # SQLite request logging
├── engine/       # Inference engine & routing
├── models/       # Pydantic schemas
└── main.py       # App entry point
```
