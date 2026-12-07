# localforge

[![tests](https://github.com/rohilla-aditya/localforge/actions/workflows/tests.yml/badge.svg)](https://github.com/rohilla-aditya/localforge/actions/workflows/tests.yml)

A local-first inference server. One FastAPI service in front of the models on your own machine,
including Ollama, HuggingFace Transformers and **Gemma 4** (the default). It gives them all one HTTP API and
logs every request (tokens, latency, time to first token, tokens/sec) to SQLite.

No cloud, no API keys, no data leaving your machine.

## What it's for

- **A private ChatGPT-style backend.** Point a chat UI, script or agent at `localhost:8000` and keep
  prompts and data on your machine (code under NDA, personal notes, customer data).
- **A drop-in for tools that speak the OpenAI API.** The OpenAI SDKs, LangChain, LlamaIndex, Open WebUI,
  editor plugins and most agent frameworks can use your local models by changing one base URL.
- **Building AI features without paying per token.** Prototype summarization, code review or RAG
  against a local model, then swap the model name when you're ready.
- **Comparing local models.** Every request records real token counts, load time, prompt-processing
  time and decode speed, so you can measure `gemma4:12b` against `qwen2.5:7b` against `gemma4:26b`
  on your own hardware instead of guessing.
- **Watching a model reason.** Gemma 4 thinks before it answers. localforge streams that reasoning
  separately from the answer, and can turn it off when you just want speed.
- **Multilingual and Indic-language work.** Gemma 4 handles Hindi and other Indic languages, and the
  default system prompt asks it to answer in the language it was asked in.
- **Embeddings for search and RAG.** Generate sentence embeddings locally with sentence-transformers.
- **Learning how inference serving works.** The code is small and readable: routing, streaming,
  backpressure on disconnect, metrics, migrations. See [DESIGN.md](DESIGN.md).

## Quick start

You need macOS or Linux, [Ollama](https://ollama.com/), Python 3.11+ and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/rohilla-aditya/localforge.git
cd localforge

# 1. Install Ollama and pull a Gemma 4 model sized for your RAM
brew install ollama                 # Linux: curl -fsSL https://ollama.com/install.sh | sh
bash scripts/setup_gemma4.sh        # or: ollama pull gemma4:12b

# 2. Install dependencies
uv venv && uv pip install -e ".[dev]"
# add ".[dev,ml]" for HuggingFace models and embeddings (pulls in torch, ~2 GB)

# 3. Run the server
.venv/bin/python -m uvicorn src.main:app --reload --port 8000
```

Try it:

```bash
curl -s localhost:8000/v1/inference -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain KV-cache in one sentence.", "think": false}' | jq .text
```

Interactive API docs are at http://localhost:8000/docs.

### With Docker Compose

```bash
docker compose up --build                 # API on :8000, Ollama on :11434
docker compose run --rm pull-gemma4       # first time only: pull the model into the Ollama container
```

On a Mac, the native Ollama app is much faster than Ollama in Docker, because Docker can't use the
Apple GPU. Prefer the local setup there.

## Choosing a model

| Model | RAM it needs | Good for |
|-------|-------------|----------|
| `gemma4:e4b` | ~4 GB | Fast replies, laptops with 8 GB |
| `gemma4:12b` | ~8 GB | Balanced quality and speed; the best fit for 16–24 GB machines |
| `gemma4:26b` | ~16 GB | Best quality; wants 32 GB+ to run without swapping |
| `ollama/<anything>` | varies | Any other model you've pulled, e.g. `ollama/qwen2.5:7b` |

The request default is `gemma4:26b`. If responses are slow, check memory pressure first: on a
24 GB Mac, 26b pushes the system into swap and runs at ~6–9 tokens/s. Pass `"model": "gemma4:12b"`
or a smaller model instead.

## Using the API

| Method | Path | What it does |
|--------|------|--------------|
| POST | `/v1/chat/completions` | OpenAI-compatible chat (multi-turn, streaming) |
| POST | `/v1/inference` | Generate a full response |
| POST | `/v1/inference/stream` | Stream a response as server-sent events |
| POST | `/v1/apps/summarize` | Summarize text (prose or bullet points) |
| POST | `/v1/apps/code` | Explain, review or complete code |
| POST | `/v1/apps/embeddings` | Text embeddings (needs the `ml` extra) |
| GET | `/v1/models` | List models across all backends (also in OpenAI's format) |
| GET | `/health` | Backend health |
| GET | `/livez` | Is the server process up? (never touches a backend) |
| GET | `/readyz` | Can it serve requests right now? 200 or 503 with details |

### From OpenAI SDKs and tools

Point any OpenAI client at `http://localhost:8000/v1`. The API key can be any string; localforge
doesn't check it.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

reply = client.chat.completions.create(
    model="gemma4:12b",                      # any localforge model name, e.g. "ollama/qwen2.5:7b"
    messages=[
        {"role": "system", "content": "Answer in one short sentence."},
        {"role": "user", "content": "What is the capital of Japan?"},
    ],
    reasoning_effort="none",                 # Gemma 4: skip thinking; omit to let it think
)
print(reply.choices[0].message.content)

for chunk in client.chat.completions.create(
    model="gemma4:12b", stream=True,
    messages=[{"role": "user", "content": "Write a haiku about Rust."}],
):
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

Or with curl:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "ollama/qwen2.5:7b",
  "messages": [{"role": "user", "content": "Hello!"}]
}' | jq -r '.choices[0].message.content'
```

For tools with a settings screen (Open WebUI, Continue, Cline and similar), choose "OpenAI-compatible"
as the provider and enter `http://localhost:8000/v1` as the base URL.

What's supported:

- `messages` with `system`, `developer` (treated as system), `user` and `assistant` roles. Content is
  a string or a list of text parts.
- `temperature`, `max_tokens` / `max_completion_tokens`, `stream`, and
  `stream_options: {"include_usage": true}`.
- Thinking: `reasoning_effort: "none"` turns it off and any other value turns it on. You can also send
  `"think": true/false` (in the Python SDK, `extra_body={"think": False}`). The reasoning comes back as
  `message.reasoning_content`, or `delta.reasoning_content` when streaming.
- Responses carry real `usage`, plus a `timings` object (load, prefill and decode times) that OpenAI
  doesn't have.
- Other fields OpenAI clients send (`user`, `seed`, `top_p`, ...) are accepted and ignored.

Requests that need something localforge can't do yet are rejected with a 400 instead of being quietly
answered wrong: `n` greater than 1, `tools`, `tool` messages, image content, and JSON
`response_format`.

Errors use OpenAI's format (`{"error": {"message", "type", "param", "code"}}`), so the SDKs raise
their usual exceptions, such as `openai.NotFoundError` when the model isn't pulled. These checks happen
before streaming starts, so a missing model is a 404 even with `stream: true`.

### Generate text

```bash
curl -s localhost:8000/v1/inference -H 'Content-Type: application/json' -d '{
  "model": "gemma4:12b",
  "prompt": "Explain the difference between TCP and UDP in one paragraph.",
  "system": "You are a concise networking tutor.",
  "temperature": 0.7,
  "max_tokens": 1024
}'
```

The response has the answer, the model's reasoning, real token counts and timings:

```json
{
  "text": "TCP is connection-oriented ...",
  "thinking": "The user wants a short comparison ...",
  "model": "gemma4:12b",
  "usage": {"prompt_tokens": 31, "completion_tokens": 412, "total_tokens": 443},
  "timings": {"load_ms": 270.1, "prompt_eval_ms": 850.3, "eval_ms": 14210.0, "decode_tps": 29.0},
  "finish_reason": "stop",
  "latency_ms": 15402.7,
  "backend": "gemma4"
}
```

`finish_reason` is `"length"` when the response hit `max_tokens`.

### Thinking on or off

Gemma 4 reasons before answering, and that's usually most of the response time. Send `"think": false`
to skip it (much faster for simple requests) or `"think": true` to force it. Leave it out to use the
model's default. `max_tokens` counts thinking tokens too, so keep it generous when thinking is on.

### Stream a response

```bash
curl -N localhost:8000/v1/inference/stream -H 'Content-Type: application/json' \
  -d '{"prompt": "Write a haiku about distributed systems."}'
```

Events arrive in this order:

```
data: {"thinking": "..."}        reasoning tokens (thinking models only)
data: {"text": "..."}            answer tokens
data: {"done": true, "finish_reason": "stop", "usage": {...}, "timings": {...}}
data: {"error": "..."}           instead of "done", if generation fails
data: [DONE]
```

If the client disconnects, localforge stops the generation in Ollama and logs the request as `cancelled`.

From Python:

```python
import httpx, json

with httpx.stream("POST", "http://localhost:8000/v1/inference/stream",
                  json={"prompt": "Tell me a short story", "think": False}, timeout=None) as r:
    for line in r.iter_lines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        event = json.loads(line[6:])
        print(event.get("text", ""), end="", flush=True)
```

### Summarize

```bash
curl -s localhost:8000/v1/apps/summarize -H 'Content-Type: application/json' -d '{
  "text": "Paste your long text here...",
  "max_words": 100,
  "bullet_points": true
}'
```

### Code assistant

`task` is `explain`, `review` or `complete`.

```bash
curl -s localhost:8000/v1/apps/code -H 'Content-Type: application/json' \
  -d '{"code": "def add(a, b): return a + b", "task": "review"}'
```

### Embeddings

Requires `uv pip install -e ".[ml]"`. The model is downloaded from HuggingFace on first use.

```bash
curl -s localhost:8000/v1/apps/embeddings -H 'Content-Type: application/json' -d '{
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "input": ["The quick brown fox", "jumps over the lazy dog"]
}'
```

### Multilingual

```bash
curl -s localhost:8000/v1/inference -H 'Content-Type: application/json' \
  -d '{"prompt": "नमस्ते! KV-cache क्या होता है?", "think": false}' | jq .text
```

### Errors

| Status | When |
|--------|------|
| 404 | The model isn't pulled in Ollama (run `ollama pull <model>`) |
| 422 | The request body is invalid (400 on `/v1/chat/completions`, as in the OpenAI API) |
| 503 | Ollama isn't running or can't be reached |
| 500 | Anything else; the message comes from the backend |

### Slow responses?

Check these in order:

1. **On an Apple Silicon Mac, is Ollama native?** `file $(which ollama)` should say `arm64`. If it says
   `x86_64`, Ollama is running under Rosetta and can't use the GPU, which makes it around 10x slower.
   This happens when Homebrew was installed from a Rosetta terminal (it lives in `/usr/local` instead
   of `/opt/homebrew`). Install the Ollama app from [ollama.com](https://ollama.com/download), or
   native Homebrew, instead.
2. **Is the model on the GPU?** `curl -s localhost:8000/readyz` shows `gpu_percent` for each loaded
   model; 0 means it's running on the CPU. (`curl -s localhost:11434/api/ps` shows the raw
   `size_vram`.)
3. **Does the model fit in memory?** If the system is swapping, use a smaller model (see
   [Choosing a model](#choosing-a-model)).
4. **Is it thinking?** Gemma 4 can spend hundreds of tokens reasoning first. Send `"think": false`
   when you don't need it.
5. **Is it a cold start?** A large `load_ms` means the model was loaded for this request. See
   [Keeping models loaded](#keeping-models-loaded).

The request log's `load_ms`, `prompt_eval_ms` and `decode_tps` columns show where the time goes.

## Keeping models loaded

Loading a model into memory takes seconds, or more than a minute for big models on a slow disk.
Ollama unloads a model after 5 minutes without requests, so the next request pays that again. Two
settings avoid it:

```bash
# Keep models in memory for 30 minutes after their last request (-1 = until Ollama restarts)
# and load these at startup, so the first request is fast too.
OLLAMA_KEEP_ALIVE=30m PRELOAD_MODELS=gemma4:12b,ollama/qwen2.5:7b \
  .venv/bin/python -m uvicorn src.main:app --port 8000
```

Preloading runs in the background, so the server accepts requests straight away. Watch `/readyz`
to see when it's done:

```bash
curl -s localhost:8000/readyz | jq
```

```json
{
  "status": "ready",
  "default_model": "gemma4:26b",
  "checks": {
    "ollama": {"ok": true},
    "models": [
      {"model": "gemma4:26b", "backend": "gemma4", "pulled": true, "loaded": false, "ok": true},
      {"model": "ollama/qwen2.5:7b", "backend": "ollama", "pulled": true, "loaded": true,
       "gpu_percent": 100, "expires_at": "2026-12-06T21:10:51-08:00", "preload": "loaded", "ok": true}
    ]
  }
}
```

`/readyz` returns **200** only when Ollama is reachable, the default model is pulled, and every
preloaded model is in memory. Otherwise it returns **503** with the failing check (`"preload":
"loading"`, `"pulled": false`, or Ollama's connection error). Use it for container health checks
and load balancers. `/livez` only says the process is running, so use that for restart decisions.

Each model takes its full size in memory while loaded, so only keep loaded what fits (see
[Choosing a model](#choosing-a-model)).

## Model routing

The model name picks the backend:

| Model name | Backend | Sent to the backend as |
|------------|---------|------------------------|
| `gemma4:26b` | Gemma 4 (via Ollama, with Gemma's recommended sampling) | `gemma4:26b` |
| `ollama/qwen2.5:7b` | Ollama | `qwen2.5:7b` |
| `hf/gpt2`, `huggingface/gpt2` | HuggingFace Transformers | `gpt2` |
| anything else | Gemma 4 backend | unchanged |

## Looking at the request log

Every call to `/v1/chat/*`, `/v1/inference*` and `/v1/apps/*` writes one row to `localforge.db`, whether it
succeeded, failed or was cancelled:

```bash
sqlite3 -header -column localforge.db "
  SELECT timestamp, endpoint, model, finish_reason, completion_tokens,
         round(ttft_ms) AS ttft_ms, round(latency_ms) AS latency_ms, decode_tps
  FROM requestlog ORDER BY id DESC LIMIT 10;"
```

Compare models on your machine:

```bash
sqlite3 -header -column localforge.db "
  SELECT model, count(*) AS n, round(avg(decode_tps), 1) AS tok_per_s,
         round(avg(ttft_ms)) AS avg_ttft_ms, round(avg(load_ms)) AS avg_load_ms
  FROM requestlog WHERE success GROUP BY model;"
```

Columns: `timestamp, endpoint, model, backend, stream, status_code, success, finish_reason, error,
prompt_tokens, completion_tokens, latency_ms, ttft_ms, load_ms, prompt_eval_ms, eval_ms, decode_tps`.

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama is running |
| `DEFAULT_MODEL` | `gemma4:26b` | Model used when a request doesn't name one. Any model name from [Model routing](#model-routing) |
| `OLLAMA_KEEP_ALIVE` | Ollama's default, 5m | How long models stay in memory after a request: `30m`, `2h`, seconds, or `-1` for forever |
| `PRELOAD_MODELS` | none | Comma-separated models to load at startup, e.g. `gemma4:12b,ollama/qwen2.5:7b` |
| `LOG_LEVEL` | `info` | `debug`, `info`, `warning` or `error` |

On a 16–24 GB machine, `DEFAULT_MODEL=gemma4:12b` is a better default than 26b.

## Development

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q        # tests use fake backends, no Ollama needed
```

- Work on a branch and open a pull request against `main`. GitHub Actions runs the tests on
  Python 3.11 and 3.13 for every pull request and every push to `main`.
- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`; CI fails if
  the lockfile is out of date.
- Architecture, the backend contract and design decisions are in [DESIGN.md](DESIGN.md).
- To add a backend, subclass `Backend` in `src/backends/base.py` and register a prefix in
  `src/engine/engine.py`.

```
src/
├── api/          HTTP routes and the request-logging middleware
├── apps/         Summarizer, code assistant, embeddings
├── backends/     Ollama, Gemma 4 and HuggingFace adapters
├── db/           SQLite request log
├── engine/       Model routing
├── models/       Request and response schemas
└── main.py       App entry point
```

## Limitations

- No authentication. Run it on localhost or a trusted network only.
- The default model, `gemma4:26b`, is too large for machines with less than ~32 GB of RAM.
- The OpenAI-compatible endpoint covers chat only: no tool calling, images, JSON mode or `n` > 1 yet,
  and no `/v1/completions` or `/v1/embeddings`.

## Roadmap

- [x] Stream Gemma 4 thinking; real token counts and timings; log every request
- [x] OpenAI-compatible `POST /v1/chat/completions`
- [ ] Tool calling and JSON mode on `/v1/chat/completions`
- [x] `/readyz` readiness check and keeping models loaded between requests
- [x] Read `DEFAULT_MODEL` and `LOG_LEVEL` from the environment
- [ ] API-key authentication
