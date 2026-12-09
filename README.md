# localforge

**Private inferencing workbench — set up, tune, optimize, and benchmark open-source LLMs on your Mac or Linux laptop.**

[![tests](https://github.com/rohilla-aditya/localforge/actions/workflows/tests.yml/badge.svg)](https://github.com/rohilla-aditya/localforge/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

One lightweight FastAPI service sitting above the local runtimes on your machine (**Ollama**, **Apple Silicon MLX**, HuggingFace Transformers, and **Gemma 4**). It gives every local model one OpenAI-compatible HTTP API, tunes your hardware for higher `tok/s`, lifts small open-source models with self-healing JSON & syntax verification, logs real `Load / Prefill / Decode` metrics to SQLite, and ships a zero-build `/ui` workbench plus personal evals, zero-infra local RAG, and offline git diff reviews.

No cloud, no API keys, no data leaving your machine.

## Your first 5 minutes with local AI

1. **Make sure your GPU is actually on:** `uv run localforge doctor --fix` checks your RAM, catches Rosetta `x86_64` Ollama on Apple Silicon (~10× slower), and starts native `arm64` Metal automatically.
2. **Start the workbench:** `uv run localforge serve --open` launches the API and opens `http://localhost:8000/ui` — click **⬇ Models** to see which models fit your RAM and pull them with live progress.
3. **See how LLM inference really works:** Send a prompt in **Playground**, then open **Observability** to inspect real **Load**, **Prefill**, **Decode**, **TTFT**, and **GPU VRAM %** (explained with diagrams in [How local inference works](#how-local-inference-works-load-prefill--decode)).
4. **Pick the best model & plug in your tools:** Compare 2+ models blindly in the **LLM Arena** (plotting Quality vs. `tok/s`), then click **⚡ Connect** for ready-to-paste Python OpenAI SDK, `curl`, Continue, Cline, and Open WebUI configs.

## What it's for

- **A private ChatGPT-style backend.** Point a chat UI, script or agent at `localhost:8000` and keep
  prompts and data on your machine (code under NDA, personal notes, customer data).
- **A drop-in for tools that speak the OpenAI API.** The OpenAI SDKs, LangChain, LlamaIndex, Open WebUI,
  editor plugins and most agent frameworks can use your local models by changing one base URL.
- **Building AI features without paying per token.** Prototype summarization, code review or RAG
  against a local model, then swap the model name when you're ready.
- **Comparing & evaluating local models.** Every request records real token counts, load time,
  prompt-processing time and decode speed to SQLite, visualized at `/ui`. Use the built-in **LLM-as-a-Judge
  Arena** to test multiple models on the same prompt blindly and plot quality vs. tokens/sec on your own hardware.
- **Watching a model reason.** Gemma 4 thinks before it answers. localforge streams that reasoning
  separately from the answer, and can turn it off when you just want speed.
- **Multilingual and Indic-language work.** Gemma 4 handles Hindi and other Indic languages, and the
  default system prompt asks it to answer in the language it was asked in.
- **Embeddings for search and RAG.** Generate embeddings locally via `/v1/embeddings` (Ollama or sentence-transformers).
- **Learning how inference serving works.** The code is small and readable: routing, streaming,
  backpressure on disconnect, metrics, migrations. See [DESIGN.md](DESIGN.md).

## Built-in `/ui` workbench

Served directly from FastAPI at `http://localhost:8000/ui` — zero Node build step, works 100% offline.

### Observability dashboard
Track live `Load / Prefill / Decode` latency phases, decode `tok/s` trends, median/p95 TTFT, GPU VRAM %, and every request in SQLite:

![localforge Observability dashboard](docs/assets/ui_observability.png)

### LLM-as-a-Judge Arena
Test multiple local models side-by-side on the same prompt and let a judge model score anonymized outputs (`Blind A`, `Blind B`, …) against a structured rubric:

![localforge LLM-as-a-Judge Arena](docs/assets/ui_arena.png)

### Quality vs. Speed Leaderboard, Model Manager & Playground
<details>
<summary>View Leaderboard, Model Manager, and Playground screenshots</summary>

**Model Manager — Hardware-aware recommendations, evergreen upgrades, and editable Role Aliases**
![localforge Model Manager](docs/assets/ui_model_manager.png)

**Leaderboard — Quality vs. Decode Speed**
![localforge Leaderboard](docs/assets/ui_leaderboard.png)

**Playground — Local streaming chat with live TTFT & tok/s**
![localforge Playground](docs/assets/ui_playground.png)

</details>

## Where localforge fits in the local LLM stack

Local AI tools generally fall into two layers:

- **Inference Runtimes** (*execute model weights on GPU/CPU*): **Ollama**, **llama.cpp**, **vLLM / SGLang**, **MLX-LM**
- **Gateways, Control Planes & Frontends** (*sit in front of runtimes to unify APIs, add observability, evaluation, or UI*): **`localforge`**, **LiteLLM**, **LocalAI**, **Open WebUI**

`localforge` is **not** a replacement for Ollama, `llama.cpp`, or vLLM — it sits in front of local runtimes (Ollama and HuggingFace today, extensible via `Backend` in `src/backends/base.py`) as a lightweight, zero-infra **local LLM workbench and control plane**:

| Tool | Layer | Best used for |
|------|-------|---------------|
| **Ollama / llama.cpp / MLX-LM** | Inference runtime | Running GGUF / MLX weights fast on a laptop or workstation |
| **vLLM / SGLang** | Inference runtime | High-concurrency production serving on NVIDIA/AMD GPU servers |
| **LiteLLM** | Enterprise proxy | Multi-provider cloud + local routing, budgets, and RBAC (typically with Postgres + external tracing) |
| **LocalAI** | All-in-one server | Multi-modal local OpenAI drop-in (text, image gen, audio/Whisper) |
| **Open WebUI** | Consumer chat frontend | Full ChatGPT-style web app with user accounts, chat history, and document folders |
| **`localforge`** | **Local gateway + eval workbench** | **Single-process OpenAI drop-in + zero-config SQLite latency/VRAM observability (`/ui`) + blind LLM-as-a-Judge Arena to benchmark open-source models on your own hardware** |

## Quick start (macOS or Linux)

You need macOS or Linux, [Ollama](https://ollama.com/), Python 3.11+ and [uv](https://github.com/astral-sh/uv).

### Option 1: Try immediately with `uvx` (no `git clone`)

```bash
uvx --from git+https://github.com/rohilla-aditya/localforge localforge init
uvx --from git+https://github.com/rohilla-aditya/localforge localforge serve --open
```

### Option 2: Clone for local development

```bash
git clone https://github.com/rohilla-aditya/localforge.git
cd localforge

# 1. Install localforge (and optional dev tools)
uv sync --extra dev
# add --extra ml for HuggingFace models and sentence-transformers embeddings (pulls torch, ~2 GB)

# 2. Profile your hardware & download right-sized starter models (asks explicit permission first)
uv run localforge init

# 3. Start the server (auto-enables native arm64 GPU) and open /ui
uv run localforge serve --open
```

### Evergreen model upgrades & role aliases

Open-source models improve every few months. `localforge` ships an offline-first model catalog (`src/catalog/models.json`) with hardware tiers and upgrade lineage, plus stable **role aliases** (`general`, `code`, `fast`, `reasoning`, `embed`) so your scripts and editor plugins never hardcode stale model tags:

```bash
# Check if newer open-source models fit your RAM & disk (opt-in --refresh fetches latest catalog)
uv run localforge upgrade --check --refresh

# Download upgrades with explicit permission, optionally benchmark old vs. new in the Arena, and update aliases
uv run localforge upgrade --benchmark
```

Point Continue, Cline, or your Python OpenAI SDK at `"model": "code"` or `"model": "general"` once — when you confirm an upgrade, every connected tool uses the newer model automatically.

### What's new in v0.2 — Performance, Quality Boost & Private Workflows

1. **Maximize `tok/s` (`localforge tune`, `localforge bench`, MLX & `model="smart"`):**
   - `uv run localforge tune --apply --restart-ollama` activates `OLLAMA_FLASH_ATTENTION=1`, tier-matched KV-cache quantization (`q8_0`/`q4_0`), `keep_alive` pinning, stable bucketed `num_ctx`, and per-model sampling defaults.
   - Native Apple Silicon **`MLXBackend` (`mlx/<model>`)** connects to `mlx_lm.server` (including speculative decoding `--draft-model`) with real TTFT & `tok/s` telemetry.
   - **`model="smart"`** routes quick prompts to `fast` and escalates coding/reasoning/tool prompts to `code` or `reasoning` in `<1 ms`.
   - `uv run localforge bench ollama/qwen2.5:7b mlx/mlx-community/Qwen3-8B-4bit` compares TTFT and decode `tok/s` side by side.
2. **Extract more from small open-source models (Self-Healing JSON/Tools & Verified Modes):**
   - Automatic JSON Schema & tool-call validation + 1-shot targeted repair on `/v1/chat/completions` (disable anytime via `X-Localforge-Repair: false`).
   - **`model="code-verified"`** statically checks fenced Python (`ast.parse`) and JSON blocks with zero execution and auto-fixes syntax errors before returning.
   - **`model="verified"`** runs a 2-pass Draft → Critique & Refine loop for higher accuracy on reasoning tasks.
3. **High-retention private workflows (zero Docker, 100% offline):**
   - **Personal Eval Suites (`localforge eval run starter --models a,b`):** Test upgrades on *your own prompts* with deterministic assertions (`contains`, `regex`, `json_schema`, `python_syntax`) before promoting role aliases.
   - **Zero-Infra Local Hybrid RAG (`localforge index ./my-repo --name repo` & `localforge ask "..." -c repo`):** Pure SQLite FTS5 BM25 + local embeddings fused with Reciprocal Rank Fusion and inline `[path#Lstart-Lend]` citations.
   - **Private Git Diff Review (`localforge review`):** Review staged or unstaged diffs locally with your `code` model — zero proprietary code leaves your laptop.

Inside **http://localhost:8000/ui**, you can:
- Click **⬇ Models** to pull hardware-recommended starter models (e.g. `gemma4:12b` + `ollama/qwen2.5:7b`) with live download progress — or run `bash scripts/setup_gemma4.sh` from the terminal.
- Chat immediately in **Playground**, run blind multi-model comparisons in **LLM Arena**, inspect **Observability** latency/VRAM charts, or click **⚡ Connect** for copyable Python SDK, `curl`, Continue, Cline, and Open WebUI configs.

Or test from the terminal (omitting `"model"` automatically picks the best pulled model for your RAM):

```bash
curl -s localhost:8000/v1/inference -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain KV-cache in one sentence.", "think": false}' | jq .text
```

Interactive API docs are at http://localhost:8000/docs, and the built-in **Playground, Observability & LLM Arena UI** is at http://localhost:8000/ui.

### CLI commands

| Command | What it does |
|---------|--------------|
| `localforge init [--minimal] [--yes]` | Profiles chip/RAM/disk, shows recommended starter models + GB size, and downloads only with your explicit permission |
| `localforge upgrade [--check] [--refresh] [--benchmark]` | Finds newer fitting models that supersede installed ones, downloads with permission, benchmarks old vs. new in the Arena, and updates role aliases |
| `localforge doctor [--fix]` | Checks RAM, native Apple Silicon `arm64` vs. Rosetta, Ollama reachability, GPU VRAM offload, and pulled models (`--fix` auto-switches to native `arm64`, `--json` supported) |
| `localforge serve [--port 8000] [--model ...] [--open]` | Auto-starts native Ollama, starts localforge, and optionally opens `/ui` in your browser |
| `localforge stats [--hours 24]` | Prints per-model `tok/s`, TTFT, and latency table from SQLite |
| `localforge models` | Lists pulled models, available upgrades, active role aliases, and hardware-fit recommendations |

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

When `"model"` is omitted (or set to `"auto"`), localforge checks `DEFAULT_MODEL`, then picks the best already-pulled model for your RAM (preferring `gemma4:e4b` under 12 GB, `gemma4:12b` on 12–31 GB, and `gemma4:26b` on 32 GB+).

## Using the API

| Method | Path | What it does |
|--------|------|--------------|
| POST | `/v1/chat/completions` | OpenAI-compatible chat (multi-turn, streaming, JSON mode, tool calling) |
| POST | `/v1/embeddings` | OpenAI-compatible text embeddings (Ollama or HuggingFace) |
| POST | `/v1/inference` | Generate a full response |
| POST | `/v1/inference/stream` | Stream a response as server-sent events |
| POST | `/v1/apps/summarize` | Summarize text (prose or bullet points) |
| POST | `/v1/apps/code` | Explain, review or complete code |
| POST | `/v1/apps/embeddings` | Text embeddings (needs the `ml` extra) |
| POST | `/v1/arena/runs` | LLM-as-a-Judge Arena: run & blindly score multiple models |
| POST | `/v1/arena/runs/stream` | Stream an Arena run live over SSE |
| GET | `/v1/arena/leaderboard` | Persistent model quality & speed leaderboard across runs |
| GET | `/v1/stats/summary` | Aggregated request KPIs, p50/p95 TTFT, and per-model latency breakdown |
| GET | `/v1/stats/logs` | Paginated, filterable view of `requestlog` |
| GET | `/v1/system` | Host RAM, backend health, and loaded Ollama models (RAM vs. VRAM) |
| GET | `/ui` | Built-in zero-build Observability Dashboard, LLM Arena & Leaderboard UI |
| GET | `/v1/models` | List models across all backends (also in OpenAI's format) |
| GET | `/v1/models/recommended` | Hardware-tailored catalog recommendations, starter stack, upgrades, and role aliases |
| POST | `/v1/models/catalog/refresh` | Opt-in fetch of the latest open-source model catalog JSON |
| GET / PUT | `/v1/models/aliases` | Inspect or pin role aliases (`general`, `code`, `fast`, `reasoning`, `embed`) |
| POST | `/v1/models/pull` | Pull a model into Ollama with live SSE download progress |
| POST | `/v1/models/unload` | Evict a loaded model from Ollama RAM/VRAM (`keep_alive: 0`) |
| DELETE | `/v1/models/{model_id}` | Remove a downloaded model from local Ollama storage |
| GET | `/health` | Backend health |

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

- `messages` with `system`, `developer` (treated as system), `user`, `assistant` (including `tool_calls`), and `tool` roles. Content is a string or a list of text parts.
- `temperature`, `max_tokens` / `max_completion_tokens`, `stop` (up to 4 sequences), `stream`, and `stream_options: {"include_usage": true}`.
- Structured outputs: `response_format: {"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"schema": {...}}}` (on Ollama/Gemma 4 backends).
- Tool / function calling: `tools`, `tool_choice` (`"auto"` or `"none"`), returning `tool_calls` (streaming and non-streaming) with `finish_reason: "tool_calls"`.
- Embeddings: `POST /v1/embeddings` with `ollama/<model>` (via Ollama's batch `/api/embed`) or `sentence-transformers/<model>` / `hf/<model>`.
- Thinking: `reasoning_effort: "none"` turns it off and any other value turns it on. You can also send
  `"think": true/false` (in the Python SDK, `extra_body={"think": False}`). The reasoning comes back as
  `message.reasoning_content`, or `delta.reasoning_content` when streaming.
- Responses carry real `usage`, plus a `timings` object (load, prefill and decode times) that OpenAI
  doesn't have.
- Other fields OpenAI clients send (`user`, `seed`, `top_p`, ...) are accepted and ignored.

Requests that need something localforge can't do yet are rejected with a 400 instead of being quietly
answered wrong: `n` greater than 1, image content, `tool_choice` other than `"auto"`/`"none"`, and `base64` embedding encoding.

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

### LLM-as-a-Judge Arena

Evaluate multiple local models on the same prompt and let a stronger local judge model score and rank them blindly (candidate names are hidden as `Candidate A`, `B`, ... in randomized order):

```bash
curl -s localhost:8000/v1/arena/runs -H 'Content-Type: application/json' -d '{
  "prompt": "Explain KV-cache in two sentences.",
  "candidates": ["gemma4:e4b", "gemma4:12b", "ollama/qwen2.5:7b"],
  "judge_model": "gemma4:26b"
}' | jq '{winner: .winner_model, summary: .judge_summary, ranking: [.candidates[] | {model, rank, overall_score, tps: .timings.decode_tps}]}'
```

Stream candidate generation and judging live with `POST /v1/arena/runs/stream`, inspect past runs via `GET /v1/arena/runs`, and query the aggregated quality + speed leaderboard at `GET /v1/arena/leaderboard`.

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

## How local inference works: Load, Prefill & Decode

Every local LLM request goes through three distinct phases — the exact three segments shown in `/ui`'s **Observability** tab and stored in `localforge.db`:

![How local LLM inference works: Load, Prefill, and Decode](docs/assets/inference_lifecycle.svg)

```mermaid
flowchart LR
    Req["Prompt + History"] --> Load["1. Load<br/>(load_ms)<br/>SSD → RAM/VRAM"]
    Load --> Prefill["2. Prefill<br/>(prompt_eval_ms)<br/>All N prompt tokens in parallel"]
    Prefill --> KV[("KV-Cache<br/>(Keys & Values)")]
    Prefill -- "Token #1 → TTFT" --> Decode["3. Decode Loop<br/>(eval_ms · decode_tps)<br/>1 token at a time"]
    KV -. "Reused each step" .-> Decode
    Decode --> Log[("SQLite + /ui")]
```

1. **Load (`load_ms`, amber)** — Copies model weights from SSD into RAM/VRAM. Only happens on a cold start (after Ollama evicts an idle model). Warm requests skip Load (`~0 ms`).
2. **Prefill (`prompt_eval_ms`, blue)** — Reads your entire prompt (system message + chat history + user message) **in parallel** in a single GPU matrix-matrix multiply (GEMM), builds the **KV-cache** (saved Key/Value vectors for every input token), and emits **token #1**.
   - **TTFT (Time to First Token) ≈ `load_ms` + `prompt_eval_ms`.**
   - **Bottleneck:** GPU **compute (FLOPS)** — fast on Metal/CUDA (hundreds to thousands of prompt tokens/sec).
3. **Decode (`eval_ms` & `decode_tps`, green)** — Generates every remaining token **one by one** (autoregressively), reading the model's active weights plus the KV-cache on every step.
   - **Bottleneck:** **Memory bandwidth (GB/s)**, not raw GPU compute:
     ```text
     max decode tok/s ≈ Memory Bandwidth (GB/s) ÷ Active Model Size (GB)
     ```
   - That's why a ~4.6 GB 7B model jumps from **~3.8 tok/s** on CPU/Rosetta (`0% GPU`) to **~39+ tok/s** on Apple M4 Pro Metal (`100% GPU`), and why MoE models like `gemma4:26b` (~3.8B *active* params per token) decode fast as long as all ~16 GB fits in RAM without swapping.

### Reading your observability metrics

| Metric | Phase | What a high / bad value means | How to fix it |
|--------|-------|-------------------------------|---------------|
| `load_ms` | Load | Cold start — model wasn't resident in VRAM yet | Send a second request (model stays warm for 5 min) or use a smaller model |
| `prompt_eval_ms` | Prefill | Long prompt/chat history, or CPU-only prefill | Trim long context, or ensure `100% GPU` offload |
| `ttft_ms` | Load + Prefill | Time until the client sees the very first token | Keep model warm + run on GPU |
| `eval_ms` / `decode_tps` | Decode | Memory-bandwidth bound, swapping, CPU-only, or long thinking | Run `localforge doctor --fix`, pick a RAM-fit model, or set `"think": false` |

### Slow responses?

Start with the built-in diagnostic (and auto-fixer):

```bash
uv run localforge doctor          # checks RAM, Rosetta x86_64 vs native arm64, GPU VRAM%, and models
uv run localforge doctor --fix    # automatically switches Rosetta Ollama to native arm64 Metal
```

Or check manually:

1. **Is Ollama running native `arm64` on Apple Silicon?** Even if `/usr/local/bin/ollama` is universal, an Intel Homebrew service (`/usr/local/Cellar/ollama/...`) runs under Rosetta at `0% GPU` (~10× slower). `localforge serve` and `localforge doctor --fix` detect and replace it automatically.
2. **Is the model on the GPU?** Check the topbar pill in `/ui` (green `100% GPU` vs. amber `0% GPU`), or `curl -s localhost:11434/api/ps`.
3. **Does the model fit in memory?** If the system is swapping, pick a smaller model in **⬇ Models** (see [Choosing a model](#choosing-a-model)).
4. **Is it thinking?** Gemma 4 can spend hundreds of tokens reasoning during Decode before printing the final answer. Send `"think": false` (or toggle **Thinking: Off** in Playground) when you just want speed.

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
| `DEFAULT_MODEL` | `auto` (best pulled / RAM-fit) | Default model when `"model"` is omitted or `"auto"` |
| `LOG_LEVEL` | `INFO` | Python/Uvicorn log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `DATABASE_URL` | `sqlite+aiosqlite:///./localforge.db` | SQLite database URL for request logs & Arena runs |
| `CORS_ALLOW_ORIGINS` | `localhost` / `127.0.0.1` | Comma-separated allowed browser CORS origins |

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
├── api/          HTTP routes, stats/system APIs, and request-logging middleware
├── apps/         Summarizer, code assistant, embeddings, LLM-as-a-Judge Arena
├── backends/     Ollama, Gemma 4 and HuggingFace adapters
├── db/           SQLite request log and Arena persistence
├── engine/       Model routing
├── models/       Request and response schemas
├── ui/           Zero-build Observability & Arena web app (/ui)
└── main.py       App entry point
```

## Limitations

- No authentication. Run it on localhost or a trusted network only.
- The OpenAI-compatible endpoints cover chat (including JSON mode and tool calling) and embeddings: no image inputs, `n` > 1, or legacy `/v1/completions` yet.

## Roadmap

- [x] Stream Gemma 4 thinking; real token counts and timings; log every request
- [x] OpenAI-compatible `POST /v1/chat/completions`
- [x] Tool calling, `stop` sequences, JSON/schema mode, and `POST /v1/embeddings`
- [x] LLM-as-a-Judge local Arena (`POST /v1/arena/runs` + leaderboard)
- [x] Zero-build `/ui` Playground, Observability Dashboard, Model Manager & Arena frontend
- [x] `localforge` CLI (`doctor`, `serve`, `stats`, `models`) & smart RAM-aware default model
- [x] Read `DEFAULT_MODEL` and `LOG_LEVEL` from the environment
- [x] Hardware-aware evergreen model catalog (`models.json`), consent-first `localforge init` & `localforge upgrade`, and role aliases
- [ ] Apple Silicon `mlx/` backend (`mlx-lm`) for MLX vs. Ollama Arena benchmarking
- [ ] Vision (`image_url`) support and batch JSONL eval suites in the Arena
- [ ] `/readyz` readiness check and concurrency limiter (`MAX_CONCURRENT_REQUESTS`)
- [ ] API-key authentication
