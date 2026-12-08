#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_gemma4.sh — Set up Gemma 4 with Localforge
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

BOLD="\033[1m"
GREEN="\033[0;32m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
CYAN="\033[0;36m"
RESET="\033[0m"

info()    { echo -e "${CYAN}${BOLD}[info]${RESET}  $*"; }
success() { echo -e "${GREEN}${BOLD}[ok]${RESET}    $*"; }
warn()    { echo -e "${YELLOW}${BOLD}[warn]${RESET}  $*"; }
error()   { echo -e "${RED}${BOLD}[error]${RESET} $*"; exit 1; }

echo -e "\n${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${BOLD}  Localforge — Gemma 4 Setup${RESET}"
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}\n"

# ── Step 1: Check Ollama is installed ────────────────────────────────────────
info "Checking Ollama installation…"
if ! command -v ollama &>/dev/null; then
    error "Ollama is not installed. Install it first:\n  macOS:  brew install ollama\n  Linux:  curl -fsSL https://ollama.ai/install.sh | sh\n  Docs:   https://ollama.ai"
fi
success "Ollama found: $(ollama --version 2>/dev/null || echo 'version unknown')"

# ── Step 2: Check / start Ollama server ──────────────────────────────────────
info "Checking Ollama server at localhost:11434…"
if curl -sf http://localhost:11434/ >/dev/null 2>&1; then
    success "Ollama server is running."
else
    warn "Ollama server not running. Starting it in the background…"
    ollama serve &>/tmp/ollama.log &
    OLLAMA_PID=$!
    sleep 3
    if curl -sf http://localhost:11434/ >/dev/null 2>&1; then
        success "Ollama server started (PID $OLLAMA_PID)."
    else
        error "Failed to start Ollama. Check /tmp/ollama.log for details."
    fi
fi

# ── Step 3: Detect RAM and select variant ────────────────────────────────────
info "Detecting available RAM…"
if [[ "$(uname)" == "Darwin" ]]; then
    TOTAL_RAM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
else
    TOTAL_RAM_GB=$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1048576 ))
fi
success "Total RAM: ${TOTAL_RAM_GB} GB"

if   (( TOTAL_RAM_GB >= 32 )); then
    VARIANT="gemma4:26b"
    REASON="≥32 GB RAM — using 26B MoE (best quality, ~3.8B active params)"
elif (( TOTAL_RAM_GB >= 12 )); then
    VARIANT="gemma4:12b"
    REASON="12–31 GB RAM — using 12B (balanced, avoids swapping on 16–24 GB machines)"
else
    VARIANT="gemma4:e4b"
    REASON="<12 GB RAM — using e4b (fastest, CPU-friendly)"
fi
info "Selected variant: ${BOLD}${VARIANT}${RESET}  (${REASON})"

# ── Step 4: Pull the model ───────────────────────────────────────────────────
info "Pulling ${VARIANT} from Ollama registry…"
echo -e "  ${YELLOW}This may take a few minutes depending on your connection.${RESET}"
echo ""
ollama pull "$VARIANT"
echo ""
success "Model pulled: ${VARIANT}"

# ── Step 5: Quick smoke test ─────────────────────────────────────────────────
info "Running a quick smoke test…"
RESPONSE=$(ollama run "$VARIANT" "Reply with exactly: READY" 2>/dev/null || true)
if echo "$RESPONSE" | grep -qi "READY"; then
    success "Model responds correctly."
else
    warn "Smoke test response: '${RESPONSE}' (model may still be loading — that's okay)"
fi

# ── Done ─────────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}"
echo -e "${GREEN}${BOLD}  Setup complete!${RESET}"
echo -e "${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${RESET}\n"
echo -e "Start the inference server:"
echo -e "  ${CYAN}uv run uvicorn src.main:app --reload --port 8000${RESET}\n"
echo -e "Test it:"
echo -e "  ${CYAN}curl -s -X POST http://localhost:8000/v1/inference \\"
echo -e "    -H 'Content-Type: application/json' \\"
echo -e "    -d '{\"model\": \"${VARIANT}\", \"prompt\": \"नमस्ते! आप कैसे हैं?\"}' | jq .${RESET}\n"
echo -e "Or in English:"
echo -e "  ${CYAN}curl -s -X POST http://localhost:8000/v1/inference \\"
echo -e "    -H 'Content-Type: application/json' \\"
echo -e "    -d '{\"prompt\": \"Explain KV-cache in one sentence.\"}' | jq .text${RESET}\n"
