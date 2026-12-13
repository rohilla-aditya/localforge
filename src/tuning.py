"""
Hardware-aware runtime tuning, stable context bucketing, and per-model optimal sampling profiles.

Sits above inference runtimes (Ollama, MLX) to maximize tok/s and prevent GPU->CPU spillover
without rewriting inference kernels.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any

from src.catalog.registry import _JSON_FILE_CACHE, _read_json_cached, load_catalog, localforge_home
from src.hardware import HardwareProfile

# Stable power-of-two context buckets avoid thrashing/reloading KV cache on every turn.
CTX_BUCKETS = (4096, 8192, 16384, 32768)

TIER_MAX_CTX = {
    "8gb": 8192,
    "16gb": 16384,
    "24gb": 32768,
    "32gb+": 32768,
}

# Family-level curated optimal sampling profiles (used only as gentle defaults when enabled).
FAMILY_SAMPLING_DEFAULTS: dict[str, dict[str, Any]] = {
    "qwen": {"top_p": 0.9, "top_k": 20, "repeat_penalty": 1.05, "recommended_temp": 0.6},
    "gemma": {"top_p": 0.95, "top_k": 64, "repeat_penalty": 1.0, "recommended_temp": 0.7},
    "deepseek": {"top_p": 0.95, "top_k": 40, "repeat_penalty": 1.05, "recommended_temp": 0.6},
    "llama": {"top_p": 0.9, "top_k": 40, "repeat_penalty": 1.1, "recommended_temp": 0.6},
}


@dataclass(frozen=True)
class RuntimeTuning:
    tier: str
    env: dict[str, str]
    max_ctx_bucket: int
    default_keep_alive: str
    bucket_ctx_enabled: bool
    mlx_recommended: bool
    mlx_base_url: str
    mlx_hint: str | None
    tips: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommend_tuning(profile: HardwareProfile) -> RuntimeTuning:
    """Compute hardware-tailored Ollama & MLX tuning recommendations."""
    tier = profile.tier
    kv_cache_type = "q4_0" if tier == "8gb" else "q8_0"
    num_parallel = "1" if tier in ("8gb", "16gb") else "2"
    keep_alive = "10m" if tier == "8gb" else "15m"
    max_ctx = TIER_MAX_CTX.get(tier, 16384)

    env = {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": kv_cache_type,
        "OLLAMA_KEEP_ALIVE": keep_alive,
        "OLLAMA_NUM_PARALLEL": num_parallel,
    }

    mlx_recommended = profile.gpu_vendor == "apple"
    mlx_base_url = os.environ.get("MLX_BASE_URL", "http://localhost:8080/v1").rstrip("/")
    mlx_hint = None
    tips = [
        f"Enable Flash Attention + {kv_cache_type} KV-cache quantization to cut long-context VRAM ~50% and prevent CPU spillover.",
        f"Keep hot models pinned with OLLAMA_KEEP_ALIVE={keep_alive} to eliminate cold-start reloads between turns.",
        f"Cap dynamic context windows at {max_ctx} tokens ({tier} tier) using stable buckets (4k/8k/16k/32k).",
    ]
    if mlx_recommended:
        mlx_hint = (
            "uvx --from mlx-lm mlx_lm.server --model mlx-community/Qwen3-8B-4bit "
            "--draft-model mlx-community/Qwen3-0.6B-4bit --port 8080"
        )
        tips.append(
            "Apple Silicon detected: native MLX (`mlx/<model>`) with a tiny draft model can boost tok/s 1.3×–2× over GGUF."
        )

    return RuntimeTuning(
        tier=tier,
        env=env,
        max_ctx_bucket=max_ctx,
        default_keep_alive=keep_alive,
        bucket_ctx_enabled=True,
        mlx_recommended=mlx_recommended,
        mlx_base_url=mlx_base_url,
        mlx_hint=mlx_hint,
        tips=tips,
    )


def estimate_tokens(messages: list[dict] | None = None, prompt: str | None = None, system: str | None = None) -> int:
    """Fast deterministic token count estimate (~3.5 chars/token + per-message framing)."""
    chars = 0
    overhead = 0
    if messages:
        for m in messages:
            content = m.get("content") or ""
            chars += len(str(content))
            if m.get("tool_calls"):
                chars += len(json.dumps(m["tool_calls"]))
            overhead += 12
    if prompt:
        chars += len(prompt)
    if system:
        chars += len(system)
    return max(1, int(chars / 3.5) + overhead)


def bucket_num_ctx(
    estimated_prompt_tokens: int,
    max_tokens: int = 1024,
    tier: str = "16gb",
) -> int:
    """
    Pick the smallest stable power-of-2 context bucket that fits prompt + generation headroom,
    capped by the host's hardware memory tier.
    """
    needed = max(1, estimated_prompt_tokens) + min(max(256, max_tokens), 4096) + 256
    cap = TIER_MAX_CTX.get(tier, 16384)
    for b in CTX_BUCKETS:
        if b >= needed and b <= cap:
            return b
    return cap


def get_model_sampling_profile(model_id: str) -> dict[str, Any]:
    """Return curated sampling defaults for a catalog model (or family fallback)."""
    cleaned = model_id.strip().lower()
    bare = cleaned.removeprefix("ollama/").removeprefix("mlx/")

    try:
        catalog = load_catalog()
        for entry in catalog.get("models", []):
            eid = str(entry.get("id", "")).lower()
            oname = str(entry.get("ollama_name", "")).lower()
            mname = str(entry.get("mlx_name", "")).lower()
            if cleaned == eid or bare in (oname, eid.removeprefix("ollama/"), mname):
                profile = dict(FAMILY_SAMPLING_DEFAULTS.get(str(entry.get("family", "")).lower(), {}))
                if isinstance(entry.get("sampling_defaults"), dict):
                    profile.update(entry["sampling_defaults"])
                return profile
    except Exception:
        pass

    for fam, defaults in FAMILY_SAMPLING_DEFAULTS.items():
        if fam in bare:
            return dict(defaults)
    return {}


# ── Config persistence (~/.localforge/config.json) ──────────────────────────

def _config_path():
    return localforge_home() / "config.json"


def load_tuning_config() -> dict[str, Any]:
    path = _config_path()
    try:
        data = _read_json_cached(path)
        val = data.get("tuning", {}) if isinstance(data, dict) else {}
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def save_tuning_config(tuning: dict[str, Any]) -> dict[str, Any]:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    existing["tuning"] = tuning
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    _JSON_FILE_CACHE.pop(str(path), None)
    return tuning
