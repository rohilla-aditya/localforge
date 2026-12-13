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

TIER_NUM_BATCH = {
    "8gb": 512,
    "16gb": 1024,
    "24gb": 1024,
    "32gb+": 2048,
}

# Sticky per-model num_ctx floor: avoids shrinking num_ctx mid-session and thrashing Ollama KV cache.
_STICKY_CTX: dict[str, int] = {}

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
    recommended_num_batch: int
    recommended_num_thread: int | None
    default_keep_alive: str
    bucket_ctx_enabled: bool
    mlx_recommended: bool
    mlx_base_url: str
    mlx_hint: str | None
    llamacpp_base_url: str
    llamacpp_hint: str
    tips: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommended_num_batch(tier: str) -> int:
    return TIER_NUM_BATCH.get(tier, 1024)


def recommend_tuning(profile: HardwareProfile) -> RuntimeTuning:
    """Compute hardware-tailored Ollama, MLX, and llama-server tuning recommendations."""
    tier = profile.tier
    kv_cache_type = "q4_0" if tier == "8gb" else "q8_0"
    num_parallel = "1" if tier in ("8gb", "16gb") else "2"
    keep_alive = "10m" if tier == "8gb" else "15m"
    max_ctx = TIER_MAX_CTX.get(tier, 16384)
    num_batch = recommended_num_batch(tier)
    num_thread = profile.perf_cores

    env = {
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": kv_cache_type,
        "OLLAMA_KEEP_ALIVE": keep_alive,
        "OLLAMA_NUM_PARALLEL": num_parallel,
    }

    mlx_recommended = profile.gpu_vendor == "apple"
    mlx_base_url = os.environ.get("MLX_BASE_URL", "http://localhost:8080/v1").rstrip("/")
    llamacpp_base_url = os.environ.get("LLAMACPP_BASE_URL", "http://localhost:8081/v1").rstrip("/")
    mlx_hint = None
    llamacpp_hint = (
        "llama-server -hf Qwen/Qwen3-8B-GGUF:Q4_K_M --model-draft-hf Qwen/Qwen3-0.6B-GGUF:Q8_0 "
        f"-fa on -ctk {kv_cache_type} -ctv {kv_cache_type} -b {num_batch} --port 8081"
    )
    tips = [
        f"Enable Flash Attention + {kv_cache_type} KV-cache quantization to cut long-context VRAM ~50% and prevent CPU spillover.",
        f"Use num_batch={num_batch} to speed up long-prompt prefill (RAG, diffs, code files) 1.3×–2×.",
        f"Pin hot models with OLLAMA_KEEP_ALIVE={keep_alive} and sticky bucketed num_ctx (max {max_ctx}) to maximize KV-cache prefix reuse.",
    ]
    if num_thread:
        tips.append(
            f"Pin num_thread={num_thread} (Performance cores only) so hybrid/CPU layers never wait on slower Efficiency cores."
        )
    if mlx_recommended:
        mlx_hint = (
            "uvx --from mlx-lm mlx_lm.server --model mlx-community/Qwen3-8B-4bit "
            "--draft-model mlx-community/Qwen3-0.6B-4bit --port 8080"
        )
        tips.append(
            "Apple Silicon detected: native MLX (`mlx/<model>`) or `llama-server` (`llamacpp/<model>`) with a draft model can boost decode tok/s 1.5×–2.2×."
        )
    if profile.memory_bandwidth_gbps:
        tips.append(
            f"Estimated peak memory bandwidth: {profile.memory_bandwidth_gbps:.0f} GB/s — MoE models with 3B active params (e.g. qwen3:30b-a3b) can hit 60–100+ tok/s."
        )

    return RuntimeTuning(
        tier=tier,
        env=env,
        max_ctx_bucket=max_ctx,
        recommended_num_batch=num_batch,
        recommended_num_thread=num_thread,
        default_keep_alive=keep_alive,
        bucket_ctx_enabled=True,
        mlx_recommended=mlx_recommended,
        mlx_base_url=mlx_base_url,
        mlx_hint=mlx_hint,
        llamacpp_base_url=llamacpp_base_url,
        llamacpp_hint=llamacpp_hint,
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


def sticky_num_ctx(
    model: str,
    estimated_prompt_tokens: int,
    max_tokens: int = 1024,
    tier: str = "16gb",
) -> int:
    """
    Compute bucketed `num_ctx` with a sticky per-model high-water mark so shorter follow-up
    requests do not shrink `num_ctx` and force Ollama/llama.cpp to reallocate the KV cache.
    """
    desired = bucket_num_ctx(estimated_prompt_tokens, max_tokens=max_tokens, tier=tier)
    cap = TIER_MAX_CTX.get(tier, 16384)
    key = model.strip().lower()
    prev = _STICKY_CTX.get(key, 0)
    chosen = min(cap, max(desired, prev))
    _STICKY_CTX[key] = chosen
    return chosen


def reset_sticky_ctx(model: str | None = None) -> None:
    if model is None:
        _STICKY_CTX.clear()
    else:
        _STICKY_CTX.pop(model.strip().lower(), None)


def canonicalize_tools(tools: list[dict] | None) -> list[dict] | None:
    """Deterministically sort tool dicts/keys so agent prompt prefixes stay byte-identical for KV reuse."""
    if not tools:
        return tools
    try:
        canonical = json.loads(json.dumps(tools, sort_keys=True))
        canonical.sort(key=lambda t: str((t.get("function") or {}).get("name", "")) if isinstance(t, dict) else "")
        return canonical
    except Exception:
        return tools


def estimate_system_keep_tokens(messages: list[dict] | None = None, system: str | None = None) -> int | None:
    """Estimate token count of system instructions so llama.cpp can pin them with `num_keep`."""
    parts: list[str] = []
    if system:
        parts.append(system)
    if messages:
        for m in messages:
            if m.get("role") == "system" and m.get("content"):
                parts.append(str(m["content"]))
    if not parts:
        return None
    est = int(sum(len(p) for p in parts) / 3.5) + 16
    return min(max(est, 16), 4096)


def get_model_active_weights_gb(model_id: str) -> float | None:
    """Return active weights read per decode token (uses `active_weights_gb` for MoE models, else `disk_gb`)."""
    cleaned = model_id.strip().lower()
    bare = cleaned.removeprefix("ollama/").removeprefix("mlx/").removeprefix("llamacpp/")
    try:
        catalog = load_catalog()
        for entry in catalog.get("models", []):
            eid = str(entry.get("id", "")).lower()
            oname = str(entry.get("ollama_name", "")).lower()
            mname = str(entry.get("mlx_name", "")).lower()
            if cleaned == eid or bare in (oname, eid.removeprefix("ollama/"), mname):
                val = entry.get("active_weights_gb") or entry.get("disk_gb")
                return float(val) if val else None
    except Exception:
        pass
    return None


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
