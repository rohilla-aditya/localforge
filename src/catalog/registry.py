"""
Evergreen model catalog, role aliases, and hardware-aware upgrade recommendations.

- Ships with a bundled offline `models.json` so zero network calls occur without permission.
- Supports explicit opt-in refresh (`refresh_catalog()`) from a remote catalog URL so new
  open-source models can be discovered and upgraded without waiting for code releases.
- Persists user-configured role aliases (`general`, `code`, `fast`, `reasoning`, `embed`)
  under `~/.localforge/config.json` (overridable via `LOCALFORGE_HOME`).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx

from src.hardware import HardwareProfile

logger = logging.getLogger(__name__)

BUNDLED_CATALOG_PATH = Path(__file__).resolve().parent / "models.json"
DEFAULT_REMOTE_CATALOG_URL = (
    "https://raw.githubusercontent.com/rohilla-aditya/localforge/main/src/catalog/models.json"
)
DISK_HEADROOM_GB = 2.0  # keep at least 2 GB of free SSD after downloading a model

ROLE_ALIASES = ("general", "code", "fast", "reasoning", "embed")


def localforge_home() -> Path:
    custom = os.environ.get("LOCALFORGE_HOME")
    return Path(custom).expanduser() if custom else Path.home() / ".localforge"


def _user_catalog_path() -> Path:
    return localforge_home() / "catalog.json"


def _config_path() -> Path:
    return localforge_home() / "config.json"


# ── Catalog loading & opt-in refresh ────────────────────────────────────────

def _parse_version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for piece in str(version).split("."):
        try:
            parts.append(int(piece))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def _validate_catalog(data: Any) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError("Invalid model catalog: expected object with non-empty 'models' list.")
    required = {"id", "ollama_name", "family", "roles", "disk_gb", "min_ram_gb", "quality_rank"}
    for idx, entry in enumerate(data["models"]):
        if not isinstance(entry, dict) or not required.issubset(entry.keys()):
            missing = required - (set(entry.keys()) if isinstance(entry, dict) else set())
            raise ValueError(f"Invalid catalog entry #{idx}: missing {sorted(missing)}")
    return data


# mtime-keyed in-memory caches so hot-path lookups avoid repeated disk I/O + JSON parsing.
_JSON_FILE_CACHE: dict[str, tuple[int, int, Any]] = {}


def _read_json_cached(path: Path) -> Any | None:
    try:
        st = path.stat()
    except OSError:
        _JSON_FILE_CACHE.pop(str(path), None)
        return None
    key = str(path)
    cached = _JSON_FILE_CACHE.get(key)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    data = json.loads(path.read_text(encoding="utf-8"))
    _JSON_FILE_CACHE[key] = (st.st_mtime_ns, st.st_size, data)
    return data


def load_bundled_catalog() -> dict:
    data = _read_json_cached(BUNDLED_CATALOG_PATH)
    return _validate_catalog(data)


def load_catalog() -> dict:
    """Load the newest valid catalog between bundled models.json and ~/.localforge/catalog.json."""
    bundled = load_bundled_catalog()
    user_path = _user_catalog_path()
    try:
        raw = _read_json_cached(user_path)
        if raw is not None:
            cached = _validate_catalog(raw)
            if _parse_version_tuple(cached.get("catalog_version", "0")) >= _parse_version_tuple(
                bundled.get("catalog_version", "0")
            ):
                return cached
    except Exception as e:
        logger.warning("Ignoring invalid cached catalog at %s: %s", user_path, e)
    return bundled


async def refresh_catalog(url: str | None = None, timeout: float = 10.0) -> dict:
    """
    Explicitly fetch the latest model catalog from GitHub (or LOCALFORGE_CATALOG_URL)
    and persist it to ~/.localforge/catalog.json. Only called on explicit user action.
    """
    target = url or os.environ.get("LOCALFORGE_CATALOG_URL") or DEFAULT_REMOTE_CATALOG_URL
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        response = await client.get(target)
        response.raise_for_status()
        data = _validate_catalog(response.json())

    home = localforge_home()
    home.mkdir(parents=True, exist_ok=True)
    _user_catalog_path().write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


# ── User role aliases (~/.localforge/config.json) ───────────────────────────

def load_aliases() -> dict[str, str]:
    path = _config_path()
    try:
        data = _read_json_cached(path)
        raw = data.get("aliases", {}) if isinstance(data, dict) else {}
        return {str(k): str(v) for k, v in raw.items() if k in ROLE_ALIASES and isinstance(v, str) and v.strip()}
    except Exception:
        return {}


def save_aliases(aliases: dict[str, str]) -> dict[str, str]:
    cleaned = {k: v.strip() for k, v in aliases.items() if k in ROLE_ALIASES and v and v.strip()}
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                existing = {}
        except Exception:
            existing = {}
    existing["aliases"] = cleaned
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    _JSON_FILE_CACHE.pop(str(path), None)
    return cleaned


def set_alias(role: str, model: str) -> dict[str, str]:
    if role not in ROLE_ALIASES:
        raise ValueError(f"Unknown alias role '{role}'. Choose from: {', '.join(ROLE_ALIASES)}")
    aliases = load_aliases()
    aliases[role] = model.strip()
    return save_aliases(aliases)


# ── Hardware-aware recommendations & upgrade lineage ────────────────────────

def _bare(model_id: str) -> str:
    return model_id.strip().removeprefix("ollama/")


def _is_pulled(entry: dict, pulled_ids: set[str], pulled_bare: set[str]) -> bool:
    return entry["id"] in pulled_ids or entry["ollama_name"] in pulled_bare


def recommend_for_hardware(
    profile: HardwareProfile,
    pulled_ids: set[str],
    catalog: dict | None = None,
) -> dict:
    """
    Match the model catalog against host RAM + free disk space + currently pulled models.

    Returns:
      - recommended_default: best fitting general model ID for this machine
      - starter_stack: 2 complementary models (general + code/fast opponent) for Day-1 + Arena
      - upgrades: newer/higher-ranked fitting models that supersede installed models
      - models: annotated catalog entries
      - effective_aliases: resolved role -> model mapping
    """
    cat = catalog or load_catalog()
    pulled_bare = {_bare(pid) for pid in pulled_ids}
    ram_gb = profile.total_ram_gb
    free_disk = profile.free_disk_gb

    annotated: list[dict] = []
    for entry in cat["models"]:
        fits_ram = ram_gb >= entry["min_ram_gb"]
        fits_disk = free_disk >= (entry["disk_gb"] + DISK_HEADROOM_GB) if free_disk > 0 else True
        pulled = _is_pulled(entry, pulled_ids, pulled_bare)
        annotated.append({
            **entry,
            "category": entry["roles"][0] if entry["roles"] else "chat",
            "fits_ram": fits_ram,
            "fits_disk": fits_disk,
            "fits_hardware": fits_ram and (pulled or fits_disk),
            "pulled": pulled,
            "recommended": False,
        })

    fitting_chat = [m for m in annotated if m["fits_ram"] and "embedding" not in m["roles"]]
    fitting_general = sorted(
        [m for m in fitting_chat if "general" in m["roles"]],
        key=lambda m: (m["quality_rank"], -m["disk_gb"]),
        reverse=True,
    )
    primary = fitting_general[0] if fitting_general else (fitting_chat[0] if fitting_chat else annotated[0])

    # Pick a distinct family opponent for coding / fast Arena head-to-head
    opponents = sorted(
        [
            m for m in fitting_chat
            if m["id"] != primary["id"]
            and m["family"] != primary["family"]
            and any(r in m["roles"] for r in ("code", "fast"))
        ],
        key=lambda m: (m["quality_rank"], -m["disk_gb"]),
        reverse=True,
    )
    starter_ids = [primary["id"]]
    if opponents:
        starter_ids.append(opponents[0]["id"])

    for m in annotated:
        if m["id"] in starter_ids:
            m["recommended"] = True

    # Detect available upgrades for installed models
    upgrades = _find_upgrades(annotated, pulled_ids, pulled_bare, ram_gb)

    # Resolve role aliases (user-pinned overrides dynamic best-pulled -> best-fitting)
    effective_aliases = resolve_all_aliases(annotated, pulled_ids, load_aliases())

    return {
        "catalog_version": cat.get("catalog_version", "unknown"),
        "catalog_updated_at": cat.get("updated_at"),
        "total_ram_gb": profile.total_ram_gb,
        "free_disk_gb": profile.free_disk_gb,
        "hardware": profile.to_dict(),
        "recommended_default": primary["id"],
        "starter_stack": [m for m in annotated if m["id"] in starter_ids],
        "upgrades": upgrades,
        "aliases": effective_aliases,
        "models": annotated,
    }


def _find_upgrades(
    annotated: list[dict],
    pulled_ids: set[str],
    pulled_bare: set[str],
    ram_gb: float,
) -> list[dict]:
    """Find newer fitting catalog models that explicitly supersede a pulled model."""
    by_bare = {m["ollama_name"]: m for m in annotated}
    upgrades: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    for candidate in sorted(annotated, key=lambda m: m["quality_rank"], reverse=True):
        if candidate["pulled"] or not candidate["fits_ram"]:
            continue
        for old_ref in candidate.get("supersedes", []):
            old_bare = _bare(old_ref)
            if old_bare not in pulled_bare:
                continue
            # Match canonical pulled ID as caller sees it
            matched_pulled = next(
                (pid for pid in pulled_ids if _bare(pid) == old_bare),
                old_ref,
            )
            pair = (matched_pulled, candidate["id"])
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            old_entry = by_bare.get(old_bare)
            old_rank = old_entry["quality_rank"] if old_entry else None
            rank_note = (
                f" (quality rank {candidate['quality_rank']} vs {old_rank})"
                if old_rank is not None
                else ""
            )
            upgrades.append({
                "current_model": matched_pulled,
                "suggested_model": candidate["id"],
                "family": candidate["family"],
                "roles": candidate["roles"],
                "disk_gb": candidate["disk_gb"],
                "size_label": candidate["size_label"],
                "fits_disk": candidate["fits_disk"],
                "released": candidate.get("released"),
                "reason": f"Supersedes {matched_pulled}{rank_note} and fits your {ram_gb} GB RAM.",
            })
    return upgrades


def resolve_all_aliases(
    annotated: list[dict],
    pulled_ids: set[str],
    user_aliases: dict[str, str],
) -> dict[str, str]:
    """Compute effective target model for each role alias (general, code, fast, reasoning, embed)."""
    role_map = {
        "general": "general",
        "code": "code",
        "fast": "fast",
        "reasoning": "reasoning",
        "embed": "embedding",
    }
    resolved: dict[str, str] = {}
    for alias, catalog_role in role_map.items():
        if alias in user_aliases:
            resolved[alias] = user_aliases[alias]
            continue

        matching_pulled = [
            m for m in annotated
            if m["pulled"] and m["fits_ram"] and catalog_role in m["roles"]
        ]
        if matching_pulled:
            key = (lambda m: (-m["disk_gb"], m["quality_rank"])) if alias == "fast" else (lambda m: (m["quality_rank"], -m["disk_gb"]))
            resolved[alias] = sorted(matching_pulled, key=key, reverse=True)[0]["id"]
            continue

        # Fallback to any fitting catalog model for that role
        matching_fit = [m for m in annotated if m["fits_ram"] and catalog_role in m["roles"]]
        if matching_fit:
            key = (lambda m: (-m["disk_gb"], m["quality_rank"])) if alias == "fast" else (lambda m: (m["quality_rank"], -m["disk_gb"]))
            resolved[alias] = sorted(matching_fit, key=key, reverse=True)[0]["id"]
        elif alias == "embed":
            resolved[alias] = "hf/sentence-transformers/all-MiniLM-L6-v2"
        elif pulled_ids:
            resolved[alias] = sorted(pulled_ids)[0]
    return resolved


def resolve_role_alias(
    model_name: str,
    pulled_ids: set[str],
    profile: HardwareProfile,
    catalog: dict | None = None,
) -> str | None:
    """If model_name is a role alias ('general', 'code', 'fast', 'reasoning', 'embed'), resolve it."""
    key = model_name.strip().lower()
    if key not in ROLE_ALIASES:
        return None
    user_aliases = load_aliases()
    if key in user_aliases:
        return user_aliases[key]
    rec = recommend_for_hardware(profile, pulled_ids, catalog=catalog)
    return rec["aliases"].get(key)
