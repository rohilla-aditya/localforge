"""
Gemma 4 backend — wraps OllamaBackend with auto variant selection,
recommended generation params, and an Indic-aware system prompt.
"""

from __future__ import annotations

import logging
from typing import AsyncIterator

import psutil

from src.backends.ollama import OLLAMA_BASE_URL, OllamaBackend
from src.models.schemas import Gemma4Variant, ModelInfo

logger = logging.getLogger(__name__)

# ── Generation defaults ──────────────────────────────────────────────────────

GEMMA4_DEFAULTS: dict = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 64,
    "repeat_penalty": 1.1,
}

# Multilingual system prompt — covers general use and Indic language tasks
INDIC_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and multilingual assistant. "
    "You can understand and respond in English as well as Indian languages "
    "including Hindi (हिन्दी), Tamil (தமிழ்), Telugu (తెలుగు), Bengali (বাংলা), "
    "Marathi (मराठी), Gujarati (ગુજરાતી), Kannada (ಕನ್ನಡ), Malayalam (മലയാളം), "
    "Punjabi (ਪੰਜਾਬੀ), Odia (ଓଡ଼ିଆ), and others. "
    "Always respond in the same language the user writes in. "
    "When translating, preserve the meaning, tone, and cultural context."
)


def _select_variant() -> Gemma4Variant:
    """Pick the largest Gemma 4 variant that fits in available system RAM."""
    ram_gb = psutil.virtual_memory().total / (1024**3)
    if ram_gb < 8:
        variant = Gemma4Variant.E4B
    elif ram_gb <= 16:
        variant = Gemma4Variant.B12
    else:
        variant = Gemma4Variant.B26
    logger.info("Detected %.1f GB RAM — selected variant %s", ram_gb, variant.value)
    return variant


# ── Gemma4Backend ─────────────────────────────────────────────────────────────

class Gemma4Backend(OllamaBackend):
    """
    Thin wrapper around OllamaBackend that:
    - Auto-selects a Gemma 4 variant based on available RAM
    - Injects recommended generation parameters (temperature, top_p, top_k, repeat_penalty)
    - Applies a multilingual/Indic-aware system prompt by default

    RAM thresholds:
        <8 GB   → gemma4:e4b  (~3 GB, CPU-friendly)
        8–16 GB → gemma4:12b  (~8 GB, balanced)
        >16 GB  → gemma4:26b  (~16 GB MoE, best quality)
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        variant: Gemma4Variant | None = None,
        system_prompt: str = INDIC_SYSTEM_PROMPT,
        timeout: float = 180.0,
    ) -> None:
        super().__init__(base_url=base_url, timeout=timeout)
        self.variant = variant or _select_variant()
        self.system_prompt = system_prompt
        logger.info("Gemma4Backend initialised — variant=%s", self.variant.value)

    @property
    def model_name(self) -> str:
        return self.variant.value

    # ── Overrides ────────────────────────────────────────────────────────────

    async def generate(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,  # gemma4 is a thinking model; thinking phase alone can consume 350-500+ tokens
        system: str | None = None,
    ) -> tuple[str, int, int]:
        """Generate via /api/chat — Gemma 4 follows instructions better through the chat API."""
        options = {**GEMMA4_DEFAULTS, "temperature": temperature, "num_predict": max_tokens}
        text = await self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=model or self.variant.value,
            options=options,
            system=system or self.system_prompt,
            stream=False,
        )
        prompt_tokens = len(prompt.split())
        completion_tokens = len(str(text).split())
        return str(text), prompt_tokens, completion_tokens

    async def stream(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,  # gemma4 is a thinking model; thinking phase alone can consume 350-500+ tokens
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream via /api/chat — Gemma 4 follows instructions better through the chat API."""
        options = {**GEMMA4_DEFAULTS, "temperature": temperature, "num_predict": max_tokens}
        stream_iter = await self.chat(
            messages=[{"role": "user", "content": prompt}],
            model=model or self.variant.value,
            options=options,
            system=system or self.system_prompt,
            stream=True,
        )
        async for token in stream_iter:
            yield token

    async def chat_indic(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,  # gemma4 is a thinking model; thinking phase alone can consume 350-500+ tokens
    ) -> str:
        """Chat-style inference via /api/chat, with the Indic system prompt prepended."""
        options = {**GEMMA4_DEFAULTS, "temperature": temperature, "num_predict": max_tokens}
        return await super().chat(
            messages=messages,
            model=model or self.variant.value,
            options=options,
            system=self.system_prompt if (not messages or messages[0].get("role") != "system") else None,
            stream=False,
        )

    async def list_models(self) -> list[ModelInfo]:
        all_models = await super().list_models()
        gemma4_ids = {v.value for v in Gemma4Variant}
        gemma4_models = [m for m in all_models if any(g in m.id for g in gemma4_ids)]
        return gemma4_models if gemma4_models else all_models

    async def generate_raw(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 512,
    ) -> tuple[str, int, int]:
        """Direct generate — bypasses Gemma4 defaults. Used for warmup and testing."""
        return await OllamaBackend.generate(
            self,
            prompt=prompt,
            model=model,
            temperature=GEMMA4_DEFAULTS["temperature"],
            max_tokens=max_tokens,
        )

    async def pull(self) -> None:
        """Pull the selected Gemma 4 variant from the Ollama registry."""
        logger.info("Pulling %s from Ollama…", self.variant.value)
        await self.pull_model(self.variant.value)
        logger.info("Pull complete: %s", self.variant.value)
