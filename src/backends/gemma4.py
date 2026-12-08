"""
Gemma 4 backend — wraps OllamaBackend with auto variant selection,
recommended generation params, and an Indic-aware system prompt.
"""

from __future__ import annotations

import logging
from typing import AsyncIterator

import psutil

from src.backends.base import GenerationResult, StreamChunk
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


def select_variant_for_ram(ram_gb: float) -> Gemma4Variant:
    """Pick the largest Gemma 4 variant that runs smoothly without swapping."""
    if ram_gb < 12:
        return Gemma4Variant.E4B
    if ram_gb < 32:
        return Gemma4Variant.B12
    return Gemma4Variant.B26


def _select_variant() -> Gemma4Variant:
    """Pick the largest Gemma 4 variant that fits in available system RAM."""
    ram_gb = psutil.virtual_memory().total / (1024**3)
    variant = select_variant_for_ram(ram_gb)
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
        <12 GB   → gemma4:e4b  (~4 GB, CPU-friendly)
        12–31 GB → gemma4:12b  (~8 GB, balanced — ideal for 16–24 GB machines)
        ≥32 GB   → gemma4:26b  (~16 GB MoE, best quality without swapping)
    """

    def __init__(
        self,
        base_url: str | None = None,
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

    def _chat_args(
        self, prompt, model, temperature, max_tokens, system, think, stop=None, response_format=None
    ) -> dict:
        return dict(
            messages=[{"role": "user", "content": prompt}],
            model=model or self.variant.value,
            options=self._options(temperature, max_tokens, GEMMA4_DEFAULTS, stop=stop),
            system=system or self.system_prompt,
            think=think,
            response_format=response_format,
        )

    async def generate(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,  # with thinking on, the thinking phase alone can use 350-700+ tokens
        system: str | None = None,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> GenerationResult:
        """Generate via /api/chat — Gemma 4 follows instructions better through the chat API."""
        return await self.chat_generate(
            **self._chat_args(prompt, model, temperature, max_tokens, system, think, stop, response_format)
        )

    async def stream(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,
        system: str | None = None,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream via /api/chat. Thinking arrives as separate chunks before the answer."""
        async for chunk in self.chat_stream(
            **self._chat_args(prompt, model, temperature, max_tokens, system, think, stop, response_format)
        ):
            yield chunk

    def _conversation_args(
        self, messages, model, temperature, max_tokens, think, stop=None, response_format=None, tools=None
    ) -> dict:
        has_system = any(m["role"] == "system" for m in messages)
        return dict(
            messages=messages,
            model=model or self.variant.value,
            options=self._options(temperature, max_tokens, GEMMA4_DEFAULTS, stop=stop),
            system=None if has_system else self.system_prompt,  # the caller's system prompt wins
            think=think,
            response_format=response_format,
            tools=tools,
        )

    async def chat_completion(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> GenerationResult:
        return await self.chat_generate(
            **self._conversation_args(
                messages, model, temperature, max_tokens, think, stop, response_format, tools
            )
        )

    async def chat_completion_stream(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,
        think: bool | None = None,
        stop: list[str] | None = None,
        response_format: str | dict | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        async for chunk in self.chat_stream(
            **self._conversation_args(
                messages, model, temperature, max_tokens, think, stop, response_format, tools
            )
        ):
            yield chunk

    async def chat_indic(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = GEMMA4_DEFAULTS["temperature"],
        max_tokens: int = 4096,  # gemma4 is a thinking model; thinking phase alone can consume 350-500+ tokens
    ) -> str:
        """Chat-style inference via /api/chat, with the Indic system prompt prepended."""
        return await self.chat(
            messages=messages,
            model=model or self.variant.value,
            options=self._options(temperature, max_tokens, GEMMA4_DEFAULTS),
            system=self.system_prompt if (not messages or messages[0].get("role") != "system") else None,
        )

    async def list_models(self) -> list[ModelInfo]:
        all_models = await super().list_models()
        gemma4_models = []
        for m in all_models:
            bare = m.id.removeprefix("ollama/")
            if bare.startswith("gemma4"):
                gemma4_models.append(
                    ModelInfo(
                        id=bare,
                        backend="gemma4",
                        size=m.size,
                        description=m.description,
                    )
                )
        return gemma4_models

    async def generate_raw(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 512,
    ) -> GenerationResult:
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
