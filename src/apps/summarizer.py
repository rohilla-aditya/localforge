from __future__ import annotations

import time

from src.engine.engine import InferenceEngine
from src.models.schemas import SummarizeRequest, SummarizeResponse

SUMMARIZE_TEMPLATE = """\
You are a concise summarization assistant. Summarize the following text in at most {max_words} words.{bullet_instruction}

Text:
{text}

Summary:"""


class Summarizer:
    def __init__(self, engine: InferenceEngine) -> None:
        self.engine = engine

    async def summarize(self, req: SummarizeRequest) -> SummarizeResponse:
        bullet_instruction = (
            " Format your summary as bullet points." if req.bullet_points else ""
        )
        prompt = SUMMARIZE_TEMPLATE.format(
            max_words=req.max_words,
            bullet_instruction=bullet_instruction,
            text=req.text,
        )

        start = time.perf_counter()
        result = await self.engine.infer(
            model=req.model,
            prompt=prompt,
            temperature=0.3,
            max_tokens=req.max_words * 2,
            # The token budget above is sized for the summary alone. Gemma 4's thinking
            # phase (~350-700 tokens) would consume it and return an empty summary.
            think=False,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        return SummarizeResponse(
            summary=result.text.strip(),
            model=result.model,
            original_length=len(req.text.split()),
            summary_length=len(result.text.split()),
            latency_ms=round(latency_ms, 2),
        )
