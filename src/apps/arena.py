"""
LLM-as-a-Judge local Arena runner.

Executes candidate models sequentially (hardware-friendly for local RAM/VRAM),
captures full answers, thinking traces, and real decode metrics, shuffles and
anonymizes responses into blind labels (Candidate A, B, ...), and asks a Judge
model to score each response against a structured rubric.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
import uuid
from datetime import datetime, timezone
from typing import AsyncIterator

from src.backends.base import GenerationStats, UnsupportedFeatureError
from src.db.arena import ArenaCandidate, ArenaRun, save_arena_run
from src.engine.engine import InferenceEngine, _timings
from src.models.arena import (
    DEFAULT_RUBRIC,
    ArenaCandidateResult,
    ArenaRunRequest,
    ArenaRunResponse,
    RubricCriterion,
)
from src.models.schemas import Timings, UsageInfo

logger = logging.getLogger(__name__)

_BLIND_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, rigorous AI evaluation judge. "
    "You evaluate anonymized candidate responses strictly against the user's prompt "
    "and the provided rubric criteria on a 1 to 10 scale (10 = best). "
    "Do not favor verbosity over accuracy or clarity. "
    "Respond ONLY with valid JSON matching the requested schema."
)


class ArenaRunner:
    """Orchestrates multi-model candidate generation, blind judging, and SQLite persistence."""

    def __init__(self, engine: InferenceEngine) -> None:
        self.engine = engine

    async def run(self, req: ArenaRunRequest) -> ArenaRunResponse:
        """Execute a full Arena run and return the persisted ArenaRunResponse."""
        final: ArenaRunResponse | None = None
        async for event in self.stream_events(req):
            if event.get("event") == "run_complete":
                final = ArenaRunResponse.model_validate(event["run"])
        if final is None:  # pragma: no cover - defensive
            raise RuntimeError("Arena run ended without producing a final result.")
        return final

    async def stream_events(self, req: ArenaRunRequest) -> AsyncIterator[dict]:
        """
        Run an Arena evaluation and yield structured progress events suitable for SSE:
          - run_start
          - candidate_start / candidate_chunk / candidate_done (for each candidate)
          - judge_start / judge_done
          - run_complete
        """
        run_id = f"arena-{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc)
        rubric = list(req.rubric) if req.rubric else list(DEFAULT_RUBRIC)
        shuffle_seed = req.seed if req.seed is not None else random.randint(1, 2**31 - 1)
        judge_model = await self.engine.resolve_model(req.judge_model)
        run_start = time.perf_counter()

        yield {
            "event": "run_start",
            "run_id": run_id,
            "candidates": req.candidates,
            "judge_model": judge_model,
            "rubric": [c.model_dump() for c in rubric],
        }

        # ── Step 1: Run candidate models sequentially ────────────────────────
        candidate_messages = _build_candidate_messages(req.prompt, req.system)
        cand_rows: list[ArenaCandidate] = []

        for idx, model in enumerate(req.candidates):
            backend_name = self.engine.backend_name_for(model)
            yield {
                "event": "candidate_start",
                "run_id": run_id,
                "model": model,
                "backend": backend_name,
                "index": idx,
                "total": len(req.candidates),
            }

            cand_start = time.perf_counter()
            ttft_ms: float | None = None
            text_parts: list[str] = []
            thinking_parts: list[str] = []
            stats: GenerationStats | None = None
            cand_error: str | None = None

            chunks = self.engine.chat_stream(
                model=model,
                messages=candidate_messages,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                think=req.think,
            )
            try:
                async for chunk in chunks:
                    if chunk.thinking or chunk.text:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - cand_start) * 1000, 2)
                        if chunk.thinking:
                            thinking_parts.append(chunk.thinking)
                        if chunk.text:
                            text_parts.append(chunk.text)
                        yield {
                            "event": "candidate_chunk",
                            "run_id": run_id,
                            "model": model,
                            "thinking": chunk.thinking,
                            "text": chunk.text,
                        }
                    if chunk.stats is not None:
                        stats = chunk.stats
            except Exception as e:
                cand_error = str(e) or type(e).__name__
                logger.warning("Arena candidate '%s' failed: %s", model, cand_error)
            finally:
                await chunks.aclose()

            latency_ms = round((time.perf_counter() - cand_start) * 1000, 2)
            final_stats = stats or GenerationStats()
            row = ArenaCandidate(
                run_id=run_id,
                model=model,
                backend=backend_name,
                blind_label="",  # assigned after shuffling
                presentation_order=idx,
                response_text="".join(text_parts),
                thinking_text="".join(thinking_parts) or None,
                error=cand_error,
                prompt_tokens=final_stats.prompt_tokens,
                completion_tokens=final_stats.completion_tokens,
                ttft_ms=ttft_ms,
                load_ms=final_stats.load_ms,
                prompt_eval_ms=final_stats.prompt_eval_ms,
                eval_ms=final_stats.eval_ms,
                decode_tps=final_stats.decode_tps,
                latency_ms=latency_ms,
                finish_reason="error" if cand_error else (final_stats.finish_reason or "stop"),
            )
            cand_rows.append(row)

            yield {
                "event": "candidate_done",
                "run_id": run_id,
                "model": model,
                "candidate": candidate_to_result(row).model_dump(mode="json"),
            }

        # ── Step 2: Blind shuffle & label assignment ─────────────────────────
        successful = [c for c in cand_rows if c.error is None]
        failed = [c for c in cand_rows if c.error is not None]

        rng = random.Random(shuffle_seed)
        shuffled = list(successful)
        rng.shuffle(shuffled)

        label_map: dict[str, ArenaCandidate] = {}
        for pos, cand in enumerate(shuffled):
            label = _BLIND_LABELS[pos]
            cand.blind_label = label
            cand.presentation_order = pos
            label_map[label] = cand

        for offset, cand in enumerate(failed):
            cand.blind_label = "-"
            cand.presentation_order = len(shuffled) + offset

        # ── Step 3: Judge evaluation ─────────────────────────────────────────
        judge_summary: str | None = None
        judge_thinking: str | None = None
        judge_error: str | None = None
        winner_model: str | None = None

        if not successful:
            status = "failed"
            judge_error = "No candidate models succeeded."
        else:
            yield {
                "event": "judge_start",
                "run_id": run_id,
                "judge_model": judge_model,
                "evaluated_count": len(successful),
            }
            judge_messages = _build_judge_messages(
                prompt=req.prompt,
                system=req.system,
                expected_answer=req.expected_answer,
                rubric=rubric,
                blinded=[(cand.blind_label, cand.response_text) for cand in shuffled],
            )
            schema = _judge_json_schema(rubric, list(label_map.keys()))

            try:
                try:
                    judge_res = await self.engine.chat(
                        model=judge_model,
                        messages=judge_messages,
                        temperature=0.0,
                        max_tokens=2048,
                        think=req.judge_think,
                        response_format=schema,
                    )
                except UnsupportedFeatureError:
                    # Fall back to prompt-instructed JSON when judge backend doesn't support schema mode.
                    judge_res = await self.engine.chat(
                        model=judge_model,
                        messages=judge_messages,
                        temperature=0.0,
                        max_tokens=2048,
                        think=req.judge_think,
                    )
                judge_thinking = judge_res.thinking
                winner_model, judge_summary = _apply_judge_verdict(
                    judge_res.text, label_map, rubric
                )
            except Exception as e:
                judge_error = str(e) or type(e).__name__
                logger.warning("Arena judge '%s' failed: %s", judge_model, judge_error)

            if judge_error is not None:
                status = "partial"
            elif failed:
                status = "partial"
            else:
                status = "completed"

            yield {
                "event": "judge_done",
                "run_id": run_id,
                "judge_model": judge_model,
                "winner_model": winner_model,
                "judge_summary": judge_summary,
                "judge_error": judge_error,
            }

        # Sort candidates by rank (winner first, failed/unranked last)
        cand_rows.sort(key=lambda c: (c.rank is None, c.rank or 9999, c.presentation_order))
        total_latency_ms = round((time.perf_counter() - run_start) * 1000, 2)

        run_row = ArenaRun(
            id=run_id,
            created_at=created_at,
            prompt=req.prompt,
            system_prompt=req.system,
            expected_answer=req.expected_answer,
            rubric_json=json.dumps([c.model_dump() for c in rubric]),
            judge_model=judge_model,
            judge_summary=judge_summary,
            judge_thinking=judge_thinking,
            judge_error=judge_error,
            winner_model=winner_model,
            shuffle_seed=shuffle_seed,
            status=status,
            total_latency_ms=total_latency_ms,
        )
        await save_arena_run(run_row, cand_rows)

        response = run_to_response(run_row, cand_rows)
        yield {
            "event": "run_complete",
            "run": response.model_dump(mode="json"),
        }


# ── Prompt & JSON Schema builders ────────────────────────────────────────────

def _build_candidate_messages(prompt: str, system: str | None) -> list[dict]:
    msgs: list[dict] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _judge_json_schema(rubric: list[RubricCriterion], labels: list[str]) -> dict:
    score_props = {
        c.name: {"type": "number", "minimum": 1, "maximum": 10}
        for c in rubric
    }
    return {
        "type": "object",
        "properties": {
            "evaluations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string", "enum": labels},
                        "scores": {
                            "type": "object",
                            "properties": score_props,
                            "required": [c.name for c in rubric],
                        },
                        "overall_score": {"type": "number", "minimum": 1, "maximum": 10},
                        "feedback": {"type": "string"},
                    },
                    "required": ["label", "scores", "overall_score", "feedback"],
                },
            },
            "winner": {"type": "string", "enum": labels},
            "summary": {"type": "string"},
        },
        "required": ["evaluations", "winner", "summary"],
    }


def _build_judge_messages(
    prompt: str,
    system: str | None,
    expected_answer: str | None,
    rubric: list[RubricCriterion],
    blinded: list[tuple[str, str]],
) -> list[dict]:
    rubric_lines = "\n".join(f"- **{c.name}**: {c.description}" for c in rubric)
    sections = [f"## Original Prompt\n{prompt}"]
    if system:
        sections.append(f"## Candidate System Instruction\n{system}")
    if expected_answer:
        sections.append(f"## Reference Answer (Ground Truth)\n{expected_answer}")
    sections.append(f"## Evaluation Rubric (score each 1–10)\n{rubric_lines}")

    candidate_blocks = [
        f"### Candidate {label}\n{text if text.strip() else '(empty response)'}"
        for label, text in blinded
    ]
    sections.append("## Anonymized Candidate Responses\n\n" + "\n\n".join(candidate_blocks))

    labels_list = ", ".join(f'"{label}"' for label, _ in blinded)
    criterion_keys = ", ".join(f'"{c.name}": <1-10>' for c in rubric)
    sections.append(
        "## Output Instructions\n"
        f"Return a single JSON object with keys `evaluations` (one entry per label in [{labels_list}]), "
        "`winner` (the single best label), and `summary` (1–3 sentences explaining why the winner won). "
        f"Each evaluation must contain: `label`, `scores` ({{{criterion_keys}}}), "
        "`overall_score` (1–10 number), and `feedback` (concise critique)."
    )

    return [
        {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


# ── Judge verdict parsing ────────────────────────────────────────────────────

def _extract_json_object(raw: str) -> dict:
    text = raw.strip()
    if not text:
        raise ValueError("Judge returned an empty response.")
    # Fast path: valid JSON directly
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        parsed = json.loads(fenced.group(1))
        if isinstance(parsed, dict):
            return parsed
    # Last resort: outermost {...} span
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Judge response did not contain a valid JSON object.")


def _clamp_score(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(max(1.0, min(10.0, float(value))), 2)


def _apply_judge_verdict(
    raw_text: str,
    label_map: dict[str, ArenaCandidate],
    rubric: list[RubricCriterion],
) -> tuple[str | None, str | None]:
    payload = _extract_json_object(raw_text)
    evaluations = payload.get("evaluations")
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("Judge JSON missing non-empty 'evaluations' list.")

    rubric_names = [c.name for c in rubric]
    for item in evaluations:
        if not isinstance(item, dict):
            continue
        raw_label = str(item.get("label", "")).strip().upper()
        # Accept "Candidate A" as well as "A"
        if raw_label.startswith("CANDIDATE "):
            raw_label = raw_label[len("CANDIDATE ") :].strip()
        cand = label_map.get(raw_label)
        if cand is None:
            continue

        raw_scores = item.get("scores") if isinstance(item.get("scores"), dict) else {}
        cleaned_scores: dict[str, float] = {}
        for name in rubric_names:
            val = _clamp_score(raw_scores.get(name))
            if val is not None:
                cleaned_scores[name] = val

        overall = _clamp_score(item.get("overall_score"))
        if overall is None and cleaned_scores:
            overall = round(sum(cleaned_scores.values()) / len(cleaned_scores), 2)

        cand.scores_json = json.dumps(cleaned_scores) if cleaned_scores else None
        cand.overall_score = overall
        feedback = item.get("feedback")
        cand.judge_feedback = str(feedback).strip() if feedback else None

    # Resolve declared winner label
    raw_winner = str(payload.get("winner", "")).strip().upper()
    if raw_winner.startswith("CANDIDATE "):
        raw_winner = raw_winner[len("CANDIDATE ") :].strip()
    winner_cand = label_map.get(raw_winner)

    # Rank evaluated candidates by overall_score desc, breaking ties in favor of declared winner
    scored = [c for c in label_map.values() if c.overall_score is not None]
    scored.sort(
        key=lambda c: (
            c.overall_score or 0.0,
            1 if (winner_cand is not None and c is winner_cand) else 0,
            c.decode_tps or 0.0,
        ),
        reverse=True,
    )
    for rank, cand in enumerate(scored, start=1):
        cand.rank = rank

    if winner_cand is None and scored:
        winner_cand = scored[0]

    winner_model = winner_cand.model if winner_cand is not None else None
    summary = payload.get("summary")
    return winner_model, (str(summary).strip() if summary else None)


# ── ORM → Pydantic mappers ──────────────────────────────────────────────────

def candidate_to_result(c: ArenaCandidate) -> ArenaCandidateResult:
    stats = GenerationStats(
        prompt_tokens=c.prompt_tokens,
        completion_tokens=c.completion_tokens,
        finish_reason=c.finish_reason,
        load_ms=c.load_ms,
        prompt_eval_ms=c.prompt_eval_ms,
        eval_ms=c.eval_ms,
    )
    scores: dict[str, float] = {}
    if c.scores_json:
        try:
            parsed = json.loads(c.scores_json)
            if isinstance(parsed, dict):
                scores = {str(k): float(v) for k, v in parsed.items()}
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    timings: Timings | None = _timings(stats)
    return ArenaCandidateResult(
        model=c.model,
        backend=c.backend,
        blind_label=c.blind_label,
        response_text=c.response_text,
        thinking_text=c.thinking_text,
        error=c.error,
        usage=UsageInfo(
            prompt_tokens=c.prompt_tokens,
            completion_tokens=c.completion_tokens,
            total_tokens=c.prompt_tokens + c.completion_tokens,
        ),
        timings=timings,
        ttft_ms=c.ttft_ms,
        latency_ms=c.latency_ms,
        finish_reason=c.finish_reason,
        scores=scores,
        overall_score=c.overall_score,
        rank=c.rank,
        judge_feedback=c.judge_feedback,
    )


def run_to_response(run: ArenaRun, candidates: list[ArenaCandidate]) -> ArenaRunResponse:
    rubric = [RubricCriterion(**item) for item in json.loads(run.rubric_json)]
    return ArenaRunResponse(
        id=run.id,
        created_at=run.created_at,
        prompt=run.prompt,
        system=run.system_prompt,
        expected_answer=run.expected_answer,
        rubric=rubric,
        judge_model=run.judge_model,
        judge_summary=run.judge_summary,
        judge_thinking=run.judge_thinking,
        judge_error=run.judge_error,
        winner_model=run.winner_model,
        shuffle_seed=run.shuffle_seed,
        status=run.status,  # type: ignore[arg-type]
        total_latency_ms=run.total_latency_ms,
        candidates=[candidate_to_result(c) for c in candidates],
    )
