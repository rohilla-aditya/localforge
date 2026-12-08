"""Schemas for the LLM-as-a-Judge local Arena and leaderboard."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from src.models.schemas import DEFAULT_MODEL, Timings, UsageInfo


class RubricCriterion(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, description="Short criterion key, e.g. 'accuracy'")
    description: str = Field(..., min_length=1, max_length=300, description="What the judge should evaluate")


DEFAULT_RUBRIC: list[RubricCriterion] = [
    RubricCriterion(
        name="accuracy",
        description="Factual correctness and absence of hallucinations or logic errors.",
    ),
    RubricCriterion(
        name="completeness",
        description="Thoroughness in addressing every part of the prompt.",
    ),
    RubricCriterion(
        name="clarity",
        description="Structure, readability, and conciseness of the response.",
    ),
    RubricCriterion(
        name="instruction_following",
        description="Adherence to constraints, tone, language, and requested format.",
    ),
]


class ArenaRunRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Prompt sent to every candidate model")
    candidates: list[str] = Field(
        ..., min_length=2, max_length=8, description="Two or more candidate model names to evaluate"
    )
    judge_model: str = Field(
        default=DEFAULT_MODEL,
        min_length=1,
        description="Model that blindly scores and ranks candidate responses",
    )
    system: Optional[str] = Field(default=None, description="Optional system prompt for candidate models")
    expected_answer: Optional[str] = Field(
        default=None,
        description="Optional reference answer shown only to the judge for grounding",
    )
    rubric: Optional[list[RubricCriterion]] = Field(
        default=None,
        description="Custom evaluation criteria (defaults to accuracy, completeness, clarity, instruction_following)",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    think: Optional[bool] = Field(
        default=None,
        description="Enable/disable thinking for candidate models; None keeps each model's default",
    )
    judge_think: Optional[bool] = Field(
        default=False,
        description="Enable/disable thinking for the judge model; False by default for fast structured scoring",
    )
    seed: Optional[int] = Field(
        default=None,
        description="Optional RNG seed for reproducible blind label shuffling",
    )

    @field_validator("candidates")
    @classmethod
    def _validate_unique_candidates(cls, value: list[str]) -> list[str]:
        cleaned = [m.strip() for m in value if m and m.strip()]
        if len(cleaned) < 2:
            raise ValueError("At least 2 non-empty candidate models are required.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("Candidate models must be distinct.")
        return cleaned

    @field_validator("rubric")
    @classmethod
    def _validate_rubric(cls, value: Optional[list[RubricCriterion]]) -> Optional[list[RubricCriterion]]:
        if value is None:
            return None
        if not value:
            raise ValueError("rubric must contain at least one criterion when provided.")
        names = [c.name for c in value]
        if len(set(names)) != len(names):
            raise ValueError("Rubric criterion names must be unique.")
        return value


class ArenaCandidateResult(BaseModel):
    model: str
    backend: str
    blind_label: str
    response_text: str = ""
    thinking_text: Optional[str] = None
    error: Optional[str] = None
    usage: UsageInfo
    timings: Optional[Timings] = None
    ttft_ms: Optional[float] = None
    latency_ms: float = 0.0
    finish_reason: Optional[str] = None
    scores: dict[str, float] = Field(default_factory=dict)
    overall_score: Optional[float] = None
    rank: Optional[int] = None
    judge_feedback: Optional[str] = None


class ArenaRunResponse(BaseModel):
    id: str
    created_at: datetime
    prompt: str
    system: Optional[str] = None
    expected_answer: Optional[str] = None
    rubric: list[RubricCriterion]
    judge_model: str
    judge_summary: Optional[str] = None
    judge_thinking: Optional[str] = None
    judge_error: Optional[str] = None
    winner_model: Optional[str] = None
    shuffle_seed: int
    status: Literal["completed", "partial", "failed"]
    total_latency_ms: float
    candidates: list[ArenaCandidateResult]


class ArenaRunSummary(BaseModel):
    id: str
    created_at: datetime
    prompt: str
    judge_model: str
    winner_model: Optional[str] = None
    candidate_models: list[str]
    status: Literal["completed", "partial", "failed"]
    total_latency_ms: float


class LeaderboardEntry(BaseModel):
    model: str
    runs: int
    wins: int
    win_rate: float
    avg_score: float
    avg_decode_tps: Optional[float] = None
    avg_ttft_ms: Optional[float] = None
    avg_latency_ms: float
    score_by_criterion: dict[str, float] = Field(default_factory=dict)


class LeaderboardResponse(BaseModel):
    total_runs: int
    judge_model_filter: Optional[str] = None
    entries: list[LeaderboardEntry]
