"""
Smart Complexity Router (`model="smart"`).

Classifies incoming prompts in <1 ms (zero extra model call) to route simple requests to the
`fast` model (~80-120 tok/s) and escalate coding, structured, or multi-step reasoning tasks
to `code` or `reasoning` models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.catalog.registry import resolve_role_alias
from src.hardware import HardwareProfile

_CODE_PATTERNS = re.compile(
    r"(```|def\s+\w+|class\s+\w+|function\s+\w+|SELECT\s+.*FROM|import\s+\w+|"
    r"\b(refactor|debug|stack\s*trace|traceback|exception|regex|sql|dockerfile|kubernetes|"
    r"python|typescript|javascript|rust|golang|c\+\+|unit\s*test|algorithm|leetcode|big[\s-]o|"
    r"code\s*review|bug|git\s*diff|compile|syntax\s*error)\b)",
    re.IGNORECASE,
)

_REASONING_PATTERNS = re.compile(
    r"\b(prove|proof|derive|compare|trade[\s-]?offs?|architect|design\s+a\s+system|"
    r"step[\s-]by[\s-]step|analyze|critique|evaluate|math|equation|probability|"
    r"why\s+does|explain\s+in\s+detail|deep\s+dive|multi[\s-]?step|strategy)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    target_role: str  # "fast" | "code" | "reasoning" | "general"
    resolved_model: str
    reason: str
    recommended_think: bool | None = None


def recommend_think_for_role(
    target_role: str,
    *,
    latest_text: str = "",
    total_chars: int = 0,
    has_tools: bool = False,
) -> bool:
    """
    Adaptive Thinking Controller: skip 300-1200 wasted thinking tokens on straightforward prompts
    (2x-5x faster effective answer tok/s) while keeping deep thinking ON for hard reasoning.
    """
    if target_role == "reasoning":
        return True
    if target_role == "fast":
        return False
    if target_role == "code":
        # Keep thinking ON for complex debugging/architecture/proofs; OFF for quick code generation.
        if _REASONING_PATTERNS.search(latest_text) or total_chars >= 900:
            return True
        return False
    # general: think only on complex/long prompts
    return total_chars >= 900 or bool(_REASONING_PATTERNS.search(latest_text))


def classify_prompt_role(
    *,
    prompt: str | None = None,
    messages: list[dict] | None = None,
    has_tools: bool = False,
    has_json_schema: bool = False,
) -> tuple[str, str]:
    """Return `(target_role, human_reason)` using fast deterministic heuristics."""
    if has_tools:
        return "code", "tool calling enabled"

    text_parts: list[str] = []
    turn_count = 0
    if messages:
        for m in messages:
            if m.get("role") == "user":
                turn_count += 1
            content = m.get("content")
            if isinstance(content, str) and content.strip():
                text_parts.append(content)
    if prompt:
        text_parts.append(prompt)

    combined = "\n".join(text_parts)
    latest = text_parts[-1] if text_parts else ""
    total_chars = len(combined)

    if _CODE_PATTERNS.search(latest) or _CODE_PATTERNS.search(combined):
        return "code", "code/debugging signals detected"

    if has_json_schema:
        return "reasoning", "structured JSON schema requested"

    if _REASONING_PATTERNS.search(latest):
        return "reasoning", "deep reasoning/analysis signals detected"

    if total_chars >= 1200 or turn_count >= 5:
        return "reasoning", f"long/multi-turn context ({total_chars} chars, {turn_count} turns)"

    if total_chars <= 260 and turn_count <= 2:
        return "fast", "short, straightforward prompt"

    return "general", "balanced general prompt"


def route_smart_model(
    *,
    pulled_ids: set[str],
    profile: HardwareProfile,
    prompt: str | None = None,
    messages: list[dict] | None = None,
    has_tools: bool = False,
    has_json_schema: bool = False,
) -> RouteDecision:
    """Resolve `model="smart"` to a concrete model + adaptive thinking toggle."""
    target_role, reason = classify_prompt_role(
        prompt=prompt,
        messages=messages,
        has_tools=has_tools,
        has_json_schema=has_json_schema,
    )
    text_parts = [
        m.get("content", "") for m in (messages or []) if isinstance(m.get("content"), str)
    ]
    if prompt:
        text_parts.append(prompt)
    latest_text = text_parts[-1] if text_parts else ""
    total_chars = sum(len(t) for t in text_parts)
    rec_think = recommend_think_for_role(
        target_role,
        latest_text=latest_text,
        total_chars=total_chars,
        has_tools=has_tools,
    )

    resolved = resolve_role_alias(target_role, pulled_ids, profile)
    # If the target role resolves to an unpulled model while another fitting chat model IS pulled,
    # fall back to the pulled general/code model so `smart` works immediately without 404s.
    pulled_bare = {m.removeprefix("ollama/") for m in pulled_ids}
    if resolved and resolved not in pulled_ids and resolved.removeprefix("ollama/") not in pulled_bare and pulled_ids:
        for fallback_role in ("general", "code", "reasoning", "fast"):
            cand = resolve_role_alias(fallback_role, pulled_ids, profile)
            if cand and (cand in pulled_ids or cand.removeprefix("ollama/") in pulled_bare):
                return RouteDecision(
                    target_role=fallback_role,
                    resolved_model=cand,
                    reason=f"{reason} (fallback to pulled {fallback_role})",
                    recommended_think=rec_think,
                )
    return RouteDecision(
        target_role=target_role,
        resolved_model=resolved or "gemma4:12b",
        reason=reason,
        recommended_think=rec_think,
    )
