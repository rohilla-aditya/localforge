"""
Test-Time Compute & Static Code Verification (`verified` and `code-verified` modes).

Lifts accuracy on smaller open-source models (4B-12B) at the gateway layer:
  - `code-verified`: Extracts fenced Python/JSON code blocks and checks syntax statically
    (`ast.parse` / `json.loads` — never executes untrusted code). On syntax error, feeds the
    exact SyntaxError line & message back for a 1-shot self-fix.
  - `verified`: Runs a fast Draft -> Self-Critique & Refine pass so edge cases and slips are
    caught before the final answer is returned.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from src.backends.base import GenerationResult, GenerationStats

VERIFIED_MODES = ("verified", "code-verified")

_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```")


def verify_code_blocks_syntax(text: str) -> tuple[int, list[str]]:
    """
    Statically check fenced Python and JSON code blocks (zero code execution).
    Returns `(blocks_checked, syntax_errors)`.
    """
    checked = 0
    errors: list[str] = []
    for idx, match in enumerate(_CODE_BLOCK_RE.finditer(text or ""), start=1):
        lang = (match.group(1) or "").strip().lower()
        code = match.group(2)
        if lang in ("python", "py", "python3"):
            checked += 1
            try:
                ast.parse(code)
            except SyntaxError as e:
                errors.append(f"Python block #{idx} line {e.lineno}: {e.msg}")
        elif lang == "json":
            checked += 1
            try:
                json.loads(code)
            except json.JSONDecodeError as e:
                errors.append(f"JSON block #{idx} line {e.lineno}: {e.msg}")
    return checked, errors


def _merge_stats(a: GenerationStats, b: GenerationStats) -> GenerationStats:
    return GenerationStats(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        finish_reason=b.finish_reason or a.finish_reason,
        load_ms=(a.load_ms or 0.0) + (b.load_ms or 0.0) or None,
        prompt_eval_ms=(a.prompt_eval_ms or 0.0) + (b.prompt_eval_ms or 0.0) or None,
        eval_ms=(a.eval_ms or 0.0) + (b.eval_ms or 0.0) or None,
    )


async def run_verified_chat(
    engine,
    chat_args: dict[str, Any],
    mode: str,
) -> tuple[GenerationResult, str]:
    """
    Execute a `verified` or `code-verified` generation over `engine.chat`.
    Returns `(GenerationResult, verification_badge)`.
    """
    draft = await engine.chat(**chat_args)

    if mode == "code-verified":
        checked, errors = verify_code_blocks_syntax(draft.text)
        if not errors:
            badge = f"syntax-verified ({checked} block{'s' if checked != 1 else ''})" if checked else "code-checked"
            return draft, badge

        fix_messages = [
            *chat_args["messages"],
            {"role": "assistant", "content": draft.text},
            {
                "role": "user",
                "content": (
                    "Static syntax verification found error(s) in your code:\n- "
                    + "\n- ".join(errors[:6])
                    + "\n\nFix the syntax errors and return the complete corrected response."
                ),
            },
        ]
        fixed = await engine.chat(**{**chat_args, "messages": fix_messages, "temperature": 0.1})
        merged = _merge_stats(draft.stats, fixed.stats)
        checked2, errors2 = verify_code_blocks_syntax(fixed.text)
        badge = "syntax-repaired" if not errors2 else "syntax-warning"
        return (
            GenerationResult(
                text=fixed.text,
                thinking=fixed.thinking or draft.thinking,
                tool_calls=fixed.tool_calls,
                stats=merged,
            ),
            badge,
        )

    # Default: `verified` (Draft -> Self-Critique & Refine)
    refine_messages = [
        *chat_args["messages"],
        {"role": "assistant", "content": draft.text},
        {
            "role": "user",
            "content": (
                "Carefully review your previous answer for factual mistakes, logic gaps, "
                "missed edge cases, or unclear phrasing. Then output ONLY the improved, "
                "final answer (do not mention the draft or review process)."
            ),
        },
    ]
    refined = await engine.chat(
        **{**chat_args, "messages": refine_messages, "temperature": min(float(chat_args.get("temperature", 0.7)), 0.4)}
    )
    merged = _merge_stats(draft.stats, refined.stats)
    return (
        GenerationResult(
            text=refined.text,
            thinking=refined.thinking or draft.thinking,
            tool_calls=refined.tool_calls,
            stats=merged,
        ),
        "self-verified",
    )
