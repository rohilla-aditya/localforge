"""
Self-healing structured outputs (JSON / JSON Schema) and tool-call validation & repair.

Small local models (4B-12B) often wrap JSON in markdown fences or miss a single required key.
This module validates outputs in pure Python (zero extra dependencies) and runs a targeted
1-shot repair turn with the exact validation error so OpenAI callers see near-100% reliability.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.backends.base import GenerationResult, GenerationStats

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_json_text(raw: str) -> str:
    """Strip markdown code fences or surrounding prose to isolate a JSON value if present."""
    text = (raw or "").strip()
    if not text:
        return text
    # Direct parse succeeds? Return as-is.
    try:
        json.loads(text)
        return text
    except Exception:
        pass

    # Try fenced block first.
    m = _FENCE_RE.search(text)
    if m:
        candidate = m.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            text = candidate

    # Fallback: slice from first { or [ to matching last } or ].
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [i for i in (start_obj, start_arr) if i >= 0]
    if starts:
        s = min(starts)
        end_ch = "}" if text[s] == "{" else "]"
        e = text.rfind(end_ch)
        if e > s:
            return text[s : e + 1]
    return text


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate a decoded JSON value against a JSON Schema subset; return list of error strings."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return errors

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_type(value, expected_type):
            errors.append(f"{path}: expected type '{expected_type}', got '{type(value).__name__}'")
            return errors
    elif isinstance(expected_type, list):
        if not any(_matches_type(value, t) for t in expected_type if isinstance(t, str)):
            errors.append(f"{path}: expected one of {expected_type}, got '{type(value).__name__}'")
            return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(value)} > maxLength {schema['maxLength']}")

    if isinstance(value, dict):
        required = schema.get("required") or []
        for req_key in required:
            if req_key not in value:
                errors.append(f"{path}: missing required property '{req_key}'")
        props = schema.get("properties") or {}
        for k, v in value.items():
            if k in props and isinstance(props[k], dict):
                errors.extend(validate_json_schema(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property '{k}'")

    if isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(validate_json_schema(item, items_schema, f"{path}[{idx}]"))
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: array length {len(value)} < minItems {schema['minItems']}")

    return errors


def validate_structured_text(raw: str, response_format: str | dict) -> tuple[str | None, list[str]]:
    """
    Validate raw model text against `response_format` ('json' or JSON Schema dict).
    Returns `(normalized_json_str | None, errors)`.
    """
    extracted = extract_json_text(raw)
    try:
        parsed = json.loads(extracted)
    except Exception as e:
        return None, [f"Invalid JSON: {e}"]

    if response_format == "json":
        if not isinstance(parsed, dict):
            return None, [f"Expected a JSON object for json_object mode, got {type(parsed).__name__}"]
        return json.dumps(parsed), []

    if isinstance(response_format, dict):
        errs = validate_json_schema(parsed, response_format)
        if errs:
            return None, errs
        return json.dumps(parsed), []

    return extracted, []


def validate_tool_calls(tool_calls: list[dict], tools: list[dict]) -> list[str]:
    """Validate emitted OpenAI-shaped tool_calls against declared tool definitions."""
    declared: dict[str, dict] = {}
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            declared[str(fn["name"])] = fn

    errors: list[str] = []
    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not fn.get("name"):
            errors.append(f"tool_calls[{idx}]: missing function.name")
            continue
        name = str(fn["name"])
        if name not in declared:
            errors.append(f"tool_calls[{idx}]: undeclared tool '{name}' (valid: {sorted(declared)})")
            continue
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception as e:
            errors.append(f"tool_calls[{idx}] ({name}): arguments are not valid JSON: {e}")
            continue
        if not isinstance(parsed_args, dict):
            errors.append(f"tool_calls[{idx}] ({name}): arguments must be a JSON object")
            continue
        params_schema = declared[name].get("parameters")
        if isinstance(params_schema, dict):
            errors.extend(validate_json_schema(parsed_args, params_schema, f"tool_calls[{idx}].{name}"))
    return errors


def _merge_stats(a: GenerationStats, b: GenerationStats) -> GenerationStats:
    return GenerationStats(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        finish_reason=b.finish_reason or a.finish_reason,
        load_ms=(a.load_ms or 0.0) + (b.load_ms or 0.0) or None,
        prompt_eval_ms=(a.prompt_eval_ms or 0.0) + (b.prompt_eval_ms or 0.0) or None,
        eval_ms=(a.eval_ms or 0.0) + (b.eval_ms or 0.0) or None,
    )


async def heal_structured_output(
    engine,
    chat_args: dict[str, Any],
    result: GenerationResult,
    response_format: str | dict,
    max_repairs: int = 1,
) -> tuple[GenerationResult, str | None]:
    """
    Validate and (if invalid) self-heal a structured JSON response via 1 targeted repair turn.
    Returns `(final_result, badge)` where badge is 'json-validated' | 'json-repaired' | None.
    """
    if result.tool_calls:
        return result, None

    normalized, errors = validate_structured_text(result.text, response_format)
    if not errors and normalized is not None:
        return (
            GenerationResult(
                text=normalized,
                thinking=result.thinking,
                tool_calls=result.tool_calls,
                stats=result.stats,
            ),
            "json-validated",
        )

    current = result
    for _ in range(max_repairs):
        repair_messages = [
            *chat_args["messages"],
            {"role": "assistant", "content": current.text},
            {
                "role": "user",
                "content": (
                    "Your previous response did not match the required JSON format.\n"
                    f"Validation errors:\n- " + "\n- ".join(errors[:6]) + "\n\n"
                    "Return ONLY the corrected raw JSON with no markdown fences or commentary."
                ),
            },
        ]
        repaired = await engine.chat(
            **{**chat_args, "messages": repair_messages, "temperature": 0.0}
        )
        merged_stats = _merge_stats(current.stats, repaired.stats)
        norm2, errors = validate_structured_text(repaired.text, response_format)
        if not errors and norm2 is not None:
            return (
                GenerationResult(
                    text=norm2,
                    thinking=repaired.thinking or current.thinking,
                    tool_calls=repaired.tool_calls,
                    stats=merged_stats,
                ),
                "json-repaired",
            )
        current = GenerationResult(
            text=repaired.text,
            thinking=repaired.thinking,
            tool_calls=repaired.tool_calls,
            stats=merged_stats,
        )

    return current, None


async def heal_tool_calls(
    engine,
    chat_args: dict[str, Any],
    result: GenerationResult,
    tools: list[dict],
    max_repairs: int = 1,
) -> tuple[GenerationResult, str | None]:
    """Validate emitted tool_calls against declared tools and repair malformed arguments once."""
    if not result.tool_calls:
        return result, None

    errors = validate_tool_calls(result.tool_calls, tools)
    if not errors:
        return result, "tools-validated"

    current = result
    for _ in range(max_repairs):
        repair_messages = [
            *chat_args["messages"],
            {
                "role": "user",
                "content": (
                    "Your previous tool call was invalid:\n- "
                    + "\n- ".join(errors[:6])
                    + "\nCall the appropriate declared tool again with strictly valid JSON arguments."
                ),
            },
        ]
        repaired = await engine.chat(
            **{**chat_args, "messages": repair_messages, "temperature": 0.0}
        )
        merged_stats = _merge_stats(current.stats, repaired.stats)
        if repaired.tool_calls:
            errors = validate_tool_calls(repaired.tool_calls, tools)
            if not errors:
                return (
                    GenerationResult(
                        text=repaired.text,
                        thinking=repaired.thinking or current.thinking,
                        tool_calls=repaired.tool_calls,
                        stats=merged_stats,
                    ),
                    "tools-repaired",
                )
        current = GenerationResult(
            text=repaired.text,
            thinking=repaired.thinking,
            tool_calls=repaired.tool_calls,
            stats=merged_stats,
        )

    return current, None
