"""
Personal Eval Suites & Upgrade Regression Gate (`localforge eval` & `/v1/evals/*`).

Lets developers test open-source models on *their own* prompts before promoting a role alias
(e.g. `qwen2.5:7b` vs `qwen3:8b`). Zero external dependencies: suites & run history persist
cleanly as JSON under `~/.localforge/evals/`.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.catalog.registry import localforge_home
from src.engine.repair import validate_structured_text
from src.engine.verified import verify_code_blocks_syntax

BUILT_IN_SUITES: dict[str, dict[str, Any]] = {
    "starter": {
        "name": "starter",
        "description": "Balanced 5-prompt local AI regression suite (Python syntax, JSON schema, bug fix, SQL, reasoning).",
        "builtin": True,
        "cases": [
            {
                "id": "py-fib",
                "prompt": "Write a Python function `fib(n)` using memoization inside a ```python code block.",
                "checks": {"python_syntax": True, "contains": ["def fib"]},
            },
            {
                "id": "json-extract",
                "prompt": (
                    "Return ONLY a JSON object with keys `runtime` (string) and `local` (boolean) "
                    "for Ollama running on a MacBook."
                ),
                "response_format": "json",
                "checks": {
                    "json_schema": {
                        "type": "object",
                        "required": ["runtime", "local"],
                        "properties": {
                            "runtime": {"type": "string"},
                            "local": {"type": "boolean"},
                        },
                    }
                },
            },
            {
                "id": "bug-review",
                "prompt": (
                    "Identify the two bugs in this Python function in 2 concise bullets:\n\n"
                    "def average(nums=[]):\n    return sum(nums) / len(nums)"
                ),
                "checks": {"regex": [r"mutable|default", r"empty|zero|ZeroDivision"]},
            },
            {
                "id": "sql-query",
                "prompt": "Write a SQL query returning the top 5 users by total spend from table `orders(user_id, amount)`.",
                "checks": {"regex": [r"SELECT", r"GROUP\s+BY", r"ORDER\s+BY", r"LIMIT\s+5"]},
            },
            {
                "id": "kv-cache",
                "prompt": "Explain in 2 short sentences why KV-cache speeds up LLM decoding.",
                "checks": {"regex": [r"key|value|attention|recomput|previous"]},
            },
        ],
    }
}


def _evals_dir() -> Path:
    d = localforge_home() / "evals"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _runs_path() -> Path:
    return _evals_dir() / "_runs.json"


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "-", name.strip()).strip("-")
    if not cleaned:
        raise ValueError("Eval suite name must contain alphanumeric characters.")
    return cleaned


def list_suites() -> list[dict[str, Any]]:
    """Return built-in suites merged with any user-saved JSON suites."""
    suites: dict[str, dict[str, Any]] = {k: dict(v) for k, v in BUILT_IN_SUITES.items()}
    for path in sorted(_evals_dir().glob("*.json")):
        if path.name.startswith("_"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("name") and isinstance(data.get("cases"), list):
                data["builtin"] = False
                suites[data["name"]] = data
        except Exception:
            continue
    return list(suites.values())


def get_suite(name: str) -> dict[str, Any] | None:
    for s in list_suites():
        if s["name"] == name:
            return s
    return None


def save_suite(suite: dict[str, Any]) -> dict[str, Any]:
    name = _safe_name(str(suite.get("name", "")))
    cases = suite.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Eval suite must include a non-empty 'cases' list.")
    normalized = {
        "name": name,
        "description": str(suite.get("description") or f"Custom eval suite '{name}'"),
        "builtin": False,
        "cases": cases,
    }
    path = _evals_dir() / f"{name}.json"
    path.write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf-8")
    return normalized


def evaluate_checks(text: str, checks: dict[str, Any] | None) -> tuple[bool, list[str]]:
    """Evaluate deterministic assertions on a model output. Returns `(passed, failure_reasons)`."""
    if not checks:
        return bool((text or "").strip()), ([] if (text or "").strip() else ["Empty output"])

    failures: list[str] = []
    lower = (text or "").lower()

    for sub in checks.get("contains") or []:
        if str(sub).lower() not in lower:
            failures.append(f"Missing substring: {sub!r}")

    for sub in checks.get("not_contains") or []:
        if str(sub).lower() in lower:
            failures.append(f"Forbidden substring present: {sub!r}")

    for pat in checks.get("regex") or []:
        if not re.search(str(pat), text or "", re.IGNORECASE):
            failures.append(f"Regex did not match: /{pat}/")

    if checks.get("python_syntax"):
        checked, syn_errs = verify_code_blocks_syntax(text or "")
        if checked == 0:
            failures.append("No ```python code block found")
        elif syn_errs:
            failures.extend(syn_errs)

    if isinstance(checks.get("json_schema"), dict):
        _, schema_errs = validate_structured_text(text or "", checks["json_schema"])
        failures.extend(schema_errs)

    return len(failures) == 0, failures


def load_eval_runs(limit: int = 20) -> list[dict[str, Any]]:
    path = _runs_path()
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data[:limit] if isinstance(data, list) else []
    except Exception:
        return []


def _append_eval_run(run_record: dict[str, Any]) -> None:
    runs = load_eval_runs(limit=49)
    runs.insert(0, run_record)
    _runs_path().write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")


async def run_eval_suite(
    engine,
    suite: dict[str, Any],
    models: list[str],
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Run all cases in `suite` across `models` and produce a regression-gate comparison report."""
    if not models:
        raise ValueError("Provide at least one model to evaluate.")

    model_summaries: list[dict[str, Any]] = []
    for req_model in models:
        resolved = await engine.resolve_model(req_model)
        case_results: list[dict[str, Any]] = []
        passed_count = 0
        tps_values: list[float] = []
        lat_values: list[float] = []

        for idx, case in enumerate(suite["cases"]):
            cid = str(case.get("id") or f"case-{idx + 1}")
            prompt = str(case["prompt"])
            system = case.get("system")
            rf = case.get("response_format")
            messages = []
            if system:
                messages.append({"role": "system", "content": str(system)})
            messages.append({"role": "user", "content": prompt})

            t0 = time.perf_counter()
            err: str | None = None
            output_text = ""
            decode_tps: float | None = None
            try:
                res = await engine.chat(
                    model=resolved,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    think=False,
                    response_format=rf,
                )
                output_text = res.text or ""
                decode_tps = res.stats.decode_tps
            except Exception as e:
                err = str(e)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            lat_values.append(latency_ms)
            if decode_tps is not None:
                tps_values.append(decode_tps)

            if err is not None:
                passed, failures = False, [f"Error: {err}"]
            else:
                passed, failures = evaluate_checks(output_text, case.get("checks"))
            if passed:
                passed_count += 1

            case_results.append({
                "id": cid,
                "passed": passed,
                "failures": failures,
                "latency_ms": latency_ms,
                "decode_tps": decode_tps,
                "output_preview": output_text[:300],
            })

        total = len(suite["cases"])
        pass_rate = round((passed_count / total) * 100.0, 1) if total else 0.0
        avg_tps = round(sum(tps_values) / len(tps_values), 2) if tps_values else None
        avg_lat = round(sum(lat_values) / len(lat_values), 1) if lat_values else None
        model_summaries.append({
            "requested_model": req_model,
            "model": resolved,
            "passed": passed_count,
            "total": total,
            "pass_rate": pass_rate,
            "avg_decode_tps": avg_tps,
            "avg_latency_ms": avg_lat,
            "cases": case_results,
        })

    # Rank primarily by pass_rate, tie-break by avg_decode_tps.
    ranked = sorted(
        model_summaries,
        key=lambda m: (m["pass_rate"], m["avg_decode_tps"] or 0.0),
        reverse=True,
    )
    winner = ranked[0] if ranked else None
    recommendation = None
    if winner and len(ranked) >= 2:
        runner_up = ranked[1]
        delta_pass = round(winner["pass_rate"] - runner_up["pass_rate"], 1)
        recommendation = (
            f"Promote {winner['model']} ({winner['pass_rate']}% pass, "
            f"{winner['avg_decode_tps'] or '—'} tok/s; +{delta_pass}% vs {runner_up['model']})."
        )
    elif winner:
        recommendation = f"{winner['model']} passed {winner['passed']}/{winner['total']} ({winner['pass_rate']}%)."

    record = {
        "run_id": f"eval-{uuid.uuid4().hex[:10]}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "suite": suite["name"],
        "winner": winner["model"] if winner else None,
        "recommendation": recommendation,
        "models": model_summaries,
    }
    _append_eval_run(record)
    return record
