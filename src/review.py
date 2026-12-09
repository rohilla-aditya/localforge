"""
Offline Private Git Diff Reviewer (`localforge review`).

Reads local git diffs (staged, unstaged, or against a base ref), filters out lockfiles/binary
noise, truncates safely to local context limits, and runs a focused bug/security/edge-case review
100% locally — zero proprietary code leaves the machine.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

NOISY_PATHS = (
    "uv.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
)

REVIEW_SYSTEM_PROMPT = (
    "You are a concise, senior software engineer doing a private local code review. "
    "Focus ONLY on real bugs, edge cases, security/privacy risks, concurrency issues, and missing tests. "
    "Skip style nitpicks. Format your review as:\n"
    "1. **Summary** (1-2 lines)\n"
    "2. **Findings** (severity: High/Medium/Low, file + exact issue + concrete fix)\n"
    "3. **Verdict** (Ready to push / Needs fixes)"
)


def collect_git_diff(
    repo_dir: str | Path = ".",
    *,
    staged: bool = False,
    base: str | None = None,
    max_chars: int = 16000,
) -> tuple[str, bool]:
    """Return `(diff_text, was_truncated)` for the requested local git diff scope."""
    cwd = str(Path(repo_dir).resolve())
    pathspecs = ["--", ".", *(f":!{p}" for p in NOISY_PATHS)]

    if base:
        cmd = ["git", "diff", f"{base}...HEAD", *pathspecs]
    elif staged:
        cmd = ["git", "diff", "--cached", *pathspecs]
    else:
        # Combine staged + unstaged relative to HEAD (fallback to plain `git diff` if no HEAD yet).
        cmd = ["git", "diff", "HEAD", *pathspecs]

    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 and not base and not staged:
        proc = subprocess.run(["git", "diff", *pathspecs], cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "Failed to run `git diff` (not inside a git repository?)")

    diff = proc.stdout or ""
    if len(diff) > max_chars:
        return diff[:max_chars] + "\n\n... [diff truncated for local context budget] ...", True
    return diff, False


async def review_diff(
    engine,
    diff_text: str,
    *,
    model: str = "code",
    temperature: float = 0.2,
) -> dict:
    """Run a private local code review on `diff_text` using the selected local model."""
    if not diff_text.strip():
        return {"model": model, "review": "No changes found in git diff.", "empty": True}

    messages = [
        {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
        {"role": "user", "content": f"Review this git diff:\n\n```diff\n{diff_text}\n```"},
    ]
    resolved = await engine.resolve_model(model, messages=messages)
    result = await engine.chat(model=resolved, messages=messages, temperature=temperature)
    return {
        "model": resolved,
        "review": result.text,
        "thinking": result.thinking,
        "decode_tps": result.stats.decode_tps,
        "empty": False,
    }
