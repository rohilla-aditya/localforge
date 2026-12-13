"""
localforge CLI — Day-1 friendly entry point for macOS & Linux users.

Commands:
    localforge doctor    Check RAM, Apple Silicon native arch, Ollama GPU offload, and pulled models
    localforge serve     Start the API + /ui dashboard (with optional --open browser launch)
    localforge stats     Print local model speed & latency summary from SQLite
    localforge models    List pulled models and hardware-recommended models
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
import psutil

from src.api.models_mgmt import build_recommendations
from src.backends.gemma4 import select_variant_for_ram
from src.backends.ollama import OllamaBackend
from src.catalog.registry import (
    ROLE_ALIASES,
    load_aliases,
    recommend_for_hardware,
    refresh_catalog,
    save_aliases,
)
from src.hardware import bandwidth_efficiency_pct, detect_hardware, estimate_roofline_tps
from src.tuning import get_model_active_weights_gb, load_tuning_config, recommend_tuning, save_tuning_config


@dataclass
class DiagnosticCheck:
    name: str
    status: str  # "ok" | "warn" | "fail"
    message: str
    hint: str | None = None


def _is_apple_silicon() -> bool:
    if platform.system() != "Darwin":
        return False
    if platform.machine() == "arm64":
        return True
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.optional.arm64"], text=True, stderr=subprocess.DEVNULL)
        return out.strip() == "1"
    except Exception:
        return False


def _ollama_binary_arch(ollama_path: str) -> str | None:
    try:
        resolved = os.path.realpath(ollama_path)
        out = subprocess.check_output(["file", resolved], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return None


def _running_ollama_daemon() -> tuple[int, str] | None:
    """Return (pid, resolved_exe_path) for a running 'ollama serve' process, if detectable."""
    try:
        for proc in psutil.process_iter(["pid", "name", "exe", "cmdline"]):
            try:
                info = proc.info
                cmd = info.get("cmdline") or []
                name = (info.get("name") or "").lower()
                if name != "ollama" and not (cmd and Path(cmd[0]).name.lower() == "ollama"):
                    continue
                if "serve" in cmd or (len(cmd) == 1 and name == "ollama"):
                    exe = info.get("exe") or (cmd[0] if cmd else None)
                    if exe:
                        return info["pid"], os.path.realpath(exe)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except Exception:
        return None
    return None


def _is_rosetta_binary(arch_info: str | None) -> bool:
    return bool(arch_info and "x86_64" in arch_info and "arm64" not in arch_info)


def _is_local_ollama_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def _find_best_ollama_binary() -> str | None:
    """
    Find the best Ollama binary on the machine.
    On Apple Silicon, prefers a native arm64 / universal binary over an Intel x86_64-only one.
    """
    candidates: list[str] = []
    if platform.system() == "Darwin":
        candidates.extend([
            "/Applications/Ollama.app/Contents/Resources/ollama",
            "/opt/homebrew/bin/ollama",
            "/usr/local/bin/ollama",
        ])
    found_on_path = shutil.which("ollama")
    if found_on_path:
        candidates.append(found_on_path)

    seen: set[str] = set()
    existing: list[str] = []
    for path in candidates:
        if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        existing.append(path)

    if not existing:
        return None
    if not _is_apple_silicon():
        return existing[0]

    for path in existing:
        arch = _ollama_binary_arch(path)
        if arch and not _is_rosetta_binary(arch):
            return path
    return existing[0]


def _stop_ollama_daemon(pid: int, exe_path: str) -> None:
    """Gracefully stop an existing Ollama daemon (including Homebrew launchd service if applicable)."""
    if platform.system() == "Darwin" and ("Cellar" in exe_path or "homebrew" in exe_path.lower()):
        brew = shutil.which("brew")
        if brew:
            subprocess.run([brew, "services", "stop", "ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return
        time.sleep(0.15)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _spawn_ollama_daemon(
    binary_path: str,
    apple_silicon: bool,
    extra_env: dict[str, str] | None = None,
) -> subprocess.Popen:
    """Start `ollama serve` detached in the background, forcing native arm64 on Apple Silicon."""
    cmd = ["arch", "-arm64", binary_path, "serve"] if apple_silicon else [binary_path, "serve"]
    env = os.environ.copy()
    tuning_cfg = load_tuning_config()
    if isinstance(tuning_cfg.get("env"), dict):
        for k, v in tuning_cfg["env"].items():
            env.setdefault(str(k), str(v))
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    log_path = Path("/tmp/localforge-ollama.log")
    log_file = open(log_path, "ab")
    try:
        return subprocess.Popen(
            cmd,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_file.close()


async def ensure_optimal_ollama(base_url: str | None = None, wait_seconds: float = 10.0) -> dict:
    """
    Ensure Ollama is running locally using the best native binary for this machine:
      - If Ollama is pointed at a remote host, leaves it untouched.
      - If running under Rosetta x86_64 on Apple Silicon and a native arm64 binary exists,
        stops the x86_64 daemon and launches the native arm64 binary with `arch -arm64`.
      - If Ollama isn't running locally, starts it automatically.
    """
    backend = OllamaBackend(base_url=base_url)
    target_url = backend.base_url
    try:
        if not _is_local_ollama_url(target_url):
            return {"action": "skipped", "message": f"Remote Ollama URL ({target_url}) — not auto-managed."}

        apple_si = _is_apple_silicon()
        best_bin = _find_best_ollama_binary()
        running = _running_ollama_daemon() if platform.system() == "Darwin" else None
        reachable = await backend.health_check()

        # Case 1: Running under Rosetta x86_64 on Apple Silicon -> replace with native arm64
        if apple_si and running is not None:
            pid, daemon_exe = running
            daemon_arch = _ollama_binary_arch(daemon_exe)
            if _is_rosetta_binary(daemon_arch):
                best_arch = _ollama_binary_arch(best_bin) if best_bin else None
                if not best_bin or _is_rosetta_binary(best_arch):
                    return {
                        "action": "warn",
                        "message": (
                            f"Running Ollama (PID {pid}) is x86_64 (Rosetta), and no native arm64 Ollama binary was found. "
                            "Install native Ollama from https://ollama.com/download."
                        ),
                    }
                _stop_ollama_daemon(pid, daemon_exe)
                _spawn_ollama_daemon(best_bin, apple_silicon=True)
                ready = await _wait_for_ollama(backend, wait_seconds)
                if ready:
                    return {
                        "action": "restarted_native",
                        "binary": best_bin,
                        "message": f"Switched Ollama from Rosetta x86_64 (PID {pid}) to native arm64 ({best_bin}) — Apple Metal GPU enabled.",
                    }
                return {
                    "action": "failed",
                    "binary": best_bin,
                    "message": f"Started native arm64 Ollama ({best_bin}) but it did not respond within {wait_seconds:.0f}s (check /tmp/localforge-ollama.log).",
                }

        # Case 2: Already reachable (and not Rosetta)
        if reachable:
            return {"action": "already_running", "message": f"Ollama already running natively at {target_url}."}

        # Case 3: Not running -> start the best binary automatically
        if not best_bin:
            return {
                "action": "missing",
                "message": "Ollama is not installed. Install it from https://ollama.com/download.",
            }

        best_arch = _ollama_binary_arch(best_bin) if apple_si else None
        use_arm64 = apple_si and not _is_rosetta_binary(best_arch)
        _spawn_ollama_daemon(best_bin, apple_silicon=use_arm64)
        ready = await _wait_for_ollama(backend, wait_seconds)
        if ready:
            mode = "native arm64" if use_arm64 else platform.machine()
            return {
                "action": "started",
                "binary": best_bin,
                "message": f"Started Ollama ({mode}) at {target_url} using {best_bin}.",
            }
        return {
            "action": "failed",
            "binary": best_bin,
            "message": f"Started Ollama ({best_bin}) but it did not respond within {wait_seconds:.0f}s (check /tmp/localforge-ollama.log).",
        }
    finally:
        await backend.close()


async def _wait_for_ollama(backend: OllamaBackend, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if await backend.health_check():
            return True
        await asyncio.sleep(0.3)
    return False


async def run_doctor_checks(base_url: str | None = None) -> dict:
    """Run all Day-1 environment & hardware diagnostics and return a structured report."""
    checks: list[DiagnosticCheck] = []
    vm = psutil.virtual_memory()
    ram_gb = round(vm.total / (1024**3), 1)
    avail_gb = round(vm.available / (1024**3), 1)
    recommended_gemma = select_variant_for_ram(ram_gb).value
    arena_opponent = "qwen2.5:7b" if ram_gb >= 12 else "llama3.2:3b"

    # 1. Host hardware & RAM
    checks.append(DiagnosticCheck(
        name="hardware",
        status="ok",
        message=f"{platform.system()} ({platform.machine()}) · {ram_gb} GB RAM ({avail_gb} GB free) → recommended default: {recommended_gemma}",
    ))

    # 2. Ollama binary + running daemon macOS Rosetta detection
    ollama_path = shutil.which("ollama")
    running_daemon = _running_ollama_daemon() if platform.system() == "Darwin" else None
    if not ollama_path and not running_daemon:
        checks.append(DiagnosticCheck(
            name="ollama_binary",
            status="fail",
            message="Ollama CLI not found on PATH.",
            hint="Install Ollama: brew install ollama (macOS) or curl -fsSL https://ollama.com/install.sh | sh (Linux)",
        ))
    else:
        apple_si = _is_apple_silicon()
        daemon_pid, daemon_exe = running_daemon if running_daemon else (None, None)
        daemon_arch = _ollama_binary_arch(daemon_exe) if (apple_si and daemon_exe) else None
        cli_arch = _ollama_binary_arch(ollama_path) if (apple_si and ollama_path) else None

        if apple_si and daemon_exe and _is_rosetta_binary(daemon_arch):
            fix_hint = (
                f"brew services stop ollama && arch -arm64 {ollama_path} serve"
                if (ollama_path and not _is_rosetta_binary(cli_arch))
                else "Stop Intel Homebrew Ollama (brew services stop ollama) and install native arm64 Ollama from https://ollama.com/download."
            )
            checks.append(DiagnosticCheck(
                name="ollama_binary",
                status="warn",
                message=(
                    f"Running Ollama daemon (PID {daemon_pid} at {daemon_exe}) is x86_64 (Rosetta) "
                    "on Apple Silicon — Metal GPU acceleration is disabled (~10x slower)."
                ),
                hint=fix_hint,
            ))
        elif apple_si and ollama_path and _is_rosetta_binary(cli_arch):
            checks.append(DiagnosticCheck(
                name="ollama_binary",
                status="warn",
                message=f"Ollama at {ollama_path} is x86_64 (Rosetta) on Apple Silicon — GPU acceleration is disabled (~10x slower).",
                hint="Install native arm64 Ollama from https://ollama.com/download or native /opt/homebrew.",
            ))
        else:
            shown = daemon_exe or ollama_path
            checks.append(DiagnosticCheck(
                name="ollama_binary",
                status="ok",
                message=f"Ollama found at {shown}" + (" (native arm64)" if apple_si else ""),
            ))

    # 3. Ollama daemon reachability & pulled models
    backend = OllamaBackend(base_url=base_url)
    pulled_ids: set[str] = set()
    try:
        reachable = await backend.health_check()
        if not reachable:
            checks.append(DiagnosticCheck(
                name="ollama_server",
                status="fail",
                message=f"Cannot reach Ollama at {backend.base_url}.",
                hint="Start Ollama in another terminal: ollama serve (or open the Ollama macOS app).",
            ))
        else:
            checks.append(DiagnosticCheck(
                name="ollama_server",
                status="ok",
                message=f"Ollama daemon is reachable at {backend.base_url}.",
            ))

            pulled = await backend.list_models()
            pulled_ids = {m.id for m in pulled}
            pulled_bare = [m.id.removeprefix("ollama/") for m in pulled]
            if not pulled_bare:
                checks.append(DiagnosticCheck(
                    name="models",
                    status="warn",
                    message="No models pulled in Ollama yet.",
                    hint=f"Pull a starter pair for chat & Arena: ollama pull {recommended_gemma} && ollama pull {arena_opponent}",
                ))
            elif len(pulled_bare) == 1:
                checks.append(DiagnosticCheck(
                    name="models",
                    status="warn",
                    message=f"1 model pulled ({pulled_bare[0]}) — pull a 2nd model to unlock the LLM Arena.",
                    hint=f"Try: ollama pull {arena_opponent}",
                ))
            else:
                preview = ", ".join(pulled_bare[:5]) + ("…" if len(pulled_bare) > 5 else "")
                checks.append(DiagnosticCheck(
                    name="models",
                    status="ok",
                    message=f"{len(pulled_bare)} models pulled ({preview}) — Arena ready.",
                ))

            # 4. GPU / VRAM check on currently loaded models
            running = await backend.list_running_models()
            if running:
                cpu_only = [m["name"] for m in running if m["gpu_percent"] == 0]
                if cpu_only:
                    checks.append(DiagnosticCheck(
                        name="gpu_offload",
                        status="warn",
                        message=f"Loaded model(s) running CPU-only (0% VRAM): {', '.join(cpu_only)}.",
                        hint="Check that Ollama is native arm64/CUDA and the model fits in memory.",
                    ))
                else:
                    summary = ", ".join(f"{m['name']} ({m['gpu_percent']}% GPU)" for m in running)
                    checks.append(DiagnosticCheck(
                        name="gpu_offload",
                        status="ok",
                        message=f"GPU acceleration active: {summary}.",
                    ))
            else:
                checks.append(DiagnosticCheck(
                    name="gpu_offload",
                    status="ok",
                    message="No models currently loaded in VRAM (idle — models load on first request).",
                ))
    finally:
        await backend.close()

    # 5. SQLite DB path check
    db_url = os.environ.get("DATABASE_URL", "sqlite+aiosqlite:///./localforge.db")
    if db_url.startswith("sqlite"):
        raw_path = db_url.split("///", 1)[-1]
        db_path = Path(raw_path).resolve()
        parent_writable = db_path.parent.exists() and os.access(db_path.parent, os.W_OK)
        if db_path.exists() and db_path.is_dir():
            checks.append(DiagnosticCheck(
                name="database",
                status="fail",
                message=f"SQLite path {db_path} is a directory instead of a file.",
                hint="Remove the empty directory and let localforge create the SQLite file.",
            ))
        elif parent_writable:
            checks.append(DiagnosticCheck(
                name="database",
                status="ok",
                message=f"SQLite path ready: {db_path}",
            ))
        else:
            checks.append(DiagnosticCheck(
                name="database",
                status="fail",
                message=f"Database directory is not writable: {db_path.parent}",
                hint="Set DATABASE_URL to a writable path.",
            ))

    has_fail = any(c.status == "fail" for c in checks)
    has_warn = any(c.status == "warn" for c in checks)
    return {
        "overall": "fail" if has_fail else ("warn" if has_warn else "ok"),
        "recommended_default": recommended_gemma,
        "recommended_arena_pair": [recommended_gemma, f"ollama/{arena_opponent}"],
        "checks": [asdict(c) for c in checks],
        "recommendations": build_recommendations(ram_gb, pulled_ids),
    }


def _color(text: str, code: str) -> str:
    if not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def _cmd_doctor(args: argparse.Namespace) -> int:
    fix_result = None
    if args.fix:
        fix_result = asyncio.run(ensure_optimal_ollama(base_url=args.ollama_url))
        if not args.json:
            prefix = _color("[fix] ", "36;1")
            print(f"\n{prefix} {fix_result['message']}")

    report = asyncio.run(run_doctor_checks(base_url=args.ollama_url))
    if fix_result is not None:
        report["fix"] = fix_result
    if args.json:
        print(json.dumps(report, indent=2))
        return 1 if report["overall"] == "fail" else 0

    print(_color("\nlocalforge doctor", "1"))
    print("─" * 56)
    tag_map = {
        "ok": _color("[ok]  ", "32;1"),
        "warn": _color("[warn]", "33;1"),
        "fail": _color("[fail]", "31;1"),
    }
    for c in report["checks"]:
        print(f"{tag_map[c['status']]}  {c['message']}")
        if c.get("hint"):
            print(f"        → {c['hint']}")
    print("─" * 56)
    if report["overall"] == "ok":
        print(_color("Everything looks good! Run: localforge serve --open\n", "32"))
    elif report["overall"] == "warn":
        print(_color("Ready with warnings above. Run: localforge doctor --fix (or localforge serve --open)\n", "33"))
    else:
        print(_color("Fix the [fail] items above (or try: localforge doctor --fix).\n", "31"))
    return 1 if report["overall"] == "fail" else 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.model:
        os.environ["DEFAULT_MODEL"] = args.model
    if args.log_level:
        os.environ["LOG_LEVEL"] = args.log_level.upper()
    if getattr(args, "warmup", False):
        os.environ["LOCALFORGE_WARMUP"] = "1"

    if not args.no_auto_ollama:
        result = asyncio.run(ensure_optimal_ollama())
        if result["action"] in ("started", "restarted_native"):
            print(_color("[ok]  ", "32;1") + f" {result['message']}")
        elif result["action"] in ("warn", "failed", "missing"):
            print(_color("[warn]", "33;1") + f" {result['message']}")

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    base = f"http://{display_host}:{args.port}"
    print(_color("\nlocalforge", "1") + " — local-first inference workbench")
    print(f"  UI Dashboard & Arena : {_color(f'{base}/ui', '36')}")
    print(f"  OpenAI Base URL      : {base}/v1")
    print(f"  Interactive API Docs : {base}/docs")
    print(f"  Default Model        : {os.environ.get('DEFAULT_MODEL', 'auto (best pulled for your RAM)')}\n")

    if args.open:
        def _open_later():
            time.sleep(1.2)
            webbrowser.open(f"{base}/ui")

        threading.Thread(target=_open_later, daemon=True).start()

    uvicorn.run(
        "src.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=(args.log_level or "info").lower(),
    )
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    from src.db import logger as db_logger

    async def _load():
        await db_logger.init_db()
        try:
            return await db_logger.get_stats_summary(hours=args.hours)
        finally:
            await db_logger.close_db()

    summary = asyncio.run(_load())
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    win = "all time" if args.hours == 0 else f"last {args.hours}h"
    print(_color(f"\nlocalforge stats ({win})", "1"))
    print("─" * 72)
    print(
        f"Requests: {summary['total_requests']}  "
        f"Success: {summary['success_rate'] * 100:.1f}%  "
        f"Avg tok/s: {summary['avg_decode_tps'] or '—'}  "
        f"p50 TTFT: {summary['p50_ttft_ms'] or '—'} ms"
    )
    models = summary.get("by_model") or []
    if not models:
        print("No requests logged in this window yet.\n")
        return 0
    print(f"\n{'MODEL':<28} {'REQS':>6} {'TOK/S':>8} {'TTFT(ms)':>10} {'LOAD(ms)':>10} {'LAT(ms)':>10}")
    print("-" * 76)
    for m in models:
        print(
            f"{m['model']:<28} {m['requests']:>6} "
            f"{str(m['avg_decode_tps'] or '—'):>8} "
            f"{str(m['avg_ttft_ms'] or '—'):>10} "
            f"{str(m['avg_load_ms'] or '—'):>10} "
            f"{str(m['avg_latency_ms'] or '—'):>10}"
        )
    print()
    return 0


def _confirm(prompt: str, default: bool = False) -> bool:
    """Ask the user for explicit interactive confirmation. Returns False on non-interactive stdin."""
    suffix = " [Y/n] " if default else " [y/N] "
    if not sys.stdin.isatty():
        return False
    try:
        answer = input(prompt + suffix).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if not answer:
        return default
    return answer in ("y", "yes")


async def _pull_with_progress(backend: OllamaBackend, model_id: str) -> None:
    bare = model_id.strip().removeprefix("ollama/")
    last_line = ""
    async for ev in backend.pull_model_stream(bare):
        status = ev.get("status", "")
        pct = ev.get("percent")
        line = f"  [{bare}] {status} ({pct:.1f}%)" if pct is not None else f"  [{bare}] {status}"
        if line != last_line:
            print(f"\r{line:<74}", end="", flush=True)
            last_line = line
    print(f"\r  {_color('✓', '32;1')} Pulled {model_id:<64}")


async def run_init_flow(
    *,
    base_url: str | None = None,
    yes: bool = False,
    minimal: bool = False,
    confirm_fn=_confirm,
) -> dict:
    """
    Consent-first Day-1 setup:
      1. Ensure native Ollama is running.
      2. Profile hardware (chip, RAM, GPU, free disk).
      3. Show recommended starter models + exact download size and ask explicit permission.
      4. Pull approved models and save default role aliases.
    """
    ollama_status = await ensure_optimal_ollama(base_url=base_url)
    profile = detect_hardware()

    backend = OllamaBackend(base_url=base_url)
    try:
        reachable = await backend.health_check()
        if not reachable:
            return {
                "status": "error",
                "message": f"Ollama is not reachable at {backend.base_url}. Install or start Ollama first.",
                "hardware": profile.to_dict(),
                "pulled": [],
            }

        existing_models = await backend.list_models()
        pulled_ids = {m.id for m in existing_models}
        rec = recommend_for_hardware(profile, pulled_ids)

        desired = rec["starter_stack"][:1] if minimal else rec["starter_stack"]
        to_pull = [m for m in desired if not m["pulled"]]

        if not to_pull:
            return {
                "status": "already_ready",
                "message": "Recommended starter stack is already installed!",
                "hardware": profile.to_dict(),
                "starter_stack": [m["id"] for m in desired],
                "pulled": [],
            }

        total_gb = round(sum(m["disk_gb"] for m in to_pull), 1)
        insufficient_disk = profile.free_disk_gb > 0 and profile.free_disk_gb < (total_gb + 2.0)

        print(_color("\nlocalforge init — Day-1 Local AI Setup", "1"))
        print("─" * 64)
        gpu_label = profile.gpu_name or "CPU"
        print(
            f"Hardware : {profile.chip} · {profile.total_ram_gb} GB RAM · "
            f"{profile.free_disk_gb} GB free disk · {gpu_label} (tier: {profile.tier})"
        )
        print(f"Catalog  : v{rec['catalog_version']}")
        print(f"\nRecommended starter models ({len(to_pull)} to download · ~{total_gb} GB total):")
        for i, m in enumerate(to_pull, start=1):
            print(f"  {i}. {m['id']:<22} ({m['size_label']:<8})  {m['description']}")

        if insufficient_disk:
            print(
                _color(
                    f"\n[warn] Only {profile.free_disk_gb} GB free disk — need ~{total_gb + 2.0:.1f} GB "
                    "(including 2 GB headroom). Free up space or re-run with --minimal.\n",
                    "33;1",
                )
            )
            return {
                "status": "insufficient_disk",
                "message": f"Insufficient free disk ({profile.free_disk_gb} GB free, need ~{total_gb + 2.0:.1f} GB).",
                "hardware": profile.to_dict(),
                "pulled": [],
            }

        approved = yes or confirm_fn(f"\nDownload {len(to_pull)} model(s) (~{total_gb} GB) into Ollama now?", False)
        if not approved:
            print("Skipped downloads. No models were downloaded.")
            return {
                "status": "declined",
                "message": "User declined model download.",
                "hardware": profile.to_dict(),
                "pulled": [],
            }

        downloaded: list[str] = []
        for m in to_pull:
            await _pull_with_progress(backend, m["id"])
            downloaded.append(m["id"])

        # Pin sensible default role aliases for downloaded starter stack
        aliases = load_aliases()
        for m in desired:
            if "general" in m["roles"] and "general" not in aliases:
                aliases["general"] = m["id"]
            if "code" in m["roles"] and "code" not in aliases:
                aliases["code"] = m["id"]
        if aliases:
            save_aliases(aliases)

        return {
            "status": "ok",
            "ollama_setup": ollama_status,
            "hardware": profile.to_dict(),
            "pulled": downloaded,
            "aliases": aliases,
        }
    finally:
        await backend.close()


async def run_upgrade_flow(
    *,
    base_url: str | None = None,
    check_only: bool = False,
    refresh: bool = False,
    yes: bool = False,
    benchmark: bool = False,
    remove_old: bool = False,
    confirm_fn=_confirm,
) -> dict:
    """
    Check for newer open-source models that supersede installed models and fit this hardware.
    Downloads and removals ALWAYS require explicit confirmation (or --yes / --remove-old).
    """
    if refresh:
        await refresh_catalog()

    profile = detect_hardware()
    backend = OllamaBackend(base_url=base_url)
    try:
        pulled = await backend.list_models()
        pulled_ids = {m.id for m in pulled}
        rec = recommend_for_hardware(profile, pulled_ids)
        upgrades = rec["upgrades"]

        report = {
            "catalog_version": rec["catalog_version"],
            "hardware": profile.to_dict(),
            "upgrades": upgrades,
            "upgraded": [],
            "removed": [],
        }
        if check_only or not upgrades:
            return report

        for upg in upgrades:
            old_model = upg["current_model"]
            new_model = upg["suggested_model"]
            if not upg["fits_disk"]:
                print(
                    _color(
                        f"[warn] Skipping {new_model} ({upg['size_label']}): not enough free disk ({profile.free_disk_gb} GB free).",
                        "33;1",
                    )
                )
                continue

            print(f"\nUpgrade available: {old_model} → {_color(new_model, '36;1')} ({upg['size_label']})")
            print(f"  {upg['reason']}")
            approved = yes or confirm_fn(f"Download {new_model} ({upg['size_label']}) now?", False)
            if not approved:
                print(f"  Skipped {new_model}.")
                continue

            await _pull_with_progress(backend, new_model)
            report["upgraded"].append({"from": old_model, "to": new_model})

            # Optional quick blind Arena proof (old vs new)
            if benchmark:
                await _run_upgrade_benchmark(old_model, new_model)

            # Update role aliases pointing to old_model (or matching roles)
            aliases = load_aliases()
            for role in ROLE_ALIASES:
                if aliases.get(role) == old_model or (role in upg["roles"] and role not in aliases):
                    aliases[role] = new_model
            save_aliases(aliases)
            print(f"  Updated role aliases to use {new_model}.")

            should_remove = remove_old or confirm_fn(
                f"Remove older model {old_model} from Ollama to reclaim disk space?", False
            )
            if should_remove:
                await backend.delete_model(old_model.removeprefix("ollama/"))
                report["removed"].append(old_model)
                print(f"  Removed {old_model}.")

        return report
    finally:
        await backend.close()


async def _run_upgrade_benchmark(old_model: str, new_model: str) -> None:
    """Run a quick blind Arena head-to-head between the old and newly downloaded model."""
    from src.apps.arena import ArenaRunner
    from src.db import logger as db_logger
    from src.engine.engine import InferenceEngine
    from src.models.arena import ArenaRunRequest

    print(f"  Running quick blind Arena benchmark: {old_model} vs {new_model}…")
    await db_logger.init_db()
    engine = InferenceEngine()
    try:
        runner = ArenaRunner(engine)
        res = await runner.run(ArenaRunRequest(
            prompt="Explain the difference between TCP and UDP in 3 concise bullet points.",
            candidates=[old_model, new_model],
            judge_model=new_model,
            max_tokens=200,
            think=False,
            judge_think=False,
        ))
        print(f"  Arena winner: {_color(str(res.winner_model), '32;1')}")
        for c in res.candidates:
            tps = c.timings.decode_tps if c.timings else None
            print(f"    #{c.rank or '-'} {c.model:<24} score={c.overall_score}/10  tok/s={tps or '—'}")
    except Exception as e:
        print(f"  [warn] Benchmark skipped: {e}")
    finally:
        await engine.shutdown()
        await db_logger.close_db()


def _cmd_init(args: argparse.Namespace) -> int:
    result = asyncio.run(run_init_flow(
        base_url=args.ollama_url,
        yes=args.yes,
        minimal=args.minimal,
    ))
    if result["status"] == "error":
        print(_color(f"\n[fail] {result['message']}\n", "31;1"))
        return 1
    if result["status"] == "already_ready":
        print(_color(f"\n[ok]   {result['message']} Run: localforge serve --open\n", "32;1"))
        return 0
    if result["status"] == "ok":
        print(_color("\nSetup complete! Run: localforge serve --open\n", "32;1"))
        return 0
    return 0


def _cmd_upgrade(args: argparse.Namespace) -> int:
    try:
        result = asyncio.run(run_upgrade_flow(
            base_url=args.ollama_url,
            check_only=args.check or args.json,
            refresh=args.refresh,
            yes=args.yes,
            benchmark=args.benchmark,
            remove_old=args.remove_old,
        ))
    except Exception as e:
        print(_color(f"\n[fail] Upgrade check failed: {e}\n", "31;1"))
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    upgrades = result["upgrades"]
    if not upgrades:
        print(_color(f"\n[ok] All installed models are up to date (catalog v{result['catalog_version']}).\n", "32"))
        return 0

    if args.check:
        print(_color(f"\nlocalforge upgrade --check (catalog v{result['catalog_version']})", "1"))
        print("─" * 68)
        for u in upgrades:
            print(f"  • {u['current_model']} → {_color(u['suggested_model'], '36;1')} ({u['size_label']})")
            print(f"    {u['reason']}")
        print("\nRun `localforge upgrade` to download with confirmation.\n")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    async def _fetch():
        profile = detect_hardware()
        backend = OllamaBackend(base_url=args.ollama_url)
        try:
            pulled = await backend.list_models()
        finally:
            await backend.close()
        pulled_ids = {m.id for m in pulled}
        rec = recommend_for_hardware(profile, pulled_ids)
        return profile, pulled, rec

    profile, pulled, rec = asyncio.run(_fetch())
    if args.json:
        print(json.dumps({
            "hardware": profile.to_dict(),
            "catalog_version": rec["catalog_version"],
            "pulled": [m.model_dump() for m in pulled],
            "aliases": rec["aliases"],
            "upgrades": rec["upgrades"],
            "recommended": rec["models"],
        }, indent=2))
        return 0

    print(_color(f"\nlocalforge models ({profile.chip} · {profile.total_ram_gb} GB RAM · {profile.free_disk_gb} GB free disk)", "1"))
    print("─" * 78)
    if pulled:
        print("Pulled in Ollama:")
        for m in pulled:
            print(f"  ✓ {m.id:<30} {m.size or ''}")
    else:
        print("Pulled in Ollama: (none — run `localforge init` to download starter models)")

    if rec["upgrades"]:
        print(_color("\nUpgrades available (run `localforge upgrade`):", "36;1"))
        for u in rec["upgrades"]:
            print(f"  ↑ {u['current_model']} → {u['suggested_model']} ({u['size_label']}) — {u['reason']}")

    print("\nRole aliases (pass these as \"model\" in API calls for zero-code upgrades):")
    for role, target in rec["aliases"].items():
        print(f"  {role:<12} → {target}")

    print(f"\nCatalog v{rec['catalog_version']} recommendations:")
    for r in rec["models"]:
        mark = "✓" if r["pulled"] else ("★" if r["recommended"] else " ")
        fit = "fits RAM" if r["fits_ram"] else f"needs {r['min_ram_gb']} GB+"
        print(f"  {mark} {r['id']:<24} {r['size_label']:<9} [{fit:<12}] {r['description']}")
    print()
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    profile = detect_hardware()
    rec = recommend_tuning(profile)
    active = load_tuning_config()

    applied = False
    restarted_ollama = False
    if args.apply:
        cfg_to_save = {
            "tier": rec.tier,
            "env": rec.env,
            "max_ctx_bucket": rec.max_ctx_bucket,
            "num_batch": rec.recommended_num_batch,
            "num_thread": rec.recommended_num_thread,
            "pin_perf_cores": bool(rec.recommended_num_thread),
            "default_keep_alive": rec.default_keep_alive,
            "bucket_ctx_enabled": True,
            "apply_sampling_profiles": True,
        }
        save_tuning_config(cfg_to_save)
        active = cfg_to_save
        applied = True

        if args.restart_ollama:
            binary = _find_best_ollama_binary()
            if binary:
                running = _running_ollama_daemon()
                if running:
                    _stop_ollama_daemon(running[0], running[1])
                _spawn_ollama_daemon(binary, _is_apple_silicon(), extra_env=rec.env)
                restarted_ollama = True

    if args.json:
        print(json.dumps({
            "hardware": profile.to_dict(),
            "recommended": rec.to_dict(),
            "active_config": active,
            "applied": applied,
            "restarted_ollama": restarted_ollama,
        }, indent=2))
        return 0

    bw_str = f" · ~{profile.memory_bandwidth_gbps:.0f} GB/s" if profile.memory_bandwidth_gbps else ""
    pcore_str = f" · {profile.perf_cores} P-cores" if profile.perf_cores else ""
    print(_color(f"\nlocalforge tune ({profile.chip} · {profile.total_ram_gb} GB RAM{pcore_str}{bw_str})", "1"))
    print("─" * 78)
    print("Recommended Ollama runtime environment:")
    for k, v in rec.env.items():
        print(f"  export {k}={v}")
    print(f"\nDynamic context ceiling:  {rec.max_ctx_bucket} tokens (sticky buckets: 4k/8k/16k/32k)")
    print(f"Prefill batch size:       num_batch={rec.recommended_num_batch}")
    if rec.recommended_num_thread:
        print(f"Performance-core threads: num_thread={rec.recommended_num_thread} (P-cores only)")
    print(f"Model pin keep_alive:     {rec.default_keep_alive}")
    if rec.mlx_hint:
        print(_color("\nApple Silicon MLX + speculative decoding (1.5×–2.2× tok/s):", "36;1"))
        print(f"  {rec.mlx_hint}")
        print("  Query via model='mlx/mlx-community/Qwen3-8B-4bit'.")
    print(_color("\nllama-server + speculative decoding (optional native runtime):", "36;1"))
    print(f"  {rec.llamacpp_hint}")
    print("  Query via model='llamacpp/<model>'.")
    print("\nWhy these help:")
    for tip in rec.tips:
        print(f"  • {tip}")
    if applied:
        print(_color("\n✓ Saved tuning profile to ~/.localforge/config.json.", "32;1"))
        if restarted_ollama:
            print(_color("✓ Restarted Ollama with Flash Attention + KV-cache quantization enabled.", "32;1"))
        else:
            print("  Tip: pass `--apply --restart-ollama` to relaunch local Ollama with these env vars now.")
    else:
        print("\nRun `localforge tune --apply --restart-ollama` to activate these optimizations.")
    print()
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from src.api.stats import DEFAULT_BENCH_PROMPT
    from src.engine.engine import InferenceEngine

    profile = detect_hardware()
    prompt = args.prompt or DEFAULT_BENCH_PROMPT
    args.prompt = prompt

    async def _run_sweep():
        engine = InferenceEngine()
        orig_cfg = load_tuning_config()
        try:
            target = args.models[0] if args.models else "auto"
            resolved = await engine.resolve_model(target)
            configs = [
                ("num_batch=512  think=off", {"num_batch": 512}, False),
                ("num_batch=1024 think=off", {"num_batch": 1024}, False),
                ("num_batch=2048 think=off", {"num_batch": 2048}, False),
                ("num_batch=1024 think=on", {"num_batch": 1024}, True),
            ]
            sweep_rows = []
            for label, overrides, think_flag in configs:
                save_tuning_config({**orig_cfg, **overrides, "bucket_ctx_enabled": True})
                t0 = time.perf_counter()
                t_first = None
                chunks = 0
                stats = None
                err = None
                try:
                    async for ch in engine.chat_stream(
                        model=resolved,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        think=think_flag,
                    ):
                        if ch.text or ch.thinking:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks += 1
                        if ch.stats is not None:
                            stats = ch.stats
                except Exception as e:
                    err = str(e)
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ttft_ms = round((t_first - t0) * 1000.0, 2) if t_first is not None else None
                comp_tok = (stats.completion_tokens if stats else 0) or chunks
                decode_tps = stats.decode_tps if stats else None
                if decode_tps is None and comp_tok and t_first is not None:
                    decode_tps = round(comp_tok / max(0.001, time.perf_counter() - t_first), 2)
                sweep_rows.append({
                    "label": label,
                    "model": resolved,
                    "num_batch": overrides["num_batch"],
                    "think": think_flag,
                    "success": err is None,
                    "error": err,
                    "ttft_ms": ttft_ms,
                    "decode_tps": decode_tps,
                    "tokens": comp_tok,
                    "total_ms": total_ms,
                })
            return resolved, sweep_rows, orig_cfg
        finally:
            await engine.shutdown()

    if getattr(args, "sweep", False):
        resolved, sweep_rows, orig_cfg = asyncio.run(_run_sweep())
        ok_rows = [r for r in sweep_rows if r["success"] and r["decode_tps"] is not None]
        best = max(ok_rows, key=lambda r: (r["decode_tps"], -(r["ttft_ms"] or 999999))) if ok_rows else None
        saved_best = False
        if best and getattr(args, "save", False):
            save_tuning_config({**orig_cfg, "num_batch": best["num_batch"], "bucket_ctx_enabled": True})
            saved_best = True
        else:
            save_tuning_config(orig_cfg)

        if args.json:
            print(json.dumps({
                "hardware": profile.to_dict(),
                "model": resolved,
                "best": best,
                "saved": saved_best,
                "results": sweep_rows,
            }, indent=2))
            return 0

        print(_color(f"\nlocalforge bench --sweep ({resolved} on {profile.chip})", "1"))
        print("─" * 82)
        print(f"{'Configuration':<28} {'Decode tok/s':>13} {'TTFT':>10} {'Tokens':>8} {'Total':>10}")
        print("─" * 82)
        for r in sweep_rows:
            if not r["success"]:
                print(f"{r['label']:<28}  ERROR: {r['error']}")
                continue
            tps = f"{r['decode_tps']:.1f} tok/s" if r["decode_tps"] is not None else "—"
            ttft = f"{r['ttft_ms']:.0f}ms" if r["ttft_ms"] is not None else "—"
            tot = f"{r['total_ms']/1000:.2f}s"
            mark = " ★" if best and r["label"] == best["label"] else ""
            print(f"{r['label']:<28} {tps:>13} {ttft:>10} {r['tokens']:>8} {tot:>10}{mark}")
        if best:
            msg = f"Fastest config: {best['label']} ({best['decode_tps']:.1f} tok/s)"
            print(_color(f"\n→ {msg}", "32;1"))
            if saved_best:
                print(_color(f"✓ Persisted num_batch={best['num_batch']} to ~/.localforge/config.json.\n", "32"))
            else:
                print("  Pass `--save` to persist the winning num_batch into ~/.localforge/config.json.\n")
        return 0

    async def _run():
        engine = InferenceEngine()
        try:
            models = list(args.models) if args.models else []
            if not models:
                pulled = await engine.list_all_models()
                chat_models = [
                    m.id for m in pulled
                    if not any(tok in m.id.lower() for tok in ("embed", "minilm", "bge-"))
                ]
                models = chat_models[:3] if chat_models else ["auto"]

            rows = []
            for m in models:
                t0 = time.perf_counter()
                t_first = None
                chunks = 0
                stats = None
                err = None
                resolved = m
                try:
                    resolved = await engine.resolve_model(m)
                    async for ch in engine.chat_stream(
                        model=resolved,
                        messages=[{"role": "user", "content": args.prompt}],
                        temperature=0.0,
                        max_tokens=args.max_tokens,
                        think=False,
                    ):
                        if ch.text or ch.thinking:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunks += 1
                        if ch.stats is not None:
                            stats = ch.stats
                except Exception as e:
                    err = str(e)
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ttft_ms = round((t_first - t0) * 1000.0, 2) if t_first is not None else None
                comp_tok = (stats.completion_tokens if stats else 0) or chunks
                decode_tps = stats.decode_tps if stats else None
                if decode_tps is None and comp_tok and t_first is not None:
                    decode_tps = round(comp_tok / max(0.001, time.perf_counter() - t_first), 2)
                active_w = get_model_active_weights_gb(resolved)
                roofline = estimate_roofline_tps(active_w, profile.memory_bandwidth_gbps)
                bw_eff = bandwidth_efficiency_pct(decode_tps, roofline)
                rows.append({
                    "model": resolved,
                    "success": err is None,
                    "error": err,
                    "ttft_ms": ttft_ms,
                    "decode_tps": decode_tps,
                    "roofline_tps": roofline,
                    "bandwidth_efficiency_pct": bw_eff,
                    "tokens": comp_tok,
                    "total_ms": total_ms,
                })
            return rows
        finally:
            await engine.shutdown()

    rows = asyncio.run(_run())

    if args.json:
        print(json.dumps({"hardware": profile.to_dict(), "results": rows}, indent=2))
        return 0

    bw_note = f" · ~{profile.memory_bandwidth_gbps:.0f} GB/s" if profile.memory_bandwidth_gbps else ""
    print(_color(f"\nlocalforge bench ({profile.chip} · {profile.total_ram_gb} GB RAM{bw_note})", "1"))
    print("─" * 88)
    print(f"{'Model':<28} {'Decode tok/s':>13} {'Roofline':>12} {'BW Eff':>8} {'TTFT':>9} {'Total':>9}")
    print("─" * 88)
    for r in rows:
        if not r["success"]:
            print(f"{r['model']:<28}  ERROR: {r['error']}")
            continue
        tps = f"{r['decode_tps']:.1f} tok/s" if r["decode_tps"] is not None else "—"
        roof = f"~{r['roofline_tps']:.0f} tok/s" if r["roofline_tps"] is not None else "—"
        eff = f"{r['bandwidth_efficiency_pct']:.0f}%" if r["bandwidth_efficiency_pct"] is not None else "—"
        ttft = f"{r['ttft_ms']:.0f}ms" if r["ttft_ms"] is not None else "—"
        tot = f"{r['total_ms']/1000:.2f}s"
        print(f"{r['model']:<28} {tps:>13} {roof:>12} {eff:>8} {ttft:>9} {tot:>9}")
    print()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from src.engine.engine import InferenceEngine
    from src.evals import get_suite, list_suites, run_eval_suite, save_suite

    if args.eval_action == "list":
        suites = list_suites()
        if args.json:
            print(json.dumps({"suites": suites}, indent=2))
            return 0
        print(_color("\nlocalforge eval suites", "1"))
        print("─" * 78)
        for s in suites:
            tag = "[built-in]" if s.get("builtin") else "[custom]"
            print(f"  {s['name']:<18} {tag:<11} {len(s['cases'])} cases — {s.get('description', '')}")
        print("\nRun a suite: `localforge eval run starter --models ollama/qwen2.5:7b,ollama/qwen3:8b`\n")
        return 0

    if args.eval_action == "init":
        name = args.suite or "my-suite"
        starter = get_suite("starter")
        assert starter is not None
        saved = save_suite({
            "name": name,
            "description": f"Personal eval suite '{name}'",
            "cases": starter["cases"],
        })
        print(f"✓ Created custom eval suite '{saved['name']}' under ~/.localforge/evals/{saved['name']}.json")
        return 0

    suite_name = args.suite or "starter"
    suite = get_suite(suite_name)
    if suite is None:
        print(f"Eval suite '{suite_name}' not found. Run `localforge eval list` to see available suites.", file=sys.stderr)
        return 1

    models = [m.strip() for m in (args.models or "").split(",") if m.strip()]

    async def _run():
        engine = InferenceEngine()
        try:
            chosen = models
            if not chosen:
                pulled = await engine.list_all_models()
                chat_m = [m.id for m in pulled if not any(t in m.id.lower() for t in ("embed", "minilm", "bge-"))]
                chosen = chat_m[:2] if chat_m else ["auto"]
            return await run_eval_suite(engine, suite, chosen)
        finally:
            await engine.shutdown()

    report = asyncio.run(_run())
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(_color(f"\nlocalforge eval — suite '{report['suite']}' ({report['run_id']})", "1"))
    print("─" * 78)
    print(f"{'Model':<32} {'Passed':>10} {'Pass %':>9} {'Avg tok/s':>12} {'Avg Latency':>12}")
    print("─" * 78)
    for m in report["models"]:
        tps = f"{m['avg_decode_tps']:.1f}" if m["avg_decode_tps"] is not None else "—"
        lat = f"{m['avg_latency_ms']/1000:.2f}s" if m["avg_latency_ms"] is not None else "—"
        print(f"{m['model']:<32} {m['passed']}/{m['total']:>7} {m['pass_rate']:>8.1f}% {tps:>12} {lat:>12}")
    if report.get("recommendation"):
        print(_color(f"\n→ {report['recommendation']}\n", "32;1"))
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from src.engine.engine import InferenceEngine
    from src.knowledge import index_path

    async def _run():
        engine = InferenceEngine()
        try:
            return await index_path(
                args.name,
                args.path,
                engine=engine,
                use_embeddings=not args.no_embeddings,
            )
        finally:
            await engine.shutdown()

    res = asyncio.run(_run())
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(
        f"✓ Indexed '{res['collection']}': {res['files_indexed']} files, "
        f"{res['chunks_indexed']} chunks ({res['mode']})."
    )
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    from src.engine.engine import InferenceEngine
    from src.knowledge import ask_collection

    async def _run():
        engine = InferenceEngine()
        try:
            return await ask_collection(
                engine,
                args.collection,
                args.question,
                model=args.model,
                top_k=args.top_k,
            )
        finally:
            await engine.shutdown()

    res = asyncio.run(_run())
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"\n[{res['model']} · collection={res['collection']}]\n")
    print(res["answer"])
    print("\nSources:")
    for c in res["citations"]:
        print(f"  • {c}")
    print()
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    from src.engine.engine import InferenceEngine
    from src.review import collect_git_diff, review_diff

    try:
        diff_text, truncated = collect_git_diff(
            args.repo, staged=args.staged, base=args.base, max_chars=args.max_chars
        )
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if not diff_text.strip():
        print("No git diff changes to review.")
        return 0

    async def _run():
        engine = InferenceEngine()
        try:
            return await review_diff(engine, diff_text, model=args.model)
        finally:
            await engine.shutdown()

    res = asyncio.run(_run())
    if args.json:
        print(json.dumps({**res, "truncated": truncated}, indent=2))
        return 0
    print(_color(f"\nlocalforge review ({res['model']} · 100% private)", "1"))
    if truncated:
        print(_color("  Note: diff was truncated to fit local context budget.", "33"))
    print("─" * 78)
    print(res["review"])
    print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localforge",
        description="Local-first LLM inference gateway, observability dashboard, and Arena.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Hardware-aware Day-1 setup: download starter models with your permission")
    p_init.add_argument("--ollama-url", default=None, help="Override Ollama URL")
    p_init.add_argument("--minimal", action="store_true", help="Only offer the single primary model (skip Arena opponent)")
    p_init.add_argument("-y", "--yes", action="store_true", help="Skip interactive confirmation prompt")
    p_init.set_defaults(func=_cmd_init)

    p_upg = sub.add_parser("upgrade", help="Check for newer open-source models that fit your hardware and upgrade safely")
    p_upg.add_argument("--ollama-url", default=None, help="Override Ollama URL")
    p_upg.add_argument("--check", action="store_true", help="Only check and list available upgrades (no downloads)")
    p_upg.add_argument("--refresh", action="store_true", help="Fetch the latest remote model catalog before checking")
    p_upg.add_argument("--benchmark", action="store_true", help="Run a blind Arena comparison (old vs new) after pulling")
    p_upg.add_argument("--remove-old", action="store_true", help="Remove superseded model after upgrading")
    p_upg.add_argument("-y", "--yes", action="store_true", help="Skip download confirmation prompt")
    p_upg.add_argument("--json", action="store_true", help="Output JSON upgrade report (implies --check)")
    p_upg.set_defaults(func=_cmd_upgrade)

    p_doc = sub.add_parser("doctor", help="Check hardware, native arm64/GPU, Ollama, and pulled models")
    p_doc.add_argument("--ollama-url", default=None, help="Override Ollama URL")
    p_doc.add_argument("--fix", action="store_true", help="Auto-start Ollama or switch a Rosetta x86_64 daemon to native arm64")
    p_doc.add_argument("--json", action="store_true", help="Output JSON report")
    p_doc.set_defaults(func=_cmd_doctor)

    p_srv = sub.add_parser("serve", help="Start the localforge server and /ui dashboard")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    p_srv.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    p_srv.add_argument("--model", default=None, help="Set DEFAULT_MODEL for this session")
    p_srv.add_argument("--log-level", default=None, help="Logging level (INFO, DEBUG, WARNING)")
    p_srv.add_argument("--no-auto-ollama", action="store_true", help="Do not auto-start or restart local Ollama")
    p_srv.add_argument("--warmup", action="store_true", help="Pre-load the default model into VRAM in the background on startup")
    p_srv.add_argument("--open", action="store_true", help="Open http://127.0.0.1:<port>/ui in your browser")
    p_srv.set_defaults(func=_cmd_serve)

    p_stats = sub.add_parser("stats", help="Show model speed and latency stats from SQLite")
    p_stats.add_argument("--hours", type=int, default=24, help="Lookback hours (0 = all time)")
    p_stats.add_argument("--json", action="store_true", help="Output JSON summary")
    p_stats.set_defaults(func=_cmd_stats)

    p_models = sub.add_parser("models", help="List pulled and hardware-recommended models")
    p_models.add_argument("--ollama-url", default=None, help="Override Ollama URL")
    p_models.add_argument("--json", action="store_true", help="Output JSON")
    p_models.set_defaults(func=_cmd_models)

    p_tune = sub.add_parser("tune", help="Inspect and apply hardware-optimal Flash Attention, KV-cache & MLX tuning")
    p_tune.add_argument("--apply", action="store_true", help="Persist recommended tuning profile to ~/.localforge/config.json")
    p_tune.add_argument("--restart-ollama", action="store_true", help="Restart local Ollama with the tuned environment variables")
    p_tune.add_argument("--json", action="store_true", help="Output JSON tuning report")
    p_tune.set_defaults(func=_cmd_tune)

    p_bench = sub.add_parser("bench", help="Benchmark TTFT, decode tok/s & bandwidth efficiency across local models/runtimes")
    p_bench.add_argument("models", nargs="*", help="Models to benchmark (defaults to pulled chat models)")
    p_bench.add_argument("--prompt", default=None, help="Custom benchmark prompt")
    p_bench.add_argument("--max-tokens", type=int, default=160, help="Max tokens per model (default: 160)")
    p_bench.add_argument("--sweep", action="store_true", help="Empirically sweep num_batch & think modes to find fastest settings")
    p_bench.add_argument("--save", action="store_true", help="With --sweep, save the fastest num_batch to ~/.localforge/config.json")
    p_bench.add_argument("--json", action="store_true", help="Output JSON benchmark report")
    p_bench.set_defaults(func=_cmd_bench)

    p_eval = sub.add_parser("eval", help="Run personal eval suites to verify local model upgrades")
    p_eval.add_argument("eval_action", choices=("list", "init", "run"), help="Action: list, init, or run")
    p_eval.add_argument("suite", nargs="?", default="starter", help="Suite name (default: starter)")
    p_eval.add_argument("--models", default=None, help="Comma-separated models to compare (e.g. ollama/qwen2.5:7b,ollama/qwen3:8b)")
    p_eval.add_argument("--json", action="store_true", help="Output JSON report")
    p_eval.set_defaults(func=_cmd_eval)

    p_index = sub.add_parser("index", help="Index a local folder/codebase into SQLite FTS5 + embeddings for private RAG")
    p_index.add_argument("path", help="Local file or folder path to index")
    p_index.add_argument("--name", default="default", help="Collection name (default: default)")
    p_index.add_argument("--no-embeddings", action="store_true", help="Index with SQLite FTS5 BM25 only (skip embeddings)")
    p_index.add_argument("--json", action="store_true", help="Output JSON summary")
    p_index.set_defaults(func=_cmd_index)

    p_ask = sub.add_parser("ask", help="Ask a question grounded in a local indexed collection with file citations")
    p_ask.add_argument("question", help="Question to ask")
    p_ask.add_argument("--collection", "-c", default="default", help="Indexed collection name (default: default)")
    p_ask.add_argument("--model", "-m", default="auto", help="Model or role alias (default: auto)")
    p_ask.add_argument("--top-k", type=int, default=5, help="Chunks to retrieve (default: 5)")
    p_ask.add_argument("--json", action="store_true", help="Output JSON response")
    p_ask.set_defaults(func=_cmd_ask)

    p_rev = sub.add_parser("review", help="Run a 100% private local code review on your git diff")
    p_rev.add_argument("--repo", default=".", help="Git repository path (default: current directory)")
    p_rev.add_argument("--staged", action="store_true", help="Review only staged changes (--cached)")
    p_rev.add_argument("--base", default=None, help="Diff against a base ref (e.g. main)")
    p_rev.add_argument("--model", "-m", default="code", help="Model or role alias (default: code)")
    p_rev.add_argument("--max-chars", type=int, default=16000, help="Max diff characters sent to model")
    p_rev.add_argument("--json", action="store_true", help="Output JSON review")
    p_rev.set_defaults(func=_cmd_review)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
