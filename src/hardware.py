"""Host hardware profiler — detects CPU/chip, RAM, GPU VRAM, and free disk space."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import psutil

_DISK_CACHE: tuple[float, float] = (0.0, 0.0)  # (expires_monotonic, free_disk_gb)


@dataclass(frozen=True)
class HardwareProfile:
    platform: str
    arch: str
    chip: str
    total_ram_gb: float
    available_ram_gb: float
    used_ram_percent: float
    free_disk_gb: float
    gpu_vendor: str | None  # "apple" | "nvidia" | "amd" | None
    gpu_name: str | None
    gpu_vram_gb: float | None
    tier: str  # "8gb" | "16gb" | "24gb" | "32gb+"
    perf_cores: int | None = None
    memory_bandwidth_gbps: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def classify_tier(total_ram_gb: float, gpu_vram_gb: float | None = None) -> str:
    """Classify host into a hardware memory tier for model recommendations."""
    # On discrete GPU machines, RAM still bounds CPU/hybrid offload, while unified memory uses total_ram_gb.
    effective = max(total_ram_gb, gpu_vram_gb or 0.0)
    if effective < 12:
        return "8gb"
    if effective < 20:
        return "16gb"
    if effective < 32:
        return "24gb"
    return "32gb+"


def _detect_chip() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    _, val = line.split(":", 1)
                    if val.strip():
                        return val.strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _detect_gpu(sys_name: str, arch: str, chip: str, total_ram_gb: float) -> tuple[str | None, str | None, float | None]:
    """Return (vendor, gpu_name, vram_gb) using fast non-blocking probes."""
    if sys_name == "Darwin" and (arch == "arm64" or "apple" in chip.lower()):
        # Apple Silicon unified memory: Metal typically budgets ~70-75% of RAM for GPU workloads.
        return "apple", f"{chip} (Metal)", round(total_ram_gb * 0.75, 1)

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            first = out.splitlines()[0] if out else ""
            if "," in first:
                name, mem_mb = [p.strip() for p in first.split(",", 1)]
                return "nvidia", name, round(float(mem_mb) / 1024.0, 1)
        except Exception:
            pass

    return None, None, None


def _ollama_storage_path() -> Path:
    custom = os.environ.get("OLLAMA_MODELS")
    if custom and Path(custom).exists():
        return Path(custom)
    ollama_dir = Path.home() / ".ollama"
    if ollama_dir.exists():
        return ollama_dir
    return Path.home()


# Theoretical peak memory bandwidth (GB/s) for roofline tok/s efficiency calculations.
# Checked longest/most-specific token first so "M4 Max" matches before "M4".
_BANDWIDTH_TABLE: tuple[tuple[str, float], ...] = (
    ("m4 ultra", 819.0),
    ("m4 max", 546.0),
    ("m4 pro", 273.0),
    ("m4", 120.0),
    ("m3 ultra", 800.0),
    ("m3 max", 400.0),
    ("m3 pro", 150.0),
    ("m3", 100.0),
    ("m2 ultra", 800.0),
    ("m2 max", 400.0),
    ("m2 pro", 200.0),
    ("m2", 100.0),
    ("m1 ultra", 800.0),
    ("m1 max", 400.0),
    ("m1 pro", 200.0),
    ("m1", 68.0),
    ("rtx 5090", 1792.0),
    ("rtx 5080", 960.0),
    ("rtx 4090", 1008.0),
    ("rtx 4080", 717.0),
    ("rtx 4070", 504.0),
    ("rtx 4060", 272.0),
    ("rtx 3090", 936.0),
    ("rtx 3080", 760.0),
    ("rtx 3070", 448.0),
    ("rtx 3060", 360.0),
    ("h100", 3350.0),
    ("a100", 2039.0),
    ("l40s", 864.0),
)


def estimate_memory_bandwidth_gbps(chip: str | None, gpu_name: str | None) -> float | None:
    """Estimate peak memory bandwidth (GB/s) for roofline decode tok/s calculation."""
    haystack = f"{gpu_name or ''} {chip or ''}".lower()
    for token, gbps in _BANDWIDTH_TABLE:
        if token in haystack:
            return gbps
    return None


def estimate_roofline_tps(active_weights_gb: float | None, bandwidth_gbps: float | None) -> float | None:
    """
    Theoretical upper-bound decode tok/s = Memory Bandwidth (GB/s) / Active Weights (GB).
    Assumes ~80% practical memory-bus ceiling for autoregressive token decode.
    """
    if not active_weights_gb or active_weights_gb <= 0 or not bandwidth_gbps or bandwidth_gbps <= 0:
        return None
    return round((bandwidth_gbps * 0.85) / active_weights_gb, 1)


def bandwidth_efficiency_pct(actual_tps: float | None, roofline_tps: float | None) -> float | None:
    if not actual_tps or actual_tps <= 0 or not roofline_tps or roofline_tps <= 0:
        return None
    return round(min(100.0, (actual_tps / roofline_tps) * 100.0), 1)


def _detect_perf_cores(sys_name: str) -> int | None:
    """Detect Performance-core count (Apple Silicon P-cores) so llama.cpp avoids slow E-core barriers."""
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
            val = int(out)
            if val > 0:
                return val
        except Exception:
            pass
    phys = psutil.cpu_count(logical=False)
    return int(phys) if phys and phys > 0 else None


@lru_cache(maxsize=1)
def _static_host_info() -> tuple[str, str, str, float, str | None, str | None, float | None, str, int | None, float | None]:
    """
    Probe immutable host hardware properties once per process.
    Avoids spawning `sysctl` / `nvidia-smi` subprocesses on every inference request.
    """
    sys_name = platform.system()
    arch = platform.machine()
    total_ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    chip = _detect_chip()
    vendor, gpu_name, gpu_vram_gb = _detect_gpu(sys_name, arch, chip, total_ram_gb)
    tier = classify_tier(total_ram_gb, gpu_vram_gb)
    perf_cores = _detect_perf_cores(sys_name)
    bw_gbps = estimate_memory_bandwidth_gbps(chip, gpu_name)
    return sys_name, arch, chip, total_ram_gb, vendor, gpu_name, gpu_vram_gb, tier, perf_cores, bw_gbps


def get_hardware_tier() -> str:
    """Sub-microsecond hardware tier lookup backed by the cached static probe."""
    return _static_host_info()[7]


def get_perf_cores() -> int | None:
    """Sub-microsecond P-core count lookup backed by the cached static probe."""
    return _static_host_info()[8]


def detect_hardware(*, include_disk: bool = True) -> HardwareProfile:
    """Inspect current host CPU/chip, RAM, GPU, and free disk space without hot-path subprocesses."""
    sys_name, arch, chip, total_ram_gb, vendor, gpu_name, gpu_vram_gb, tier, perf_cores, bw_gbps = _static_host_info()
    vm = psutil.virtual_memory()
    available_ram_gb = round(vm.available / (1024**3), 1)

    free_disk_gb = 0.0
    if include_disk:
        global _DISK_CACHE
        now = time.monotonic()
        if now < _DISK_CACHE[0]:
            free_disk_gb = _DISK_CACHE[1]
        else:
            try:
                disk = shutil.disk_usage(_ollama_storage_path())
                free_disk_gb = round(disk.free / (1024**3), 1)
                _DISK_CACHE = (now + 30.0, free_disk_gb)
            except Exception:
                free_disk_gb = 0.0

    return HardwareProfile(
        platform=sys_name,
        arch=arch,
        chip=chip,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        used_ram_percent=vm.percent,
        free_disk_gb=free_disk_gb,
        gpu_vendor=vendor,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        tier=tier,
        perf_cores=perf_cores,
        memory_bandwidth_gbps=bw_gbps,
    )
