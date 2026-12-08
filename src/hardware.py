"""Host hardware profiler — detects CPU/chip, RAM, GPU VRAM, and free disk space."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil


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


def detect_hardware() -> HardwareProfile:
    """Inspect current host CPU/chip, RAM, GPU, and free disk space for model downloads."""
    sys_name = platform.system()
    arch = platform.machine()
    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024**3), 1)
    available_ram_gb = round(vm.available / (1024**3), 1)

    try:
        disk = shutil.disk_usage(_ollama_storage_path())
        free_disk_gb = round(disk.free / (1024**3), 1)
    except Exception:
        free_disk_gb = 0.0

    chip = _detect_chip()
    vendor, gpu_name, gpu_vram_gb = _detect_gpu(sys_name, arch, chip, total_ram_gb)
    tier = classify_tier(total_ram_gb, gpu_vram_gb)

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
    )
