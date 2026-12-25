"""
gpu_service.py - read LIVE GPU numbers from `nvidia-smi`.

nvidia-smi is a command that comes with the NVIDIA driver. We ask it for
machine-readable CSV, for example:

    nvidia-smi --query-gpu=name,memory.total,... --format=csv,noheader,nounits
    Tesla T4, 15360, 1203, 37, 45, 535.183.01

If nvidia-smi is missing or fails, we report that honestly.
We NEVER invent GPU numbers.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field

FIELDS = [
    "name",
    "memory.total",
    "memory.used",
    "utilization.gpu",
    "temperature.gpu",
    "driver_version",
]


@dataclass
class GpuInfo:
    index: int
    name: str
    memory_total_mb: float | None
    memory_used_mb: float | None
    utilization_pct: float | None
    temperature_c: float | None
    driver_version: str


@dataclass
class GpuStatus:
    available: bool
    gpus: list[GpuInfo] = field(default_factory=list)
    message: str = ""  # explanation when available is False


def _num(value: str) -> float | None:
    """nvidia-smi prints '[N/A]' or '[Not Supported]' for unknown values."""
    try:
        return float(value)
    except ValueError:
        return None


def get_gpu_status() -> GpuStatus:
    if shutil.which("nvidia-smi") is None:
        return GpuStatus(
            available=False,
            message=(
                "nvidia-smi was not found, so no NVIDIA driver is installed on this machine "
                "(or this is not a GPU VM). Ollama will run on the CPU."
            ),
        )
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        return GpuStatus(available=False, message="nvidia-smi did not answer within 5 seconds.")
    except OSError as exc:
        return GpuStatus(available=False, message=f"Could not run nvidia-smi: {exc}")

    if result.returncode != 0:
        err = (result.stderr or result.stdout).strip().splitlines()
        first = err[0] if err else "unknown error"
        return GpuStatus(
            available=False,
            message=(
                f"nvidia-smi failed: {first}. The driver may not be loaded - try 'sudo reboot', "
                "and check Secure Boot (see README > Troubleshooting)."
            ),
        )

    gpus = []
    for i, line in enumerate(result.stdout.strip().splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(FIELDS):
            continue
        gpus.append(
            GpuInfo(
                index=i,
                name=parts[0],
                memory_total_mb=_num(parts[1]),
                memory_used_mb=_num(parts[2]),
                utilization_pct=_num(parts[3]),
                temperature_c=_num(parts[4]),
                driver_version=parts[5],
            )
        )
    if not gpus:
        return GpuStatus(available=False, message="nvidia-smi ran but reported no GPUs.")
    return GpuStatus(available=True, gpus=gpus)
