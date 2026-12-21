"""
3-Tier Hardware Profiler for adaptive local model sizing and VRAM budgeting.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from vaaniflow.exceptions import ConfigurationError


class HardwareTier(StrEnum):
    TIER1 = "tier1"  # CPU Portable / Low-VRAM (< 5.5 GB)
    TIER2 = "tier2"  # Mid-Range GPU (5.5 GB - 14.9 GB, e.g. 6 GB RTX 4050)
    TIER3 = "tier3"  # Workstation GPU (>= 15.0 GB VRAM)


_VALID_TIER_INPUTS = frozenset({"auto", "tier1", "tier2", "tier3"})


def _detect_ram_gb() -> float:
    try:
        import psutil  # type: ignore[import-not-found]

        return round(float(psutil.virtual_memory().total) / (1024.0**3), 2)
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(float(stat.ullTotalPhys) / (1024.0**3), 2)
        except Exception:
            pass
    else:
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024.0**2), 2)
        except Exception:
            pass
    return 8.0


def _detect_gpu() -> tuple[Literal["cuda", "mps", "cpu"], float]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = round(float(props.total_memory) / (1024.0**3), 2)
            return "cuda", vram_gb
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            # Unified memory on Apple Silicon; estimate shareable GPU budget conservatively
            ram_gb = _detect_ram_gb()
            return "mps", round(ram_gb * 0.65, 2)
    except Exception:
        pass
    return "cpu", 0.0


@dataclass(frozen=True)
class HardwareProfile:
    """Detected or overridden hardware capabilities and tier defaults."""

    tier: HardwareTier
    cpu_count: int
    ram_gb: float
    gpu_backend: Literal["cuda", "mps", "cpu"]
    vram_gb: float
    free_disk_gb: float
    effective_vram_budget_gb: float
    whisper_model_size: str
    whisper_compute_type: str
    indictrans2_variant: str
    tts_default_provider: str


class HardwareProfiler:
    """Detects host CPU/RAM/GPU/disk profile and maps it to Tier 1 / Tier 2 / Tier 3."""

    @classmethod
    def detect(
        cls,
        override_tier: str | None = None,
        vram_budget_override_gb: float = 0.0,
        disk_path: str | Path = ".",
        *,
        gpu_backend_override: Literal["cuda", "mps", "cpu"] | None = None,
        vram_gb_override: float | None = None,
    ) -> HardwareProfile:
        raw_override = (
            override_tier
            if override_tier is not None
            else os.environ.get("VAANIFLOW_HARDWARE_TIER", "auto")
        )
        normalized_override = raw_override.strip().lower() or "auto"
        if normalized_override not in _VALID_TIER_INPUTS:
            raise ConfigurationError(
                f"Invalid hardware tier {raw_override!r}; expected one of {sorted(_VALID_TIER_INPUTS)}"
            )

        cpu_count = max(1, os.cpu_count() or 1)
        ram_gb = _detect_ram_gb()
        if gpu_backend_override is not None:
            gpu_backend: Literal["cuda", "mps", "cpu"] = gpu_backend_override
            vram_gb = float(vram_gb_override) if vram_gb_override is not None else 0.0
        else:
            gpu_backend, detected_vram = _detect_gpu()
            vram_gb = float(vram_gb_override) if vram_gb_override is not None else detected_vram

        try:
            usage = shutil.disk_usage(Path(disk_path))
            free_disk_gb = round(float(usage.free) / (1024.0**3), 2)
        except Exception:
            free_disk_gb = 0.0

        if normalized_override == "auto":
            if gpu_backend in {"cuda", "mps"} and vram_gb >= 15.0:
                tier = HardwareTier.TIER3
            elif gpu_backend in {"cuda", "mps"} and vram_gb >= 5.5:
                tier = HardwareTier.TIER2
            else:
                tier = HardwareTier.TIER1
        else:
            tier = HardwareTier(normalized_override)

        if vram_budget_override_gb > 0.0:
            effective_budget = round(float(vram_budget_override_gb), 2)
        elif tier == HardwareTier.TIER3:
            effective_budget = round(vram_gb if vram_gb >= 15.0 else 16.0, 2)
        elif tier == HardwareTier.TIER2:
            effective_budget = round(vram_gb if vram_gb >= 5.5 else 6.0, 2)
        else:
            effective_budget = 0.0

        if tier == HardwareTier.TIER1:
            whisper_size = "small"
            whisper_compute = "int8"
            indictrans2_variant = "200m"
            tts_default = "kokoro"
        elif tier == HardwareTier.TIER2:
            whisper_size = "large-v3-turbo"
            whisper_compute = "int8"
            indictrans2_variant = "1b"
            tts_default = "indic_parler"
        else:
            whisper_size = "large-v3-turbo"
            whisper_compute = "float16"
            indictrans2_variant = "1b"
            tts_default = "indic_parler"

        return HardwareProfile(
            tier=tier,
            cpu_count=cpu_count,
            ram_gb=ram_gb,
            gpu_backend=gpu_backend,
            vram_gb=round(vram_gb, 2),
            free_disk_gb=free_disk_gb,
            effective_vram_budget_gb=effective_budget,
            whisper_model_size=whisper_size,
            whisper_compute_type=whisper_compute,
            indictrans2_variant=indictrans2_variant,
            tts_default_provider=tts_default,
        )
