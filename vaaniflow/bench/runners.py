"""
Pluggable benchmark stage runners wired to real VaaniFlow components.

Safety & honesty guarantees:
- Offline profiles enforce OFFLINE_MODE=1 / HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1
  and NEVER invoke cloud APIs even when API keys are set in the environment.
- Cloud providers are ONLY invoked when `allow_cloud=True` AND the required API key is set.
- Secret values are never stored in HardwareSnapshot or reports; errors pass through
  `redact_sensitive_text`.
- Missing optional/gated weights and unsupported languages (e.g., Odia on faster-whisper)
  are reported as `skipped` / `unavailable` with an explicit reason — never fabricated.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from vaaniflow.audio.ambient_separator import AmbientAudioPreserver
from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
from vaaniflow.bench.metrics import (
    compute_cer_detail,
    compute_chrf_pp,
    compute_rtf,
    compute_sdr_db,
    compute_segment_timing_summary,
    compute_si_sdr_db,
    compute_timing_drift,
    compute_wer_detail,
)
from vaaniflow.bench.report import aggregate_results, compare_profiles
from vaaniflow.bench.schema import (
    BenchClipSpec,
    BenchDatasetManifest,
    BenchLanguage,
    BenchmarkReport,
    BenchProfile,
    ClipBenchmarkResult,
    HardwareSnapshot,
    MetricValue,
)
from vaaniflow.config import Settings
from vaaniflow.models_manager import ModelManager
from vaaniflow.runtime.hardware_profile import HardwareProfiler
from vaaniflow.utils.logging import redact_sensitive_text
from vaaniflow.utils.timing import calculate_silence_padding_ms, calculate_speed_factor


@dataclass
class BenchRunOptions:
    """Options controlling one benchmark run."""

    profiles: list[BenchProfile] = field(default_factory=lambda: [BenchProfile.OFFLINE])
    languages: set[BenchLanguage] | None = None
    stages: set[str] = field(default_factory=lambda: {"asr", "mt", "separation", "timing"})
    whisper_model: str = "small"
    separator: str = "both"  # "demucs" | "spectral" | "both"
    demucs_shifts: int = 0  # 0 = deterministic repeatable benchmarking; 1 = random shift
    allow_cloud: bool = False
    warmup_asr: bool = False  # Opt-in untimed single-clip CUDA warmup before timing ASR RTF
    reuse_identical_asr: bool = True  # Share local ASR output across profiles using identical model
    max_clips: int | None = None
    title: str = "VaaniFlow Benchmark Report"
    reproduce_command: str | None = None
    offline_mode_enforced: bool = True
    settings_override: Settings | None = None


def _get_nvidia_smi_used_mb() -> float | None:
    """Query current GPU memory used (MiB) via nvidia-smi without failing on non-NVIDIA hosts."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None
    try:
        proc = subprocess.run(
            [nvsmi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first_line = (proc.stdout or "").strip().splitlines()
        if not first_line:
            return None
        val = float(first_line[0].strip())
        return round(val, 1) if val >= 0.0 else None
    except Exception:
        return None


def _capture_peak_vram_gb() -> tuple[float | None, float | None, float | None]:
    """Return (torch_peak_allocated_gb, torch_peak_reserved_gb, nvidia_smi_used_mb)."""
    alloc_gb: float | None = None
    res_gb: float | None = None
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                alloc_gb = round(float(torch.cuda.max_memory_allocated()) / (1024.0**3), 3)
                res_gb = round(float(torch.cuda.max_memory_reserved()) / (1024.0**3), 3)
        except Exception:
            pass
    smi_mb = _get_nvidia_smi_used_mb()
    return (alloc_gb, res_gb, smi_mb)


def _get_ffmpeg_version() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    try:
        proc = subprocess.run(
            [ffmpeg, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        first = (proc.stdout or proc.stderr or "").splitlines()
        return first[0].strip()[:120] if first else None
    except Exception:
        return None


def get_git_metadata(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    """Return (short_commit_sha, is_dirty) safely without failing outside git repos."""
    git = shutil.which("git")
    if not git:
        return (None, None)
    try:
        sha_proc = subprocess.run(
            [git, "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 else None
        status_proc = subprocess.run(
            [git, "status", "--porcelain"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else None
        return (sha or None, dirty)
    except Exception:
        return (None, None)


def _get_total_ram_gb() -> float | None:
    try:
        profile = HardwareProfiler.detect()
        if getattr(profile, "ram_gb", 0) > 0:
            return round(float(profile.ram_gb), 2)
    except Exception:
        pass
    return None


def capture_hardware_snapshot(
    *,
    offline_mode_enforced: bool = True,
    cloud_opt_in: bool = False,
    cfg: Settings | None = None,
) -> HardwareSnapshot:
    """Capture host hardware/runtime details and boolean key presence (NEVER secret values)."""
    active_cfg = cfg if cfg is not None else Settings()
    gpu_backend = "none"
    gpu_name: str | None = None
    vram_gb: float | None = None
    try:
        hp = HardwareProfiler.detect()
        gpu_backend = str(getattr(hp, "gpu_backend", "none"))
        gpu_name = getattr(hp, "gpu_name", None) or None
        raw_vram = getattr(hp, "vram_gb", 0.0)
        vram_gb = round(float(raw_vram), 2) if raw_vram else None
    except Exception:
        pass

    torch_version: str | None = None
    torch_cuda = False
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            torch_version = str(getattr(torch, "__version__", "installed"))
            torch_cuda = bool(torch.cuda.is_available())
            if gpu_name is None and torch_cuda:
                gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            torch_version = "import-error"

    key_presence = {
        "SARVAM_API_KEY": bool((active_cfg.sarvam_api_key or os.environ.get("SARVAM_API_KEY", "")).strip()),
        "ELEVENLABS_API_KEY": bool((active_cfg.elevenlabs_api_key or os.environ.get("ELEVENLABS_API_KEY", "")).strip()),
        "GOOGLE_TRANSLATE_API_KEY": bool(
            (active_cfg.google_translate_api_key or os.environ.get("GOOGLE_TRANSLATE_API_KEY", "")).strip()
        ),
        "ASSEMBLYAI_API_KEY": bool((active_cfg.assemblyai_api_key or os.environ.get("ASSEMBLYAI_API_KEY", "")).strip()),
        "HF_TOKEN": bool(os.environ.get("HF_TOKEN", "").strip()),
    }

    return HardwareSnapshot(
        platform=platform.platform(),
        python_version=sys.version.split()[0],
        cpu_count=os.cpu_count() or 1,
        ram_gb=_get_total_ram_gb(),
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        torch_version=torch_version,
        torch_cuda_available=torch_cuda,
        ffmpeg_version=_get_ffmpeg_version(),
        offline_mode_enforced=offline_mode_enforced,
        cloud_opt_in=cloud_opt_in,
        provider_keys_present=key_presence,
    )


def _find_cached_hf_snapshot(repo_slug: str, *, required_file: str | None = None) -> Path | None:
    """Return the first complete snapshot directory inside the local HuggingFace hub cache, if present."""
    hf_home = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf_home:
        hub_dir = Path(hf_home)
    else:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    snapshots_dir = hub_dir / f"models--{repo_slug}" / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    for snap in sorted(snapshots_dir.iterdir()):
        if not snap.is_dir():
            continue
        if required_file is None or (snap / required_file).is_file():
            return snap
    return None


def _build_local_htdemucs_from_hf_cache() -> tuple[Any | None, str | None]:
    """
    Attempt zero-network load of HTDemucs safetensors from local HF cache.
    Returns (model, source_label) or (None, None) if unavailable.
    """
    if importlib.util.find_spec("demucs") is None or importlib.util.find_spec("torch") is None:
        return (None, None)
    snap = _find_cached_hf_snapshot("adefossez--HTDemucs", required_file="955717e8.safetensors")
    if snap is None:
        return (None, None)
    st_path = snap / "955717e8.safetensors"

    from demucs.htdemucs import HTDemucs
    from safetensors.torch import load_file

    # Exact architecture parameters for the official 955717e8 HTDemucs checkpoint
    model = HTDemucs(
        sources=["drums", "bass", "other", "vocals"],
        bottom_channels=512,
        dconv_mode=3,
        t_layers=5,
        t_dropout=0.0,
        t_hidden_scale=4.0,
        t_heads=8,
        t_norm_in=True,
        t_norm_out=True,
        t_cross_first=False,
        t_weight_pos_embed=1.0,
        t_weight_decay=0.0,
        t_lr=None,
        t_layer_scale=True,
        t_gelu=True,
        t_emb="sin",
        t_max_positions=10000,
        t_max_period=10000.0,
        t_global_window=100,
        t_sin_random_shift=0,
        t_sparse_self_attn=False,
        t_sparse_cross_attn=False,
        segment=7.8,
    )
    state_dict = load_file(str(st_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return (model, f"htdemucs-local-hf-cache:{snap.name[:8]}")


def _find_cached_whisper_snapshot(model_size: str, *, required_file: str | None = "model.bin") -> Path | None:
    """Locate a cached faster-whisper snapshot across official Systran and mobiuslabsgmbh repos."""
    slugs = [f"Systran--faster-whisper-{model_size}"]
    if model_size in ("large-v3-turbo", "turbo"):
        slugs.insert(0, "mobiuslabsgmbh--faster-whisper-large-v3-turbo")
    elif model_size == "large":
        slugs.append("Systran--faster-whisper-large-v3")
    for slug in slugs:
        snap = _find_cached_hf_snapshot(slug, required_file=required_file)
        if snap is not None:
            return snap
    return None


def detect_local_capabilities(cfg: Settings | None = None) -> dict[str, Any]:
    """Inspect local cached models, packages, and key presence (safe, zero secrets, zero network)."""
    active_cfg = cfg if cfg is not None else Settings()
    models_dir = Path(active_cfg.models_dir)
    manifest_models_present: list[str] = []
    if models_dir.is_dir():
        for child in sorted(models_dir.iterdir()):
            if child.is_dir() and any(child.iterdir()):
                manifest_models_present.append(child.name)

    whisper_cached = [
        m
        for m in ("tiny", "tiny.en", "base", "base.en", "small", "medium", "large-v3-turbo", "large-v3")
        if _find_cached_whisper_snapshot(m, required_file=None) is not None
    ]
    htdemucs_snap = _find_cached_hf_snapshot("adefossez--HTDemucs")
    kokoro_snap = _find_cached_hf_snapshot("hexgrad--Kokoro-82M")
    e5_snap = _find_cached_hf_snapshot("intfloat--multilingual-e5-small")

    return {
        "hardware": capture_hardware_snapshot(cfg=active_cfg).model_dump(mode="json"),
        "packages": {
            pkg: (importlib.util.find_spec(pkg) is not None)
            for pkg in (
                "numpy",
                "scipy",
                "soundfile",
                "faster_whisper",
                "onnxruntime",
                "torch",
                "torchaudio",
                "demucs",
                "transformers",
                "sentence_transformers",
            )
        },
        "models_dir_populated": manifest_models_present,
        "hf_cache": {
            "faster_whisper": whisper_cached,
            "htdemucs": htdemucs_snap is not None,
            "kokoro_82m_pth": kokoro_snap is not None,
            "multilingual_e5_small": e5_snap is not None,
        },
    }


def _resolve_path(base_dir: Path | None, maybe_rel: str | None) -> Path | None:
    if not maybe_rel:
        return None
    p = Path(maybe_rel)
    if p.is_absolute():
        return p
    return (base_dir / p) if base_dir is not None else p


def _read_wav_info(path: Path) -> tuple[np.ndarray, int, float]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    n_samples = data.shape[0]
    dur_s = float(n_samples) / float(sr) if sr > 0 else 0.0
    return data, int(sr), dur_s


def _probe_duration_ffprobe(path: Path) -> float | None:
    """Fallback duration probe for container/compressed media (.mp4, .m4a, .mkv, .webm)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        val = float((proc.stdout or "").strip())
        return val if val > 0.0 else None
    except Exception:
        return None


def _get_media_duration_s(path: Path) -> float | None:
    """Return media duration in seconds using soundfile first, falling back to ffprobe."""
    try:
        _arr, _sr, dur_s = _read_wav_info(path)
        if dur_s > 0.0:
            return dur_s
    except Exception:
        pass
    return _probe_duration_ffprobe(path)


def _resample_to(arr: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or arr.size == 0:
        return arr
    import math

    from scipy.signal import resample_poly

    g = math.gcd(orig_sr, target_sr)
    return resample_poly(arr, target_sr // g, orig_sr // g, axis=0).astype(np.float32)


def _decode_bytes_to_array(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    return data, int(sr)


def _safe_err(exc: Exception) -> str:
    return redact_sensitive_text(f"{type(exc).__name__}: {exc}")[:240]


def _lang_for_whisper(lang: BenchLanguage) -> str | None:
    """Map BenchLanguage to faster-whisper language code, or None for unsupported/auto."""
    if lang == BenchLanguage.OR:
        return None  # faster-whisper 1.2.1 does not include Odia ('or')
    if lang == BenchLanguage.HINGLISH:
        return None  # Let Whisper auto-detect mixed Hindi/English code-switching
    return lang.value


class BenchmarkRunner:
    """Executes offline/hybrid/cloud benchmark runs against a BenchDatasetManifest."""

    def __init__(self, options: BenchRunOptions) -> None:
        self.options = options
        self._cfg = options.settings_override if options.settings_override is not None else Settings()
        self._whisper_cache: dict[tuple[str, ...], tuple[Any | None, str | None, str | None]] = {}
        self._whisper_warmed: set[str] = set()
        self._asr_result_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._peak_nvidia_smi_mb: float | None = None
        self._demucs_preserver: DemucsAmbientPreserver | None = None
        self._demucs_source_label: str | None = None
        self._demucs_error: str | None = None
        self._demucs_checked = False
        self._spectral_preserver = AmbientAudioPreserver(enabled=True)

    def _get_whisper_model(
        self,
        model_size: str,
        *,
        offline: bool | None = None,
    ) -> tuple[Any | None, str | None, str | None]:
        """Load cached faster-whisper model strictly offline when required.

        Resolves local checkpoint path + device + compute_type before cache lookup so
        mixed offline+hybrid runs share a single GPU/CPU model instance instead of
        double-loading identical local weights (saving VRAM and avoiding FP16 drift).
        """
        is_offline = self.options.offline_mode_enforced if offline is None else offline

        res: tuple[Any | None, str | None, str | None]
        if importlib.util.find_spec("faster_whisper") is None:
            miss_key: tuple[str, ...] = ("missing", model_size, str(is_offline))
            res = (None, None, "faster-whisper is not installed")
            self._whisper_cache[miss_key] = res
            return res

        snap = _find_cached_whisper_snapshot(model_size, required_file="model.bin")
        model_source: str | None = str(snap) if snap is not None else None
        if model_source is None:
            manifest_dir = Path(self._cfg.models_dir) / f"faster-whisper-{model_size}"
            if manifest_dir.is_dir() and (manifest_dir / "model.bin").is_file():
                model_source = str(manifest_dir)

        if model_source is None and is_offline:
            unavail_key: tuple[str, ...] = ("unavail-offline", model_size)
            res = (None, None, f"faster-whisper-{model_size} not found locally while offline mode is enforced")
            self._whisper_cache[unavail_key] = res
            return res

        device = "cpu"
        compute_type = "int8"
        if self._cfg.whisper_device == "cuda" and importlib.util.find_spec("torch") is not None:
            try:
                import torch

                if torch.cuda.is_available():
                    device = "cuda"
                    compute_type = self._cfg.whisper_compute_type or "float16"
            except Exception:
                device = "cpu"
                compute_type = "int8"

        # When model_source is already a verified local directory, local_files_only=True
        # and False load the exact same checkpoint with zero network access — share it!
        if model_source is not None:
            cache_key: tuple[str, ...] = ("local", model_source, device, compute_type)
            local_only = True
        else:
            cache_key = ("remote", model_size, str(is_offline), device, compute_type)
            local_only = is_offline

        if cache_key in self._whisper_cache:
            return self._whisper_cache[cache_key]

        from faster_whisper import WhisperModel

        try:
            model = WhisperModel(
                model_source or model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=local_only,
            )
            label = f"{model_size}/{device}/{compute_type}"
            res = (model, label, None)
        except Exception as exc:
            res = (None, None, _safe_err(exc))
        self._record_nvidia_smi_peak()
        self._whisper_cache[cache_key] = res
        return res

    def _record_nvidia_smi_peak(self) -> float | None:
        smi_mb = _get_nvidia_smi_used_mb()
        if smi_mb is not None:
            if self._peak_nvidia_smi_mb is None or smi_mb > self._peak_nvidia_smi_mb:
                self._peak_nvidia_smi_mb = smi_mb
        return self._peak_nvidia_smi_mb

    def _get_demucs_preserver(
        self,
        *,
        offline: bool | None = None,
    ) -> tuple[DemucsAmbientPreserver | None, str | None, str | None]:
        """Initialize DemucsAmbientPreserver using verified local dir or local HF cache (zero network)."""
        is_offline = self.options.offline_mode_enforced if offline is None else offline
        if self._demucs_checked:
            return (
                self._demucs_preserver,
                self._demucs_source_label,
                None if self._demucs_preserver is not None else (self._demucs_error or "htdemucs unavailable"),
            )
        self._demucs_checked = True
        if importlib.util.find_spec("demucs") is None or importlib.util.find_spec("torch") is None:
            self._demucs_error = "demucs/torch not installed"
            return (None, None, self._demucs_error)

        # Try local models dir first via VaaniFlow's DemucsAmbientPreserver
        local_dir = Path(self._cfg.models_dir) / "htdemucs"
        if local_dir.is_dir() and ((local_dir / "htdemucs.safetensors").is_file() or any(local_dir.glob("*.th"))):
            try:
                mm = ModelManager(
                    manifest_path=self._cfg.model_manifest_path,
                    models_dir=self._cfg.models_dir,
                    offline_mode=is_offline,
                )
                preserver = DemucsAmbientPreserver(
                    enabled=True,
                    fallback_to_spectral=False,
                    model_manager=mm,
                    offline_mode=is_offline,
                    shifts=self.options.demucs_shifts,
                )
                preserver._load_separator_sync()
                self._demucs_preserver = preserver
                self._demucs_source_label = "htdemucs-models-dir"
                return (preserver, self._demucs_source_label, None)
            except Exception as exc:
                self._demucs_error = _safe_err(exc)
                return (None, None, self._demucs_error)

        # Try local HuggingFace hub cache with zero network access
        try:
            model, label = _build_local_htdemucs_from_hf_cache()
        except Exception as exc:
            self._demucs_error = _safe_err(exc)
            return (None, None, self._demucs_error)

        if model is None:
            self._demucs_error = "htdemucs weights not found in models/ or local HuggingFace cache"
            return (None, None, self._demucs_error)

        preserver = DemucsAmbientPreserver(
            enabled=True,
            fallback_to_spectral=False,
            offline_mode=True,
            shifts=self.options.demucs_shifts,
        )
        preserver._separator = model
        preserver._demucs_available = True
        self._demucs_preserver = preserver
        self._demucs_source_label = label
        return (preserver, label, None)

    async def _run_asr(
        self,
        clip: BenchClipSpec,
        profile: BenchProfile,
        media_path: Path | None,
        audio_duration_s: float | None,
        result: ClipBenchmarkResult,
        *,
        profile_offline: bool = True,
    ) -> tuple[float, float]:
        """Run ASR and return (untimed_setup_overhead_s, reused_asr_latency_s)."""
        if media_path is None or not media_path.is_file():
            reason = "no media_path provided" if media_path is None else f"media file not found: {media_path.name}"
            result.wer = MetricValue.skipped(reason, unit="ratio")
            result.cer = MetricValue.skipped(reason, unit="ratio")
            result.asr_rtf = MetricValue.skipped(reason, unit="x")
            result.notes.append(f"asr skipped: {reason}")
            return (0.0, 0.0)

        if clip.is_synthetic_media and clip.reference_transcript is None:
            reason = "synthetic non-speech stem probe (skipped ASR to avoid hallucination metrics)"
            result.wer = MetricValue.skipped(reason, unit="ratio")
            result.cer = MetricValue.skipped(reason, unit="ratio")
            result.asr_rtf = MetricValue.skipped(reason, unit="x")
            result.notes.append(reason)
            return (0.0, 0.0)

        if profile in (BenchProfile.HYBRID, BenchProfile.CLOUD) and self.options.allow_cloud and not profile_offline:
            if (self._cfg.assemblyai_api_key or os.environ.get("ASSEMBLYAI_API_KEY", "")).strip():
                result.asr_provider = "assemblyai"
                result.wer = MetricValue.skipped(
                    "live cloud ASR runner not enabled in default batch; use score subcommand", unit="ratio"
                )
                result.cer = MetricValue.skipped(
                    "live cloud ASR runner not enabled in default batch; use score subcommand", unit="ratio"
                )
                result.asr_rtf = MetricValue.skipped("live cloud ASR skipped", unit="x")
                result.notes.append("cloud ASR key detected but live batch call skipped")
                return (0.0, 0.0)

        if clip.language == BenchLanguage.OR:
            reason = "faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights)"
            result.asr_provider = "whisper"
            result.wer = MetricValue.unavailable(reason, unit="ratio")
            result.cer = MetricValue.unavailable(reason, unit="ratio")
            result.asr_rtf = MetricValue.unavailable(reason, unit="x")
            result.notes.append(reason)
            return (0.0, 0.0)

        t_load_start = time.perf_counter()
        model, label, err = await asyncio.to_thread(
            self._get_whisper_model,
            self.options.whisper_model,
            offline=profile_offline,
        )
        load_overhead_s = time.perf_counter() - t_load_start
        if model is None:
            reason = err or "whisper unavailable"
            result.asr_provider = "whisper"
            result.wer = MetricValue.unavailable(reason, unit="ratio")
            result.cer = MetricValue.unavailable(reason, unit="ratio")
            result.asr_rtf = MetricValue.unavailable(reason, unit="x")
            result.notes.append(f"asr unavailable: {reason}")
            return (load_overhead_s, 0.0)

        result.asr_provider = "whisper"
        result.asr_model = label
        lang_hint = _lang_for_whisper(clip.language)

        asr_cache_key = (label or self.options.whisper_model, clip.clip_id)
        if self.options.reuse_identical_asr and asr_cache_key in self._asr_result_cache:
            cached = self._asr_result_cache[asr_cache_key]
            result.asr_hypothesis = cached["hyp"]
            result.asr_latency_s = cached["asr_latency_s"]
            result.asr_rtf = cached["asr_rtf"].model_copy(deep=True)
            result.wer = cached["wer"].model_copy(deep=True)
            result.cer = cached["cer"].model_copy(deep=True)
            result.wer_edits = cached["wer_edits"]
            result.wer_ref_len = cached["wer_ref_len"]
            result.cer_edits = cached["cer_edits"]
            result.cer_ref_len = cached["cer_ref_len"]
            result.notes.append(
                f"asr reused from identical local whisper checkpoint ({label}) to avoid FP16 re-run drift"
            )
            reused_s = float(cached["asr_latency_s"]) if cached["asr_latency_s"] is not None else 0.0
            return (load_overhead_s, reused_s)

        def _transcribe_sync() -> tuple[str, float, float]:
            t_sync_start = time.perf_counter()
            from vaaniflow.providers.transcription.whisper_provider import _build_initial_prompt

            initial_prompt = _build_initial_prompt(lang_hint) if lang_hint else None
            # Untimed warmup on first clip so CUDA cold-start kernel JIT doesn't inflate first language RTF
            warm_key = label or self.options.whisper_model
            if self.options.warmup_asr and "/cuda/" in warm_key and warm_key not in self._whisper_warmed:
                w_segs, _ = model.transcribe(
                    str(media_path),
                    language=lang_hint,
                    beam_size=1,
                    condition_on_previous_text=False,
                    vad_filter=True,
                )
                for _ in w_segs:
                    break
                self._whisper_warmed.add(warm_key)
            t0 = time.perf_counter()
            setup_s = t0 - t_sync_start
            segments, _info = model.transcribe(
                str(media_path),
                language=lang_hint,
                beam_size=5,
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 500,
                    "speech_pad_ms": 200,
                },
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            if not text:
                segments, _info = model.transcribe(
                    str(media_path),
                    language=lang_hint,
                    beam_size=5,
                    condition_on_previous_text=False,
                    initial_prompt=initial_prompt,
                    vad_filter=False,
                )
                text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            elapsed = time.perf_counter() - t0
            return text, elapsed, setup_s

        try:
            hyp, elapsed_s, warmup_s = await asyncio.to_thread(_transcribe_sync)
            result.asr_hypothesis = hyp
            result.asr_latency_s = round(elapsed_s, 4)
            if audio_duration_s and audio_duration_s > 0:
                rtf = compute_rtf(elapsed_s, audio_duration_s)
                if rtf is not None:
                    result.asr_rtf = MetricValue.measured(rtf, unit="x")
            if clip.reference_transcript is not None:
                wer_d = compute_wer_detail(clip.reference_transcript, hyp)
                cer_d = compute_cer_detail(clip.reference_transcript, hyp)
                result.wer = MetricValue.measured(wer_d.rate, unit="ratio")
                result.cer = MetricValue.measured(cer_d.rate, unit="ratio")
                result.wer_edits = wer_d.edits
                result.wer_ref_len = wer_d.ref_len
                result.cer_edits = cer_d.edits
                result.cer_ref_len = cer_d.ref_len
            else:
                result.wer = MetricValue.skipped("no reference_transcript", unit="ratio")
                result.cer = MetricValue.skipped("no reference_transcript", unit="ratio")
                result.notes.append("asr transcribed without reference_transcript")
            if self.options.reuse_identical_asr:
                self._asr_result_cache[asr_cache_key] = {
                    "hyp": result.asr_hypothesis,
                    "asr_latency_s": result.asr_latency_s,
                    "asr_rtf": result.asr_rtf.model_copy(deep=True),
                    "wer": result.wer.model_copy(deep=True),
                    "cer": result.cer.model_copy(deep=True),
                    "wer_edits": result.wer_edits,
                    "wer_ref_len": result.wer_ref_len,
                    "cer_edits": result.cer_edits,
                    "cer_ref_len": result.cer_ref_len,
                }
            return (load_overhead_s + warmup_s, 0.0)
        except Exception as exc:
            msg = _safe_err(exc)
            result.errors.append(f"asr: {msg}")
            result.wer = MetricValue.error(msg, unit="ratio")
            result.cer = MetricValue.error(msg, unit="ratio")
            return (load_overhead_s, 0.0)

    async def _run_mt(
        self,
        clip: BenchClipSpec,
        profile: BenchProfile,
        audio_duration_s: float | None,
        result: ClipBenchmarkResult,
        *,
        profile_offline: bool = True,
    ) -> None:
        source_text = clip.reference_transcript or result.asr_hypothesis
        if not source_text:
            reason = "no source transcript available for translation"
            result.chrf_pp = MetricValue.skipped(reason, unit="score")
            result.mt_rtf = MetricValue.skipped(reason, unit="x")
            return
        if not clip.target_language:
            result.chrf_pp = MetricValue.skipped("no target_language", unit="score")
            return

        src_lang = "hi" if clip.language == BenchLanguage.HINGLISH else clip.language.value
        can_call_cloud = (
            profile in (BenchProfile.HYBRID, BenchProfile.CLOUD) and self.options.allow_cloud and not profile_offline
        )
        sarvam_key = (self._cfg.sarvam_api_key or os.environ.get("SARVAM_API_KEY", "")).strip()
        if can_call_cloud and sarvam_key:
            try:
                from vaaniflow.providers.translation.sarvam_provider import SarvamTranslationProvider

                provider = SarvamTranslationProvider()
                # Honor benchmark Settings override instead of silently reading global settings
                provider.api_key = sarvam_key
                if not provider.supports_language(src_lang) or not provider.supports_language(clip.target_language):
                    reason = f"sarvam does not support language pair {src_lang}->{clip.target_language}"
                    result.mt_provider = "sarvam"
                    result.chrf_pp = MetricValue.unavailable(reason, unit="score")
                    result.mt_rtf = MetricValue.unavailable(reason, unit="x")
                    result.notes.append(reason)
                    return

                t0 = time.perf_counter()
                try:
                    hyp = await provider.translate(
                        text=source_text,
                        source_language=src_lang,
                        target_language=clip.target_language,
                    )
                finally:
                    await provider.close()
                elapsed_s = time.perf_counter() - t0
                from vaaniflow.config import settings as global_settings

                raw_model = getattr(provider, "model", None)
                model_tag = (
                    raw_model.strip()
                    if isinstance(raw_model, str) and raw_model.strip()
                    else (global_settings.sarvam_translation_model or "mayura:v1")
                )
                result.mt_provider = f"sarvam:{model_tag}"
                result.mt_hypothesis = hyp
                result.mt_latency_s = round(elapsed_s, 4)
                if audio_duration_s and audio_duration_s > 0:
                    rtf = compute_rtf(elapsed_s, audio_duration_s)
                    if rtf is not None:
                        result.mt_rtf = MetricValue.measured(rtf, unit="x")
                if clip.reference_translation is not None:
                    score = compute_chrf_pp(clip.reference_translation, hyp)
                    result.chrf_pp = MetricValue.measured(score, unit="score")
                else:
                    result.chrf_pp = MetricValue.skipped("no reference_translation", unit="score")
                return
            except Exception as exc:
                msg = _safe_err(exc)
                result.errors.append(f"mt(sarvam): {msg}")
                result.chrf_pp = MetricValue.error(msg, unit="score")
                return

        # Offline IndicTrans2 direction-aware check + real provider execution when weights are installed
        from vaaniflow.providers.translation.indictrans2_provider import IndicTrans2Provider

        offline_cfg = self._cfg.model_copy(update={"offline_mode": True}) if profile_offline else self._cfg
        indic_provider = IndicTrans2Provider(app_settings=offline_cfg)
        model_id = indic_provider._resolve_model_id_for_direction(src_lang, clip.target_language)
        indic_dir = Path(self._cfg.models_dir) / model_id
        if not indic_dir.is_dir() or not any(indic_dir.iterdir()):
            reason = (
                f"{model_id} local weights not installed (gated AI4Bharat HF repo); "
                "cloud Sarvam MT requires --profiles hybrid --allow-cloud"
            )
            result.mt_provider = f"indictrans2:{model_id}"
            result.chrf_pp = MetricValue.unavailable(reason, unit="score")
            result.mt_rtf = MetricValue.unavailable(reason, unit="x")
            result.notes.append(reason)
            return

        if not indic_provider.supports_language(src_lang) or not indic_provider.supports_language(clip.target_language):
            reason = f"indictrans2 does not support language pair {src_lang}->{clip.target_language}"
            result.mt_provider = f"indictrans2:{model_id}"
            result.chrf_pp = MetricValue.unavailable(reason, unit="score")
            result.mt_rtf = MetricValue.unavailable(reason, unit="x")
            result.notes.append(reason)
            return

        try:
            t0 = time.perf_counter()
            hyp = await indic_provider.translate(
                text=source_text,
                source_language=src_lang,
                target_language=clip.target_language,
            )
            elapsed_s = time.perf_counter() - t0
            result.mt_provider = f"indictrans2:{model_id}"
            result.mt_hypothesis = hyp
            result.mt_latency_s = round(elapsed_s, 4)
            if audio_duration_s and audio_duration_s > 0:
                rtf = compute_rtf(elapsed_s, audio_duration_s)
                if rtf is not None:
                    result.mt_rtf = MetricValue.measured(rtf, unit="x")
            if clip.reference_translation is not None:
                score = compute_chrf_pp(clip.reference_translation, hyp)
                result.chrf_pp = MetricValue.measured(score, unit="score")
            else:
                result.chrf_pp = MetricValue.skipped("no reference_translation", unit="score")
        except Exception as exc:
            msg = _safe_err(exc)
            result.mt_provider = f"indictrans2:{model_id}"
            result.errors.append(f"mt(indictrans2): {msg}")
            result.chrf_pp = MetricValue.error(msg, unit="score")

    async def _run_separation(
        self,
        clip: BenchClipSpec,
        media_path: Path | None,
        base_dir: Path | None,
        backend_choice: str,
        audio_duration_s: float | None,
        result: ClipBenchmarkResult,
        *,
        profile_offline: bool = True,
    ) -> None:
        if media_path is None or not media_path.is_file():
            reason = "no media_path for separation"
            result.sdr_vocals_db = MetricValue.skipped(reason, unit="dB")
            result.sdr_ambient_db = MetricValue.skipped(reason, unit="dB")
            result.sep_rtf = MetricValue.skipped(reason, unit="x")
            return

        ref_vox_path = _resolve_path(base_dir, clip.clean_vocals_path)
        ref_amb_path = _resolve_path(base_dir, clip.clean_ambient_path)
        raw_bytes = await asyncio.to_thread(media_path.read_bytes)

        preserver: Any
        if backend_choice == "demucs":
            demucs_p, label, err = await asyncio.to_thread(
                self._get_demucs_preserver,
                offline=profile_offline,
            )
            if demucs_p is None:
                reason = err or "demucs unavailable"
                result.separator_backend = "demucs:unavailable"
                result.sdr_vocals_db = MetricValue.unavailable(reason, unit="dB")
                result.si_sdr_vocals_db = MetricValue.unavailable(reason, unit="dB")
                result.sdr_ambient_db = MetricValue.unavailable(reason, unit="dB")
                result.si_sdr_ambient_db = MetricValue.unavailable(reason, unit="dB")
                result.sep_rtf = MetricValue.unavailable(reason, unit="x")
                result.notes.append(f"demucs unavailable: {reason}")
                return
            preserver = demucs_p
            result.separator_backend = label or "htdemucs"
        else:
            preserver = self._spectral_preserver
            result.separator_backend = "spectral-stft"

        try:
            t0 = time.perf_counter()
            sep_res = await preserver.separate(raw_bytes)
            elapsed_s = time.perf_counter() - t0
            result.sep_latency_s = round(elapsed_s, 4)
            if audio_duration_s and audio_duration_s > 0:
                rtf = compute_rtf(elapsed_s, audio_duration_s)
                if rtf is not None:
                    result.sep_rtf = MetricValue.measured(rtf, unit="x")

            if ref_vox_path is not None and ref_vox_path.is_file() and sep_res.vocals_bytes:
                ref_v, ref_sr, _ = _read_wav_info(ref_vox_path)
                est_v, est_sr = _decode_bytes_to_array(sep_res.vocals_bytes)
                if est_sr != ref_sr:
                    est_v = _resample_to(est_v, est_sr, ref_sr)
                sdr_v = compute_sdr_db(ref_v, est_v)
                sisdr_v = compute_si_sdr_db(ref_v, est_v)
                if sdr_v is not None:
                    result.sdr_vocals_db = MetricValue.measured(sdr_v, unit="dB")
                if sisdr_v is not None:
                    result.si_sdr_vocals_db = MetricValue.measured(sisdr_v, unit="dB")
            else:
                result.sdr_vocals_db = MetricValue.skipped("no clean_vocals_path reference", unit="dB")
                result.si_sdr_vocals_db = MetricValue.skipped("no clean_vocals_path reference", unit="dB")

            if ref_amb_path is not None and ref_amb_path.is_file() and sep_res.ambient_bytes:
                ref_a, ref_sr, _ = _read_wav_info(ref_amb_path)
                est_a, est_sr = _decode_bytes_to_array(sep_res.ambient_bytes)
                if est_sr != ref_sr:
                    est_a = _resample_to(est_a, est_sr, ref_sr)
                sdr_a = compute_sdr_db(ref_a, est_a)
                sisdr_a = compute_si_sdr_db(ref_a, est_a)
                if sdr_a is not None:
                    result.sdr_ambient_db = MetricValue.measured(sdr_a, unit="dB")
                if sisdr_a is not None:
                    result.si_sdr_ambient_db = MetricValue.measured(sisdr_a, unit="dB")
            else:
                result.sdr_ambient_db = MetricValue.skipped("no clean_ambient_path reference", unit="dB")
                result.si_sdr_ambient_db = MetricValue.skipped("no clean_ambient_path reference", unit="dB")
        except Exception as exc:
            msg = _safe_err(exc)
            result.errors.append(f"separation({backend_choice}): {msg}")
            result.sdr_vocals_db = MetricValue.error(msg, unit="dB")
            result.sdr_ambient_db = MetricValue.error(msg, unit="dB")

    def _run_timing_probe(
        self,
        clip: BenchClipSpec,
        audio_duration_s: float | None,
        result: ClipBenchmarkResult,
    ) -> None:
        """
        Measure VaaniFlow's segment timing-fit math (`calculate_speed_factor` +
        `calculate_silence_padding_ms`) against clip expected duration & segments.
        """
        expected_ms = clip.expected_duration_ms or (audio_duration_s * 1000.0 if audio_duration_s else None)
        if not expected_ms or expected_ms <= 0:
            result.timing_drift_ms = MetricValue.skipped("no expected_duration_ms or media", unit="ms")
            result.timing_drift_pct = MetricValue.skipped("no expected_duration_ms or media", unit="%")
            return

        if not clip.segments:
            result.timing_drift_ms = MetricValue.skipped("no segments defined for timing probe", unit="ms")
            result.timing_drift_pct = MetricValue.skipped("no segments defined for timing probe", unit="%")
            return

        # Direction-aware clamping stress probe (exercises [0.7, 1.5] clamp bounds in timing.py;
        # NOT a real synthesized TTS duration measurement)
        factor_in = 1.65 if (clip.language == BenchLanguage.EN and clip.target_language != "en") else 0.65
        exp_durs: list[float] = []
        act_durs: list[float] = []
        for seg in clip.segments:
            orig_dur = max(1.0, seg.end_ms - seg.start_ms)
            unaligned_tts_dur = orig_dur * factor_in
            factor = calculate_speed_factor(orig_dur, unaligned_tts_dur)
            fitted_dur = unaligned_tts_dur / factor
            pad_ms = calculate_silence_padding_ms(seg.start_ms, seg.end_ms, fitted_dur)
            exp_durs.append(orig_dur)
            act_durs.append(fitted_dur + pad_ms)

        summary = compute_segment_timing_summary(exp_durs, act_durs)
        if summary is not None:
            drift_ms, drift_pct = compute_timing_drift(sum(exp_durs), sum(act_durs))
            if drift_ms is not None:
                result.timing_drift_ms = MetricValue.measured(drift_ms, unit="ms")
            if drift_pct is not None:
                result.timing_drift_pct = MetricValue.measured(drift_pct, unit="%")
            result.max_segment_drift_ms = MetricValue.measured(summary.max_abs_drift_ms, unit="ms")
            result.tts_provider = f"timing-clamp-probe({factor_in:.2f}x)"
            result.notes.append(
                f"synthetic timing-clamp probe ({factor_in:.2f}x through calculate_speed_factor [0.7, 1.5], not real TTS)"
            )

    async def run_manifest(
        self,
        manifest: BenchDatasetManifest,
        *,
        manifest_path: Path | None = None,
    ) -> BenchmarkReport:
        """Run all selected profiles/stages across the manifest and assemble a BenchmarkReport."""
        self._asr_result_cache.clear()
        self._whisper_warmed.clear()
        self._peak_nvidia_smi_mb = None
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        self._record_nvidia_smi_peak()
        base_dir = manifest_path.parent if manifest_path is not None else None
        selected_clips = [
            c for c in manifest.clips if self.options.languages is None or c.language in self.options.languages
        ]
        if self.options.max_clips is not None:
            selected_clips = selected_clips[: self.options.max_clips]

        sep_backends: list[str]
        if "separation" not in self.options.stages:
            sep_backends = ["none"]
        elif self.options.separator == "both":
            sep_backends = ["spectral", "demucs"]
        else:
            sep_backends = [self.options.separator]

        results: list[ClipBenchmarkResult] = []
        for profile in self.options.profiles:
            profile_offline = self.options.offline_mode_enforced or (profile == BenchProfile.OFFLINE)
            for clip in selected_clips:
                media_path = _resolve_path(base_dir, clip.media_path)
                audio_dur_s: float | None = None
                if media_path is not None and media_path.is_file():
                    audio_dur_s = _get_media_duration_s(media_path)

                clip_backends = sep_backends if (media_path is not None and media_path.is_file()) else [sep_backends[0]]
                for sep_backend in clip_backends:
                    clip_id = clip.clip_id if len(clip_backends) == 1 else f"{clip.clip_id}__{sep_backend}"
                    rec = ClipBenchmarkResult(
                        clip_id=clip_id,
                        profile=profile,
                        language=clip.language,
                        target_language=clip.target_language,
                        media_path=clip.media_path,
                        is_synthetic_media=clip.is_synthetic_media,
                        audio_duration_s=round(audio_dur_s, 4) if audio_dur_s is not None else None,
                    )

                    t_clip_start = time.perf_counter()
                    asr_overhead_s = 0.0
                    asr_reused_s = 0.0
                    if "separation" in self.options.stages and sep_backend != "none":
                        await self._run_separation(
                            clip,
                            media_path,
                            base_dir,
                            sep_backend,
                            audio_dur_s,
                            rec,
                            profile_offline=profile_offline,
                        )
                    if "asr" in self.options.stages:
                        if sep_backend == clip_backends[0]:
                            asr_overhead_s, asr_reused_s = await self._run_asr(
                                clip,
                                profile,
                                media_path,
                                audio_dur_s,
                                rec,
                                profile_offline=profile_offline,
                            )
                        else:
                            rec.notes.append("asr measured once on primary separator row")
                    if "mt" in self.options.stages:
                        if sep_backend == clip_backends[0]:
                            await self._run_mt(
                                clip,
                                profile,
                                audio_dur_s,
                                rec,
                                profile_offline=profile_offline,
                            )
                        else:
                            rec.notes.append("mt measured once on primary separator row")
                    if "timing" in self.options.stages:
                        self._run_timing_probe(clip, audio_dur_s, rec)

                    elapsed_clip = max(0.0, (time.perf_counter() - t_clip_start) - asr_overhead_s + asr_reused_s)
                    rec.end_to_end_latency_s = round(elapsed_clip, 4)
                    if audio_dur_s and audio_dur_s > 0:
                        e2e_rtf = compute_rtf(elapsed_clip, audio_dur_s)
                        if e2e_rtf is not None:
                            rec.end_to_end_rtf = MetricValue.measured(e2e_rtf, unit="x")

                    results.append(rec)
                    if asr_overhead_s > 0.05:
                        self._record_nvidia_smi_peak()
            self._record_nvidia_smi_peak()

        git_sha, git_dirty = get_git_metadata()
        aggregates = aggregate_results(results)
        comparisons = compare_profiles(aggregates) if len(self.options.profiles) >= 2 else []
        hw = capture_hardware_snapshot(
            offline_mode_enforced=self.options.offline_mode_enforced,
            cloud_opt_in=self.options.allow_cloud,
            cfg=self._cfg,
        )
        peak_alloc, peak_res, smi_used = _capture_peak_vram_gb()
        hw.peak_vram_allocated_gb = peak_alloc
        hw.peak_vram_reserved_gb = peak_res
        if smi_used is not None and (self._peak_nvidia_smi_mb is None or smi_used > self._peak_nvidia_smi_mb):
            self._peak_nvidia_smi_mb = smi_used
        hw.nvidia_smi_used_mb = self._peak_nvidia_smi_mb

        methodology = [
            "WER/CER use Unicode NFC normalization preserving Indic combining marks (categories L*, M*, N*); "
            "punctuation including Devanagari danda ('।'/'॥') is mapped to whitespace.",
            "Whisper ASR matches VaaniFlow production WhisperProvider decoding settings (beam_size=5, "
            "condition_on_previous_text=False, script initial_prompt, vad_filter=True with non-VAD fallback; "
            "word_timestamps disabled for text-only scoring).",
            "MT evaluates reference transcripts (oracle source) when reference_transcript is present, "
            "isolating translation quality from upstream ASR errors.",
            "chrF++ follows Popovic (2017) / sacrebleu defaults: char_order=6, word_order=2, beta=2.0, "
            "char_whitespace=False, scaled to [0, 100].",
            "SDR uses aligned energy ratio 10*log10(||ref||^2 / ||ref - est||^2); SI-SDR follows "
            "Le Roux et al. (2019) with zero-mean scale-invariant projection; finite bounds [-100, +100] dB.",
            f"HTDemucs benchmark inference uses shifts={self.options.demucs_shifts} (0 = deterministic, no random shift).",
            "RTF = wall-clock processing_seconds / audio_duration_seconds (lower is faster; <1.0x is faster than real time).",
            "Aggregate dispersion table reports sample std and deterministic percentile bootstrap 95% CI "
            "(1,000 resamples, seed=42) for slices with n >= 5.",
        ]
        if self.options.warmup_asr:
            methodology.append(
                "CUDA warmup enabled (warmup_asr=True): one untimed beam_size=1 pass ran before the first timed Whisper clip "
                "so cold-start kernel JIT does not inflate the first language's RTF."
            )
        if self.options.reuse_identical_asr:
            methodology.append(
                "Local ASR reuse enabled (reuse_identical_asr=True): identical local Whisper checkpoints share cached "
                "per-clip ASR outputs across profiles to eliminate non-deterministic FP16 drift; cached ASR latency is "
                "included in each reusing profile's end_to_end_latency_s and end_to_end_rtf."
            )
        methodology.append(
            "One-time Whisper model load and optional CUDA warmup time are excluded from per-clip "
            "end_to_end_latency_s / end_to_end_rtf so cold-start overhead does not inflate the first clip."
        )
        limitations = [
            "Any skipped or unavailable metric reflects genuinely missing real media, gated model weights "
            "(e.g., AI4Bharat IndicConformer / IndicTrans2 / IndicParler), unsupported language pairs "
            "(faster-whisper does not support Odia 'or'), or unopted cloud API credentials.",
            "Do not extrapolate synthetic stem-probe SDR/timing results to real broadcast speech WER/CER.",
        ]
        if any(r.is_synthetic_media for r in results):
            limitations.append(
                "Synthetic vocal surrogates are harmonic sine stacks without human formants/fricatives; "
                "neural HTDemucs classifies them primarily into the 'other' (instrumental) stem rather than "
                "'vocals'. Do NOT compare spectral-stft vs. HTDemucs SDR on synthetic sine probes — use real "
                "human speech / MUSDB18-HQ stems."
            )
        if not hw.torch_cuda_available:
            limitations.append(
                "PyTorch CUDA was NOT available during this run (CPU-only torch or no CUDA); "
                "neural RTF numbers are CPU-bound and are not representative of GPU production throughput."
            )
        if not self.options.offline_mode_enforced and BenchProfile.OFFLINE in self.options.profiles:
            limitations.append(
                "Mixed offline+cloud profiles ran in one process (process-wide offline_mode_enforced=False); "
                "the offline profile still enforced local_files_only=True and zero cloud calls per stage."
            )

        return BenchmarkReport(
            run_id=uuid.uuid4().hex[:12],
            title=self.options.title,
            git_commit=git_sha,
            git_dirty=git_dirty,
            dataset_name=manifest.name,
            dataset_manifest_path=str(manifest_path) if manifest_path is not None else None,
            contains_synthetic_media=any(r.is_synthetic_media for r in results),
            reproduce_command=self.options.reproduce_command,
            hardware=hw,
            results=results,
            aggregates=aggregates,
            comparisons=comparisons,
            methodology_notes=methodology,
            limitations=limitations,
        )


def score_prediction_records(
    records: Iterable[dict[str, Any]],
    *,
    title: str = "VaaniFlow Offline Scoring Report",
    dataset_name: str = "external-predictions",
    base_dir: Path | None = None,
) -> BenchmarkReport:
    """
    Score pre-computed prediction JSON/JSONL records without running any models.

    Each record accepts optional fields:
      clip_id, profile, language, target_language, is_synthetic_media, audio_duration_s,
      ref_text, hyp_text, asr_provider, asr_model, asr_latency_s,
      ref_translation, hyp_translation, mt_provider, mt_latency_s,
      ref_vocals_path, est_vocals_path, ref_ambient_path, est_ambient_path,
      separator_backend, sep_latency_s,
      expected_duration_ms, actual_duration_ms, end_to_end_latency_s.
    """
    results: list[ClipBenchmarkResult] = []
    for idx, rec in enumerate(records):
        clip_id = str(rec.get("clip_id", f"clip_{idx:04d}"))
        profile = BenchProfile(str(rec.get("profile", "offline")))
        language = BenchLanguage(str(rec.get("language", "en")))
        raw_dur = float(rec["audio_duration_s"]) if rec.get("audio_duration_s") is not None else None
        dur_s = raw_dur if (raw_dur is not None and raw_dur > 0.0) else None

        item = ClipBenchmarkResult(
            clip_id=clip_id,
            profile=profile,
            language=language,
            target_language=rec.get("target_language"),
            is_synthetic_media=bool(rec.get("is_synthetic_media", False)),
            audio_duration_s=dur_s,
            asr_provider=rec.get("asr_provider"),
            asr_model=rec.get("asr_model"),
            mt_provider=rec.get("mt_provider"),
            separator_backend=rec.get("separator_backend"),
        )

        # ASR
        if rec.get("ref_text") is not None and rec.get("hyp_text") is not None:
            ref_t = str(rec["ref_text"])
            hyp_t = str(rec["hyp_text"])
            item.asr_hypothesis = hyp_t
            wd = compute_wer_detail(ref_t, hyp_t)
            cd = compute_cer_detail(ref_t, hyp_t)
            item.wer = MetricValue.measured(wd.rate, unit="ratio")
            item.cer = MetricValue.measured(cd.rate, unit="ratio")
            item.wer_edits = wd.edits
            item.wer_ref_len = wd.ref_len
            item.cer_edits = cd.edits
            item.cer_ref_len = cd.ref_len
        if rec.get("asr_latency_s") is not None:
            lat = float(rec["asr_latency_s"])
            item.asr_latency_s = lat
            if dur_s and dur_s > 0:
                rtf = compute_rtf(lat, dur_s)
                if rtf is not None:
                    item.asr_rtf = MetricValue.measured(rtf, unit="x")

        # MT
        if rec.get("ref_translation") is not None and rec.get("hyp_translation") is not None:
            hyp_mt = str(rec["hyp_translation"])
            item.mt_hypothesis = hyp_mt
            item.chrf_pp = MetricValue.measured(compute_chrf_pp(str(rec["ref_translation"]), hyp_mt), unit="score")
        if rec.get("mt_latency_s") is not None:
            lat_mt = float(rec["mt_latency_s"])
            item.mt_latency_s = lat_mt
            if dur_s and dur_s > 0:
                rtf_mt = compute_rtf(lat_mt, dur_s)
                if rtf_mt is not None:
                    item.mt_rtf = MetricValue.measured(rtf_mt, unit="x")

        # Separation
        if rec.get("ref_vocals_path") and rec.get("est_vocals_path"):
            rv_path = _resolve_path(base_dir, str(rec["ref_vocals_path"]))
            ev_path = _resolve_path(base_dir, str(rec["est_vocals_path"]))
            try:
                if rv_path is None or ev_path is None:
                    raise FileNotFoundError("vocals path missing")
                rv, rsr, _ = _read_wav_info(rv_path)
                ev, esr, _ = _read_wav_info(ev_path)
                if esr != rsr:
                    ev = _resample_to(ev, esr, rsr)
                sdr_v = compute_sdr_db(rv, ev)
                sisdr_v = compute_si_sdr_db(rv, ev)
                if sdr_v is not None:
                    item.sdr_vocals_db = MetricValue.measured(sdr_v, unit="dB")
                if sisdr_v is not None:
                    item.si_sdr_vocals_db = MetricValue.measured(sisdr_v, unit="dB")
            except Exception as exc:
                msg = _safe_err(exc)
                item.errors.append(f"vocals_sdr: {msg}")
                item.sdr_vocals_db = MetricValue.error(msg, unit="dB")
                item.si_sdr_vocals_db = MetricValue.error(msg, unit="dB")

        if rec.get("ref_ambient_path") and rec.get("est_ambient_path"):
            ra_path = _resolve_path(base_dir, str(rec["ref_ambient_path"]))
            ea_path = _resolve_path(base_dir, str(rec["est_ambient_path"]))
            try:
                if ra_path is None or ea_path is None:
                    raise FileNotFoundError("ambient path missing")
                ra, rasr, _ = _read_wav_info(ra_path)
                ea, easr, _ = _read_wav_info(ea_path)
                if easr != rasr:
                    ea = _resample_to(ea, easr, rasr)
                sdr_a = compute_sdr_db(ra, ea)
                sisdr_a = compute_si_sdr_db(ra, ea)
                if sdr_a is not None:
                    item.sdr_ambient_db = MetricValue.measured(sdr_a, unit="dB")
                if sisdr_a is not None:
                    item.si_sdr_ambient_db = MetricValue.measured(sisdr_a, unit="dB")
            except Exception as exc:
                msg = _safe_err(exc)
                item.errors.append(f"ambient_sdr: {msg}")
                item.sdr_ambient_db = MetricValue.error(msg, unit="dB")
                item.si_sdr_ambient_db = MetricValue.error(msg, unit="dB")

        if rec.get("sep_latency_s") is not None:
            lat_sep = float(rec["sep_latency_s"])
            item.sep_latency_s = lat_sep
            if dur_s and dur_s > 0:
                rtf_sep = compute_rtf(lat_sep, dur_s)
                if rtf_sep is not None:
                    item.sep_rtf = MetricValue.measured(rtf_sep, unit="x")

        # Timing
        if rec.get("expected_duration_ms") is not None and rec.get("actual_duration_ms") is not None:
            d_ms, d_pct = compute_timing_drift(float(rec["expected_duration_ms"]), float(rec["actual_duration_ms"]))
            if d_ms is not None:
                item.timing_drift_ms = MetricValue.measured(d_ms, unit="ms")
            if d_pct is not None:
                item.timing_drift_pct = MetricValue.measured(d_pct, unit="%")

        if rec.get("end_to_end_latency_s") is not None:
            lat_e2e = float(rec["end_to_end_latency_s"])
            item.end_to_end_latency_s = lat_e2e
            if dur_s and dur_s > 0:
                rtf_e2e = compute_rtf(lat_e2e, dur_s)
                if rtf_e2e is not None:
                    item.end_to_end_rtf = MetricValue.measured(rtf_e2e, unit="x")

        results.append(item)

    aggregates = aggregate_results(results)
    profiles_seen = {r.profile for r in results}
    comparisons = compare_profiles(aggregates) if len(profiles_seen) >= 2 else []
    git_sha, git_dirty = get_git_metadata()
    return BenchmarkReport(
        run_id=uuid.uuid4().hex[:12],
        title=title,
        git_commit=git_sha,
        git_dirty=git_dirty,
        dataset_name=dataset_name,
        contains_synthetic_media=any(r.is_synthetic_media for r in results),
        hardware=capture_hardware_snapshot(offline_mode_enforced=True, cloud_opt_in=False),
        results=results,
        aggregates=aggregates,
        comparisons=comparisons,
        methodology_notes=[
            "Scored offline from supplied prediction records without invoking inference models.",
            "WER/CER use Unicode NFC normalization preserving Indic combining marks; chrF++ follows Popovic (2017).",
        ],
    )
