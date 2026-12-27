"""
Pydantic v2 schemas for vaaniflow-bench datasets, results, aggregates, and reports.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal, Optional

from pydantic import BaseModel, Field

BENCH_SCHEMA_VERSION = "1.0.0"


class BenchLanguage(StrEnum):
    """Canonical benchmark language tags covering English, key Indic languages, and Hinglish."""

    EN = "en"
    HI = "hi"
    TA = "ta"
    BN = "bn"
    OR = "or"
    HINGLISH = "hi-en"


class BenchProfile(StrEnum):
    """Execution profile under test."""

    OFFLINE = "offline"
    HYBRID = "hybrid"
    CLOUD = "cloud"


MetricStatus = Literal["measured", "skipped", "error", "unavailable"]


class MetricValue(BaseModel):
    """A single measured or skipped benchmark metric with provenance status."""

    value: Optional[float] = None
    unit: str = ""
    status: MetricStatus = "skipped"
    reason: Optional[str] = None

    @classmethod
    def measured(cls, value: float, unit: str = "") -> "MetricValue":
        return cls(value=round(float(value), 6), unit=unit, status="measured", reason=None)

    @classmethod
    def skipped(cls, reason: str, unit: str = "") -> "MetricValue":
        return cls(value=None, unit=unit, status="skipped", reason=reason)

    @classmethod
    def unavailable(cls, reason: str, unit: str = "") -> "MetricValue":
        return cls(value=None, unit=unit, status="unavailable", reason=reason)

    @classmethod
    def error(cls, reason: str, unit: str = "") -> "MetricValue":
        return cls(value=None, unit=unit, status="error", reason=reason)


class SegmentTimingSpec(BaseModel):
    """Expected speech segment timing for alignment drift measurement."""

    segment_id: str
    start_ms: float = Field(ge=0.0)
    end_ms: float = Field(gt=0.0)
    text: str = ""


class BenchClipSpec(BaseModel):
    """One benchmark item inside a dataset manifest."""

    clip_id: str
    language: BenchLanguage
    target_language: Optional[str] = "hi"
    media_path: Optional[str] = None
    reference_transcript: Optional[str] = None
    reference_translation: Optional[str] = None
    clean_vocals_path: Optional[str] = None
    clean_ambient_path: Optional[str] = None
    expected_duration_ms: Optional[float] = Field(default=None, gt=0.0)
    segments: list[SegmentTimingSpec] = Field(default_factory=list)
    speaker_count: int = Field(default=1, ge=1)
    is_synthetic_media: bool = False
    license: str = "unspecified"
    source_corpus: str = "local"
    tags: list[str] = Field(default_factory=list)


class BenchDatasetManifest(BaseModel):
    """Manifest describing a reproducible evaluation corpus."""

    schema_version: str = BENCH_SCHEMA_VERSION
    name: str
    description: str = ""
    license: str = "unspecified"
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    clips: list[BenchClipSpec] = Field(default_factory=list)


class HardwareSnapshot(BaseModel):
    """Non-secret snapshot of the host hardware and runtime software."""

    platform: str
    python_version: str
    cpu_count: int
    ram_gb: Optional[float] = None
    gpu_backend: str = "none"
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    peak_vram_allocated_gb: Optional[float] = None
    peak_vram_reserved_gb: Optional[float] = None
    nvidia_smi_used_mb: Optional[float] = None
    torch_version: Optional[str] = None
    torch_cuda_available: bool = False
    ffmpeg_version: Optional[str] = None
    offline_mode_enforced: bool = True
    cloud_opt_in: bool = False
    provider_keys_present: dict[str, bool] = Field(default_factory=dict)


class ClipBenchmarkResult(BaseModel):
    """Per-(clip, profile) measurement record."""

    clip_id: str
    profile: BenchProfile
    language: BenchLanguage
    target_language: Optional[str] = None
    media_path: Optional[str] = None
    is_synthetic_media: bool = False
    audio_duration_s: Optional[float] = None

    # ASR
    asr_provider: Optional[str] = None
    asr_model: Optional[str] = None
    asr_hypothesis: Optional[str] = None
    wer: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="ratio"))
    cer: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="ratio"))
    wer_edits: Optional[int] = None
    wer_ref_len: Optional[int] = None
    cer_edits: Optional[int] = None
    cer_ref_len: Optional[int] = None
    asr_latency_s: Optional[float] = None
    asr_rtf: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="x"))

    # MT
    mt_provider: Optional[str] = None
    mt_hypothesis: Optional[str] = None
    chrf_pp: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="score"))
    mt_latency_s: Optional[float] = None
    mt_rtf: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="x"))

    # Source Separation
    separator_backend: Optional[str] = None
    sdr_vocals_db: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="dB"))
    si_sdr_vocals_db: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="dB"))
    sdr_ambient_db: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="dB"))
    si_sdr_ambient_db: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="dB"))
    sep_latency_s: Optional[float] = None
    sep_rtf: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="x"))

    # TTS / Timing Alignment
    tts_provider: Optional[str] = None
    tts_duration_s: Optional[float] = None
    timing_drift_ms: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="ms"))
    timing_drift_pct: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="%"))
    max_segment_drift_ms: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="ms"))
    end_to_end_latency_s: Optional[float] = None
    end_to_end_rtf: MetricValue = Field(default_factory=lambda: MetricValue.skipped("not run", unit="x"))

    notes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MetricSummary(BaseModel):
    """Descriptive statistics over measured samples of one metric."""

    count: int = 0
    mean: Optional[float] = None
    std: Optional[float] = None
    ci95_low: Optional[float] = None
    ci95_high: Optional[float] = None
    median: Optional[float] = None
    p95: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None


class LanguageAggregate(BaseModel):
    """Aggregated metrics for one (profile, language) slice."""

    profile: BenchProfile
    language: BenchLanguage
    total_clips: int = 0
    synthetic_clips: int = 0
    micro_wer: Optional[float] = None
    micro_cer: Optional[float] = None
    wer: MetricSummary = Field(default_factory=MetricSummary)
    cer: MetricSummary = Field(default_factory=MetricSummary)
    chrf_pp: MetricSummary = Field(default_factory=MetricSummary)
    sdr_vocals_db: MetricSummary = Field(default_factory=MetricSummary)
    si_sdr_vocals_db: MetricSummary = Field(default_factory=MetricSummary)
    sdr_ambient_db: MetricSummary = Field(default_factory=MetricSummary)
    si_sdr_ambient_db: MetricSummary = Field(default_factory=MetricSummary)
    timing_drift_ms: MetricSummary = Field(default_factory=MetricSummary)
    timing_drift_pct: MetricSummary = Field(default_factory=MetricSummary)
    asr_rtf: MetricSummary = Field(default_factory=MetricSummary)
    sep_rtf: MetricSummary = Field(default_factory=MetricSummary)
    end_to_end_rtf: MetricSummary = Field(default_factory=MetricSummary)


class ProfileComparison(BaseModel):
    """Side-by-side delta between two profiles on the same language and metric."""

    language: BenchLanguage
    metric: str
    baseline_profile: str
    candidate_profile: str
    baseline_value: Optional[float] = None
    candidate_value: Optional[float] = None
    delta: Optional[float] = None
    unit: str = ""
    lower_is_better: bool = True
    status: Literal["compared", "incomplete"] = "incomplete"


class BenchmarkReport(BaseModel):
    """Complete, self-describing benchmark run artifact."""

    schema_version: str = BENCH_SCHEMA_VERSION
    run_id: str
    title: str = "VaaniFlow Benchmark Report"
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    git_commit: Optional[str] = None
    git_dirty: Optional[bool] = None
    dataset_name: str = "custom"
    dataset_manifest_path: Optional[str] = None
    contains_synthetic_media: bool = False
    reproduce_command: Optional[str] = None
    hardware: HardwareSnapshot
    results: list[ClipBenchmarkResult] = Field(default_factory=list)
    aggregates: list[LanguageAggregate] = Field(default_factory=list)
    comparisons: list[ProfileComparison] = Field(default_factory=list)
    methodology_notes: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
