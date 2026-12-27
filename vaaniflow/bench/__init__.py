"""
vaaniflow-bench: repeatable real-media & stem-separation benchmark harness
for English, Indic languages (hi, ta, bn, or), and Hinglish (hi-en).
"""

from vaaniflow.bench.charts import ChartArtifact, generate_benchmark_charts
from vaaniflow.bench.metrics import (
    compute_cer,
    compute_cer_detail,
    compute_chrf_pp,
    compute_rtf,
    compute_sdr_db,
    compute_si_sdr_db,
    compute_timing_drift,
    compute_wer,
    compute_wer_detail,
    normalize_text,
)
from vaaniflow.bench.report import (
    aggregate_results,
    compare_profiles,
    render_json,
    render_markdown,
)
from vaaniflow.bench.schema import (
    BENCH_SCHEMA_VERSION,
    BenchClipSpec,
    BenchDatasetManifest,
    BenchLanguage,
    BenchmarkReport,
    BenchProfile,
    ClipBenchmarkResult,
    HardwareSnapshot,
    LanguageAggregate,
    MetricSummary,
    MetricValue,
    ProfileComparison,
)

__all__ = [
    "BENCH_SCHEMA_VERSION",
    "BenchClipSpec",
    "BenchDatasetManifest",
    "BenchLanguage",
    "BenchProfile",
    "BenchmarkReport",
    "ChartArtifact",
    "ClipBenchmarkResult",
    "HardwareSnapshot",
    "LanguageAggregate",
    "MetricSummary",
    "MetricValue",
    "ProfileComparison",
    "aggregate_results",
    "compare_profiles",
    "compute_cer",
    "compute_cer_detail",
    "compute_chrf_pp",
    "compute_rtf",
    "compute_sdr_db",
    "compute_si_sdr_db",
    "compute_timing_drift",
    "compute_wer",
    "compute_wer_detail",
    "generate_benchmark_charts",
    "normalize_text",
    "render_json",
    "render_markdown",
]
