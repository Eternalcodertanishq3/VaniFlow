"""Unit tests for `vaaniflow.bench.charts` and the `vaaniflow-bench charts` CLI command."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from vaaniflow.bench.charts import generate_benchmark_charts  # noqa: E402
from vaaniflow.bench.cli import main as bench_main
from vaaniflow.bench.report import aggregate_results
from vaaniflow.bench.schema import (
    BenchLanguage,
    BenchmarkReport,
    BenchProfile,
    ClipBenchmarkResult,
    HardwareSnapshot,
    MetricValue,
)


def _make_hw(*, keys: dict[str, bool] | None = None) -> HardwareSnapshot:
    return HardwareSnapshot(
        platform="test-platform",
        python_version="3.11.0",
        cpu_count=8,
        ram_gb=16.0,
        gpu_backend="cuda",
        gpu_name="Test RTX GPU",
        vram_gb=6.0,
        torch_version="2.14.1+cu126",
        torch_cuda_available=True,
        ffmpeg_version="ffmpeg 8.1",
        offline_mode_enforced=False,
        cloud_opt_in=True,
        provider_keys_present=keys or {"SARVAM_API_KEY": True, "HF_TOKEN": False},
    )


def _make_sample_report() -> BenchmarkReport:
    results = [
        ClipBenchmarkResult(
            clip_id="c_en_1",
            profile=BenchProfile.OFFLINE,
            language=BenchLanguage.EN,
            target_language="hi",
            audio_duration_s=5.0,
            asr_provider="whisper",
            asr_model="medium/cuda/float16",
            wer=MetricValue.measured(0.05, unit="ratio"),
            cer=MetricValue.measured(0.02, unit="ratio"),
            wer_edits=1,
            wer_ref_len=20,
            cer_edits=2,
            cer_ref_len=100,
            asr_rtf=MetricValue.measured(0.12, unit="x"),
            mt_provider="indictrans2:indictrans2-en-indic-dist-200m",
            chrf_pp=MetricValue.unavailable("local weights not installed (gated AI4Bharat HF repo)", unit="score"),
        ),
        ClipBenchmarkResult(
            clip_id="c_or_1",
            profile=BenchProfile.OFFLINE,
            language=BenchLanguage.OR,
            target_language="en",
            audio_duration_s=6.0,
            asr_provider="whisper",
            wer=MetricValue.unavailable("faster-whisper does not support Odia ('or')", unit="ratio"),
            cer=MetricValue.unavailable("faster-whisper does not support Odia ('or')", unit="ratio"),
            asr_rtf=MetricValue.unavailable("faster-whisper does not support Odia ('or')", unit="x"),
            mt_provider="indictrans2:indictrans2-indic-en-dist-200m",
            chrf_pp=MetricValue.unavailable("local weights not installed (gated AI4Bharat HF repo)", unit="score"),
        ),
        ClipBenchmarkResult(
            clip_id="c_en_1",
            profile=BenchProfile.HYBRID,
            language=BenchLanguage.EN,
            target_language="hi",
            audio_duration_s=5.0,
            asr_provider="whisper",
            asr_model="medium/cuda/float16",
            wer=MetricValue.measured(0.05, unit="ratio"),
            cer=MetricValue.measured(0.02, unit="ratio"),
            wer_edits=1,
            wer_ref_len=20,
            cer_edits=2,
            cer_ref_len=100,
            asr_rtf=MetricValue.measured(0.12, unit="x"),
            mt_provider="sarvam:mayura:v1",
            chrf_pp=MetricValue.measured(58.4, unit="score"),
            mt_latency_s=0.45,
            mt_rtf=MetricValue.measured(0.09, unit="x"),
        ),
        ClipBenchmarkResult(
            clip_id="c_or_1",
            profile=BenchProfile.HYBRID,
            language=BenchLanguage.OR,
            target_language="en",
            audio_duration_s=6.0,
            asr_provider="whisper",
            wer=MetricValue.unavailable("faster-whisper does not support Odia ('or')", unit="ratio"),
            cer=MetricValue.unavailable("faster-whisper does not support Odia ('or')", unit="ratio"),
            mt_provider="sarvam:mayura:v1",
            chrf_pp=MetricValue.measured(51.2, unit="score"),
            mt_latency_s=0.52,
            mt_rtf=MetricValue.measured(0.087, unit="x"),
        ),
    ]
    return BenchmarkReport(
        run_id="test1234abcd",
        title="Unit Test Benchmark",
        dataset_name="unit-test-ds",
        hardware=_make_hw(),
        results=results,
        aggregates=aggregate_results(results),
    )


def test_generate_benchmark_charts_creates_valid_png_and_svg(tmp_path: Path) -> None:
    report = _make_sample_report()
    out_dir = tmp_path / "charts"
    artifacts = generate_benchmark_charts(report, out_dir, formats=("png", "svg"))
    by_name = {a.name: a for a in artifacts}

    for chart_name in ("asr_wer_cer", "mt_chrf_comparison", "latency_rtf", "dashboard_summary", "mt_latency_ms"):
        assert by_name[chart_name].status == "generated"
        assert len(by_name[chart_name].paths) == 2
        png_path = Path(by_name[chart_name].paths[0])
        svg_path = Path(by_name[chart_name].paths[1])
        assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        svg_text = svg_path.read_text(encoding="utf-8")
        assert "<svg" in svg_text

    # No SDR data in sample report -> separation chart must be honestly skipped
    assert by_name["separation_sdr"].status == "skipped"
    assert by_name["separation_sdr"].paths == []

    # Verify honest N/A labeling appears in SVG output (Odia & gated IndicTrans2)
    asr_svg = Path(by_name["asr_wer_cer"].paths[1]).read_text(encoding="utf-8")
    assert "no Whisper" in asr_svg
    mt_svg = Path(by_name["mt_chrf_comparison"].paths[1]).read_text(encoding="utf-8")
    assert "gated" in mt_svg.lower()


def test_generate_benchmark_charts_skips_all_when_empty(tmp_path: Path) -> None:
    report = BenchmarkReport(
        run_id="empty000",
        dataset_name="empty",
        hardware=_make_hw(),
        results=[],
        aggregates=[],
    )
    artifacts = generate_benchmark_charts(report, tmp_path / "empty_charts", formats=("png", "svg"))
    assert all(a.status == "skipped" for a in artifacts)
    assert not any((tmp_path / "empty_charts").glob("*.png"))


def test_generate_benchmark_charts_warns_on_synthetic_separation(tmp_path: Path) -> None:
    results = [
        ClipBenchmarkResult(
            clip_id="synth_1__spectral",
            profile=BenchProfile.OFFLINE,
            language=BenchLanguage.EN,
            is_synthetic_media=True,
            separator_backend="spectral-stft",
            sdr_vocals_db=MetricValue.measured(21.5, unit="dB"),
            si_sdr_vocals_db=MetricValue.measured(22.0, unit="dB"),
            sdr_ambient_db=MetricValue.measured(17.1, unit="dB"),
        )
    ]
    report = BenchmarkReport(
        run_id="synth001",
        dataset_name="synth-probe",
        contains_synthetic_media=True,
        hardware=_make_hw(),
        results=results,
        aggregates=aggregate_results(results),
    )
    artifacts = generate_benchmark_charts(report, tmp_path / "synth", formats=("svg",))
    by_name = {a.name: a for a in artifacts}
    assert by_name["separation_sdr"].status == "generated"
    svg_text = Path(by_name["separation_sdr"].paths[0]).read_text(encoding="utf-8")
    assert "WARNING: Synthetic sine probes" in svg_text


def test_generate_benchmark_charts_redacts_secrets_in_svg(tmp_path: Path) -> None:
    secret = "sk_live_SECRET_KEY_VALUE_DO_NOT_RENDER_999"
    report = _make_sample_report()
    report.dataset_name = f"ds-{secret}"
    report.hardware.gpu_name = f"GPU api_key={secret}"
    artifacts = generate_benchmark_charts(report, tmp_path / "redacted", formats=("svg",))
    for art in artifacts:
        for p in art.paths:
            svg_text = Path(p).read_text(encoding="utf-8")
            assert secret not in svg_text


def test_cli_charts_subcommand(tmp_path: Path) -> None:
    report = _make_sample_report()
    report_path = tmp_path / "rep.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    out_dir = tmp_path / "out_charts"
    rc = bench_main(
        ["charts", "--report", str(report_path), "--out-dir", str(out_dir), "--formats", "png,svg", "--prefix", "demo"]
    )
    assert rc == 0
    assert (out_dir / "demo_dashboard_summary.png").is_file()
    assert (out_dir / "demo_mt_chrf_comparison.svg").is_file()


def test_charts_redacts_secrets_in_title_model_and_provider(tmp_path: Path) -> None:
    secret = "sk_live_TITLE_MODEL_PROVIDER_SECRET_999"
    results = [
        ClipBenchmarkResult(
            clip_id="c1",
            profile=BenchProfile.HYBRID,
            language=BenchLanguage.EN,
            target_language="hi",
            audio_duration_s=5.0,
            asr_provider="whisper",
            asr_model=f"medium-{secret}",
            wer=MetricValue.measured(0.1, "ratio"),
            cer=MetricValue.measured(0.05, "ratio"),
            wer_edits=1,
            wer_ref_len=10,
            cer_edits=1,
            cer_ref_len=20,
            asr_rtf=MetricValue.measured(0.2, "x"),
            mt_provider=f"sarvam:{secret}",
            chrf_pp=MetricValue.measured(50.0, "score"),
            mt_latency_s=0.5,
            mt_rtf=MetricValue.measured(0.1, "x"),
        )
    ]
    report = BenchmarkReport(
        run_id="redact02",
        title=f"Secret Report {secret}",
        dataset_name="ds",
        hardware=_make_hw(),
        results=results,
        aggregates=aggregate_results(results),
    )
    artifacts = generate_benchmark_charts(report, tmp_path / "redact2", formats=("svg",))
    generated = [a for a in artifacts if a.status == "generated"]
    assert generated
    for art in generated:
        for p in art.paths:
            assert secret not in Path(p).read_text(encoding="utf-8")


def test_charts_fallback_profile_partial_asr_nan_and_multi_mt_latency(tmp_path: Path) -> None:
    # 1. Offline has no ASR, hybrid has measured ASR/RTF -> must NOT skip asr_wer_cer or latency_rtf
    r_off_no_asr = ClipBenchmarkResult(
        clip_id="c1",
        profile=BenchProfile.OFFLINE,
        language=BenchLanguage.EN,
        target_language="hi",
        mt_provider="indictrans2:1b",
        chrf_pp=MetricValue.measured(61.0, "score"),
        mt_latency_s=0.8,
        mt_rtf=MetricValue.measured(0.16, "x"),
    )
    r_hyb_asr = ClipBenchmarkResult(
        clip_id="c1",
        profile=BenchProfile.HYBRID,
        language=BenchLanguage.EN,
        target_language="hi",
        wer=MetricValue.measured(0.1, "ratio"),
        wer_edits=1,
        wer_ref_len=10,
        asr_rtf=MetricValue.measured(0.2, "x"),
        mt_provider="sarvam:mayura:v1",
        chrf_pp=MetricValue.measured(58.0, "score"),
        mt_latency_s=1.2,
        mt_rtf=MetricValue.measured(0.24, "x"),
    )
    rep = BenchmarkReport(
        run_id="multi01",
        title="Multi Profile Test",
        dataset_name="ds",
        hardware=_make_hw(),
        results=[r_off_no_asr, r_hyb_asr],
        aggregates=aggregate_results([r_off_no_asr, r_hyb_asr]),
    )
    by_name = {a.name: a for a in generate_benchmark_charts(rep, tmp_path / "multi", formats=("svg",))}
    assert by_name["asr_wer_cer"].status == "generated"
    assert by_name["latency_rtf"].status == "generated"

    # Partial WER-only metric renders 10.0% instead of N/A
    asr_svg = Path(by_name["asr_wer_cer"].paths[0]).read_text(encoding="utf-8")
    assert "10.0%" in asr_svg

    # Footer must NOT claim IndicTrans2 is gated when offline MT is measured
    mt_svg = Path(by_name["mt_chrf_comparison"].paths[0]).read_text(encoding="utf-8")
    assert "shown as N/A" not in mt_svg
    assert "oracle" in mt_svg.lower()

    # mt_latency_ms includes BOTH offline and hybrid profiles and avoids "Cloud ... API" title
    lat_svg = Path(by_name["mt_latency_ms"].paths[0]).read_text(encoding="utf-8")
    assert "indictrans2:1b" in lat_svg
    assert "sarvam:mayura:v1" in lat_svg
    assert "Cloud Translation API Latency" not in lat_svg

    # Provenance card does NOT falsely say "corpus has no clean M&E stems" when stage wasn't run
    dash_svg = Path(by_name["dashboard_summary"].paths[0]).read_text(encoding="utf-8")
    assert "no clean M&amp;E stems" not in dash_svg
    assert "not run in this invocation" in dash_svg

    # 2. NaN values are cleanly excluded (no broken chart)
    r_nan = ClipBenchmarkResult(
        clip_id="nan1",
        profile=BenchProfile.OFFLINE,
        language=BenchLanguage.EN,
        target_language="hi",
        chrf_pp=MetricValue.measured(float("nan"), "score"),
    )
    rep_nan = BenchmarkReport(
        run_id="nan01",
        title="NaN Test",
        dataset_name="ds",
        hardware=_make_hw(),
        results=[r_nan],
        aggregates=aggregate_results([r_nan]),
    )
    nan_by_name = {a.name: a for a in generate_benchmark_charts(rep_nan, tmp_path / "nan", formats=("svg",))}
    assert nan_by_name["mt_chrf_comparison"].status == "skipped"
