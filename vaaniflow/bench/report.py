"""
Aggregation, offline-vs-hybrid comparison, strict JSON, and partner-ready Markdown reporting.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterable

import numpy as np

from vaaniflow.bench.schema import (
    BenchLanguage,
    BenchmarkReport,
    BenchProfile,
    ClipBenchmarkResult,
    LanguageAggregate,
    MetricSummary,
    MetricValue,
    ProfileComparison,
)


def _bootstrap_ci95(arr: np.ndarray, *, n_resamples: int = 1000, seed: int = 42) -> tuple[float | None, float | None]:
    """Return deterministic percentile bootstrap 95% CI for the mean when n >= 5."""
    if arr.size < 5:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    low, high = np.percentile(boot_means, [2.5, 97.5])
    return (round(float(low), 4), round(float(high), 4))


def _summarize(values: Iterable[float]) -> MetricSummary:
    arr = np.array(list(values), dtype=np.float64)
    if arr.size == 0:
        return MetricSummary()
    std_val = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    ci_low, ci_high = _bootstrap_ci95(arr)
    return MetricSummary(
        count=int(arr.size),
        mean=round(float(np.mean(arr)), 4),
        std=round(std_val, 4),
        ci95_low=ci_low,
        ci95_high=ci_high,
        median=round(float(np.median(arr)), 4),
        p95=round(float(np.percentile(arr, 95)), 4),
        min_val=round(float(np.min(arr)), 4),
        max_val=round(float(np.max(arr)), 4),
    )


def _measured_values(rows: list[ClipBenchmarkResult], field_name: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        mv: MetricValue = getattr(row, field_name)
        if mv.status == "measured" and mv.value is not None:
            out.append(float(mv.value))
    return out


def aggregate_results(results: list[ClipBenchmarkResult]) -> list[LanguageAggregate]:
    """Compute per-(profile, language) descriptive statistics and micro-averaged WER/CER."""
    buckets: dict[tuple[BenchProfile, BenchLanguage], list[ClipBenchmarkResult]] = defaultdict(list)
    for r in results:
        buckets[(r.profile, r.language)].append(r)

    aggregates: list[LanguageAggregate] = []
    for (profile, lang), rows in sorted(buckets.items(), key=lambda kv: (kv[0][0].value, kv[0][1].value)):
        wer_edits = sum(r.wer_edits for r in rows if r.wer_edits is not None and r.wer_ref_len is not None)
        wer_ref = sum(r.wer_ref_len for r in rows if r.wer_edits is not None and r.wer_ref_len is not None)
        cer_edits = sum(r.cer_edits for r in rows if r.cer_edits is not None and r.cer_ref_len is not None)
        cer_ref = sum(r.cer_ref_len for r in rows if r.cer_edits is not None and r.cer_ref_len is not None)

        aggregates.append(
            LanguageAggregate(
                profile=profile,
                language=lang,
                total_clips=len(rows),
                synthetic_clips=sum(1 for r in rows if r.is_synthetic_media),
                micro_wer=round(wer_edits / wer_ref, 4) if wer_ref > 0 else None,
                micro_cer=round(cer_edits / cer_ref, 4) if cer_ref > 0 else None,
                wer=_summarize(_measured_values(rows, "wer")),
                cer=_summarize(_measured_values(rows, "cer")),
                chrf_pp=_summarize(_measured_values(rows, "chrf_pp")),
                sdr_vocals_db=_summarize(_measured_values(rows, "sdr_vocals_db")),
                si_sdr_vocals_db=_summarize(_measured_values(rows, "si_sdr_vocals_db")),
                sdr_ambient_db=_summarize(_measured_values(rows, "sdr_ambient_db")),
                si_sdr_ambient_db=_summarize(_measured_values(rows, "si_sdr_ambient_db")),
                timing_drift_ms=_summarize(_measured_values(rows, "timing_drift_ms")),
                timing_drift_pct=_summarize(_measured_values(rows, "timing_drift_pct")),
                asr_rtf=_summarize(_measured_values(rows, "asr_rtf")),
                sep_rtf=_summarize(_measured_values(rows, "sep_rtf")),
                end_to_end_rtf=_summarize(_measured_values(rows, "end_to_end_rtf")),
            )
        )
    return aggregates


_COMPARED_METRICS: list[tuple[str, str, bool]] = [
    ("wer", "ratio", True),
    ("cer", "ratio", True),
    ("chrf_pp", "score", False),
    ("sdr_vocals_db", "dB", False),
    ("si_sdr_vocals_db", "dB", False),
    ("sdr_ambient_db", "dB", False),
    ("timing_drift_ms", "ms", True),
    ("asr_rtf", "x", True),
    ("sep_rtf", "x", True),
    ("end_to_end_rtf", "x", True),
]


def _pick_comparison_pair(
    profiles: list[BenchProfile],
) -> tuple[BenchProfile, BenchProfile] | None:
    """Choose a sensible (baseline, candidate) pair from available profiles."""
    unique = sorted(set(profiles), key=lambda p: p.value)
    if len(unique) < 2:
        return None
    present = set(unique)
    for base, cand in (
        (BenchProfile.OFFLINE, BenchProfile.HYBRID),
        (BenchProfile.OFFLINE, BenchProfile.CLOUD),
        (BenchProfile.HYBRID, BenchProfile.CLOUD),
    ):
        if base in present and cand in present:
            return (base, cand)
    return (unique[0], unique[1])


def compare_profiles(
    aggregates: list[LanguageAggregate],
    *,
    baseline_profile: BenchProfile | None = None,
    candidate_profile: BenchProfile | None = None,
) -> list[ProfileComparison]:
    """Compare two profiles across all languages present in aggregates."""
    if baseline_profile is None or candidate_profile is None:
        pair = _pick_comparison_pair([a.profile for a in aggregates])
        if pair is None:
            return []
        baseline_profile = baseline_profile or pair[0]
        candidate_profile = candidate_profile or pair[1]
        if baseline_profile == candidate_profile:
            return []

    by_key: dict[tuple[BenchProfile, BenchLanguage], LanguageAggregate] = {
        (a.profile, a.language): a for a in aggregates
    }
    languages = sorted({a.language for a in aggregates}, key=lambda x: x.value)
    comparisons: list[ProfileComparison] = []

    for lang in languages:
        base_agg = by_key.get((baseline_profile, lang))
        cand_agg = by_key.get((candidate_profile, lang))
        if base_agg is None or cand_agg is None:
            continue
        for metric_name, unit, lower_is_better in _COMPARED_METRICS:
            base_summary: MetricSummary = getattr(base_agg, metric_name)
            cand_summary: MetricSummary = getattr(cand_agg, metric_name)
            b_val = base_summary.mean
            c_val = cand_summary.mean
            if b_val is not None and c_val is not None:
                comparisons.append(
                    ProfileComparison(
                        language=lang,
                        metric=metric_name,
                        baseline_profile=baseline_profile.value,
                        candidate_profile=candidate_profile.value,
                        baseline_value=b_val,
                        candidate_value=c_val,
                        delta=round(c_val - b_val, 4),
                        unit=unit,
                        lower_is_better=lower_is_better,
                        status="compared",
                    )
                )
            else:
                comparisons.append(
                    ProfileComparison(
                        language=lang,
                        metric=metric_name,
                        baseline_profile=baseline_profile.value,
                        candidate_profile=candidate_profile.value,
                        baseline_value=b_val,
                        candidate_value=c_val,
                        delta=None,
                        unit=unit,
                        lower_is_better=lower_is_better,
                        status="incomplete",
                    )
                )
    return comparisons


def compare_reports(
    baseline: BenchmarkReport,
    candidate: BenchmarkReport,
    *,
    baseline_profile: BenchProfile | None = None,
    candidate_profile: BenchProfile | None = None,
) -> list[ProfileComparison]:
    """
    Compare two separate BenchmarkReport artifacts across shared languages.

    Keys aggregates by (profile, language) so multi-profile reports never silently
    overwrite one profile with another. When explicit profiles are not provided,
    compares matched profiles present in both reports (or the single profile present
    in each report when both are unambiguous).
    """
    base_by_key: dict[tuple[BenchProfile, BenchLanguage], LanguageAggregate] = {
        (a.profile, a.language): a
        for a in baseline.aggregates
        if baseline_profile is None or a.profile == baseline_profile
    }
    cand_by_key: dict[tuple[BenchProfile, BenchLanguage], LanguageAggregate] = {
        (a.profile, a.language): a
        for a in candidate.aggregates
        if candidate_profile is None or a.profile == candidate_profile
    }

    base_langs = {lang for _, lang in base_by_key}
    cand_langs = {lang for _, lang in cand_by_key}
    shared_langs = sorted(base_langs & cand_langs, key=lambda x: x.value)
    out: list[ProfileComparison] = []

    for lang in shared_langs:
        b_profs = sorted((p for p, lg in base_by_key if lg == lang), key=lambda p: p.value)
        c_profs = sorted((p for p, lg in cand_by_key if lg == lang), key=lambda p: p.value)

        pairs: list[tuple[BenchProfile, BenchProfile]] = []
        if baseline_profile is not None and candidate_profile is not None:
            pairs = [(baseline_profile, candidate_profile)]
        else:
            common = sorted(set(b_profs) & set(c_profs), key=lambda p: p.value)
            if common:
                pairs = [(p, p) for p in common]
            elif len(b_profs) == 1 and len(c_profs) == 1:
                pairs = [(b_profs[0], c_profs[0])]
            else:
                # Prefer offline -> hybrid/cloud without silently dropping unmatched profiles
                for bp in b_profs:
                    for cp in c_profs:
                        pairs.append((bp, cp))

        for bp, cp in pairs:
            b_agg = base_by_key[(bp, lang)]
            c_agg = cand_by_key[(cp, lang)]
            for metric_name, unit, lower_is_better in _COMPARED_METRICS:
                b_val = getattr(b_agg, metric_name).mean
                c_val = getattr(c_agg, metric_name).mean
                if b_val is None and c_val is None:
                    continue
                out.append(
                    ProfileComparison(
                        language=lang,
                        metric=metric_name,
                        baseline_profile=f"{baseline.run_id}:{b_agg.profile.value}",
                        candidate_profile=f"{candidate.run_id}:{c_agg.profile.value}",
                        baseline_value=b_val,
                        candidate_value=c_val,
                        delta=round(c_val - b_val, 4) if (b_val is not None and c_val is not None) else None,
                        unit=unit,
                        lower_is_better=lower_is_better,
                        status="compared" if (b_val is not None and c_val is not None) else "incomplete",
                    )
                )
    return out


def render_json(report: BenchmarkReport) -> str:
    """Serialize report to strict RFC-8259 JSON (no NaN/Infinity)."""
    return json.dumps(
        report.model_dump(mode="json"),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


def _fmt_summary(summary: MetricSummary, suffix: str = "", digits: int = 3) -> str:
    if summary.count == 0 or summary.mean is None:
        return "—"
    return f"{summary.mean:.{digits}f}{suffix} (n={summary.count})"


def _fmt_metric(mv: MetricValue, digits: int = 3) -> str:
    if mv.status == "measured" and mv.value is not None:
        return f"{mv.value:.{digits}f}"
    if mv.status == "skipped":
        return "skipped"
    if mv.status == "unavailable":
        return "unavail"
    return "error"


def _has_measured_separation(r: ClipBenchmarkResult) -> bool:
    return any(
        mv.status == "measured"
        for mv in (
            r.sep_rtf,
            r.sdr_vocals_db,
            r.si_sdr_vocals_db,
            r.sdr_ambient_db,
            r.si_sdr_ambient_db,
        )
    )


def render_markdown(report: BenchmarkReport) -> str:
    """Render an honest, reproducible, partner-shareable Markdown benchmark report."""
    lines: list[str] = []
    hw = report.hardware
    lines.append(f"# {report.title}")
    lines.append("")

    if report.contains_synthetic_media:
        lines.append(
            "> **Note on Synthetic Fixtures:** This report includes synthetic multi-stem audio probes "
            "(`is_synthetic_media=true`). Synthetic stem metrics verify separation pipeline mechanics and "
            "repeatability, **not** real human speech recognition accuracy or neural vocal separation quality "
            "(e.g., HTDemucs classifies pure synthetic sine surrogates as `other`/instrumental rather than `vocals`). "
            "Never quote synthetic probes as production WER/CER or HTDemucs SDR."
        )
        lines.append("")

    has_timing_probe = any(
        (r.tts_provider or "").startswith(("timing-clamp-probe", "timing-fit-probe")) for r in report.results
    )
    if has_timing_probe:
        lines.append(
            "> **Note on Timing Probe:** Rows tagged `timing-clamp-probe` / `timing-fit-probe` measure "
            "`vaaniflow.utils.timing` math deterministically under simulated expansion/contraction factors "
            "(including clamping boundaries), **not** real synthesized TTS audio duration."
        )
        lines.append("")

    lines.append("## Run Provenance")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("|---|---|")
    lines.append(f"| Run ID | `{report.run_id}` |")
    lines.append(f"| Schema Version | `{report.schema_version}` |")
    lines.append(f"| Timestamp (UTC) | `{report.created_at_utc}` |")
    git_label = report.git_commit or "unknown"
    if report.git_dirty is True:
        git_label += " (dirty)"
    lines.append(f"| Git Commit | `{git_label}` |")
    lines.append(f"| Dataset | `{report.dataset_name}` |")
    lines.append(f"| Platform | `{hw.platform}` |")
    lines.append(f"| Python | `{hw.python_version}` |")
    gpu_desc = hw.gpu_name or hw.gpu_backend
    if hw.vram_gb:
        gpu_desc += f" ({hw.vram_gb:.1f} GB VRAM)"
    lines.append(f"| CPU / GPU | `{hw.cpu_count} cores` / `{gpu_desc}` |")
    if (
        hw.peak_vram_allocated_gb is not None
        or hw.peak_vram_reserved_gb is not None
        or hw.nvidia_smi_used_mb is not None
    ):
        vram_parts: list[str] = []
        if hw.peak_vram_allocated_gb is not None:
            vram_parts.append(f"torch alloc={hw.peak_vram_allocated_gb:.2f} GB")
        if hw.peak_vram_reserved_gb is not None:
            vram_parts.append(f"torch reserved={hw.peak_vram_reserved_gb:.2f} GB")
        if hw.nvidia_smi_used_mb is not None:
            vram_parts.append(f"nvidia-smi used={hw.nvidia_smi_used_mb:.0f} MiB")
        lines.append(f"| Peak VRAM / GPU Mem | `{' · '.join(vram_parts)}` |")
    lines.append(f"| PyTorch | `{hw.torch_version or 'not installed'}` (CUDA={hw.torch_cuda_available}) |")
    lines.append(f"| FFmpeg | `{hw.ffmpeg_version or 'not found'}` |")
    lines.append(f"| Offline Guard | `{hw.offline_mode_enforced}` |")
    lines.append(f"| Cloud Opt-In | `{hw.cloud_opt_in}` |")
    if hw.provider_keys_present:
        key_summary = ", ".join(f"{k}={'SET' if v else 'EMPTY'}" for k, v in sorted(hw.provider_keys_present.items()))
        lines.append(f"| Provider Keys (presence only) | `{key_summary}` |")
    lines.append("")

    # Track distinct measured separation backends per (profile, lang) so we never display misleading pooled averages
    sep_backends_by_slice: dict[tuple[BenchProfile, BenchLanguage], set[str]] = defaultdict(set)
    for r in report.results:
        if r.separator_backend and _has_measured_separation(r):
            sep_backends_by_slice[(r.profile, r.language)].add(r.separator_backend)

    lines.append("## Aggregate Results by Profile & Language")
    lines.append("")
    lines.append(
        "| Profile | Lang | Clips (Synth) | WER (micro) | CER (micro) | chrF++ | SDR Vocals (dB) | "
        "SI-SDR Vocals (dB) | SDR Ambient (dB) | Timing Drift (ms) | ASR RTF | Sep RTF |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    if not report.aggregates:
        lines.append("| — | — | 0 | — | — | — | — | — | — | — | — | — |")
    for agg in report.aggregates:
        micro_wer = f"{agg.micro_wer:.4f}" if agg.micro_wer is not None else "—"
        micro_cer = f"{agg.micro_cer:.4f}" if agg.micro_cer is not None else "—"
        multi_sep = len(sep_backends_by_slice.get((agg.profile, agg.language), set())) > 1
        if multi_sep:
            sdr_v_str = "see breakdown"
            si_sdr_v_str = "see breakdown"
            sdr_a_str = "see breakdown"
            sep_rtf_str = "see breakdown"
        else:
            sdr_v_str = _fmt_summary(agg.sdr_vocals_db, digits=2)
            si_sdr_v_str = _fmt_summary(agg.si_sdr_vocals_db, digits=2)
            sdr_a_str = _fmt_summary(agg.sdr_ambient_db, digits=2)
            sep_rtf_str = _fmt_summary(agg.sep_rtf, "x", digits=3)
        lines.append(
            f"| `{agg.profile.value}` | `{agg.language.value}` | {agg.total_clips} ({agg.synthetic_clips}) | "
            f"{micro_wer} | {micro_cer} | {_fmt_summary(agg.chrf_pp, digits=2)} | "
            f"{sdr_v_str} | {si_sdr_v_str} | {sdr_a_str} | {_fmt_summary(agg.timing_drift_ms, digits=1)} | "
            f"{_fmt_summary(agg.asr_rtf, 'x', digits=3)} | {sep_rtf_str} |"
        )
    lines.append("")

    # Statistical dispersion & deterministic bootstrap 95% CI (shown when n >= 5)
    ci_rows: list[str] = []
    for agg in report.aggregates:
        for metric_label, summary, digits, suffix in (
            ("wer", agg.wer, 3, ""),
            ("cer", agg.cer, 3, ""),
            ("chrf_pp", agg.chrf_pp, 2, ""),
            ("asr_rtf", agg.asr_rtf, 3, "x"),
        ):
            if summary.ci95_low is not None and summary.ci95_high is not None and summary.mean is not None:
                std_s = f"{summary.std:.{digits}f}" if summary.std is not None else "—"
                med_s = f"{summary.median:.{digits}f}{suffix}" if summary.median is not None else "—"
                p95_s = f"{summary.p95:.{digits}f}{suffix}" if summary.p95 is not None else "—"
                ci_rows.append(
                    f"| `{agg.profile.value}` | `{agg.language.value}` | `{metric_label}` | {summary.count} | "
                    f"{summary.mean:.{digits}f}{suffix} | {std_s}{suffix} | "
                    f"[{summary.ci95_low:.{digits}f}, {summary.ci95_high:.{digits}f}]{suffix} | "
                    f"{med_s} | {p95_s} |"
                )
    if ci_rows:
        lines.append("## Dispersion & Bootstrap 95% CI (1,000 resamples, seed=42)")
        lines.append("")
        lines.append("| Profile | Lang | Metric | n | Mean | Std | 95% Bootstrap CI | Median | p95 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
        lines.extend(ci_rows)
        lines.append("")

    # Dedicated per-backend separation breakdown so distinct backends are never conflated
    sep_groups: dict[tuple[str, str], list[ClipBenchmarkResult]] = defaultdict(list)
    for r in report.results:
        if r.separator_backend and _has_measured_separation(r):
            sep_groups[(r.profile.value, r.separator_backend)].append(r)
    if sep_groups:
        lines.append("## Separation Backend Breakdown")
        lines.append("")
        if len({b for _, b in sep_groups}) > 1:
            lines.append(
                "> Distinct separation backends are never pooled in the Aggregate table above; "
                "use this table for apples-to-apples per-backend metrics."
            )
            lines.append("")
        lines.append(
            "| Profile | Backend | Clips | SDR Vocals (dB) | SI-SDR Vocals (dB) | "
            "SDR Ambient (dB) | SI-SDR Ambient (dB) | Sep RTF (mean) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for (prof, backend), rows in sorted(sep_groups.items()):
            lines.append(
                f"| `{prof}` | `{backend}` | {len(rows)} | "
                f"{_fmt_summary(_summarize(_measured_values(rows, 'sdr_vocals_db')), digits=2)} | "
                f"{_fmt_summary(_summarize(_measured_values(rows, 'si_sdr_vocals_db')), digits=2)} | "
                f"{_fmt_summary(_summarize(_measured_values(rows, 'sdr_ambient_db')), digits=2)} | "
                f"{_fmt_summary(_summarize(_measured_values(rows, 'si_sdr_ambient_db')), digits=2)} | "
                f"{_fmt_summary(_summarize(_measured_values(rows, 'sep_rtf')), 'x', digits=3)} |"
            )
        lines.append("")

    compared_only = [c for c in report.comparisons if c.status == "compared"]
    if compared_only:
        lines.append("## Profile Comparison (Measured Deltas)")
        lines.append("")
        lines.append(
            "> **Note:** `wer` / `cer` values below are per-clip macro means "
            "(see Aggregate table above for corpus micro-averaged WER/CER)."
        )
        lines.append("")
        lines.append("| Language | Metric | Baseline | Candidate | Delta | Direction |")
        lines.append("|---|---|---:|---:|---:|---|")
        for c in compared_only:
            pref = "lower is better" if c.lower_is_better else "higher is better"
            delta_str = f"{c.delta:+.4f} {c.unit}".strip() if c.delta is not None else "—"
            lines.append(
                f"| `{c.language.value}` | `{c.metric}` | "
                f"{c.baseline_value:.4f} ({c.baseline_profile}) | "
                f"{c.candidate_value:.4f} ({c.candidate_profile}) | "
                f"{delta_str} | {pref} |"
            )
        lines.append("")

    if report.results:
        lines.append("## Per-Clip Results")
        lines.append("")
        lines.append(
            "| Clip | Profile | Lang | Dur (s) | ASR | WER | CER | chrF++ | Sep Backend | "
            "SDR Voc (dB) | SDR Amb (dB) | TTS/Probe | Drift (ms) | Notes / Skip Reasons |"
        )
        lines.append("|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|")
        for r in report.results:
            dur = f"{r.audio_duration_s:.2f}" if r.audio_duration_s is not None else "—"
            asr_label = f"{r.asr_provider}:{r.asr_model}" if r.asr_provider and r.asr_model else (r.asr_provider or "—")
            sep_label = r.separator_backend or "—"
            tts_label = r.tts_provider or "—"
            reasons: list[str] = list(r.notes)
            if r.errors:
                reasons.extend(f"ERR: {e}" for e in r.errors)
            reason_str = "; ".join(reasons).replace("|", "/") if reasons else "—"
            lines.append(
                f"| `{r.clip_id}` | `{r.profile.value}` | `{r.language.value}` | {dur} | `{asr_label}` | "
                f"{_fmt_metric(r.wer)} | {_fmt_metric(r.cer)} | {_fmt_metric(r.chrf_pp, 2)} | `{sep_label}` | "
                f"{_fmt_metric(r.sdr_vocals_db, 2)} | {_fmt_metric(r.sdr_ambient_db, 2)} | `{tts_label}` | "
                f"{_fmt_metric(r.timing_drift_ms, 1)} | {reason_str} |"
            )
        lines.append("")

    if report.reproduce_command:
        lines.append("## Reproducibility")
        lines.append("")
        lines.append("```bash")
        lines.append(report.reproduce_command)
        lines.append("```")
        lines.append("")

    if report.methodology_notes:
        lines.append("## Methodology")
        lines.append("")
        for note in report.methodology_notes:
            lines.append(f"- {note}")
        lines.append("")

    if report.limitations:
        lines.append("## Honest Limitations & Unverified Items")
        lines.append("")
        for lim in report.limitations:
            lines.append(f"- {lim}")
        lines.append("")

    return "\n".join(lines)
