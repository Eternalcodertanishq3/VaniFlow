"""
Publication-grade PNG/SVG chart generator for `vaaniflow-bench` JSON reports.

Integrity guarantees:
- Plots ONLY genuinely measured metrics (`status == "measured"`) directly from
  a `BenchmarkReport`.
- Skipped or unavailable slices (e.g., Odia ASR on faster-whisper, gated offline
  IndicTrans2 weights pending HF_TOKEN) are explicitly drawn as hatched `N/A`
  slots with the reason — never as `0.0` bars.
- Synthetic stem probes trigger a prominent warning banner on separation charts.
- Secrets / API key values are never rendered; provenance displays boolean key
  presence only and passes text through `redact_sensitive_text`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, TypeGuard

from vaaniflow.bench.schema import (
    BenchLanguage,
    BenchmarkReport,
    BenchProfile,
    ClipBenchmarkResult,
    LanguageAggregate,
)
from vaaniflow.utils.logging import redact_sensitive_text

# Editorial colorblind-safe palette
_COLOR_WER = "#2B4C7E"  # Deep slate blue
_COLOR_CER = "#C27803"  # Warm amber
_COLOR_OFFLINE = "#2B4C7E"  # Offline slate blue
_COLOR_HYBRID = "#0F766E"  # Hybrid teal
_COLOR_CLOUD = "#7C3AED"  # Cloud violet
_COLOR_UNAVAIL_FACE = "#E2E8F0"
_COLOR_UNAVAIL_EDGE = "#64748B"
_COLOR_GRID = "#E2E8F0"
_COLOR_TEXT = "#0F172A"
_COLOR_MUTED = "#475569"
_COLOR_WARN_BG = "#FEF3C7"
_COLOR_WARN_EDGE = "#D97706"

_LANG_LABELS: dict[BenchLanguage, str] = {
    BenchLanguage.EN: "English\n(en)",
    BenchLanguage.HI: "Hindi\n(hi)",
    BenchLanguage.TA: "Tamil\n(ta)",
    BenchLanguage.BN: "Bengali\n(bn)",
    BenchLanguage.OR: "Odia\n(or)",
    BenchLanguage.HINGLISH: "Hinglish\n(hi-en)",
}

_LANG_ORDER: list[BenchLanguage] = [
    BenchLanguage.EN,
    BenchLanguage.HI,
    BenchLanguage.TA,
    BenchLanguage.BN,
    BenchLanguage.OR,
    BenchLanguage.HINGLISH,
]

_PROFILE_ORDER: list[BenchProfile] = [
    BenchProfile.OFFLINE,
    BenchProfile.HYBRID,
    BenchProfile.CLOUD,
]

_PROFILE_COLORS: dict[BenchProfile, str] = {
    BenchProfile.OFFLINE: _COLOR_OFFLINE,
    BenchProfile.HYBRID: _COLOR_HYBRID,
    BenchProfile.CLOUD: _COLOR_CLOUD,
}


@dataclass(frozen=True)
class ChartArtifact:
    """Metadata describing one generated (or honestly skipped) chart."""

    name: str
    status: str  # "generated" | "skipped"
    paths: list[str]
    reason: str | None = None


def _import_matplotlib():
    """Import matplotlib lazily with headless Agg backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": _COLOR_TEXT,
            "ytick.color": _COLOR_TEXT,
            "text.color": _COLOR_TEXT,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
        }
    )
    return plt, Patch


def _style_axes(ax, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=_COLOR_GRID, linewidth=0.8, linestyle="-")


def _sorted_languages(report: BenchmarkReport) -> list[BenchLanguage]:
    present = {r.language for r in report.results} | {a.language for a in report.aggregates}
    return [lang for lang in _LANG_ORDER if lang in present]


def _sorted_profiles(report: BenchmarkReport) -> list[BenchProfile]:
    present = {r.profile for r in report.results} | {a.profile for a in report.aggregates}
    return [p for p in _PROFILE_ORDER if p in present]


def _agg_lookup(report: BenchmarkReport) -> dict[tuple[BenchProfile, BenchLanguage], LanguageAggregate]:
    return {(a.profile, a.language): a for a in report.aggregates}


def _save_figure(fig, out_dir: Path, stem: str, formats: Sequence[str], *, plt_mod) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for fmt in formats:
        ext = fmt.lstrip(".").lower()
        dest = out_dir / f"{stem}.{ext}"
        fig.savefig(dest, format=ext, dpi=200, bbox_inches="tight", facecolor="white")
        saved.append(str(dest))
    plt_mod.close(fig)
    return saved


def _target_dir_label(report: BenchmarkReport, lang: BenchLanguage) -> str:
    targets = sorted({r.target_language for r in report.results if r.language == lang and r.target_language})
    tgt = targets[0] if targets else "?"
    return f"{lang.value} -> {tgt}"


def _is_finite_num(value: float | int | None) -> TypeGuard[float]:
    return value is not None and math.isfinite(float(value))


def _safe_text(text: str) -> str:
    return redact_sensitive_text(text)


def _select_asr_profile(report: BenchmarkReport) -> BenchProfile:
    """Pick the best profile for ASR panels (prefer OFFLINE if it actually has measured ASR)."""
    aggs = _agg_lookup(report)
    profiles = _sorted_profiles(report)
    candidates = [BenchProfile.OFFLINE] + [p for p in profiles if p != BenchProfile.OFFLINE]
    for prof in candidates:
        if prof not in profiles:
            continue
        has_agg = any(
            (a := aggs.get((prof, lg))) is not None and (_is_finite_num(a.micro_wer) or _is_finite_num(a.micro_cer))
            for lg in _sorted_languages(report)
        )
        has_rtf = any(
            r.profile == prof and r.asr_rtf.status == "measured" and _is_finite_num(r.asr_rtf.value)
            for r in report.results
        )
        if has_agg or has_rtf:
            return prof
    return profiles[0] if profiles else BenchProfile.OFFLINE


def _select_mt_rtf_profile(report: BenchmarkReport) -> BenchProfile:
    """Pick the best profile for MT RTF bars (prefer HYBRID if it has measured MT RTF)."""
    profiles = _sorted_profiles(report)
    candidates = [BenchProfile.HYBRID] + [p for p in profiles if p != BenchProfile.HYBRID]
    for prof in candidates:
        if prof not in profiles:
            continue
        if any(
            r.profile == prof and r.mt_rtf.status == "measured" and _is_finite_num(r.mt_rtf.value)
            for r in report.results
        ):
            return prof
    return profiles[0] if profiles else BenchProfile.HYBRID


def _asr_model_subtitle(report: BenchmarkReport) -> str:
    models = sorted({_safe_text(r.asr_model) for r in report.results if r.asr_model})
    if models:
        return _safe_text(f"Model: {', '.join(models)} | Micro-averaged corpus rates (lower is better)")
    return "Micro-averaged corpus rates (lower is better)"


def _mt_provider_summary(report: BenchmarkReport, profile: BenchProfile) -> str:
    rows = [r for r in report.results if r.profile == profile]
    provs = sorted({_safe_text(r.mt_provider) for r in rows if r.mt_provider})
    has_measured = any(r.chrf_pp.status == "measured" and _is_finite_num(r.chrf_pp.value) for r in rows)
    if has_measured and provs:
        return _safe_text(f"{profile.value}: {', '.join(provs)}")
    if provs:
        return _safe_text(f"{profile.value}: {', '.join(provs)} (unavailable)")
    return f"{profile.value}: unavailable"


def _na_label_for_asr(report: BenchmarkReport, lang: BenchLanguage, profile: BenchProfile) -> str:
    rows = [r for r in report.results if r.language == lang and r.profile == profile]
    if any(r.wer.reason and "Odia" in r.wer.reason for r in rows):
        return "N/A\n(no Whisper 'or')"
    return "N/A"


def _na_label_for_mt(report: BenchmarkReport, profile: BenchProfile) -> str:
    rows = [r for r in report.results if r.profile == profile]
    if any(r.chrf_pp.reason and "gated" in r.chrf_pp.reason.lower() for r in rows):
        return "N/A\n(gated)"
    return "N/A"


def _plot_asr_panel(ax, report: BenchmarkReport, *, profile: BenchProfile, Patch) -> bool:
    """Plot micro-averaged WER (%) and CER (%) per language onto `ax`. Returns True if any measured."""
    langs = _sorted_languages(report)
    aggs = _agg_lookup(report)
    has_any = any(
        (agg := aggs.get((profile, lg))) is not None
        and (_is_finite_num(agg.micro_wer) or _is_finite_num(agg.micro_cer))
        for lg in langs
    )
    if not langs or not has_any:
        return False

    x_positions = list(range(len(langs)))
    width = 0.34
    max_pct = 0.0
    for lg in langs:
        agg = aggs.get((profile, lg))
        wer_pct = agg.micro_wer * 100.0 if (agg is not None and _is_finite_num(agg.micro_wer)) else None
        cer_pct = agg.micro_cer * 100.0 if (agg is not None and _is_finite_num(agg.micro_cer)) else None
        if wer_pct is not None:
            max_pct = max(max_pct, wer_pct)
        if cer_pct is not None:
            max_pct = max(max_pct, cer_pct)

    placeholder_h = max(8.0, max_pct * 0.14) if max_pct > 0 else 10.0
    y_top = max(25.0, max_pct * 1.25)

    for idx, lg in enumerate(langs):
        agg = aggs.get((profile, lg))
        wer_pct = agg.micro_wer * 100.0 if (agg is not None and _is_finite_num(agg.micro_wer)) else None
        cer_pct = agg.micro_cer * 100.0 if (agg is not None and _is_finite_num(agg.micro_cer)) else None

        if wer_pct is not None or cer_pct is not None:
            if wer_pct is not None and cer_pct is not None:
                b1 = ax.bar(idx - width / 2, wer_pct, width, color=_COLOR_WER, edgecolor="white", linewidth=0.6)
                b2 = ax.bar(idx + width / 2, cer_pct, width, color=_COLOR_CER, edgecolor="white", linewidth=0.6)
                ax.text(
                    b1[0].get_x() + b1[0].get_width() / 2,
                    wer_pct + y_top * 0.02,
                    f"{wer_pct:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color=_COLOR_WER,
                )
                ax.text(
                    b2[0].get_x() + b2[0].get_width() / 2,
                    cer_pct + y_top * 0.02,
                    f"{cer_pct:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color=_COLOR_CER,
                )
            else:
                val = wer_pct if wer_pct is not None else cer_pct
                color = _COLOR_WER if wer_pct is not None else _COLOR_CER
                assert val is not None
                b = ax.bar(idx, val, width, color=color, edgecolor="white", linewidth=0.6)
                ax.text(
                    b[0].get_x() + b[0].get_width() / 2,
                    val + y_top * 0.02,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color=color,
                )
        else:
            ax.bar(
                idx,
                placeholder_h,
                width * 1.75,
                facecolor=_COLOR_UNAVAIL_FACE,
                edgecolor=_COLOR_UNAVAIL_EDGE,
                hatch="///",
                linewidth=0.9,
                linestyle="--",
            )
            ax.text(
                idx,
                placeholder_h + y_top * 0.025,
                _na_label_for_asr(report, lg, profile),
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=_COLOR_MUTED,
            )

    tick_labels = []
    for lg in langs:
        agg = aggs.get((profile, lg))
        n_meas = agg.wer.count if agg is not None else 0
        n_tot = agg.total_clips if agg is not None else 0
        n_tag = f"n={n_meas}" if n_meas > 0 else f"n=0/{n_tot}"
        tick_labels.append(f"{_LANG_LABELS[lg]}\n{n_tag}")

    ax.set_xticks(x_positions)
    ax.set_xticklabels(tick_labels, fontsize=8.8)
    ax.set_ylabel("Error Rate (%) — Lower is Better")
    ax.set_ylim(0, y_top)
    _style_axes(ax, grid_axis="y")

    legend_handles = [
        Patch(facecolor=_COLOR_WER, label="WER (micro %)"),
        Patch(facecolor=_COLOR_CER, label="CER (micro %)"),
        Patch(
            facecolor=_COLOR_UNAVAIL_FACE,
            edgecolor=_COLOR_UNAVAIL_EDGE,
            hatch="///",
            linestyle="--",
            label="Unavailable / skipped",
        ),
    ]
    ax.legend(
        handles=legend_handles, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5
    )
    return True


def _plot_mt_panel(ax, report: BenchmarkReport, *, Patch) -> bool:
    """Plot chrF++ (0-100) across profiles per language direction onto `ax`."""
    langs = _sorted_languages(report)
    profiles = _sorted_profiles(report)
    aggs = _agg_lookup(report)
    has_any = any(
        (agg := aggs.get((p, lg))) is not None and agg.chrf_pp.count > 0 and _is_finite_num(agg.chrf_pp.mean)
        for p in profiles
        for lg in langs
    )
    if not langs or not profiles or not has_any:
        return False

    x_positions = list(range(len(langs)))
    n_prof = len(profiles)
    total_w = 0.72
    bar_w = total_w / max(1, n_prof)
    y_top = 105.0
    placeholder_h = 12.0

    for p_idx, prof in enumerate(profiles):
        offset = -total_w / 2 + bar_w * (p_idx + 0.5)
        color = _PROFILE_COLORS.get(prof, _COLOR_OFFLINE)
        for l_idx, lg in enumerate(langs):
            agg = aggs.get((prof, lg))
            val = (
                agg.chrf_pp.mean
                if (agg is not None and agg.chrf_pp.count > 0 and _is_finite_num(agg.chrf_pp.mean))
                else None
            )
            xpos = l_idx + offset
            if val is not None:
                yerr = None
                label_y = val + 1.8
                if (
                    agg is not None
                    and _is_finite_num(agg.chrf_pp.ci95_low)
                    and _is_finite_num(agg.chrf_pp.ci95_high)
                    and agg.chrf_pp.count >= 5
                ):
                    lo_err = max(0.0, val - float(agg.chrf_pp.ci95_low))
                    hi_err = max(0.0, float(agg.chrf_pp.ci95_high) - val)
                    yerr = [[lo_err], [hi_err]]
                    label_y = min(y_top - 4.0, float(agg.chrf_pp.ci95_high) + 1.8)
                ax.bar(
                    xpos,
                    val,
                    bar_w * 0.92,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    yerr=yerr,
                    capsize=3.0 if yerr is not None else 0.0,
                    error_kw={"ecolor": "#1E293B", "elinewidth": 1.0, "capthick": 1.0},
                )
                ax.text(
                    xpos,
                    label_y,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color=color,
                )
            else:
                ax.bar(
                    xpos,
                    placeholder_h,
                    bar_w * 0.92,
                    facecolor=_COLOR_UNAVAIL_FACE,
                    edgecolor=_COLOR_UNAVAIL_EDGE,
                    hatch="///",
                    linewidth=0.8,
                    linestyle="--",
                )
                ax.text(
                    xpos,
                    placeholder_h + 1.8,
                    _na_label_for_mt(report, prof),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color=_COLOR_MUTED,
                )

    tick_labels = []
    for lg in langs:
        counts = [aggs[(p, lg)].chrf_pp.count for p in profiles if (p, lg) in aggs and aggs[(p, lg)].chrf_pp.count > 0]
        n_txt = f"n={max(counts)}" if counts else "n=0"
        tick_labels.append(f"{_target_dir_label(report, lg)}\n({n_txt})")

    ax.set_xticks(x_positions)
    ax.set_xticklabels(tick_labels, fontsize=8.8)
    ax.set_ylabel("chrF++ (0–100) — Higher is Better")
    ax.set_ylim(0, y_top)
    _style_axes(ax, grid_axis="y")

    legend_handles = [
        Patch(facecolor=_PROFILE_COLORS.get(p, _COLOR_OFFLINE), label=_mt_provider_summary(report, p)) for p in profiles
    ]
    if any((aggs.get((p, lg)) is None or aggs[(p, lg)].chrf_pp.count == 0) for p in profiles for lg in langs):
        legend_handles.append(
            Patch(
                facecolor=_COLOR_UNAVAIL_FACE,
                edgecolor=_COLOR_UNAVAIL_EDGE,
                hatch="///",
                linestyle="--",
                label="Not measured (gated/unavailable)",
            )
        )
    ax.legend(
        handles=legend_handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0
    )
    return True


def _plot_rtf_panel(ax, report: BenchmarkReport, *, Patch) -> bool:
    """Plot measured mean ASR RTF and MT RTF per language with 1.0x real-time line."""
    langs = _sorted_languages(report)
    if not langs:
        return False

    asr_rtf_by_lang: dict[BenchLanguage, list[float]] = defaultdict(list)
    mt_rtf_by_lang: dict[BenchLanguage, list[float]] = defaultdict(list)
    asr_profile = _select_asr_profile(report)
    mt_profile = _select_mt_rtf_profile(report)

    for r in report.results:
        if r.profile == asr_profile and r.asr_rtf.status == "measured" and _is_finite_num(r.asr_rtf.value):
            asr_rtf_by_lang[r.language].append(float(r.asr_rtf.value))
        if r.profile == mt_profile and r.mt_rtf.status == "measured" and _is_finite_num(r.mt_rtf.value):
            mt_rtf_by_lang[r.language].append(float(r.mt_rtf.value))

    if not asr_rtf_by_lang and not mt_rtf_by_lang:
        return False

    series_meta: list[tuple[str, str, dict[BenchLanguage, list[float]]]] = []
    if asr_rtf_by_lang:
        series_meta.append((f"ASR RTF ({asr_profile.value})", _COLOR_WER, asr_rtf_by_lang))
    if mt_rtf_by_lang:
        series_meta.append((f"MT RTF ({mt_profile.value})", _COLOR_HYBRID, mt_rtf_by_lang))

    n_s = len(series_meta)
    total_w = 0.72
    bar_w = total_w / max(1, n_s)
    max_val = 0.0
    for _lbl, _col, data in series_meta:
        for vals in data.values():
            max_val = max(max_val, sum(vals) / len(vals))

    y_top = max(1.15, max_val * 1.3)
    for s_idx, (_lbl, color, data) in enumerate(series_meta):
        offset = -total_w / 2 + bar_w * (s_idx + 0.5)
        for l_idx, lg in enumerate(langs):
            lang_vals = data.get(lg)
            xpos = l_idx + offset
            if lang_vals:
                mean_v = sum(lang_vals) / len(lang_vals)
                ax.bar(xpos, mean_v, bar_w * 0.9, color=color, edgecolor="white", linewidth=0.6)
                ax.text(
                    xpos,
                    mean_v + y_top * 0.02,
                    f"{mean_v:.2f}x" if mean_v >= 1.0 else f"{mean_v:.3f}x",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold",
                    color=color,
                )
            elif "ASR" in _lbl:
                ph = y_top * 0.06
                ax.bar(
                    xpos,
                    ph,
                    bar_w * 0.9,
                    facecolor=_COLOR_UNAVAIL_FACE,
                    edgecolor=_COLOR_UNAVAIL_EDGE,
                    hatch="///",
                    linewidth=0.7,
                    linestyle="--",
                )
                ax.text(xpos, ph + y_top * 0.015, "N/A", ha="center", va="bottom", fontsize=7.0, color=_COLOR_MUTED)

    ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.text(
        len(langs) - 0.52, 1.0 + y_top * 0.015, "1.0x real-time", color="#DC2626", fontsize=7.8, ha="right", va="bottom"
    )

    ax.set_xticks(list(range(len(langs))))
    ax.set_xticklabels([_LANG_LABELS[lg] for lg in langs], fontsize=8.8)
    ax.set_ylabel("RTF (proc_s / audio_s) — Lower is Faster")
    ax.set_ylim(0, y_top)
    _style_axes(ax, grid_axis="y")

    handles = [Patch(facecolor=c, label=lbl) for lbl, c, _ in series_meta]
    ax.legend(handles=handles, loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2)
    return True


def _plot_mt_latency_panel(ax, report: BenchmarkReport, *, Patch) -> tuple[bool, list[BenchProfile]]:
    """Plot measured mean MT latency (ms/utterance) per language direction for all measured profiles."""
    langs = _sorted_languages(report)
    mt_profiles = [
        p
        for p in _sorted_profiles(report)
        if any(r.profile == p and _is_finite_num(r.mt_latency_s) for r in report.results)
    ]
    if not langs or not mt_profiles:
        return False, []

    active_langs = [
        lg
        for lg in langs
        if any(r.profile in mt_profiles and r.language == lg and _is_finite_num(r.mt_latency_s) for r in report.results)
    ]
    if not active_langs:
        return False, []

    n_prof = len(mt_profiles)
    total_w = 0.68 if n_prof > 1 else 0.52
    bar_w = total_w / max(1, n_prof)
    max_ms = 0.0
    series: dict[tuple[BenchProfile, BenchLanguage], tuple[float, int]] = {}
    for prof in mt_profiles:
        for lg in active_langs:
            lats = [
                float(r.mt_latency_s) * 1000.0
                for r in report.results
                if r.profile == prof and r.language == lg and _is_finite_num(r.mt_latency_s)
            ]
            if lats:
                mean_ms = sum(lats) / len(lats)
                series[(prof, lg)] = (mean_ms, len(lats))
                max_ms = max(max_ms, mean_ms)

    if not series:
        return False, []

    y_top = max(50.0, max_ms * 1.28)
    for p_idx, prof in enumerate(mt_profiles):
        color = _PROFILE_COLORS.get(prof, _COLOR_HYBRID)
        offset = -total_w / 2 + bar_w * (p_idx + 0.5)
        for l_idx, lg in enumerate(active_langs):
            item = series.get((prof, lg))
            if item is None:
                continue
            val, _n = item
            xpos = l_idx + offset
            ax.bar(xpos, val, bar_w * 0.92, color=color, edgecolor="white", linewidth=0.6)
            ax.text(
                xpos,
                val + y_top * 0.02,
                f"{val:.0f} ms",
                ha="center",
                va="bottom",
                fontsize=7.8 if n_prof > 1 else 8.3,
                fontweight="bold",
                color=color,
            )

    tick_labels = []
    for lg in active_langs:
        counts = [series[(p, lg)][1] for p in mt_profiles if (p, lg) in series]
        n_txt = f"n={max(counts)}" if counts else "n=0"
        tick_labels.append(f"{_target_dir_label(report, lg)}\n({n_txt})")

    ax.set_xticks(list(range(len(active_langs))))
    ax.set_xticklabels(tick_labels, fontsize=8.8)
    ax.set_ylabel("Mean Latency (ms / clip)")
    ax.set_ylim(0, y_top)
    _style_axes(ax, grid_axis="y")
    ax.legend(
        handles=[
            Patch(facecolor=_PROFILE_COLORS.get(p, _COLOR_HYBRID), label=_mt_provider_summary(report, p))
            for p in mt_profiles
        ],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.0,
    )
    return True, mt_profiles


def _plot_separation_panel(ax, report: BenchmarkReport, *, Patch) -> bool:
    """Plot per-backend SDR and SI-SDR (dB) only when actually measured."""
    groups: dict[str, list[ClipBenchmarkResult]] = defaultdict(list)
    for r in report.results:
        if r.separator_backend and (r.sdr_vocals_db.status == "measured" or r.sdr_ambient_db.status == "measured"):
            groups[r.separator_backend].append(r)
    if not groups:
        return False

    backends = sorted(groups.keys())
    x_pos = list(range(len(backends)))
    w = 0.25
    metrics = [
        ("sdr_vocals_db", "SDR Vocals (dB)", _COLOR_WER),
        ("si_sdr_vocals_db", "SI-SDR Vocals (dB)", "#4F83CC"),
        ("sdr_ambient_db", "SDR Ambient (dB)", _COLOR_HYBRID),
    ]
    all_vals: list[float] = []
    for m_idx, (field, _lbl, color) in enumerate(metrics):
        offset = -w + m_idx * w
        for b_idx, bk in enumerate(backends):
            vals = [
                float(getattr(r, field).value)
                for r in groups[bk]
                if getattr(r, field).status == "measured" and _is_finite_num(getattr(r, field).value)
            ]
            if vals:
                mean_v = sum(vals) / len(vals)
                all_vals.append(mean_v)
                ax.bar(b_idx + offset, mean_v, w * 0.92, color=color, edgecolor="white", linewidth=0.5)
                va = "bottom" if mean_v >= 0 else "top"
                pad = 0.6 if mean_v >= 0 else -0.6
                ax.text(
                    b_idx + offset,
                    mean_v + pad,
                    f"{mean_v:.1f}",
                    ha="center",
                    va=va,
                    fontsize=7.8,
                    fontweight="bold",
                    color=color,
                )

    ax.axhline(0.0, color="#64748B", linewidth=0.9)
    lo = min(all_vals + [0.0]) - 5.0
    hi = max(all_vals + [0.0]) + 6.0
    ax.set_ylim(lo, hi)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{b}\n(n={len(groups[b])})" for b in backends], fontsize=8.5)
    ax.set_ylabel("Separation Quality (dB) — Higher is Better")
    _style_axes(ax, grid_axis="y")
    ax.legend(
        handles=[Patch(facecolor=c, label=lbl) for _, lbl, c in metrics],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.0,
    )
    return True


def _draw_provenance_card(ax, report: BenchmarkReport) -> None:
    ax.axis("off")
    hw = report.hardware
    gpu_desc = hw.gpu_name or hw.gpu_backend
    if hw.vram_gb:
        gpu_desc += f" ({hw.vram_gb:.1f} GB)"
    if hw.nvidia_smi_used_mb is not None:
        gpu_desc += f" | used {hw.nvidia_smi_used_mb:.0f} MiB"
    elif hw.peak_vram_allocated_gb is not None:
        gpu_desc += f" | peak {hw.peak_vram_allocated_gb:.2f} GB"

    keys_set = sorted(k for k, v in hw.provider_keys_present.items() if v)
    keys_empty = sorted(k for k, v in hw.provider_keys_present.items() if not v)
    real_clips = len({r.clip_id for r in report.results if not r.is_synthetic_media})
    synth_clips = len({r.clip_id for r in report.results if r.is_synthetic_media})

    # Collect distinct honest skip/unavailable/error reasons directly from report rows
    skipped_items: list[str] = []
    if any(r.language == BenchLanguage.OR and r.wer.status == "unavailable" for r in report.results):
        skipped_items.append("Odia (or) ASR: Whisper unsupported (needs IndicConformer)")
    if any(
        r.profile == BenchProfile.OFFLINE
        and r.chrf_pp.status == "unavailable"
        and r.chrf_pp.reason
        and "gated" in r.chrf_pp.reason.lower()
        for r in report.results
    ):
        skipped_items.append("Offline MT: IndicTrans2 weights gated (pending HF_TOKEN)")
    if not any(r.sdr_vocals_db.status == "measured" for r in report.results):
        if any(
            r.sdr_vocals_db.status == "skipped" and r.sdr_vocals_db.reason and "clean_vocals" in r.sdr_vocals_db.reason
            for r in report.results
        ):
            skipped_items.append("Real-stem SDR: corpus has no clean M&E stems")
        else:
            skipped_items.append("Real-stem SDR: separation stage not run in this invocation")
    if not any(r.tts_provider and not r.tts_provider.startswith("timing-") for r in report.results):
        skipped_items.append("Real TTS drift: not executed in this run")
    err_count = sum(len(r.errors) for r in report.results)
    if err_count:
        skipped_items.append(f"Errors recorded: {err_count} row error(s) — see JSON/MD report")

    keys_empty_str = ", ".join(keys_empty) if keys_empty else "none"
    if len(keys_empty_str) > 48:
        half = len(keys_empty) // 2
        keys_empty_block = f"Keys EMPTY: {', '.join(keys_empty[:half])},\n            {', '.join(keys_empty[half:])}"
    else:
        keys_empty_block = f"Keys EMPTY: {keys_empty_str}"

    lines = [
        f"Run ID: {report.run_id}  |  Dataset: {report.dataset_name}",
        f"Clips: {real_clips} real human speech, {synth_clips} synthetic",
        f"GPU: {gpu_desc}",
        f"PyTorch: {hw.torch_version or 'none'} (CUDA={hw.torch_cuda_available})  |  CPU: {hw.cpu_count} cores",
        f"Keys SET (boolean only): {', '.join(keys_set) if keys_set else 'none'}",
        keys_empty_block,
        "",
        "Honestly Skipped / Unavailable:",
    ]
    for item in skipped_items:
        lines.append(f"  - {item}")
    if not skipped_items:
        lines.append("  - None")

    body = redact_sensitive_text("\n".join(lines))
    ax.text(
        0.03,
        0.93,
        "Run Provenance & Honesty Ledger",
        fontsize=11.5,
        fontweight="bold",
        color=_COLOR_TEXT,
        va="top",
        transform=ax.transAxes,
    )
    ax.text(
        0.03,
        0.80,
        body,
        fontsize=8.2,
        color=_COLOR_MUTED,
        va="top",
        linespacing=1.55,
        transform=ax.transAxes,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.9},
    )


def generate_benchmark_charts(
    report: BenchmarkReport,
    out_dir: Path,
    *,
    formats: Iterable[str] = ("png", "svg"),
    prefix: str = "",
) -> list[ChartArtifact]:
    """
    Generate honest PNG/SVG charts strictly from genuinely measured metrics in `report`.

    Returns a list of `ChartArtifact` records describing generated and skipped charts.
    """
    plt, Patch = _import_matplotlib()
    fmt_list = [f.strip().lstrip(".").lower() for f in formats if f.strip()] or ["png", "svg"]
    pfx = f"{prefix}_" if prefix else ""
    artifacts: list[ChartArtifact] = []

    asr_profile = _select_asr_profile(report)

    # 1. ASR WER & CER chart
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    if _plot_asr_panel(ax, report, profile=asr_profile, Patch=Patch):
        fig.suptitle(
            _safe_text("Speech Recognition Accuracy (WER / CER) — Real Speech")
            if not report.contains_synthetic_media
            else _safe_text("Speech Recognition Accuracy (WER / CER)"),
            fontsize=13.0,
            fontweight="bold",
            y=0.965,
        )
        fig.text(0.5, 0.905, _asr_model_subtitle(report), ha="center", fontsize=9.2, color=_COLOR_MUTED)
        fig.text(
            0.5,
            0.015,
            _safe_text(f"Source: {report.dataset_name} | Run {report.run_id} | Zero fabricated scores"),
            ha="center",
            fontsize=8.0,
            color=_COLOR_MUTED,
        )
        fig.subplots_adjust(top=0.84, bottom=0.16)
        paths = _save_figure(fig, out_dir, f"{pfx}asr_wer_cer", fmt_list, plt_mod=plt)
        artifacts.append(ChartArtifact(name="asr_wer_cer", status="generated", paths=paths))
    else:
        plt.close(fig)
        artifacts.append(
            ChartArtifact(name="asr_wer_cer", status="skipped", paths=[], reason="no measured WER/CER values")
        )

    # 2. MT chrF++ Offline vs Hybrid chart
    has_gated_offline_mt = any(
        r.profile == BenchProfile.OFFLINE
        and r.chrf_pp.status == "unavailable"
        and r.chrf_pp.reason
        and "gated" in r.chrf_pp.reason.lower()
        for r in report.results
    )
    mt_footer = f"Source: {report.dataset_name} | Run {report.run_id} | Zero fabricated scores"
    if has_gated_offline_mt:
        mt_footer += " | Gated offline IndicTrans2 shown as N/A"

    has_mt_ci = any(
        a.chrf_pp.count >= 5 and _is_finite_num(a.chrf_pp.ci95_low) and _is_finite_num(a.chrf_pp.ci95_high)
        for a in report.aggregates
    )
    mt_subtitle = "Oracle reference-transcript input | Parallel human refs (0–100, higher is better)"
    if has_mt_ci:
        mt_subtitle += " | Error bars: 95% bootstrap CI"

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    if _plot_mt_panel(ax, report, Patch=Patch):
        fig.suptitle("Translation Quality (chrF++): Offline vs. Hybrid", fontsize=13.0, fontweight="bold", y=0.965)
        fig.text(
            0.5,
            0.905,
            mt_subtitle,
            ha="center",
            fontsize=9.2,
            color=_COLOR_MUTED,
        )
        fig.text(0.5, 0.015, _safe_text(mt_footer), ha="center", fontsize=8.0, color=_COLOR_MUTED)
        fig.subplots_adjust(top=0.84, bottom=0.16)
        paths = _save_figure(fig, out_dir, f"{pfx}mt_chrf_comparison", fmt_list, plt_mod=plt)
        artifacts.append(ChartArtifact(name="mt_chrf_comparison", status="generated", paths=paths))
    else:
        plt.close(fig)
        artifacts.append(
            ChartArtifact(name="mt_chrf_comparison", status="skipped", paths=[], reason="no measured chrF++ values")
        )

    # 3. RTF & Throughput chart
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    if _plot_rtf_panel(ax, report, Patch=Patch):
        fig.suptitle("Processing Real-Time Factor (RTF) by Language", fontsize=13.0, fontweight="bold", y=0.965)
        hw = report.hardware
        gpu_txt = hw.gpu_name or hw.gpu_backend
        fig.text(
            0.5,
            0.905,
            _safe_text(f"Hardware: {gpu_txt} | RTF < 1.0x is faster than real time"),
            ha="center",
            fontsize=9.2,
            color=_COLOR_MUTED,
        )
        fig.text(
            0.5,
            0.015,
            _safe_text(f"Source: {report.dataset_name} | Run {report.run_id} | Zero fabricated scores"),
            ha="center",
            fontsize=8.0,
            color=_COLOR_MUTED,
        )
        fig.subplots_adjust(top=0.84, bottom=0.16)
        paths = _save_figure(fig, out_dir, f"{pfx}latency_rtf", fmt_list, plt_mod=plt)
        artifacts.append(ChartArtifact(name="latency_rtf", status="generated", paths=paths))
    else:
        plt.close(fig)
        artifacts.append(ChartArtifact(name="latency_rtf", status="skipped", paths=[], reason="no measured RTF values"))

    # 4. Source Separation chart (ONLY if measured, with loud warning if synthetic)
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    if _plot_separation_panel(ax, report, Patch=Patch):
        ax.set_title("Source Separation Quality (SDR / SI-SDR)", pad=18)
        if report.contains_synthetic_media:
            fig.text(
                0.5,
                0.905,
                "WARNING: Synthetic sine probes — NOT real speech/music SDR (HTDemucs rejects sine surrogates)",
                ha="center",
                fontsize=8.8,
                fontweight="bold",
                color="#92400E",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": _COLOR_WARN_BG, "edgecolor": _COLOR_WARN_EDGE},
            )
        paths = _save_figure(fig, out_dir, f"{pfx}separation_sdr", fmt_list, plt_mod=plt)
        artifacts.append(ChartArtifact(name="separation_sdr", status="generated", paths=paths))
    else:
        plt.close(fig)
        artifacts.append(
            ChartArtifact(name="separation_sdr", status="skipped", paths=[], reason="no measured SDR values")
        )

    # 5. Executive 2x2 Summary Dashboard
    has_asr = any(_is_finite_num(a.micro_wer) or _is_finite_num(a.micro_cer) for a in report.aggregates)
    has_mt = any(a.chrf_pp.count > 0 and _is_finite_num(a.chrf_pp.mean) for a in report.aggregates)
    has_rtf = any(
        (r.asr_rtf.status == "measured" and _is_finite_num(r.asr_rtf.value))
        or (r.mt_rtf.status == "measured" and _is_finite_num(r.mt_rtf.value))
        for r in report.results
    )
    if has_asr or has_mt or has_rtf:
        fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
        fig.suptitle(_safe_text(report.title), fontsize=15.5, fontweight="bold", y=0.985)
        fig.text(
            0.5,
            0.945,
            _safe_text(
                f"Real measured benchmark results | Dataset: {report.dataset_name} | "
                f"Run ID: {report.run_id} | No fabricated or placeholder scores"
            ),
            ha="center",
            fontsize=10.0,
            color=_COLOR_MUTED,
        )

        if _plot_asr_panel(axes[0, 0], report, profile=asr_profile, Patch=Patch):
            axes[0, 0].set_title("ASR Accuracy — WER / CER (micro %)", pad=8)
        else:
            axes[0, 0].axis("off")
            axes[0, 0].text(0.5, 0.5, "ASR WER/CER not measured", ha="center", va="center", color=_COLOR_MUTED)

        if _plot_mt_panel(axes[0, 1], report, Patch=Patch):
            axes[0, 1].set_title("MT Quality — chrF++ (Oracle Source, Offline vs. Hybrid)", pad=8)
        else:
            axes[0, 1].axis("off")
            axes[0, 1].text(0.5, 0.5, "MT chrF++ not measured", ha="center", va="center", color=_COLOR_MUTED)

        if _plot_rtf_panel(axes[1, 0], report, Patch=Patch):
            axes[1, 0].set_title("Real-Time Factor (RTF) — ASR & MT", pad=8)
        else:
            axes[1, 0].axis("off")
            axes[1, 0].text(0.5, 0.5, "RTF not measured", ha="center", va="center", color=_COLOR_MUTED)

        _draw_provenance_card(axes[1, 1], report)

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925), h_pad=2.8, w_pad=2.2)
        paths = _save_figure(fig, out_dir, f"{pfx}dashboard_summary", fmt_list, plt_mod=plt)
        artifacts.append(ChartArtifact(name="dashboard_summary", status="generated", paths=paths))
    else:
        artifacts.append(
            ChartArtifact(
                name="dashboard_summary", status="skipped", paths=[], reason="no measured metrics for dashboard"
            )
        )

    # 6. Dedicated MT Latency chart (separate clean view if MT latencies exist)
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    mt_lat_ok, mt_lat_profiles = _plot_mt_latency_panel(ax, report, Patch=Patch)
    if mt_lat_ok:
        is_cloud_only = mt_lat_profiles and all(p in (BenchProfile.HYBRID, BenchProfile.CLOUD) for p in mt_lat_profiles)
        lat_title = (
            "Cloud Translation API Latency (Mean ms per Clip)"
            if is_cloud_only
            else "Translation Latency (Mean ms per Clip)"
        )
        lat_sub = (
            "End-to-end HTTP round-trip latency per utterance (lower is faster)"
            if is_cloud_only
            else "Per-utterance translation latency across measured profiles (lower is faster)"
        )
        fig.suptitle(lat_title, fontsize=13.0, fontweight="bold", y=0.965)
        fig.text(0.5, 0.905, lat_sub, ha="center", fontsize=9.2, color=_COLOR_MUTED)
        fig.text(
            0.5,
            0.015,
            _safe_text(f"Source: {report.dataset_name} | Run {report.run_id} | Zero fabricated scores"),
            ha="center",
            fontsize=8.0,
            color=_COLOR_MUTED,
        )
        fig.subplots_adjust(top=0.84, bottom=0.16)
        paths = _save_figure(fig, out_dir, f"{pfx}mt_latency_ms", fmt_list, plt_mod=plt)
        artifacts.append(ChartArtifact(name="mt_latency_ms", status="generated", paths=paths))
    else:
        plt.close(fig)
        artifacts.append(
            ChartArtifact(name="mt_latency_ms", status="skipped", paths=[], reason="no measured MT latency")
        )

    return artifacts
