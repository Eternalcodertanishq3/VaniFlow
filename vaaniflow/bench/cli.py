"""
CLI entrypoint for `vaaniflow-bench` (`python -m vaaniflow.bench`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Sequence

from vaaniflow.bench.charts import generate_benchmark_charts
from vaaniflow.bench.fixtures import build_starter_manifest
from vaaniflow.bench.report import compare_reports, render_json, render_markdown
from vaaniflow.bench.runners import (
    BenchmarkRunner,
    BenchRunOptions,
    detect_local_capabilities,
    score_prediction_records,
)
from vaaniflow.bench.schema import (
    BenchDatasetManifest,
    BenchLanguage,
    BenchmarkReport,
    BenchProfile,
)
from vaaniflow.config import Settings, apply_offline_env_guards
from vaaniflow.utils.logging import redact_sensitive_text


def _parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _load_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and "records" in payload and isinstance(payload["records"], list):
        return payload["records"]
    raise ValueError(f"Unsupported predictions format in {path}; expected JSON list, {{records: []}}, or JSONL")


def _write_output(path_str: str | None, content: str) -> None:
    if not path_str:
        return
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vaaniflow-bench",
        description="Repeatable English + Indic offline vs. hybrid dubbing benchmark harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("env-check", help="Report local hardware, cached models, packages, and key presence (no secrets)")

    init_p = sub.add_parser(
        "init-manifest",
        help="Generate a starter real-media manifest (en, hi, ta, bn, or, hi-en) plus synthetic stem fixtures",
    )
    init_p.add_argument("--out-dir", required=True, help="Directory to write manifest.json and synthetic WAV fixtures")
    init_p.add_argument(
        "--duration", type=float, default=6.0, help="Duration (seconds) for synthetic separation probes"
    )
    init_p.add_argument("--no-synthetic", action="store_true", help="Do not generate synthetic separation WAV fixtures")

    run_p = sub.add_parser("run", help="Run benchmark stages against a dataset manifest")
    run_p.add_argument("--manifest", required=True, help="Path to benchmark dataset manifest.json")
    run_p.add_argument(
        "--profiles",
        default="offline",
        help="Comma-separated profiles: offline,hybrid,cloud (default: offline)",
    )
    run_p.add_argument(
        "--languages",
        default=None,
        help="Optional comma-separated filter: en,hi,ta,bn,or,hi-en",
    )
    run_p.add_argument(
        "--stages",
        default="asr,mt,separation,timing",
        help="Comma-separated stages: asr,mt,separation,timing",
    )
    run_p.add_argument("--whisper-model", default="small", help="faster-whisper model size (default: small)")
    run_p.add_argument(
        "--separator",
        choices=["spectral", "demucs", "both"],
        default="both",
        help="Source separation backend(s) to evaluate",
    )
    run_p.add_argument(
        "--demucs-shifts",
        type=int,
        default=0,
        help="HTDemucs random time-shift equivariance passes (0 = deterministic, default: 0)",
    )
    run_p.add_argument(
        "--allow-cloud",
        action="store_true",
        help="Explicitly opt into live cloud API calls when profile is hybrid/cloud (off by default)",
    )
    run_p.add_argument(
        "--warmup-asr",
        action="store_true",
        help="Run one untimed CUDA warmup transcribe before timing Whisper ASR RTF",
    )
    run_p.add_argument(
        "--no-reuse-asr",
        action="store_true",
        help="Re-run Whisper ASR separately for each profile even when using the exact same local checkpoint",
    )
    run_p.add_argument("--max-clips", type=int, default=None, help="Optional limit on number of clips per profile")
    run_p.add_argument("--title", default="VaaniFlow Benchmark Report", help="Report title")
    run_p.add_argument("--out-json", default=None, help="Output JSON report path")
    run_p.add_argument("--out-md", default=None, help="Output Markdown report path")

    score_p = sub.add_parser("score", help="Score pre-computed prediction JSON/JSONL records offline")
    score_p.add_argument("--predictions", required=True, help="Path to JSON or JSONL prediction records")
    score_p.add_argument("--title", default="VaaniFlow Offline Scoring Report", help="Report title")
    score_p.add_argument("--dataset-name", default="external-predictions", help="Dataset label")
    score_p.add_argument("--out-json", default=None, help="Output JSON report path")
    score_p.add_argument("--out-md", default=None, help="Output Markdown report path")

    cmp_p = sub.add_parser("compare", help="Compare two saved benchmark JSON reports")
    cmp_p.add_argument("--baseline", required=True, help="Baseline report JSON path")
    cmp_p.add_argument("--candidate", required=True, help="Candidate report JSON path")
    cmp_p.add_argument(
        "--baseline-profile",
        choices=[p.value for p in BenchProfile],
        default=None,
        help="Optional profile filter for baseline report",
    )
    cmp_p.add_argument(
        "--candidate-profile",
        choices=[p.value for p in BenchProfile],
        default=None,
        help="Optional profile filter for candidate report",
    )
    cmp_p.add_argument("--out-md", default=None, help="Optional output Markdown comparison path")

    charts_p = sub.add_parser("charts", help="Render honest PNG/SVG charts from a saved benchmark JSON report")
    charts_p.add_argument("--report", required=True, help="Path to saved BenchmarkReport JSON file")
    charts_p.add_argument("--out-dir", required=True, help="Directory to write PNG/SVG chart files")
    charts_p.add_argument("--formats", default="png,svg", help="Comma-separated output formats (default: png,svg)")
    charts_p.add_argument("--prefix", default="", help="Optional filename prefix for generated charts")

    return parser


def _cmd_env_check() -> int:
    print(json.dumps(detect_local_capabilities(), indent=2, ensure_ascii=False))
    return 0


def _cmd_init_manifest(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    manifest_path = build_starter_manifest(
        out_dir,
        include_synthetic_separation=not bool(args.no_synthetic),
        duration_s=float(args.duration),
    )
    print(f"[CREATED] {manifest_path}")
    return 0


def _cmd_run(args: argparse.Namespace, argv_raw: Sequence[str] | None) -> int:
    manifest_path = Path(args.manifest)
    manifest = BenchDatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    profiles = [BenchProfile(p) for p in _parse_csv(args.profiles)]
    if not profiles:
        profiles = [BenchProfile.OFFLINE]
    languages = {BenchLanguage(lang) for lang in _parse_csv(args.languages)} if args.languages else None
    stages = set(_parse_csv(args.stages)) or {"asr", "mt", "separation", "timing"}

    allow_cloud = bool(args.allow_cloud)
    offline_enforced = not (allow_cloud and any(p in (BenchProfile.HYBRID, BenchProfile.CLOUD) for p in profiles))

    cfg = Settings()
    if offline_enforced:
        cfg.offline_mode = True
        apply_offline_env_guards(cfg)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    env_prefix = [
        f"{k}={shlex.quote(os.environ[k])}" for k in ("WHISPER_DEVICE", "WHISPER_COMPUTE_TYPE") if os.environ.get(k)
    ]
    cmd_parts = env_prefix + ["vaaniflow-bench"] + [shlex.quote(a) for a in argv_raw] if argv_raw else []
    cmd_str = redact_sensitive_text(" ".join(cmd_parts)) if cmd_parts else None
    options = BenchRunOptions(
        profiles=profiles,
        languages=languages,
        stages=stages,
        whisper_model=str(args.whisper_model),
        separator=str(args.separator),
        demucs_shifts=max(0, int(args.demucs_shifts)),
        allow_cloud=allow_cloud,
        warmup_asr=bool(args.warmup_asr),
        reuse_identical_asr=not bool(args.no_reuse_asr),
        max_clips=args.max_clips,
        title=str(args.title),
        reproduce_command=cmd_str,
        offline_mode_enforced=offline_enforced,
        settings_override=cfg,
    )

    runner = BenchmarkRunner(options)
    report = asyncio.run(runner.run_manifest(manifest, manifest_path=manifest_path))

    json_out = render_json(report)
    md_out = render_markdown(report)
    _write_output(args.out_json, json_out)
    _write_output(args.out_md, md_out)
    if not args.out_md:
        print(md_out)
    else:
        print(f"[REPORT] JSON={args.out_json or '(stdout disabled)'} MD={args.out_md}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    pred_path = Path(args.predictions)
    records = _load_records(pred_path)
    report = score_prediction_records(
        records,
        title=str(args.title),
        dataset_name=str(args.dataset_name),
        base_dir=pred_path.parent,
    )
    json_out = render_json(report)
    md_out = render_markdown(report)
    _write_output(args.out_json, json_out)
    _write_output(args.out_md, md_out)
    if not args.out_md:
        print(md_out)
    else:
        print(f"[SCORED] JSON={args.out_json or '(none)'} MD={args.out_md}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    base = BenchmarkReport.model_validate_json(Path(args.baseline).read_text(encoding="utf-8"))
    cand = BenchmarkReport.model_validate_json(Path(args.candidate).read_text(encoding="utf-8"))
    b_prof = BenchProfile(args.baseline_profile) if args.baseline_profile else None
    c_prof = BenchProfile(args.candidate_profile) if args.candidate_profile else None
    comps = compare_reports(base, cand, baseline_profile=b_prof, candidate_profile=c_prof)

    lines = [
        f"# Benchmark Comparison: `{base.run_id}` vs `{cand.run_id}`",
        "",
        "> **Note:** `wer` / `cer` values below are per-clip macro means (see each report's Aggregate table for corpus micro-averaged WER/CER).",
        "",
        "| Language | Metric | Baseline | Candidate | Delta | Status | Direction |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for c in comps:
        pref = "lower is better" if c.lower_is_better else "higher is better"
        b_s = f"{c.baseline_value:.4f}" if c.baseline_value is not None else "—"
        c_s = f"{c.candidate_value:.4f}" if c.candidate_value is not None else "—"
        d_s = f"{c.delta:+.4f} {c.unit}".strip() if c.delta is not None else "—"
        lines.append(f"| `{c.language.value}` | `{c.metric}` | {b_s} | {c_s} | {d_s} | `{c.status}` | {pref} |")
    if not comps:
        lines.append("| — | — | — | — | — | `no shared languages` | — |")
    md = "\n".join(lines) + "\n"
    _write_output(args.out_md, md)
    print(md)
    return 0


def _cmd_charts(args: argparse.Namespace) -> int:
    report = BenchmarkReport.model_validate_json(Path(args.report).read_text(encoding="utf-8"))
    formats = _parse_csv(args.formats) or ["png", "svg"]
    artifacts = generate_benchmark_charts(
        report,
        Path(args.out_dir),
        formats=formats,
        prefix=str(args.prefix),
    )
    for art in artifacts:
        if art.status == "generated":
            print(f"[CHART] {art.name}: {', '.join(art.paths)}")
        else:
            print(f"[SKIPPED] {art.name}: {art.reason}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(argv) if argv is not None else sys.argv[1:]
    parser = _build_parser()
    args = parser.parse_args(argv_list)
    try:
        if args.command == "env-check":
            return _cmd_env_check()
        if args.command == "init-manifest":
            return _cmd_init_manifest(args)
        if args.command == "run":
            return _cmd_run(args, argv_list)
        if args.command == "score":
            return _cmd_score(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "charts":
            return _cmd_charts(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
