"""
VaaniFlow CLI entrypoint (`vaaniflow` and `python -m vaaniflow.cli`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from vaaniflow.config import Settings, apply_offline_env_guards
from vaaniflow.models_manager.archive import export_bundle, import_bundle
from vaaniflow.models_manager.manager import ModelManager


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vaaniflow",
        description="VaaniFlow offline-first dubbing pipeline CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    models_parser = subparsers.add_parser(
        "models",
        help="Manage, verify, export, and import offline model bundles",
    )
    models_sub = models_parser.add_subparsers(dest="models_command", required=True)

    def _add_common_paths(subp: argparse.ArgumentParser) -> None:
        subp.add_argument(
            "--manifest",
            default=None,
            help="Path to models/manifest.json (defaults to MODEL_MANIFEST_PATH)",
        )
        subp.add_argument(
            "--models-dir",
            default=None,
            help="Path to local models directory (defaults to MODELS_DIR)",
        )

    pull_p = models_sub.add_parser("pull", help="Download and verify pinned model weights")
    _add_common_paths(pull_p)
    pull_p.add_argument(
        "--tier",
        choices=["tier1", "tier2", "tier3"],
        default="tier1",
        help="Hardware tier to pull",
    )
    pull_p.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Specific model ID(s) to pull",
    )
    pull_p.add_argument(
        "--token",
        default=None,
        help="Optional HuggingFace access token for gated models",
    )

    verify_p = models_sub.add_parser("verify", help="Verify SHA-256 checksums of cached/pulled models")
    _add_common_paths(verify_p)
    verify_p.add_argument(
        "--tier",
        choices=["tier1", "tier2", "tier3"],
        default=None,
        help="Filter verification by hardware tier",
    )
    verify_p.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Specific model ID(s) to verify",
    )
    verify_p.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any selected model is missing from disk",
    )

    export_p = models_sub.add_parser("export", help="Export verified models into a .tar.zst bundle")
    _add_common_paths(export_p)
    export_p.add_argument(
        "--tier",
        choices=["tier1", "tier2", "tier3"],
        default="tier2",
        help="Hardware tier to bundle",
    )
    export_p.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Specific model ID(s) to bundle",
    )
    export_p.add_argument(
        "--out",
        required=True,
        help="Output .tar.zst bundle path",
    )

    import_p = models_sub.add_parser("import", help="Import and SHA-256 verify a .tar.zst model bundle")
    _add_common_paths(import_p)
    import_p.add_argument(
        "bundle_path",
        help="Path to .tar.zst model bundle",
    )

    list_p = models_sub.add_parser("list", help="List pinned models from manifest")
    _add_common_paths(list_p)
    list_p.add_argument(
        "--tier",
        choices=["tier1", "tier2", "tier3"],
        default=None,
        help="Filter list by hardware tier",
    )

    return parser


def _handle_models(args: argparse.Namespace, cfg: Settings) -> int:
    manifest_path = args.manifest if args.manifest is not None else cfg.model_manifest_path
    models_dir = args.models_dir if args.models_dir is not None else cfg.models_dir
    manager = ModelManager(
        manifest_path=manifest_path,
        models_dir=models_dir,
        offline_mode=cfg.offline_mode,
    )

    if args.models_command == "list":
        manifest = manager.load_manifest()
        entries = (
            manifest.models_for_tier(args.tier) if args.tier else list(manifest.models)
        )
        for entry in entries:
            tiers = ",".join(entry.tier)
            print(
                f"{entry.id}\t{entry.role}\t{entry.format}\t{entry.license_spdx}\t[{tiers}]\t{entry.revision[:12]}"
            )
        return 0

    if args.models_command == "verify":
        report = manager.verify(
            tier=args.tier,
            model_ids=args.models,
            require_present=bool(args.strict),
        )
        for item in report.models:
            if item.status == "verified":
                print(f"[OK] {item.model_id} ({len(item.files)} files verified)")
            elif item.status in {"missing", "partial"}:
                print(f"[SKIP] {item.model_id} ({item.status} in {item.resolved_dir})")
            else:
                print(f"[FAIL] {item.model_id}: {item.error}", file=sys.stderr)
        return 0 if report.passed else 1

    if args.models_command == "pull":
        token = args.token or os.environ.get("HF_TOKEN") or None
        pulled = manager.pull(
            tier=args.tier,
            model_ids=args.models,
            token=token,
        )
        for p in pulled:
            print(f"[PULLED] {p}")
        return 0

    if args.models_command == "export":
        manifest = manager.load_manifest()
        out_path = export_bundle(
            manifest=manifest,
            models_dir=Path(models_dir),
            out_path=Path(args.out),
            tier=args.tier,
            model_ids=args.models,
        )
        print(f"[EXPORTED] {out_path}")
        return 0

    if args.models_command == "import":
        manifest_override = Path(args.manifest) if args.manifest is not None else None
        report = import_bundle(
            bundle_path=Path(args.bundle_path),
            models_dir=Path(models_dir),
            manifest_path=manifest_override,
        )
        for item in report.models:
            print(f"[IMPORTED] {item.model_id} ({item.status})")
        return 0 if report.passed else 1

    return 1


def main(argv: Sequence[str] | None = None) -> int:
    cfg = Settings()
    apply_offline_env_guards(cfg)
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "models":
            return _handle_models(args, cfg)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
