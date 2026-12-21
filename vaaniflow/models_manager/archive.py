"""
Compressed .tar.zst model bundle export and traversal-safe (CWE-22) import.
"""

from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import zstandard as zstd

from vaaniflow.exceptions import ConfigurationError
from vaaniflow.models_manager.manager import LOCK_FILENAME, ModelManager, VerificationReport
from vaaniflow.models_manager.schema import ModelManifest


def _validate_archive_member(member: tarfile.TarInfo, staging_root: Path) -> Path:
    """Validate tar member against path traversal (CWE-22), symlinks, and special files."""
    if member.issym() or member.islnk():
        raise ConfigurationError(f"Refusing unsafe link entry in bundle: {member.name!r}")
    if not (member.isfile() or member.isdir()):
        raise ConfigurationError(f"Refusing non-regular entry in bundle: {member.name!r}")

    raw_name = member.name.replace("\\", "/")
    if not raw_name or raw_name.startswith("/") or (len(raw_name) >= 2 and raw_name[1] == ":"):
        raise ConfigurationError(f"Refusing absolute path in bundle: {member.name!r}")

    posix = PurePosixPath(raw_name)
    if ".." in posix.parts:
        raise ConfigurationError(f"Refusing path traversal entry in bundle: {member.name!r}")

    rel_parts = [p for p in posix.parts if p not in ("", ".")]
    if not rel_parts:
        return staging_root

    target = (staging_root / Path(*rel_parts)).resolve()
    root_resolved = staging_root.resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ConfigurationError(
            f"Bundle entry escapes destination root: {member.name!r}"
        ) from exc
    return target


def export_bundle(
    manifest: ModelManifest,
    models_dir: Path,
    out_path: Path,
    tier: str = "tier2",
    model_ids: list[str] | None = None,
) -> Path:
    """Package verified model files, manifest.json, and installed.lock into .tar.zst."""
    models_dir = Path(models_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write manifest snapshot alongside models_dir for verification
    tmp_manifest_fd, tmp_manifest_name = tempfile.mkstemp(
        prefix=".manifest_", suffix=".json", dir=str(out_path.parent)
    )
    os.close(tmp_manifest_fd)
    tmp_manifest = Path(tmp_manifest_name)
    tmp_bundle = out_path.with_name(f".{out_path.name}.tmp")

    try:
        manifest_json = manifest.model_dump_json(indent=2)
        tmp_manifest.write_text(manifest_json, encoding="utf-8")

        manager = ModelManager(manifest_path=tmp_manifest, models_dir=models_dir)
        entries = (
            [manifest.get_model(mid) for mid in model_ids]
            if model_ids is not None
            else manifest.models_for_tier(tier)
        )
        if not entries:
            raise ConfigurationError(f"No models in manifest match tier={tier!r}")

        target_ids = [e.id for e in entries]
        report = manager.verify(model_ids=target_ids, require_present=True)
        if not report.passed:
            failed = ", ".join(report.failed_model_ids) or "unknown"
            raise ConfigurationError(
                f"Cannot export unverified or missing models ({failed}) for tier={tier!r}"
            )

        cctx = zstd.ZstdCompressor(level=3)
        with tmp_bundle.open("wb") as raw_out:
            with cctx.stream_writer(raw_out) as zst_out:
                with tarfile.open(fileobj=zst_out, mode="w|") as tar:
                    tar.add(str(tmp_manifest), arcname="manifest.json")
                    lock_file = models_dir / LOCK_FILENAME
                    if lock_file.is_file():
                        tar.add(str(lock_file), arcname=LOCK_FILENAME)

                    for entry in entries:
                        resolved_dir = manager.resolve_model_dir(entry.id)
                        for mf in entry.files:
                            src = resolved_dir / mf.path
                            arc = f"{entry.id}/{mf.path}"
                            tar.add(str(src), arcname=arc)
                        # Include converted safetensors/config for htdemucs if present
                        for extra_name in ("htdemucs.safetensors", "htdemucs_config.json"):
                            extra_path = resolved_dir / extra_name
                            if extra_path.is_file():
                                tar.add(str(extra_path), arcname=f"{entry.id}/{extra_name}")

        os.replace(tmp_bundle, out_path)
        return out_path
    except Exception:
        tmp_bundle.unlink(missing_ok=True)
        raise
    finally:
        tmp_manifest.unlink(missing_ok=True)


def import_bundle(
    bundle_path: Path,
    models_dir: Path,
    manifest_path: Path | None = None,
) -> VerificationReport:
    """
    Safely extract a .tar.zst model bundle (CWE-22 guarded) and run SHA-256 verification.

    Rolls back extracted files if any archive member fails safety checks or SHA-256 verification.
    """
    bundle_path = Path(bundle_path)
    models_dir = Path(models_dir)
    if not bundle_path.is_file():
        raise ConfigurationError(f"Model bundle not found: {bundle_path}")

    models_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".import_stage_", dir=str(models_dir)))

    try:
        dctx = zstd.ZstdDecompressor()
        with bundle_path.open("rb") as raw_in:
            with dctx.stream_reader(raw_in) as zst_in:
                with tarfile.open(fileobj=zst_in, mode="r|*") as tar:
                    for member in tar:
                        dest = _validate_archive_member(member, staging_dir)
                        if member.isdir():
                            dest.mkdir(parents=True, exist_ok=True)
                        elif member.isfile():
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            src_stream = tar.extractfile(member)
                            if src_stream is None:
                                raise ConfigurationError(
                                    f"Failed to read archive member: {member.name!r}"
                                )
                            with src_stream, dest.open("wb") as out_fh:
                                shutil.copyfileobj(src_stream, out_fh)

        staged_manifest = staging_dir / "manifest.json"
        if manifest_path is not None:
            verify_manifest_path = Path(manifest_path)
        elif staged_manifest.is_file():
            verify_manifest_path = staged_manifest
        else:
            raise ConfigurationError("Bundle does not contain manifest.json and no manifest_path given")

        # Identify extracted model directories (top-level subdirs in staging_dir)
        extracted_ids = [
            p.name for p in staging_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        ]
        if not extracted_ids:
            raise ConfigurationError("Bundle contained no model directories")

        # Verify inside staging_dir BEFORE moving into models_dir (atomic rollback on corruption)
        staged_manager = ModelManager(
            manifest_path=verify_manifest_path,
            models_dir=staging_dir,
        )
        report = staged_manager.verify(model_ids=extracted_ids, require_present=True)
        if not report.passed:
            failed = ", ".join(report.failed_model_ids) or "unknown"
            raise ConfigurationError(
                f"Imported bundle failed SHA-256 verification for model(s): {failed}"
            )

        # Promote verified model directories into models_dir
        for model_id in extracted_ids:
            src_dir = staging_dir / model_id
            dst_dir = models_dir / model_id
            if dst_dir.exists():
                shutil.rmtree(dst_dir)
            shutil.move(str(src_dir), str(dst_dir))

        if manifest_path is None and staged_manifest.is_file():
            shutil.copy2(str(staged_manifest), str(models_dir / "manifest.json"))
            verify_manifest_path = models_dir / "manifest.json"

        final_manager = ModelManager(
            manifest_path=verify_manifest_path,
            models_dir=models_dir,
        )
        return final_manager.verify(model_ids=extracted_ids, require_present=True)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
