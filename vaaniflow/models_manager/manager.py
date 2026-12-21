"""
ModelManager: SHA-256 verification, HF/direct pulling, installed.lock tracking,
and fast runtime path resolution for offline models.
"""

from __future__ import annotations

import fractions
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import structlog

from vaaniflow.config import settings
from vaaniflow.exceptions import ConfigurationError
from vaaniflow.models_manager.schema import ModelManifest, ModelManifestEntry

log = structlog.get_logger(__name__)

LOCK_FILENAME = "installed.lock"


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> tuple[int, str]:
    """Stream a file in fixed chunks and return (byte_size, lowercase_sha256)."""
    digest = hashlib.sha256()
    total_bytes = 0
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            total_bytes += len(chunk)
    return total_bytes, digest.hexdigest().lower()


def compute_git_blob_sha1(file_path: Path, chunk_size: int = 1024 * 1024) -> tuple[int, str]:
    """Stream a file and return (byte_size, lowercase_git_blob_sha1)."""
    total_bytes = file_path.stat().st_size
    digest = hashlib.sha1(f"blob {total_bytes}\0".encode("ascii"))
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return total_bytes, digest.hexdigest().lower()


@dataclass
class ModelFileVerification:
    """Verification result for a single file inside a manifest model."""

    path: str
    expected_bytes: int
    expected_sha256: str | None = None
    expected_git_blob_sha1: str | None = None
    actual_bytes: int | None = None
    actual_sha256: str | None = None
    actual_git_blob_sha1: str | None = None
    status: str = "missing"  # verified | corrupted | missing
    detail: str = ""


@dataclass
class ModelVerificationResult:
    """Verification result for a single manifest model entry."""

    model_id: str
    revision: str
    resolved_dir: str
    status: str  # verified | missing | partial | failed
    files: list[ModelFileVerification] = field(default_factory=list)
    error: str = ""


@dataclass
class VerificationReport:
    """Aggregated verification report across selected manifest models."""

    passed: bool
    strict: bool
    models: list[ModelVerificationResult] = field(default_factory=list)
    lock_path: str = ""

    @property
    def verified_model_ids(self) -> list[str]:
        return [m.model_id for m in self.models if m.status == "verified"]

    @property
    def failed_model_ids(self) -> list[str]:
        return [m.model_id for m in self.models if m.status == "failed"]

    @property
    def missing_model_ids(self) -> list[str]:
        return [m.model_id for m in self.models if m.status in {"missing", "partial"}]


def _convert_htdemucs_th_to_safetensors(th_path: Path, target_dir: Path) -> Path:
    """Convert an already-SHA256-verified htdemucs .th checkpoint to safetensors."""
    import torch
    from safetensors.torch import save_file

    safe_types: list[Any] = [fractions.Fraction]
    try:
        from demucs.htdemucs import HTDemucs

        safe_types.append(HTDemucs)
    except Exception:
        pass

    with torch.serialization.safe_globals(safe_types):
        package = torch.load(str(th_path), map_location="cpu", weights_only=True)

    if isinstance(package, dict) and "state" in package:
        state = package["state"]
        args = package.get("args", ())
        kwargs = package.get("kwargs", {})
        meta_payload = {
            "klass": "demucs.htdemucs.HTDemucs",
            "args": [float(a) if isinstance(a, fractions.Fraction) else a for a in args],
            "kwargs": {
                k: (float(v) if isinstance(v, fractions.Fraction) else v)
                for k, v in kwargs.items()
            },
        }
        (target_dir / "htdemucs_config.json").write_text(
            json.dumps(meta_payload, indent=2), encoding="utf-8"
        )
    elif isinstance(package, dict):
        state = package
    else:
        raise ConfigurationError(f"Unsupported htdemucs checkpoint payload in {th_path.name}")

    tensors = {
        str(k): v.detach().cpu().contiguous()
        for k, v in state.items()
        if isinstance(v, torch.Tensor)
    }
    if not tensors:
        raise ConfigurationError(f"No tensor weights found in {th_path.name}")

    out_path = target_dir / "htdemucs.safetensors"
    tmp_path = target_dir / "htdemucs.safetensors.tmp"
    save_file(tensors, str(tmp_path))
    os.replace(tmp_path, out_path)
    return out_path


class ModelManager:
    """Manages manifest validation, offline model verification, pulls, and runtime caching."""

    def __init__(
        self,
        manifest_path: str | Path | None = None,
        models_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        offline_mode: bool | None = None,
    ) -> None:
        self.manifest_path = Path(
            manifest_path if manifest_path is not None else settings.model_manifest_path
        )
        self.models_dir = Path(models_dir if models_dir is not None else settings.models_dir)
        self._explicit_cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.offline_mode = (
            offline_mode if offline_mode is not None else bool(settings.offline_mode)
        )
        self._manifest_cache: ModelManifest | None = None
        self._verified_runtime_cache: dict[str, tuple[Path, dict[str, tuple[int, int]]]] = {}

    def _hf_hub_cache_dir(self) -> Path:
        if self._explicit_cache_dir is not None:
            return self._explicit_cache_dir
        configured = settings.model_cache_dir.strip()
        if configured:
            return Path(configured)
        env_hf_hub = os.environ.get("HF_HUB_CACHE", "").strip()
        if env_hf_hub:
            return Path(env_hf_hub)
        env_hf_home = os.environ.get("HF_HOME", "").strip()
        if env_hf_home:
            return Path(env_hf_home) / "hub"
        return Path.home() / ".cache" / "huggingface" / "hub"

    def load_manifest(self, force_reload: bool = False) -> ModelManifest:
        """Load and strictly validate models/manifest.json."""
        if self._manifest_cache is not None and not force_reload:
            return self._manifest_cache
        if not self.manifest_path.exists():
            raise ConfigurationError(f"Model manifest not found: {self.manifest_path}")
        raw = self.manifest_path.read_text(encoding="utf-8")
        manifest = ModelManifest.model_validate_json(raw)
        self._manifest_cache = manifest
        return manifest

    def resolve_model_dir(self, model_id: str) -> Path:
        """Resolve local model directory (<MODELS_DIR>/<id> first, then pinned HF cache)."""
        manifest = self.load_manifest()
        try:
            entry = manifest.get_model(model_id)
        except KeyError as exc:
            raise ConfigurationError(f"Unknown model id {model_id!r} in manifest") from exc

        local_dir = self.models_dir / entry.id
        if local_dir.exists() and any((local_dir / mf.path).exists() for mf in entry.files):
            return local_dir

        if entry.source == "huggingface" and entry.repo_id:
            hf_slug = f"models--{entry.repo_id.replace('/', '--')}"
            hf_snap = self._hf_hub_cache_dir() / hf_slug / "snapshots" / entry.revision
            if hf_snap.exists():
                return hf_snap

        return local_dir

    def _lock_path(self) -> Path:
        return self.models_dir / LOCK_FILENAME

    def _read_lock(self) -> dict[str, Any]:
        lock_file = self._lock_path()
        if not lock_file.exists():
            return {"schema_version": "1.0.0", "models": {}}
        try:
            data = json.loads(lock_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("models"), dict):
                return data
        except Exception:
            pass
        return {"schema_version": "1.0.0", "models": {}}

    def _write_lock(self, lock_data: dict[str, Any]) -> Path:
        lock_file = self._lock_path()
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = lock_file.with_suffix(".lock.tmp")
        tmp_file.write_text(json.dumps(lock_data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_file, lock_file)
        return lock_file

    def _select_entries(
        self,
        manifest: ModelManifest,
        tier: str | None = None,
        model_ids: list[str] | None = None,
    ) -> list[ModelManifestEntry]:
        if model_ids is not None:
            entries: list[ModelManifestEntry] = []
            for mid in model_ids:
                try:
                    entries.append(manifest.get_model(mid))
                except KeyError as exc:
                    raise ConfigurationError(f"Unknown model id {mid!r} in manifest") from exc
            return entries
        if tier is not None:
            normalized = tier.strip().lower()
            entries = manifest.models_for_tier(normalized)
            if not entries:
                raise ConfigurationError(f"No models found for tier {tier!r}")
            return entries
        return list(manifest.models)

    def verify(
        self,
        tier: str | None = None,
        model_ids: list[str] | None = None,
        require_present: bool = False,
    ) -> VerificationReport:
        """
        Verify model artifacts on disk with full streaming SHA-256 checksums.

        Any file present on disk that fails size or SHA-256 immediately fails verification.
        Missing files fail when `require_present=True` (--strict) or when the model was
        explicitly installed under MODELS_DIR / installed.lock.
        """
        manifest = self.load_manifest(force_reload=True)
        entries = self._select_entries(manifest, tier=tier, model_ids=model_ids)
        lock_data = self._read_lock()
        lock_models: dict[str, Any] = lock_data.get("models", {})

        results: list[ModelVerificationResult] = []
        overall_passed = True

        for entry in entries:
            model_dir = self.resolve_model_dir(entry.id)
            explicit_install = (self.models_dir / entry.id).exists() or (entry.id in lock_models)

            file_results: list[ModelFileVerification] = []
            verified_lock_files: list[dict[str, Any]] = []
            runtime_stat_map: dict[str, tuple[int, int]] = {}
            any_corrupt = False
            any_missing = False
            any_present = False

            for mf in entry.files:
                fpath = model_dir / mf.path
                if fpath.exists() and fpath.is_file():
                    any_present = True
                    if mf.sha256 is not None:
                        actual_bytes, actual_sha = compute_sha256(fpath)
                        actual_blob: str | None = None
                        digest_ok = actual_bytes == mf.bytes and actual_sha == mf.sha256
                        expected_desc = f"({mf.bytes} B, sha256={mf.sha256})"
                        actual_desc = f"({actual_bytes} B, sha256={actual_sha})"
                    else:
                        actual_sha = None
                        actual_bytes, actual_blob = compute_git_blob_sha1(fpath)
                        digest_ok = actual_bytes == mf.bytes and actual_blob == mf.git_blob_sha1
                        expected_desc = f"({mf.bytes} B, git_blob_sha1={mf.git_blob_sha1})"
                        actual_desc = f"({actual_bytes} B, git_blob_sha1={actual_blob})"

                    if not digest_ok:
                        any_corrupt = True
                        file_results.append(
                            ModelFileVerification(
                                path=mf.path,
                                expected_bytes=mf.bytes,
                                expected_sha256=mf.sha256,
                                expected_git_blob_sha1=mf.git_blob_sha1,
                                actual_bytes=actual_bytes,
                                actual_sha256=actual_sha,
                                actual_git_blob_sha1=actual_blob,
                                status="corrupted",
                                detail=f"Mismatch for {mf.path}: expected {expected_desc}, got {actual_desc}",
                            )
                        )
                    else:
                        stat_res = fpath.stat()
                        runtime_stat_map[mf.path] = (actual_bytes, stat_res.st_mtime_ns)
                        verified_lock_files.append(
                            {
                                "path": mf.path,
                                "bytes": actual_bytes,
                                "sha256": actual_sha,
                                "git_blob_sha1": actual_blob,
                                "mtime_ns": stat_res.st_mtime_ns,
                            }
                        )
                        file_results.append(
                            ModelFileVerification(
                                path=mf.path,
                                expected_bytes=mf.bytes,
                                expected_sha256=mf.sha256,
                                expected_git_blob_sha1=mf.git_blob_sha1,
                                actual_bytes=actual_bytes,
                                actual_sha256=actual_sha,
                                actual_git_blob_sha1=actual_blob,
                                status="verified",
                            )
                        )
                else:
                    any_missing = True
                    file_results.append(
                        ModelFileVerification(
                            path=mf.path,
                            expected_bytes=mf.bytes,
                            expected_sha256=mf.sha256,
                            expected_git_blob_sha1=mf.git_blob_sha1,
                            status="missing",
                            detail=f"Missing file: {fpath}",
                        )
                    )

            if any_corrupt:
                status = "failed"
                overall_passed = False
                err = next(
                    (f.detail for f in file_results if f.status == "corrupted"),
                    "Checksum mismatch",
                )
                self._verified_runtime_cache.pop(entry.id, None)
            elif any_missing:
                if require_present or explicit_install:
                    status = "failed"
                    overall_passed = False
                    err = f"Missing required model file(s) in {model_dir}"
                else:
                    status = "partial" if any_present else "missing"
                    err = ""
                self._verified_runtime_cache.pop(entry.id, None)
            else:
                status = "verified"
                err = ""
                self._verified_runtime_cache[entry.id] = (model_dir, runtime_stat_map)
                lock_models[entry.id] = {
                    "model_id": entry.id,
                    "revision": entry.revision,
                    "resolved_dir": str(model_dir),
                    "verified_at": datetime.now(timezone.utc).isoformat(),
                    "files": verified_lock_files,
                }

            results.append(
                ModelVerificationResult(
                    model_id=entry.id,
                    revision=entry.revision,
                    resolved_dir=str(model_dir),
                    status=status,
                    files=file_results,
                    error=err,
                )
            )

        lock_path_str = ""
        if lock_models:
            lock_data["models"] = lock_models
            lock_data["updated_at"] = datetime.now(timezone.utc).isoformat()
            lock_path_str = str(self._write_lock(lock_data))

        return VerificationReport(
            passed=overall_passed,
            strict=require_present,
            models=results,
            lock_path=lock_path_str,
        )

    def pull(
        self,
        tier: str = "tier1",
        model_ids: list[str] | None = None,
        token: str | None = None,
    ) -> list[Path]:
        """Download pinned model files, verify SHA-256 digests, and update installed.lock."""
        if self.offline_mode:
            raise ConfigurationError("Cannot pull models while OFFLINE_MODE=true")

        manifest = self.load_manifest(force_reload=True)
        entries = self._select_entries(
            manifest,
            tier=None if model_ids is not None else tier,
            model_ids=model_ids,
        )

        pulled_dirs: list[Path] = []
        for entry in entries:
            target_dir = self.models_dir / entry.id
            target_dir.mkdir(parents=True, exist_ok=True)

            if entry.source == "huggingface":
                from huggingface_hub import hf_hub_download

                for mf in entry.files:
                    hf_hub_download(
                        repo_id=entry.repo_id,
                        filename=mf.path,
                        revision=entry.revision,
                        local_dir=str(target_dir),
                        token=token,
                    )
            else:
                if not entry.download_url:
                    raise ConfigurationError(f"Model {entry.id!r} missing download_url")
                if len(entry.files) != 1:
                    raise ConfigurationError(
                        f"Direct model {entry.id!r} expected 1 file, got {len(entry.files)}"
                    )
                mf = entry.files[0]
                dest_path = target_dir / mf.path
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{dest_path.name}.", suffix=".tmp", dir=str(dest_path.parent)
                )
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as out_fh:
                        with httpx.stream(
                            "GET", entry.download_url, follow_redirects=True, timeout=180.0
                        ) as resp:
                            resp.raise_for_status()
                            for chunk in resp.iter_bytes(1024 * 1024):
                                out_fh.write(chunk)
                    os.replace(tmp_path, dest_path)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise

            report = self.verify(model_ids=[entry.id], require_present=True)
            if not report.passed:
                shutil.rmtree(target_dir, ignore_errors=True)
                err_msg = report.models[0].error if report.models else "Verification failed"
                raise ConfigurationError(
                    f"Pulled model {entry.id!r} failed SHA-256 verification: {err_msg}"
                )

            if entry.id == "htdemucs" and entry.isolated_weights_only:
                th_path = target_dir / entry.files[0].path
                if th_path.exists():
                    _convert_htdemucs_th_to_safetensors(th_path, target_dir)

            pulled_dirs.append(target_dir)

        return pulled_dirs

    def resolve_verified_path(
        self,
        model_id: str,
        offline_mode: bool | None = None,
    ) -> Path:
        """
        Fast runtime path resolution for inference providers.

        Uses process-level stat cache and installed.lock (size + mtime_ns) after initial
        full streaming SHA-256 verification, so multi-GB weights are not re-hashed on every stage.
        """
        _ = self.offline_mode if offline_mode is None else offline_mode
        manifest = self.load_manifest()
        try:
            entry = manifest.get_model(model_id)
        except KeyError as exc:
            raise ConfigurationError(f"Unknown model id {model_id!r} in manifest") from exc

        model_dir = self.resolve_model_dir(model_id)

        # 1. Process-level verified stat cache
        cached = self._verified_runtime_cache.get(model_id)
        if cached is not None and cached[0] == model_dir:
            stat_map = cached[1]
            all_match = True
            for mf in entry.files:
                fpath = model_dir / mf.path
                expected_stat = stat_map.get(mf.path)
                if not fpath.is_file() or expected_stat is None:
                    all_match = False
                    break
                st = fpath.stat()
                if (st.st_size, st.st_mtime_ns) != expected_stat:
                    all_match = False
                    break
            if all_match:
                return model_dir

        # 2. Persistent installed.lock fast path (size + mtime_ns + sha256 pin match)
        lock_data = self._read_lock()
        lock_entry = lock_data.get("models", {}).get(model_id)
        if isinstance(lock_entry, dict) and lock_entry.get("revision") == entry.revision:
            lock_files = {
                item.get("path"): item
                for item in lock_entry.get("files", [])
                if isinstance(item, dict)
            }
            lock_stat_map: dict[str, tuple[int, int]] = {}
            lock_ok = True
            for mf in entry.files:
                fpath = model_dir / mf.path
                lf = lock_files.get(mf.path)
                if not fpath.is_file() or not lf:
                    lock_ok = False
                    break
                st = fpath.stat()
                if (
                    lf.get("sha256") != mf.sha256
                    or lf.get("git_blob_sha1") != mf.git_blob_sha1
                    or lf.get("bytes") != mf.bytes
                    or st.st_size != mf.bytes
                    or st.st_mtime_ns != lf.get("mtime_ns")
                ):
                    lock_ok = False
                    break
                lock_stat_map[mf.path] = (st.st_size, st.st_mtime_ns)
            if lock_ok:
                self._verified_runtime_cache[model_id] = (model_dir, lock_stat_map)
                return model_dir

        # 3. Unseen or stale: check presence first, then full streaming SHA-256
        missing = [mf.path for mf in entry.files if not (model_dir / mf.path).is_file()]
        if missing:
            raise ConfigurationError(
                f"Model {model_id!r} is missing required files ({missing[:3]}) in {model_dir}. "
                f"Run 'vaaniflow models pull --model {model_id}' or 'vaaniflow models import <bundle.tar.zst>'."
            )

        report = self.verify(model_ids=[model_id], require_present=True)
        if not report.passed:
            err = report.models[0].error if report.models else "Verification failed"
            raise ConfigurationError(f"Model {model_id!r} failed SHA-256 verification: {err}")

        return model_dir
