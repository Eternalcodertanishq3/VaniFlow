"""
Job-scoped artifact store, SHA-256 checksums, atomic file commits, and orphan cleanup.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
import uuid
from pathlib import Path

import structlog

log = structlog.get_logger(__name__)


def make_atomic_temp_path(target: Path) -> Path:
    """Create a sibling temp filename in the exact parent directory to avoid EXDEV on os.replace."""
    return target.parent / f"{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"


def write_bytes_atomic(target: Path, data: bytes) -> None:
    """
    Atomically write bytes to target using <target>.tmp.<pid>.<id> -> fsync -> os.replace.
    Leaves zero partial target or leftover temp file on failure.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = make_atomic_temp_path(target)
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_text_atomic(target: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text to target via write_bytes_atomic."""
    write_bytes_atomic(target, text.encode(encoding))


def compute_bytes_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactStore:
    """
    Manages job-scoped workspaces and durable artifact directories:
      - <data_dir>/workspaces/<job_id>/  (ephemeral inputs & scratch)
      - <data_dir>/artifacts/<job_id>/   (persisted outputs)
    """

    def __init__(self, data_dir: str | Path = "data", output_dir: str | Path = "outputs") -> None:
        self.data_dir = Path(data_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.workspaces_dir = self.data_dir / "workspaces"
        self.artifacts_dir = self.data_dir / "artifacts"

    def _safe_job_subdir(self, base: Path, job_id: str) -> Path:
        base_resolved = base.resolve()
        candidate = (base_resolved / str(job_id)).resolve()
        if not candidate.is_relative_to(base_resolved) or candidate == base_resolved:
            raise ValueError(f"Invalid job_id path component: {job_id!r}")
        return candidate

    def workspace_dir(self, job_id: str, *, create: bool = True) -> Path:
        path = self._safe_job_subdir(self.workspaces_dir, job_id)
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def artifact_dir(self, job_id: str, *, create: bool = True) -> Path:
        path = self._safe_job_subdir(self.artifacts_dir, job_id)
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def is_contained_path(self, path: str | Path) -> bool:
        """Check whether path resolves strictly inside artifacts_dir, workspaces_dir, or output_dir."""
        if not path:
            return False
        resolved = Path(path).resolve()
        return (
            resolved.is_relative_to(self.artifacts_dir.resolve())
            or resolved.is_relative_to(self.workspaces_dir.resolve())
            or resolved.is_relative_to(self.output_dir.resolve())
        )

    def save_input(self, job_id: str, data: bytes, suffix: str) -> tuple[Path, str]:
        """Atomically persist uploaded job input inside workspace and return (path, sha256)."""
        clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
        target = self.workspace_dir(job_id) / f"input{clean_suffix}"
        write_bytes_atomic(target, data)
        sha256 = compute_bytes_sha256(data)
        return target, sha256

    def commit_input_file(self, job_id: str, temp_path: Path, suffix: str) -> Path:
        """Atomically move a streamed temp upload into workspace/<job_id>/input<ext>."""
        clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
        target = self.workspace_dir(job_id) / f"input{clean_suffix}"
        try:
            os.replace(temp_path, target)
        except OSError:
            shutil.move(str(temp_path), str(target))
        return target

    def save_artifact_bytes(self, job_id: str, filename: str, data: bytes) -> tuple[Path, str]:
        """Atomically persist a named artifact under artifacts/<job_id>/ and return (path, sha256)."""
        safe_name = Path(filename).name
        if not safe_name or safe_name in (".", ".."):
            raise ValueError(f"Invalid artifact filename: {filename!r}")
        target = self.artifact_dir(job_id) / safe_name
        write_bytes_atomic(target, data)
        sha256 = compute_bytes_sha256(data)
        return target, sha256

    def purge_job(self, job_id: str) -> int:
        """Remove workspace, artifact dir, and any legacy flat output files for a job."""
        removed = 0
        for base in (self.workspaces_dir, self.artifacts_dir):
            try:
                job_dir = self._safe_job_subdir(base, job_id)
            except ValueError:
                continue
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
                removed += 1

        if self.output_dir.exists():
            patterns = (
                f"dubbed_{job_id}.*",
                f"dubbed_video_{job_id}.*",
                f"{job_id}.srt",
                f"{job_id}.vtt",
                f"{job_id}_lipsync*",
            )
            for pattern in patterns:
                for p in self.output_dir.glob(pattern):
                    try:
                        if p.resolve().is_relative_to(self.output_dir.resolve()) and p.is_file():
                            p.unlink(missing_ok=True)
                            removed += 1
                    except Exception:
                        pass
        return removed

    def cleanup_orphan_temps(self, max_age_seconds: int = 3600) -> int:
        """Delete orphan *.tmp.* files older than max_age_seconds across storage roots."""
        cutoff = time.time() - max_age_seconds
        removed = 0
        for root in (self.workspaces_dir, self.artifacts_dir, self.output_dir):
            if not root.exists():
                continue
            for candidate in root.rglob("*.tmp.*"):
                try:
                    if candidate.is_file() and candidate.stat().st_mtime < cutoff:
                        candidate.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    pass
        if removed:
            log.info("gc_orphan_temps_removed", count=removed)
        return removed

    def safe_remove_file(self, path: str | Path) -> bool:
        """Delete a file only if it resolves inside managed storage roots."""
        try:
            target = Path(path).resolve()
            if not self.is_contained_path(target):
                log.warning("gc_refused_outside_path", path=str(path))
                return False
            if target.exists() and target.is_file():
                target.unlink(missing_ok=True)
                return True
        except OSError as e:
            log.warning("gc_remove_file_failed", path=str(path), error=str(e))
        return False
