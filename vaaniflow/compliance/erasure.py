"""
DPDP Act 2023 / GDPR Art. 17 crypto-shredding erasure and enterprise zero-retention policy gates.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import structlog
from sqlalchemy import delete, select

from vaaniflow.db.engine import DatabaseManager
from vaaniflow.db.models import JobKeyEnvelopeRow
from vaaniflow.storage.artifact_store import ArtifactStore
from vaaniflow.utils.logging import redact_sensitive_text

log = structlog.get_logger(__name__)

# Local providers always satisfy zero-retention. Cloud providers are blocked under
# ENTERPRISE_ZERO_RETENTION unless explicitly added here with signed zero-retention terms.
ZERO_RETENTION_CLOUD_PROVIDERS: frozenset[str] = frozenset()


def enforce_zero_retention_policy(
    *,
    enterprise_zero_retention: bool,
    tts_provider: str | None = None,
    translation_provider: str | None = None,
    transcription_provider: str | None = None,
) -> None:
    """
    Raise `ValueError` when `ENTERPRISE_ZERO_RETENTION=true` and a requested provider
    sends audio/transcripts to a cloud vendor without zero-retention guarantees.
    """
    if not enterprise_zero_retention:
        return
    cloud_only = {
        "tts": {"sarvam", "elevenlabs", "gtts"},
        "translation": {"sarvam", "google"},
        "transcription": {"assemblyai"},
    }
    checks = (
        ("tts", (tts_provider or "").strip().lower()),
        ("translation", (translation_provider or "").strip().lower()),
        ("transcription", (transcription_provider or "").strip().lower()),
    )
    for role, prov in checks:
        if prov and prov in cloud_only[role] and prov not in ZERO_RETENTION_CLOUD_PROVIDERS:
            raise ValueError(
                f"Provider '{prov}' ({role}) is blocked by ENTERPRISE_ZERO_RETENTION=true. "
                "Use a local offline model or obtain signed zero-retention terms."
            )


@dataclass(frozen=True)
class ErasureReceipt:
    """Structured proof receipt returned after DPDP/GDPR right-to-erasure execution."""

    job_id: str
    tenant_id: str
    erased_at: str
    dek_shredded: bool
    files_removed: int
    artifact_rows_removed: int
    cache_cleared: bool
    upstream_delete_attempted: bool
    upstream_delete_ok: bool


class ErasureService:
    """Executes irreversible job erasure: DEK crypto-shredding, disk purge, cache wipe, upstream delete."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        artifact_store: ArtifactStore,
        job_repo: Any,
        cache: Any | None = None,
    ) -> None:
        self._db = db_manager
        self._store = artifact_store
        self._job_repo = job_repo
        self._cache = cache

    async def shred_job_dek(self, job_id: str, *, tenant_id: str) -> bool:
        """Overwrite wrapped DEK with NULL and stamp `shredded_at` (crypto-shredding)."""
        async with self._db.session_factory() as session:
            stmt = select(JobKeyEnvelopeRow).where(
                JobKeyEnvelopeRow.job_id == job_id,
                JobKeyEnvelopeRow.tenant_id == tenant_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return False
            row.wrapped_dek = None
            if row.shredded_at is None:
                row.shredded_at = datetime.now(timezone.utc)
            await session.commit()
            return True

    async def erase_job(
        self,
        job_id: str,
        *,
        tenant_id: str,
        delete_job_row: bool = False,
        upstream_delete_fn: Callable[[], Awaitable[bool]] | None = None,
    ) -> ErasureReceipt:
        """Perform full right-to-erasure across encrypted keys, storage, DB artifacts, cache, and upstream."""
        dek_shredded = await self.shred_job_dek(job_id, tenant_id=tenant_id)
        files_removed = await asyncio.to_thread(self._store.purge_job, job_id)

        artifact_rows_removed = 0
        if hasattr(self._job_repo, "delete_job_artifacts"):
            res = await self._job_repo.delete_job_artifacts(job_id)
            if isinstance(res, int):
                artifact_rows_removed = res

        if delete_job_row and hasattr(self._job_repo, "delete"):
            await self._job_repo.delete(job_id)
        elif delete_job_row:
            async with self._db.session_factory() as session:
                await session.execute(delete(JobKeyEnvelopeRow).where(JobKeyEnvelopeRow.job_id == job_id))
                await session.commit()

        cache_cleared = False
        if self._cache is not None and hasattr(self._cache, "clear_all"):
            try:
                await self._cache.clear_all()
                cache_cleared = True
            except Exception as err:
                log.warning("erasure_cache_clear_failed", job_id=job_id, error=redact_sensitive_text(str(err)))

        upstream_attempted = upstream_delete_fn is not None
        upstream_ok = False
        if upstream_delete_fn is not None:
            try:
                upstream_ok = bool(await upstream_delete_fn())
            except Exception as err:
                log.warning("erasure_upstream_delete_failed", job_id=job_id, error=redact_sensitive_text(str(err)))

        now_iso = datetime.now(timezone.utc).isoformat()
        log.info(
            "job_erased_dpdp_gdpr",
            job_id=job_id,
            tenant_id=tenant_id,
            dek_shredded=dek_shredded,
            files_removed=files_removed,
            cache_cleared=cache_cleared,
            upstream_attempted=upstream_attempted,
            upstream_ok=upstream_ok,
        )
        return ErasureReceipt(
            job_id=job_id,
            tenant_id=tenant_id,
            erased_at=now_iso,
            dek_shredded=dek_shredded,
            files_removed=files_removed,
            artifact_rows_removed=artifact_rows_removed,
            cache_cleared=cache_cleared,
            upstream_delete_attempted=upstream_attempted,
            upstream_delete_ok=upstream_ok,
        )
