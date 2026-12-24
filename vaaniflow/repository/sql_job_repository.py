"""
SQLAlchemy 2.0 async job, stage, segment, artifact, cost, and cache repository.
Supports SQLite WAL (zero-daemon default) and PostgreSQL.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, delete, func, select, update

from vaaniflow.cost import PROVIDER_COSTS
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.db.models import (
    ArtifactRow,
    CostEventRow,
    JobRow,
    JobSegmentRow,
    JobStageRow,
    SpeakerProfileRow,
    TranslationCacheRow,
)
from vaaniflow.models import AudioSegment, DubbingJob, DubbingJobConfig, JobStatus, SpeakerProfile

ACTIVE_DB_JOB_STATUSES = frozenset(
    {
        JobStatus.PENDING.value,
        JobStatus.QUEUED.value,
        JobStatus.TRANSCRIBING.value,
        JobStatus.TRANSLATING.value,
        JobStatus.SYNTHESIZING.value,
        JobStatus.STITCHING.value,
        JobStatus.CANCELLING.value,
    }
)

RUNNING_LEASE_STATUSES = frozenset(
    {
        JobStatus.TRANSCRIBING.value,
        JobStatus.TRANSLATING.value,
        JobStatus.SYNTHESIZING.value,
        JobStatus.STITCHING.value,
        JobStatus.CANCELLING.value,
    }
)

TERMINAL_DB_JOB_STATUSES = frozenset(
    {
        JobStatus.COMPLETED.value,
        JobStatus.FAILED.value,
        JobStatus.CANCELLED.value,
    }
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _row_to_job(row: JobRow) -> DubbingJob:
    config = DubbingJobConfig.model_validate_json(row.config_json)
    return DubbingJob(
        job_id=row.job_id,
        owner_id=row.owner_id,
        tenant_id=row.tenant_id,
        status=JobStatus(row.status),
        config=config,
        created_at=_ensure_utc(row.created_at) or _utcnow(),
        updated_at=_ensure_utc(row.updated_at) or _utcnow(),
        error_message=row.error_message,
        error_code=row.error_code,
        output_path=row.output_path,
        input_path=row.input_path,
        input_sha256=row.input_sha256,
        current_stage=row.current_stage,
        cancel_requested=bool(row.cancel_requested),
        worker_id=row.worker_id,
        lease_expires_at=_ensure_utc(row.lease_expires_at),
        attempt_count=int(row.attempt_count or 0),
        progress_pct=float(row.progress_pct or 0.0),
    )


class SQLJobRepository:
    """Durable ACID repository backed by SQLite WAL or PostgreSQL."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    async def save(self, job: DubbingJob) -> bool:
        """
        Insert or update a job.
        Critically guards against overwriting cancel_requested=True or CANCELLED back to active/completed.
        """
        await self.db.ensure_initialized()
        now = _utcnow()
        job.updated_at = now
        async with self.db.session() as session:
            async with session.begin():
                existing = await session.get(JobRow, job.job_id)
                if existing is None:
                    row = JobRow(
                        job_id=job.job_id,
                        tenant_id=job.tenant_id,
                        owner_id=job.owner_id,
                        status=job.status.value,
                        progress_pct=float(job.progress_pct),
                        current_stage=job.current_stage,
                        config_json=job.config.model_dump_json(),
                        input_sha256=job.input_sha256,
                        input_path=job.input_path,
                        output_path=job.output_path,
                        cancel_requested=bool(job.cancel_requested),
                        worker_id=job.worker_id,
                        lease_expires_at=_ensure_utc(job.lease_expires_at),
                        attempt_count=int(job.attempt_count),
                        error_code=job.error_code,
                        error_message=job.error_message,
                        created_at=_ensure_utc(job.created_at) or now,
                        updated_at=now,
                    )
                    session.add(row)
                else:
                    # Never let stale saves regress terminal jobs or undo cancellation.
                    if existing.status in TERMINAL_DB_JOB_STATUSES:
                        return True
                    if existing.cancel_requested and job.status not in (
                        JobStatus.CANCELLING,
                        JobStatus.CANCELLED,
                    ):
                        existing.updated_at = now
                        return True
                    existing.tenant_id = job.tenant_id
                    existing.owner_id = job.owner_id
                    existing.status = job.status.value
                    existing.progress_pct = float(job.progress_pct)
                    existing.current_stage = job.current_stage
                    existing.config_json = job.config.model_dump_json()
                    existing.input_sha256 = job.input_sha256
                    existing.input_path = job.input_path
                    existing.output_path = job.output_path
                    existing.cancel_requested = bool(existing.cancel_requested or job.cancel_requested)
                    existing.worker_id = job.worker_id
                    existing.lease_expires_at = _ensure_utc(job.lease_expires_at)
                    existing.attempt_count = int(job.attempt_count)
                    existing.error_code = job.error_code
                    existing.error_message = job.error_message
                    existing.updated_at = now
        return True

    async def get(self, job_id: str) -> DubbingJob | None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            row = await session.get(JobRow, job_id)
            return _row_to_job(row) if row is not None else None

    async def list_all(self) -> list[DubbingJob]:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            result = await session.execute(select(JobRow).order_by(JobRow.created_at.desc()))
            return [_row_to_job(row) for row in result.scalars().all()]

    async def list_by_owner(
        self,
        owner_id: str,
        tenant_id: str,
        *,
        limit: int = 200,
        offset: int = 0,
        status: JobStatus | None = None,
        active_only: bool = False,
    ) -> list[DubbingJob]:
        await self.db.ensure_initialized()
        stmt = select(JobRow).where(
            JobRow.owner_id == owner_id,
            JobRow.tenant_id == tenant_id,
        )
        if active_only:
            stmt = stmt.where(JobRow.status.in_(ACTIVE_DB_JOB_STATUSES))
        elif status is not None:
            stmt = stmt.where(JobRow.status == status.value)
        stmt = stmt.order_by(JobRow.created_at.desc()).offset(max(0, offset)).limit(max(1, min(limit, 500)))
        async with self.db.session() as session:
            result = await session.execute(stmt)
            return [_row_to_job(row) for row in result.scalars().all()]

    async def count_active_jobs(self, tenant_id: str | None = None) -> int:
        await self.db.ensure_initialized()
        stmt = select(func.count(JobRow.job_id)).where(
            JobRow.status.in_(ACTIVE_DB_JOB_STATUSES)
        )
        if tenant_id is not None:
            stmt = stmt.where(JobRow.tenant_id == tenant_id)
        async with self.db.session() as session:
            count = (await session.execute(stmt)).scalar()
            return int(count or 0)

    async def delete(self, job_id: str) -> bool:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            async with session.begin():
                await session.execute(delete(JobRow).where(JobRow.job_id == job_id))
        return True

    async def request_cancel(self, job_id: str, reason: str = "Cancelled by user") -> DubbingJob | None:
        """
        Atomically request cancellation for a job.
        - PENDING / QUEUED jobs transition straight to CANCELLED.
        - Running jobs transition to CANCELLING with cancel_requested=True so the worker halts cleanly.
        """
        await self.db.ensure_initialized()
        now = _utcnow()
        async with self.db.session() as session:
            async with session.begin():
                row = await session.get(JobRow, job_id)
                if row is None:
                    return None
                if row.status in TERMINAL_DB_JOB_STATUSES:
                    return _row_to_job(row)
                row.cancel_requested = True
                row.error_code = "CANCELLED"
                row.error_message = reason
                row.updated_at = now
                if row.status in (JobStatus.PENDING.value, JobStatus.QUEUED.value):
                    row.status = JobStatus.CANCELLED.value
                    row.worker_id = None
                    row.lease_expires_at = None
                else:
                    row.status = JobStatus.CANCELLING.value
                await session.flush()
                return _row_to_job(row)

    async def is_cancel_requested(self, job_id: str) -> bool:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            row = (
                await session.execute(
                    select(JobRow.cancel_requested, JobRow.status).where(JobRow.job_id == job_id)
                )
            ).first()
            if row is None:
                return True
            cancel_req, status = row
            return bool(cancel_req) or status in (
                JobStatus.CANCELLING.value,
                JobStatus.CANCELLED.value,
            )

    async def update_progress(
        self,
        job_id: str,
        status: JobStatus,
        progress_pct: float,
        current_stage: str | None = None,
        *,
        expected_worker_id: str | None = None,
    ) -> bool:
        """Update job progress only if not cancelled/terminal and (optionally) still owned by worker."""
        await self.db.ensure_initialized()
        now = _utcnow()
        values: dict[str, Any] = {
            "status": status.value,
            "progress_pct": float(progress_pct),
            "updated_at": now,
        }
        if current_stage is not None:
            values["current_stage"] = current_stage
        clauses = [
            JobRow.job_id == job_id,
            JobRow.cancel_requested.is_(False),
            JobRow.status.notin_(
                (
                    JobStatus.CANCELLING.value,
                    JobStatus.CANCELLED.value,
                    JobStatus.COMPLETED.value,
                    JobStatus.FAILED.value,
                )
            ),
        ]
        if expected_worker_id is not None:
            clauses.append(JobRow.worker_id == expected_worker_id)
        async with self.db.session() as session:
            async with session.begin():
                res = await session.execute(update(JobRow).where(*clauses).values(**values))
                return bool(getattr(res, "rowcount", 0))

    async def mark_completed_if_not_cancelled(
        self,
        job_id: str,
        output_path: str,
        progress_pct: float = 100.0,
        *,
        expected_worker_id: str | None = None,
    ) -> bool:
        """Atomic completion guard: refuse if cancelled, already terminal, or lease lost."""
        await self.db.ensure_initialized()
        now = _utcnow()
        clauses = [
            JobRow.job_id == job_id,
            JobRow.cancel_requested.is_(False),
            JobRow.status.notin_(
                (
                    JobStatus.CANCELLING.value,
                    JobStatus.CANCELLED.value,
                    JobStatus.COMPLETED.value,
                    JobStatus.FAILED.value,
                )
            ),
        ]
        if expected_worker_id is not None:
            clauses.append(JobRow.worker_id == expected_worker_id)
        async with self.db.session() as session:
            async with session.begin():
                res = await session.execute(
                    update(JobRow)
                    .where(*clauses)
                    .values(
                        status=JobStatus.COMPLETED.value,
                        progress_pct=float(progress_pct),
                        output_path=output_path,
                        current_stage="completed",
                        worker_id=None,
                        lease_expires_at=None,
                        error_code=None,
                        error_message=None,
                        updated_at=now,
                    )
                )
                return bool(getattr(res, "rowcount", 0))

    async def mark_cancelled(
        self,
        job_id: str,
        message: str = "Cancelled by user",
        *,
        expected_worker_id: str | None = None,
    ) -> bool:
        """Atomically transition a non-terminal job into terminal CANCELLED state."""
        await self.db.ensure_initialized()
        now = _utcnow()
        clauses = [
            JobRow.job_id == job_id,
            JobRow.status.notin_((JobStatus.COMPLETED.value, JobStatus.FAILED.value)),
        ]
        if expected_worker_id is not None:
            clauses.append(JobRow.worker_id == expected_worker_id)
        async with self.db.session() as session:
            async with session.begin():
                res = await session.execute(
                    update(JobRow)
                    .where(*clauses)
                    .values(
                        status=JobStatus.CANCELLED.value,
                        cancel_requested=True,
                        error_code="CANCELLED",
                        error_message=message,
                        worker_id=None,
                        lease_expires_at=None,
                        updated_at=now,
                    )
                )
                return bool(getattr(res, "rowcount", 0))

    async def mark_failed_if_not_cancelled(
        self,
        job_id: str,
        error_code: str,
        error_message: str,
        *,
        expected_worker_id: str | None = None,
    ) -> bool:
        """Transition a job to FAILED unless cancelled, already terminal, or lease lost."""
        await self.db.ensure_initialized()
        now = _utcnow()
        clauses = [
            JobRow.job_id == job_id,
            JobRow.cancel_requested.is_(False),
            JobRow.status.notin_(
                (
                    JobStatus.CANCELLING.value,
                    JobStatus.CANCELLED.value,
                    JobStatus.COMPLETED.value,
                )
            ),
        ]
        if expected_worker_id is not None:
            clauses.append(JobRow.worker_id == expected_worker_id)
        async with self.db.session() as session:
            async with session.begin():
                res = await session.execute(
                    update(JobRow)
                    .where(*clauses)
                    .values(
                        status=JobStatus.FAILED.value,
                        error_code=error_code,
                        error_message=error_message,
                        worker_id=None,
                        lease_expires_at=None,
                        updated_at=now,
                    )
                )
                return bool(getattr(res, "rowcount", 0))

    async def requeue_interrupted(
        self,
        job_id: str,
        worker_id: str,
        *,
        max_attempts: int = 3,
        reason: str = "Worker shutting down",
    ) -> str:
        """
        Safely release a job owned by worker_id after a non-user interruption
        (graceful worker shutdown/SIGTERM). Preserves committed stages/segments.
        Returns one of: 'requeued', 'cancelled', 'failed', 'ignored'.
        """
        await self.db.ensure_initialized()
        now = _utcnow()
        async with self.db.session() as session:
            async with session.begin():
                row = await session.get(JobRow, job_id)
                if row is None or row.worker_id != worker_id:
                    return "ignored"
                if row.status in TERMINAL_DB_JOB_STATUSES:
                    return "ignored"
                row.worker_id = None
                row.lease_expires_at = None
                row.updated_at = now
                if row.cancel_requested or row.status == JobStatus.CANCELLING.value:
                    row.status = JobStatus.CANCELLED.value
                    row.error_code = "CANCELLED"
                    row.error_message = row.error_message or "Cancelled by user"
                    return "cancelled"
                if int(row.attempt_count or 0) >= max_attempts:
                    row.status = JobStatus.FAILED.value
                    row.error_code = "WORKER_INTERRUPTED_MAX_ATTEMPTS"
                    row.error_message = "Job failed after repeated worker interruptions"
                    return "failed"
                row.status = JobStatus.QUEUED.value
                row.error_code = None
                row.error_message = None
                return "requeued"

    async def claim_next_job(self, worker_id: str, lease_seconds: int = 60) -> DubbingJob | None:
        """
        Atomically claim the oldest queued, non-cancelled job with a lease.
        Safe under concurrent workers on both SQLite WAL and PostgreSQL.
        """
        await self.db.ensure_initialized()
        now = _utcnow()
        lease_until = now + timedelta(seconds=lease_seconds)

        async with self.db.session() as session:
            async with session.begin():
                if self.db.is_sqlite:
                    candidate_id_subq = (
                        select(JobRow.job_id)
                        .where(
                            JobRow.status == JobStatus.QUEUED.value,
                            JobRow.cancel_requested.is_(False),
                        )
                        .order_by(JobRow.created_at.asc())
                        .limit(1)
                        .scalar_subquery()
                    )
                    stmt = (
                        update(JobRow)
                        .where(
                            JobRow.job_id == candidate_id_subq,
                            JobRow.status == JobStatus.QUEUED.value,
                            JobRow.cancel_requested.is_(False),
                        )
                        .values(
                            status=JobStatus.TRANSCRIBING.value,
                            worker_id=worker_id,
                            lease_expires_at=lease_until,
                            attempt_count=JobRow.attempt_count + 1,
                            updated_at=now,
                        )
                        .returning(JobRow)
                    )
                    row = (await session.execute(stmt)).scalar_one_or_none()
                    return _row_to_job(row) if row is not None else None
                else:
                    candidate = (
                        await session.execute(
                            select(JobRow)
                            .where(
                                JobRow.status == JobStatus.QUEUED.value,
                                JobRow.cancel_requested.is_(False),
                            )
                            .order_by(JobRow.created_at.asc())
                            .limit(1)
                            .with_for_update(skip_locked=True)
                        )
                    ).scalar_one_or_none()
                    if candidate is None:
                        return None
                    candidate.status = JobStatus.TRANSCRIBING.value
                    candidate.worker_id = worker_id
                    candidate.lease_expires_at = lease_until
                    candidate.attempt_count = int(candidate.attempt_count or 0) + 1
                    candidate.updated_at = now
                    await session.flush()
                    return _row_to_job(candidate)

    async def heartbeat_lease(self, job_id: str, worker_id: str, lease_seconds: int = 60) -> bool:
        """Extend the lease for a job currently owned by worker_id."""
        await self.db.ensure_initialized()
        now = _utcnow()
        lease_until = now + timedelta(seconds=lease_seconds)
        async with self.db.session() as session:
            async with session.begin():
                res = await session.execute(
                    update(JobRow)
                    .where(
                        JobRow.job_id == job_id,
                        JobRow.worker_id == worker_id,
                        JobRow.status.in_(RUNNING_LEASE_STATUSES),
                    )
                    .values(lease_expires_at=lease_until, updated_at=now)
                )
                return bool(getattr(res, "rowcount", 0))

    async def recover_stale_leases(
        self,
        now: datetime | None = None,
        max_attempts: int = 3,
    ) -> dict[str, list[str]]:
        """
        Recover jobs whose worker lease expired:
        - cancel_requested -> CANCELLED
        - attempt_count >= max_attempts -> FAILED
        - otherwise -> QUEUED (preserving committed job_stages and job_segments)
        """
        await self.db.ensure_initialized()
        ts = _ensure_utc(now) or _utcnow()
        requeued: list[str] = []
        failed: list[str] = []
        cancelled: list[str] = []

        async with self.db.session() as session:
            async with session.begin():
                rows = (
                    await session.execute(
                        select(JobRow).where(
                            JobRow.status.in_(RUNNING_LEASE_STATUSES),
                            JobRow.lease_expires_at.is_not(None),
                            JobRow.lease_expires_at < ts,
                        )
                    )
                ).scalars().all()
                for row in rows:
                    row.worker_id = None
                    row.lease_expires_at = None
                    row.updated_at = ts
                    if row.cancel_requested or row.status == JobStatus.CANCELLING.value:
                        row.status = JobStatus.CANCELLED.value
                        row.error_code = "CANCELLED"
                        row.error_message = row.error_message or "Cancelled by user"
                        cancelled.append(row.job_id)
                    elif int(row.attempt_count or 0) >= max_attempts:
                        row.status = JobStatus.FAILED.value
                        row.error_code = "WORKER_CRASH_MAX_ATTEMPTS"
                        row.error_message = "Job failed after repeated worker interruptions"
                        failed.append(row.job_id)
                    else:
                        row.status = JobStatus.QUEUED.value
                        requeued.append(row.job_id)

        return {"requeued": requeued, "failed": failed, "cancelled": cancelled}

    async def save_stage(
        self,
        job_id: str,
        stage_name: str,
        status: str,
        progress_pct: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await self.db.ensure_initialized()
        now = _utcnow()
        meta_json = json.dumps(metadata, ensure_ascii=False) if metadata is not None else None
        is_done = status in ("completed", "failed", "cancelled", "skipped")
        async with self.db.session() as session:
            async with session.begin():
                existing = (
                    await session.execute(
                        select(JobStageRow).where(
                            JobStageRow.job_id == job_id,
                            JobStageRow.stage_name == stage_name,
                        )
                    )
                ).scalar_one_or_none()
                if existing is None:
                    session.add(
                        JobStageRow(
                            job_id=job_id,
                            stage_name=stage_name,
                            status=status,
                            progress_pct=float(progress_pct),
                            started_at=now,
                            completed_at=now if is_done else None,
                            metadata_json=meta_json,
                        )
                    )
                else:
                    existing.status = status
                    existing.progress_pct = float(progress_pct)
                    if is_done:
                        existing.completed_at = now
                    if meta_json is not None:
                        existing.metadata_json = meta_json

    async def get_stages(self, job_id: str) -> list[dict[str, Any]]:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(JobStageRow)
                    .where(JobStageRow.job_id == job_id)
                    .order_by(JobStageRow.id.asc())
                )
            ).scalars().all()
            return [
                {
                    "stage_name": r.stage_name,
                    "status": r.status,
                    "progress_pct": r.progress_pct,
                    "started_at": _ensure_utc(r.started_at),
                    "completed_at": _ensure_utc(r.completed_at),
                    "metadata": json.loads(r.metadata_json) if r.metadata_json else None,
                }
                for r in rows
            ]

    async def save_segments(
        self,
        job_id: str,
        segments: list[AudioSegment],
        emotion_map: dict[int, dict[str, Any]] | None = None,
        qc_map: dict[int, str] | None = None,
        artifact_map: dict[int, str] | None = None,
        *,
        prune_stale: bool = False,
    ) -> None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            async with session.begin():
                if prune_stale:
                    keep_indices = {seg.index for seg in segments}
                    if keep_indices:
                        await session.execute(
                            delete(JobSegmentRow).where(
                                JobSegmentRow.job_id == job_id,
                                JobSegmentRow.idx.notin_(keep_indices),
                            )
                        )
                    else:
                        await session.execute(
                            delete(JobSegmentRow).where(JobSegmentRow.job_id == job_id)
                        )
                for seg in segments:
                    existing = (
                        await session.execute(
                            select(JobSegmentRow).where(
                                JobSegmentRow.job_id == job_id,
                                JobSegmentRow.idx == seg.index,
                            )
                        )
                    ).scalar_one_or_none()
                    emo_json = (
                        json.dumps(emotion_map[seg.index], ensure_ascii=False)
                        if emotion_map and seg.index in emotion_map
                        else None
                    )
                    qc_val = qc_map.get(seg.index) if qc_map else None
                    art_id = artifact_map.get(seg.index) if artifact_map else None
                    wt_json = (
                        json.dumps([wt.model_dump() for wt in seg.word_timestamps], ensure_ascii=False)
                        if seg.word_timestamps is not None
                        else None
                    )
                    if existing is None:
                        session.add(
                            JobSegmentRow(
                                job_id=job_id,
                                idx=seg.index,
                                speaker_id=seg.speaker_id,
                                start_ms=float(seg.start_ms),
                                end_ms=float(seg.end_ms),
                                original_text=seg.original_text,
                                translated_text=seg.translated_text,
                                emotion_json=emo_json,
                                word_timestamps_json=wt_json,
                                qc_status=qc_val,
                                audio_artifact_id=art_id,
                            )
                        )
                    else:
                        if seg.speaker_id is not None:
                            existing.speaker_id = seg.speaker_id
                        existing.start_ms = float(seg.start_ms)
                        existing.end_ms = float(seg.end_ms)
                        existing.original_text = seg.original_text
                        if seg.translated_text is not None:
                            existing.translated_text = seg.translated_text
                        if emo_json is not None:
                            existing.emotion_json = emo_json
                        if wt_json is not None:
                            existing.word_timestamps_json = wt_json
                        if qc_val is not None:
                            existing.qc_status = qc_val
                        if art_id is not None:
                            existing.audio_artifact_id = art_id

    @staticmethod
    def _segment_row_to_dict(r: JobSegmentRow) -> dict[str, Any]:
        return {
            "idx": r.idx,
            "speaker_id": r.speaker_id,
            "start_ms": r.start_ms,
            "end_ms": r.end_ms,
            "original_text": r.original_text,
            "translated_text": r.translated_text,
            "emotion": json.loads(r.emotion_json) if r.emotion_json else None,
            "word_timestamps": (
                json.loads(r.word_timestamps_json) if r.word_timestamps_json else None
            ),
            "qc_status": r.qc_status,
            "audio_artifact_id": r.audio_artifact_id,
        }

    async def get_segments(self, job_id: str) -> list[dict[str, Any]]:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(JobSegmentRow)
                    .where(JobSegmentRow.job_id == job_id)
                    .order_by(JobSegmentRow.idx.asc())
                )
            ).scalars().all()
            return [self._segment_row_to_dict(r) for r in rows]

    async def get_segment(self, job_id: str, idx: int) -> dict[str, Any] | None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            row = (
                await session.execute(
                    select(JobSegmentRow).where(
                        JobSegmentRow.job_id == job_id,
                        JobSegmentRow.idx == idx,
                    )
                )
            ).scalar_one_or_none()
            return self._segment_row_to_dict(row) if row is not None else None

    async def update_segment(
        self,
        job_id: str,
        idx: int,
        *,
        speaker_id: str | None = None,
        speaker_id_set: bool = False,
        start_ms: float | None = None,
        end_ms: float | None = None,
        original_text: str | None = None,
        translated_text: str | None = None,
        translated_text_set: bool = False,
        qc_status: str | None = None,
        audio_artifact_id: str | None = None,
        audio_artifact_id_set: bool = False,
    ) -> dict[str, Any] | None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        select(JobSegmentRow).where(
                            JobSegmentRow.job_id == job_id,
                            JobSegmentRow.idx == idx,
                        )
                    )
                ).scalar_one_or_none()
                if row is None:
                    return None
                if speaker_id_set:
                    row.speaker_id = speaker_id
                if start_ms is not None:
                    row.start_ms = float(start_ms)
                if end_ms is not None:
                    row.end_ms = float(end_ms)
                if original_text is not None:
                    row.original_text = original_text
                if translated_text_set:
                    row.translated_text = translated_text
                if qc_status is not None:
                    row.qc_status = qc_status
                if audio_artifact_id_set:
                    row.audio_artifact_id = audio_artifact_id
                await session.flush()
                return self._segment_row_to_dict(row)

    async def save_speakers(
        self,
        job_id: str,
        speakers: list[SpeakerProfile],
        *,
        prune_stale: bool = False,
    ) -> None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            async with session.begin():
                if prune_stale:
                    keep_ids = {sp.speaker_id for sp in speakers}
                    if keep_ids:
                        await session.execute(
                            delete(SpeakerProfileRow).where(
                                SpeakerProfileRow.job_id == job_id,
                                SpeakerProfileRow.speaker_id.notin_(keep_ids),
                            )
                        )
                    else:
                        await session.execute(
                            delete(SpeakerProfileRow).where(SpeakerProfileRow.job_id == job_id)
                        )
                for sp in speakers:
                    existing = (
                        await session.execute(
                            select(SpeakerProfileRow).where(
                                SpeakerProfileRow.job_id == job_id,
                                SpeakerProfileRow.speaker_id == sp.speaker_id,
                            )
                        )
                    ).scalar_one_or_none()
                    emb_json = (
                        json.dumps(sp.embedding_centroid)
                        if sp.embedding_centroid is not None
                        else None
                    )
                    if existing is None:
                        session.add(
                            SpeakerProfileRow(
                                job_id=job_id,
                                speaker_id=sp.speaker_id,
                                display_name=sp.display_name,
                                detected_gender=sp.detected_gender,
                                target_voice_id=sp.target_voice_id,
                                clone_reference_artifact_id=sp.clone_reference_artifact_id,
                                clone_consent_attested=bool(sp.clone_consent_attested),
                                embedding_centroid_json=emb_json,
                            )
                        )
                    else:
                        if sp.display_name:
                            existing.display_name = sp.display_name
                        if sp.detected_gender != "Unknown" or not existing.detected_gender:
                            existing.detected_gender = sp.detected_gender
                        if sp.target_voice_id is not None and existing.target_voice_id is None:
                            existing.target_voice_id = sp.target_voice_id
                        if sp.clone_reference_artifact_id is not None:
                            existing.clone_reference_artifact_id = sp.clone_reference_artifact_id
                        if sp.clone_consent_attested:
                            existing.clone_consent_attested = True
                        if emb_json is not None:
                            existing.embedding_centroid_json = emb_json

    @staticmethod
    def _speaker_row_to_model(r: SpeakerProfileRow) -> SpeakerProfile:
        gender_raw = r.detected_gender if r.detected_gender in {"Male", "Female", "Unknown"} else "Unknown"
        return SpeakerProfile(
            speaker_id=r.speaker_id,
            display_name=r.display_name or "",
            detected_gender=gender_raw,  # type: ignore[arg-type]
            target_voice_id=r.target_voice_id,
            clone_reference_artifact_id=r.clone_reference_artifact_id,
            clone_consent_attested=bool(r.clone_consent_attested),
            embedding_centroid=(
                json.loads(r.embedding_centroid_json) if r.embedding_centroid_json else None
            ),
        )

    async def get_speakers(self, job_id: str) -> list[SpeakerProfile]:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(SpeakerProfileRow)
                    .where(SpeakerProfileRow.job_id == job_id)
                    .order_by(SpeakerProfileRow.speaker_id.asc())
                )
            ).scalars().all()
            return [self._speaker_row_to_model(r) for r in rows]

    async def get_speaker(self, job_id: str, speaker_id: str) -> SpeakerProfile | None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            row = (
                await session.execute(
                    select(SpeakerProfileRow).where(
                        SpeakerProfileRow.job_id == job_id,
                        SpeakerProfileRow.speaker_id == speaker_id,
                    )
                )
            ).scalar_one_or_none()
            return self._speaker_row_to_model(row) if row is not None else None

    async def update_speaker(
        self,
        job_id: str,
        speaker_id: str,
        *,
        display_name: str | None = None,
        detected_gender: str | None = None,
        target_voice_id: str | None = None,
        target_voice_id_set: bool = False,
        clone_reference_artifact_id: str | None = None,
        clone_reference_artifact_id_set: bool = False,
        clone_consent_attested: bool | None = None,
    ) -> SpeakerProfile | None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        select(SpeakerProfileRow).where(
                            SpeakerProfileRow.job_id == job_id,
                            SpeakerProfileRow.speaker_id == speaker_id,
                        )
                    )
                ).scalar_one_or_none()
                if row is None:
                    return None
                if display_name is not None:
                    row.display_name = display_name
                if detected_gender is not None:
                    row.detected_gender = detected_gender
                if target_voice_id_set:
                    row.target_voice_id = target_voice_id
                if clone_reference_artifact_id_set or clone_reference_artifact_id is not None:
                    row.clone_reference_artifact_id = clone_reference_artifact_id
                if clone_consent_attested is not None:
                    row.clone_consent_attested = bool(clone_consent_attested)
                await session.flush()
                return self._speaker_row_to_model(row)

    async def register_artifact(
        self,
        job_id: str,
        kind: str,
        storage_path: str,
        *,
        sha256: str | None = None,
        size_bytes: int = 0,
        expires_at: datetime | None = None,
        artifact_id: str | None = None,
    ) -> str:
        await self.db.ensure_initialized()
        aid = artifact_id or str(uuid.uuid4())
        async with self.db.session() as session:
            async with session.begin():
                session.add(
                    ArtifactRow(
                        artifact_id=aid,
                        job_id=job_id,
                        kind=kind,
                        sha256=sha256,
                        storage_path=storage_path,
                        size_bytes=int(size_bytes),
                        created_at=_utcnow(),
                        expires_at=_ensure_utc(expires_at),
                    )
                )
        return aid

    async def get_artifact(self, job_id: str, artifact_id: str) -> dict[str, Any] | None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            row = (
                await session.execute(
                    select(ArtifactRow).where(
                        ArtifactRow.job_id == job_id,
                        ArtifactRow.artifact_id == artifact_id,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            return {
                "artifact_id": row.artifact_id,
                "job_id": row.job_id,
                "kind": row.kind,
                "sha256": row.sha256,
                "storage_path": row.storage_path,
                "size_bytes": row.size_bytes,
                "created_at": _ensure_utc(row.created_at),
                "expires_at": _ensure_utc(row.expires_at),
            }

    async def get_artifacts(self, job_id: str, kind: str | None = None) -> list[dict[str, Any]]:
        await self.db.ensure_initialized()
        stmt = select(ArtifactRow).where(ArtifactRow.job_id == job_id)
        if kind is not None:
            stmt = stmt.where(ArtifactRow.kind == kind)
        stmt = stmt.order_by(ArtifactRow.created_at.asc())
        async with self.db.session() as session:
            rows = (await session.execute(stmt)).scalars().all()
            return [
                {
                    "artifact_id": r.artifact_id,
                    "job_id": r.job_id,
                    "kind": r.kind,
                    "sha256": r.sha256,
                    "storage_path": r.storage_path,
                    "size_bytes": r.size_bytes,
                    "created_at": _ensure_utc(r.created_at),
                    "expires_at": _ensure_utc(r.expires_at),
                }
                for r in rows
            ]

    async def list_expired_artifacts(self, now: datetime | None = None) -> list[dict[str, Any]]:
        await self.db.ensure_initialized()
        ts = _ensure_utc(now) or _utcnow()
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(ArtifactRow).where(
                        ArtifactRow.expires_at.is_not(None),
                        ArtifactRow.expires_at < ts,
                    )
                )
            ).scalars().all()
            return [
                {
                    "artifact_id": r.artifact_id,
                    "job_id": r.job_id,
                    "kind": r.kind,
                    "storage_path": r.storage_path,
                    "expires_at": _ensure_utc(r.expires_at),
                }
                for r in rows
            ]

    async def delete_artifact_record(self, artifact_id: str) -> None:
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            async with session.begin():
                await session.execute(
                    delete(ArtifactRow).where(ArtifactRow.artifact_id == artifact_id)
                )

    async def delete_job_artifacts(self, job_id: str) -> int:
        """Delete all artifact metadata rows for a job (e.g., on cancellation purge)."""
        await self.db.ensure_initialized()
        async with self.db.session() as session:
            async with session.begin():
                res = await session.execute(
                    delete(ArtifactRow).where(ArtifactRow.job_id == job_id)
                )
                return int(getattr(res, "rowcount", 0) or 0)

    async def record_cost_event(
        self,
        *,
        job_id: str | None,
        tenant_id: str,
        provider: str,
        operation: str,
        units: float,
        unit_type: str = "calls",
        estimated_cost_usd: float | None = None,
    ) -> None:
        await self.db.ensure_initialized()
        cost = estimated_cost_usd
        if cost is None:
            rate = PROVIDER_COSTS.get(provider)
            if operation == "translation" and rate:
                cost = float(units) * rate.cost_per_translation_call
            elif operation == "translation_cache_hit" and rate:
                cost = float(units) * rate.cost_per_translation_call
            elif operation == "tts" and rate:
                cost = float(units) * rate.cost_per_tts_call
            else:
                cost = 0.0
        async with self.db.session() as session:
            async with session.begin():
                session.add(
                    CostEventRow(
                        job_id=job_id,
                        tenant_id=tenant_id,
                        provider=provider,
                        operation=operation,
                        units=float(units),
                        unit_type=unit_type,
                        estimated_cost_usd=float(cost),
                        created_at=_utcnow(),
                    )
                )

    async def get_cost_snapshot(self, tenant_id: str | None = None) -> dict[str, Any]:
        """Compute persisted cost & operations dashboard snapshot from cost_events."""
        await self.db.ensure_initialized()
        stmt = select(CostEventRow)
        if tenant_id is not None:
            stmt = stmt.where(CostEventRow.tenant_id == tenant_id)
        async with self.db.session() as session:
            rows = (await session.execute(stmt)).scalars().all()

        translation_calls = 0
        cache_hits = 0
        translation_spent = 0.0
        translation_savings = 0.0
        tts_costs: dict[str, dict[str, Any]] = {}
        provider_breakdown: dict[str, int] = {}
        segments_processed = 0
        jobs_completed = 0

        for r in rows:
            units_int = int(r.units)
            if r.operation == "translation":
                translation_calls += units_int
                translation_spent += float(r.estimated_cost_usd)
                provider_breakdown[r.provider] = provider_breakdown.get(r.provider, 0) + units_int
            elif r.operation == "translation_cache_hit":
                cache_hits += units_int
                translation_savings += float(r.estimated_cost_usd)
            elif r.operation == "tts":
                key = f"{r.provider}_tts"
                provider_breakdown[key] = provider_breakdown.get(key, 0) + units_int
                entry = tts_costs.setdefault(
                    r.provider, {"calls": 0, "estimated_cost_usd": 0.0}
                )
                entry["calls"] += units_int
                entry["estimated_cost_usd"] = round(
                    entry["estimated_cost_usd"] + float(r.estimated_cost_usd), 6
                )
            elif r.operation == "segments":
                segments_processed += units_int
            elif r.operation == "job_completed":
                jobs_completed += units_int

        total_possible = translation_calls + cache_hits
        hit_rate = (cache_hits / total_possible * 100.0) if total_possible > 0 else 0.0

        return {
            "cost_optimization": {
                "translation_api_calls_made": translation_calls,
                "translation_api_calls_avoided_via_cache": cache_hits,
                "cache_hit_rate_pct": round(hit_rate, 1),
                "estimated_translation_savings_usd": round(translation_savings, 4),
                "estimated_translation_spent_usd": round(translation_spent, 4),
            },
            "tts_costs": tts_costs,
            "operations": {
                "total_jobs_completed": jobs_completed,
                "total_segments_processed": segments_processed,
                "uptime_seconds": 0,
            },
            "provider_call_breakdown": provider_breakdown,
            "source": "database",
        }

    async def get_cached_translation(self, cache_key: str) -> str | None:
        await self.db.ensure_initialized()
        now = _utcnow()
        async with self.db.session() as session:
            row = await session.get(TranslationCacheRow, cache_key)
            if row is None:
                return None
            expires_at = _ensure_utc(row.expires_at)
            if expires_at is not None and expires_at < now:
                await session.execute(
                    delete(TranslationCacheRow).where(TranslationCacheRow.cache_key == cache_key)
                )
                await session.commit()
                return None
            return row.translated_text

    async def set_cached_translation(
        self,
        cache_key: str,
        tenant_id: str,
        source_lang: str,
        target_lang: str,
        translated_text: str,
        ttl_seconds: int = 86400,
    ) -> None:
        await self.db.ensure_initialized()
        now = _utcnow()
        expires_at = now + timedelta(seconds=ttl_seconds) if ttl_seconds > 0 else None
        async with self.db.session() as session:
            async with session.begin():
                existing = await session.get(TranslationCacheRow, cache_key)
                if existing is None:
                    session.add(
                        TranslationCacheRow(
                            cache_key=cache_key,
                            tenant_id=tenant_id,
                            source_lang=source_lang,
                            target_lang=target_lang,
                            translated_text=translated_text,
                            created_at=now,
                            expires_at=expires_at,
                        )
                    )
                else:
                    existing.translated_text = translated_text
                    existing.expires_at = expires_at

    async def list_expired_workspaces(
        self, max_age_seconds: int, now: datetime | None = None
    ) -> list[str]:
        """Return job_ids of terminal jobs whose updated_at is older than max_age_seconds."""
        await self.db.ensure_initialized()
        ts = _ensure_utc(now) or _utcnow()
        cutoff = ts - timedelta(seconds=max_age_seconds)
        async with self.db.session() as session:
            rows = (
                await session.execute(
                    select(JobRow.job_id).where(
                        and_(
                            JobRow.status.in_(TERMINAL_DB_JOB_STATUSES),
                            JobRow.updated_at < cutoff,
                        )
                    )
                )
            ).scalars().all()
            return list(rows)

    async def close(self) -> None:
        await self.db.close()
