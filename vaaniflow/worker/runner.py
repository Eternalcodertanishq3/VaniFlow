"""
Dedicated externalized ML worker consumer with lease heartbeats,
cooperative cancellation polling, crash recovery, and periodic GC.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import time
import uuid
from pathlib import Path
from typing import Any

import structlog

from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.config import Settings, settings
from vaaniflow.exceptions import sanitize_user_error
from vaaniflow.models import JobStatus
from vaaniflow.storage.artifact_store import ArtifactStore
from vaaniflow.utils.logging import redact_sensitive_text
from vaaniflow.worker.gc import ArtifactGC
from vaaniflow.worker.reconciler import CrashReconciler

log = structlog.get_logger(__name__)


def default_worker_id(cfg: Settings | None = None) -> str:
    active = cfg if cfg is not None else settings
    if active.worker_id.strip():
        return active.worker_id.strip()
    return f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


class WorkerRunner:
    """Consumes queued DubbingJobs from SQLite WAL / PostgreSQL with durable leases."""

    def __init__(
        self,
        *,
        job_repo: Any,
        pipeline: Any,
        artifact_store: ArtifactStore,
        app_settings: Settings | None = None,
        worker_id: str | None = None,
    ) -> None:
        self._settings = app_settings if app_settings is not None else settings
        self.job_repo = job_repo
        self.pipeline = pipeline
        self.artifact_store = artifact_store
        self.worker_id = worker_id or default_worker_id(self._settings)
        self.reconciler = CrashReconciler(
            job_repo, max_attempts=self._settings.worker_max_attempts
        )
        self.gc = ArtifactGC(
            job_repo,
            artifact_store,
            retention_seconds=self._settings.artifact_retention_seconds,
            tmp_orphan_max_age_seconds=self._settings.tmp_orphan_max_age_seconds,
        )
        self._stop_event = asyncio.Event()
        self._last_gc_ts: float = 0.0
        self._active_token: CancellationToken | None = None

    def stop(self) -> None:
        """Signal graceful worker shutdown and interrupt active job without user-cancelling it."""
        self._stop_event.set()
        if self._active_token is not None:
            self._active_token.cancel("Worker shutting down", user_requested=False)

    async def startup(self) -> dict[str, list[str]]:
        """Run startup crash reconciliation and initial GC check."""
        reconciled = await self.reconciler.reconcile()
        await self.gc.run_once()
        self._last_gc_ts = time.monotonic()
        return reconciled

    async def _heartbeat_and_cancel_watch(
        self,
        job_id: str,
        token: CancellationToken,
        done_event: asyncio.Event,
    ) -> None:
        interval = max(0.05, float(self._settings.worker_heartbeat_seconds))
        poll_interval = min(interval, 0.25)
        next_heartbeat = time.monotonic() + interval
        lease_seconds = int(self._settings.worker_lease_seconds)

        while not done_event.is_set():
            try:
                await asyncio.wait_for(done_event.wait(), timeout=poll_interval)
                return
            except asyncio.TimeoutError:
                pass

            try:
                if await self.job_repo.is_cancel_requested(job_id):
                    log.info("worker_detected_cancel_request", job_id=job_id, worker_id=self.worker_id)
                    token.cancel("Cancelled by user")
                    return
            except Exception as e:
                log.warning("worker_cancel_poll_failed", job_id=job_id, error=str(e))

            if time.monotonic() >= next_heartbeat:
                try:
                    renewed = await self.job_repo.heartbeat_lease(
                        job_id, self.worker_id, lease_seconds
                    )
                    if renewed is False:
                        cancel_req = await self.job_repo.is_cancel_requested(job_id)
                        if cancel_req:
                            log.info(
                                "worker_detected_cancel_on_heartbeat",
                                job_id=job_id,
                                worker_id=self.worker_id,
                            )
                            token.cancel("Cancelled by user", user_requested=True)
                        else:
                            log.warning(
                                "worker_lease_lost",
                                job_id=job_id,
                                worker_id=self.worker_id,
                            )
                            token.cancel("Worker lease lost", user_requested=False)
                        return
                except Exception as e:
                    log.warning("worker_heartbeat_failed", job_id=job_id, error=str(e))
                next_heartbeat = time.monotonic() + interval

    async def run_once(self) -> bool:
        """
        Attempt to claim and execute a single queued job.
        Returns True if a job was claimed and processed, False if queue was empty.
        """
        job = await self.job_repo.claim_next_job(
            self.worker_id, lease_seconds=int(self._settings.worker_lease_seconds)
        )
        if job is None:
            return False

        token = CancellationToken()
        self._active_token = token
        done_event = asyncio.Event()
        watchdog = asyncio.create_task(
            self._heartbeat_and_cancel_watch(job.job_id, token, done_event)
        )

        input_path = Path(job.input_path) if job.input_path else None
        log.info("worker_claimed_job", job_id=job.job_id, worker_id=self.worker_id, attempt=job.attempt_count)

        try:
            if input_path is None or not input_path.exists():
                raise FileNotFoundError(f"Persisted job input not found for job {job.job_id}")

            output_path = await self.pipeline.run(
                job,
                input_path,
                cancellation_token=token,
                job_repo=self.job_repo,
            )
            if job.status == JobStatus.COMPLETED:
                # Already atomically committed by pipeline.run() under worker_id fencing
                committed = True
            else:
                committed = await self.job_repo.mark_completed_if_not_cancelled(
                    job.job_id,
                    str(output_path),
                    100.0,
                    expected_worker_id=self.worker_id,
                )
            if not committed:
                if await self.job_repo.is_cancel_requested(job.job_id):
                    cancelled_ok = await self.job_repo.mark_cancelled(
                        job.job_id,
                        "Cancelled by user",
                        expected_worker_id=self.worker_id,
                    )
                    if cancelled_ok:
                        self.artifact_store.purge_job(job.job_id)
                        if hasattr(self.job_repo, "delete_job_artifacts"):
                            await self.job_repo.delete_job_artifacts(job.job_id)
                    log.info("worker_job_cancelled_at_commit", job_id=job.job_id)
                else:
                    log.warning(
                        "worker_job_lease_lost_at_commit",
                        job_id=job.job_id,
                        worker_id=self.worker_id,
                    )
            else:
                # Input scratch file is no longer needed once job succeeds
                if input_path.exists() and self.artifact_store.is_contained_path(input_path):
                    self.artifact_store.safe_remove_file(input_path)
                log.info("worker_job_completed", job_id=job.job_id, output=str(output_path))
        except JobCancelledError:
            user_cancelled = token.is_user_cancelled
            if not user_cancelled:
                try:
                    user_cancelled = bool(await self.job_repo.is_cancel_requested(job.job_id))
                except Exception:
                    user_cancelled = False

            if user_cancelled:
                cancelled_ok = await self.job_repo.mark_cancelled(
                    job.job_id,
                    "Cancelled by user",
                    expected_worker_id=self.worker_id,
                )
                if cancelled_ok:
                    self.artifact_store.purge_job(job.job_id)
                    if hasattr(self.job_repo, "delete_job_artifacts"):
                        await self.job_repo.delete_job_artifacts(job.job_id)
                log.info("worker_job_cancelled", job_id=job.job_id)
            else:
                outcome = await self.job_repo.requeue_interrupted(
                    job.job_id,
                    self.worker_id,
                    max_attempts=self._settings.worker_max_attempts,
                    reason=token.reason,
                )
                log.warning(
                    "worker_job_interrupted",
                    job_id=job.job_id,
                    worker_id=self.worker_id,
                    reason=token.reason,
                    outcome=outcome,
                )
        except Exception as e:
            sanitized = sanitize_user_error(e, stage=job.current_stage)
            log.error(
                "worker_job_failed",
                job_id=job.job_id,
                error_type=type(e).__name__,
                error=redact_sensitive_text(str(e)),
            )
            await self.job_repo.mark_failed_if_not_cancelled(
                job.job_id,
                type(e).__name__,
                sanitized,
                expected_worker_id=self.worker_id,
            )
        finally:
            done_event.set()
            watchdog.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog
            self._active_token = None

        return True

    async def run_forever(self) -> None:
        """Main worker loop: reconcile crashes, claim queued jobs, run periodic GC."""
        await self.startup()
        log.info("worker_started", worker_id=self.worker_id)
        poll_interval = max(0.1, float(self._settings.worker_poll_interval_seconds))
        gc_interval = max(10.0, float(self._settings.gc_interval_seconds))

        while not self._stop_event.is_set():
            try:
                processed = await self.run_once()
            except Exception as e:
                log.error(
                    "worker_loop_error",
                    worker_id=self.worker_id,
                    error=redact_sensitive_text(str(e)),
                )
                processed = False

            if time.monotonic() - self._last_gc_ts >= gc_interval:
                try:
                    await self.gc.run_once()
                except Exception as e:
                    log.warning("worker_gc_failed", error=str(e))
                self._last_gc_ts = time.monotonic()

            if not processed and not self._stop_event.is_set():
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=poll_interval)
                except asyncio.TimeoutError:
                    pass

        log.info("worker_stopped", worker_id=self.worker_id)
