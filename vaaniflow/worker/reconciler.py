"""
Startup crash reconciler for expired worker leases.
Recovers orphaned jobs without losing committed stage or segment checkpoints.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import structlog

log = structlog.get_logger(__name__)


class CrashReconciler:
    """Scans and reconciles jobs whose worker leases expired."""

    def __init__(self, job_repo: Any, *, max_attempts: int = 3) -> None:
        self.job_repo = job_repo
        self.max_attempts = max(1, int(max_attempts))

    async def reconcile(self, now: datetime | None = None) -> dict[str, list[str]]:
        """
        Reconcile stale leased jobs:
          - cancel_requested -> CANCELLED
          - attempt_count >= max_attempts -> FAILED
          - otherwise -> QUEUED (resumable from committed checkpoints)
        """
        result = await self.job_repo.recover_stale_leases(
            now=now,
            max_attempts=self.max_attempts,
        )
        if result["requeued"] or result["failed"] or result["cancelled"]:
            log.warning(
                "worker_crash_reconciled",
                requeued=len(result["requeued"]),
                failed=len(result["failed"]),
                cancelled=len(result["cancelled"]),
            )
        return result
