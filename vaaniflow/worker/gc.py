"""
Retention garbage collector for expired artifacts, orphan temp files, and deleted job workspaces.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import structlog

from vaaniflow.storage.artifact_store import ArtifactStore

log = structlog.get_logger(__name__)


class ArtifactGC:
    """Purges expired DB artifacts, stale *.tmp.* files, and old terminal workspaces."""

    def __init__(
        self,
        job_repo: Any,
        artifact_store: ArtifactStore,
        *,
        retention_seconds: int = 86400 * 7,
        tmp_orphan_max_age_seconds: int = 3600,
    ) -> None:
        self.job_repo = job_repo
        self.artifact_store = artifact_store
        self.retention_seconds = retention_seconds
        self.tmp_orphan_max_age_seconds = tmp_orphan_max_age_seconds

    async def run_once(self, now: datetime | None = None) -> dict[str, int]:
        """Execute a single GC pass and return counts of removed items."""
        expired_artifacts = await self.job_repo.list_expired_artifacts(now=now)
        artifacts_deleted = 0
        for item in expired_artifacts:
            self.artifact_store.safe_remove_file(item["storage_path"])
            await self.job_repo.delete_artifact_record(item["artifact_id"])
            artifacts_deleted += 1

        orphan_temps_deleted = self.artifact_store.cleanup_orphan_temps(
            max_age_seconds=self.tmp_orphan_max_age_seconds
        )

        workspaces_deleted = 0
        if self.retention_seconds > 0 and hasattr(self.job_repo, "list_expired_workspaces"):
            expired_job_ids = await self.job_repo.list_expired_workspaces(
                self.retention_seconds, now=now
            )
            for jid in expired_job_ids:
                ws = self.artifact_store.workspace_dir(jid, create=False)
                art_dir = self.artifact_store.artifact_dir(jid, create=False)
                if ws.exists() or art_dir.exists():
                    workspaces_deleted += self.artifact_store.purge_job(jid)

        summary = {
            "expired_artifacts_deleted": artifacts_deleted,
            "orphan_temps_deleted": orphan_temps_deleted,
            "expired_workspaces_deleted": workspaces_deleted,
        }
        if any(summary.values()):
            log.info("artifact_gc_completed", **summary)
        return summary
