"""
Cost optimization & stats API route backed by persisted DB cost_events.
"""

from fastapi import APIRouter, Depends

from api.dependencies import get_cost_tracker, get_current_principal, get_job_repo
from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.cost import CostTracker
from vaaniflow.repository.sql_job_repository import SQLJobRepository

router = APIRouter()


@router.get("/stats")
async def get_cost_stats(
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    tracker: CostTracker = Depends(get_cost_tracker),
):
    """
    Token & Cost Optimization Dashboard.

    Returns durable database-persisted metrics scoped to the authenticated tenant,
    surviving API restarts and multi-process worker splits.
    """
    import time

    snap = await job_repo.get_cost_snapshot(tenant_id=principal.tenant_id)
    snap["operations"]["uptime_seconds"] = round(time.time() - tracker.started_at, 0)
    return snap
