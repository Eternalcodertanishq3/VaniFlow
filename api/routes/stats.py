"""
Cost optimization & stats API route.
"""

from fastapi import APIRouter, Depends

from api.dependencies import get_current_principal
from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.cost import cost_tracker

router = APIRouter()


@router.get("/stats")
async def get_cost_stats(principal: AuthPrincipal = Depends(get_current_principal)):
    """
    Token & Cost Optimization Dashboard.

    Returns real-time metrics on API call savings, cache efficiency,
    and estimated cost reduction.
    """
    return cost_tracker.get_snapshot()
