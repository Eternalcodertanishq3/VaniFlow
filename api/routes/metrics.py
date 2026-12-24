"""
Prometheus metrics endpoint.
Exposes /metrics for scraping by Prometheus/Grafana (auth-gated via X-API-Key or METRICS_SCRAPE_TOKEN).
"""

from fastapi import APIRouter, Depends, Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest

from api.dependencies import get_current_principal
from api.middleware.auth_middleware import AuthPrincipal

router = APIRouter()


@router.get("/metrics")
async def metrics(principal: AuthPrincipal = Depends(get_current_principal)):
    """Prometheus metrics endpoint — scrape this with Prometheus."""
    import vaaniflow.metrics  # noqa: F401

    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )
