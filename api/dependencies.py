"""
FastAPI composition root and dependency injection container.
All API routes resolve collaborators strictly via Depends(...) from app.state.container.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import structlog
from fastapi import HTTPException, Request

from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.config import Settings, settings
from vaaniflow.cost import CostTracker
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.models_manager import ModelManager
from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
from vaaniflow.repository.sql_job_repository import SQLJobRepository
from vaaniflow.runtime.hardware_profile import HardwareProfile, HardwareProfiler
from vaaniflow.runtime.vram_lease import StageModelLeaseManager
from vaaniflow.storage.artifact_store import ArtifactStore
from vaaniflow.utils.logging import redact_sensitive_text

log = structlog.get_logger(__name__)


@dataclass
class AppContainer:
    """Per-application composition root owned by app.state.container."""

    app_settings: Settings
    db_manager: DatabaseManager
    job_repo: SQLJobRepository
    artifact_store: ArtifactStore
    cache: TranslationCache
    cost_tracker: CostTracker
    pipeline: VaaniFlowPipeline
    hardware_profile: HardwareProfile | None = None
    model_manager: ModelManager | None = None
    lease_manager: StageModelLeaseManager | None = None

    async def init(self) -> None:
        await self.db_manager.init_schema()

    async def close(self) -> None:
        for name, resource in (
            ("pipeline", self.pipeline),
            ("cache", self.cache),
            ("db_manager", self.db_manager),
        ):
            try:
                await resource.close()
            except Exception as e:
                log.warning(
                    "container_close_failed",
                    resource=name,
                    error=redact_sensitive_text(str(e)),
                )


def build_app_container(app_settings: Settings | None = None) -> AppContainer:
    """Build an isolated composition-root container wired with explicit DI."""
    cfg = app_settings if app_settings is not None else settings
    db_manager = DatabaseManager(app_settings=cfg)
    job_repo = SQLJobRepository(db_manager)
    artifact_store = ArtifactStore(data_dir=cfg.data_dir, output_dir=cfg.output_dir)
    cache = TranslationCache()
    tracker = CostTracker.create_isolated()
    hardware_profile = HardwareProfiler.detect(
        override_tier=cfg.hardware_tier,
        vram_budget_override_gb=cfg.vram_budget_gb,
    )
    model_manager = ModelManager(
        manifest_path=cfg.model_manifest_path,
        models_dir=cfg.models_dir,
        offline_mode=bool(cfg.offline_mode),
    )
    lease_manager = StageModelLeaseManager(
        max_vram_gb=hardware_profile.effective_vram_budget_gb,
        gpu_backend=hardware_profile.gpu_backend,
    )
    pipeline = VaaniFlowPipeline(
        deps=PipelineDependencies(
            app_settings=cfg,
            cache=cache,
            job_repo=job_repo,
            cost_tracker=tracker,
            artifact_store=artifact_store,
            hardware_profile=hardware_profile,
            lease_manager=lease_manager,
            model_manager=model_manager,
        )
    )
    return AppContainer(
        app_settings=cfg,
        db_manager=db_manager,
        job_repo=job_repo,
        artifact_store=artifact_store,
        cache=cache,
        cost_tracker=tracker,
        pipeline=pipeline,
        hardware_profile=hardware_profile,
        model_manager=model_manager,
        lease_manager=lease_manager,
    )


def get_or_create_container(app: Any, app_settings: Settings | None = None) -> AppContainer:
    """Return app.state.container, lazily creating one if TestClient skipped lifespan."""
    existing = getattr(app.state, "container", None)
    if isinstance(existing, AppContainer):
        return existing
    cfg = app_settings if app_settings is not None else getattr(app.state, "settings", settings)
    container = build_app_container(cfg)
    app.state.container = container
    return container


def get_settings(request: Request) -> Settings:
    """Dependency: inject application settings."""
    return get_or_create_container(request.app).app_settings


def get_current_principal(request: Request) -> AuthPrincipal:
    """Dependency: return authenticated principal from request state."""
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, AuthPrincipal):
        raise HTTPException(status_code=401, detail="Authentication required")
    return principal


def get_db_manager(request: Request) -> DatabaseManager:
    """Dependency: inject SQLAlchemy async DatabaseManager."""
    return get_or_create_container(request.app).db_manager


def get_job_repo(request: Request) -> SQLJobRepository:
    """Dependency: inject durable SQLJobRepository."""
    return get_or_create_container(request.app).job_repo


def get_artifact_store(request: Request) -> ArtifactStore:
    """Dependency: inject job-scoped ArtifactStore."""
    return get_or_create_container(request.app).artifact_store


def get_cost_tracker(request: Request) -> CostTracker:
    """Dependency: inject per-app CostTracker."""
    return get_or_create_container(request.app).cost_tracker


def get_pipeline(request: Request) -> VaaniFlowPipeline:
    """Dependency: inject the dubbing pipeline."""
    return get_or_create_container(request.app).pipeline


def get_cache(request: Request) -> TranslationCache:
    """Dependency: inject the translation cache."""
    return get_or_create_container(request.app).cache


def get_hardware_profile(request: Request) -> HardwareProfile:
    """Dependency: inject detected HardwareProfile."""
    container = get_or_create_container(request.app)
    if container.hardware_profile is None:
        container.hardware_profile = container.pipeline.hardware_profile
    return container.hardware_profile


def get_model_manager(request: Request) -> ModelManager:
    """Dependency: inject ModelManager."""
    container = get_or_create_container(request.app)
    if container.model_manager is None:
        container.model_manager = container.pipeline.model_manager
    return container.model_manager


def get_lease_manager(request: Request) -> StageModelLeaseManager:
    """Dependency: inject StageModelLeaseManager."""
    container = get_or_create_container(request.app)
    if container.lease_manager is None:
        container.lease_manager = container.pipeline.lease_manager
    return container.lease_manager
