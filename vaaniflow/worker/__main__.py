"""Entrypoint for `python -m vaaniflow.worker`."""

from __future__ import annotations

import asyncio
import signal

import structlog

from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.config import apply_offline_env_guards, settings
from vaaniflow.cost import CostTracker
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.models_manager import ModelManager
from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
from vaaniflow.repository.sql_job_repository import SQLJobRepository
from vaaniflow.runtime.hardware_profile import HardwareProfiler
from vaaniflow.runtime.vram_lease import StageModelLeaseManager
from vaaniflow.storage.artifact_store import ArtifactStore
from vaaniflow.utils.logging import setup_logging
from vaaniflow.worker.runner import WorkerRunner

log = structlog.get_logger(__name__)


async def _run_worker() -> None:
    setup_logging(settings.log_level)
    apply_offline_env_guards(settings)
    db_manager = DatabaseManager(app_settings=settings)
    await db_manager.init_schema()

    job_repo = SQLJobRepository(db_manager)
    artifact_store = ArtifactStore(data_dir=settings.data_dir, output_dir=settings.output_dir)
    cache = TranslationCache()
    tracker = CostTracker.create_isolated()
    hardware_profile = HardwareProfiler.detect(
        override_tier=settings.hardware_tier,
        vram_budget_override_gb=settings.vram_budget_gb,
    )
    model_manager = ModelManager(
        manifest_path=settings.model_manifest_path,
        models_dir=settings.models_dir,
        offline_mode=bool(settings.offline_mode),
    )
    lease_manager = StageModelLeaseManager(
        max_vram_gb=hardware_profile.effective_vram_budget_gb,
        gpu_backend=hardware_profile.gpu_backend,
    )
    pipeline = VaaniFlowPipeline(
        deps=PipelineDependencies(
            app_settings=settings,
            cache=cache,
            job_repo=job_repo,
            cost_tracker=tracker,
            artifact_store=artifact_store,
            hardware_profile=hardware_profile,
            lease_manager=lease_manager,
            model_manager=model_manager,
        )
    )
    runner = WorkerRunner(
        job_repo=job_repo,
        pipeline=pipeline,
        artifact_store=artifact_store,
        app_settings=settings,
    )

    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                loop.add_signal_handler(sig, runner.stop)
            except NotImplementedError:
                # Windows event loops may not support add_signal_handler; schedule safely onto loop
                signal.signal(sig, lambda _s, _f: loop.call_soon_threadsafe(runner.stop))

    try:
        await runner.run_forever()
    finally:
        await pipeline.close()
        await job_repo.close()


def main() -> None:
    asyncio.run(_run_worker())


if __name__ == "__main__":
    main()
