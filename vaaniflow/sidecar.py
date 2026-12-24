"""
Hardened desktop sidecar entrypoint for Tauri (Windows/macOS/Linux).

Responsibilities:
- Bind FastAPI strictly to loopback (127.0.0.1 / ::1) by default.
- Require or generate a CSPRNG session VAANIFLOW_API_KEY (fail-closed).
- Monitor an optional --parent-pid watchdog so killing/crashing the Tauri shell
  terminates both the API server and embedded worker with zero zombie processes.
- Run a single embedded durable SQLite WAL worker alongside the API unless --no-worker is passed.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import secrets
import signal
import sys
import threading
import time
from collections.abc import Callable

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
TAURI_CORS_ORIGINS = (
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)


def merge_cors_origins(existing: str | None) -> str:
    """Merge configured CORS origins with required Tauri v2 desktop WebView origins."""
    origins: list[str] = []
    for raw in (existing or "").split(","):
        item = raw.strip()
        if item and item != "*" and item not in origins:
            origins.append(item)
    for origin in TAURI_CORS_ORIGINS:
        if origin not in origins:
            origins.append(origin)
    return ",".join(origins)


def is_parent_alive(parent_pid: int) -> bool:
    """Return True if the given parent PID is still alive on Windows or POSIX."""
    if parent_pid <= 0:
        return True
    if sys.platform == "win32":
        synchronize = 0x00100000
        wait_timeout = 0x00000102
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(synchronize, False, int(parent_pid))
        if not handle:
            return False
        try:
            wait_result = kernel32.WaitForSingleObject(handle, 0)
            return wait_result == wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(parent_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def start_parent_watchdog(
    parent_pid: int,
    on_parent_exit: Callable[[], None],
    *,
    poll_interval_seconds: float = 1.0,
    stop_event: threading.Event | None = None,
    alive_checker: Callable[[int], bool] | None = None,
) -> threading.Thread:
    """Spawn a daemon thread that invokes on_parent_exit once parent_pid terminates."""
    checker = alive_checker or is_parent_alive
    event = stop_event or threading.Event()

    def _watch() -> None:
        while not event.is_set():
            if not checker(parent_pid):
                on_parent_exit()
                return
            event.wait(timeout=poll_interval_seconds)

    thread = threading.Thread(
        target=_watch,
        name=f"vaaniflow-parent-watchdog-{parent_pid}",
        daemon=True,
    )
    thread.start()
    return thread


def validate_sidecar_host(host: str, *, allow_non_loopback: bool = False) -> str:
    """Ensure desktop sidecar binds strictly to loopback unless explicitly overridden."""
    normalized = host.strip()
    if not allow_non_loopback and normalized not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind desktop sidecar to non-loopback host {normalized!r}. "
            "Pass --allow-non-loopback only if you explicitly intend network exposure."
        )
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vaaniflow-sidecar",
        description="VaaniFlow hardened loopback API + worker sidecar for Tauri desktop.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=0,
        help="Optional parent desktop process ID to watch for clean exit.",
    )
    parser.add_argument(
        "--no-worker",
        action="store_true",
        help="Run API only without the embedded SQLite WAL background worker thread.",
    )
    parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="Allow binding outside loopback interfaces (not recommended for desktop).",
    )
    parser.add_argument(
        "--emit-ready-json",
        action="store_true",
        help="Print a single JSON readiness line to stdout (without secrets) after config init.",
    )
    return parser


def _run_embedded_worker(app_settings: object, stop_event: threading.Event) -> None:
    """Run the durable worker loop in a dedicated thread inside the sidecar process."""
    import asyncio

    from vaaniflow.cache.redis_cache import TranslationCache
    from vaaniflow.config import Settings, apply_offline_env_guards
    from vaaniflow.cost import CostTracker
    from vaaniflow.db.engine import DatabaseManager
    from vaaniflow.models_manager import ModelManager
    from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
    from vaaniflow.repository.sql_job_repository import SQLJobRepository
    from vaaniflow.runtime.hardware_profile import HardwareProfiler
    from vaaniflow.runtime.vram_lease import StageModelLeaseManager
    from vaaniflow.storage.artifact_store import ArtifactStore
    from vaaniflow.worker.runner import WorkerRunner

    assert isinstance(app_settings, Settings)

    async def _worker_main() -> None:
        apply_offline_env_guards(app_settings)
        db_manager = DatabaseManager(app_settings=app_settings)
        await db_manager.init_schema()
        job_repo = SQLJobRepository(db_manager)
        artifact_store = ArtifactStore(
            data_dir=app_settings.data_dir,
            output_dir=app_settings.output_dir,
        )
        cache = TranslationCache()
        tracker = CostTracker.create_isolated()
        hardware_profile = HardwareProfiler.detect(
            override_tier=app_settings.hardware_tier,
            vram_budget_override_gb=app_settings.vram_budget_gb,
        )
        model_manager = ModelManager(
            manifest_path=app_settings.model_manifest_path,
            models_dir=app_settings.models_dir,
            offline_mode=bool(app_settings.offline_mode),
        )
        lease_manager = StageModelLeaseManager(
            max_vram_gb=hardware_profile.effective_vram_budget_gb,
            gpu_backend=hardware_profile.gpu_backend,
        )
        pipeline = VaaniFlowPipeline(
            deps=PipelineDependencies(
                app_settings=app_settings,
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
            app_settings=app_settings,
        )
        await runner.startup()
        try:
            while not stop_event.is_set():
                processed = await runner.run_once()
                if not processed:
                    await asyncio.sleep(0.5)
        finally:
            runner.stop()
            await pipeline.close()
            await job_repo.close()

    try:
        asyncio.run(_worker_main())
    except Exception as exc:  # pragma: no cover - defensive runtime boundary
        print(f"[vaaniflow-sidecar] embedded worker stopped with error: {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    host = validate_sidecar_host(args.host, allow_non_loopback=args.allow_non_loopback)

    if not os.environ.get("VAANIFLOW_API_KEY"):
        os.environ["VAANIFLOW_API_KEY"] = secrets.token_urlsafe(32)
        if not args.emit_ready_json:
            print(
                "[vaaniflow-sidecar] Generated ephemeral VAANIFLOW_API_KEY for this session.",
                file=sys.stderr,
            )

    os.environ.setdefault("ENVIRONMENT", "development")
    os.environ.setdefault("STRICT_PRIVACY_MODE", "true")
    os.environ["CORS_ORIGINS"] = merge_cors_origins(os.environ.get("CORS_ORIGINS"))

    import json

    import uvicorn

    from api.main import create_app
    from vaaniflow.config import Settings

    app_settings = Settings()
    app = create_app(app_settings)
    config = uvicorn.Config(
        app=app,
        host=host,
        port=args.port,
        log_level=app_settings.log_level.lower(),
        workers=1,
    )
    server = uvicorn.Server(config)

    stop_event = threading.Event()

    def _trigger_shutdown() -> None:
        stop_event.set()
        server.should_exit = True

    def _handle_signal(_signum: int, _frame: object) -> None:
        _trigger_shutdown()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    worker_thread: threading.Thread | None = None
    if not args.no_worker:
        worker_thread = threading.Thread(
            target=_run_embedded_worker,
            args=(app_settings, stop_event),
            name="vaaniflow-sidecar-worker",
            daemon=True,
        )
        worker_thread.start()

    if args.parent_pid > 0:
        start_parent_watchdog(
            args.parent_pid,
            _trigger_shutdown,
            stop_event=stop_event,
        )

    if args.emit_ready_json:
        print(
            json.dumps(
                {
                    "event": "sidecar_starting",
                    "host": host,
                    "port": args.port,
                    "parent_pid": args.parent_pid,
                    "worker_enabled": not args.no_worker,
                    "offline_mode": bool(app_settings.offline_mode),
                    "timestamp": time.time(),
                }
            ),
            flush=True,
        )

    try:
        server.run()
    finally:
        _trigger_shutdown()
        if worker_thread is not None:
            worker_thread.join(timeout=5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
