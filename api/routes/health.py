"""
Health check endpoints — public minimal liveness and auth-gated readiness diagnostics.
"""

import asyncio
import shutil
from typing import Any

import structlog
from fastapi import APIRouter, Depends

from api.dependencies import (
    get_current_principal,
    get_db_manager,
    get_hardware_profile,
    get_model_manager,
    get_settings,
)
from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.config import Settings, build_redis_kwargs
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.models_manager import ModelManager
from vaaniflow.runtime.hardware_profile import HardwareProfile
from vaaniflow.utils.logging import redact_sensitive_text

router = APIRouter()
log = structlog.get_logger(__name__)


@router.get("", include_in_schema=False)
@router.get("/")
async def health_check():
    """
    Basic public liveness probe.
    Returns minimal status without leaking environment or dependency metadata.
    """
    return {"status": "ok"}


@router.get("/ready")
async def readiness_check(
    principal: AuthPrincipal = Depends(get_current_principal),
    db_manager: DatabaseManager = Depends(get_db_manager),
    app_settings: Settings = Depends(get_settings),
    hardware_profile: HardwareProfile = Depends(get_hardware_profile),
    model_manager: ModelManager = Depends(get_model_manager),
):
    """
    Auth-gated readiness probe — checks database, ffmpeg, optional Redis cache,
    whisper, offline mode, hardware tier, and models manifest status.
    """
    db_ok = await db_manager.ping()
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    redis_ok = await _check_redis(app_settings)
    whisper_ok: bool = await _check_whisper()
    manifest_status = await asyncio.to_thread(
        _inspect_models_manifest, model_manager, hardware_profile
    )

    checks: dict[str, dict[str, Any]] = {
        "database": {
            "available": db_ok,
            "required": True,
            "backend": "sqlite_wal" if db_manager.is_sqlite else "postgres",
            "note": "Connected" if db_ok else "Database unreachable",
        },
        "ffmpeg": {
            "available": ffmpeg_ok,
            "required": False,
            "note": (
                "Installed and ready"
                if ffmpeg_ok
                else "Not found - WAV-only mode. Install: winget install ffmpeg"
            ),
        },
        "redis": {
            "available": redis_ok,
            "required": False,
            "note": (
                "Connected (optional cache)"
                if redis_ok
                else "Not running - using DB/in-memory cache (jobs remain durable in DB)"
            ),
        },
        "whisper": {
            "available": whisper_ok,
            "required": True,
            "note": "Local transcription model",
        },
        "models_manifest": {
            "available": bool(manifest_status["available"]),
            "required": bool(app_settings.offline_mode),
            "note": (
                f"{manifest_status['installed_count']}/{manifest_status['total_models']} models present "
                f"(tier={hardware_profile.tier.value})"
                if manifest_status["available"]
                else str(manifest_status.get("error", "Manifest unavailable"))
            ),
        },
    }

    all_critical_ready: bool = db_ok and whisper_ok

    supported_formats = [".wav"]
    if ffmpeg_ok:
        supported_formats.extend([".mp3", ".mp4", ".ogg", ".flac", ".m4a", ".webm", ".mkv"])
    else:
        supported_formats.extend([".mp3 (needs ffmpeg)", ".mp4 (needs ffmpeg)"])

    return {
        "status": "ready" if all_critical_ready else "degraded",
        "offline_mode": bool(app_settings.offline_mode),
        "hardware_tier": str(hardware_profile.tier.value),
        "models_manifest": manifest_status,
        "checks": checks,
        "supported_formats": supported_formats,
        "tips": _get_setup_tips(ffmpeg_ok, redis_ok, db_ok),
    }


def _inspect_models_manifest(
    model_manager: ModelManager, hardware_profile: HardwareProfile
) -> dict[str, Any]:
    """Fast non-hashing manifest and local presence inspection for /health/ready."""
    try:
        manifest = model_manager.load_manifest()
        tier_entries = manifest.models_for_tier(hardware_profile.tier.value)
        installed_models: list[str] = []
        for entry in manifest.models:
            model_dir = model_manager.resolve_model_dir(entry.id)
            if all((model_dir / mf.path).is_file() for mf in entry.files):
                installed_models.append(entry.id)
        lock_data = model_manager._read_lock()
        lock_models = (
            sorted(lock_data.get("models", {}).keys())
            if isinstance(lock_data.get("models"), dict)
            else []
        )
        return {
            "available": True,
            "manifest_path": str(model_manager.manifest_path),
            "schema_version": manifest.schema_version,
            "total_models": len(manifest.models),
            "installed_count": len(installed_models),
            "installed_models": installed_models,
            "tier_models": [m.id for m in tier_entries],
            "verified_in_lock": lock_models,
        }
    except Exception as exc:
        return {
            "available": False,
            "manifest_path": str(model_manager.manifest_path),
            "total_models": 0,
            "installed_count": 0,
            "installed_models": [],
            "tier_models": [],
            "verified_in_lock": [],
            "error": redact_sensitive_text(str(exc)),
        }


def _get_setup_tips(has_ffmpeg: bool, has_redis: bool, has_db: bool = True) -> list[str]:
    """Generate actionable setup tips based on missing dependencies."""
    tips = []
    if not has_db:
        tips.append("Check DATABASE_URL / DATA_DIR permissions for SQLite WAL or PostgreSQL.")
    if not has_ffmpeg:
        tips.append(
            "Install ffmpeg for full audio/video support: "
            "winget install ffmpeg  OR  choco install ffmpeg  OR  "
            "download from https://ffmpeg.org/download.html"
        )
    if not has_redis:
        tips.append(
            "Optional: start Redis for distributed translation caching. "
            "Jobs and cost metrics are durably stored in SQLite WAL / PostgreSQL."
        )
    if not tips:
        tips.append("All dependencies are properly configured!")
    return tips


async def _check_redis(app_settings: Settings) -> bool:
    """Check Redis connectivity with a fast timeout."""
    try:
        import redis.asyncio as aioredis

        r = aioredis.from_url(
            app_settings.redis_url,
            socket_connect_timeout=1,
            **build_redis_kwargs(app_settings.redis_url),
        )
        await r.ping()
        await r.close()
        return True
    except Exception as e:
        log.debug("redis_health_check_failed", error=redact_sensitive_text(str(e)))
        return False


async def _check_whisper() -> bool:
    """Check if faster-whisper is importable."""
    import importlib.util

    return importlib.util.find_spec("faster_whisper") is not None
