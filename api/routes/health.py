"""
Health check endpoints — public minimal liveness and auth-gated readiness diagnostics.
"""

import shutil
from typing import Any

import structlog
from fastapi import APIRouter, Depends

from api.dependencies import get_current_principal
from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.config import build_redis_kwargs, settings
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
async def readiness_check(principal: AuthPrincipal = Depends(get_current_principal)):
    """
    Auth-gated readiness probe — checks all dependencies.
    Returns 200 always when authorized, marking available and missing dependencies.
    """
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    redis_ok = await _check_redis()
    whisper_ok: bool = await _check_whisper()

    checks: dict[str, dict[str, Any]] = {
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
                "Connected"
                if redis_ok
                else "Not running - using in-memory fallback (jobs lost on restart)"
            ),
        },
        "whisper": {
            "available": whisper_ok,
            "required": True,
            "note": "Local transcription model",
        },
    }

    all_critical_ready: bool = whisper_ok

    supported_formats = [".wav"]
    if ffmpeg_ok:
        supported_formats.extend([".mp3", ".mp4", ".ogg", ".flac", ".m4a", ".webm", ".mkv"])
    else:
        supported_formats.extend([".mp3 (needs ffmpeg)", ".mp4 (needs ffmpeg)"])

    return {
        "status": "ready" if all_critical_ready else "degraded",
        "checks": checks,
        "supported_formats": supported_formats,
        "tips": _get_setup_tips(ffmpeg_ok, redis_ok),
    }


def _get_setup_tips(has_ffmpeg: bool, has_redis: bool) -> list[str]:
    """Generate actionable setup tips based on missing dependencies."""
    tips = []
    if not has_ffmpeg:
        tips.append(
            "Install ffmpeg for full audio/video support: "
            "winget install ffmpeg  OR  choco install ffmpeg  OR  "
            "download from https://ffmpeg.org/download.html"
        )
    if not has_redis:
        tips.append(
            "Start Redis for persistent job storage: "
            "docker run -d -p 6379:6379 redis:alpine  OR  "
            "install Redis locally. Without Redis, jobs are stored in-memory only."
        )
    if not tips:
        tips.append("All dependencies are properly configured!")
    return tips


async def _check_redis() -> bool:
    """Check Redis connectivity with a fast timeout."""
    try:
        import redis.asyncio as aioredis

        r = aioredis.from_url(
            settings.redis_url,
            socket_connect_timeout=1,
            **build_redis_kwargs(settings.redis_url),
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
