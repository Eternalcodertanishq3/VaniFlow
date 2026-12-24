"""
Runtime configuration & offline model manifest management endpoints (`P2-14` / `P2-15`).
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import UUID4, BaseModel, Field

from api.dependencies import (
    get_current_principal,
    get_hardware_profile,
    get_model_manager,
    get_settings,
)
from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.config import Settings
from vaaniflow.models import (
    SupportedLanguage,
    TranscriptionProvider,
    TranslationProvider,
    TTSProvider,
)
from vaaniflow.models_manager import ModelManager
from vaaniflow.runtime.hardware_profile import HardwareProfile
from vaaniflow.utils.logging import redact_sensitive_text

router = APIRouter()
log = structlog.get_logger(__name__)

_LANGUAGE_LABELS: dict[SupportedLanguage, dict[str, str]] = {
    SupportedLanguage.AUTO: {"code": "auto", "name": "Auto-detect", "native": "Auto"},
    SupportedLanguage.ENGLISH: {"code": "en", "name": "English", "native": "English"},
    SupportedLanguage.HINDI: {"code": "hi", "name": "Hindi", "native": "हिन्दी"},
    SupportedLanguage.BENGALI: {"code": "bn", "name": "Bengali", "native": "বাংলা"},
    SupportedLanguage.TELUGU: {"code": "te", "name": "Telugu", "native": "తెలుగు"},
    SupportedLanguage.MARATHI: {"code": "mr", "name": "Marathi", "native": "मराठी"},
    SupportedLanguage.TAMIL: {"code": "ta", "name": "Tamil", "native": "தமிழ்"},
    SupportedLanguage.GUJARATI: {"code": "gu", "name": "Gujarati", "native": "ગુજરાતી"},
    SupportedLanguage.KANNADA: {"code": "kn", "name": "Kannada", "native": "ಕನ್ನಡ"},
    SupportedLanguage.MALAYALAM: {"code": "ml", "name": "Malayalam", "native": "മലയാളം"},
    SupportedLanguage.PUNJABI: {"code": "pa", "name": "Punjabi", "native": "ਪੰਜਾਬੀ"},
    SupportedLanguage.ODIA: {"code": "or", "name": "Odia", "native": "ଓଡ଼ିଆ"},
}

_MAX_PULL_TASKS = 32
_pull_lock = threading.Lock()


class ModelPullRequest(BaseModel):
    """Request payload for POST /models/pull."""

    model_ids: list[str] | None = Field(default=None, max_length=20)
    tier: str | None = Field(default=None, pattern=r"^(tier1|tier2|tier3)$")


def _get_pull_registry(request: Request) -> dict[str, dict[str, Any]]:
    registry = getattr(request.app.state, "model_pulls", None)
    if not isinstance(registry, dict):
        registry = {}
        request.app.state.model_pulls = registry
    return registry


def _build_models_status(
    model_manager: ModelManager,
    hardware_profile: HardwareProfile,
    app_settings: Settings,
) -> dict[str, Any]:
    try:
        manifest = model_manager.load_manifest()
    except Exception as exc:
        log.warning("models_manifest_load_failed", error=redact_sensitive_text(str(exc)))
        return {
            "available": False,
            "offline_mode": bool(app_settings.offline_mode),
            "hardware": {
                "tier": str(hardware_profile.tier.value),
                "cpu_count": hardware_profile.cpu_count,
                "ram_gb": hardware_profile.ram_gb,
                "gpu_backend": hardware_profile.gpu_backend,
                "vram_gb": hardware_profile.vram_gb,
                "free_disk_gb": hardware_profile.free_disk_gb,
                "effective_vram_budget_gb": hardware_profile.effective_vram_budget_gb,
            },
            "models": [],
            "installed_count": 0,
            "total_models": 0,
            "error": redact_sensitive_text(str(exc)),
        }

    lock_data = model_manager._read_lock()
    lock_models = (
        lock_data.get("models", {}) if isinstance(lock_data.get("models"), dict) else {}
    )
    current_tier = str(hardware_profile.tier.value)

    models_out: list[dict[str, Any]] = []
    installed_count = 0
    for entry in manifest.models:
        model_dir = model_manager.resolve_model_dir(entry.id)
        installed_files = sum(1 for mf in entry.files if (model_dir / mf.path).is_file())
        total_files = len(entry.files)
        installed = total_files > 0 and installed_files == total_files
        if installed:
            installed_count += 1
        lock_entry = lock_models.get(entry.id)
        verified_in_lock = isinstance(lock_entry, dict) and (
            lock_entry.get("revision") == entry.revision
        )
        total_bytes = sum(int(mf.bytes) for mf in entry.files)
        models_out.append(
            {
                "id": entry.id,
                "role": entry.role,
                "format": entry.format,
                "license_spdx": entry.license_spdx,
                "commercial_safe": bool(entry.commercial_safe),
                "tiers": list(entry.tier),
                "recommended_for_tier": current_tier in entry.tier,
                "languages": list(entry.languages),
                "min_vram_gb": float(entry.min_vram_gb),
                "min_ram_gb": float(entry.min_ram_gb),
                "total_bytes": total_bytes,
                "file_count": total_files,
                "installed_files": installed_files,
                "installed": installed,
                "verified_in_lock": verified_in_lock,
                "gated": bool(entry.gated),
                "repo_id": entry.repo_id,
                "revision": entry.revision,
            }
        )

    return {
        "available": True,
        "offline_mode": bool(app_settings.offline_mode),
        "schema_version": manifest.schema_version,
        "hardware": {
            "tier": current_tier,
            "cpu_count": hardware_profile.cpu_count,
            "ram_gb": hardware_profile.ram_gb,
            "gpu_backend": hardware_profile.gpu_backend,
            "vram_gb": hardware_profile.vram_gb,
            "free_disk_gb": hardware_profile.free_disk_gb,
            "effective_vram_budget_gb": hardware_profile.effective_vram_budget_gb,
            "whisper_model_size": hardware_profile.whisper_model_size,
            "whisper_compute_type": hardware_profile.whisper_compute_type,
            "indictrans2_variant": hardware_profile.indictrans2_variant,
            "tts_default_provider": hardware_profile.tts_default_provider,
        },
        "models": models_out,
        "installed_count": installed_count,
        "total_models": len(models_out),
    }


@router.get("/config")
async def get_runtime_config(
    principal: AuthPrincipal = Depends(get_current_principal),
    app_settings: Settings = Depends(get_settings),
    hardware_profile: HardwareProfile = Depends(get_hardware_profile),
):
    """Return truthful UI configuration synced with backend settings and supported languages."""
    allowed_formats = [
        ext.strip().lower()
        for ext in app_settings.allowed_upload_formats.split(",")
        if ext.strip()
    ]
    return {
        "version": "2.0.0",
        "offline_mode": bool(app_settings.offline_mode),
        "strict_privacy_mode": bool(app_settings.strict_privacy_mode),
        "allow_unauthenticated_consumer_fallback": bool(
            app_settings.allow_unauthenticated_consumer_fallback
        ),
        "max_upload_size_mb": int(app_settings.max_upload_size_mb),
        "allowed_upload_formats": allowed_formats,
        "hardware_tier": str(hardware_profile.tier.value),
        "is_admin": bool(principal.is_admin),
        "supported_languages": [_LANGUAGE_LABELS[lang] for lang in SupportedLanguage],
        "indic_language_count": len(SupportedLanguage) - 2,  # exclude AUTO and ENGLISH
        "tts_providers": [p.value for p in TTSProvider],
        "translation_providers": [p.value for p in TranslationProvider],
        "transcription_providers": [p.value for p in TranscriptionProvider],
        "cloud_keys_configured": {
            "sarvam": bool(app_settings.sarvam_api_key.strip()),
            "elevenlabs": bool(app_settings.elevenlabs_api_key.strip()),
            "google_translate": bool(app_settings.google_translate_api_key.strip()),
            "assemblyai": bool(app_settings.assemblyai_api_key.strip()),
        },
        "subtitle_max_chars_per_line": int(app_settings.subtitle_max_chars_per_line),
        "subtitle_max_lines": int(app_settings.subtitle_max_lines),
    }


@router.get("/models/status")
async def get_models_status(
    request: Request,
    principal: AuthPrincipal = Depends(get_current_principal),
    model_manager: ModelManager = Depends(get_model_manager),
    hardware_profile: HardwareProfile = Depends(get_hardware_profile),
    app_settings: Settings = Depends(get_settings),
):
    """Return hardware tier detection and offline manifest installation/verification status."""
    status = await asyncio.to_thread(
        _build_models_status, model_manager, hardware_profile, app_settings
    )
    registry = _get_pull_registry(request)
    with _pull_lock:
        recent_pulls = list(registry.values())[-10:]
    status["recent_pulls"] = recent_pulls
    return status


@router.post("/models/pull", status_code=202)
async def pull_models(
    payload: ModelPullRequest,
    request: Request,
    principal: AuthPrincipal = Depends(get_current_principal),
    model_manager: ModelManager = Depends(get_model_manager),
    hardware_profile: HardwareProfile = Depends(get_hardware_profile),
    app_settings: Settings = Depends(get_settings),
):
    """Queue an asynchronous allowlisted model pull from models/manifest.json (admin + online only)."""
    if not principal.is_admin:
        raise HTTPException(status_code=403, detail="Admin privileges required to pull models")
    if app_settings.offline_mode:
        raise HTTPException(
            status_code=400,
            detail="Cannot pull models while OFFLINE_MODE=true. Import an offline bundle instead.",
        )

    try:
        manifest = await asyncio.to_thread(model_manager.load_manifest)
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Model manifest unavailable: {redact_sensitive_text(str(exc))}"
        ) from exc

    known_ids = {m.id for m in manifest.models}
    requested_ids: list[str] | None = None
    if payload.model_ids is not None:
        cleaned = [mid.strip() for mid in payload.model_ids if mid.strip()]
        if not cleaned:
            raise HTTPException(status_code=422, detail="model_ids cannot be empty")
        unknown = [mid for mid in cleaned if mid not in known_ids]
        if unknown:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model id(s): {', '.join(unknown[:5])}",
            )
        requested_ids = cleaned

    chosen_tier = payload.tier or str(hardware_profile.tier.value)
    pull_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    task_record: dict[str, Any] = {
        "pull_id": pull_id,
        "status": "queued",
        "tier": chosen_tier,
        "model_ids": requested_ids,
        "started_at": now_iso,
        "completed_at": None,
        "pulled_count": 0,
        "error": None,
    }

    registry = _get_pull_registry(request)
    with _pull_lock:
        if len(registry) >= _MAX_PULL_TASKS:
            oldest_key = next(iter(registry))
            registry.pop(oldest_key, None)
        registry[pull_id] = task_record

    async def _run_pull() -> None:
        with _pull_lock:
            task_record["status"] = "running"
        try:
            pulled_dirs = await asyncio.to_thread(
                model_manager.pull,
                tier=chosen_tier,
                model_ids=requested_ids,
            )
            with _pull_lock:
                task_record["status"] = "completed"
                task_record["pulled_count"] = len(pulled_dirs)
                task_record["completed_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            log.warning(
                "model_pull_failed",
                pull_id=pull_id,
                error=redact_sensitive_text(str(exc)),
            )
            with _pull_lock:
                task_record["status"] = "failed"
                task_record["error"] = redact_sensitive_text(str(exc))[:300]
                task_record["completed_at"] = datetime.now(timezone.utc).isoformat()

    task = asyncio.create_task(_run_pull())
    active_tasks: set[asyncio.Task[None]] | None = getattr(
        request.app.state, "model_pull_tasks", None
    )
    if not isinstance(active_tasks, set):
        active_tasks = set()
        request.app.state.model_pull_tasks = active_tasks
    active_tasks.add(task)
    task.add_done_callback(active_tasks.discard)
    return task_record


@router.get("/models/pull/{pull_id}")
async def get_model_pull_status(
    pull_id: UUID4,
    request: Request,
    principal: AuthPrincipal = Depends(get_current_principal),
):
    """Fetch progress/result for an asynchronous model pull task."""
    pull_id_str = str(pull_id)
    registry = _get_pull_registry(request)
    with _pull_lock:
        record = registry.get(pull_id_str)
        if record is None:
            raise HTTPException(status_code=404, detail="Model pull task not found")
        return dict(record)
