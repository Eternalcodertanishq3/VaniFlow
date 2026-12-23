"""
Dubbing job API endpoints backed by durable SQLite WAL / PostgreSQL persistence,
DI composition root, BOLA ownership checks, UUIDv4 validation, path containment,
and cooperative cancellation (executed by the externalized ML worker process).
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import UUID4, AfterValidator, ValidationError

from api.dependencies import (
    get_artifact_store,
    get_current_principal,
    get_job_repo,
    get_settings,
)
from api.middleware.auth_middleware import AuthPrincipal
from api.middleware.rate_limit import job_submission_limiter
from api.middleware.upload_validation import stream_upload_to_file
from vaaniflow.config import Settings
from vaaniflow.models import (
    CLONING_TTS_PROVIDERS,
    VOICE_ID_PATTERN,
    DubbingJob,
    DubbingJobConfig,
    DubbingJobResponse,
    JobStatus,
    SpeakerProfile,
    SpeakerUpdateRequest,
    SupportedLanguage,
    TranscriptionProvider,
    TranslationProvider,
    TTSProvider,
)
from vaaniflow.repository.sql_job_repository import SQLJobRepository
from vaaniflow.storage.artifact_store import ArtifactStore

router = APIRouter()
log = structlog.get_logger(__name__)


def _validate_voice_id_param(v: str | None) -> str | None:
    if v is None or v == "":
        return None
    if not VOICE_ID_PATTERN.fullmatch(v):
        raise ValueError("voice_id must match ^[A-Za-z0-9_-]{1,64}$")
    return v


VoiceIdForm = Annotated[str | None, Form(), AfterValidator(_validate_voice_id_param)]


def _enforce_job_ownership(
    job: DubbingJob | None,
    principal: AuthPrincipal,
    not_found_detail: str,
) -> DubbingJob:
    if job is None:
        raise HTTPException(status_code=404, detail=not_found_detail)
    if job.tenant_id != principal.tenant_id or job.owner_id != principal.user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    return job


@router.post("/", response_model=DubbingJobResponse, status_code=202)
async def create_dubbing_job(
    request: Request,
    file: UploadFile = File(...),
    target_language: SupportedLanguage = Form(...),
    source_language: SupportedLanguage = Form(default=SupportedLanguage.AUTO),
    tts_provider: TTSProvider | None = Form(default=None),
    translation_provider: TranslationProvider | None = Form(default=None),
    transcription_provider: TranscriptionProvider | None = Form(default=None),
    voice_id: VoiceIdForm = None,
    speaker_gender: Literal["Male", "Female"] = Form(default="Male"),
    translation_mode: Literal["formal", "informal"] = Form(default="formal"),
    loudness: float = Form(default=1.5, ge=0.5, le=2.5),
    preserve_ambient: bool = Form(default=True),
    preserve_timing: bool = Form(default=True),
    burn_subtitles: bool = Form(default=False),
    enable_diarization: bool = Form(default=True),
    speaker_voice_map: str | None = Form(default=None),
    glossary: str | None = Form(default=None),
    enable_voice_cloning: bool = Form(default=False),
    clone_consent_attested: bool = Form(default=False),
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    app_settings: Settings = Depends(get_settings),
):
    """
    Create and durably enqueue a new dubbing job.
    Persists input atomically to job-scoped workspace storage with status=QUEUED;
    processing is performed asynchronously by `python -m vaaniflow.worker`.
    """
    client_ip = request.client.host if request.client else "unknown"
    rate_key = f"{principal.tenant_id}:{client_ip}"
    allowed, retry_after = job_submission_limiter.check_and_consume(
        key=rate_key,
        limit=app_settings.rate_limit_jobs_per_minute,
        window_seconds=60.0,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )

    tenant_active = await job_repo.count_active_jobs(tenant_id=principal.tenant_id)
    if tenant_active >= app_settings.max_concurrent_jobs_per_tenant:
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent jobs",
            headers={"Retry-After": "5"},
        )

    global_active = await job_repo.count_active_jobs()
    if global_active >= app_settings.max_concurrent_jobs_global:
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent jobs",
            headers={"Retry-After": "5"},
        )

    if tts_provider == TTSProvider.GTTS and (
        app_settings.strict_privacy_mode or not app_settings.allow_unauthenticated_consumer_fallback
    ):
        raise HTTPException(
            status_code=400,
            detail="gTTS consumer endpoint is blocked by STRICT_PRIVACY_MODE",
        )

    if app_settings.offline_mode:
        if tts_provider in {TTSProvider.SARVAM, TTSProvider.ELEVENLABS, TTSProvider.GTTS}:
            raise HTTPException(
                status_code=400,
                detail=f"Cloud/consumer TTS provider '{tts_provider.value}' is blocked while OFFLINE_MODE=true",
            )
        if translation_provider in {TranslationProvider.SARVAM, TranslationProvider.GOOGLE}:
            raise HTTPException(
                status_code=400,
                detail=f"Cloud translation provider '{translation_provider.value}' is blocked while OFFLINE_MODE=true",
            )
        if transcription_provider == TranscriptionProvider.ASSEMBLY:
            raise HTTPException(
                status_code=400,
                detail="Cloud transcription provider 'assemblyai' is blocked while OFFLINE_MODE=true",
            )

    if (enable_voice_cloning or tts_provider in CLONING_TTS_PROVIDERS) and not clone_consent_attested:
        raise HTTPException(
            status_code=400,
            detail="Zero-shot voice cloning requires explicit clone_consent_attested=true",
        )

    parsed_speaker_voice_map: dict[str, str] = {}
    if speaker_voice_map:
        try:
            raw_map = json.loads(speaker_voice_map)
            if not isinstance(raw_map, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in raw_map.items()
            ):
                raise ValueError("speaker_voice_map must be a JSON object of string->string")
            parsed_speaker_voice_map = raw_map
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid speaker_voice_map JSON: {exc}"
            ) from exc

    parsed_glossary: dict[str, str] = {}
    if glossary:
        try:
            raw_gloss = json.loads(glossary)
            if not isinstance(raw_gloss, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in raw_gloss.items()
            ):
                raise ValueError("glossary must be a JSON object of string->string")
            parsed_glossary = raw_gloss
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid glossary JSON: {exc}"
            ) from exc

    # Stream upload directly to job-scoped disk workspace (zero full-file RAM buffering)
    staging_dir = artifact_store.workspaces_dir / "_incoming"
    tmp_upload_path, input_sha256, upload_size_bytes, suffix = await stream_upload_to_file(
        file,
        staging_dir,
        chunk_timeout=app_settings.upload_chunk_timeout_seconds,
        max_bytes=app_settings.max_upload_size_mb * 1024 * 1024,
    )

    try:
        chosen_tts_provider = (
            tts_provider
            if tts_provider is not None
            else (TTSProvider.INDIC_PARLER if app_settings.offline_mode else TTSProvider.SARVAM)
        )
        chosen_transcription_provider = (
            transcription_provider
            if transcription_provider is not None
            else (
                TranscriptionProvider.INDIC_CONFORMER
                if source_language == SupportedLanguage.ODIA
                else TranscriptionProvider.WHISPER
            )
        )

        chosen_translation_provider = translation_provider
        if chosen_translation_provider is None:
            if app_settings.offline_mode:
                chosen_translation_provider = TranslationProvider.INDICTRANS2
            elif (
                chosen_tts_provider == TTSProvider.SARVAM
                or not app_settings.google_translate_api_key
            ):
                chosen_translation_provider = TranslationProvider.SARVAM
            else:
                chosen_translation_provider = TranslationProvider.GOOGLE

        try:
            config = DubbingJobConfig(
                source_language=source_language,
                target_language=target_language,
                tts_provider=chosen_tts_provider,
                translation_provider=chosen_translation_provider,
                transcription_provider=chosen_transcription_provider,
                voice_id=voice_id,
                speaker_gender=speaker_gender,
                translation_mode=translation_mode,
                loudness=loudness,
                burn_subtitles=burn_subtitles,
                preserve_ambient=preserve_ambient,
                preserve_timing=preserve_timing,
                enable_diarization=enable_diarization,
                speaker_voice_map=parsed_speaker_voice_map,
                glossary=parsed_glossary,
                enable_voice_cloning=enable_voice_cloning,
                clone_consent_attested=clone_consent_attested,
                max_retries=app_settings.max_retries,
                timeout_seconds=app_settings.provider_timeout_seconds,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="Invalid job configuration") from exc

        job = DubbingJob(
            status=JobStatus.QUEUED,
            config=config,
            owner_id=principal.user_id,
            tenant_id=principal.tenant_id,
        )

        input_path = await asyncio.to_thread(
            artifact_store.commit_input_file, job.job_id, tmp_upload_path, suffix
        )
    except BaseException:
        tmp_upload_path.unlink(missing_ok=True)
        raise
    job.input_path = str(input_path)
    job.input_sha256 = input_sha256

    try:
        await job_repo.save(job)
    except Exception:
        await asyncio.to_thread(artifact_store.purge_job, job.job_id)
        raise
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=app_settings.artifact_retention_seconds)
        if app_settings.artifact_retention_seconds > 0
        else None
    )
    await job_repo.register_artifact(
        job_id=job.job_id,
        kind="input",
        storage_path=str(input_path),
        sha256=input_sha256,
        size_bytes=upload_size_bytes,
        expires_at=expires_at,
    )

    log.info(
        "job_queued",
        job_id=job.job_id,
        owner_id=principal.user_id,
        tenant_id=principal.tenant_id,
        target_lang=target_language,
        size_bytes=upload_size_bytes,
        speaker_gender=speaker_gender,
        translation_mode=translation_mode,
    )

    return DubbingJobResponse(
        job_id=job.job_id,
        status=job.status,
        progress_pct=job.progress_pct,
    )


@router.get("/{job_id}", response_model=DubbingJobResponse)
async def get_job_status(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """Get current status and progress of a dubbing job."""
    job_id_str = str(job_id)
    job = _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )

    return DubbingJobResponse(
        job_id=job.job_id,
        status=job.status,
        progress_pct=job.progress_pct,
        output_url=f"/jobs/{job_id_str}/download" if job.status == JobStatus.COMPLETED else None,
        error=job.error_message,
    )


@router.delete("/{job_id}")
async def cancel_job(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
):
    """
    Request cooperative cancellation for a queued or running dubbing job.
    Queued/pending jobs transition immediately to CANCELLED and purge files;
    in-flight jobs transition to CANCELLING so the worker terminates subprocesses cleanly.
    """
    job_id_str = str(job_id)
    job = _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )

    terminal_statuses = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
    if job.status in terminal_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"Job already finished with status: {job.status}",
        )

    previous_status = job.status
    updated = await job_repo.request_cancel(job_id_str, reason="Cancelled by user")
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id_str} not found")

    if updated.status == JobStatus.CANCELLED:
        await asyncio.to_thread(artifact_store.purge_job, job_id_str)
        if hasattr(job_repo, "delete_job_artifacts"):
            await job_repo.delete_job_artifacts(job_id_str)

    log.info(
        "job_cancel_requested",
        job_id=job_id_str,
        previous_status=previous_status,
        new_status=updated.status,
    )

    return {
        "job_id": job_id_str,
        "status": updated.status,
        "message": "Job cancelled successfully",
    }


@router.get("/{job_id}/download")
async def download_result(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    app_settings: Settings = Depends(get_settings),
):
    """Download completed dubbed audio/video file within managed storage containment."""
    job_id_str = str(job_id)
    job = _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        "Job not found",
    )
    if job.status != JobStatus.COMPLETED:
        raise HTTPException(status_code=400, detail=f"Job not completed. Status: {job.status}")
    if not job.output_path:
        raise HTTPException(status_code=404, detail="Output file not found")

    output_root = Path(app_settings.output_dir).resolve()
    artifacts_root = artifact_store.artifacts_dir.resolve()
    resolved_output = Path(job.output_path).resolve()
    if not (
        resolved_output.is_relative_to(output_root)
        or resolved_output.is_relative_to(artifacts_root)
    ):
        raise HTTPException(status_code=403, detail="Access denied")
    if not resolved_output.exists() or not resolved_output.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")

    ext = resolved_output.suffix.lower() or ".wav"
    media_types = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
        ".mov": "video/quicktime",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".flac": "audio/flac",
    }
    media_type = media_types.get(ext, "application/octet-stream")

    return FileResponse(
        str(resolved_output),
        media_type=media_type,
        filename=f"dubbed_{job_id_str}{ext}",
    )


@router.get("/{job_id}/subtitles/{format}")
async def download_subtitles(
    job_id: UUID4,
    format: str,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    app_settings: Settings = Depends(get_settings),
):
    """Download SRT or VTT subtitles. format: 'srt' or 'vtt'"""
    job_id_str = str(job_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        "Job not found",
    )
    if format not in ("srt", "vtt"):
        raise HTTPException(status_code=400, detail="Format must be 'srt' or 'vtt'")

    output_root = Path(app_settings.output_dir).resolve()
    artifacts_root = artifact_store.artifacts_dir.resolve()
    subtitle_path: Path | None = None

    artifacts = await job_repo.get_artifacts(job_id_str, kind=format)
    if artifacts:
        candidate = Path(artifacts[-1]["storage_path"]).resolve()
        if not (
            candidate.is_relative_to(output_root)
            or candidate.is_relative_to(artifacts_root)
        ):
            raise HTTPException(status_code=403, detail="Access denied")
        if candidate.exists() and candidate.is_file():
            subtitle_path = candidate

    if subtitle_path is None:
        candidate = (output_root / f"{job_id_str}.{format}").resolve()
        if not candidate.is_relative_to(output_root):
            raise HTTPException(status_code=403, detail="Access denied")
        if not candidate.exists() or not candidate.is_file():
            raise HTTPException(status_code=404, detail=f"{format.upper()} file not found")
        subtitle_path = candidate

    media_type = "text/srt" if format == "srt" else "text/vtt"
    return FileResponse(str(subtitle_path), media_type=media_type, filename=f"{job_id_str}.{format}")


@router.get("/{job_id}/speakers", response_model=list[SpeakerProfile])
async def list_job_speakers(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """List diarized SpeakerProfiles and current voice castings for a job."""
    job_id_str = str(job_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    return await job_repo.get_speakers(job_id_str)


@router.patch("/{job_id}/speakers/{speaker_id}", response_model=SpeakerProfile)
async def update_job_speaker(
    job_id: UUID4,
    speaker_id: str,
    payload: SpeakerUpdateRequest,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """Override display name, gender, target_voice_id, or consent metadata for a speaker."""
    job_id_str = str(job_id)
    if not VOICE_ID_PATTERN.fullmatch(speaker_id):
        raise HTTPException(status_code=422, detail="Invalid speaker_id format")
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    existing = await job_repo.get_speaker(job_id_str, speaker_id)
    if existing is None:
        raise HTTPException(
            status_code=404,
            detail=f"Speaker {speaker_id} not found for job {job_id_str}",
        )
    validated_ref_artifact_id: str | None = None
    if payload.clone_reference_artifact_id is not None:
        ref_id = payload.clone_reference_artifact_id.strip()
        if ref_id:
            job_artifacts = await job_repo.get_artifacts(job_id_str)
            if not any(a.get("artifact_id") == ref_id for a in job_artifacts):
                raise HTTPException(
                    status_code=404,
                    detail=f"Artifact {ref_id} not found for job {job_id_str}",
                )
            validated_ref_artifact_id = ref_id
    update_kwargs: dict[str, Any] = {
        "display_name": payload.display_name,
        "detected_gender": payload.detected_gender,
        "clone_consent_attested": payload.clone_consent_attested,
    }
    if "clone_reference_artifact_id" in payload.model_fields_set:
        update_kwargs["clone_reference_artifact_id"] = validated_ref_artifact_id
        update_kwargs["clone_reference_artifact_id_set"] = True
    if "target_voice_id" in payload.model_fields_set:
        update_kwargs["target_voice_id"] = payload.target_voice_id
        update_kwargs["target_voice_id_set"] = True
    updated = await job_repo.update_speaker(job_id_str, speaker_id, **update_kwargs)
    if updated is None:
        raise HTTPException(
            status_code=404,
            detail=f"Speaker {speaker_id} not found for job {job_id_str}",
        )
    return updated


@router.get("/", response_model=list[DubbingJobResponse])
async def list_jobs(
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """List dubbing jobs owned by the authenticated caller."""
    jobs = await job_repo.list_by_owner(principal.user_id, principal.tenant_id)
    return [
        DubbingJobResponse(
            job_id=job.job_id,
            status=job.status,
            progress_pct=job.progress_pct,
            output_url=f"/jobs/{job.job_id}/download"
            if job.status == JobStatus.COMPLETED
            else None,
            error=job.error_message,
        )
        for job in jobs
    ]
