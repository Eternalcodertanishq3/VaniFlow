"""
Dubbing job API endpoints with authentication, BOLA ownership checks,
UUIDv4 path validation, FileResponse path containment, and rate/concurrency limits.
"""

import asyncio
import tempfile
from pathlib import Path
from typing import Annotated, Literal

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import UUID4, AfterValidator, ValidationError

from api.dependencies import get_current_principal
from api.middleware.auth_middleware import AuthPrincipal
from api.middleware.rate_limit import job_submission_limiter
from api.middleware.upload_validation import detect_canonical_extension, validate_upload
from vaaniflow.config import settings
from vaaniflow.exceptions import sanitize_user_error
from vaaniflow.models import (
    VOICE_ID_PATTERN,
    DubbingJob,
    DubbingJobConfig,
    DubbingJobResponse,
    JobStatus,
    SupportedLanguage,
    TranslationProvider,
    TTSProvider,
)
from vaaniflow.pipeline import VaaniFlowPipeline
from vaaniflow.repository.job_repository import DubbingJobRepository
from vaaniflow.utils.logging import redact_sensitive_text

router = APIRouter()
log = structlog.get_logger(__name__)
pipeline = VaaniFlowPipeline()
job_repo = DubbingJobRepository()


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
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_language: SupportedLanguage = Form(...),
    source_language: SupportedLanguage = Form(default=SupportedLanguage.AUTO),
    tts_provider: TTSProvider = Form(default=TTSProvider.SARVAM),
    translation_provider: TranslationProvider | None = Form(default=None),
    voice_id: VoiceIdForm = None,
    speaker_gender: Literal["Male", "Female"] = Form(default="Male"),
    translation_mode: Literal["formal", "informal"] = Form(default="formal"),
    loudness: float = Form(default=1.5, ge=0.5, le=3.0),
    preserve_ambient: bool = Form(default=True),
    principal: AuthPrincipal = Depends(get_current_principal),
):
    """
    Create a new dubbing job.
    Accepts audio/video file + target language config.
    Returns job_id immediately; processing happens in background.
    """
    client_ip = request.client.host if request.client else "unknown"
    rate_key = f"{principal.tenant_id}:{client_ip}"
    allowed, retry_after = job_submission_limiter.check_and_consume(
        key=rate_key,
        limit=settings.rate_limit_jobs_per_minute,
        window_seconds=60.0,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(retry_after)},
        )

    tenant_active = await job_repo.count_active_jobs(tenant_id=principal.tenant_id)
    if tenant_active >= settings.max_concurrent_jobs_per_tenant:
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent jobs",
            headers={"Retry-After": "5"},
        )

    global_active = await job_repo.count_active_jobs()
    if global_active >= settings.max_concurrent_jobs_global:
        raise HTTPException(
            status_code=429,
            detail="Too many concurrent jobs",
            headers={"Retry-After": "5"},
        )

    if tts_provider == TTSProvider.GTTS and (
        settings.strict_privacy_mode or not settings.allow_unauthenticated_consumer_fallback
    ):
        raise HTTPException(
            status_code=400,
            detail="gTTS consumer endpoint is blocked by STRICT_PRIVACY_MODE",
        )

    # Validate uploaded file (size, format, content-type, magic bytes)
    content = await validate_upload(file)
    declared_ext = Path(file.filename).suffix.lower() if file.filename else None
    suffix = detect_canonical_extension(content, declared_ext=declared_ext)
    if suffix is None:
        raise HTTPException(status_code=400, detail="Invalid or spoofed media file signature")

    chosen_translation_provider = translation_provider
    if chosen_translation_provider is None:
        if tts_provider == TTSProvider.SARVAM or not settings.google_translate_api_key:
            chosen_translation_provider = TranslationProvider.SARVAM
        else:
            chosen_translation_provider = TranslationProvider.GOOGLE

    try:
        config = DubbingJobConfig(
            source_language=source_language,
            target_language=target_language,
            tts_provider=tts_provider,
            translation_provider=chosen_translation_provider,
            voice_id=voice_id,
            speaker_gender=speaker_gender,
            translation_mode=translation_mode,
            loudness=loudness,
            preserve_ambient=preserve_ambient,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="Invalid job configuration") from exc

    job = DubbingJob(
        config=config,
        owner_id=principal.user_id,
        tenant_id=principal.tenant_id,
    )
    await job_repo.save(job)

    def write_temp_file(data: bytes, suf: str) -> Path:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suf) as tmp:
            tmp.write(data)
            return Path(tmp.name)

    tmp_path = await asyncio.to_thread(write_temp_file, content, suffix)

    log.info(
        "job_created",
        job_id=job.job_id,
        owner_id=principal.user_id,
        tenant_id=principal.tenant_id,
        target_lang=target_language,
        size_bytes=len(content),
        speaker_gender=speaker_gender,
        translation_mode=translation_mode,
    )

    background_tasks.add_task(run_pipeline_task, job, tmp_path)

    return DubbingJobResponse(
        job_id=job.job_id,
        status=job.status,
        progress_pct=job.progress_pct,
    )


@router.get("/{job_id}", response_model=DubbingJobResponse)
async def get_job_status(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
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
):
    """
    Cancel a running or pending dubbing job.
    Sets status to FAILED with cancellation message.
    """
    job_id_str = str(job_id)
    job = _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )

    terminal_statuses = {JobStatus.COMPLETED, JobStatus.FAILED}
    if job.status in terminal_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"Job already finished with status: {job.status}",
        )

    previous_status = job.status
    job.status = JobStatus.FAILED
    job.error_message = "Cancelled by user"
    await job_repo.save(job)

    log.info("job_cancelled", job_id=job_id_str, previous_status=previous_status)

    return {
        "job_id": job_id_str,
        "status": job.status,
        "message": "Job cancelled successfully",
    }


@router.get("/{job_id}/download")
async def download_result(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
):
    """Download completed dubbed audio/video file within output_dir containment."""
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

    output_root = Path(settings.output_dir).resolve()
    resolved_output = Path(job.output_path).resolve()
    if not resolved_output.is_relative_to(output_root):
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

    output_root = Path(settings.output_dir).resolve()
    subtitle_path = (output_root / f"{job_id_str}.{format}").resolve()
    if not subtitle_path.is_relative_to(output_root):
        raise HTTPException(status_code=403, detail="Access denied")
    if not subtitle_path.exists() or not subtitle_path.is_file():
        raise HTTPException(status_code=404, detail=f"{format.upper()} file not found")

    media_type = "text/srt" if format == "srt" else "text/vtt"
    return FileResponse(str(subtitle_path), media_type=media_type, filename=f"{job_id_str}.{format}")


@router.get("/", response_model=list[DubbingJobResponse])
async def list_jobs(principal: AuthPrincipal = Depends(get_current_principal)):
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


async def run_pipeline_task(job: DubbingJob, input_path: Path):
    """Background task to run the pipeline."""
    try:
        output_path = await pipeline.run(job, input_path)
        job.output_path = str(output_path)
        await job_repo.save(job)
    except Exception as e:
        log.error("background_task_failed", job_id=job.job_id, error=redact_sensitive_text(str(e)))
        job.status = JobStatus.FAILED
        job.error_message = sanitize_user_error(e)
        await job_repo.save(job)
    finally:
        input_path.unlink(missing_ok=True)
