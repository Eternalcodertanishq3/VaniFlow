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
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import UUID4, AfterValidator, BaseModel, Field, ValidationError

from api.dependencies import (
    get_artifact_store,
    get_current_principal,
    get_db_manager,
    get_job_repo,
    get_pipeline,
    get_settings,
)
from api.middleware.auth_middleware import AuthPrincipal
from api.middleware.rate_limit import job_submission_limiter
from api.middleware.upload_validation import stream_upload_to_file
from vaaniflow.compliance.consent import ConsentLedgerService
from vaaniflow.compliance.erasure import enforce_zero_retention_policy
from vaaniflow.config import Settings
from vaaniflow.db.engine import DatabaseManager
from vaaniflow.models import (
    CLONING_TTS_PROVIDERS,
    VOICE_ID_PATTERN,
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    DubbingJobResponse,
    JobStatus,
    SegmentUpdateRequest,
    SpeakerProfile,
    SpeakerUpdateRequest,
    SupportedLanguage,
    TranscriptionProvider,
    TranslationProvider,
    TTSProvider,
)
from vaaniflow.pipeline import VaaniFlowPipeline
from vaaniflow.repository.sql_job_repository import TERMINAL_DB_JOB_STATUSES, SQLJobRepository
from vaaniflow.storage.artifact_store import ArtifactStore
from vaaniflow.subtitles.generator import SubtitleGenerator
from vaaniflow.utils.logging import redact_sensitive_text

router = APIRouter()
log = structlog.get_logger(__name__)


def _validate_voice_id_param(v: str | None) -> str | None:
    if v is None or v == "":
        return None
    if not VOICE_ID_PATTERN.fullmatch(v):
        raise ValueError("voice_id must match ^[A-Za-z0-9_-]{1,64}$")
    return v


VoiceIdForm = Annotated[str | None, Form(), AfterValidator(_validate_voice_id_param)]


_VIDEO_EXTENSIONS = frozenset({".mp4", ".webm", ".mkv", ".avi", ".mov"})


def _job_to_response(job: DubbingJob) -> DubbingJobResponse:
    ext = Path(job.output_path).suffix.lower() if job.output_path else ""
    has_video = ext in _VIDEO_EXTENSIONS if ext else None
    return DubbingJobResponse(
        job_id=job.job_id,
        status=job.status,
        progress_pct=job.progress_pct,
        output_url=f"/jobs/{job.job_id}/download" if job.status == JobStatus.COMPLETED else None,
        error=job.error_message,
        source_language=job.config.source_language.value,
        target_language=job.config.target_language.value,
        tts_provider=job.config.tts_provider.value,
        translation_provider=job.config.translation_provider.value,
        current_stage=job.current_stage,
        created_at=job.created_at.isoformat() if job.created_at else None,
        updated_at=job.updated_at.isoformat() if job.updated_at else None,
        has_video=has_video,
    )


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
    consent_id: str | None = Form(default=None),
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    db_manager: DatabaseManager = Depends(get_db_manager),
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

    try:
        enforce_zero_retention_policy(
            enterprise_zero_retention=bool(app_settings.enterprise_zero_retention),
            tts_provider=tts_provider.value if tts_provider is not None else None,
            translation_provider=translation_provider.value if translation_provider is not None else None,
            transcription_provider=transcription_provider.value if transcription_provider is not None else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if app_settings.require_consent_ledger_id and (
        enable_voice_cloning or tts_provider in CLONING_TTS_PROVIDERS or app_settings.lipsync_export_enabled
    ):
        clean_consent_id = (consent_id or "").strip()
        if not clean_consent_id:
            raise HTTPException(
                status_code=422,
                detail="REQUIRE_CONSENT_LEDGER_ID=true requires a valid consent_id for voice cloning or lip-sync",
            )
        purpose_needed = (
            "voice_cloning" if (enable_voice_cloning or tts_provider in CLONING_TTS_PROVIDERS) else "lipsync"
        )
        consent_svc = ConsentLedgerService(db_manager)
        consent_rec = await consent_svc.get_active_consent(
            clean_consent_id,
            tenant_id=principal.tenant_id,
            required_purpose=purpose_needed,
        )
        if consent_rec is None:
            raise HTTPException(
                status_code=403,
                detail=f"Consent record '{clean_consent_id}' is missing, revoked, or invalid for '{purpose_needed}'",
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
            raise HTTPException(status_code=422, detail=f"Invalid speaker_voice_map JSON: {exc}") from exc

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
            raise HTTPException(status_code=422, detail=f"Invalid glossary JSON: {exc}") from exc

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
            elif chosen_tts_provider == TTSProvider.SARVAM or not app_settings.google_translate_api_key:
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

        input_path = await asyncio.to_thread(artifact_store.commit_input_file, job.job_id, tmp_upload_path, suffix)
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

    return _job_to_response(job)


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

    return _job_to_response(job)


@router.get("/{job_id}/stages")
async def list_job_stages(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """List persisted pipeline stage checkpoints for a job."""
    job_id_str = str(job_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    stages = await job_repo.get_stages(job_id_str)
    return [
        {
            "stage_name": st["stage_name"],
            "status": st["status"],
            "progress_pct": st["progress_pct"],
            "started_at": st["started_at"].isoformat() if st.get("started_at") else None,
            "completed_at": st["completed_at"].isoformat() if st.get("completed_at") else None,
            "metadata": st.get("metadata"),
        }
        for st in stages
    ]


@router.get("/{job_id}/events")
async def stream_job_events(
    job_id: UUID4,
    request: Request,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """
    Server-Sent Events (`text/event-stream`) streaming live job progress, stage
    transitions, and segment counts until the job reaches a terminal state.
    """
    job_id_str = str(job_id)
    initial_job = _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )

    async def _event_stream():
        last_signature: tuple[Any, ...] | None = None
        idle_ticks = 0
        max_ticks = 900  # ~15 minutes at 1s interval
        try:
            for tick in range(max_ticks):
                if await request.is_disconnected():
                    break
                current = initial_job if tick == 0 else await job_repo.get(job_id_str)
                if current is None:
                    yield f"event: error\ndata: {json.dumps({'detail': 'Job not found'})}\n\n"
                    break
                stages = await job_repo.get_stages(job_id_str)
                stages_payload = [
                    {
                        "stage_name": st["stage_name"],
                        "status": st["status"],
                        "progress_pct": st["progress_pct"],
                        "started_at": st["started_at"].isoformat() if st.get("started_at") else None,
                        "completed_at": st["completed_at"].isoformat() if st.get("completed_at") else None,
                    }
                    for st in stages
                ]
                signature = (
                    current.status.value,
                    round(float(current.progress_pct), 2),
                    current.current_stage,
                    current.error_message,
                    tuple((s["stage_name"], s["status"], s["progress_pct"]) for s in stages_payload),
                )
                if signature != last_signature:
                    payload = {
                        **_job_to_response(current).model_dump(),
                        "stages": stages_payload,
                    }
                    yield f"event: progress\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                    last_signature = signature
                    idle_ticks = 0
                else:
                    idle_ticks += 1
                    if idle_ticks >= 10:
                        yield ": keep-alive\n\n"
                        idle_ticks = 0

                if current.status.value in TERMINAL_DB_JOB_STATUSES:
                    done_payload = _job_to_response(current).model_dump()
                    yield f"event: done\ndata: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
                    return

                await asyncio.sleep(0.75)
            yield f"event: timeout\ndata: {json.dumps({'detail': 'Stream window elapsed; reconnect or poll'})}\n\n"
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{job_id}/segments")
async def list_job_segments(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """List persisted transcript/translation segments for human-in-the-loop editing."""
    job_id_str = str(job_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    return await job_repo.get_segments(job_id_str)


@router.patch("/{job_id}/segments/{idx}")
async def update_job_segment(
    job_id: UUID4,
    idx: int,
    payload: SegmentUpdateRequest,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """Edit a single segment's transcript, translation, speaker assignment, or timing."""
    if idx < 0:
        raise HTTPException(status_code=422, detail="Segment index must be >= 0")
    job_id_str = str(job_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    existing = await job_repo.get_segment(job_id_str, idx)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Segment {idx} not found")

    next_start = payload.start_ms if payload.start_ms is not None else float(existing["start_ms"])
    next_end = payload.end_ms if payload.end_ms is not None else float(existing["end_ms"])
    if next_end <= next_start:
        raise HTTPException(status_code=422, detail="end_ms must be greater than start_ms")

    updated = await job_repo.update_segment(
        job_id_str,
        idx,
        speaker_id=payload.speaker_id,
        speaker_id_set="speaker_id" in payload.model_fields_set,
        start_ms=payload.start_ms,
        end_ms=payload.end_ms,
        original_text=payload.original_text,
        translated_text=payload.translated_text,
        translated_text_set="translated_text" in payload.model_fields_set,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Segment {idx} not found")
    return updated


class ResynthesizeSegmentRequest(BaseModel):
    """Optional overrides when re-synthesizing a single segment."""

    text: str | None = Field(default=None, max_length=10000)
    voice_id: str | None = Field(default=None, max_length=64)
    tts_provider: TTSProvider | None = None


@router.post("/{job_id}/segments/{idx}/resynthesize")
async def resynthesize_job_segment(
    job_id: UUID4,
    idx: int,
    payload: ResynthesizeSegmentRequest | None = None,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    pipeline: VaaniFlowPipeline = Depends(get_pipeline),
    app_settings: Settings = Depends(get_settings),
):
    """Re-synthesize a single edited segment without re-running ASR or translation."""
    if idx < 0:
        raise HTTPException(status_code=422, detail="Segment index must be >= 0")
    job_id_str = str(job_id)
    job = _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    existing = await job_repo.get_segment(job_id_str, idx)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Segment {idx} not found")

    req = payload or ResynthesizeSegmentRequest()
    chosen_provider = req.tts_provider or job.config.tts_provider
    if chosen_provider == TTSProvider.GTTS and (
        app_settings.strict_privacy_mode or not app_settings.allow_unauthenticated_consumer_fallback
    ):
        raise HTTPException(status_code=400, detail="gTTS consumer endpoint is blocked by STRICT_PRIVACY_MODE")
    if app_settings.offline_mode and chosen_provider in {
        TTSProvider.SARVAM,
        TTSProvider.ELEVENLABS,
        TTSProvider.GTTS,
    }:
        raise HTTPException(
            status_code=400,
            detail=f"Cloud TTS provider '{chosen_provider.value}' is blocked while OFFLINE_MODE=true",
        )
    if chosen_provider in CLONING_TTS_PROVIDERS and not job.config.clone_consent_attested:
        raise HTTPException(
            status_code=400,
            detail="Voice cloning requires explicit clone_consent_attested=true on the job",
        )

    text_to_synth = (
        req.text if req.text is not None else (existing.get("translated_text") or existing.get("original_text") or "")
    ).strip()
    if not text_to_synth:
        raise HTTPException(status_code=422, detail="Segment has no text to synthesize")

    voice_id = req.voice_id
    if voice_id is not None and voice_id != "" and not VOICE_ID_PATTERN.fullmatch(voice_id):
        raise HTTPException(status_code=422, detail="Invalid voice_id format")
    reference_audio_path: str | None = None
    if existing.get("speaker_id"):
        speaker = await job_repo.get_speaker(job_id_str, str(existing["speaker_id"]))
        if speaker:
            if not voice_id and speaker.target_voice_id:
                voice_id = speaker.target_voice_id
            if chosen_provider in CLONING_TTS_PROVIDERS and speaker.clone_reference_artifact_id:
                ref_art = await job_repo.get_artifact(job_id_str, speaker.clone_reference_artifact_id)
                if ref_art is not None:
                    candidate_ref = Path(ref_art["storage_path"]).resolve()
                    if candidate_ref.is_file() and (
                        candidate_ref.is_relative_to(artifact_store.artifacts_dir.resolve())
                        or candidate_ref.is_relative_to(artifact_store.workspaces_dir.resolve())
                    ):
                        reference_audio_path = str(candidate_ref)
        elif not voice_id and str(existing["speaker_id"]) in job.config.speaker_voice_map:
            voice_id = job.config.speaker_voice_map[str(existing["speaker_id"])]
    if not voice_id:
        voice_id = job.config.voice_id

    emotion_data = existing.get("emotion")
    stability_val = 0.5
    if isinstance(emotion_data, dict):
        raw_stab = emotion_data.get("tts_stability")
        if isinstance(raw_stab, (int, float)) and 0.0 <= float(raw_stab) <= 1.0:
            stability_val = float(raw_stab)

    from vaaniflow.providers.tts.base import TTSSynthesisRequest

    tts_engine = pipeline.tts_providers.get(chosen_provider)
    if tts_engine is None:
        raise HTTPException(status_code=400, detail=f"TTS provider '{chosen_provider.value}' is not available")

    try:
        synth_response = await tts_engine.synthesize(
            TTSSynthesisRequest(
                text=text_to_synth,
                language=job.config.target_language.value,
                voice_id=voice_id,
                loudness=job.config.loudness,
                stability=stability_val,
                speaker_id=existing.get("speaker_id"),
                reference_audio_path=reference_audio_path,
                clone_consent_attested=bool(job.config.clone_consent_attested),
            )
        )
        audio_bytes = synth_response.audio_bytes
    except Exception as exc:
        log.warning(
            "segment_resynth_failed",
            job_id=job_id_str,
            idx=idx,
            provider=chosen_provider.value,
            error=redact_sensitive_text(str(exc)),
        )
        raise HTTPException(
            status_code=503,
            detail=f"Segment re-synthesis failed ({chosen_provider.value}): {redact_sensitive_text(str(exc))[:200]}",
        ) from exc

    if not audio_bytes:
        raise HTTPException(status_code=502, detail="TTS provider returned empty audio")

    if audio_bytes[:3] == b"ID3" or audio_bytes[:2] in {
        b"\xff\xfb",
        b"\xff\xf3",
        b"\xff\xf2",
        b"\xff\xfa",
    }:
        ext = ".mp3"
    elif audio_bytes[:4] == b"OggS":
        ext = ".ogg"
    elif audio_bytes[:4] == b"fLaC":
        ext = ".flac"
    else:
        ext = ".wav"
    artifact_path, sha256_hex = await asyncio.to_thread(
        artifact_store.save_artifact_bytes,
        job_id_str,
        f"seg_{idx}_resynth{ext}",
        audio_bytes,
    )
    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=app_settings.artifact_retention_seconds)
        if app_settings.artifact_retention_seconds > 0
        else None
    )
    artifact_id = await job_repo.register_artifact(
        job_id=job_id_str,
        kind="segment_audio",
        storage_path=str(artifact_path),
        sha256=sha256_hex,
        size_bytes=len(audio_bytes),
        expires_at=expires_at,
    )
    updated = await job_repo.update_segment(
        job_id_str,
        idx,
        translated_text=text_to_synth,
        translated_text_set=True,
        qc_status="pass",
        audio_artifact_id=artifact_id,
        audio_artifact_id_set=True,
    )
    return {
        "segment": updated,
        "artifact_id": artifact_id,
        "download_url": f"/jobs/{job_id_str}/artifacts/{artifact_id}/download",
        "size_bytes": len(audio_bytes),
    }


@router.post("/{job_id}/subtitles/export")
async def export_edited_subtitles(
    job_id: UUID4,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    app_settings: Settings = Depends(get_settings),
):
    """Regenerate and persist SRT/VTT subtitles from current edited segments."""
    job_id_str = str(job_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    rows = await job_repo.get_segments(job_id_str)
    if not rows:
        raise HTTPException(status_code=404, detail="No segments available to export subtitles")

    segments = [
        AudioSegment(
            index=int(r["idx"]),
            start_ms=float(r["start_ms"]),
            end_ms=float(r["end_ms"]),
            duration_ms=max(1.0, float(r["end_ms"]) - float(r["start_ms"])),
            original_text=str(r["original_text"]),
            translated_text=r.get("translated_text"),
            speaker_id=r.get("speaker_id"),
        )
        for r in rows
    ]
    job_out_dir = artifact_store.artifact_dir(job_id_str, create=True)
    generator = SubtitleGenerator(
        enabled=True,
        output_dir=str(job_out_dir),
        max_chars_per_line=app_settings.subtitle_max_chars_per_line,
        max_lines=app_settings.subtitle_max_lines,
    )
    srt_path = await asyncio.to_thread(generator.generate_srt, segments, job_id_str)
    vtt_path = await asyncio.to_thread(generator.generate_vtt, segments, job_id_str)

    expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=app_settings.artifact_retention_seconds)
        if app_settings.artifact_retention_seconds > 0
        else None
    )
    for kind, path in (("srt", srt_path), ("vtt", vtt_path)):
        if path is None:
            continue
        size_bytes = path.stat().st_size
        await job_repo.register_artifact(
            job_id=job_id_str,
            kind=kind,
            storage_path=str(path),
            size_bytes=size_bytes,
            expires_at=expires_at,
        )

    return {
        "job_id": job_id_str,
        "srt_url": f"/jobs/{job_id_str}/subtitles/srt",
        "vtt_url": f"/jobs/{job_id_str}/subtitles/vtt",
        "segment_count": len(segments),
    }


@router.get("/{job_id}/artifacts")
async def list_job_artifacts(
    job_id: UUID4,
    kind: str | None = Query(default=None, max_length=32),
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """List downloadable artifacts (input, output, stems, subtitles, segments) for a job."""
    job_id_str = str(job_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        f"Job {job_id_str} not found",
    )
    artifacts = await job_repo.get_artifacts(job_id_str, kind=kind)
    return [
        {
            "artifact_id": a["artifact_id"],
            "kind": a["kind"],
            "size_bytes": a["size_bytes"],
            "sha256": a["sha256"],
            "created_at": a["created_at"].isoformat() if a.get("created_at") else None,
            "download_url": f"/jobs/{job_id_str}/artifacts/{a['artifact_id']}/download",
        }
        for a in artifacts
    ]


@router.get("/{job_id}/artifacts/{artifact_id}/download")
async def download_job_artifact(
    job_id: UUID4,
    artifact_id: UUID4,
    inline: bool = False,
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
    artifact_store: ArtifactStore = Depends(get_artifact_store),
    app_settings: Settings = Depends(get_settings),
):
    """Download a specific BOLA-checked, path-contained job artifact (for A/B stems & segments)."""
    job_id_str = str(job_id)
    artifact_id_str = str(artifact_id)
    _enforce_job_ownership(
        await job_repo.get(job_id_str),
        principal,
        "Job not found",
    )
    record = await job_repo.get_artifact(job_id_str, artifact_id_str)
    if record is None:
        raise HTTPException(status_code=404, detail="Artifact not found")

    output_root = Path(app_settings.output_dir).resolve()
    artifacts_root = artifact_store.artifacts_dir.resolve()
    workspaces_root = artifact_store.workspaces_dir.resolve()
    resolved = Path(record["storage_path"]).resolve()
    if not (
        resolved.is_relative_to(output_root)
        or resolved.is_relative_to(artifacts_root)
        or resolved.is_relative_to(workspaces_root)
    ):
        raise HTTPException(status_code=403, detail="Access denied")
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Artifact file not found")

    ext = resolved.suffix.lower() or ".bin"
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
        ".srt": "text/srt",
        ".vtt": "text/vtt",
        ".json": "application/json",
    }
    media_type = media_types.get(ext, "application/octet-stream")
    return FileResponse(
        str(resolved),
        media_type=media_type,
        filename=f"{record['kind']}_{artifact_id_str[:8]}{ext}",
        content_disposition_type="inline" if inline else "attachment",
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
    inline: bool = False,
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
    if not (resolved_output.is_relative_to(output_root) or resolved_output.is_relative_to(artifacts_root)):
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
        content_disposition_type="inline" if inline else "attachment",
    )


@router.get("/{job_id}/subtitles/{format}")
async def download_subtitles(
    job_id: UUID4,
    format: str,
    inline: bool = False,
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
        if not (candidate.is_relative_to(output_root) or candidate.is_relative_to(artifacts_root)):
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
    return FileResponse(
        str(subtitle_path),
        media_type=media_type,
        filename=f"{job_id_str}.{format}",
        content_disposition_type="inline" if inline else "attachment",
    )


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
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    status: JobStatus | None = Query(default=None),
    active_only: bool = Query(default=False),
    principal: AuthPrincipal = Depends(get_current_principal),
    job_repo: SQLJobRepository = Depends(get_job_repo),
):
    """List paginated dubbing jobs owned by the authenticated caller."""
    jobs = await job_repo.list_by_owner(
        principal.user_id,
        principal.tenant_id,
        limit=limit,
        offset=offset,
        status=status,
        active_only=active_only,
    )
    return [_job_to_response(job) for job in jobs]
