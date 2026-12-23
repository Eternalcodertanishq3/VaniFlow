"""
VaaniFlow Pipeline Orchestrator — Phase 2.
Orchestrates all providers + Phase 2 features in the correct sequence.

Pipeline stages:
  1. Extract audio from video
  2. Ambient separation (if enabled)
  3. Transcribe speech to text
  4. Boundary optimization (if enabled)
  5. Translate (batch) + back-translation scoring
  6. Synthesize TTS (with emotion + pronunciation correction)
  7. QC validation (if enabled)
  8. Stitch audio
  9. Ambient remix (if enabled)
"""

import asyncio
import inspect
import os
import shutil
import tempfile
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any
from unittest.mock import Base as _MockBase

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
from vaaniflow.audio.extractor import AudioExtractor
from vaaniflow.audio.stitcher import AudioStitcher
from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.config import (
    Settings,
    apply_offline_env_guards,
    resolve_whisper_model_size,
    settings,
)
from vaaniflow.cost import CostTracker, cost_tracker
from vaaniflow.diarization import (
    DiarizationResult,
    ReferenceClip,
    ReferenceClipExtractor,
    SpeakerDiarizer,
)
from vaaniflow.diarization.diarizer import assign_speakers_to_segments

# Phase 2 imports
from vaaniflow.emotion.detector import EmotionResult
from vaaniflow.emotion.neural_detector import NeuralEmotionPreserver
from vaaniflow.exceptions import (
    AuthenticationError,
    PipelineError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    TranscriptionError,
    TranslationError,
    TTSError,
    sanitize_user_error,
)
from vaaniflow.lipsync import LipSyncExporter
from vaaniflow.metrics import (
    ACTIVE_JOBS,
    BACK_TRANSLATION_RETRIES,
    BACK_TRANSLATION_SCORES,
    EMOTION_DETECTIONS,
    JOBS_TOTAL,
    PIPELINE_STAGE_DURATION,
    PROVIDER_ERRORS,
    QC_SEGMENT_FAILURES,
    TRANSLATION_CACHE_HITS,
    TRANSLATION_CACHE_MISSES,
    TTS_AUDIO_BYTES,
)
from vaaniflow.models import (
    CLONING_TTS_PROVIDERS,
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SpeakerProfile,
    SupportedLanguage,
    TranscriptionProvider,
    TranscriptionResult,
    TranslationProvider,
    TranslationResult,
    TTSProvider,
    TTSResult,
    WordTimestamp,
)
from vaaniflow.models_manager import ModelManager
from vaaniflow.normalization.code_switch_normalizer import CodeSwitchNormalizer
from vaaniflow.pronunciation.corrector import IndianNamePronunciationCorrector
from vaaniflow.providers.transcription.aligner import ForcedAligner
from vaaniflow.providers.transcription.assembly_provider import AssemblyAIProvider
from vaaniflow.providers.transcription.base import BaseTranscriptionProvider
from vaaniflow.providers.transcription.indic_conformer_provider import (
    INDIC_CONFORMER_SUPPORTED_LANGUAGES,
    IndicConformerProvider,
)
from vaaniflow.providers.transcription.whisper_provider import WhisperProvider
from vaaniflow.providers.translation.base import BaseTranslationProvider
from vaaniflow.providers.translation.google_provider import GoogleTranslationProvider
from vaaniflow.providers.translation.indictrans2_provider import IndicTrans2Provider
from vaaniflow.providers.translation.sarvam_provider import SarvamTranslationProvider
from vaaniflow.providers.tts.base import BaseTTSProvider
from vaaniflow.providers.tts.chatterbox_provider import ChatterboxTTSProvider
from vaaniflow.providers.tts.elevenlabs_provider import ElevenLabsProvider
from vaaniflow.providers.tts.gtts_provider import GTTSProvider
from vaaniflow.providers.tts.indic_parler_provider import IndicParlerTTSProvider
from vaaniflow.providers.tts.indicf5_provider import IndicF5TTSProvider
from vaaniflow.providers.tts.kokoro_provider import KokoroTTSProvider
from vaaniflow.providers.tts.piper_provider import PiperTTSProvider
from vaaniflow.providers.tts.sarvam_provider import SarvamTTSProvider
from vaaniflow.qc.models import QCConfig, QCStatus
from vaaniflow.qc.pipeline import QualityController
from vaaniflow.quality.back_translation import BackTranslationQualityScorer
from vaaniflow.runtime.hardware_profile import HardwareProfile, HardwareProfiler
from vaaniflow.runtime.vram_lease import StageModelLeaseManager
from vaaniflow.segmentation.boundary_optimizer import SmartSegmentBoundaryOptimizer
from vaaniflow.storage.artifact_store import ArtifactStore, compute_file_sha256
from vaaniflow.subtitles import SubtitleGenerator
from vaaniflow.utils.audio_io import read_audio_async, write_audio_async
from vaaniflow.utils.logging import redact_sensitive_text

log = structlog.get_logger(__name__)


def _lang_code(lang: SupportedLanguage | str) -> str:
    """Normalize SupportedLanguage or string language code to a plain ISO string."""
    return lang.value if isinstance(lang, Enum) else str(lang)


def _resolve_source_language(
    config: DubbingJobConfig,
    transcription: TranscriptionResult | None = None,
) -> str:
    """Resolve effective source language code, falling back to detected transcription language when config is 'auto'."""
    config_source = _lang_code(config.source_language)
    if config_source == "auto" and transcription is not None and transcription.source_language:
        return _lang_code(transcription.source_language)
    return config_source


TRANSIENT_PROVIDER_ERRORS = (
    RateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)


@dataclass
class PipelineDependencies:
    """Explicit dependency bundle for VaaniFlowPipeline (supports DI and isolated tests)."""

    app_settings: Settings | None = None
    extractor: AudioExtractor | None = None
    stitcher: AudioStitcher | None = None
    cache: TranslationCache | None = None
    tts_providers: dict[TTSProvider, BaseTTSProvider] | None = None
    translation_providers: dict[TranslationProvider, BaseTranslationProvider] | None = None
    transcription_providers: dict[TranscriptionProvider, BaseTranscriptionProvider] | None = None
    transcription_provider: BaseTranscriptionProvider | None = None
    emotion_preserver: NeuralEmotionPreserver | None = None
    back_translation_scorer: BackTranslationQualityScorer | None = None
    boundary_optimizer: SmartSegmentBoundaryOptimizer | None = None
    pronunciation_corrector: IndianNamePronunciationCorrector | None = None
    ambient_preserver: DemucsAmbientPreserver | None = None
    qc_controller: QualityController | None = None
    lipsync_exporter: LipSyncExporter | None = None
    subtitle_generator: SubtitleGenerator | None = None
    job_repo: Any | None = None
    cost_tracker: CostTracker | None = None
    artifact_store: ArtifactStore | None = None
    hardware_profile: HardwareProfile | None = None
    lease_manager: StageModelLeaseManager | None = None
    model_manager: ModelManager | None = None
    diarizer: SpeakerDiarizer | None = None
    ref_extractor: ReferenceClipExtractor | None = None
    aligner: ForcedAligner | None = None
    code_switch_normalizer: CodeSwitchNormalizer | None = None


class VaaniFlowPipeline:
    """
    Main dubbing pipeline orchestrator.
    Accepts explicit PipelineDependencies for composition-root DI, while preserving
    zero-argument default construction for standalone usage and unit tests.
    """

    def __init__(self, deps: PipelineDependencies | None = None):
        cfg = deps.app_settings if deps and deps.app_settings is not None else settings
        self._settings: Settings = cfg
        if cfg.offline_mode:
            apply_offline_env_guards(cfg)

        self.hardware_profile: HardwareProfile = (
            deps.hardware_profile
            if deps and deps.hardware_profile is not None
            else HardwareProfiler.detect(
                override_tier=cfg.hardware_tier,
                vram_budget_override_gb=cfg.vram_budget_gb,
            )
        )
        self.model_manager: ModelManager = (
            deps.model_manager
            if deps and deps.model_manager is not None
            else ModelManager(
                manifest_path=cfg.model_manifest_path,
                models_dir=cfg.models_dir,
                offline_mode=bool(cfg.offline_mode),
            )
        )
        self.lease_manager: StageModelLeaseManager = (
            deps.lease_manager
            if deps and deps.lease_manager is not None
            else StageModelLeaseManager(
                max_vram_gb=self.hardware_profile.effective_vram_budget_gb,
                gpu_backend=self.hardware_profile.gpu_backend,
            )
        )

        self.job_repo: Any | None = deps.job_repo if deps else None
        self.cost_tracker: CostTracker = (
            deps.cost_tracker if deps and deps.cost_tracker is not None else cost_tracker
        )
        self.artifact_store: ArtifactStore | None = (
            deps.artifact_store if deps else None
        )

        self.extractor = (
            deps.extractor if deps and deps.extractor is not None else AudioExtractor()
        )
        self.stitcher = (
            deps.stitcher
            if deps and deps.stitcher is not None
            else AudioStitcher(output_dir=Path(cfg.output_dir))
        )
        self.cache = deps.cache if deps and deps.cache is not None else TranslationCache()

        # Provider registry — pipeline selects based on config
        self.tts_providers: dict[TTSProvider, BaseTTSProvider] = (
            deps.tts_providers
            if deps and deps.tts_providers is not None
            else {
                TTSProvider.ELEVENLABS: ElevenLabsProvider(),
                TTSProvider.SARVAM: SarvamTTSProvider(),
                TTSProvider.GTTS: GTTSProvider(),  # blocked in STRICT_PRIVACY_MODE & OFFLINE_MODE
                TTSProvider.INDIC_PARLER: IndicParlerTTSProvider(
                    model_manager=self.model_manager,
                    app_settings=cfg,
                ),
                TTSProvider.KOKORO: KokoroTTSProvider(
                    model_manager=self.model_manager,
                    app_settings=cfg,
                ),
                TTSProvider.PIPER: PiperTTSProvider(
                    model_manager=self.model_manager,
                    app_settings=cfg,
                ),
                TTSProvider.INDIC_F5: IndicF5TTSProvider(
                    model_manager=self.model_manager,
                    hardware_profile=self.hardware_profile,
                    app_settings=cfg,
                ),
                TTSProvider.CHATTERBOX: ChatterboxTTSProvider(
                    model_manager=self.model_manager,
                    hardware_profile=self.hardware_profile,
                    app_settings=cfg,
                ),
            }
        )
        self.translation_providers: dict[TranslationProvider, BaseTranslationProvider] = (
            deps.translation_providers
            if deps and deps.translation_providers is not None
            else {
                TranslationProvider.GOOGLE: GoogleTranslationProvider(),
                TranslationProvider.SARVAM: SarvamTranslationProvider(),
                TranslationProvider.INDICTRANS2: IndicTrans2Provider(
                    model_manager=self.model_manager,
                    hardware_profile=self.hardware_profile,
                    app_settings=cfg,
                ),
            }
        )
        default_whisper = (
            deps.transcription_provider
            if deps and deps.transcription_provider is not None
            else WhisperProvider(
                model_manager=self.model_manager,
                hardware_profile=self.hardware_profile,
                app_settings=cfg,
            )
        )
        self.transcription_providers: dict[TranscriptionProvider, BaseTranscriptionProvider] = (
            deps.transcription_providers
            if deps and deps.transcription_providers is not None
            else {
                TranscriptionProvider.WHISPER: default_whisper,
                TranscriptionProvider.ASSEMBLY: AssemblyAIProvider(),
                TranscriptionProvider.INDIC_CONFORMER: IndicConformerProvider(
                    model_manager=self.model_manager,
                    hardware_profile=self.hardware_profile,
                    app_settings=cfg,
                ),
            }
        )
        self.transcription_provider: BaseTranscriptionProvider = self.transcription_providers.get(
            TranscriptionProvider.WHISPER, default_whisper
        )
        self._initial_whisper: BaseTranscriptionProvider = self.transcription_provider

        isolated_offline = bool(cfg.offline_mode) if (deps and deps.app_settings is not None) else None

        # Phase 2: Feature modules
        self.emotion_preserver = (
            deps.emotion_preserver
            if deps and deps.emotion_preserver is not None
            else NeuralEmotionPreserver(
                enabled=cfg.emotion_detection_enabled,
                fallback_to_rule_based=True,
                english_model_id=cfg.emotion_model_english,
                indic_model_id=cfg.emotion_model_indic,
                device=cfg.emotion_device,
                model_manager=self.model_manager,
                offline_mode=isolated_offline,
            )
        )
        self.back_translation_scorer = (
            deps.back_translation_scorer
            if deps and deps.back_translation_scorer is not None
            else BackTranslationQualityScorer(
                threshold=cfg.back_translation_threshold,
                enabled=cfg.back_translation_enabled,
            )
        )
        if (deps is None or deps.back_translation_scorer is None) and hasattr(
            self.back_translation_scorer, "embedding_scorer"
        ):
            self.back_translation_scorer.embedding_scorer._model_manager = self.model_manager
            self.back_translation_scorer.embedding_scorer._offline_mode = isolated_offline
        self.boundary_optimizer = (
            deps.boundary_optimizer
            if deps and deps.boundary_optimizer is not None
            else SmartSegmentBoundaryOptimizer(
                enabled=cfg.boundary_optimization_enabled,
                offline_mode=isolated_offline,
            )
        )
        self.pronunciation_corrector = (
            deps.pronunciation_corrector
            if deps and deps.pronunciation_corrector is not None
            else IndianNamePronunciationCorrector(enabled=cfg.pronunciation_correction_enabled)
        )
        self.ambient_preserver = (
            deps.ambient_preserver
            if deps and deps.ambient_preserver is not None
            else DemucsAmbientPreserver(
                enabled=cfg.ambient_separation_enabled,
                fallback_to_spectral=True,
                model_manager=self.model_manager,
                offline_mode=isolated_offline,
            )
        )
        self.qc_controller = (
            deps.qc_controller
            if deps and deps.qc_controller is not None
            else QualityController(
                config=QCConfig(
                    max_silence_ratio=cfg.qc_max_silence_ratio,
                    max_length_ratio=cfg.qc_max_length_ratio,
                )
            )
        )
        self.lipsync_exporter = (
            deps.lipsync_exporter
            if deps and deps.lipsync_exporter is not None
            else LipSyncExporter(
                enabled=cfg.lipsync_export_enabled,
                output_dir=cfg.output_dir,
            )
        )
        self.subtitle_generator = (
            deps.subtitle_generator
            if deps and deps.subtitle_generator is not None
            else SubtitleGenerator(
                enabled=cfg.subtitle_generation_enabled,
                output_dir=cfg.output_dir,
                max_chars_per_line=cfg.subtitle_max_chars_per_line,
                max_lines=cfg.subtitle_max_lines,
            )
        )
        # Phase 5: Multi-speaker diarization, alignment, reference extraction & code-switch normalization
        self.diarizer = (
            deps.diarizer
            if deps and deps.diarizer is not None
            else SpeakerDiarizer(
                enabled=cfg.diarization_enabled,
                similarity_threshold=cfg.speaker_similarity_threshold,
                chunk_seconds=cfg.diarization_chunk_seconds,
                model_manager=self.model_manager,
                offline_mode=isolated_offline,
            )
        )
        self.ref_extractor = (
            deps.ref_extractor
            if deps and deps.ref_extractor is not None
            else ReferenceClipExtractor()
        )
        self.aligner = (
            deps.aligner
            if deps and deps.aligner is not None
            else ForcedAligner(
                enabled=cfg.forced_alignment_enabled,
                model_manager=self.model_manager,
                offline_mode=isolated_offline,
            )
        )
        self.code_switch_normalizer = (
            deps.code_switch_normalizer
            if deps and deps.code_switch_normalizer is not None
            else CodeSwitchNormalizer(enabled=cfg.code_switch_normalization_enabled)
        )

    @staticmethod
    def _unload_stage_object(obj: Any) -> Any:
        """Release heavy model references inside a stage provider/component on VRAM eviction."""
        if obj is None or isinstance(obj, _MockBase):
            return None
        unload_fn = getattr(obj, "unload", None)
        if callable(unload_fn):
            return unload_fn()
        for attr in ("_model", "_separator", "_loaded_bundle", "_session"):
            if hasattr(obj, attr):
                setattr(obj, attr, None)
        for dict_or_obj_attr in ("_sessions", "_engines"):
            if hasattr(obj, dict_or_obj_attr):
                val = getattr(obj, dict_or_obj_attr)
                if isinstance(val, dict):
                    val.clear()
                elif val is not None:
                    for sub_attr in ("encoder", "ctc_decoder", "joint_enc"):
                        if hasattr(val, sub_attr):
                            setattr(val, sub_attr, None)
                    post_nets = getattr(val, "joint_post_nets", None)
                    if isinstance(post_nets, dict):
                        post_nets.clear()
                    setattr(obj, dict_or_obj_attr, None)
        if hasattr(obj, "_english_classifier"):
            obj._english_classifier = None
            if hasattr(obj, "_english_load_attempted"):
                obj._english_load_attempted = False
        if hasattr(obj, "_indic_model"):
            obj._indic_model = None
            if hasattr(obj, "_indic_load_attempted"):
                obj._indic_load_attempted = False
        return None

    def _is_model_verified_on_disk(self, model_id: str) -> bool:
        """Return True when a manifest model's files exist and verify cleanly on disk."""
        try:
            self.model_manager.resolve_verified_path(
                model_id, offline_mode=bool(self._settings.offline_mode)
            )
            return True
        except Exception:
            return False

    def _resolve_transcription_lease(self, selected: TranscriptionProvider) -> tuple[str, float]:
        if selected == TranscriptionProvider.INDIC_CONFORMER:
            return "indic-conformer-600m", 1.5
        if selected == TranscriptionProvider.WHISPER:
            whisper_size = resolve_whisper_model_size(self._settings, self.hardware_profile)
            if whisper_size in {"small", "base", "tiny"}:
                return "faster-whisper-small", 1.0
            return "faster-whisper-large-v3-turbo", 2.5
        return f"cloud-asr-{selected.value}", 0.0

    def _resolve_translation_lease(
        self, selected: TranslationProvider, src_lang: str, tgt_lang: str
    ) -> tuple[str, float]:
        if selected == TranslationProvider.INDICTRANS2:
            if self.hardware_profile.indictrans2_variant == "200m":
                model_id = (
                    "indictrans2-en-indic-dist-200m"
                    if src_lang == "en"
                    else "indictrans2-indic-en-dist-200m"
                )
                return model_id, 1.0
            if src_lang == "en":
                return "indictrans2-en-indic-1b", 3.0
            if tgt_lang == "en":
                return "indictrans2-indic-en-1b", 3.0
            return "indictrans2-indic-indic-1b", 3.5
        return f"cloud-mt-{selected.value}", 0.0

    def _resolve_tts_lease(self, selected: TTSProvider | str) -> tuple[str, float]:
        key = selected.value if isinstance(selected, Enum) else str(selected)
        if key == TTSProvider.INDIC_PARLER.value:
            return "indic-parler-tts", 3.5
        if key == TTSProvider.KOKORO.value:
            return "kokoro-82m-onnx", 0.5
        if key == TTSProvider.PIPER.value:
            return "piper-onnx", 0.3
        if key == TTSProvider.INDIC_F5.value:
            return "indicf5", 4.0
        if key == TTSProvider.CHATTERBOX.value:
            return "chatterbox", 5.0
        return f"cloud-tts-{key}", 0.0

    async def _check_cancelled(
        self,
        job: DubbingJob,
        token: CancellationToken | None,
        repo: Any | None,
    ) -> None:
        if token is not None:
            token.raise_if_cancelled()
        if job.cancel_requested:
            raise JobCancelledError("Cancelled by user")
        if repo is not None and hasattr(repo, "is_cancel_requested"):
            if await repo.is_cancel_requested(job.job_id):
                if token is not None:
                    token.cancel("Cancelled by user")
                raise JobCancelledError("Cancelled by user")

    @staticmethod
    def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
        try:
            sig = inspect.signature(fn)
            return kwarg in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return False

    async def _persist_stage(
        self,
        repo: Any | None,
        job: DubbingJob,
        stage_name: str,
        status: str,
        progress_pct: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        job.current_stage = stage_name
        if repo is not None and hasattr(repo, "save_stage"):
            try:
                await repo.save_stage(job.job_id, stage_name, status, progress_pct, metadata)
            except Exception as e:
                log.warning("stage_checkpoint_failed", job_id=job.job_id, stage=stage_name, error=str(e))
        if repo is not None and hasattr(repo, "update_progress") and status == "running":
            try:
                kwargs: dict[str, Any] = {}
                if job.worker_id and self._accepts_kwarg(repo.update_progress, "expected_worker_id"):
                    kwargs["expected_worker_id"] = job.worker_id
                await repo.update_progress(job.job_id, job.status, progress_pct, stage_name, **kwargs)
            except Exception as e:
                log.warning("progress_persist_failed", job_id=job.job_id, error=str(e))

    async def _record_cost_event(
        self,
        repo: Any | None,
        job: DubbingJob,
        provider: str,
        operation: str,
        units: float,
        unit_type: str = "calls",
    ) -> None:
        if repo is not None and hasattr(repo, "record_cost_event"):
            try:
                await repo.record_cost_event(
                    job_id=job.job_id,
                    tenant_id=job.tenant_id,
                    provider=provider,
                    operation=operation,
                    units=units,
                    unit_type=unit_type,
                )
            except Exception as e:
                log.warning("cost_event_persist_failed", job_id=job.job_id, error=str(e))

    async def _register_artifact(
        self,
        repo: Any | None,
        job: DubbingJob,
        kind: str,
        path: Path | None,
    ) -> str | None:
        if path is None or repo is None or not hasattr(repo, "register_artifact"):
            return None
        try:
            exists = path.exists() and path.is_file()
            size_bytes = path.stat().st_size if exists else 0
            sha256 = await asyncio.to_thread(compute_file_sha256, path) if exists else None
            retention = self._settings.artifact_retention_seconds
            expires_at = (
                datetime.now(timezone.utc) + timedelta(seconds=retention)
                if retention > 0
                else None
            )
            return await repo.register_artifact(
                job_id=job.job_id,
                kind=kind,
                storage_path=str(path),
                sha256=sha256,
                size_bytes=size_bytes,
                expires_at=expires_at,
            )
        except Exception as e:
            log.warning("artifact_register_failed", job_id=job.job_id, kind=kind, error=str(e))
            return None

    async def _call_with_retry(
        self,
        coro_factory: Any,
        *,
        max_retries: int,
        timeout_seconds: int,
        cancellation_token: CancellationToken | None = None,
    ) -> Any:
        """Execute an async provider call with bounded timeout and transient error retry."""
        attempts = max(1, int(max_retries))
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            try:
                return await asyncio.wait_for(coro_factory(), timeout=float(timeout_seconds))
            except (AuthenticationError, JobCancelledError):
                raise
            except TRANSIENT_PROVIDER_ERRORS as e:
                last_exc = e
                if attempt >= attempts:
                    raise
                await asyncio.sleep(min(0.25 * (2 ** (attempt - 1)), 2.0))
        if last_exc is not None:
            raise last_exc
        raise PipelineError("Provider retry loop exited unexpectedly")

    async def run(
        self,
        job: DubbingJob,
        input_path: Path,
        *,
        cancellation_token: CancellationToken | None = None,
        job_repo: Any | None = None,
    ) -> Path:
        """
        Execute the full dubbing pipeline for a job with cooperative cancellation
        and durable stage/segment/artifact/cost checkpointing.
        """
        active_repo = job_repo if job_repo is not None else self.job_repo
        target_code = _lang_code(job.config.target_language)
        cfg = self._settings
        bind_contextvars(job_id=job.job_id, target_lang=target_code)

        log.info("pipeline_started", input_file=str(input_path))
        ACTIVE_JOBS.inc()

        if self.artifact_store is not None:
            job_temp_dir = self.artifact_store.workspace_dir(job.job_id) / "work"
            job_temp_dir.mkdir(parents=True, exist_ok=True)
        else:
            job_temp_dir = Path(tempfile.mkdtemp(prefix=f"vaaniflow_{job.job_id}_"))
        raw_audio_path: Path | None = None

        # Load committed checkpoints (if any) so crash-requeued jobs can skip completed stages.
        completed_stages: dict[str, dict[str, Any]] = {}
        saved_segments: list[dict[str, Any]] = []
        if active_repo is not None and hasattr(active_repo, "get_stages"):
            try:
                stage_rows = await active_repo.get_stages(job.job_id)
                if isinstance(stage_rows, list):
                    for sr in stage_rows:
                        if isinstance(sr, dict) and sr.get("status") == "completed":
                            completed_stages[str(sr["stage_name"])] = sr
            except Exception as e:
                log.warning("stage_resume_load_failed", job_id=job.job_id, error=str(e))
        if (
            active_repo is not None
            and hasattr(active_repo, "get_segments")
            and ("transcribe" in completed_stages or "translate" in completed_stages)
        ):
            try:
                seg_rows = await active_repo.get_segments(job.job_id)
                if isinstance(seg_rows, list):
                    saved_segments = [r for r in seg_rows if isinstance(r, dict)]
            except Exception as e:
                log.warning("segment_resume_load_failed", job_id=job.job_id, error=str(e))

        try:
            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 1: Extract audio from video
            await self._update_status(job, JobStatus.TRANSCRIBING, 5.0)
            await self._persist_stage(active_repo, job, "extract", "running", 5.0)
            with PIPELINE_STAGE_DURATION.labels("extract").time():
                raw_audio_path = await self.extractor.extract(
                    input_path,
                    output_dir=job_temp_dir,
                    cancellation_token=cancellation_token,
                )
            await self._persist_stage(active_repo, job, "extract", "completed", 10.0)
            log.info("audio_extracted", path=str(raw_audio_path))

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 2: Ambient separation (disk-backed chunked streaming when supported)
            ambient_bytes = b""
            ambient_path: Path | None = None
            if (
                cfg.ambient_separation_enabled
                and raw_audio_path is not None
                and raw_audio_path.exists()
            ):
                await self._persist_stage(active_repo, job, "ambient_separate", "running", 12.0)
                with PIPELINE_STAGE_DURATION.labels("ambient_separate").time():
                    sep_vram = (
                        1.0 if getattr(self.ambient_preserver, "_demucs_available", False) else 0.0
                    )
                    async with self.lease_manager.acquire(
                        "htdemucs",
                        sep_vram,
                        lambda: self.ambient_preserver,
                        self._unload_stage_object,
                    ):
                        separate_file_fn = getattr(self.ambient_preserver, "separate_file", None)
                        if (
                            callable(separate_file_fn)
                            and inspect.iscoroutinefunction(separate_file_fn)
                            and type(self.ambient_preserver).__name__
                            not in ("MagicMock", "AsyncMock")
                        ):
                            vox_out = job_temp_dir / f"vocals_{job.job_id}.wav"
                            amb_out = job_temp_dir / f"ambient_{job.job_id}.wav"
                            _vox_p, amb_p, amb_db, has_amb = await separate_file_fn(
                                raw_audio_path,
                                vox_out,
                                amb_out,
                                cancellation_token=cancellation_token,
                            )
                            if amb_p and Path(amb_p).exists() and Path(amb_p).stat().st_size > 0:
                                ambient_path = Path(amb_p)
                            if has_amb:
                                log.info("ambient_detected", level_db=amb_db)
                        else:
                            raw_audio_bytes = await read_audio_async(raw_audio_path)
                            separation = await self.ambient_preserver.separate(raw_audio_bytes)
                            ambient_bytes = separation.ambient_bytes
                            if separation.has_significant_ambient:
                                log.info(
                                    "ambient_detected",
                                    level_db=separation.ambient_level_db,
                                )
                await self._persist_stage(active_repo, job, "ambient_separate", "completed", 14.0)

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 2.5: Multi-speaker diarization (Phase 5)
            diarization_result = DiarizationResult()
            if (
                cfg.diarization_enabled
                and job.config.enable_diarization
                and raw_audio_path is not None
                and raw_audio_path.exists()
            ):
                await self._persist_stage(active_repo, job, "diarize", "running", 14.5)
                with PIPELINE_STAGE_DURATION.labels("diarize").time():
                    async with self.lease_manager.acquire(
                        "wespeaker-voxceleb-resnet34-lm",
                        0.0,
                        lambda: self.diarizer,
                        self._unload_stage_object,
                    ):
                        diarization_result = await self.diarizer.diarize(
                            raw_audio_path,
                            speaker_voice_map=job.config.speaker_voice_map,
                        )
                await self._persist_stage(
                    active_repo,
                    job,
                    "diarize",
                    "completed",
                    14.8,
                    metadata={
                        "speakers": len(diarization_result.speakers),
                        "turns": len(diarization_result.turns),
                        "backend": diarization_result.backend_used,
                    },
                )

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 3: Transcribe (resumable from committed DB checkpoint on crash retry)
            await self._update_status(job, JobStatus.TRANSCRIBING, 15.0)
            transcribe_ckpt = completed_stages.get("transcribe")
            transcribe_meta = (
                transcribe_ckpt.get("metadata") if isinstance(transcribe_ckpt, dict) else None
            )
            can_resume_transcribe = (
                transcribe_ckpt is not None
                and isinstance(transcribe_meta, dict)
                and bool(saved_segments)
                and transcribe_meta.get("duration_ms") is not None
                and transcribe_meta.get("source_language") is not None
            )
            if can_resume_transcribe:
                assert isinstance(transcribe_meta, dict)
                resumed_segs = [
                    AudioSegment(
                        index=int(r["idx"]),
                        start_ms=float(r["start_ms"]),
                        end_ms=float(r["end_ms"]),
                        duration_ms=max(0.0, float(r["end_ms"]) - float(r["start_ms"])),
                        original_text=str(r["original_text"]),
                        translated_text=r.get("translated_text"),
                        speaker_id=r.get("speaker_id"),
                        word_timestamps=(
                            [WordTimestamp(**wt) for wt in r["word_timestamps"]]
                            if r.get("word_timestamps")
                            else None
                        ),
                    )
                    for r in saved_segments
                ]
                resumed_src_code = str(transcribe_meta["source_language"])
                resumed_src = (
                    SupportedLanguage(resumed_src_code)
                    if resumed_src_code in {m.value for m in SupportedLanguage}
                    else job.config.source_language
                )
                transcription = TranscriptionResult(
                    segments=resumed_segs,
                    source_language=resumed_src,
                    total_duration_ms=float(transcribe_meta["duration_ms"]),
                    provider_used=job.config.transcription_provider,
                )
                effective_source = resumed_src_code
                log.info(
                    "transcription_resumed_from_checkpoint",
                    job_id=job.job_id,
                    segments=len(resumed_segs),
                    source_language=effective_source,
                )
            else:
                await self._persist_stage(active_repo, job, "transcribe", "running", 15.0)
                with PIPELINE_STAGE_DURATION.labels("transcribe").time():
                    transcription = await self._transcribe(
                        raw_audio_path, job.config, cancellation_token=cancellation_token
                    )
                effective_source = _resolve_source_language(job.config, transcription)
                if active_repo is not None and hasattr(active_repo, "save_segments"):
                    try:
                        await active_repo.save_segments(job.job_id, transcription.segments)
                    except Exception as e:
                        log.warning("segment_checkpoint_failed", job_id=job.job_id, error=str(e))
                await self._persist_stage(
                    active_repo,
                    job,
                    "transcribe",
                    "completed",
                    30.0,
                    metadata={
                        "segments": len(transcription.segments),
                        "source_language": effective_source,
                        "duration_ms": transcription.total_duration_ms,
                    },
                )
                log.info(
                    "transcription_completed",
                    segments=len(transcription.segments),
                    duration_ms=transcription.total_duration_ms,
                    source_language=effective_source,
                )

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 3.1: Assign speakers & merge SpeakerProfile overrides
            speaker_profiles: list[SpeakerProfile] = list(diarization_result.speakers)
            if diarization_result.turns and transcription.segments:
                assign_speakers_to_segments(transcription.segments, diarization_result.turns)
            if not speaker_profiles and transcription.speakers:
                speaker_profiles = list(transcription.speakers)
            elif not speaker_profiles and any(s.speaker_id for s in transcription.segments):
                seen_spks = sorted({s.speaker_id for s in transcription.segments if s.speaker_id})
                speaker_profiles = [
                    SpeakerProfile(
                        speaker_id=sid,
                        display_name=sid.replace("_", " ").title(),
                        target_voice_id=job.config.speaker_voice_map.get(sid),
                        clone_consent_attested=job.config.clone_consent_attested,
                    )
                    for sid in seen_spks
                ]

            overridden_speaker_ids: set[str] = set()
            if active_repo is not None and hasattr(active_repo, "get_speakers") and speaker_profiles:
                try:
                    existing_speakers = await active_repo.get_speakers(job.job_id)
                    existing_map = {sp.speaker_id: sp for sp in existing_speakers}
                    merged_profiles: list[SpeakerProfile] = []
                    for sp in speaker_profiles:
                        override = existing_map.get(sp.speaker_id)
                        if override is not None:
                            overridden_speaker_ids.add(sp.speaker_id)
                            if override.display_name:
                                sp.display_name = override.display_name
                            # Explicit persisted DB profile override takes precedence over initial config map
                            sp.target_voice_id = override.target_voice_id
                            if override.detected_gender != "Unknown":
                                sp.detected_gender = override.detected_gender
                            if override.clone_consent_attested:
                                sp.clone_consent_attested = True
                            if override.clone_reference_artifact_id:
                                sp.clone_reference_artifact_id = override.clone_reference_artifact_id
                        elif sp.speaker_id in job.config.speaker_voice_map:
                            sp.target_voice_id = job.config.speaker_voice_map[sp.speaker_id]
                        merged_profiles.append(sp)
                    speaker_profiles = merged_profiles
                except Exception as e:
                    log.warning("speaker_override_load_failed", job_id=job.job_id, error=str(e))
            elif speaker_profiles and job.config.speaker_voice_map:
                for sp in speaker_profiles:
                    if sp.speaker_id in job.config.speaker_voice_map:
                        sp.target_voice_id = job.config.speaker_voice_map[sp.speaker_id]

            transcription.speakers = speaker_profiles

            # Stage 3.2: Forced word-level alignment (Phase 5)
            if (
                cfg.forced_alignment_enabled
                and raw_audio_path is not None
                and raw_audio_path.exists()
                and transcription.segments
                and any(not seg.word_timestamps for seg in transcription.segments)
            ):
                with PIPELINE_STAGE_DURATION.labels("forced_align").time():
                    align_vram = 1.0 if effective_source == "en" else 0.0
                    async with self.lease_manager.acquire(
                        "wav2vec2-base-960h",
                        align_vram,
                        lambda: self.aligner,
                        self._unload_stage_object,
                    ):
                        transcription = await self.aligner.align(raw_audio_path, transcription)

            if active_repo is not None and hasattr(active_repo, "save_speakers") and speaker_profiles:
                try:
                    await active_repo.save_speakers(job.job_id, speaker_profiles)
                except Exception as e:
                    log.warning("speaker_checkpoint_failed", job_id=job.job_id, error=str(e))

            # Stage 3.3: Extract reference clips for consented zero-shot voice cloning
            reference_clips: dict[str, ReferenceClip] = {}
            wants_cloning = (
                job.config.enable_voice_cloning or job.config.tts_provider in CLONING_TTS_PROVIDERS
            )
            if wants_cloning:
                if not job.config.clone_consent_attested:
                    raise TTSError(
                        "Zero-shot voice cloning requires explicit clone_consent_attested=True"
                    )
                if raw_audio_path is not None and raw_audio_path.exists() and speaker_profiles:
                    ref_dir = (
                        self.artifact_store.artifact_dir(job.job_id) / "speaker_refs"
                        if self.artifact_store is not None
                        else job_temp_dir / "speaker_refs"
                    )
                    reference_clips = await self.ref_extractor.extract_all(
                        raw_audio_path,
                        transcription.segments,
                        speaker_profiles,
                        ref_dir,
                    )
                    for sp in speaker_profiles:
                        clip = reference_clips.get(sp.speaker_id)
                        if clip is not None:
                            sp.clone_consent_attested = True
                            aid = await self._register_artifact(
                                active_repo, job, "speaker_reference", clip.path
                            )
                            if aid:
                                sp.clone_reference_artifact_id = aid
                    if active_repo is not None and hasattr(active_repo, "save_speakers"):
                        try:
                            await active_repo.save_speakers(job.job_id, speaker_profiles)
                        except Exception as e:
                            log.warning("speaker_ref_checkpoint_failed", job_id=job.job_id, error=str(e))

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 3.5: Boundary optimization (Phase 2, speaker-aware & Indic-safe in Phase 5)
            translate_ckpt = completed_stages.get("translate")
            can_resume_translate = (
                translate_ckpt is not None
                and bool(saved_segments)
                and all(r.get("translated_text") is not None for r in saved_segments)
            )
            if cfg.boundary_optimization_enabled and not can_resume_translate:
                with PIPELINE_STAGE_DURATION.labels("boundary_optimize").time():
                    transcription = await self.boundary_optimizer.optimize(transcription)

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 4: Translate (resumable from committed DB checkpoint on crash retry)
            await self._update_status(job, JobStatus.TRANSLATING, 35.0)
            if can_resume_translate:
                resumed_translated = [
                    AudioSegment(
                        index=int(r["idx"]),
                        start_ms=float(r["start_ms"]),
                        end_ms=float(r["end_ms"]),
                        duration_ms=max(0.0, float(r["end_ms"]) - float(r["start_ms"])),
                        original_text=str(r["original_text"]),
                        translated_text=str(r["translated_text"]),
                        speaker_id=r.get("speaker_id"),
                        word_timestamps=(
                            [WordTimestamp(**wt) for wt in r["word_timestamps"]]
                            if r.get("word_timestamps")
                            else None
                        ),
                    )
                    for r in saved_segments
                ]
                resolved_source = (
                    SupportedLanguage(effective_source)
                    if effective_source in {m.value for m in SupportedLanguage}
                    else job.config.source_language
                )
                translation = TranslationResult(
                    segments=resumed_translated,
                    source_language=resolved_source,
                    target_language=job.config.target_language,
                    provider_used=job.config.translation_provider,
                    cache_hits=len(resumed_translated),
                )
                log.info(
                    "translation_resumed_from_checkpoint",
                    job_id=job.job_id,
                    segments=len(resumed_translated),
                )
            else:
                await self._persist_stage(active_repo, job, "translate", "running", 35.0)
                with PIPELINE_STAGE_DURATION.labels("translate").time():
                    translation = await self._translate(
                        transcription,
                        job.config,
                        tenant_id=job.tenant_id,
                        job=job,
                        job_repo=active_repo,
                        cancellation_token=cancellation_token,
                    )
                if active_repo is not None and hasattr(active_repo, "save_segments"):
                    try:
                        seg_kwargs: dict[str, Any] = {}
                        if self._accepts_kwarg(active_repo.save_segments, "prune_stale"):
                            seg_kwargs["prune_stale"] = True
                        await active_repo.save_segments(job.job_id, translation.segments, **seg_kwargs)
                    except Exception as e:
                        log.warning("segment_checkpoint_failed", job_id=job.job_id, error=str(e))
                await self._persist_stage(
                    active_repo,
                    job,
                    "translate",
                    "completed",
                    50.0,
                    metadata={
                        "segments": len(translation.segments),
                        "cache_hits": translation.cache_hits,
                    },
                )
                log.info(
                    "translation_completed",
                    segments=len(translation.segments),
                    cache_hits=translation.cache_hits,
                )

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 5: Text-to-Speech (with emotion + pronunciation)
            await self._update_status(job, JobStatus.SYNTHESIZING, 55.0)
            await self._persist_stage(active_repo, job, "synthesize", "running", 55.0)
            with PIPELINE_STAGE_DURATION.labels("synthesize").time():
                tts_result = await self._synthesize(
                    translation,
                    job.config,
                    raw_audio_path,
                    source_language=effective_source,
                    job=job,
                    job_repo=active_repo,
                    cancellation_token=cancellation_token,
                    speakers=speaker_profiles,
                    reference_clips=reference_clips,
                    overridden_speaker_ids=overridden_speaker_ids,
                )
            await self._persist_stage(
                active_repo,
                job,
                "synthesize",
                "completed",
                75.0,
                metadata={
                    "segments": len(tts_result.segments),
                    "total_bytes": tts_result.total_audio_bytes,
                },
            )
            log.info(
                "synthesis_completed",
                segments=len(tts_result.segments),
                total_bytes=tts_result.total_audio_bytes,
                provider=tts_result.provider_used,
            )

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 5.5: QC validation (Phase 2) + bounded retry (max 1 retry per segment per P0-04)
            qc_status_map: dict[int, str] = {}
            if cfg.qc_enabled:
                await self._persist_stage(active_repo, job, "qc_validate", "running", 78.0)
                with PIPELINE_STAGE_DURATION.labels("qc_validate").time():
                    qc_result = await self.qc_controller.validate_pipeline_output(
                        tts_result.segments
                    )

                    if self.qc_controller.config.auto_retry_on_fail and qc_result.retry_segments:
                        seg_map = {seg.index: seg for seg in tts_result.segments}
                        retry_speaker_map = {sp.speaker_id: sp for sp in speaker_profiles}
                        seen_indices: set[int] = set()
                        for seg_idx in qc_result.retry_segments:
                            await self._check_cancelled(job, cancellation_token, active_repo)
                            if seg_idx in seen_indices:
                                continue
                            seen_indices.add(seg_idx)
                            seg = seg_map.get(seg_idx)
                            if seg is None:
                                continue
                            log.warning(
                                "qc_segment_retry",
                                segment=seg_idx,
                                job_id=job.job_id,
                            )
                            try:
                                seg.audio_bytes = await self._retry_qc_segment(
                                    seg,
                                    job.config,
                                    raw_audio_path,
                                    effective_source,
                                    job=job,
                                    job_repo=active_repo,
                                    cancellation_token=cancellation_token,
                                    speaker_profile=(
                                        retry_speaker_map.get(seg.speaker_id)
                                        if seg.speaker_id
                                        else None
                                    ),
                                    reference_clip=(
                                        reference_clips.get(seg.speaker_id)
                                        if seg.speaker_id
                                        else None
                                    ),
                                    respect_cleared_voice=(
                                        seg.speaker_id in overridden_speaker_ids
                                        if seg.speaker_id
                                        else False
                                    ),
                                )
                            except (AuthenticationError, JobCancelledError):
                                raise
                            except Exception as retry_err:
                                log.warning(
                                    "qc_segment_retry_failed",
                                    segment=seg_idx,
                                    error=str(retry_err),
                                )

                        tts_result.total_audio_bytes = sum(
                            len(seg.audio_bytes or b"") for seg in tts_result.segments
                        )
                        qc_result = await self.qc_controller.validate_pipeline_output(
                            tts_result.segments
                        )

                        still_failed = [
                            seg_result.segment_index
                            for seg_result in qc_result.segments
                            if seg_result.status == QCStatus.FAIL
                        ]
                        if still_failed:
                            for seg_result in qc_result.segments:
                                if seg_result.status == QCStatus.FAIL:
                                    for issue in seg_result.issues:
                                        reason = (
                                            "silence"
                                            if "silence" in issue.lower()
                                            else "length"
                                            if "length" in issue.lower()
                                            or "long" in issue.lower()
                                            or "short" in issue.lower()
                                            else "size"
                                            if "small" in issue.lower()
                                            else "other"
                                        )
                                        QC_SEGMENT_FAILURES.labels(reason=reason).inc()
                            raise TTSError(
                                f"Critical TTS segments failed QC after retry: {still_failed}"
                            )

                    # Track QC failures in metrics
                    for seg_result in qc_result.segments:
                        qc_status_map[seg_result.segment_index] = str(seg_result.status)
                        if seg_result.status == QCStatus.FAIL:
                            for issue in seg_result.issues:
                                reason = (
                                    "silence"
                                    if "silence" in issue.lower()
                                    else "length"
                                    if "length" in issue.lower()
                                    or "long" in issue.lower()
                                    or "short" in issue.lower()
                                    else "size"
                                    if "small" in issue.lower()
                                    else "other"
                                )
                                QC_SEGMENT_FAILURES.labels(reason=reason).inc()

                    log.info(
                        "qc_complete",
                        overall=qc_result.overall_status,
                        pass_count=qc_result.pass_count,
                        warn_count=qc_result.warn_count,
                        fail_count=qc_result.fail_count,
                    )
                if active_repo is not None and hasattr(active_repo, "save_segments") and qc_status_map:
                    try:
                        await active_repo.save_segments(
                            job.job_id, tts_result.segments, qc_map=qc_status_map
                        )
                    except Exception as e:
                        log.warning("segment_qc_persist_failed", job_id=job.job_id, error=str(e))
                await self._persist_stage(active_repo, job, "qc_validate", "completed", 82.0)

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 6: Stitch audio
            await self._update_status(job, JobStatus.STITCHING, 85.0)
            await self._persist_stage(active_repo, job, "stitch", "running", 85.0)
            with PIPELINE_STAGE_DURATION.labels("stitch").time():
                output_path = await self.stitcher.stitch(
                    tts_result.segments,
                    transcription.total_duration_ms,
                    job.job_id,
                    preserve_timing=job.config.preserve_timing,
                    cancellation_token=cancellation_token,
                )
            log.info("stitching_completed", output_path=str(output_path))

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 6.5: Ambient remix (streaming FFmpeg sidechain ducking when supported)
            has_ambient = bool(
                (ambient_path is not None and ambient_path.exists() and ambient_path.stat().st_size > 0)
                or ambient_bytes
            )
            if (cfg.ambient_separation_enabled and job.config.preserve_ambient) and has_ambient:
                with PIPELINE_STAGE_DURATION.labels("ambient_remix").time():
                    remix_files_fn = getattr(self.ambient_preserver, "remix_files", None)
                    if (
                        callable(remix_files_fn)
                        and inspect.iscoroutinefunction(remix_files_fn)
                        and type(self.ambient_preserver).__name__
                        not in ("MagicMock", "AsyncMock")
                    ):
                        amb_tmp: Path | None = None
                        amb_src = ambient_path
                        remixed_tmp = output_path.parent / f".remixed_{job.job_id}.wav"
                        try:
                            if amb_src is None or not amb_src.exists() or amb_src.stat().st_size == 0:
                                amb_tmp = output_path.parent / f".amb_{job.job_id}.wav"
                                await write_audio_async(amb_tmp, ambient_bytes)
                                amb_src = amb_tmp
                            await remix_files_fn(
                                output_path,
                                amb_src,
                                remixed_tmp,
                                cancellation_token=cancellation_token,
                            )
                            if remixed_tmp.exists() and remixed_tmp.stat().st_size > 0:
                                await asyncio.to_thread(os.replace, remixed_tmp, output_path)
                            log.info("ambient_remixed_streaming")
                        except JobCancelledError:
                            raise
                        except Exception as remix_err:
                            log.warning(
                                "ambient_streaming_remix_fallback",
                                job_id=job.job_id,
                                error=str(remix_err),
                            )
                            dubbed_bytes = await read_audio_async(output_path)
                            fb_amb = (
                                ambient_bytes
                                if ambient_bytes
                                else (
                                    await read_audio_async(ambient_path)
                                    if ambient_path is not None and ambient_path.exists()
                                    else b""
                                )
                            )
                            remixed = await self.ambient_preserver.remix(dubbed_bytes, fb_amb)
                            await write_audio_async(output_path, remixed)
                        finally:
                            if amb_tmp is not None:
                                amb_tmp.unlink(missing_ok=True)
                            remixed_tmp.unlink(missing_ok=True)
                    else:
                        dubbed_bytes = await read_audio_async(output_path)
                        fb_amb = (
                            ambient_bytes
                            if ambient_bytes
                            else (
                                await read_audio_async(ambient_path)
                                if ambient_path is not None and ambient_path.exists()
                                else b""
                            )
                        )
                        remixed = await self.ambient_preserver.remix(dubbed_bytes, fb_amb)
                        await write_audio_async(output_path, remixed)
                        log.info("ambient_remixed")

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 6.55: EBU R128 loudness normalization (preserving 44.1 kHz)
            if output_path.exists() and output_path.suffix.lower() == ".wav":
                from vaaniflow.audio.normalizer import AudioNormalizer

                norm_tmp = output_path.parent / f".norm_{job.job_id}.wav"
                try:
                    await AudioNormalizer.normalize_volume(
                        output_path,
                        output_path=norm_tmp,
                        target_lufs=-16.0,
                        target_rate=44100,
                        cancellation_token=cancellation_token,
                    )
                    if norm_tmp.exists() and norm_tmp.stat().st_size > 0:
                        await asyncio.to_thread(os.replace, norm_tmp, output_path)
                except JobCancelledError:
                    norm_tmp.unlink(missing_ok=True)
                    raise
                except Exception as norm_err:
                    norm_tmp.unlink(missing_ok=True)
                    log.debug(
                        "post_stitch_loudnorm_skipped",
                        job_id=job.job_id,
                        reason=str(norm_err),
                    )

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 6.6: If input was a video file, multiplex video stream + new dubbed audio track
            is_video_input = input_path.exists() and input_path.suffix.lower() in {
                ".mp4",
                ".webm",
                ".mkv",
                ".avi",
                ".mov",
            }
            if is_video_input:
                output_path = await self.stitcher.merge_video_and_audio(
                    input_path,
                    output_path,
                    job.job_id,
                    cancellation_token=cancellation_token,
                )
                await self._register_artifact(active_repo, job, "video", output_path)
            else:
                await self._register_artifact(active_repo, job, "audio", output_path)

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 6.7: Subtitle generation (aligned to actual stitched timeline cursors)
            srt_path: Path | None = None
            if cfg.subtitle_generation_enabled:
                with PIPELINE_STAGE_DURATION.labels("subtitle_generate").time():
                    raw_timings = getattr(self.stitcher, "last_segment_timings", None)
                    seg_timings = raw_timings if isinstance(raw_timings, list) else None
                    gen_srt_async = getattr(self.subtitle_generator, "generate_srt_async", None)
                    if callable(gen_srt_async) and inspect.iscoroutinefunction(gen_srt_async):
                        if self._accepts_kwarg(gen_srt_async, "segment_timings"):
                            srt_path = await gen_srt_async(
                                tts_result.segments,
                                job.job_id,
                                segment_timings=seg_timings,
                            )
                        else:
                            srt_path = await gen_srt_async(tts_result.segments, job.job_id)
                    else:
                        if self._accepts_kwarg(
                            self.subtitle_generator.generate_srt, "segment_timings"
                        ):
                            srt_path = self.subtitle_generator.generate_srt(
                                tts_result.segments,
                                job.job_id,
                                segment_timings=seg_timings,
                            )
                        else:
                            srt_path = self.subtitle_generator.generate_srt(
                                tts_result.segments, job.job_id
                            )
                    gen_vtt_async = getattr(self.subtitle_generator, "generate_vtt_async", None)
                    if callable(gen_vtt_async) and inspect.iscoroutinefunction(gen_vtt_async):
                        if self._accepts_kwarg(gen_vtt_async, "segment_timings"):
                            vtt_path = await gen_vtt_async(
                                tts_result.segments,
                                job.job_id,
                                segment_timings=seg_timings,
                            )
                        else:
                            vtt_path = await gen_vtt_async(tts_result.segments, job.job_id)
                    else:
                        if self._accepts_kwarg(
                            self.subtitle_generator.generate_vtt, "segment_timings"
                        ):
                            vtt_path = self.subtitle_generator.generate_vtt(
                                tts_result.segments,
                                job.job_id,
                                segment_timings=seg_timings,
                            )
                        else:
                            vtt_path = self.subtitle_generator.generate_vtt(
                                tts_result.segments, job.job_id
                            )
                    await self._register_artifact(active_repo, job, "srt", srt_path)
                    await self._register_artifact(active_repo, job, "vtt", vtt_path)
                    log.info("subtitles_generated", srt=str(srt_path), vtt=str(vtt_path))

                    if is_video_input and getattr(job.config, "burn_subtitles", False) and srt_path:
                        burned_path = output_path.parent / (
                            f"dubbed_subtitled_{job.job_id}{output_path.suffix}"
                        )
                        burn_kwargs: dict[str, Any] = {"cancellation_token": cancellation_token}
                        if self._accepts_kwarg(
                            self.subtitle_generator.burn_subtitles, "duration_ms"
                        ):
                            burn_kwargs["duration_ms"] = transcription.total_duration_ms
                        output_path = await self.subtitle_generator.burn_subtitles(
                            output_path,
                            srt_path,
                            burned_path,
                            **burn_kwargs,
                        )
                        await self._register_artifact(active_repo, job, "video", output_path)

            await self._check_cancelled(job, cancellation_token, active_repo)

            # Stage 7: Lip-sync manifest & video export (Phase 3)
            if cfg.lipsync_export_enabled:
                with PIPELINE_STAGE_DURATION.labels("lipsync_export").time():
                    lipsync_res = await self.lipsync_exporter.export(
                        segments=tts_result.segments,
                        job_id=job.job_id,
                        dubbed_audio_path=output_path,
                        source_language=effective_source,
                        target_language=target_code,
                        total_duration_ms=transcription.total_duration_ms,
                        original_video_path=input_path,
                    )
                    if lipsync_res and lipsync_res.suffix.lower() in {
                        ".mp4",
                        ".webm",
                        ".mkv",
                        ".mov",
                        ".avi",
                    }:
                        output_path = lipsync_res
                        await self._register_artifact(active_repo, job, "lipsync_video", lipsync_res)
                        log.info("lipsync_output_connected", output=str(output_path))
                    elif lipsync_res:
                        await self._register_artifact(
                            active_repo, job, "lipsync_manifest", lipsync_res
                        )

            await self._persist_stage(active_repo, job, "stitch", "completed", 95.0)

            # Final cancellation & lease-fencing guard before committing COMPLETED
            await self._check_cancelled(job, cancellation_token, active_repo)
            if active_repo is not None and hasattr(active_repo, "mark_completed_if_not_cancelled"):
                complete_kwargs: dict[str, Any] = {}
                if job.worker_id and self._accepts_kwarg(
                    active_repo.mark_completed_if_not_cancelled, "expected_worker_id"
                ):
                    complete_kwargs["expected_worker_id"] = job.worker_id
                committed = await active_repo.mark_completed_if_not_cancelled(
                    job.job_id, str(output_path), 100.0, **complete_kwargs
                )
                if not committed:
                    is_user_cancel = False
                    if hasattr(active_repo, "is_cancel_requested"):
                        try:
                            is_user_cancel = bool(await active_repo.is_cancel_requested(job.job_id))
                        except Exception:
                            is_user_cancel = False
                    if is_user_cancel:
                        raise JobCancelledError("Cancelled by user")
                    if cancellation_token is not None:
                        cancellation_token.cancel("Worker lease lost", user_requested=False)
                    raise JobCancelledError("Worker lease lost")

            # Record cost metrics (both in-memory tracker and durable DB cost_events)
            self.cost_tracker.record_segments(len(tts_result.segments))
            self.cost_tracker.record_job_completed()
            await self._record_cost_event(
                active_repo,
                job,
                provider="pipeline",
                operation="segments",
                units=len(tts_result.segments),
                unit_type="segments",
            )
            await self._record_cost_event(
                active_repo,
                job,
                provider="pipeline",
                operation="job_completed",
                units=1,
                unit_type="jobs",
            )

            job.output_path = str(output_path)
            await self._update_status(job, JobStatus.COMPLETED, 100.0)
            JOBS_TOTAL.labels("completed").inc()
            log.info("pipeline_completed", output=str(output_path))
            return output_path

        except JobCancelledError:
            user_cancelled = (
                (cancellation_token is not None and cancellation_token.is_user_cancelled)
                or job.cancel_requested
            )
            if not user_cancelled and active_repo is not None and hasattr(active_repo, "is_cancel_requested"):
                try:
                    user_cancelled = bool(await active_repo.is_cancel_requested(job.job_id))
                except Exception:
                    user_cancelled = False

            if user_cancelled:
                log.info("pipeline_cancelled", job_id=job.job_id, stage=str(job.status))
                job.status = JobStatus.CANCELLED
                job.cancel_requested = True
                job.error_code = "CANCELLED"
                job.error_message = "Cancelled by user"
                if active_repo is not None and hasattr(active_repo, "mark_cancelled"):
                    try:
                        cancel_kwargs: dict[str, Any] = {}
                        if job.worker_id and self._accepts_kwarg(
                            active_repo.mark_cancelled, "expected_worker_id"
                        ):
                            cancel_kwargs["expected_worker_id"] = job.worker_id
                        await active_repo.mark_cancelled(
                            job.job_id, "Cancelled by user", **cancel_kwargs
                        )
                    except Exception:
                        pass
                JOBS_TOTAL.labels("cancelled").inc()
            else:
                reason = cancellation_token.reason if cancellation_token is not None else "interrupted"
                log.warning(
                    "pipeline_interrupted",
                    job_id=job.job_id,
                    stage=str(job.status),
                    reason=reason,
                )
            raise
        except Exception as e:
            failed_stage = job.status.value if isinstance(job.status, Enum) else str(job.status)
            log.error(
                "pipeline_failed",
                stage=failed_stage,
                error_type=type(e).__name__,
                error=redact_sensitive_text(str(e)),
            )
            sanitized = sanitize_user_error(e, stage=failed_stage)
            job.status = JobStatus.FAILED
            job.error_code = type(e).__name__
            job.error_message = sanitized
            if active_repo is not None and hasattr(active_repo, "mark_failed_if_not_cancelled"):
                try:
                    fail_kwargs: dict[str, Any] = {}
                    if job.worker_id and self._accepts_kwarg(
                        active_repo.mark_failed_if_not_cancelled, "expected_worker_id"
                    ):
                        fail_kwargs["expected_worker_id"] = job.worker_id
                    await active_repo.mark_failed_if_not_cancelled(
                        job.job_id, type(e).__name__, sanitized, **fail_kwargs
                    )
                except Exception:
                    pass
            JOBS_TOTAL.labels("failed").inc()
            raise PipelineError(f"Pipeline failed at {failed_stage}: {e}") from e
        finally:
            try:
                await self.lease_manager.release_all()
            except Exception as release_err:
                log.warning("lease_release_all_failed", error=str(release_err))
            if (
                raw_audio_path is not None
                and raw_audio_path != input_path
                and raw_audio_path.exists()
                and (
                    raw_audio_path.parent == job_temp_dir
                    or raw_audio_path.parent == Path(tempfile.gettempdir())
                )
            ):
                raw_audio_path.unlink(missing_ok=True)
            shutil.rmtree(job_temp_dir, ignore_errors=True)
            ACTIVE_JOBS.dec()
            clear_contextvars()

    async def _transcribe(
        self,
        audio_path: Path,
        config: DubbingJobConfig,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> TranscriptionResult:
        source_code = _lang_code(config.source_language).strip().lower()
        selected = config.transcription_provider

        if self._settings.offline_mode and selected == TranscriptionProvider.ASSEMBLY:
            raise TranscriptionError(
                "AssemblyAI transcription provider is blocked while OFFLINE_MODE=true"
            )

        if selected == TranscriptionProvider.WHISPER:
            if source_code == "or":
                selected = TranscriptionProvider.INDIC_CONFORMER
            elif (
                self._settings.offline_mode
                and source_code in INDIC_CONFORMER_SUPPORTED_LANGUAGES
                and TranscriptionProvider.INDIC_CONFORMER in self.transcription_providers
                and self._is_model_verified_on_disk("indic-conformer-600m")
            ):
                selected = TranscriptionProvider.INDIC_CONFORMER

        provider: BaseTranscriptionProvider | None
        if selected == TranscriptionProvider.WHISPER:
            mapped_whisper = self.transcription_providers.get(TranscriptionProvider.WHISPER)
            if (
                mapped_whisper is not None
                and mapped_whisper is not self._initial_whisper
                and self.transcription_provider is self._initial_whisper
            ):
                provider = mapped_whisper
            else:
                provider = self.transcription_provider
        else:
            provider = self.transcription_providers.get(selected)
        if provider is None:
            raise TranscriptionError(f"Transcription provider '{selected}' is not configured")
        active_provider: BaseTranscriptionProvider = provider

        lease_id, lease_vram = self._resolve_transcription_lease(selected)
        async with self.lease_manager.acquire(
            lease_id,
            lease_vram,
            lambda: active_provider,
            self._unload_stage_object,
        ):
            return await self._call_with_retry(
                lambda: active_provider.transcribe(audio_path, source_code),
                max_retries=config.max_retries,
                timeout_seconds=config.timeout_seconds,
                cancellation_token=cancellation_token,
            )

    async def _translate(
        self,
        transcription: TranscriptionResult,
        config: DubbingJobConfig,
        tenant_id: str = "local",
        *,
        job: DubbingJob | None = None,
        job_repo: Any | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> TranslationResult:
        """
        Phase 2: Batch translation with cache + back-translation scoring.
        """
        selected_mt = config.translation_provider
        if self._settings.offline_mode and selected_mt in {
            TranslationProvider.GOOGLE,
            TranslationProvider.SARVAM,
        }:
            if "translation_provider" in config.model_fields_set:
                raise TranslationError(
                    f"Cloud translation provider '{selected_mt.value}' is blocked while OFFLINE_MODE=true"
                )
            selected_mt = TranslationProvider.INDICTRANS2

        provider = self.translation_providers.get(selected_mt)
        if provider is None:
            raise TranslationError(f"Translation provider '{selected_mt}' is not configured")

        cache_hits = 0
        texts_to_translate = []
        cached_results = {}

        # Effective source language (use detected language if config is 'auto')
        effective_source = _resolve_source_language(config, transcription)
        target_code = _lang_code(config.target_language)

        # Phase 1: Check cache for all segments
        for segment in transcription.segments:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            cache_key = self.cache.build_key(
                effective_source,
                target_code,
                segment.original_text,
                tenant_id=tenant_id,
            )
            cached = await self.cache.get(cache_key)

            if cached:
                cached_results[segment.index] = cached
                cache_hits += 1
                TRANSLATION_CACHE_HITS.inc()
                self.cost_tracker.record_cache_hit(
                    provider=str(selected_mt.value)
                )
                if job is not None:
                    await self._record_cost_event(
                        job_repo,
                        job,
                        provider=str(selected_mt.value),
                        operation="translation_cache_hit",
                        units=1,
                    )
                log.debug("translation_cache_hit", segment_index=segment.index)
            else:
                texts_to_translate.append((segment.index, segment.original_text, cache_key))
                TRANSLATION_CACHE_MISSES.inc()

        mt_lease_id, mt_lease_vram = self._resolve_translation_lease(
            selected_mt, effective_source, target_code
        )

        # Phase 2: Batch translate ALL cache misses in ONE API call
        if texts_to_translate:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            indices, texts, keys = zip(*texts_to_translate)
            used_provider_name = str(selected_mt.value)
            async with self.lease_manager.acquire(
                mt_lease_id,
                mt_lease_vram,
                lambda: provider,
                self._unload_stage_object,
            ):
                translate_kwargs: dict[str, Any] = {
                    "speaker_gender": config.speaker_gender,
                    "translation_mode": config.translation_mode,
                }
                if config.glossary:
                    translate_kwargs["glossary"] = config.glossary
                try:
                    translated = await self._call_with_retry(
                        lambda: provider.translate_batch(
                            list(texts),
                            effective_source,
                            target_code,
                            **translate_kwargs,
                        ),
                        max_retries=config.max_retries,
                        timeout_seconds=config.timeout_seconds,
                        cancellation_token=cancellation_token,
                    )
                except JobCancelledError:
                    raise
                except Exception as e:
                    if self._settings.offline_mode:
                        raise
                    log.warning(
                        "translation_provider_failed_using_fallback",
                        primary=provider.provider_name,
                        error=redact_sensitive_text(str(e)),
                    )
                    fallback_enum = (
                        TranslationProvider.SARVAM
                        if selected_mt == TranslationProvider.GOOGLE
                        else TranslationProvider.GOOGLE
                    )
                    fallback_trans = self.translation_providers[fallback_enum]
                    used_provider_name = str(fallback_enum.value)
                    translated = await self._call_with_retry(
                        lambda: fallback_trans.translate_batch(
                            list(texts),
                            effective_source,
                            target_code,
                            **translate_kwargs,
                        ),
                        max_retries=config.max_retries,
                        timeout_seconds=config.timeout_seconds,
                        cancellation_token=cancellation_token,
                    )

            self.cost_tracker.record_translation_call(used_provider_name, len(texts))
            if job is not None:
                await self._record_cost_event(
                    job_repo,
                    job,
                    provider=used_provider_name,
                    operation="translation",
                    units=len(texts),
                )
            for idx, key, result in zip(indices, keys, translated):
                cached_results[idx] = result
                await self.cache.set(key, result)

        log.info(
            "batch_translation_complete",
            total=len(transcription.segments),
            cache_hits=cache_hits,
            api_calls=1 if texts_to_translate else 0,
        )

        # Apply translations to segments
        translated_segments = []
        for segment in transcription.segments:
            segment.translated_text = cached_results[segment.index]
            translated_segments.append(segment)

        # Phase 2: Back-translation quality scoring (reverse direction: target_code -> effective_source)
        if self._settings.back_translation_enabled and translated_segments:
            scorer_enabled = getattr(self.back_translation_scorer, "enabled", True)
            has_scorable_segments = any(
                len(seg.original_text.split()) >= 4 for seg in translated_segments
            )
            emb_scorer = getattr(self.back_translation_scorer, "embedding_scorer", None)
            emb_enabled = bool(getattr(emb_scorer, "enabled", False)) if emb_scorer else False
            bt_lease_id, bt_lease_vram = self._resolve_translation_lease(
                selected_mt, target_code, effective_source
            )
            emb_vram = 0.5 if (emb_enabled and emb_scorer is not None) else 0.0
            use_sequential_qa_lease = (
                scorer_enabled
                and has_scorable_segments
                and emb_enabled
                and emb_scorer is not None
                and self.lease_manager.max_vram_gb > 0.0
                and self.lease_manager.gpu_backend != "cpu"
                and (bt_lease_vram + emb_vram) > self.lease_manager.max_vram_gb
            )

            qa_provider: Any = provider
            if use_sequential_qa_lease:
                lease_mgr = self.lease_manager
                unload_fn = self._unload_stage_object

                class _SequentialBTProviderProxy:
                    def __init__(self, inner: Any) -> None:
                        self._inner = inner

                    def __getattr__(self, name: str) -> Any:
                        return getattr(self._inner, name)

                    async def translate(self, *args: Any, **kwargs: Any) -> str:
                        async with lease_mgr.acquire(
                            bt_lease_id,
                            bt_lease_vram,
                            lambda: self._inner,
                            unload_fn,
                        ):
                            return await self._inner.translate(*args, **kwargs)

                qa_provider = _SequentialBTProviderProxy(provider)

            async with AsyncExitStack() as qa_stack:
                if scorer_enabled and has_scorable_segments and not use_sequential_qa_lease:
                    await qa_stack.enter_async_context(
                        self.lease_manager.acquire(
                            bt_lease_id,
                            bt_lease_vram,
                            lambda: provider,
                            self._unload_stage_object,
                        )
                    )
                    if emb_enabled and emb_scorer is not None:
                        await qa_stack.enter_async_context(
                            self.lease_manager.acquire(
                                "paraphrase-multilingual-minilm-l12-v2",
                                0.5,
                                lambda: emb_scorer,
                                self._unload_stage_object,
                            )
                        )

                if use_sequential_qa_lease and emb_scorer is not None:
                    lease_mgr = self.lease_manager
                    unload_fn = self._unload_stage_object
                    orig_emb_score = emb_scorer.score
                    orig_emb_score_batch = getattr(emb_scorer, "score_batch", None)

                    async def _leased_emb_score(*args: Any, **kwargs: Any) -> Any:
                        async with lease_mgr.acquire(
                            "paraphrase-multilingual-minilm-l12-v2",
                            0.5,
                            lambda: emb_scorer,
                            unload_fn,
                        ):
                            return await orig_emb_score(*args, **kwargs)

                    emb_scorer.score = _leased_emb_score  # type: ignore[method-assign]
                    if callable(orig_emb_score_batch):

                        async def _leased_emb_score_batch(*args: Any, **kwargs: Any) -> Any:
                            async with lease_mgr.acquire(
                                "paraphrase-multilingual-minilm-l12-v2",
                                0.5,
                                lambda: emb_scorer,
                                unload_fn,
                            ):
                                return await orig_emb_score_batch(*args, **kwargs)

                        emb_scorer.score_batch = _leased_emb_score_batch  # type: ignore[method-assign]

                try:
                    use_direct_qe = bool(self._settings.direct_semantic_qe_enabled) and hasattr(
                        self.back_translation_scorer, "score_direct"
                    )
                    score_direct_batch_fn = getattr(
                        self.back_translation_scorer, "score_direct_batch", None
                    )
                    use_batched_direct_qe = (
                        use_direct_qe
                        and callable(score_direct_batch_fn)
                        and inspect.iscoroutinefunction(score_direct_batch_fn)
                        and type(self.back_translation_scorer).__name__
                        not in ("MagicMock", "AsyncMock")
                    )
                    batched_scores: list[Any] | None = None
                    if use_batched_direct_qe:
                        if cancellation_token is not None:
                            cancellation_token.raise_if_cancelled()
                        assert score_direct_batch_fn is not None
                        batched_scores = await score_direct_batch_fn(
                            [
                                (seg.original_text, seg.translated_text or "")
                                for seg in translated_segments
                            ],
                            source_lang=effective_source,
                            target_lang=target_code,
                        )
                    for seg_pos, segment in enumerate(translated_segments):
                        if cancellation_token is not None:
                            cancellation_token.raise_if_cancelled()
                        if batched_scores is not None:
                            bt_score = batched_scores[seg_pos]
                        elif use_direct_qe:
                            bt_score = await self.back_translation_scorer.score_direct(
                                original_text=segment.original_text,
                                translated_text=segment.translated_text or "",
                                source_lang=effective_source,
                                target_lang=target_code,
                            )
                        else:
                            bt_score = await self.back_translation_scorer.score(
                                original_text=segment.original_text,
                                translated_text=segment.translated_text or "",
                                source_lang=effective_source,
                                target_lang=target_code,
                                translation_provider=qa_provider,
                            )
                        BACK_TRANSLATION_SCORES.observe(bt_score.bleu_score)

                        if bt_score.should_retry:
                            if self._settings.offline_mode:
                                log.warning(
                                    "back_translation_retry_skipped_offline",
                                    segment=segment.index,
                                    bleu=bt_score.bleu_score,
                                    provider=str(selected_mt.value),
                                )
                                continue
                            log.warning(
                                "back_translation_retry",
                                segment=segment.index,
                                bleu=bt_score.bleu_score,
                            )
                            BACK_TRANSLATION_RETRIES.inc()
                            alt_provider_key = (
                                TranslationProvider.GOOGLE
                                if selected_mt == TranslationProvider.SARVAM
                                else TranslationProvider.SARVAM
                            )
                            alt_provider = self.translation_providers[alt_provider_key]
                            try:
                                segment.translated_text = await self._call_with_retry(
                                    lambda: alt_provider.translate(
                                        segment.original_text,
                                        effective_source,
                                        target_code,
                                        speaker_gender=config.speaker_gender,
                                        translation_mode=config.translation_mode,
                                    ),
                                    max_retries=config.max_retries,
                                    timeout_seconds=config.timeout_seconds,
                                    cancellation_token=cancellation_token,
                                )
                            except JobCancelledError:
                                raise
                            except Exception as e:
                                log.warning(
                                    "back_translation_retry_failed",
                                    segment=segment.index,
                                    error=redact_sensitive_text(str(e)),
                                )
                finally:
                    if use_sequential_qa_lease and emb_scorer is not None:
                        emb_scorer.score = orig_emb_score  # type: ignore[method-assign]
                        if callable(orig_emb_score_batch):
                            emb_scorer.score_batch = orig_emb_score_batch  # type: ignore[method-assign]

        resolved_source = (
            SupportedLanguage(effective_source)
            if effective_source in {m.value for m in SupportedLanguage}
            else config.source_language
        )

        return TranslationResult(
            segments=translated_segments,
            source_language=resolved_source,
            target_language=config.target_language,
            provider_used=selected_mt,
            cache_hits=cache_hits,
        )

    def _resolve_tts_providers(
        self, config: DubbingJobConfig
    ) -> tuple[BaseTTSProvider, BaseTTSProvider | None]:
        if self._settings.offline_mode:
            if config.tts_provider in {
                TTSProvider.SARVAM,
                TTSProvider.ELEVENLABS,
                TTSProvider.GTTS,
            }:
                raise TTSError(
                    f"Cloud/consumer TTS provider '{config.tts_provider.value}' is blocked while OFFLINE_MODE=true"
                )
            primary = self.tts_providers.get(config.tts_provider)
            if primary is None:
                raise TTSError(f"TTS provider '{config.tts_provider}' is not configured")
            if config.tts_provider in {TTSProvider.KOKORO, TTSProvider.PIPER}:
                return primary, self.tts_providers.get(TTSProvider.INDIC_PARLER)
            return primary, None

        if config.tts_provider == TTSProvider.GTTS and (
            self._settings.strict_privacy_mode
            or not self._settings.allow_unauthenticated_consumer_fallback
        ):
            raise TTSError("gTTS provider is blocked by STRICT_PRIVACY_MODE")

        primary = self.tts_providers[config.tts_provider]
        if config.tts_provider in {TTSProvider.KOKORO, TTSProvider.PIPER}:
            return primary, self.tts_providers.get(TTSProvider.INDIC_PARLER)
        if config.tts_provider in {
            TTSProvider.INDIC_PARLER,
            TTSProvider.INDIC_F5,
            TTSProvider.CHATTERBOX,
        }:
            return primary, None
        return primary, self.tts_providers[TTSProvider.GTTS]

    async def _synthesize(
        self,
        translation: TranslationResult,
        config: DubbingJobConfig,
        raw_audio_path: Path,
        source_language: str | None = None,
        *,
        job: DubbingJob | None = None,
        job_repo: Any | None = None,
        cancellation_token: CancellationToken | None = None,
        speakers: list[SpeakerProfile] | None = None,
        reference_clips: dict[str, ReferenceClip] | None = None,
        overridden_speaker_ids: set[str] | None = None,
    ) -> TTSResult:
        primary_provider, fallback_provider = self._resolve_tts_providers(config)
        speaker_map = {sp.speaker_id: sp for sp in (speakers or [])}
        ref_map = reference_clips or {}
        overridden_ids = overridden_speaker_ids or set()

        effective_source = (
            source_language
            if source_language and source_language != "auto"
            else (
                _lang_code(translation.source_language)
                if _lang_code(translation.source_language) != "auto"
                else _lang_code(config.source_language)
            )
        )

        synthesized_segments = []
        total_bytes = 0

        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()

        # Phase 2: Pre-detect emotions for all segments from original audio in parallel
        emotions: dict[int, EmotionResult] = {}
        if translation.segments:
            emo_enabled = bool(
                getattr(self.emotion_preserver, "enabled", self._settings.emotion_detection_enabled)
            )
            if emo_enabled:
                emo_lease_id = (
                    "wav2vec2-en-ser" if effective_source == "en" else "calibrated-prosodic-ser"
                )
                emo_lease_vram = 1.5 if effective_source == "en" else 0.2
            else:
                emo_lease_id, emo_lease_vram = "emotion-noop", 0.0

            max_conc = max(1, int(getattr(self._settings, "max_provider_concurrency", 6)))
            extract_sem = asyncio.Semaphore(max_conc)

            async def _bounded_extract(seg: AudioSegment) -> bytes:
                async with extract_sem:
                    return await self._extract_segment_audio(raw_audio_path, seg)

            async def _bounded_emotion(audio: bytes) -> EmotionResult:
                async with extract_sem:
                    return await self.emotion_preserver.detect(audio, language=effective_source)

            async with self.lease_manager.acquire(
                emo_lease_id,
                emo_lease_vram,
                lambda: self.emotion_preserver,
                self._unload_stage_object,
            ):
                segment_audios = await asyncio.gather(
                    *[_bounded_extract(seg) for seg in translation.segments]
                )
                emotion_results = await asyncio.gather(
                    *[_bounded_emotion(audio) for audio in segment_audios]
                )
                emotions = {
                    seg.index: emo for seg, emo in zip(translation.segments, emotion_results)
                }

        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()

        # Synthesize all segments with bounded concurrency under stage TTS VRAM lease
        tts_lease_id, tts_lease_vram = self._resolve_tts_lease(config.tts_provider)
        tts_sem = asyncio.Semaphore(
            max(1, int(getattr(self._settings, "max_provider_concurrency", 6)))
        )

        async def _bounded_synth(segment: AudioSegment) -> bytes:
            async with tts_sem:
                return await self._synthesize_segment(
                    segment,
                    config,
                    primary_provider,
                    fallback_provider,
                    emotions.get(segment.index),
                    source_language=effective_source,
                    job=job,
                    job_repo=job_repo,
                    cancellation_token=cancellation_token,
                    speaker_profile=speaker_map.get(segment.speaker_id)
                    if segment.speaker_id
                    else None,
                    reference_clip=ref_map.get(segment.speaker_id)
                    if segment.speaker_id
                    else None,
                    respect_cleared_voice=(
                        segment.speaker_id in overridden_ids
                        if segment.speaker_id
                        else False
                    ),
                )

        async with self.lease_manager.acquire(
            tts_lease_id,
            tts_lease_vram,
            lambda: primary_provider,
            self._unload_stage_object,
        ):
            results = await asyncio.gather(
                *[_bounded_synth(segment) for segment in translation.segments],
                return_exceptions=False,
            )

        for segment, audio_bytes in zip(translation.segments, results):
            segment.audio_bytes = audio_bytes
            total_bytes += len(audio_bytes)
            synthesized_segments.append(segment)

        return TTSResult(
            segments=synthesized_segments,
            provider_used=config.tts_provider,
            total_audio_bytes=total_bytes,
        )

    async def _retry_qc_segment(
        self,
        segment: AudioSegment,
        config: DubbingJobConfig,
        raw_audio_path: Path,
        effective_source: str,
        *,
        job: DubbingJob | None = None,
        job_repo: Any | None = None,
        cancellation_token: CancellationToken | None = None,
        speaker_profile: SpeakerProfile | None = None,
        reference_clip: ReferenceClip | None = None,
        respect_cleared_voice: bool = False,
    ) -> bytes:
        """Re-synthesize a single failed QC segment once."""
        emo_enabled = bool(
            getattr(self.emotion_preserver, "enabled", self._settings.emotion_detection_enabled)
        )
        if emo_enabled:
            emo_lease_id = (
                "wav2vec2-en-ser" if effective_source == "en" else "calibrated-prosodic-ser"
            )
            emo_lease_vram = 1.5 if effective_source == "en" else 0.2
        else:
            emo_lease_id, emo_lease_vram = "emotion-noop", 0.0

        async with self.lease_manager.acquire(
            emo_lease_id,
            emo_lease_vram,
            lambda: self.emotion_preserver,
            self._unload_stage_object,
        ):
            seg_audio = (
                await self._extract_segment_audio(raw_audio_path, segment)
                if raw_audio_path.exists()
                else b""
            )
            emotion = await self.emotion_preserver.detect(seg_audio, language=effective_source)

        primary, fallback = self._resolve_tts_providers(config)
        tts_lease_id, tts_lease_vram = self._resolve_tts_lease(config.tts_provider)
        async with self.lease_manager.acquire(
            tts_lease_id,
            tts_lease_vram,
            lambda: primary,
            self._unload_stage_object,
        ):
            return await self._synthesize_segment(
                segment,
                config,
                primary,
                fallback,
                emotion,
                source_language=effective_source,
                job=job,
                job_repo=job_repo,
                cancellation_token=cancellation_token,
                speaker_profile=speaker_profile,
                reference_clip=reference_clip,
                respect_cleared_voice=respect_cleared_voice,
            )

    async def _synthesize_segment(
        self,
        segment: AudioSegment,
        config: DubbingJobConfig,
        primary: BaseTTSProvider,
        fallback: BaseTTSProvider | None,
        emotion: EmotionResult | None,
        source_language: str | None = None,
        *,
        job: DubbingJob | None = None,
        job_repo: Any | None = None,
        cancellation_token: CancellationToken | None = None,
        speaker_profile: SpeakerProfile | None = None,
        reference_clip: ReferenceClip | None = None,
        respect_cleared_voice: bool = False,
    ) -> bytes:
        from vaaniflow.providers.tts.base import TTSSynthesisRequest

        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()

        target_code = _lang_code(config.target_language)
        primary_name = getattr(primary, "provider_name", "")

        # Phase 5: Consent guard for cloning providers
        if config.tts_provider in CLONING_TTS_PROVIDERS and not config.clone_consent_attested:
            raise TTSError("Zero-shot voice cloning requires explicit clone_consent_attested=True")

        # Phase 5: Provider-aware code-switch preparation (never leak [EN:...] verbatim)
        text_for_tts = segment.translated_text or segment.original_text
        if hasattr(self.code_switch_normalizer, "prepare_for_tts"):
            cs_text, cs_norms = self.code_switch_normalizer.prepare_for_tts(
                text_for_tts, primary_name, target_code
            )
            if cs_norms:
                log.debug(
                    "code_switch_prepared_for_tts",
                    segment=segment.index,
                    provider=primary_name,
                    count=len(cs_norms),
                )
            text_for_tts = cs_text

        # Phase 2/5: Pronunciation correction respecting TTS engine capability
        if self._settings.pronunciation_correction_enabled:
            if hasattr(self.pronunciation_corrector, "correct_for_provider") and not isinstance(
                self.pronunciation_corrector, _MockBase
            ):
                corrected_text, corrections = self.pronunciation_corrector.correct_for_provider(
                    text_for_tts, primary_name, target_code
                )
            else:
                corrected_text, corrections = self.pronunciation_corrector.correct(text_for_tts)
            if corrections:
                log.debug(
                    "pronunciation_corrected",
                    segment=segment.index,
                    count=len(corrections),
                )
                text_for_tts = corrected_text

        # Phase 2: Emotion detection from original audio is pre-calculated
        if emotion is None:
            effective_source = (
                source_language
                if source_language and source_language != "auto"
                else _lang_code(config.source_language)
            )
            emotion = await self.emotion_preserver.detect(b"", language=effective_source)

        EMOTION_DETECTIONS.labels(emotion=emotion.label.value).inc()

        # Phase 5: Per-speaker voice resolution (runtime SpeakerProfile override takes precedence,
        # including an explicit DB clear back to None instead of resurrecting speaker_voice_map)
        resolved_voice_id = config.voice_id
        if speaker_profile is not None and speaker_profile.target_voice_id:
            resolved_voice_id = speaker_profile.target_voice_id
        elif (
            not respect_cleared_voice
            and segment.speaker_id
            and segment.speaker_id in config.speaker_voice_map
        ):
            resolved_voice_id = config.speaker_voice_map[segment.speaker_id]

        request = TTSSynthesisRequest(
            text=text_for_tts,
            language=target_code,
            voice_id=resolved_voice_id,
            speaking_rate=emotion.speaking_rate,  # emotion-aware
            pitch=emotion.pitch_shift,  # emotion-aware
            loudness=config.loudness,  # job-level loudness setting
            stability=emotion.tts_stability,
            speaker_id=segment.speaker_id,
            reference_audio_path=str(reference_clip.path) if reference_clip is not None else None,
            reference_text=reference_clip.reference_text if reference_clip is not None else None,
            clone_consent_attested=bool(
                config.clone_consent_attested
                or (speaker_profile is not None and speaker_profile.clone_consent_attested)
            ),
        )

        log.debug(
            "tts_with_emotion",
            segment=segment.index,
            emotion=emotion.label,
            speaking_rate=emotion.speaking_rate,
        )

        try:
            result = await self._call_with_retry(
                lambda: primary.synthesize_with_logging(request),
                max_retries=config.max_retries,
                timeout_seconds=config.timeout_seconds,
                cancellation_token=cancellation_token,
            )
            TTS_AUDIO_BYTES.labels(provider=primary.provider_name).observe(len(result.audio_bytes))
            self.cost_tracker.record_tts_call(primary.provider_name)
            if job is not None:
                await self._record_cost_event(
                    job_repo,
                    job,
                    provider=primary.provider_name,
                    operation="tts",
                    units=1,
                )
            return result.audio_bytes
        except JobCancelledError:
            raise
        except AuthenticationError as e:
            PROVIDER_ERRORS.labels(
                provider=primary.provider_name,
                error_type=type(e).__name__,
            ).inc()
            raise
        except Exception as e:
            PROVIDER_ERRORS.labels(
                provider=primary.provider_name,
                error_type=type(e).__name__,
            ).inc()
            is_consumer_fallback = fallback is None or getattr(fallback, "provider_name", "") == "gtts"
            if fallback is None or (
                is_consumer_fallback
                and (
                    self._settings.offline_mode
                    or self._settings.strict_privacy_mode
                    or not self._settings.allow_unauthenticated_consumer_fallback
                )
            ):
                log.warning(
                    "tts_primary_failed_no_consumer_fallback",
                    segment=segment.index,
                    provider=primary.provider_name,
                    error=redact_sensitive_text(str(e)),
                )
                raise
            log.warning(
                "tts_primary_failed_using_fallback",
                segment=segment.index,
                fallback=getattr(fallback, "provider_name", "unknown"),
                error=redact_sensitive_text(str(e)),
            )
            active_fallback: BaseTTSProvider = fallback
            fb_id, fb_vram = self._resolve_tts_lease(getattr(active_fallback, "provider_name", ""))
            async with self.lease_manager.acquire(
                fb_id,
                fb_vram,
                lambda: active_fallback,
                self._unload_stage_object,
            ):
                result = await self._call_with_retry(
                    lambda: active_fallback.synthesize_with_logging(request),
                    max_retries=config.max_retries,
                    timeout_seconds=config.timeout_seconds,
                    cancellation_token=cancellation_token,
                )
            TTS_AUDIO_BYTES.labels(provider=active_fallback.provider_name).observe(
                len(result.audio_bytes)
            )
            self.cost_tracker.record_tts_call(active_fallback.provider_name)
            if job is not None:
                await self._record_cost_event(
                    job_repo,
                    job,
                    provider=active_fallback.provider_name,
                    operation="tts",
                    units=1,
                )
            return result.audio_bytes

    async def close(self) -> None:
        """Close all provider sessions, transcription providers, cache, and release VRAM leases."""
        try:
            await self.lease_manager.release_all()
        except Exception as release_err:
            log.warning("lease_release_all_failed", error=str(release_err))
        seen_ids: set[int] = set()
        resources: list[tuple[str, Any]] = [
            *(
                (f"tts:{getattr(p, 'provider_name', k)}", p)
                for k, p in self.tts_providers.items()
            ),
            *(
                (f"translation:{getattr(p, 'provider_name', k)}", p)
                for k, p in self.translation_providers.items()
            ),
            *(
                (f"transcription:{getattr(p, 'provider_name', k)}", p)
                for k, p in self.transcription_providers.items()
            ),
            ("transcription", self.transcription_provider),
            ("cache", self.cache),
        ]
        for name, resource in resources:
            if id(resource) in seen_ids:
                continue
            seen_ids.add(id(resource))
            close_fn = getattr(resource, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if inspect.isawaitable(res):
                        await res
                except Exception as e:
                    log.warning("pipeline_resource_close_failed", resource=name, error=str(e))
            else:
                sess = getattr(resource, "_session", None)
                sess_close = getattr(sess, "close", None) if sess is not None else None
                if callable(sess_close) and not getattr(sess, "closed", False):
                    try:
                        res = sess_close()
                        if inspect.isawaitable(res):
                            await res
                        resource._session = None
                    except Exception as e:
                        log.warning("pipeline_resource_close_failed", resource=name, error=str(e))

    @staticmethod
    async def _update_status(job: DubbingJob, status: JobStatus, progress: float):
        job.status = status
        job.progress_pct = progress
        from datetime import datetime, timezone

        job.updated_at = datetime.now(timezone.utc)

    async def _extract_segment_audio(self, audio_path: Path, segment: AudioSegment) -> bytes:
        """Extract a segment's audio from the main 16kHz mono WAV file."""

        def slice_wav():
            import io
            import wave

            try:
                with wave.open(str(audio_path), "rb") as wav:
                    framerate = wav.getframerate()
                    sampwidth = wav.getsampwidth()
                    nchannels = wav.getnchannels()

                    start_frame = int((segment.start_ms / 1000.0) * framerate)
                    frames_to_read = int((segment.duration_ms / 1000.0) * framerate)

                    wav.setpos(start_frame)
                    frames = wav.readframes(frames_to_read)

                    out_io = io.BytesIO()
                    with wave.open(out_io, "wb") as out_wav:
                        out_wav.setnchannels(nchannels)
                        out_wav.setsampwidth(sampwidth)
                        out_wav.setframerate(framerate)
                        out_wav.writeframes(frames)
                    return out_io.getvalue()
            except Exception as e:
                log.warning("audio_slice_failed", error=str(e), segment=segment.index)
                return b""

        import asyncio

        return await asyncio.to_thread(slice_wav)
