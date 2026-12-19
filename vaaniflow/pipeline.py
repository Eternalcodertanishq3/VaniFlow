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
import shutil
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any

import structlog
from structlog.contextvars import bind_contextvars, clear_contextvars

from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
from vaaniflow.audio.extractor import AudioExtractor
from vaaniflow.audio.stitcher import AudioStitcher
from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.config import settings
from vaaniflow.cost import cost_tracker

# Phase 2 imports
from vaaniflow.emotion.detector import EmotionResult
from vaaniflow.emotion.neural_detector import NeuralEmotionPreserver
from vaaniflow.exceptions import (
    AuthenticationError,
    PipelineError,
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
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SupportedLanguage,
    TranscriptionResult,
    TranslationProvider,
    TranslationResult,
    TTSProvider,
    TTSResult,
)
from vaaniflow.pronunciation.corrector import IndianNamePronunciationCorrector
from vaaniflow.providers.transcription.whisper_provider import WhisperProvider
from vaaniflow.providers.translation.google_provider import GoogleTranslationProvider
from vaaniflow.providers.translation.sarvam_provider import SarvamTranslationProvider
from vaaniflow.providers.tts.base import BaseTTSProvider
from vaaniflow.providers.tts.elevenlabs_provider import ElevenLabsProvider
from vaaniflow.providers.tts.gtts_provider import GTTSProvider
from vaaniflow.providers.tts.sarvam_provider import SarvamTTSProvider
from vaaniflow.qc.models import QCConfig, QCStatus
from vaaniflow.qc.pipeline import QualityController
from vaaniflow.quality.back_translation import BackTranslationQualityScorer
from vaaniflow.segmentation.boundary_optimizer import SmartSegmentBoundaryOptimizer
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


class VaaniFlowPipeline:
    """
    Main dubbing pipeline orchestrator — Phase 2.
    Manages the full flow with emotion, QC, boundary optimization,
    pronunciation correction, ambient preservation, and back-translation.
    """

    def __init__(self):
        self.extractor = AudioExtractor()
        self.stitcher = AudioStitcher()
        self.cache = TranslationCache()

        # Provider registry — pipeline selects based on config
        self.tts_providers = {
            TTSProvider.ELEVENLABS: ElevenLabsProvider(),
            TTSProvider.SARVAM: SarvamTTSProvider(),
            TTSProvider.GTTS: GTTSProvider(),  # always available fallback
        }
        self.translation_providers = {
            TranslationProvider.GOOGLE: GoogleTranslationProvider(),
            TranslationProvider.SARVAM: SarvamTranslationProvider(),
        }
        self.transcription_provider = WhisperProvider()

        # Phase 2: Feature modules
        self.emotion_preserver = NeuralEmotionPreserver(
            enabled=settings.emotion_detection_enabled,
            fallback_to_rule_based=True,
            english_model_id=settings.emotion_model_english,
            indic_model_id=settings.emotion_model_indic,
            device=settings.emotion_device,
        )
        self.back_translation_scorer = BackTranslationQualityScorer(
            threshold=settings.back_translation_threshold,
            enabled=settings.back_translation_enabled,
        )
        self.boundary_optimizer = SmartSegmentBoundaryOptimizer(
            enabled=settings.boundary_optimization_enabled
        )
        self.pronunciation_corrector = IndianNamePronunciationCorrector(
            enabled=settings.pronunciation_correction_enabled
        )
        self.ambient_preserver = DemucsAmbientPreserver(
            enabled=settings.ambient_separation_enabled,
            fallback_to_spectral=True,
        )
        self.qc_controller = QualityController(
            config=QCConfig(
                max_silence_ratio=settings.qc_max_silence_ratio,
                max_length_ratio=settings.qc_max_length_ratio,
            )
        )
        self.lipsync_exporter = LipSyncExporter(
            enabled=settings.lipsync_export_enabled,
            output_dir=settings.output_dir,
        )
        self.subtitle_generator = SubtitleGenerator(
            enabled=settings.subtitle_generation_enabled,
            output_dir=settings.output_dir,
        )

    async def run(self, job: DubbingJob, input_path: Path) -> Path:
        """
        Execute the full dubbing pipeline for a job.
        Each stage updates job.status and logs progress.
        """
        target_code = _lang_code(job.config.target_language)
        # Bind job context to all logs in this coroutine
        bind_contextvars(job_id=job.job_id, target_lang=target_code)

        log.info("pipeline_started", input_file=str(input_path))
        ACTIVE_JOBS.inc()

        job_temp_dir = Path(tempfile.mkdtemp(prefix=f"vaaniflow_{job.job_id}_"))
        raw_audio_path: Path | None = None

        try:
            # Stage 1: Extract audio from video
            await self._update_status(job, JobStatus.TRANSCRIBING, 5.0)
            with PIPELINE_STAGE_DURATION.labels("extract").time():
                raw_audio_path = await self.extractor.extract(
                    input_path, output_dir=job_temp_dir
                )
            log.info("audio_extracted", path=str(raw_audio_path))

            # Stage 2: Ambient separation (Phase 2)
            ambient_bytes = b""
            if (
                settings.ambient_separation_enabled
                and raw_audio_path is not None
                and raw_audio_path.exists()
            ):
                with PIPELINE_STAGE_DURATION.labels("ambient_separate").time():
                    raw_audio_bytes = await read_audio_async(raw_audio_path)
                    separation = await self.ambient_preserver.separate(raw_audio_bytes)
                    ambient_bytes = separation.ambient_bytes
                    if separation.has_significant_ambient:
                        log.info(
                            "ambient_detected",
                            level_db=separation.ambient_level_db,
                        )

            # Stage 3: Transcribe
            await self._update_status(job, JobStatus.TRANSCRIBING, 15.0)
            with PIPELINE_STAGE_DURATION.labels("transcribe").time():
                transcription = await self._transcribe(raw_audio_path, job.config)
            effective_source = _resolve_source_language(job.config, transcription)
            log.info(
                "transcription_completed",
                segments=len(transcription.segments),
                duration_ms=transcription.total_duration_ms,
                source_language=effective_source,
            )

            # Stage 3.5: Boundary optimization (Phase 2)
            if settings.boundary_optimization_enabled:
                with PIPELINE_STAGE_DURATION.labels("boundary_optimize").time():
                    transcription = await self.boundary_optimizer.optimize(transcription)

            # Stage 4: Translate (batch + back-translation)
            await self._update_status(job, JobStatus.TRANSLATING, 35.0)
            with PIPELINE_STAGE_DURATION.labels("translate").time():
                translation = await self._translate(
                    transcription, job.config, tenant_id=job.tenant_id
                )
            log.info(
                "translation_completed",
                segments=len(translation.segments),
                cache_hits=translation.cache_hits,
            )

            # Stage 5: Text-to-Speech (with emotion + pronunciation)
            await self._update_status(job, JobStatus.SYNTHESIZING, 55.0)
            with PIPELINE_STAGE_DURATION.labels("synthesize").time():
                tts_result = await self._synthesize(
                    translation,
                    job.config,
                    raw_audio_path,
                    source_language=effective_source,
                )
            log.info(
                "synthesis_completed",
                segments=len(tts_result.segments),
                total_bytes=tts_result.total_audio_bytes,
                provider=tts_result.provider_used,
            )

            # Stage 5.5: QC validation (Phase 2) + bounded retry (max_retries=1)
            if settings.qc_enabled:
                with PIPELINE_STAGE_DURATION.labels("qc_validate").time():
                    qc_result = await self.qc_controller.validate_pipeline_output(
                        tts_result.segments
                    )

                    if self.qc_controller.config.auto_retry_on_fail and qc_result.retry_segments:
                        seg_map = {seg.index: seg for seg in tts_result.segments}
                        seen_indices: set[int] = set()
                        for seg_idx in qc_result.retry_segments:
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
                                    seg, job.config, raw_audio_path, effective_source
                                )
                            except AuthenticationError:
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

            # Stage 6: Stitch audio
            await self._update_status(job, JobStatus.STITCHING, 85.0)
            with PIPELINE_STAGE_DURATION.labels("stitch").time():
                output_path = await self.stitcher.stitch(
                    tts_result.segments,
                    transcription.total_duration_ms,
                    job.job_id,
                )
            log.info("stitching_completed", output_path=str(output_path))

            # Stage 6.5: Ambient remix (Phase 2)
            if (
                settings.ambient_separation_enabled and job.config.preserve_ambient
            ) and ambient_bytes:
                with PIPELINE_STAGE_DURATION.labels("ambient_remix").time():
                    dubbed_bytes = await read_audio_async(output_path)
                    remixed = await self.ambient_preserver.remix(dubbed_bytes, ambient_bytes)
                    await write_audio_async(output_path, remixed)
                    log.info("ambient_remixed")

            # Stage 6.6: If input was a video file, multiplex video stream + new dubbed audio track
            if input_path.exists() and input_path.suffix.lower() in {
                ".mp4",
                ".webm",
                ".mkv",
                ".avi",
                ".mov",
            }:
                output_path = await self.stitcher.merge_video_and_audio(
                    input_path, output_path, job.job_id
                )

            # Stage 6.7: Subtitle generation
            if settings.subtitle_generation_enabled:
                with PIPELINE_STAGE_DURATION.labels("subtitle_generate").time():
                    srt_path = self.subtitle_generator.generate_srt(tts_result.segments, job.job_id)
                    vtt_path = self.subtitle_generator.generate_vtt(tts_result.segments, job.job_id)
                    log.info("subtitles_generated", srt=str(srt_path), vtt=str(vtt_path))

            # Stage 7: Lip-sync manifest & video export (Phase 3)
            if settings.lipsync_export_enabled:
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
                        log.info("lipsync_output_connected", output=str(output_path))

            # Record cost metrics
            cost_tracker.record_segments(len(tts_result.segments))
            cost_tracker.record_job_completed()

            await self._update_status(job, JobStatus.COMPLETED, 100.0)
            JOBS_TOTAL.labels("completed").inc()
            log.info("pipeline_completed", output=str(output_path))
            return output_path

        except Exception as e:
            failed_stage = job.status.value if isinstance(job.status, Enum) else str(job.status)
            log.error(
                "pipeline_failed",
                stage=failed_stage,
                error_type=type(e).__name__,
                error=redact_sensitive_text(str(e)),
            )
            job.status = JobStatus.FAILED
            job.error_message = sanitize_user_error(e, stage=failed_stage)
            JOBS_TOTAL.labels("failed").inc()
            raise PipelineError(f"Pipeline failed at {failed_stage}: {e}") from e
        finally:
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

    async def _transcribe(self, audio_path: Path, config: DubbingJobConfig) -> TranscriptionResult:
        provider = self.transcription_provider
        return await provider.transcribe(audio_path, _lang_code(config.source_language))

    async def _translate(
        self,
        transcription: TranscriptionResult,
        config: DubbingJobConfig,
        tenant_id: str = "local",
    ) -> TranslationResult:
        """
        Phase 2: Batch translation with cache + back-translation scoring.
        """
        provider = self.translation_providers[config.translation_provider]
        cache_hits = 0
        texts_to_translate = []
        cached_results = {}

        # Effective source language (use detected language if config is 'auto')
        effective_source = _resolve_source_language(config, transcription)
        target_code = _lang_code(config.target_language)

        # Phase 1: Check cache for all segments
        for segment in transcription.segments:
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
                cost_tracker.record_cache_hit()
                log.debug("translation_cache_hit", segment_index=segment.index)
            else:
                texts_to_translate.append((segment.index, segment.original_text, cache_key))
                TRANSLATION_CACHE_MISSES.inc()

        # Phase 2: Batch translate ALL cache misses in ONE API call
        if texts_to_translate:
            indices, texts, keys = zip(*texts_to_translate)
            try:
                translated = await provider.translate_batch(
                    list(texts),
                    effective_source,
                    target_code,
                    speaker_gender=config.speaker_gender,
                    translation_mode=config.translation_mode,
                )
            except Exception as e:
                log.warning(
                    "translation_provider_failed_using_fallback",
                    primary=provider.provider_name,
                    error=redact_sensitive_text(str(e)),
                )
                fallback_enum = (
                    TranslationProvider.SARVAM
                    if config.translation_provider == TranslationProvider.GOOGLE
                    else TranslationProvider.GOOGLE
                )
                fallback_trans = self.translation_providers[fallback_enum]
                translated = await fallback_trans.translate_batch(
                    list(texts),
                    effective_source,
                    target_code,
                    speaker_gender=config.speaker_gender,
                    translation_mode=config.translation_mode,
                )

            cost_tracker.record_translation_call(str(config.translation_provider.value), len(texts))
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

        # Phase 2: Back-translation quality scoring
        if settings.back_translation_enabled:
            for segment in translated_segments:
                bt_score = await self.back_translation_scorer.score(
                    original_text=segment.original_text,
                    translated_text=segment.translated_text or "",
                    source_lang=effective_source,
                    target_lang=target_code,
                    translation_provider=provider,
                )
                BACK_TRANSLATION_SCORES.observe(bt_score.bleu_score)

                if bt_score.should_retry:
                    log.warning(
                        "back_translation_retry",
                        segment=segment.index,
                        bleu=bt_score.bleu_score,
                    )
                    BACK_TRANSLATION_RETRIES.inc()
                    # Try alternate provider
                    alt_provider_key = (
                        TranslationProvider.GOOGLE
                        if config.translation_provider == TranslationProvider.SARVAM
                        else TranslationProvider.SARVAM
                    )
                    alt_provider = self.translation_providers[alt_provider_key]
                    try:
                        segment.translated_text = await alt_provider.translate(
                            segment.original_text,
                            effective_source,
                            target_code,
                            speaker_gender=config.speaker_gender,
                            translation_mode=config.translation_mode,
                        )
                    except Exception as e:
                        log.warning(
                            "back_translation_retry_failed",
                            segment=segment.index,
                            error=redact_sensitive_text(str(e)),
                        )

        resolved_source = (
            SupportedLanguage(effective_source)
            if effective_source in {m.value for m in SupportedLanguage}
            else config.source_language
        )

        return TranslationResult(
            segments=translated_segments,
            source_language=resolved_source,
            target_language=config.target_language,
            provider_used=config.translation_provider,
            cache_hits=cache_hits,
        )

    def _resolve_tts_providers(
        self, config: DubbingJobConfig
    ) -> tuple[BaseTTSProvider, BaseTTSProvider]:
        if config.tts_provider == TTSProvider.GTTS and (
            settings.strict_privacy_mode or not settings.allow_unauthenticated_consumer_fallback
        ):
            raise TTSError("gTTS provider is blocked by STRICT_PRIVACY_MODE")
        return (
            self.tts_providers[config.tts_provider],
            self.tts_providers[TTSProvider.GTTS],
        )

    async def _synthesize(
        self,
        translation: TranslationResult,
        config: DubbingJobConfig,
        raw_audio_path: Path,
        source_language: str | None = None,
    ) -> TTSResult:
        primary_provider, fallback_provider = self._resolve_tts_providers(config)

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

        # Phase 2: Pre-detect emotions for all segments from original audio in parallel
        emotions: dict[int, EmotionResult] = {}
        if translation.segments:
            segment_audios = await asyncio.gather(
                *[self._extract_segment_audio(raw_audio_path, seg) for seg in translation.segments]
            )
            emotion_results = await asyncio.gather(
                *[
                    self.emotion_preserver.detect(audio, language=effective_source)
                    for audio in segment_audios
                ]
            )
            emotions = {seg.index: emo for seg, emo in zip(translation.segments, emotion_results)}

        # Synthesize all segments concurrently for speed
        tasks = [
            self._synthesize_segment(
                segment,
                config,
                primary_provider,
                fallback_provider,
                emotions.get(segment.index),
                source_language=effective_source,
            )
            for segment in translation.segments
        ]
        results = await asyncio.gather(*tasks, return_exceptions=False)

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
    ) -> bytes:
        """Re-synthesize a single failed QC segment once."""
        seg_audio = (
            await self._extract_segment_audio(raw_audio_path, segment)
            if raw_audio_path.exists()
            else b""
        )
        emotion = await self.emotion_preserver.detect(seg_audio, language=effective_source)
        primary, fallback = self._resolve_tts_providers(config)
        return await self._synthesize_segment(
            segment,
            config,
            primary,
            fallback,
            emotion,
            source_language=effective_source,
        )

    async def _synthesize_segment(
        self,
        segment: AudioSegment,
        config: DubbingJobConfig,
        primary: BaseTTSProvider,
        fallback: BaseTTSProvider,
        emotion: EmotionResult | None,
        source_language: str | None = None,
    ) -> bytes:
        from vaaniflow.providers.tts.base import TTSSynthesisRequest

        # Phase 2: Pronunciation correction BEFORE TTS
        text_for_tts = segment.translated_text or segment.original_text
        if settings.pronunciation_correction_enabled:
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

        request = TTSSynthesisRequest(
            text=text_for_tts,
            language=_lang_code(config.target_language),
            voice_id=config.voice_id,
            speaking_rate=emotion.speaking_rate,  # emotion-aware
            pitch=emotion.pitch_shift,  # emotion-aware
            loudness=config.loudness,  # job-level loudness setting
            stability=emotion.tts_stability,
        )

        log.debug(
            "tts_with_emotion",
            segment=segment.index,
            emotion=emotion.label,
            speaking_rate=emotion.speaking_rate,
        )

        try:
            result = await primary.synthesize_with_logging(request)
            TTS_AUDIO_BYTES.labels(provider=primary.provider_name).observe(len(result.audio_bytes))
            cost_tracker.record_tts_call(primary.provider_name)
            return result.audio_bytes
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
            if settings.strict_privacy_mode or not settings.allow_unauthenticated_consumer_fallback:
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
                error=redact_sensitive_text(str(e)),
            )
            result = await fallback.synthesize_with_logging(request)
            TTS_AUDIO_BYTES.labels(provider=fallback.provider_name).observe(len(result.audio_bytes))
            return result.audio_bytes

    async def close(self) -> None:
        """Close all provider sessions, transcription provider, and cache cleanly."""
        resources: list[tuple[str, Any]] = [
            *(
                (f"tts:{getattr(p, 'provider_name', k)}", p)
                for k, p in self.tts_providers.items()
            ),
            *(
                (f"translation:{getattr(p, 'provider_name', k)}", p)
                for k, p in self.translation_providers.items()
            ),
            ("transcription", self.transcription_provider),
            ("cache", self.cache),
        ]
        for name, resource in resources:
            close_fn = getattr(resource, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if inspect.isawaitable(res):
                        await res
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
