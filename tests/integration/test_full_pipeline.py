"""
End-to-end integration test for the full dubbing pipeline.
All external services are mocked.
"""

import io
import math
import struct
import wave
from pathlib import Path
from unittest.mock import create_autospec, patch

import pytest

from vaaniflow.config import settings
from vaaniflow.exceptions import AuthenticationError, PipelineError
from vaaniflow.models import (
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SupportedLanguage,
    TranscriptionProvider,
    TranscriptionResult,
    TranslationProvider,
    TTSProvider,
)
from vaaniflow.pipeline import VaaniFlowPipeline
from vaaniflow.providers.translation.google_provider import GoogleTranslationProvider
from vaaniflow.providers.translation.sarvam_provider import SarvamTranslationProvider
from vaaniflow.providers.tts.base import TTSSynthesisResponse


def _make_wav_bytes(
    duration_s: float = 1.0,
    freq: float = 440.0,
    sr: int = 16000,
    amplitude: float = 0.5,
) -> bytes:
    """Create valid 16-bit mono PCM WAV bytes so real QualityController passes."""
    n_samples = int(sr * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            sample = int(32767 * amplitude * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


@pytest.mark.asyncio
async def test_full_pipeline_with_mocked_providers():
    """
    End-to-end test: extract → transcribe → translate → synthesize → stitch.
    All external providers are mocked.
    """
    config = DubbingJobConfig(
        source_language=SupportedLanguage.ENGLISH,
        target_language=SupportedLanguage.HINDI,
        tts_provider=TTSProvider.SARVAM,
        translation_provider=TranslationProvider.GOOGLE,
    )
    job = DubbingJob(config=config)

    mock_segments = [
        AudioSegment(
            index=0,
            start_ms=0,
            end_ms=2000,
            duration_ms=2000,
            original_text="Hello world.",
        ),
        AudioSegment(
            index=1,
            start_ms=3000,
            end_ms=5500,
            duration_ms=2500,
            original_text="This is a test.",
        ),
    ]

    mock_transcription = TranscriptionResult(
        segments=mock_segments,
        source_language="en",
        total_duration_ms=5500,
        provider_used=TranscriptionProvider.WHISPER,
    )

    valid_wav = _make_wav_bytes(duration_s=1.0, freq=440.0)
    autospec_google = create_autospec(GoogleTranslationProvider, instance=True, spec_set=True)
    autospec_google.provider_name = "google"
    autospec_google.translate.side_effect = ["Hello world.", "This is a test."]
    sample_translations = ["नमस्ते दुनिया।", "यह एक परीक्षा है।"]
    autospec_google.translate_batch.side_effect = lambda texts, *args, **kwargs: [
        sample_translations[i] if i < len(sample_translations) else f"t{i}" for i in range(len(texts))
    ]

    with (
        patch("vaaniflow.audio.extractor.AudioExtractor.extract") as mock_extract,
        patch("vaaniflow.providers.transcription.whisper_provider.WhisperProvider.transcribe") as mock_transcribe,
        patch("vaaniflow.providers.tts.sarvam_provider.SarvamTTSProvider.synthesize_with_logging") as mock_synth_log,
        patch("vaaniflow.audio.stitcher.AudioStitcher.stitch") as mock_stitch,
        patch("vaaniflow.cache.redis_cache.TranslationCache.get") as mock_cache_get,
        patch("vaaniflow.cache.redis_cache.TranslationCache.set") as mock_cache_set,
        patch("vaaniflow.quality.back_translation.BackTranslationQualityScorer._ensure_nltk"),
        patch("vaaniflow.quality.embedding_scorer.EmbeddingQualityScorer._get_model", return_value=None),
    ):
        # Configure mocks
        mock_extract.return_value = Path("/tmp/extracted.wav")
        mock_transcribe.return_value = mock_transcription
        mock_synth_log.return_value = TTSSynthesisResponse(
            audio_bytes=valid_wav,
            duration_ms=1000.0,
            provider="sarvam",
        )
        mock_stitch.return_value = Path("/tmp/output.wav")
        mock_cache_get.return_value = None
        mock_cache_set.return_value = True

        pipeline = VaaniFlowPipeline()
        pipeline.translation_providers[TranslationProvider.GOOGLE] = autospec_google
        output_path = await pipeline.run(job, Path("/tmp/input.mp4"))

        # Verify pipeline completed
        assert job.status == JobStatus.COMPLETED
        assert job.progress_pct == 100.0
        assert output_path == Path("/tmp/output.wav")

        # Verify all stages were called
        mock_extract.assert_called_once()
        mock_transcribe.assert_called_once()
        # Phase 2: translate_batch is called once with all cache-miss texts and real kwargs
        autospec_google.translate_batch.assert_called_once()
        _, batch_kwargs = autospec_google.translate_batch.call_args
        assert batch_kwargs["speaker_gender"] == config.speaker_gender
        assert batch_kwargs["translation_mode"] == config.translation_mode
        assert mock_synth_log.call_count == 2  # Two segments synthesized concurrently
        mock_stitch.assert_called_once()

        # Verify cache was populated
        assert mock_cache_set.call_count == 2


@pytest.mark.asyncio
async def test_pipeline_uses_cache_hits():
    """Test that pipeline uses cached translations when available."""
    config = DubbingJobConfig(
        source_language=SupportedLanguage.ENGLISH,
        target_language=SupportedLanguage.TAMIL,
        tts_provider=TTSProvider.SARVAM,
        translation_provider=TranslationProvider.GOOGLE,
    )
    job = DubbingJob(config=config)

    mock_transcription = TranscriptionResult(
        segments=[
            AudioSegment(index=0, start_ms=0, end_ms=2000, duration_ms=2000, original_text="Hello"),
        ],
        source_language="en",
        total_duration_ms=2000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    with (
        patch("vaaniflow.audio.extractor.AudioExtractor.extract") as mock_extract,
        patch("vaaniflow.providers.transcription.whisper_provider.WhisperProvider.transcribe") as mock_transcribe,
        patch("vaaniflow.providers.translation.google_provider.GoogleTranslationProvider.translate") as mock_translate,
        patch(
            "vaaniflow.providers.translation.google_provider.GoogleTranslationProvider.translate_batch"
        ) as mock_translate_batch,
        patch("vaaniflow.providers.tts.sarvam_provider.SarvamTTSProvider.synthesize_with_logging") as mock_synth,
        patch("vaaniflow.audio.stitcher.AudioStitcher.stitch") as mock_stitch,
        patch("vaaniflow.cache.redis_cache.TranslationCache.get") as mock_cache_get,
        patch("vaaniflow.cache.redis_cache.TranslationCache.set") as mock_cache_set,
    ):
        mock_extract.return_value = Path("/tmp/extracted.wav")
        mock_transcribe.return_value = mock_transcription
        # Cache HIT — translate_batch should NOT be called
        mock_cache_get.return_value = "வணக்கம்"
        mock_synth.return_value = TTSSynthesisResponse(
            audio_bytes=_make_wav_bytes(duration_s=1.0, freq=440.0),
            duration_ms=1000,
            provider="sarvam",
        )
        mock_stitch.return_value = Path("/tmp/output.wav")

        pipeline = VaaniFlowPipeline()
        await pipeline.run(job, Path("/tmp/input.mp4"))

        # Translation provider should NOT have been called (cache hit)
        mock_translate.assert_not_called()
        mock_translate_batch.assert_not_called()
        # Cache set should NOT be called (already cached)
        mock_cache_set.assert_not_called()


@pytest.mark.asyncio
async def test_pipeline_translate_with_autospec_google_provider():
    """Pipeline._translate works end-to-end with autospec GoogleTranslationProvider (batch + retry)."""
    config = DubbingJobConfig(
        source_language=SupportedLanguage.ENGLISH,
        target_language=SupportedLanguage.HINDI,
        tts_provider=TTSProvider.SARVAM,
        translation_provider=TranslationProvider.SARVAM,
        speaker_gender="Female",
        translation_mode="informal",
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0,
                start_ms=0,
                end_ms=2000,
                duration_ms=2000,
                original_text="Hello my friend how are you today",
            ),
        ],
        source_language="en",
        total_duration_ms=2000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    autospec_sarvam = create_autospec(SarvamTranslationProvider, instance=True, spec_set=True)
    autospec_sarvam.provider_name = "sarvam"
    autospec_sarvam.translate_batch.return_value = ["गलत अनुवाद"]
    autospec_sarvam.translate.return_value = "completely unrelated words here"

    autospec_google = create_autospec(GoogleTranslationProvider, instance=True, spec_set=True)
    autospec_google.provider_name = "google"
    autospec_google.translate.return_value = "नमस्ते मेरे दोस्त"

    pipeline = VaaniFlowPipeline()
    pipeline.translation_providers[TranslationProvider.SARVAM] = autospec_sarvam
    pipeline.translation_providers[TranslationProvider.GOOGLE] = autospec_google

    with (
        patch("vaaniflow.cache.redis_cache.TranslationCache.get", return_value=None),
        patch("vaaniflow.cache.redis_cache.TranslationCache.set", return_value=True),
        patch("vaaniflow.quality.back_translation.BackTranslationQualityScorer._ensure_nltk"),
        patch("vaaniflow.quality.embedding_scorer.EmbeddingQualityScorer._get_model", return_value=None),
    ):
        result = await pipeline._translate(transcription, config)

    assert result.segments[0].translated_text == "नमस्ते मेरे दोस्त"
    autospec_sarvam.translate_batch.assert_called_once()
    autospec_google.translate.assert_called_once()
    _, retry_kwargs = autospec_google.translate.call_args
    assert retry_kwargs["speaker_gender"] == "Female"
    assert retry_kwargs["translation_mode"] == "informal"


@pytest.mark.asyncio
async def test_zero_consumer_egress_under_default_strict_privacy_mode(monkeypatch):
    """Under default STRICT_PRIVACY_MODE=True, zero outbound HTTP/socket calls reach gtx or gTTS."""
    monkeypatch.setattr(settings, "strict_privacy_mode", True)
    monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", False)
    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    pipeline = VaaniFlowPipeline()
    pipeline.translation_providers[TranslationProvider.GOOGLE].api_key = ""

    mock_transcription = TranscriptionResult(
        segments=[AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Secret speech")],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    outbound_urls: list[str] = []

    async def spy_session(*args, **kwargs):
        outbound_urls.append("session_opened")
        raise AssertionError("No HTTP session should be opened for consumer endpoints")

    job_gtx = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    with (
        patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")),
        patch.object(pipeline.transcription_provider, "transcribe", return_value=mock_transcription),
        patch.object(pipeline.cache, "get", return_value=None),
        patch.object(
            pipeline.translation_providers[TranslationProvider.GOOGLE], "_get_session", side_effect=spy_session
        ),
        patch.object(
            pipeline.translation_providers[TranslationProvider.SARVAM],
            "translate_batch",
            side_effect=AuthenticationError("sarvam", "no key"),
        ),
    ):
        with pytest.raises(PipelineError):
            await pipeline.run(job_gtx, Path("/tmp/input.mp4"))

    assert outbound_urls == []

    job_gtts = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.GTTS,
            translation_provider=TranslationProvider.SARVAM,
        )
    )
    with (
        patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")),
        patch.object(pipeline.transcription_provider, "transcribe", return_value=mock_transcription),
        patch.object(pipeline.cache, "get", return_value="गोपनीय"),
        patch.object(pipeline.tts_providers[TTSProvider.GTTS], "_synthesize_sync") as mock_gtts_sync,
    ):
        with pytest.raises(PipelineError):
            await pipeline.run(job_gtts, Path("/tmp/input.mp4"))

    mock_gtts_sync.assert_not_called()
