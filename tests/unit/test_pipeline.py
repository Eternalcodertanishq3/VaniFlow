"""
Unit tests for the dubbing pipeline.
Tests full pipeline flow with mocked providers.
"""
import io
import math
import struct
import tempfile
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import vaaniflow
from vaaniflow.config import settings
from vaaniflow.emotion.detector import EmotionLabel, EmotionResult
from vaaniflow.exceptions import AuthenticationError, PipelineError, TTSError
from vaaniflow.models import (
    AudioSegment,
    DubbingJob,
    DubbingJobConfig,
    JobStatus,
    SupportedLanguage,
    TranscriptionProvider,
    TranscriptionResult,
    TranslationProvider,
    TranslationResult,
    TTSProvider,
    TTSResult,
)
from vaaniflow.providers.tts.base import TTSSynthesisResponse
from vaaniflow.qc.models import QCStatus


def _make_wav_bytes(
    duration_s: float = 1.0,
    freq: float = 440.0,
    sr: int = 16000,
    amplitude: float = 0.5,
) -> bytes:
    """Create 16-bit mono PCM WAV bytes (amplitude=0.0 for pure silence)."""
    n_samples = int(sr * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        if amplitude == 0.0:
            wf.writeframes(b"\x00\x00" * n_samples)
        else:
            frames = bytearray()
            for i in range(n_samples):
                sample = int(32767 * amplitude * math.sin(2.0 * math.pi * freq * i / sr))
                frames.extend(struct.pack("<h", sample))
            wf.writeframes(bytes(frames))
    return buf.getvalue()


@pytest.fixture
def dubbing_job():
    """Create a sample dubbing job for testing."""
    config = DubbingJobConfig(
        source_language=SupportedLanguage.ENGLISH,
        target_language=SupportedLanguage.HINDI,
        tts_provider=TTSProvider.SARVAM,
        translation_provider=TranslationProvider.GOOGLE,
    )
    return DubbingJob(config=config)


@pytest.fixture
def mock_transcription_result():
    return TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=2000,
                duration_ms=2000, original_text="Hello world",
            ),
        ],
        source_language="en",
        total_duration_ms=2000,
        provider_used=TranscriptionProvider.WHISPER,
    )


@pytest.mark.asyncio
async def test_pipeline_status_transitions(dubbing_job, mock_qc_controller):
    """Test that pipeline progresses through correct status stages."""
    assert dubbing_job.status == JobStatus.PENDING

    statuses_seen = []

    async def track_status(job, status, progress):
        statuses_seen.append(status)
        job.status = status
        job.progress_pct = progress

    with patch("vaaniflow.pipeline.VaaniFlowPipeline._update_status", side_effect=track_status), \
         patch("vaaniflow.pipeline.VaaniFlowPipeline._transcribe") as mock_transcribe, \
         patch("vaaniflow.pipeline.VaaniFlowPipeline._translate") as mock_translate, \
         patch("vaaniflow.pipeline.VaaniFlowPipeline._synthesize") as mock_synthesize, \
         patch("vaaniflow.audio.extractor.AudioExtractor.extract") as mock_extract, \
         patch("vaaniflow.audio.stitcher.AudioStitcher.stitch") as mock_stitch:

        mock_extract.return_value = Path("/tmp/test.wav")
        mock_transcribe.return_value = TranscriptionResult(
            segments=[AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="test")],
            source_language="en", total_duration_ms=1000, provider_used=TranscriptionProvider.WHISPER,
        )
        mock_translate.return_value = TranslationResult(
            segments=[AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="test", translated_text="परीक्षा")],
            source_language=SupportedLanguage.ENGLISH, target_language=SupportedLanguage.HINDI,
            provider_used=TranslationProvider.GOOGLE,
        )
        mock_synthesize.return_value = TTSResult(
            segments=[AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="test", audio_bytes=b"audio")],
            provider_used=TTSProvider.GTTS, total_audio_bytes=5,
        )
        mock_stitch.return_value = Path("/tmp/output.wav")

        from vaaniflow.pipeline import VaaniFlowPipeline
        pipeline = VaaniFlowPipeline()
        await pipeline.run(dubbing_job, Path("/tmp/input.mp4"))

    expected_statuses = [
        JobStatus.TRANSCRIBING,   # stage 1
        JobStatus.TRANSCRIBING,   # stage 2
        JobStatus.TRANSLATING,    # stage 3
        JobStatus.SYNTHESIZING,   # stage 4
        JobStatus.STITCHING,      # stage 5
        JobStatus.COMPLETED,      # done
    ]
    assert statuses_seen == expected_statuses


@pytest.mark.asyncio
async def test_pipeline_sets_failed_on_error(dubbing_job):
    """Test that pipeline sets FAILED status on exception."""
    with patch("vaaniflow.audio.extractor.AudioExtractor.extract") as mock_extract:
        mock_extract.side_effect = Exception("ffmpeg not found")

        from vaaniflow.pipeline import VaaniFlowPipeline
        pipeline = VaaniFlowPipeline()

        with pytest.raises(PipelineError):
            await pipeline.run(dubbing_job, Path("/tmp/input.mp4"))

    assert dubbing_job.status == JobStatus.FAILED
    assert dubbing_job.error_message is not None


def test_dubbing_job_config_validation():
    """Test that source and target language must differ."""
    with pytest.raises(ValueError, match="Source and target language must be different"):
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.ENGLISH,
        )


def test_dubbing_job_config_defaults():
    """Test default config values."""
    config = DubbingJobConfig(target_language=SupportedLanguage.HINDI)
    assert config.source_language == SupportedLanguage.AUTO
    assert config.tts_provider == TTSProvider.SARVAM
    assert config.max_retries == 3
    assert config.timeout_seconds == 30
    assert config.preserve_timing is True


def test_dubbing_job_has_uuid():
    """Test that a new job gets a UUID."""
    config = DubbingJobConfig(target_language=SupportedLanguage.HINDI)
    job = DubbingJob(config=config)
    assert job.job_id is not None
    assert len(job.job_id) == 36  # UUID format
    assert job.status == JobStatus.PENDING


def test_strenum_serialization_plain_values():
    """StrEnum values serialize to plain ISO/string values, never ClassName.MEMBER."""
    assert str(SupportedLanguage.HINDI) == "hi"
    assert f"{SupportedLanguage.AUTO}" == "auto"
    assert str(JobStatus.TRANSCRIBING) == "transcribing"
    assert str(TTSProvider.SARVAM) == "sarvam"
    assert str(TranslationProvider.GOOGLE) == "google"
    assert str(TranscriptionProvider.WHISPER) == "whisper"
    assert str(QCStatus.PASS) == "pass"
    assert str(EmotionLabel.NEUTRAL) == "neutral"


@pytest.mark.asyncio
async def test_auto_source_language_propagates_detected_lang_to_cache_bt_and_lipsync(
    monkeypatch, mock_qc_controller
):
    """source_language=AUTO with Whisper detecting 'en' passes 'en' to cache, back-translation, and lipsync."""
    from vaaniflow.pipeline import VaaniFlowPipeline
    from vaaniflow.quality.back_translation import BackTranslationScore

    monkeypatch.setattr(settings, "lipsync_export_enabled", True)
    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", True)

    job = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.AUTO,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0,
                start_ms=0,
                end_ms=1000,
                duration_ms=1000,
                original_text="Hello world",
            )
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    pipeline = VaaniFlowPipeline()
    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value=None) as mock_cache_get, \
         patch.object(pipeline.cache, "set", return_value=True), \
         patch.object(
             pipeline.translation_providers[TranslationProvider.GOOGLE],
             "translate_batch",
             return_value=["नमस्ते दुनिया"],
         ), \
         patch.object(
             pipeline.back_translation_scorer,
             "score",
             return_value=BackTranslationScore(
                 original_text="Hello world",
                 translated_text="नमस्ते दुनिया",
                 back_translated_text="Hello world",
                 bleu_score=1.0,
                 passed=True,
                 should_retry=False,
             ),
         ) as mock_bt_score, \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             return_value=TTSSynthesisResponse(
                 audio_bytes=_make_wav_bytes(), duration_ms=1000.0, provider="sarvam"
             ),
         ), \
         patch.object(pipeline.stitcher, "stitch", return_value=Path("/tmp/output.wav")), \
         patch.object(
             pipeline.lipsync_exporter, "export", return_value=None
         ) as mock_lipsync_export:
        await pipeline.run(job, Path("/tmp/input.mp4"))

    cache_key = mock_cache_get.call_args.args[0]
    assert cache_key.startswith("en:hi:")
    assert "SupportedLanguage" not in cache_key
    assert "Hello world" not in cache_key
    assert len(cache_key.split(":", 2)[2]) == 64

    bt_kwargs = mock_bt_score.call_args.kwargs
    assert bt_kwargs["source_lang"] == "en"
    assert bt_kwargs["target_lang"] == "hi"

    ls_kwargs = mock_lipsync_export.call_args.kwargs
    assert ls_kwargs["source_language"] == "en"
    assert ls_kwargs["target_language"] == "hi"


@pytest.mark.asyncio
async def test_failure_preserves_active_stage_in_pipeline_error(dubbing_job):
    """When _translate raises during TRANSLATING, job becomes FAILED and error names 'translating'."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    pipeline = VaaniFlowPipeline()
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello"
            )
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline, "_transcribe", return_value=transcription), \
         patch.object(pipeline, "_translate", side_effect=RuntimeError("boom")):
        with pytest.raises(PipelineError) as exc_info:
            await pipeline.run(dubbing_job, Path("/tmp/input.mp4"))

    assert dubbing_job.status == JobStatus.FAILED
    msg = str(exc_info.value)
    assert "translating" in msg
    assert "failed" not in msg.lower().replace("pipeline failed at translating", "")
    assert "JobStatus.TRANSLATING" not in msg


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config_src,config_tgt,detected_src,expected_emotion_lang",
    [
        (SupportedLanguage.ENGLISH, SupportedLanguage.HINDI, "en", "en"),
        (SupportedLanguage.HINDI, SupportedLanguage.ENGLISH, "hi", "hi"),
        (SupportedLanguage.AUTO, SupportedLanguage.ENGLISH, "hi", "hi"),
    ],
)
async def test_emotion_routed_by_effective_source_language_and_stability_forwarded(
    config_src, config_tgt, detected_src, expected_emotion_lang, monkeypatch, mock_qc_controller
):
    """Emotion detection uses effective source language (never target or 'auto') and forwards stability."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    job = DubbingJob(
        config=DubbingJobConfig(
            source_language=config_src,
            target_language=config_tgt,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello"
            )
        ],
        source_language=detected_src,
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )
    excited_emotion = EmotionResult(
        label=EmotionLabel.EXCITED,
        confidence=0.9,
        pitch_mean_hz=260.0,
        energy_rms=0.12,
        tempo_bpm=175.0,
        speaking_rate=1.2,
        pitch_shift=0.2,
        tts_stability=0.4,
    )

    pipeline = VaaniFlowPipeline()
    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value="translated"), \
         patch.object(
             pipeline.emotion_preserver, "detect", return_value=excited_emotion
         ) as mock_detect, \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             return_value=TTSSynthesisResponse(
                 audio_bytes=_make_wav_bytes(), duration_ms=1000.0, provider="sarvam"
             ),
         ) as mock_synth, \
         patch.object(pipeline.stitcher, "stitch", return_value=Path("/tmp/output.wav")):
        await pipeline.run(job, Path("/tmp/input.mp4"))

    assert mock_detect.call_args.kwargs["language"] == expected_emotion_lang
    tts_req = mock_synth.call_args.args[0]
    assert tts_req.stability == pytest.approx(0.4)
    assert tts_req.stability != 0.5


@pytest.mark.asyncio
async def test_bounded_qc_retry_succeeds_on_valid_retry(monkeypatch):
    """Initial silent WAV triggers exactly 1 bounded retry; valid retry completes the job."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "qc_enabled", True)
    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    job = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello"
            )
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )
    silent_wav = _make_wav_bytes(duration_s=2.0, amplitude=0.0)
    valid_wav = _make_wav_bytes(duration_s=1.0, freq=440.0, amplitude=0.5)

    pipeline = VaaniFlowPipeline()
    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value="नमस्ते"), \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             side_effect=[
                 TTSSynthesisResponse(audio_bytes=silent_wav, duration_ms=2000.0, provider="sarvam"),
                 TTSSynthesisResponse(audio_bytes=valid_wav, duration_ms=1000.0, provider="sarvam"),
             ],
         ) as mock_synth, \
         patch.object(pipeline.stitcher, "stitch", return_value=Path("/tmp/output.wav")):
        await pipeline.run(job, Path("/tmp/input.mp4"))

    assert job.status == JobStatus.COMPLETED
    assert mock_synth.call_count == 2


@pytest.mark.asyncio
async def test_bounded_qc_retry_fails_when_retry_still_silent(monkeypatch):
    """When bounded retry still returns silent audio, job fails cleanly with PipelineError."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "qc_enabled", True)
    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    job = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello"
            )
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )
    silent_wav = _make_wav_bytes(duration_s=2.0, amplitude=0.0)

    pipeline = VaaniFlowPipeline()
    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value="नमस्ते"), \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             return_value=TTSSynthesisResponse(
                 audio_bytes=silent_wav, duration_ms=2000.0, provider="sarvam"
             ),
         ) as mock_synth:
        with pytest.raises(PipelineError):
            await pipeline.run(job, Path("/tmp/input.mp4"))

    assert job.status == JobStatus.FAILED
    assert mock_synth.call_count == 2


@pytest.mark.asyncio
async def test_authentication_error_propagates_without_gtts_fallback(monkeypatch):
    """AuthenticationError from primary TTS propagates immediately without falling back to gTTS."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    job = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello"
            )
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    pipeline = VaaniFlowPipeline()
    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value="नमस्ते"), \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             side_effect=AuthenticationError("sarvam", "Invalid key"),
         ), \
         patch.object(
             pipeline.tts_providers[TTSProvider.GTTS],
             "synthesize_with_logging",
         ) as mock_gtts:
        with pytest.raises(PipelineError) as exc_info:
            await pipeline.run(job, Path("/tmp/input.mp4"))

    assert job.status == JobStatus.FAILED
    assert isinstance(exc_info.value.__cause__, AuthenticationError)
    mock_gtts.assert_not_called()


@pytest.mark.asyncio
async def test_pipeline_cleans_up_temp_wavs_on_completion_and_failure(
    tmp_path, monkeypatch, mock_qc_controller
):
    """Real AudioExtractor leaves 0 orphaned temp .wav files on both completion and failure."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    input_wav = tmp_path / "source_input.wav"
    input_wav.write_bytes(_make_wav_bytes(duration_s=1.0, freq=440.0))

    temp_root = Path(tempfile.gettempdir())
    before_wavs = set(temp_root.glob("*.wav"))

    # Case 1: Full completion
    job_ok = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello"
            )
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )
    pipeline = VaaniFlowPipeline()
    with patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value="नमस्ते"), \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             return_value=TTSSynthesisResponse(
                 audio_bytes=_make_wav_bytes(), duration_ms=1000.0, provider="sarvam"
             ),
         ), \
         patch.object(pipeline.stitcher, "stitch", return_value=tmp_path / "out.wav"):
        await pipeline.run(job_ok, input_wav)

    assert not list(temp_root.glob(f"vaaniflow_{job_ok.job_id}_*"))
    assert set(temp_root.glob("*.wav")) == before_wavs

    # Case 2: Mid-pipeline failure after AudioExtractor.extract created temp WAV
    job_fail = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.GOOGLE,
        )
    )
    with patch.object(
        pipeline.transcription_provider, "transcribe", side_effect=RuntimeError("transcribe boom")
    ):
        with pytest.raises(PipelineError):
            await pipeline.run(job_fail, input_wav)

    assert not list(temp_root.glob(f"vaaniflow_{job_fail.job_id}_*"))
    assert set(temp_root.glob("*.wav")) == before_wavs


@pytest.mark.asyncio
async def test_pipeline_close_closes_all_provider_sessions_and_cache():
    """await pipeline.close() closes all provider sessions and cache cleanly."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    pipeline = VaaniFlowPipeline()

    mock_sessions = []
    for provider in [
        *pipeline.tts_providers.values(),
        *pipeline.translation_providers.values(),
    ]:
        if hasattr(provider, "_session"):
            sess = MagicMock()
            sess.closed = False
            sess.close = AsyncMock()
            provider._session = sess
            mock_sessions.append(sess)

    pipeline.transcription_provider.close = AsyncMock()
    pipeline.cache.close = AsyncMock()

    await pipeline.close()

    for sess in mock_sessions:
        sess.close.assert_awaited_once()
    pipeline.transcription_provider.close.assert_awaited_once()
    pipeline.cache.close.assert_awaited_once()


def test_package_version_and_root_hygiene():
    """Verify package version is 2.0.0 and ad-hoc root test scripts are absent."""
    repo_root = Path(__file__).resolve().parents[2]
    assert vaaniflow.__version__ == "2.0.0"
    assert not (repo_root / "test_exception.py").exists()
    assert not (repo_root / "test_extract.py").exists()


@pytest.mark.asyncio
async def test_strict_privacy_mode_blocks_gtts_provider_selection(monkeypatch):
    """Default STRICT_PRIVACY_MODE=True blocks TTSProvider.GTTS at _resolve_tts_providers."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "strict_privacy_mode", True)
    monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", False)

    pipeline = VaaniFlowPipeline()
    cfg = DubbingJobConfig(
        source_language=SupportedLanguage.ENGLISH,
        target_language=SupportedLanguage.HINDI,
        tts_provider=TTSProvider.GTTS,
    )
    with pytest.raises(TTSError, match="STRICT_PRIVACY_MODE"):
        pipeline._resolve_tts_providers(cfg)


@pytest.mark.asyncio
async def test_strict_privacy_mode_blocks_gtts_fallback_on_primary_failure(monkeypatch):
    """When primary TTS fails with non-auth error under STRICT_PRIVACY_MODE=True, gTTS fallback is blocked."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "strict_privacy_mode", True)
    monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", False)
    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    job = DubbingJob(
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.SARVAM,
        )
    )
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello")
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    pipeline = VaaniFlowPipeline()
    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value="नमस्ते"), \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             side_effect=TTSError("sarvam temporary error"),
         ), \
         patch.object(
             pipeline.tts_providers[TTSProvider.GTTS],
             "synthesize_with_logging",
         ) as mock_gtts:
        with pytest.raises(PipelineError) as exc_info:
            await pipeline.run(job, Path("/tmp/input.mp4"))

    assert isinstance(exc_info.value.__cause__, TTSError)
    mock_gtts.assert_not_called()
    assert job.error_message == "Speech synthesis failed"

    # Explicit opt-in allows fallback
    monkeypatch.setattr(settings, "strict_privacy_mode", False)
    monkeypatch.setattr(settings, "allow_unauthenticated_consumer_fallback", True)
    job2 = DubbingJob(config=job.config)
    with patch.object(pipeline.extractor, "extract", return_value=Path("/tmp/extracted.wav")), \
         patch.object(pipeline.transcription_provider, "transcribe", return_value=transcription), \
         patch.object(pipeline.cache, "get", return_value="नमस्ते"), \
         patch.object(
             pipeline.tts_providers[TTSProvider.SARVAM],
             "synthesize_with_logging",
             side_effect=TTSError("sarvam temporary error"),
         ), \
         patch.object(
             pipeline.tts_providers[TTSProvider.GTTS],
             "synthesize_with_logging",
             return_value=TTSSynthesisResponse(
                 audio_bytes=_make_wav_bytes(), duration_ms=1000.0, provider="gtts"
             ),
         ) as mock_gtts_optin, \
         patch.object(pipeline.stitcher, "stitch", return_value=Path("/tmp/out.wav")), \
         patch.object(pipeline.qc_controller, "validate_pipeline_output", return_value=MagicMock(segments=[], retry_segments=[], overall_status=QCStatus.PASS, pass_count=1, warn_count=0, fail_count=0)):
        await pipeline.run(job2, Path("/tmp/input.mp4"))
    mock_gtts_optin.assert_awaited_once()


@pytest.mark.asyncio
async def test_pipeline_sanitizes_job_error_message_and_scopes_cache_by_tenant(monkeypatch):
    """job.error_message strips paths/tracebacks/secrets, and _translate scopes cache key by tenant_id."""
    from vaaniflow.pipeline import VaaniFlowPipeline

    monkeypatch.setattr(settings, "ambient_separation_enabled", False)
    monkeypatch.setattr(settings, "emotion_detection_enabled", False)
    monkeypatch.setattr(settings, "subtitle_generation_enabled", False)
    monkeypatch.setattr(settings, "lipsync_export_enabled", False)
    monkeypatch.setattr(settings, "boundary_optimization_enabled", False)
    monkeypatch.setattr(settings, "back_translation_enabled", False)

    pipeline = VaaniFlowPipeline()
    secret_job = DubbingJob(
        tenant_id="tenant_a",
        config=DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.SARVAM,
            translation_provider=TranslationProvider.SARVAM,
        ),
    )

    leaked_msg = (
        "Traceback (most recent call last):\n"
        r"  File 'C:\Users\admin\secret.py', line 1: "
        "redis://:topsecret@redis:6379 AIzaSyDummyKey123456789012345 /tmp/input.mp4"
    )
    with patch.object(pipeline.extractor, "extract", side_effect=RuntimeError(leaked_msg)):
        with pytest.raises(PipelineError):
            await pipeline.run(secret_job, Path("/tmp/input.mp4"))

    assert secret_job.error_message == "Dubbing pipeline failed at stage 'transcribing'"
    assert "Traceback" not in secret_job.error_message
    assert "topsecret" not in secret_job.error_message
    assert "AIza" not in secret_job.error_message
    assert "/tmp/" not in secret_job.error_message
    assert "C:\\Users" not in secret_job.error_message

    transcription = TranscriptionResult(
        segments=[
            AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Confidential")
        ],
        source_language="en",
        total_duration_ms=1000,
        provider_used=TranscriptionProvider.WHISPER,
    )
    seen_keys: list[str] = []

    async def capture_get(key: str):
        seen_keys.append(key)
        return "गोपनीय"

    with patch.object(pipeline.cache, "get", side_effect=capture_get):
        await pipeline._translate(transcription, secret_job.config, tenant_id="tenant_a")
        await pipeline._translate(transcription, secret_job.config, tenant_id="tenant_b")

    assert len(seen_keys) == 2
    assert seen_keys[0] != seen_keys[1]
    assert "Confidential" not in seen_keys[0]
