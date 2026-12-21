"""
Unit tests for Phase 5 zero-shot voice cloning providers (IndicF5, Chatterbox),
ForcedAligner, translation glossary & chunking helpers, chrF++, and direct semantic QE.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from vaaniflow.config import Settings
from vaaniflow.exceptions import TTSError
from vaaniflow.models import AudioSegment, TranscriptionProvider, TranscriptionResult
from vaaniflow.providers.transcription.aligner import ForcedAligner
from vaaniflow.providers.translation.glossary import (
    estimate_target_char_budget,
    lock_glossary_terms,
    restore_glossary_terms,
    split_text_for_limit,
)
from vaaniflow.providers.tts.base import TTSSynthesisRequest
from vaaniflow.providers.tts.chatterbox_provider import ChatterboxTTSProvider
from vaaniflow.providers.tts.indicf5_provider import IndicF5TTSProvider
from vaaniflow.quality.back_translation import BackTranslationQualityScorer, compute_chrf_plus_plus
from vaaniflow.quality.embedding_scorer import EmbeddingQualityScorer


def _write_padded_tone_wav(path: Path, sr: int = 16000) -> Path:
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)
    t = np.arange(sr, dtype=np.float32) / float(sr)
    tone = (0.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    audio = np.concatenate([silence, tone, silence])
    pcm = np.clip(audio * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


@pytest.mark.asyncio
async def test_indicf5_consent_language_and_gpu_gates(tmp_path: Path):
    ref_wav = _write_padded_tone_wav(tmp_path / "ref.wav")
    cfg = Settings(OFFLINE_MODE=True, ALLOW_CPU_VOICE_CLONING=False)
    provider = IndicF5TTSProvider(app_settings=cfg)

    assert provider.supports_language("or") is True
    assert provider.supports_language("hi") is True
    assert provider.supports_language("en") is False

    # Missing consent rejected
    with pytest.raises(TTSError, match="clone_consent_attested"):
        await provider.synthesize(
            TTSSynthesisRequest(
                text="नमस्ते",
                language="hi",
                reference_audio_path=str(ref_wav),
                clone_consent_attested=False,
            )
        )

    # Unsupported language rejected
    with pytest.raises(TTSError, match="does not support"):
        await provider.synthesize(
            TTSSynthesisRequest(
                text="Hello",
                language="en",
                reference_audio_path=str(ref_wav),
                clone_consent_attested=True,
            )
        )

    # Missing ref path rejected
    with pytest.raises(TTSError, match="reference_audio_path"):
        await provider.synthesize(
            TTSSynthesisRequest(
                text="नमस्ते",
                language="hi",
                clone_consent_attested=True,
            )
        )

    # CPU-only rejected unless override enabled
    provider._hardware_profile = MagicMock(gpu_backend="cpu")
    with pytest.raises(TTSError, match="Tier 2/3 GPU"):
        await provider.synthesize(
            TTSSynthesisRequest(
                text="नमस्ते",
                language="hi",
                reference_audio_path=str(ref_wav),
                clone_consent_attested=True,
            )
        )

    # With consent + mocked GPU model, generates 24kHz WAV
    provider._hardware_profile = MagicMock(gpu_backend="cuda")
    provider._model = lambda text, ref_audio_path, ref_text: np.sin(
        np.linspace(0, 100, 24000, dtype=np.float32)
    )
    resp = await provider.synthesize(
        TTSSynthesisRequest(
            text="नमस्ते दुनिया",
            language="hi",
            reference_audio_path=str(ref_wav),
            reference_text="नमस्ते",
            clone_consent_attested=True,
        )
    )
    assert resp.audio_bytes.startswith(b"RIFF")
    assert resp.duration_ms == pytest.approx(1000.0, abs=1.0)
    provider.unload()
    assert provider._model is None


@pytest.mark.asyncio
async def test_chatterbox_consent_and_synthesis(tmp_path: Path):
    ref_wav = _write_padded_tone_wav(tmp_path / "ref.wav")
    cfg = Settings(OFFLINE_MODE=True, ALLOW_CPU_VOICE_CLONING=True)
    provider = ChatterboxTTSProvider(app_settings=cfg)

    assert provider.supports_language("en") is True
    assert provider.supports_language("hi") is True
    assert provider.supports_language("ta") is False

    with pytest.raises(TTSError, match="clone_consent_attested"):
        await provider.synthesize(
            TTSSynthesisRequest(
                text="Hello world",
                language="en",
                reference_audio_path=str(ref_wav),
                clone_consent_attested=False,
            )
        )

    mock_model = MagicMock()
    mock_model.sr = 24000
    mock_model.generate.return_value = np.zeros(12000, dtype=np.float32)
    provider._model = mock_model

    resp = await provider.synthesize(
        TTSSynthesisRequest(
            text="Hello world",
            language="en",
            reference_audio_path=str(ref_wav),
            clone_consent_attested=True,
        )
    )
    assert resp.audio_bytes.startswith(b"RIFF")
    assert resp.duration_ms == pytest.approx(500.0, abs=1.0)
    assert provider.WATERMARK_BACKEND == "perth"


@pytest.mark.asyncio
async def test_forced_aligner_trims_silence_and_emits_word_timestamps(tmp_path: Path):
    wav_path = _write_padded_tone_wav(tmp_path / "padded.wav")
    tx = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0,
                start_ms=0.0,
                end_ms=2000.0,
                duration_ms=2000.0,
                original_text="Hello world today",
            )
        ],
        source_language="hi",  # exercises energy-proportional path without wav2vec2 download
        total_duration_ms=2000.0,
        provider_used=TranscriptionProvider.WHISPER,
    )
    aligner = ForcedAligner(enabled=True, offline_mode=True)
    aligned = await aligner.align(wav_path, tx)
    seg = aligned.segments[0]
    assert seg.start_ms >= 450.0
    assert seg.end_ms <= 1550.0
    assert seg.word_timestamps is not None
    assert [w.word for w in seg.word_timestamps] == ["Hello", "world", "today"]
    assert seg.word_timestamps[0].start_ms == pytest.approx(seg.start_ms, abs=1.0)
    assert seg.word_timestamps[-1].end_ms == pytest.approx(seg.end_ms, abs=1.0)


def test_glossary_locking_and_restoration():
    glossary = {"VaaniFlow": "वाणीफ़्लो", "AI": "एआई"}
    locked, repl = lock_glossary_terms("Welcome to VaaniFlow AI studio", glossary)
    assert "VaaniFlow" not in locked
    assert "AI" not in locked
    restored = restore_glossary_terms(f"स्वागत है {locked} में", repl)
    assert "वाणीफ़्लो" in restored
    assert "एआई" in restored

    # Handles mutated whitespace/casing around placeholder
    mutated = restore_glossary_terms("स्वागत है VFGLOSS_0 में", {"__VFGLOSS_0__": "वाणीफ़्लो"})
    assert "वाणीफ़्लो" in mutated


def test_split_text_for_limit_and_duration_budget():
    long_hindi = "। ".join([f"यह वाक्य संख्या {i} है" for i in range(80)]) + "।"
    chunks = split_text_for_limit(long_hindi, max_chars=900)
    assert len(chunks) > 1
    assert all(len(c) <= 900 for c in chunks)

    budget_hi = estimate_target_char_budget(3000.0, "hi")
    budget_en = estimate_target_char_budget(3000.0, "en")
    assert budget_hi > 0 and budget_en > budget_hi


def test_chrf_plus_plus():
    assert compute_chrf_plus_plus("hello world", "hello world") == pytest.approx(1.0)
    assert compute_chrf_plus_plus("", "hello") == 0.0
    # Indic morphological similarity gets meaningful credit
    sim = compute_chrf_plus_plus("தமிழ் மொழியில்", "தமிழ் மொழியானது")
    assert sim > 0.5
    low = compute_chrf_plus_plus("the quick brown fox", "zzzz yyy xxx")
    assert low < 0.2


@pytest.mark.asyncio
async def test_direct_semantic_qe_and_indic_model_defaults():
    scorer = BackTranslationQualityScorer(enabled=True, embedding_threshold=0.75)
    assert scorer.embedding_scorer.MANIFEST_MODEL_ID == "multilingual-e5-small"

    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.9, 0.1], [0.89, 0.12]])
    scorer.embedding_scorer._model = mock_model

    for lang in ("or", "pa", "ta", "te"):
        res = await scorer.score_direct("Hello friend", "translated text", "en", lang)
        assert res.passed is True
        assert res.should_retry is False
        assert res.embedding_similarity > 0.9

    empty_res = await scorer.score_direct("Hello friend", "", "en", "or")
    assert empty_res.passed is False
    assert empty_res.should_retry is True

    # Explicit bge-m3 override supported
    bge = EmbeddingQualityScorer(model_id="bge-m3")
    assert bge.MANIFEST_MODEL_ID == "bge-m3"
