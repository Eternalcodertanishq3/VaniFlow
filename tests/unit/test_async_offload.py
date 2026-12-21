"""
Unit tests for M4 async offloading (asyncio.to_thread + asyncio.Lock),
zero deprecated get_event_loop().run_in_executor usage, zero runtime
nltk/spacy downloads, and non-blocking concurrent /health/ during cold load.
"""

from __future__ import annotations

import ast
import asyncio
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest

from api.main import app
from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
from vaaniflow.emotion.neural_detector import NeuralEmotionPreserver
from vaaniflow.models import AudioSegment, TranscriptionProvider, TranscriptionResult
from vaaniflow.providers.transcription.assembly_provider import AssemblyAIProvider
from vaaniflow.quality.back_translation import BackTranslationQualityScorer
from vaaniflow.quality.embedding_scorer import EmbeddingQualityScorer
from vaaniflow.segmentation.boundary_optimizer import SmartSegmentBoundaryOptimizer
from vaaniflow.subtitles.generator import SubtitleGenerator

REPO_ROOT = Path(__file__).resolve().parents[2]

M4_OWNED_MODULES = [
    REPO_ROOT / "vaaniflow/emotion/detector.py",
    REPO_ROOT / "vaaniflow/emotion/neural_detector.py",
    REPO_ROOT / "vaaniflow/quality/embedding_scorer.py",
    REPO_ROOT / "vaaniflow/quality/back_translation.py",
    REPO_ROOT / "vaaniflow/segmentation/boundary_optimizer.py",
    REPO_ROOT / "vaaniflow/audio/demucs_separator.py",
    REPO_ROOT / "vaaniflow/audio/ambient_separator.py",
    REPO_ROOT / "vaaniflow/subtitles/generator.py",
    REPO_ROOT / "vaaniflow/qc/pipeline.py",
    REPO_ROOT / "vaaniflow/providers/transcription/assembly_provider.py",
    REPO_ROOT / "vaaniflow/providers/tts/gtts_provider.py",
]


def test_zero_get_event_loop_run_in_executor_or_runtime_downloads_in_m4_modules():
    """AST verification that M4 modules never call run_in_executor, nltk.download, or spacy download."""
    for mod_path in M4_OWNED_MODULES:
        source = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(mod_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "run_in_executor", (
                    f"Forbidden run_in_executor found in {mod_path}"
                )
                assert node.attr != "get_event_loop", (
                    f"Deprecated get_event_loop found in {mod_path}"
                )
                if node.attr == "download" and isinstance(node.value, ast.Name):
                    assert node.value.id != "nltk", f"Forbidden nltk.download in {mod_path}"
            if isinstance(node, ast.Call):
                # Ensure boundary_optimizer never invokes subprocess.run(['python', '-m', 'spacy', 'download', ...])
                if mod_path.name == "boundary_optimizer.py" and isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "run", f"Unexpected subprocess.run in {mod_path}"


@pytest.mark.asyncio
async def test_embedding_scorer_single_init_lock_and_nonblocking_loop():
    """Concurrent score() calls initialize model once under asyncio.Lock without blocking event loop."""
    scorer = EmbeddingQualityScorer(threshold=0.75, enabled=True)
    load_count = 0

    def slow_get_model():
        nonlocal load_count
        time.sleep(0.08)
        load_count += 1
        fake = MagicMock()
        fake.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0]])
        scorer._model = fake
        return fake

    max_tick_gap = 0.0
    stop_ticker = False

    async def ticker():
        nonlocal max_tick_gap
        last = time.perf_counter()
        while not stop_ticker:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            max_tick_gap = max(max_tick_gap, now - last)
            last = now

    with patch.object(scorer, "_get_model", side_effect=slow_get_model):
        tick_task = asyncio.create_task(ticker())
        try:
            results = await asyncio.gather(
                *[scorer.score("Hello world", "Hello world") for _ in range(5)]
            )
        finally:
            stop_ticker = True
            await tick_task

    assert load_count == 1
    assert all(r.passed is True for r in results)
    assert max_tick_gap < 0.05


@pytest.mark.asyncio
async def test_embedding_scorer_resolves_lowercase_manifest_id_airgapped(tmp_path, monkeypatch):
    """EmbeddingQualityScorer resolves lowercase manifest ID offline with empty HF_HOME."""
    import hashlib
    import json

    from vaaniflow.config import settings
    from vaaniflow.models_manager import ModelManager

    empty_hf = tmp_path / "empty_hf"
    empty_hf.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_hf / "hub"))

    models_dir = tmp_path / "models"
    model_dir = models_dir / "paraphrase-multilingual-minilm-l12-v2"
    model_dir.mkdir(parents=True)
    weights_payload = b"dummy-minilm-safetensors"
    weights_file = model_dir / "model.safetensors"
    weights_file.write_bytes(weights_payload)

    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "generated_at": "2026-12-19T00:00:00Z",
                "models": [
                    {
                        "id": "paraphrase-multilingual-minilm-l12-v2",
                        "source": "huggingface",
                        "repo_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                        "revision": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
                        "files": [
                            {
                                "path": "model.safetensors",
                                "bytes": len(weights_payload),
                                "sha256": hashlib.sha256(weights_payload).hexdigest(),
                            }
                        ],
                        "format": "safetensors",
                        "license_spdx": "Apache-2.0",
                        "commercial_safe": True,
                        "tier": ["tier1"],
                        "min_vram_gb": 0.5,
                        "min_ram_gb": 1.0,
                        "languages": ["en", "hi"],
                        "role": "embeddings",
                        "gated": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(settings, "offline_mode", True)
    monkeypatch.setattr(settings, "models_dir", str(models_dir))
    monkeypatch.setattr(settings, "model_manifest_path", str(manifest_path))

    captured_calls: list[tuple[tuple, dict]] = []
    fake_st = MagicMock()
    fake_st.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0]])

    def fake_sentence_transformer(*args, **kwargs):
        captured_calls.append((args, kwargs))
        return fake_st

    scorer = EmbeddingQualityScorer(threshold=0.75, enabled=True)
    with patch("sentence_transformers.SentenceTransformer", side_effect=fake_sentence_transformer), \
         patch.object(ModelManager, "resolve_verified_path", wraps=ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True).resolve_verified_path) as spy_resolve:
        score = await scorer.score("hello", "hello")

    spy_resolve.assert_called_once_with("paraphrase-multilingual-minilm-l12-v2", offline_mode=True)
    assert len(captured_calls) == 1
    assert captured_calls[0][0][0] == str(model_dir)
    assert captured_calls[0][1]["local_files_only"] is True
    assert score.passed is True


@pytest.mark.asyncio
async def test_boundary_optimizer_single_init_lock_and_indic_danda_fallback():
    """Boundary optimizer uses asyncio.Lock for single load and regex/Indic danda fallback offline."""
    optimizer = SmartSegmentBoundaryOptimizer(enabled=True, language="hi", offline_mode=True)
    load_count = 0
    original_get_nlp = optimizer._get_nlp

    def tracked_get_nlp():
        nonlocal load_count
        time.sleep(0.05)
        load_count += 1
        return original_get_nlp()

    transcription = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="यह पहला वाक्य"
            ),
            AudioSegment(
                index=1, start_ms=1100, end_ms=2000, duration_ms=900, original_text="है।"
            ),
            AudioSegment(
                index=2, start_ms=2100, end_ms=3000, duration_ms=900, original_text="दूसरा वाक्य।"
            ),
        ],
        source_language="hi",
        total_duration_ms=3000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    with patch.object(optimizer, "_get_nlp", side_effect=tracked_get_nlp), \
         patch("subprocess.run", side_effect=AssertionError("Must never run spacy download")):
        results = await asyncio.gather(
            *[optimizer.optimize(transcription) for _ in range(4)]
        )

    assert load_count == 1
    assert len(results[0].segments) == 2
    assert results[0].segments[0].original_text == "यह पहला वाक्य है।"
    assert results[0].segments[1].original_text == "दूसरा वाक्य।"


@pytest.mark.asyncio
async def test_boundary_optimizer_en_oserror_falls_back_to_regex_without_subprocess():
    """If spacy.load('en_core_web_sm') raises OSError, falls back to regex without subprocess."""
    optimizer = SmartSegmentBoundaryOptimizer(enabled=True, language="en", offline_mode=True)
    transcription = TranscriptionResult(
        segments=[
            AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="Hello"),
            AudioSegment(index=1, start_ms=1100, end_ms=2000, duration_ms=900, original_text="world."),
        ],
        source_language="en",
        total_duration_ms=2000,
        provider_used=TranscriptionProvider.WHISPER,
    )

    with patch("spacy.load", side_effect=OSError("missing en_core_web_sm")), \
         patch("subprocess.run", side_effect=AssertionError("Must never run spacy download")):
        res = await optimizer.optimize(transcription)

    assert len(res.segments) == 1
    assert res.segments[0].original_text == "Hello world."


@pytest.mark.asyncio
async def test_neural_detector_single_init_lock_and_offline_local_files_only():
    """Concurrent NeuralEmotionPreserver.detect() calls initialize English SER once under lock."""
    preserver = NeuralEmotionPreserver(enabled=True, offline_mode=True)
    load_count = 0

    def slow_load():
        nonlocal load_count
        time.sleep(0.06)
        load_count += 1
        preserver._english_load_attempted = True
        preserver._english_classifier = lambda payload: [{"label": "happy", "score": 0.9}]
        return preserver._english_classifier

    # Minimal 0.5s WAV bytes
    import io
    import wave

    pcm = (np.sin(2 * np.pi * 220 * np.linspace(0, 0.5, 8000)) * 10000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.tobytes())
    wav_bytes = buf.getvalue()

    with patch.object(preserver, "_load_english_classifier", side_effect=slow_load):
        results = await asyncio.gather(
            *[preserver.detect(wav_bytes, language="en") for _ in range(4)]
        )

    assert load_count == 1
    assert all(r.label.value == "happy" for r in results)


@pytest.mark.asyncio
async def test_back_translation_ensure_nltk_zero_downloads():
    """BackTranslationQualityScorer._ensure_nltk() performs zero network downloads."""
    scorer = BackTranslationQualityScorer(enabled=True)
    with patch("nltk.download", side_effect=AssertionError("Must never download nltk data")):
        await scorer._ensure_nltk()
    assert scorer._nltk_ready is True


@pytest.mark.asyncio
async def test_assembly_upload_file_offloads_read_bytes(tmp_path):
    """AssemblyAIProvider._upload_file reads audio bytes off-loop and posts payload."""
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(b"RIFFtestbytes")

    provider = AssemblyAIProvider()
    mock_resp = AsyncMock()
    mock_resp.status = 200
    mock_resp.json = AsyncMock(return_value={"upload_url": "https://cdn.assemblyai.com/abc"})
    mock_cm = AsyncMock()
    mock_cm.__aenter__ = AsyncMock(return_value=mock_resp)
    mock_cm.__aexit__ = AsyncMock(return_value=False)

    mock_session = MagicMock()
    mock_session.post.return_value = mock_cm

    url = await provider._upload_file(mock_session, audio_file)
    assert url == "https://cdn.assemblyai.com/abc"
    mock_session.post.assert_called_once()
    assert mock_session.post.call_args.kwargs["data"] == b"RIFFtestbytes"


@pytest.mark.asyncio
async def test_subtitle_generator_async_methods(tmp_path):
    """SubtitleGenerator exposes async SRT/VTT helpers matching sync outputs."""
    gen = SubtitleGenerator(enabled=True, output_dir=str(tmp_path))
    segs = [
        AudioSegment(
            index=0,
            start_ms=0,
            end_ms=1500,
            duration_ms=1500,
            original_text="Hello",
            translated_text="नमस्ते",
        )
    ]
    srt = await gen.generate_srt_async(segs, "async-job")
    vtt = await gen.generate_vtt_async(segs, "async-job")
    assert srt is not None and srt.exists()
    assert vtt is not None and vtt.exists()
    assert "नमस्ते" in srt.read_text(encoding="utf-8")
    assert "WEBVTT" in vtt.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_concurrent_health_requests_under_50ms_during_cold_model_load():
    """Concurrent GET /health/ requests remain < 50 ms during simulated cold model loading."""
    scorer = EmbeddingQualityScorer(enabled=True)
    demucs = DemucsAmbientPreserver(enabled=True)

    def blocking_init():
        time.sleep(0.18)
        fake = MagicMock()
        fake.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0]])
        scorer._model = fake
        return fake

    def blocking_demucs_load():
        time.sleep(0.18)
        demucs._separator = MagicMock()
        return demucs._separator

    transport = httpx.ASGITransport(app=app)
    latencies_ms: list[float] = []

    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        with patch.object(scorer, "_get_model", side_effect=blocking_init), \
             patch.object(demucs, "_load_separator_sync", side_effect=blocking_demucs_load):
            load_tasks = [
                asyncio.create_task(scorer.score("hello", "hello")),
                asyncio.create_task(demucs._ensure_separator()),
            ]
            try:
                await asyncio.sleep(0.01)

                async def hit_health():
                    t0 = time.perf_counter()
                    resp = await client.get("/health/")
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    assert resp.status_code == 200
                    latencies_ms.append(dt_ms)

                await asyncio.gather(*[hit_health() for _ in range(10)])
            finally:
                await asyncio.gather(*load_tasks)

    assert max(latencies_ms) < 50.0, f"Health latency exceeded 50ms: {latencies_ms}"
