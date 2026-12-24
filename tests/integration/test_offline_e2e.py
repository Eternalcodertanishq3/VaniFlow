"""
End-to-end offline integration verification (Phase 4 M5).

Verifies:
1. Full 12-stage offline dubbing on a synthetic .mp4 under Probe 1 zero-egress socket blocking,
   producing dubbed .mp4, .srt, and .vtt with 0 outbound DNS/TCP calls and $0.0 cost.
2. Sequential 6.0 GB VRAM StageModelLeaseManager eviction across stages and full release_all().
3. Odia ('or') auto-routing to IndicConformer, offline IndicConformer preference when verified,
   and offline rejection of cloud ASR/MT/TTS + back-translation cloud alt_provider blocking.
4. Local TTS fallback (Kokoro/Piper -> IndicParler, never gTTS).
5. FastAPI /jobs/, /health/ (<50ms during cold load), and /health/ready offline integration.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from vaaniflow.config import Settings
from vaaniflow.cost import CostTracker
from vaaniflow.exceptions import TranscriptionError, TranslationError, TTSError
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
from vaaniflow.models_manager import ModelManager
from vaaniflow.pipeline import PipelineDependencies, VaaniFlowPipeline
from vaaniflow.providers.transcription.indic_conformer_provider import IndicConformerProvider
from vaaniflow.providers.transcription.whisper_provider import WhisperProvider
from vaaniflow.providers.translation.indictrans2_provider import IndicTrans2Provider
from vaaniflow.providers.tts.indic_parler_provider import IndicParlerTTSProvider
from vaaniflow.runtime.hardware_profile import HardwareProfiler
from vaaniflow.runtime.vram_lease import StageModelLeaseManager


def _is_loopback_host(host: object) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host_str = host.decode(errors="ignore")
    else:
        host_str = str(host)
    return host_str in {"", "localhost", "127.0.0.1", "::1"}


@contextmanager
def probe1_zero_egress_guard(monkeypatch: pytest.MonkeyPatch):
    """
    Probe 1 socket blocker: records and blocks all non-loopback DNS/TCP calls.
    """
    outbound_attempts: list[tuple[str, object]] = []

    orig_connect = socket.socket.connect
    orig_create_connection = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) and address else address
        if not _is_loopback_host(host):
            outbound_attempts.append(("connect", address))
            raise OSError(f"Probe 1 blocked outbound socket.connect to {address!r}")
        return orig_connect(self, address)

    def guarded_create_connection(address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) and address else address
        if not _is_loopback_host(host):
            outbound_attempts.append(("create_connection", address))
            raise OSError(f"Probe 1 blocked outbound socket.create_connection to {address!r}")
        return orig_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(host, port, *args, **kwargs):
        if not _is_loopback_host(host):
            outbound_attempts.append(("getaddrinfo", (host, port)))
            raise socket.gaierror(f"Probe 1 blocked outbound DNS lookup for {host!r}")
        return orig_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield outbound_attempts


def _create_synthetic_mp4(mp4_path: Path, duration_s: float = 2.0) -> Path:
    """Create a real valid .mp4 video+audio file using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available in PATH")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=blue:s=160x120:r=10:d={duration_s}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=16000:duration={duration_s}",
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        "-shortest",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ffmpeg failed creating synthetic mp4: {res.stderr}"
    assert mp4_path.exists() and mp4_path.stat().st_size > 0
    return mp4_path


def _create_synthetic_manifest_and_models(
    tmp_path: Path, model_specs: dict[str, dict[str, bytes]]
) -> tuple[Path, Path]:
    """Write a schema-valid manifest.json + matching model files for ModelManager."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries = []

    meta_map = {
        "faster-whisper-large-v3-turbo": (
            "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
            "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
            "ctranslate2",
            "asr",
        ),
        "indic-conformer-600m": (
            "ai4bharat/indic-conformer-600m-multilingual",
            "2a77d305038dfc502fd9464e7d028b90381976cb",
            "onnx",
            "asr",
        ),
        "indictrans2-en-indic-1b": (
            "ai4bharat/indictrans2-en-indic-1B",
            "89cd0007fd7b9e0693a2fd4404d187e07dac79fd",
            "ctranslate2",
            "mt",
        ),
        "indictrans2-indic-en-1b": (
            "ai4bharat/indictrans2-indic-en-1B",
            "ac3daf0ecd37be3b6957764a9179ab2b07fa9d6a",
            "ctranslate2",
            "mt",
        ),
        "indic-parler-tts": (
            "ai4bharat/indic-parler-tts",
            "660bc53c64ae83150613264111708a0465211237",
            "safetensors",
            "tts",
        ),
    }

    for mid, files_dict in model_specs.items():
        mdir = models_dir / mid
        mdir.mkdir(parents=True, exist_ok=True)
        file_entries = []
        for rel, content in files_dict.items():
            fpath = mdir / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_bytes(content)
            file_entries.append(
                {
                    "path": rel,
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
        repo_id, rev, fmt, role = meta_map[mid]
        manifest_entries.append(
            {
                "id": mid,
                "source": "huggingface",
                "repo_id": repo_id,
                "revision": rev,
                "files": file_entries,
                "format": fmt,
                "license_spdx": "MIT" if fmt != "safetensors" or role == "mt" else "Apache-2.0",
                "commercial_safe": True,
                "tier": ["tier1", "tier2", "tier3"],
                "min_vram_gb": 1.0,
                "min_ram_gb": 2.0,
                "languages": ["en", "hi", "or"],
                "role": role,
                "gated": False,
            }
        )

    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "generated_at": "2026-12-19T00:00:00Z",
                "models": manifest_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path, models_dir


@pytest.mark.asyncio
async def test_full_12_stage_offline_e2e_zero_egress_and_6gb_lease_eviction(tmp_path, monkeypatch):
    """
    Full 12-stage offline dubbing pipeline on a real .mp4 with Probe 1 zero-egress harness:
    extract -> ambient_separate -> transcribe (Whisper local_files_only) -> boundary_optimize ->
    translate (IndicTrans2 + back-translation skipping cloud alt_provider) -> emotion ->
    pronunciation -> IndicParlerTTS -> QC -> stitch -> merge_video_and_audio -> SRT/VTT.
    """
    for env_key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "TORCH_HOME"):
        monkeypatch.delenv(env_key, raising=False)

    input_mp4 = _create_synthetic_mp4(tmp_path / "source.mp4", duration_s=2.0)
    output_dir = tmp_path / "outputs"
    data_dir = tmp_path / "data"
    output_dir.mkdir()
    data_dir.mkdir()

    manifest_path, models_dir = _create_synthetic_manifest_and_models(
        tmp_path,
        {
            "faster-whisper-large-v3-turbo": {"model.bin": b"ct2-whisper-weights"},
            "indictrans2-en-indic-1b": {
                "model.bin": b"ct2-mt-weights",
                "model.SRC": b"spm-src",
                "model.TGT": b"spm-tgt",
            },
            "indictrans2-indic-en-1b": {
                "model.bin": b"ct2-mt-back-weights",
                "model.SRC": b"spm-src",
                "model.TGT": b"spm-tgt",
            },
            "indic-parler-tts": {"model.safetensors": b"parler-safetensors"},
        },
    )

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        OFFLINE_MODE=True,
        VAANIFLOW_HARDWARE_TIER="tier2",
        VAANIFLOW_VRAM_BUDGET_GB=6.0,
        MODELS_DIR=str(models_dir),
        MODEL_MANIFEST_PATH=str(manifest_path),
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(output_dir),
        AMBIENT_SEPARATION_ENABLED=True,
        EMOTION_DETECTION_ENABLED=True,
        BACK_TRANSLATION_ENABLED=True,
        BOUNDARY_OPTIMIZATION_ENABLED=True,
        PRONUNCIATION_CORRECTION_ENABLED=True,
        QC_ENABLED=True,
        SUBTITLE_GENERATION_ENABLED=True,
        LIPSYNC_EXPORT_ENABLED=False,
    )

    # Simulated strict 6.0 GB CUDA VRAM lease manager tracking eviction order
    sim_vram = {"gb": 0.0}
    empty_cache_calls = 0

    def _empty_cache():
        nonlocal empty_cache_calls
        empty_cache_calls += 1
        sim_vram["gb"] = 0.0

    lease_manager = StageModelLeaseManager(
        max_vram_gb=6.0,
        gpu_backend="cuda",
        memory_probe=lambda: sim_vram["gb"],
        empty_cache_fn=_empty_cache,
    )
    profile = HardwareProfiler.detect(
        override_tier="tier2",
        vram_budget_override_gb=6.0,
        gpu_backend_override="cuda",
        vram_gb_override=6.0,
    )
    model_manager = ModelManager(
        manifest_path=manifest_path,
        models_dir=models_dir,
        offline_mode=True,
    )
    tracker = CostTracker.create_isolated()

    # Track Whisper local_files_only=True & condition_on_previous_text=False
    whisper_calls: list[dict] = []

    class FakeWhisperModel:
        def __init__(self, model_source, **kwargs):
            whisper_calls.append({"init_source": model_source, **kwargs})

        def transcribe(self, audio_path, **kwargs):
            whisper_calls.append({"transcribe_kwargs": kwargs})
            segs = [
                SimpleNamespace(start=0.0, end=1.0, text="Hello my dear friend"),
                SimpleNamespace(start=1.0, end=2.0, text="Welcome to India today"),
            ]
            info = SimpleNamespace(language="en", language_probability=0.99)
            return iter(segs), info

    # Track IndicTrans2 offline local inference (including back-translation returning low BLEU to test retry skip!)
    class FakeCT2Translator:
        def translate_batch(self, tokenized, beam_size=4):
            _ = beam_size
            out = []
            for tokens in tokenized:
                joined = " ".join(tokens)
                if "hin_Deva eng_Latn" in joined:
                    # Force low BLEU (< 0.30) to exercise should_retry=True in OFFLINE_MODE!
                    out.append(SimpleNamespace(hypotheses=[["unrelated", "output"]]))
                else:
                    out.append(SimpleNamespace(hypotheses=[["नमस्ते", "मेरे", "दोस्त"]]))
            return out

    class FakeCT2Tokenizer:
        def encode_pieces(self, text: str) -> list[str]:
            return text.split()

        def decode_pieces(self, pieces: list[str]) -> str:
            return " ".join(pieces)

    indictrans2 = IndicTrans2Provider(
        model_manager=model_manager,
        hardware_profile=profile,
        app_settings=cfg,
        device="cpu",
        translator_factory=lambda _d, _m, _b: FakeCT2Translator(),
        tokenizer_factory=lambda _d, _m: FakeCT2Tokenizer(),
    )

    def synthetic_parler_synth(_bundle, _text, _prompt, _req):
        sr = 24000
        t = np.linspace(0.0, 0.9, int(sr * 0.9), endpoint=False, dtype=np.float32)
        wave = 0.35 * np.sin(2.0 * np.pi * 330.0 * t)
        return wave, sr

    indic_parler = IndicParlerTTSProvider(
        model_manager=model_manager,
        app_settings=cfg,
        device="cpu",
        model_loader=lambda _dir, _off: {"loaded": True},
        synthesizer_fn=synthetic_parler_synth,
    )

    whisper = WhisperProvider(
        model_manager=model_manager,
        hardware_profile=profile,
        app_settings=cfg,
        device="cpu",
        compute_type="int8",
    )

    with probe1_zero_egress_guard(monkeypatch) as outbound_calls:
        # Ensure faster_whisper uses our local FakeWhisperModel (zero HF network)
        import sys

        fake_fw_mod = SimpleNamespace(WhisperModel=FakeWhisperModel)
        monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw_mod)

        pipeline = VaaniFlowPipeline(
            deps=PipelineDependencies(
                app_settings=cfg,
                hardware_profile=profile,
                lease_manager=lease_manager,
                model_manager=model_manager,
                cost_tracker=tracker,
                transcription_provider=whisper,
                translation_providers={TranslationProvider.INDICTRANS2: indictrans2},
                tts_providers={TTSProvider.INDIC_PARLER: indic_parler},
            )
        )
        # Ensure offline env guards were applied at pipeline init
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        assert os.environ.get("HF_DATASETS_OFFLINE") == "1"

        # Disable Demucs network fallback and MiniLM download during hermetic offline test
        pipeline.ambient_preserver._demucs_available = False
        pipeline.back_translation_scorer.embedding_scorer._model_load_failed = True

        job = DubbingJob(
            config=DubbingJobConfig(
                source_language=SupportedLanguage.ENGLISH,
                target_language=SupportedLanguage.HINDI,
                tts_provider=TTSProvider.INDIC_PARLER,
                translation_provider=TranslationProvider.INDICTRANS2,
                transcription_provider=TranscriptionProvider.WHISPER,
            )
        )

        # Avoid loading external wav2vec2 weights in hermetic offline run (use calibrated prosodic SER)
        with patch.object(
            pipeline.emotion_preserver,
            "_ensure_english_classifier",
            new=AsyncMock(return_value=None),
        ):
            out_path = await pipeline.run(job, input_mp4)
        await pipeline.close()

    # 1. Zero outbound DNS/TCP calls
    assert outbound_calls == [], f"Unexpected outbound network calls: {outbound_calls}"

    # 2. Dubbed MP4 + SRT + VTT artifacts produced
    assert job.status == JobStatus.COMPLETED
    assert job.progress_pct == 100.0
    assert out_path.exists() and out_path.suffix == ".mp4"
    assert out_path.stat().st_size > 0

    srt_path = output_dir / f"{job.job_id}.srt"
    vtt_path = output_dir / f"{job.job_id}.vtt"
    assert srt_path.exists() and "नमस्ते" in srt_path.read_text(encoding="utf-8")
    assert vtt_path.exists() and "WEBVTT" in vtt_path.read_text(encoding="utf-8")

    # 3. Whisper flags verified (condition_on_previous_text=False, word_timestamps=True, local_files_only=True)
    assert whisper_calls[0]["local_files_only"] is True
    assert whisper_calls[1]["transcribe_kwargs"]["condition_on_previous_text"] is False
    assert whisper_calls[1]["transcribe_kwargs"]["word_timestamps"] is True

    # 4. Sequential 6 GB VRAM eviction & full release verified
    assert len(lease_manager.eviction_history) >= 1
    assert "indic-parler-tts" in lease_manager.eviction_history
    assert lease_manager.resident_model_ids == []
    assert empty_cache_calls >= 1

    # 5. Offline cost is $0.0
    snap = tracker.get_snapshot()
    assert snap["cost_optimization"]["estimated_translation_spent_usd"] == 0.0
    assert snap["tts_costs"].get("indic_parler", {}).get("estimated_cost_usd", 0.0) == 0.0


@pytest.mark.asyncio
async def test_odia_auto_routing_and_offline_provider_guards(tmp_path):
    """
    Verify:
    - Odia ('or') with WHISPER routes automatically to IndicConformerProvider.
    - OFFLINE_MODE=True prefers IndicConformer for Indic languages when verified on disk.
    - OFFLINE_MODE=True blocks AssemblyAI, Google, Sarvam, ElevenLabs, gTTS.
    - Kokoro/Piper fall back to IndicParler (never gTTS) in OFFLINE_MODE=True.
    """
    manifest_path, models_dir = _create_synthetic_manifest_and_models(
        tmp_path,
        {
            "indic-conformer-600m": {
                "assets/encoder.onnx": b"enc",
                "assets/ctc_decoder.onnx": b"dec",
            }
        },
    )
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        OFFLINE_MODE=True,
        MODELS_DIR=str(models_dir),
        MODEL_MANIFEST_PATH=str(manifest_path),
        DATA_DIR=str(tmp_path / "data"),
        OUTPUT_DIR=str(tmp_path / "out"),
    )
    model_manager = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)

    mock_conformer = AsyncMock(spec=IndicConformerProvider)
    mock_conformer.provider_name = "indic_conformer"
    mock_conformer.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            segments=[AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="ନମସ୍କାର")],
            source_language="or",
            total_duration_ms=1000.0,
            provider_used=TranscriptionProvider.INDIC_CONFORMER,
        )
    )
    mock_whisper = AsyncMock(spec=WhisperProvider)
    mock_whisper.provider_name = "whisper"

    pipeline = VaaniFlowPipeline(
        deps=PipelineDependencies(
            app_settings=cfg,
            model_manager=model_manager,
            transcription_provider=mock_whisper,
            transcription_providers={
                TranscriptionProvider.WHISPER: mock_whisper,
                TranscriptionProvider.INDIC_CONFORMER: mock_conformer,
            },
        )
    )

    wav_path = tmp_path / "dummy.wav"
    wav_path.write_bytes(b"RIFF")

    # 1. Odia auto-routes WHISPER -> INDIC_CONFORMER
    res_or = await pipeline._transcribe(
        wav_path,
        DubbingJobConfig(
            source_language=SupportedLanguage.ODIA,
            target_language=SupportedLanguage.ENGLISH,
            transcription_provider=TranscriptionProvider.WHISPER,
        ),
    )
    assert res_or.provider_used == TranscriptionProvider.INDIC_CONFORMER
    mock_conformer.transcribe.assert_awaited_once()
    mock_whisper.transcribe.assert_not_called()

    # 2. Hindi in OFFLINE_MODE=True prefers IndicConformer because manifest asset is verified on disk
    res_hi = await pipeline._transcribe(
        wav_path,
        DubbingJobConfig(
            source_language=SupportedLanguage.HINDI,
            target_language=SupportedLanguage.ENGLISH,
            transcription_provider=TranscriptionProvider.WHISPER,
        ),
    )
    assert res_hi.provider_used == TranscriptionProvider.INDIC_CONFORMER

    # 3. AssemblyAI blocked offline
    with pytest.raises(TranscriptionError, match="OFFLINE_MODE"):
        await pipeline._transcribe(
            wav_path,
            DubbingJobConfig(
                source_language=SupportedLanguage.ENGLISH,
                target_language=SupportedLanguage.HINDI,
                transcription_provider=TranscriptionProvider.ASSEMBLY,
            ),
        )

    # 4. Explicit cloud MT blocked offline
    with pytest.raises(TranslationError, match="OFFLINE_MODE"):
        await pipeline._translate(
            res_or,
            DubbingJobConfig(
                source_language=SupportedLanguage.ODIA,
                target_language=SupportedLanguage.ENGLISH,
                translation_provider=TranslationProvider.SARVAM,
            ),
        )

    # 5. Cloud/consumer TTS blocked offline
    for bad_tts in (TTSProvider.SARVAM, TTSProvider.ELEVENLABS, TTSProvider.GTTS):
        with pytest.raises(TTSError, match="OFFLINE_MODE"):
            pipeline._resolve_tts_providers(
                DubbingJobConfig(
                    source_language=SupportedLanguage.ENGLISH,
                    target_language=SupportedLanguage.HINDI,
                    tts_provider=bad_tts,
                )
            )

    # 6. Kokoro/Piper fallback to IndicParler (never gTTS) even with STRICT_PRIVACY_MODE=True
    primary_kokoro, fallback_kokoro = pipeline._resolve_tts_providers(
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.ODIA,
            tts_provider=TTSProvider.KOKORO,
        )
    )
    assert primary_kokoro.provider_name == "kokoro"
    assert fallback_kokoro is not None and fallback_kokoro.provider_name == "indic_parler"

    primary_parler, fallback_parler = pipeline._resolve_tts_providers(
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            tts_provider=TTSProvider.INDIC_PARLER,
        )
    )
    assert primary_parler.provider_name == "indic_parler"
    assert fallback_parler is None

    # Verify _synthesize_segment falls back from Kokoro (unsupported 'or') -> IndicParler
    with patch.object(
        pipeline.tts_providers[TTSProvider.INDIC_PARLER],
        "synthesize_with_logging",
        new=AsyncMock(
            return_value=SimpleNamespace(audio_bytes=b"RIFFmockwav", duration_ms=500.0, provider="indic_parler")
        ),
    ) as mock_parler_synth:
        seg = AudioSegment(
            index=0,
            start_ms=0,
            end_ms=500,
            duration_ms=500,
            original_text="Hello",
            translated_text="ନମସ୍କାର",
        )
        audio = await pipeline._synthesize_segment(
            seg,
            DubbingJobConfig(
                source_language=SupportedLanguage.ENGLISH,
                target_language=SupportedLanguage.ODIA,
                tts_provider=TTSProvider.KOKORO,
            ),
            primary_kokoro,
            fallback_kokoro,
            emotion=None,
            source_language="en",
        )
        assert audio == b"RIFFmockwav"
        mock_parler_synth.assert_awaited_once()

    await pipeline.close()


@pytest.mark.asyncio
async def test_back_translation_skips_cloud_alt_provider_offline(tmp_path):
    """When OFFLINE_MODE=True and back_translation should_retry=True, cloud SARVAM/GOOGLE retry is skipped."""
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        OFFLINE_MODE=True,
        BACK_TRANSLATION_ENABLED=True,
        DATA_DIR=str(tmp_path / "data"),
        OUTPUT_DIR=str(tmp_path / "out"),
    )
    mock_indictrans2 = MagicMock()
    mock_indictrans2.provider_name = "indictrans2"
    mock_indictrans2.translate_batch = AsyncMock(return_value=["नमस्ते"])
    mock_indictrans2.translate = AsyncMock(return_value="completely different text")

    mock_google = MagicMock()
    mock_google.provider_name = "google"
    mock_google.translate = AsyncMock(side_effect=AssertionError("Must never call Google offline"))

    mock_sarvam = MagicMock()
    mock_sarvam.provider_name = "sarvam"
    mock_sarvam.translate = AsyncMock(side_effect=AssertionError("Must never call Sarvam offline"))

    pipeline = VaaniFlowPipeline(
        deps=PipelineDependencies(
            app_settings=cfg,
            translation_providers={
                TranslationProvider.INDICTRANS2: mock_indictrans2,
                TranslationProvider.GOOGLE: mock_google,
                TranslationProvider.SARVAM: mock_sarvam,
            },
        )
    )
    pipeline.back_translation_scorer.embedding_scorer._model_load_failed = True

    tr = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0,
                start_ms=0,
                end_ms=1000,
                duration_ms=1000,
                original_text="One two three four five",
            )
        ],
        source_language="en",
        total_duration_ms=1000.0,
        provider_used=TranscriptionProvider.WHISPER,
    )
    # Using omitted translation_provider (defaults to INDICTRANS2 when OFFLINE_MODE=True)
    res = await pipeline._translate(
        tr,
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
        ),
    )
    assert res.provider_used == TranslationProvider.INDICTRANS2
    assert res.segments[0].translated_text == "नमस्ते"
    mock_google.translate.assert_not_called()
    mock_sarvam.translate.assert_not_called()
    await pipeline.close()


@pytest.mark.asyncio
async def test_api_offline_jobs_defaults_rejections_and_health_endpoints(tmp_path, monkeypatch):
    """Verify /jobs/ offline defaults/rejections, /health/ready diagnostics, and /health/ < 50ms."""
    for env_key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "TORCH_HOME"):
        monkeypatch.delenv(env_key, raising=False)
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="development",
        VAANIFLOW_API_KEY="offline-api-key",
        OFFLINE_MODE=True,
        VAANIFLOW_HARDWARE_TIER="tier1",
        DATA_DIR=str(data_dir),
        OUTPUT_DIR=str(out_dir),
        DATABASE_URL=f"sqlite+aiosqlite:///{(data_dir / 'offline.db').as_posix()}",
    )
    offline_app = create_app(cfg)

    with TestClient(
        offline_app,
        base_url="http://localhost",
        headers={"X-API-Key": "offline-api-key"},
    ) as client:
        # 1. /health/ready includes offline_mode, hardware_tier, and models_manifest
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        rbody = ready.json()
        assert rbody["offline_mode"] is True
        assert rbody["hardware_tier"] == "tier1"
        assert rbody["models_manifest"]["available"] is True
        assert rbody["models_manifest"]["total_models"] >= 14
        assert "checks" in rbody

        wav_bytes = io.BytesIO(
            b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
            b"\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
        )

        # 2. Cloud providers rejected with HTTP 400 when OFFLINE_MODE=True
        for cloud_tts in ("sarvam", "elevenlabs", "gtts"):
            wav_bytes.seek(0)
            resp = client.post(
                "/jobs/",
                files={"file": ("test.wav", wav_bytes, "audio/wav")},
                data={"target_language": "hi", "source_language": "en", "tts_provider": cloud_tts},
            )
            assert resp.status_code == 400

        for cloud_mt in ("sarvam", "google"):
            wav_bytes.seek(0)
            resp = client.post(
                "/jobs/",
                files={"file": ("test.wav", wav_bytes, "audio/wav")},
                data={"target_language": "hi", "source_language": "en", "translation_provider": cloud_mt},
            )
            assert resp.status_code == 400

        wav_bytes.seek(0)
        resp_asm = client.post(
            "/jobs/",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
            data={
                "target_language": "hi",
                "source_language": "en",
                "transcription_provider": "assemblyai",
            },
        )
        assert resp_asm.status_code == 400

        # 3. Omitted providers resolve to IndicParler + IndicTrans2 + IndicConformer (for Odia)
        wav_bytes.seek(0)
        ok_resp = client.post(
            "/jobs/",
            files={"file": ("odia.wav", wav_bytes, "audio/wav")},
            data={"target_language": "hi", "source_language": "or"},
        )
        assert ok_resp.status_code == 202
        job_id = ok_resp.json()["job_id"]

        saved_job = await offline_app.state.container.job_repo.get(job_id)
        assert saved_job is not None
        assert saved_job.config.tts_provider == TTSProvider.INDIC_PARLER
        assert saved_job.config.translation_provider == TranslationProvider.INDICTRANS2
        assert saved_job.config.transcription_provider == TranscriptionProvider.INDIC_CONFORMER

    # 4. Concurrent GET /health/ stays < 50ms during simulated cold model load
    transport = httpx.ASGITransport(app=offline_app)
    latencies_ms: list[float] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as aclient:
        cold_load = asyncio.create_task(asyncio.to_thread(time.sleep, 0.15))
        try:

            async def ping():
                t0 = time.perf_counter()
                r = await aclient.get("/health/")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                assert r.status_code == 200
                assert r.json() == {"status": "ok"}

            await asyncio.gather(*[ping() for _ in range(8)])
        finally:
            await cold_load

    assert max(latencies_ms) < 50.0, f"GET /health/ exceeded 50ms: {latencies_ms}"


@pytest.mark.asyncio
async def test_unload_stage_object_clears_indic_conformer_sessions_on_eviction(tmp_path):
    """Evicting IndicConformerProvider clears its dataclass _sessions to None under 6 GB budget."""
    from vaaniflow.providers.transcription.indic_conformer_provider import IndicConformerSessions

    lease_mgr = StageModelLeaseManager(max_vram_gb=6.0, gpu_backend="cuda")
    conformer = IndicConformerProvider()
    conformer._sessions = IndicConformerSessions(
        model_dir=tmp_path,
        encoder=MagicMock(),
        ctc_decoder=MagicMock(),
        joint_enc=MagicMock(),
        joint_post_nets={"or": MagicMock()},
    )

    async with lease_mgr.acquire(
        "indic-conformer-600m",
        1.5,
        lambda: conformer,
        VaaniFlowPipeline._unload_stage_object,
    ) as leased:
        assert leased is conformer
        assert conformer._sessions is not None

    # Acquiring a 5.0 GB model under 6.0 GB ceiling must evict indic-conformer-600m and clear _sessions
    async with lease_mgr.acquire("next-heavy-stage", 5.0, lambda: object()):
        pass

    assert "indic-conformer-600m" in lease_mgr.eviction_history
    assert conformer._sessions is None
    await lease_mgr.release_all()


@pytest.mark.asyncio
async def test_translate_back_translation_acquires_reverse_mt_lease_under_6gb_budget(tmp_path):
    """
    Back-translation QA must release the forward MT lease first, then acquire the reverse
    MT lease (indictrans2-indic-en-1b) and keep peak used_vram_gb <= 6.0 GB.
    """
    manifest_path, models_dir = _create_synthetic_manifest_and_models(
        tmp_path,
        {
            "indictrans2-en-indic-1b": {
                "model.bin": b"ct2-forward",
                "model.SRC": b"spm-src",
                "model.TGT": b"spm-tgt",
            },
            "indictrans2-indic-en-1b": {
                "model.bin": b"ct2-reverse",
                "model.SRC": b"spm-src",
                "model.TGT": b"spm-tgt",
            },
        },
    )
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        OFFLINE_MODE=True,
        VAANIFLOW_HARDWARE_TIER="tier2",
        VAANIFLOW_VRAM_BUDGET_GB=6.0,
        BACK_TRANSLATION_ENABLED=True,
        MODELS_DIR=str(models_dir),
        MODEL_MANIFEST_PATH=str(manifest_path),
        DATA_DIR=str(tmp_path / "data"),
        OUTPUT_DIR=str(tmp_path / "out"),
    )
    profile = HardwareProfiler.detect(
        override_tier="tier2",
        vram_budget_override_gb=6.0,
        gpu_backend_override="cuda",
        vram_gb_override=6.0,
    )
    lease_mgr = StageModelLeaseManager(max_vram_gb=6.0, gpu_backend="cuda")

    acquired_sequence: list[tuple[str, float, float]] = []
    orig_acquire = lease_mgr.acquire

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def tracked_acquire(model_id, required_vram_gb, loader_fn, unloader_fn=None):
        async with orig_acquire(model_id, required_vram_gb, loader_fn, unloader_fn) as obj:
            acquired_sequence.append((model_id, required_vram_gb, lease_mgr.used_vram_gb))
            assert lease_mgr.used_vram_gb <= 6.0, f"VRAM ceiling exceeded: {lease_mgr.used_vram_gb} GB on {model_id}"
            yield obj

    lease_mgr.acquire = tracked_acquire  # type: ignore[method-assign]

    # Pre-seed an idle Whisper 2.5 GB model as left over from Stage 3
    async with lease_mgr.acquire("faster-whisper-large-v3-turbo", 2.5, lambda: object()):
        pass

    class FakeCT2Translator:
        def translate_batch(self, tokenized, beam_size=4):
            _ = beam_size
            out = []
            for tokens in tokenized:
                joined = " ".join(tokens)
                if "hin_Deva eng_Latn" in joined:
                    out.append(SimpleNamespace(hypotheses=[["hello", "my", "dear", "friend"]]))
                else:
                    out.append(SimpleNamespace(hypotheses=[["नमस्ते", "मेरे", "प्रिय", "मित्र"]]))
            return out

    class FakeCT2Tokenizer:
        def encode_pieces(self, text: str) -> list[str]:
            return text.split()

        def decode_pieces(self, pieces: list[str]) -> str:
            return " ".join(pieces)

    model_manager = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
    indictrans2 = IndicTrans2Provider(
        model_manager=model_manager,
        hardware_profile=profile,
        app_settings=cfg,
        device="cpu",
        translator_factory=lambda _d, _m, _b: FakeCT2Translator(),
        tokenizer_factory=lambda _d, _m: FakeCT2Tokenizer(),
    )

    pipeline = VaaniFlowPipeline(
        deps=PipelineDependencies(
            app_settings=cfg,
            hardware_profile=profile,
            lease_manager=lease_mgr,
            model_manager=model_manager,
            translation_providers={TranslationProvider.INDICTRANS2: indictrans2},
        )
    )
    pipeline.back_translation_scorer.embedding_scorer._model_load_failed = True

    tr = TranscriptionResult(
        segments=[
            AudioSegment(
                index=0,
                start_ms=0,
                end_ms=1000,
                duration_ms=1000,
                original_text="hello my dear friend",
            )
        ],
        source_language="en",
        total_duration_ms=1000.0,
        provider_used=TranscriptionProvider.WHISPER,
    )

    res = await pipeline._translate(
        tr,
        DubbingJobConfig(
            source_language=SupportedLanguage.ENGLISH,
            target_language=SupportedLanguage.HINDI,
            translation_provider=TranslationProvider.INDICTRANS2,
        ),
    )
    assert res.segments[0].translated_text == "नमस्ते मेरे प्रिय मित्र"

    lease_ids = [item[0] for item in acquired_sequence]
    assert "indictrans2-en-indic-1b" in lease_ids
    assert "indictrans2-indic-en-1b" in lease_ids
    assert lease_ids.index("indictrans2-en-indic-1b") < lease_ids.index("indictrans2-indic-en-1b")
    assert max(item[2] for item in acquired_sequence) <= 6.0
    assert "faster-whisper-large-v3-turbo" in lease_mgr.eviction_history
    assert "indictrans2-en-indic-1b" in lease_mgr.eviction_history

    await pipeline.close()
