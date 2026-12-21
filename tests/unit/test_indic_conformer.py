"""
Unit tests for IndicConformerProvider (P1-08).
Validates Odia + 9 Indic languages, energy/VAD <=30s chunking, non-librosa log-mel,
manifest SHA-256 enforcement, ONNX session injection seam, and Probe 1 zero egress.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import socket
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vaaniflow.config import Settings
from vaaniflow.exceptions import TranscriptionError
from vaaniflow.models import TranscriptionProvider
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.transcription.indic_conformer_provider import (
    INDIC_CONFORMER_SUPPORTED_LANGUAGES,
    IndicConformerProvider,
    chunk_speech_by_energy,
    extract_log_mel_features,
)
from vaaniflow.runtime.hardware_profile import HardwareProfiler


def _write_wav_from_array(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    path.write_bytes(buf.getvalue())
    return path


def _make_speech_like_wav(path: Path, duration_s: float = 2.0, trailing_silence_s: float = 0.0, sr: int = 16000) -> Path:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    tone = 0.4 * np.sin(2.0 * math.pi * 320.0 * t).astype(np.float32)
    if trailing_silence_s > 0.0:
        silence = np.zeros(int(sr * trailing_silence_s), dtype=np.float32)
        audio = np.concatenate([tone, silence])
    else:
        audio = tone
    return _write_wav_from_array(path, audio, sr=sr)


def _setup_synthetic_indic_conformer_dir(tmp_path: Path) -> tuple[Path, Path, Path]:
    models_dir = tmp_path / "models"
    model_dir = models_dir / "indic-conformer-600m"
    assets_dir = model_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    files_payload = {
        "assets/encoder.onnx": b"synthetic-encoder-onnx",
        "assets/ctc_decoder.onnx": b"synthetic-ctc-decoder-onnx",
        "assets/vocab.json": json.dumps(
            {
                "or": ["<blk>", "ନ", "ମ", "ସ", "୍", "ତ", "େ", "▁ଓ", "ଡ଼ି", "ଆ"],
                "hi": ["<blk>", "न", "म", "स", "्", "त", "े", "▁ह", "िं", "दी"],
            },
            ensure_ascii=False,
        ).encode("utf-8"),
    }

    manifest_files = []
    for rel, content in files_payload.items():
        fpath = model_dir / rel
        fpath.write_bytes(content)
        manifest_files.append(
            {
                "path": rel,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )

    manifest_path = tmp_path / "manifest.json"
    manifest_data = {
        "schema_version": "1.0.0",
        "generated_at": "2026-12-19T00:00:00Z",
        "models": [
            {
                "id": "indic-conformer-600m",
                "source": "huggingface",
                "repo_id": "ai4bharat/indic-conformer-600m-multilingual",
                "revision": "2" * 40,
                "files": manifest_files,
                "format": "onnx",
                "license_spdx": "MIT",
                "commercial_safe": True,
                "tier": ["tier1", "tier2", "tier3"],
                "languages": sorted(INDIC_CONFORMER_SUPPORTED_LANGUAGES),
                "role": "asr",
                "gated": True,
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    return manifest_path, models_dir, model_dir


class _FakeEncoderSession:
    def get_inputs(self):
        return [SimpleNamespace(name="audio_signal"), SimpleNamespace(name="length")]

    def run(self, _outputs, feed):
        feats = feed["audio_signal"]
        t_enc = max(4, feats.shape[-1] // 4)
        return [np.ones((1, 16, t_enc), dtype=np.float32)]


class _FakeCTCDecoderSession:
    def __init__(self, token_seq: list[int], vocab_size: int = 10) -> None:
        self._seq = token_seq
        self._vocab_size = vocab_size

    def get_inputs(self):
        return [SimpleNamespace(name="encoder_output")]

    def run(self, _outputs, feed):
        enc = feed["encoder_output"]
        steps = max(len(self._seq), enc.shape[-1])
        logits = np.full((1, steps, self._vocab_size), -10.0, dtype=np.float32)
        for t in range(steps):
            tok = self._seq[t] if t < len(self._seq) else 0
            logits[0, t, tok] = 10.0
        return [logits]


def test_indic_conformer_supported_languages_and_no_nemo_or_librosa():
    assert INDIC_CONFORMER_SUPPORTED_LANGUAGES == {
        "hi",
        "bn",
        "te",
        "mr",
        "ta",
        "gu",
        "kn",
        "ml",
        "pa",
        "or",
    }
    provider = IndicConformerProvider()
    for lang in INDIC_CONFORMER_SUPPORTED_LANGUAGES:
        assert provider.supports_language(lang) is True
    assert provider.supports_language("en") is False
    assert provider.supports_language("fr") is False

    src = Path("vaaniflow/providers/transcription/indic_conformer_provider.py").read_text(
        encoding="utf-8"
    )
    assert "import librosa" not in src
    assert "import nemo" not in src
    assert "run_in_executor" not in src


def test_energy_chunking_caps_chunks_at_30s_and_log_mel_shape():
    sr = 16000
    # 65s continuous speech must split into >= 3 chunks each <= 30.0s
    t = np.linspace(0.0, 65.0, sr * 65, endpoint=False, dtype=np.float32)
    wave_65s = 0.3 * np.sin(2.0 * math.pi * 220.0 * t).astype(np.float32)
    spans = chunk_speech_by_energy(wave_65s, sample_rate=sr, max_chunk_seconds=30.0)
    assert len(spans) >= 3
    for s, e in spans:
        assert (e - s) / float(sr) <= 30.0

    feats = extract_log_mel_features(wave_65s[: sr * 2], sample_rate=sr)
    assert feats.ndim == 3
    assert feats.shape[0] == 1
    assert feats.shape[1] == 80
    assert feats.shape[2] > 100
    assert feats.dtype == np.float32

    # Pure silence produces 0 chunks
    assert chunk_speech_by_energy(np.zeros(sr * 2, dtype=np.float32), sample_rate=sr) == []


@pytest.mark.asyncio
async def test_indic_conformer_odia_and_hindi_transcribe_with_zero_egress(tmp_path, monkeypatch):
    manifest_path, models_dir, model_dir = _setup_synthetic_indic_conformer_dir(tmp_path)
    cfg = Settings(
        offline_mode=True,
        models_dir=str(models_dir),
        model_manifest_path=str(manifest_path),
    )
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)

    # Sequence produces "ନମସ୍ତେ" (with repeated tokens & blanks collapsed)
    odia_tokens = [0, 1, 1, 2, 0, 3, 4, 5, 6, 0]

    def _session_factory(onnx_path: Path, ort_providers: list[str]):
        assert ort_providers == ["CPUExecutionProvider"]
        if onnx_path.name == "encoder.onnx":
            return _FakeEncoderSession()
        return _FakeCTCDecoderSession(odia_tokens)

    blocked_calls: list[str] = []

    def _deny_dns(host, *args, **kwargs):
        if host not in ("127.0.0.1", "localhost", "::1"):
            blocked_calls.append(f"getaddrinfo:{host}")
            raise OSError(f"Probe 1 blocked DNS: {host}")
        return socket.getaddrinfo.__wrapped__(host, *args, **kwargs)  # type: ignore[attr-defined]

    monkeypatch.setattr(socket, "getaddrinfo", _deny_dns)

    provider = IndicConformerProvider(
        model_manager=mgr,
        hardware_profile=t1,
        app_settings=cfg,
        session_factory=_session_factory,
    )

    wav_odia = _make_speech_like_wav(tmp_path / "odia.wav", duration_s=1.5, trailing_silence_s=1.5)
    result = await provider.transcribe(wav_odia, "or")

    assert result.provider_used == TranscriptionProvider.INDIC_CONFORMER
    assert result.source_language == "or"
    assert len(result.segments) == 1
    assert result.segments[0].original_text == "ନମସ୍ତେ"
    # Full WAV duration (3000 ms) from AudioExtractor.get_duration_ms(), including trailing silence
    assert result.total_duration_ms == pytest.approx(3000.0, abs=5.0)
    assert blocked_calls == []

    # Same pipeline handles Hindi
    wav_hi = _make_speech_like_wav(tmp_path / "hindi.wav", duration_s=1.0)
    hi_res = await provider.transcribe(wav_hi, "hi")
    assert hi_res.source_language == "hi"
    assert hi_res.segments[0].original_text == "नमस्ते"

    # Unsupported English raises TranscriptionError
    with pytest.raises(TranscriptionError, match="does not support"):
        await provider.transcribe(wav_odia, "en")


@pytest.mark.asyncio
async def test_indic_conformer_corruption_and_concurrent_lock(tmp_path):
    manifest_path, models_dir, model_dir = _setup_synthetic_indic_conformer_dir(tmp_path)
    cfg = Settings(
        offline_mode=True,
        models_dir=str(models_dir),
        model_manifest_path=str(manifest_path),
    )
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)

    load_calls = 0

    def _slow_session_factory(onnx_path: Path, ort_providers: list[str]):
        nonlocal load_calls
        if onnx_path.name == "encoder.onnx":
            time.sleep(0.05)
            load_calls += 1
            return _FakeEncoderSession()
        return _FakeCTCDecoderSession([1, 2, 3, 4, 5, 6])

    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
    provider = IndicConformerProvider(
        model_manager=mgr,
        hardware_profile=t1,
        app_settings=cfg,
        session_factory=_slow_session_factory,
    )
    wav = _make_speech_like_wav(tmp_path / "or_concurrent.wav", duration_s=1.0)

    results = await asyncio.gather(
        provider.transcribe(wav, "or"),
        provider.transcribe(wav, "or"),
    )
    assert load_calls == 1
    assert all(r.segments[0].original_text == "ନମସ୍ତେ" for r in results)

    # Corrupt encoder.onnx by 1 byte -> fresh ModelManager rejects cleanly
    enc_path = model_dir / "assets" / "encoder.onnx"
    raw = bytearray(enc_path.read_bytes())
    raw[0] ^= 0xFF
    enc_path.write_bytes(bytes(raw))

    fresh_mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
    corrupt_provider = IndicConformerProvider(
        model_manager=fresh_mgr,
        hardware_profile=t1,
        app_settings=cfg,
        session_factory=_slow_session_factory,
    )
    assert await corrupt_provider.health_check() is False
    with pytest.raises(TranscriptionError, match="SHA-256 verification"):
        await corrupt_provider.transcribe(wav, "or")
