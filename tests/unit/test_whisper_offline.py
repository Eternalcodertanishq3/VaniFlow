"""
Unit tests for WhisperProvider offline ASR upgrades (P1-08).
Includes Probe 1 socket-blocked zero-egress checks and real cached faster-whisper-small test.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import socket
import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vaaniflow.config import Settings
from vaaniflow.exceptions import TranscriptionError
from vaaniflow.models import TranscriptionProvider
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.transcription.whisper_provider import WhisperProvider
from vaaniflow.runtime.hardware_profile import HardwareProfiler


def _make_wav_file(path: Path, duration_s: float = 2.0, freq: float = 440.0, sr: int = 16000) -> Path:
    n_samples = int(sr * duration_s)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(32767 * 0.4 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    path.write_bytes(buf.getvalue())
    return path


def _write_dummy_manifest(tmp_path: Path, model_id: str, repo_id: str, rev: str) -> tuple[Path, Path, Path]:
    models_dir = tmp_path / "models"
    model_dir = models_dir / model_id
    model_dir.mkdir(parents=True, exist_ok=True)
    payload = b"dummy-ct2-weights"
    bin_path = model_dir / "model.bin"
    bin_path.write_bytes(payload)

    manifest_path = tmp_path / "manifest.json"
    manifest_data = {
        "schema_version": "1.0.0",
        "generated_at": "2026-12-19T00:00:00Z",
        "models": [
            {
                "id": model_id,
                "source": "huggingface",
                "repo_id": repo_id,
                "revision": rev,
                "files": [
                    {
                        "path": "model.bin",
                        "bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    }
                ],
                "format": "ctranslate2",
                "license_spdx": "MIT",
                "commercial_safe": True,
                "tier": ["tier1", "tier2", "tier3"],
                "languages": ["en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa"],
                "role": "asr",
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    return manifest_path, models_dir, model_dir


def test_whisper_tier_model_size_resolution_and_explicit_override(monkeypatch):
    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)
    t3 = HardwareProfiler.detect(override_tier="tier3", gpu_backend_override="cuda", vram_gb_override=16.0)

    cfg = Settings()
    assert WhisperProvider(hardware_profile=t1, app_settings=cfg)._resolve_model_params()[0] == "small"
    assert WhisperProvider(hardware_profile=t2, app_settings=cfg)._resolve_model_params()[0] == "large-v3-turbo"
    assert WhisperProvider(hardware_profile=t3, app_settings=cfg)._resolve_model_params()[0] == "large-v3-turbo"
    assert (
        WhisperProvider(model_size="base", hardware_profile=t2, app_settings=cfg)._resolve_model_params()[0] == "base"
    )


def test_whisper_no_deprecated_run_in_executor():
    src = Path("vaaniflow/providers/transcription/whisper_provider.py").read_text(encoding="utf-8")
    assert "run_in_executor" not in src
    assert "get_event_loop" not in src


@pytest.mark.asyncio
async def test_whisper_odia_rejected_and_routed_message(tmp_path):
    wav = _make_wav_file(tmp_path / "odia.wav")
    provider = WhisperProvider()
    assert provider.supports_language("or") is False

    with pytest.raises(TranscriptionError, match="IndicConformerProvider"):
        await provider.transcribe(wav, "or")


@pytest.mark.asyncio
async def test_whisper_offline_kwargs_local_files_only_and_duration_probe(tmp_path):
    wav = _make_wav_file(tmp_path / "sample.wav", duration_s=3.5)
    manifest_path, models_dir, model_dir = _write_dummy_manifest(
        tmp_path,
        model_id="faster-whisper-small",
        repo_id="Systran/faster-whisper-small",
        rev="5" * 40,
    )
    cfg = Settings(
        offline_mode=True,
        models_dir=str(models_dir),
        model_manifest_path=str(manifest_path),
    )
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)

    captured_init: dict = {}
    captured_transcribe: list[dict] = []

    class _FakeWhisperModel:
        def __init__(self, model_size_or_path, **kwargs):
            captured_init["path"] = model_size_or_path
            captured_init["kwargs"] = kwargs

        def transcribe(self, audio_path, **kwargs):
            captured_transcribe.append(kwargs)
            seg = SimpleNamespace(start=0.0, end=1.2, text="नमस्ते दुनिया")
            info = SimpleNamespace(language="hi", language_probability=0.98)
            return iter([seg]), info

    provider = WhisperProvider(
        model_manager=mgr,
        hardware_profile=t1,
        app_settings=cfg,
    )

    with patch("faster_whisper.WhisperModel", _FakeWhisperModel):
        result = await provider.transcribe(wav, "hi")

    assert captured_init["path"] == str(model_dir)
    assert captured_init["kwargs"]["local_files_only"] is True
    assert captured_transcribe[0]["condition_on_previous_text"] is False
    assert captured_transcribe[0]["word_timestamps"] is True
    assert captured_transcribe[0]["initial_prompt"] is not None
    assert result.provider_used == TranscriptionProvider.WHISPER
    # AudioExtractor.get_duration_ms() returns full 3500 ms rather than 1200 ms segment end
    assert result.total_duration_ms == pytest.approx(3500.0, abs=5.0)


@pytest.mark.asyncio
async def test_whisper_auto_language_uses_none_initial_prompt_and_duration_fallback(tmp_path):
    wav = _make_wav_file(tmp_path / "auto.wav", duration_s=2.0)
    cfg = Settings(offline_mode=False)
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    provider = WhisperProvider(model_size="tiny", hardware_profile=t1, app_settings=cfg)

    seen_kwargs: dict = {}

    class _FakeWhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio_path, **kwargs):
            seen_kwargs.update(kwargs)
            seg = SimpleNamespace(start=0.1, end=1.4, text="Hello world")
            info = SimpleNamespace(language="en", language_probability=0.99)
            return iter([seg]), info

    with (
        patch("faster_whisper.WhisperModel", _FakeWhisperModel),
        patch.object(
            provider._audio_extractor,
            "get_duration_ms",
            new=AsyncMock(side_effect=RuntimeError("probe failed")),
        ),
    ):
        result = await provider.transcribe(wav, "auto")

    assert seen_kwargs["language"] is None
    assert seen_kwargs["initial_prompt"] is None
    assert seen_kwargs["condition_on_previous_text"] is False
    assert seen_kwargs["word_timestamps"] is True
    # Falls back to last segment end_ms when probe fails
    assert result.total_duration_ms == pytest.approx(1400.0)


@pytest.mark.asyncio
async def test_whisper_concurrent_load_guarded_by_lock_and_uncached_offline_fails_fast(tmp_path):
    missing_models_dir = tmp_path / "empty_models"
    missing_models_dir.mkdir()
    manifest_path = Path("models/manifest.json")
    cfg = Settings(
        offline_mode=True,
        models_dir=str(missing_models_dir),
        model_manifest_path=str(manifest_path),
    )
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    empty_hf_cache = tmp_path / "empty_hf_cache"
    empty_hf_cache.mkdir()
    mgr = ModelManager(
        manifest_path=manifest_path,
        models_dir=missing_models_dir,
        cache_dir=empty_hf_cache,
        offline_mode=True,
    )

    fail_provider = WhisperProvider(model_manager=mgr, hardware_profile=t1, app_settings=cfg)
    assert await fail_provider.health_check() is False

    wav = _make_wav_file(tmp_path / "test.wav")
    with pytest.raises(TranscriptionError, match="missing or unverified"):
        await fail_provider.transcribe(wav, "en")

    # Concurrent _get_model() loads only once via asyncio.Lock
    manifest_path2, models_dir2, _ = _write_dummy_manifest(
        tmp_path / "ok",
        model_id="faster-whisper-small",
        repo_id="Systran/faster-whisper-small",
        rev="6" * 40,
    )
    cfg2 = Settings(
        offline_mode=True,
        models_dir=str(models_dir2),
        model_manifest_path=str(manifest_path2),
    )
    mgr2 = ModelManager(manifest_path=manifest_path2, models_dir=models_dir2, offline_mode=True)
    ok_provider = WhisperProvider(model_manager=mgr2, hardware_profile=t1, app_settings=cfg2)

    load_count = 0

    def _slow_whisper_init(*args, **kwargs):
        nonlocal load_count
        time.sleep(0.05)
        load_count += 1
        return MagicMock()

    with patch("faster_whisper.WhisperModel", side_effect=_slow_whisper_init):
        models = await asyncio.gather(
            ok_provider._get_model(),
            ok_provider._get_model(),
            ok_provider._get_model(),
        )
    assert load_count == 1
    assert models[0] is models[1] is models[2]


def test_whisper_benchmark_language_routing(monkeypatch):
    from vaaniflow.config import resolve_whisper_model_size

    monkeypatch.delenv("WHISPER_MODEL_SIZE", raising=False)
    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)
    t3 = HardwareProfiler.detect(override_tier="tier3", gpu_backend_override="cuda", vram_gb_override=16.0)
    cfg = Settings()

    # Tier 2 / Tier 3: Tamil routes to medium; en/hi/bn stay on large-v3-turbo
    assert resolve_whisper_model_size(cfg, t2, source_language="ta") == "medium"
    assert resolve_whisper_model_size(cfg, t3, source_language="TA") == "medium"
    assert resolve_whisper_model_size(cfg, t2, source_language="en") == "large-v3-turbo"
    assert resolve_whisper_model_size(cfg, t2, source_language="hi") == "large-v3-turbo"
    assert resolve_whisper_model_size(cfg, t2, source_language="bn") == "large-v3-turbo"
    assert resolve_whisper_model_size(cfg, t2, source_language="auto") == "large-v3-turbo"

    # Tier 1 CPU stays on small even for Tamil
    assert resolve_whisper_model_size(cfg, t1, source_language="ta") == "small"

    # Explicit opt-out or model overrides take precedence
    disabled_cfg = Settings(whisper_language_routing_enabled=False)
    assert resolve_whisper_model_size(disabled_cfg, t2, source_language="ta") == "large-v3-turbo"

    explicit_cfg = Settings(whisper_model_size="base")
    assert resolve_whisper_model_size(explicit_cfg, t2, source_language="ta") == "base"

    monkeypatch.setenv("WHISPER_MODEL_SIZE", "small")
    assert resolve_whisper_model_size(cfg, t2, source_language="ta") == "small"


@pytest.mark.asyncio
async def test_whisper_provider_switches_model_for_tamil_and_reuses_same_size(tmp_path):
    wav = _make_wav_file(tmp_path / "speech.wav", duration_s=1.0)
    cfg = Settings(offline_mode=False)
    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)
    provider = WhisperProvider(hardware_profile=t2, app_settings=cfg)

    loaded_sources: list[str] = []

    class _FakeWhisperModel:
        def __init__(self, model_size_or_path, **kwargs):
            loaded_sources.append(model_size_or_path)

        def transcribe(self, audio_path, **kwargs):
            seg = SimpleNamespace(start=0.0, end=0.8, text="hello")
            info = SimpleNamespace(language=kwargs.get("language") or "en", language_probability=0.95)
            return iter([seg]), info

    with patch("faster_whisper.WhisperModel", _FakeWhisperModel):
        await provider.transcribe(wav, "en")
        await provider.transcribe(wav, "hi")  # reuses large-v3-turbo
        await provider.transcribe(wav, "ta")  # switches to medium
        await provider.transcribe(wav, "ta")  # reuses medium

    assert len(loaded_sources) == 2
    assert "large-v3-turbo" in loaded_sources[0]
    assert "medium" in loaded_sources[1]
    assert provider._loaded_model_size == "medium"


@pytest.mark.asyncio
async def test_whisper_offline_tamil_falls_back_to_verified_turbo_when_medium_uncached(tmp_path):
    manifest_path, models_dir, turbo_dir = _write_dummy_manifest(
        tmp_path,
        model_id="faster-whisper-large-v3-turbo",
        repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        rev="7" * 40,
    )
    cfg = Settings(
        offline_mode=True,
        models_dir=str(models_dir),
        model_manifest_path=str(manifest_path),
    )
    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)
    mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
    provider = WhisperProvider(model_manager=mgr, hardware_profile=t2, app_settings=cfg)

    # Auto-routed Tamil falls back to manifest-verified large-v3-turbo when medium isn't cached
    with patch.object(WhisperProvider, "_is_hf_model_cached_locally", return_value=False):
        eff_size, _, _, offline = provider._resolve_effective_model_size("ta")
    assert eff_size == "large-v3-turbo"
    assert offline is True
    assert provider._resolve_model_source(eff_size, offline_mode=True) == str(turbo_dir)

    # When medium IS cached locally, auto-routing selects medium
    with patch.object(WhisperProvider, "_is_hf_model_cached_locally", return_value=True):
        eff_cached, _, _, _ = provider._resolve_effective_model_size("ta")
    assert eff_cached == "medium"

    # Explicit model_size="medium" never silently falls back
    explicit = WhisperProvider(model_size="medium", model_manager=mgr, hardware_profile=t2, app_settings=cfg)
    with patch.object(WhisperProvider, "_is_hf_model_cached_locally", return_value=False):
        eff_explicit, _, _, _ = explicit._resolve_effective_model_size("ta")
    assert eff_explicit == "medium"


def test_pipeline_transcription_lease_respects_tamil_routing():
    from vaaniflow.models import TranscriptionProvider as TP
    from vaaniflow.pipeline import VaaniFlowPipeline

    t2 = HardwareProfiler.detect(override_tier="tier2", gpu_backend_override="cuda", vram_gb_override=6.0)
    pipeline = VaaniFlowPipeline()
    pipeline.hardware_profile = t2
    pipeline._settings = Settings()

    assert pipeline._resolve_transcription_lease(TP.WHISPER, "ta") == ("faster-whisper-medium", 2.3)
    assert pipeline._resolve_transcription_lease(TP.WHISPER, "en") == ("faster-whisper-large-v3-turbo", 2.5)
    assert pipeline._resolve_transcription_lease(TP.WHISPER, "hi") == ("faster-whisper-large-v3-turbo", 2.5)
    assert pipeline._resolve_transcription_lease(TP.WHISPER, "bn") == ("faster-whisper-large-v3-turbo", 2.5)


@pytest.mark.slow_models
@pytest.mark.asyncio
async def test_whisper_real_cached_small_offline_zero_egress(tmp_path, monkeypatch):
    """
    Probe 1 zero-egress test with real cached Systran/faster-whisper-small on disk.
    Blocks all non-loopback sockets and verifies zero outbound DNS/TCP attempts.
    """
    cfg = Settings(
        offline_mode=True,
        models_dir=str(tmp_path / "models"),
        model_manifest_path="models/manifest.json",
    )
    mgr = ModelManager(
        manifest_path=cfg.model_manifest_path,
        models_dir=cfg.models_dir,
        offline_mode=True,
    )
    try:
        resolved = mgr.resolve_verified_path("faster-whisper-small", offline_mode=True)
    except Exception:
        pytest.skip("Systran/faster-whisper-small not present in local HF cache")

    assert resolved.is_dir()

    blocked_calls: list[str] = []

    def _deny_dns(host, *args, **kwargs):
        if host not in ("127.0.0.1", "localhost", "::1"):
            blocked_calls.append(f"getaddrinfo:{host}")
            raise OSError(f"Probe 1 blocked DNS: {host}")
        return socket.getaddrinfo.__wrapped__(host, *args, **kwargs)  # type: ignore[attr-defined]

    def _deny_connect(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in ("127.0.0.1", "localhost", "::1"):
            blocked_calls.append(f"connect:{host}")
            raise OSError(f"Probe 1 blocked connect: {host}")
        return orig_connect(self, address)

    orig_connect = socket.socket.connect
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(socket, "getaddrinfo", _deny_dns)
    monkeypatch.setattr(socket.socket, "connect", _deny_connect)

    t1 = HardwareProfiler.detect(override_tier="tier1", gpu_backend_override="cpu", vram_gb_override=0.0)
    provider = WhisperProvider(
        model_manager=mgr,
        hardware_profile=t1,
        app_settings=cfg,
    )

    healthy = await provider.health_check()
    assert healthy is True
    assert blocked_calls == []

    wav = _make_wav_file(tmp_path / "tone.wav", duration_s=1.0)
    try:
        result = await provider.transcribe(wav, "en")
        assert result.provider_used == TranscriptionProvider.WHISPER
        assert result.total_duration_ms == pytest.approx(1000.0, abs=10.0)
    except TranscriptionError as exc:
        assert "No speech detected" in str(exc)
    assert blocked_calls == []
