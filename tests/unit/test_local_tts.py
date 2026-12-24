"""
Unit tests for Phase 4 M3 (P1-10): Commercial-Safe Local Offline TTS Providers
(IndicParlerTTSProvider, KokoroTTSProvider, PiperTTSProvider) & /voices/ catalog.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import io
import json
import os
import sys
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from vaaniflow.config import Settings
from vaaniflow.exceptions import TTSError
from vaaniflow.models_manager import ModelManager
from vaaniflow.providers.tts import (
    IndicParlerTTSProvider,
    KokoroTTSProvider,
    PiperTTSProvider,
    TTSSynthesisRequest,
)
from vaaniflow.providers.tts.indic_parler_provider import (
    INDIC_PARLER_SUPPORTED_LANGUAGES,
    build_parler_prompt,
)
from vaaniflow.providers.tts.kokoro_provider import (
    KOKORO_DEFAULT_VOCAB,
    devanagari_to_ipa,
)
from vaaniflow.providers.tts.piper_provider import (
    PIPER_APPROVED_VOICES,
    PIPER_BANNED_VOICES,
)
from vaaniflow.qc.pipeline import QualityController

BANNED_GPL_MODULES = frozenset({"kokoro_onnx", "espeakng_loader", "phonemizer", "piper_phonemize", "kokoro"})


def _file_meta(rel_path: str, data: bytes) -> dict:
    return {
        "path": rel_path,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _make_manifest_file(tmp_path: Path, entry: dict) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "generated_at": "2026-12-19T00:00:00Z",
                "models": [entry],
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


def _assert_valid_wav(wav_bytes: bytes, expected_sr: int, expected_duration_ms: float) -> None:
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == expected_sr
        nframes = wf.getnframes()
        actual_ms = (nframes / wf.getframerate()) * 1000.0
        assert actual_ms == pytest.approx(expected_duration_ms, abs=0.5)

    # Verify QualityController decodes the produced PCM cleanly
    qc = QualityController()
    samples, sr = qc._decode_pcm(wav_bytes)
    assert sr == expected_sr
    assert len(samples) > 0


# ---------------------------------------------------------------------------
# GPL Isolation (AST + sys.modules)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provider_file",
    [
        Path("vaaniflow/providers/tts/indic_parler_provider.py"),
        Path("vaaniflow/providers/tts/kokoro_provider.py"),
        Path("vaaniflow/providers/tts/piper_provider.py"),
    ],
)
def test_no_banned_gpl_imports_in_local_tts_ast(provider_file: Path):
    tree = ast.parse(provider_file.read_text(encoding="utf-8"), filename=str(provider_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(BANNED_GPL_MODULES), (
        f"Banned GPL/wrapper module imported in {provider_file}: {imported & BANNED_GPL_MODULES}"
    )


# ---------------------------------------------------------------------------
# IndicParlerTTSProvider Tests
# ---------------------------------------------------------------------------


class TestIndicParlerTTSProvider:
    def test_supports_all_11_languages_and_rejects_others(self):
        provider = IndicParlerTTSProvider()
        assert provider.provider_name == "indic_parler"
        expected = {"en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"}
        assert INDIC_PARLER_SUPPORTED_LANGUAGES == expected
        for lang in expected:
            assert provider.supports_language(lang) is True
        assert provider.supports_language("fr") is False
        assert provider.supports_language("xx") is False

    def test_prompt_mapping_prosody_and_speakers(self):
        slow_calm = build_parler_prompt(
            TTSSynthesisRequest(
                text="नमस्ते",
                language="hi",
                voice_id="indic_parler_hi_divya",
                speaking_rate=0.75,
                pitch=-0.5,
                stability=0.85,
            )
        )
        assert "Divya" in slow_calm
        assert "slowly" in slow_calm
        assert "low-pitched" in slow_calm
        assert "monotone" in slow_calm

        fast_expressive = build_parler_prompt(
            TTSSynthesisRequest(
                text="ନମସ୍କାର",
                language="or",
                speaking_rate=1.3,
                pitch=0.6,
                stability=0.2,
            )
        )
        assert "Manas" in fast_expressive
        assert "quickly" in fast_expressive
        assert "high-pitched" in fast_expressive
        assert "very expressive" in fast_expressive

    @pytest.mark.asyncio
    async def test_synthesize_wav_and_single_load_lock_offline(self, tmp_path, monkeypatch):
        models_dir = tmp_path / "models"
        model_dir = models_dir / "indic-parler-tts"
        model_dir.mkdir(parents=True)
        w_bytes = b"fake-safetensors-weights"
        t_bytes = b"fake-tokenizer-model"
        (model_dir / "model.safetensors").write_bytes(w_bytes)
        (model_dir / "tokenizer.model").write_bytes(t_bytes)

        manifest_path = _make_manifest_file(
            tmp_path,
            {
                "id": "indic-parler-tts",
                "source": "huggingface",
                "repo_id": "ai4bharat/indic-parler-tts",
                "revision": "a" * 40,
                "files": [
                    _file_meta("model.safetensors", w_bytes),
                    _file_meta("tokenizer.model", t_bytes),
                ],
                "format": "safetensors",
                "license_spdx": "Apache-2.0",
                "commercial_safe": True,
                "tier": ["tier1", "tier2"],
                "languages": sorted(INDIC_PARLER_SUPPORTED_LANGUAGES),
                "role": "tts",
                "gated": True,
            },
        )

        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
        cfg = Settings(offline_mode=True, models_dir=str(models_dir))
        mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)

        load_calls: list[tuple[Path, bool]] = []

        def fake_loader(path: Path, offline: bool):
            load_calls.append((path, offline))
            return {"loaded_from": path}

        def fake_synth(bundle, text: str, prompt: str, req: TTSSynthesisRequest):
            assert bundle["loaded_from"] == model_dir
            assert "Manas" in prompt
            t = np.linspace(0, 0.5, 12000, endpoint=False, dtype=np.float32)
            return 0.25 * np.sin(2 * np.pi * 220 * t), 24000

        provider = IndicParlerTTSProvider(
            model_manager=mgr,
            app_settings=cfg,
            model_loader=fake_loader,
            synthesizer_fn=fake_synth,
        )

        r1, r2 = await asyncio.gather(
            provider.synthesize(TTSSynthesisRequest(text="ନମସ୍କାର", language="or")),
            provider.synthesize(TTSSynthesisRequest(text="ଧନ୍ୟବାଦ", language="or")),
        )

        assert len(load_calls) == 1
        assert load_calls[0] == (model_dir, True)
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
        assert r1.provider == "indic_parler"
        _assert_valid_wav(r1.audio_bytes, expected_sr=24000, expected_duration_ms=500.0)
        _assert_valid_wav(r2.audio_bytes, expected_sr=24000, expected_duration_ms=500.0)

    @pytest.mark.asyncio
    async def test_offline_missing_weights_raises_ttserror(self, tmp_path):
        models_dir = tmp_path / "models"
        manifest_path = _make_manifest_file(
            tmp_path,
            {
                "id": "indic-parler-tts",
                "source": "huggingface",
                "repo_id": "ai4bharat/indic-parler-tts",
                "revision": "a" * 40,
                "files": [_file_meta("model.safetensors", b"expected")],
                "format": "safetensors",
                "license_spdx": "Apache-2.0",
                "commercial_safe": True,
                "tier": ["tier1"],
                "languages": ["en", "hi"],
                "role": "tts",
            },
        )
        cfg = Settings(offline_mode=True, models_dir=str(models_dir))
        mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
        provider = IndicParlerTTSProvider(model_manager=mgr, app_settings=cfg)

        with pytest.raises(TTSError, match="Indic-Parler-TTS local model unavailable"):
            await provider.synthesize(TTSSynthesisRequest(text="Hello", language="en"))


# ---------------------------------------------------------------------------
# KokoroTTSProvider Tests
# ---------------------------------------------------------------------------


def _setup_kokoro_disk(tmp_path: Path) -> tuple[Path, Path]:
    models_dir = tmp_path / "models"
    kokoro_dir = models_dir / "kokoro-82m-onnx"
    (kokoro_dir / "onnx").mkdir(parents=True)
    (kokoro_dir / "voices").mkdir(parents=True)

    onnx_bytes = b"fake-kokoro-onnx"
    af_bytes = np.full((64, 256), 0.1, dtype=np.float32).tobytes()
    hf_bytes = np.full((64, 256), 0.2, dtype=np.float32).tobytes()
    tok_bytes = json.dumps({"model": {"vocab": KOKORO_DEFAULT_VOCAB}}).encode("utf-8")

    (kokoro_dir / "onnx" / "model_quantized.onnx").write_bytes(onnx_bytes)
    (kokoro_dir / "voices" / "af_heart.bin").write_bytes(af_bytes)
    (kokoro_dir / "voices" / "hf_alpha.bin").write_bytes(hf_bytes)
    (kokoro_dir / "tokenizer.json").write_bytes(tok_bytes)

    manifest_path = _make_manifest_file(
        tmp_path,
        {
            "id": "kokoro-82m-onnx",
            "source": "huggingface",
            "repo_id": "onnx-community/Kokoro-82M-v1.0-ONNX",
            "revision": "b" * 40,
            "files": [
                _file_meta("onnx/model_quantized.onnx", onnx_bytes),
                _file_meta("voices/af_heart.bin", af_bytes),
                _file_meta("voices/hf_alpha.bin", hf_bytes),
                _file_meta("tokenizer.json", tok_bytes),
            ],
            "format": "onnx",
            "license_spdx": "Apache-2.0",
            "commercial_safe": True,
            "tier": ["tier1", "tier2"],
            "languages": ["en", "hi"],
            "role": "tts",
        },
    )
    return models_dir, manifest_path


class _FakeOnnxInput:
    def __init__(self, name: str):
        self.name = name


class _FakeKokoroSession:
    def __init__(self, input_names: list[str] | None = None):
        self._inputs = [_FakeOnnxInput(n) for n in (input_names or ["input_ids", "style", "speed"])]
        self.calls: list[dict] = []

    def get_inputs(self):
        return self._inputs

    def run(self, output_names, feeds):
        self.calls.append(feeds)
        t = np.linspace(0, 0.25, 6000, endpoint=False, dtype=np.float32)
        return [0.3 * np.sin(2 * np.pi * 440 * t)]


class TestKokoroTTSProvider:
    def test_language_support_en_hi_only_and_rejects_pa_or(self):
        provider = KokoroTTSProvider()
        assert provider.provider_name == "kokoro"
        assert provider.supports_language("en") is True
        assert provider.supports_language("hi") is True
        assert provider.supports_language("pa") is False
        assert provider.supports_language("or") is False
        assert provider.supports_language("ta") is False

    @pytest.mark.asyncio
    async def test_rejects_odia_and_punjabi_on_synthesize(self):
        provider = KokoroTTSProvider()
        for lang in ("pa", "or"):
            with pytest.raises(TTSError, match="does not support language"):
                await provider.synthesize(TTSSynthesisRequest(text="test", language=lang))

    @pytest.mark.asyncio
    async def test_english_synthesis_with_misaki_and_raw_bin_without_gpl(self, tmp_path):
        models_dir, manifest_path = _setup_kokoro_disk(tmp_path)
        cfg = Settings(offline_mode=True, models_dir=str(models_dir))
        mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
        fake_session = _FakeKokoroSession()

        provider = KokoroTTSProvider(
            model_manager=mgr,
            app_settings=cfg,
            session_factory=lambda _path: fake_session,
        )

        # Ensure banned modules weren't imported before or during synthesis
        for mod in BANNED_GPL_MODULES:
            sys.modules.pop(mod, None)

        resp = await provider.synthesize(
            TTSSynthesisRequest(text="Hello world", language="en", voice_id="af_heart", speaking_rate=1.2)
        )
        assert resp.provider == "kokoro"
        _assert_valid_wav(resp.audio_bytes, expected_sr=24000, expected_duration_ms=250.0)
        assert len(fake_session.calls) == 1
        feeds = fake_session.calls[0]
        assert feeds["input_ids"].dtype == np.int64
        assert feeds["input_ids"][0, 0] == 0
        assert feeds["input_ids"][0, -1] == 0
        assert feeds["style"].shape == (1, 256)
        assert feeds["style"].dtype == np.float32
        assert float(feeds["speed"][0]) == pytest.approx(1.2, rel=1e-4)

        for mod in BANNED_GPL_MODULES:
            assert mod not in sys.modules

    @pytest.mark.asyncio
    async def test_hindi_isolated_espeak_subprocess_and_devanagari_fallback(self, tmp_path):
        models_dir, manifest_path = _setup_kokoro_disk(tmp_path)
        cfg = Settings(offline_mode=True, models_dir=str(models_dir))
        mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
        fake_session = _FakeKokoroSession()

        provider = KokoroTTSProvider(
            model_manager=mgr,
            app_settings=cfg,
            session_factory=lambda _path: fake_session,
            espeak_bin="espeak-ng",
        )

        # 1) Isolated subprocess path when espeak-ng binary is present
        with (
            patch("vaaniflow.providers.tts.kokoro_provider.shutil.which", return_value="/usr/bin/espeak-ng"),
            patch(
                "vaaniflow.providers.tts.kokoro_provider.run_subprocess_cancellable",
                new=AsyncMock(return_value=(0, "nəməsteː".encode("utf-8"), b"")),
            ) as mock_subproc,
        ):
            resp = await provider.synthesize(TTSSynthesisRequest(text="नमस्ते", language="hi", voice_id="hf_alpha"))
            mock_subproc.assert_awaited_once()
            cmd_used = mock_subproc.call_args.args[0]
            assert "--ipa=3" in cmd_used
            assert "-v" in cmd_used and "hi" in cmd_used
            assert mock_subproc.call_args.kwargs["input_bytes"] == "नमस्ते".encode("utf-8")
            _assert_valid_wav(resp.audio_bytes, expected_sr=24000, expected_duration_ms=250.0)

        # 2) Pure-Python Devanagari-to-IPA fallback when espeak-ng binary is absent
        with patch("vaaniflow.providers.tts.kokoro_provider.shutil.which", return_value=None):
            resp_fb = await provider.synthesize(
                TTSSynthesisRequest(text="नमस्ते भारत", language="hi", voice_id="hf_alpha")
            )
            _assert_valid_wav(resp_fb.audio_bytes, expected_sr=24000, expected_duration_ms=250.0)

        ipa_sample = devanagari_to_ipa("नमस्ते भारत")
        assert len(ipa_sample) > 0
        assert all(ch in KOKORO_DEFAULT_VOCAB for ch in ipa_sample)


# ---------------------------------------------------------------------------
# PiperTTSProvider Tests
# ---------------------------------------------------------------------------


def _setup_piper_disk(
    tmp_path: Path,
    *,
    voice_id: str = "en_US-bryce-medium",
    extra_meta: dict | None = None,
) -> tuple[Path, Path]:
    models_dir = tmp_path / "models"
    model_id = "piper-en-us-bryce-medium"
    voice_dir = models_dir / model_id / "en" / "en_US" / "bryce" / "medium"
    voice_dir.mkdir(parents=True)

    onnx_bytes = b"fake-piper-onnx"
    cfg_payload = {
        "audio": {"sample_rate": 22050},
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "phoneme_id_map": {
            "_": [0],
            "^": [1],
            "$": [2],
            " ": [3],
            "h": [10],
            "ə": [11],
            "l": [12],
            "o": [13],
            "ʊ": [14],
            "e": [15],
            "a": [16],
            "r": [17],
            "d": [18],
            "w": [19],
        },
    }
    if extra_meta:
        cfg_payload.update(extra_meta)
    cfg_bytes = json.dumps(cfg_payload).encode("utf-8")

    onnx_rel = f"en/en_US/bryce/medium/{voice_id}.onnx"
    cfg_rel = f"en/en_US/bryce/medium/{voice_id}.onnx.json"
    (models_dir / model_id / onnx_rel).write_bytes(onnx_bytes)
    (models_dir / model_id / cfg_rel).write_bytes(cfg_bytes)

    manifest_path = _make_manifest_file(
        tmp_path,
        {
            "id": model_id,
            "source": "huggingface",
            "repo_id": "rhasspy/piper-voices",
            "revision": "c" * 40,
            "files": [
                _file_meta(onnx_rel, onnx_bytes),
                _file_meta(cfg_rel, cfg_bytes),
            ],
            "format": "onnx",
            "license_spdx": "CC0-1.0",
            "commercial_safe": True,
            "tier": ["tier1"],
            "languages": ["en"],
            "role": "tts",
        },
    )
    return models_dir, manifest_path


class _FakePiperSession:
    def __init__(self):
        self._inputs = [
            _FakeOnnxInput("input"),
            _FakeOnnxInput("input_lengths"),
            _FakeOnnxInput("scales"),
        ]
        self.calls: list[dict] = []

    def get_inputs(self):
        return self._inputs

    def run(self, output_names, feeds):
        self.calls.append(feeds)
        # 11025 samples at 22050 Hz = 500.0 ms
        t = np.linspace(0, 0.5, 11025, endpoint=False, dtype=np.float32)
        return [0.2 * np.sin(2 * np.pi * 330 * t)]


class TestPiperTTSProvider:
    def test_language_support_only_non_nc_approved_languages(self):
        provider = PiperTTSProvider()
        assert provider.provider_name == "piper"
        assert provider.supports_language("en") is True
        assert provider.supports_language("pa") is False
        assert provider.supports_language("or") is False
        assert provider.supports_language("hi") is False
        assert "en_US-bryce-medium" in PIPER_APPROVED_VOICES
        assert "en_GB-cori-medium" in PIPER_APPROVED_VOICES

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rejected_voice",
        [
            "hi_IN-pratham",
            "hi_IN-priyamvada",
            "en_GB-alan",
            "en_GB-semaine",
            "custom-CC-BY-NC-voice",
            "unverified-random-voice",
            *sorted(PIPER_BANNED_VOICES),
        ],
    )
    async def test_rejects_nc_and_unallowlisted_voices(self, rejected_voice: str):
        provider = PiperTTSProvider()
        with pytest.raises(TTSError, match="non-commercial or unverified license"):
            await provider.synthesize(TTSSynthesisRequest(text="Hello", language="en", voice_id=rejected_voice))

    @pytest.mark.asyncio
    async def test_rejects_nc_metadata_inside_onnx_json(self, tmp_path):
        models_dir, manifest_path = _setup_piper_disk(tmp_path, extra_meta={"license": "CC-BY-NC-4.0"})
        cfg = Settings(offline_mode=True, models_dir=str(models_dir))
        mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
        provider = PiperTTSProvider(
            model_manager=mgr,
            app_settings=cfg,
            session_factory=lambda _p: _FakePiperSession(),
        )
        with pytest.raises(TTSError, match="non-commercial or unverified license"):
            await provider.synthesize(TTSSynthesisRequest(text="Hello", language="en", voice_id="en_US-bryce-medium"))

    @pytest.mark.asyncio
    async def test_piper_synthesis_isolated_espeak_and_fallback_offline(self, tmp_path):
        models_dir, manifest_path = _setup_piper_disk(tmp_path)
        cfg = Settings(offline_mode=True, models_dir=str(models_dir))
        mgr = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
        fake_session = _FakePiperSession()

        provider = PiperTTSProvider(
            model_manager=mgr,
            app_settings=cfg,
            session_factory=lambda _p: fake_session,
            espeak_bin="espeak-ng",
        )

        with (
            patch("vaaniflow.providers.tts.piper_provider.shutil.which", return_value="/usr/bin/espeak-ng"),
            patch(
                "vaaniflow.providers.tts.piper_provider.run_subprocess_cancellable",
                new=AsyncMock(return_value=(0, "həloʊ".encode("utf-8"), b"")),
            ) as mock_subproc,
        ):
            resp = await provider.synthesize(
                TTSSynthesisRequest(text="Hello", language="en", voice_id="en_US-bryce-medium")
            )
            mock_subproc.assert_awaited_once()
            cmd = mock_subproc.call_args.args[0]
            assert "--ipa=3" in cmd
            assert resp.provider == "piper"
            _assert_valid_wav(resp.audio_bytes, expected_sr=22050, expected_duration_ms=500.0)

        # Fallback when espeak-ng binary is absent
        with patch("vaaniflow.providers.tts.piper_provider.shutil.which", return_value=None):
            resp_fb = await provider.synthesize(
                TTSSynthesisRequest(text="Hello world", language="en", voice_id="en_US-bryce-medium")
            )
            _assert_valid_wav(resp_fb.audio_bytes, expected_sr=22050, expected_duration_ms=500.0)

        for mod in BANNED_GPL_MODULES:
            assert mod not in sys.modules


# ---------------------------------------------------------------------------
# Voices API Catalog Tests
# ---------------------------------------------------------------------------


def test_voices_api_exposes_commercial_safe_local_providers(api_client):
    resp = api_client.get("/voices/")
    assert resp.status_code == 200
    voices_by_provider = resp.json()["voices"]

    for expected_provider in ("sarvam", "elevenlabs", "gtts", "indic_parler", "kokoro", "piper"):
        assert expected_provider in voices_by_provider
        assert len(voices_by_provider[expected_provider]) > 0

    piper_resp = api_client.get("/voices/?provider=piper")
    assert piper_resp.status_code == 200
    piper_data = piper_resp.json()
    assert piper_data["provider"] == "piper"
    piper_ids = {v["id"] for v in piper_data["voices"]}
    assert piper_ids == set(PIPER_APPROVED_VOICES.keys())
    assert piper_ids.isdisjoint(PIPER_BANNED_VOICES)

    kokoro_female = api_client.get("/voices/?provider=kokoro&gender=Female")
    assert kokoro_female.status_code == 200
    assert kokoro_female.json()["count"] >= 3
    for v in kokoro_female.json()["voices"]:
        assert v["gender"].lower() == "female"


# ---------------------------------------------------------------------------
# Async health_check() Offloading & Custom Settings Propagation Tests
# ---------------------------------------------------------------------------


def test_piper_approved_voice_manifest_ids():
    expected_ids = {
        "en_US-bryce-medium": "piper-en-us-bryce-medium",
        "en_GB-cori-medium": "piper-en-gb-cori-medium",
        "en_GB-alba-medium": "piper-en-gb-alba-medium",
        "en_GB-aru-medium": "piper-en-gb-aru-medium",
    }
    assert {k: v["model_id"] for k, v in PIPER_APPROVED_VOICES.items()} == expected_ids


@pytest.mark.asyncio
async def test_custom_settings_propagate_to_default_model_manager_and_health_check_offloads(
    tmp_path,
):
    # 1. IndicParler custom Settings propagation & offloaded health_check
    parler_models = tmp_path / "parler_models"
    parler_dir = parler_models / "indic-parler-tts"
    parler_dir.mkdir(parents=True)
    w_bytes = b"parler-weights"
    (parler_dir / "model.safetensors").write_bytes(w_bytes)
    parler_manifest = _make_manifest_file(
        tmp_path / "parler_meta",
        {
            "id": "indic-parler-tts",
            "source": "huggingface",
            "repo_id": "ai4bharat/indic-parler-tts",
            "revision": "a" * 40,
            "files": [_file_meta("model.safetensors", w_bytes)],
            "format": "safetensors",
            "license_spdx": "Apache-2.0",
            "commercial_safe": True,
            "tier": ["tier1"],
            "languages": ["en", "hi"],
            "role": "tts",
        },
    )
    parler_cfg = Settings(
        offline_mode=True,
        models_dir=str(parler_models),
        model_manifest_path=str(parler_manifest),
    )
    parler_provider = IndicParlerTTSProvider(app_settings=parler_cfg)
    assert parler_provider._model_manager.models_dir == parler_models
    assert parler_provider._model_manager.manifest_path == parler_manifest
    assert parler_provider._model_manager.offline_mode is True

    with patch(
        "vaaniflow.providers.tts.indic_parler_provider.asyncio.to_thread",
        wraps=asyncio.to_thread,
    ) as mock_to_thread:
        assert await parler_provider.health_check() is True
        mock_to_thread.assert_awaited_once()

    # 2. Kokoro custom Settings propagation & offloaded health_check
    kokoro_root = tmp_path / "kokoro_root"
    kokoro_root.mkdir(parents=True)
    kokoro_models, kokoro_manifest = _setup_kokoro_disk(kokoro_root)
    kokoro_cfg = Settings(
        offline_mode=True,
        models_dir=str(kokoro_models),
        model_manifest_path=str(kokoro_manifest),
    )
    kokoro_provider = KokoroTTSProvider(app_settings=kokoro_cfg)
    assert kokoro_provider._model_manager.models_dir == kokoro_models
    assert kokoro_provider._model_manager.manifest_path == kokoro_manifest
    assert kokoro_provider._model_manager.offline_mode is True

    with patch(
        "vaaniflow.providers.tts.kokoro_provider.asyncio.to_thread",
        wraps=asyncio.to_thread,
    ) as mock_to_thread:
        assert await kokoro_provider.health_check() is True
        mock_to_thread.assert_awaited_once()

    # 3. Piper custom Settings propagation & offloaded health_check
    piper_root = tmp_path / "piper_root"
    piper_root.mkdir(parents=True)
    piper_models, piper_manifest = _setup_piper_disk(piper_root)
    piper_cfg = Settings(
        offline_mode=True,
        models_dir=str(piper_models),
        model_manifest_path=str(piper_manifest),
    )
    piper_provider = PiperTTSProvider(app_settings=piper_cfg)
    assert piper_provider._model_manager.models_dir == piper_models
    assert piper_provider._model_manager.manifest_path == piper_manifest
    assert piper_provider._model_manager.offline_mode is True

    with patch(
        "vaaniflow.providers.tts.piper_provider.asyncio.to_thread",
        wraps=asyncio.to_thread,
    ) as mock_to_thread:
        assert await piper_provider.health_check() is True
        mock_to_thread.assert_awaited_once()

    # Missing model path fails health_check cleanly without raising
    missing_cfg = Settings(
        offline_mode=True,
        models_dir=str(tmp_path / "empty_models"),
        model_manifest_path=str(piper_manifest),
    )
    assert await PiperTTSProvider(app_settings=missing_cfg).health_check() is False
