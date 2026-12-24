"""
Unit tests for DemucsAmbientPreserver (htdemucs offline manifest loading,
torchaudio dependency check, zero librosa requirement, and chunked separation).
"""

from __future__ import annotations

import importlib.util
import io
import json
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vaaniflow.audio.demucs_separator import DemucsAmbientPreserver
from vaaniflow.exceptions import AudioProcessingError, ConfigurationError
from vaaniflow.models_manager import ModelManager

torch = pytest.importorskip("torch")
HTDemucs = pytest.importorskip("demucs.htdemucs").HTDemucs
save_file = pytest.importorskip("safetensors.torch").save_file


def _make_stereo_wav_bytes(duration_s: float = 0.5, sr: int = 44100) -> bytes:
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    left = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    right = (0.3 * np.sin(2.0 * np.pi * 660.0 * t) * 32767.0).astype(np.int16)
    interleaved = np.column_stack([left, right]).ravel()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return buf.getvalue()


def test_check_demucs_requires_torchaudio():
    """_check_demucs() must return False when torchaudio is missing."""
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args, **kwargs):
        if name == "torchaudio":
            return None
        return real_find_spec(name, *args, **kwargs)

    with patch("importlib.util.find_spec", side_effect=fake_find_spec):
        preserver = DemucsAmbientPreserver(enabled=True)
        assert preserver._demucs_available is False


def test_demucs_works_without_librosa():
    """DemucsAmbientPreserver._check_demucs() succeeds even when librosa is absent."""
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args, **kwargs):
        if name == "librosa":
            return None
        return real_find_spec(name, *args, **kwargs)

    with patch("importlib.util.find_spec", side_effect=fake_find_spec):
        preserver = DemucsAmbientPreserver(enabled=True)
        assert preserver._demucs_available is True


def test_offline_manifest_safetensors_htdemucs_load_without_torch_hub(tmp_path: Path):
    """_load_separator_sync loads HTDemucs from local safetensors without calling get_model/torch.hub."""
    model_dir = tmp_path / "htdemucs"
    model_dir.mkdir(parents=True)

    tiny_kwargs = {
        "sources": ["drums", "bass", "other", "vocals"],
        "channels": 4,
        "depth": 2,
        "t_layers": 1,
        "t_heads": 2,
        "nfft": 512,
        "stride": 4,
        "kernel_size": 4,
    }
    tiny_model = HTDemucs(**tiny_kwargs)
    save_file(tiny_model.state_dict(), str(model_dir / "htdemucs.safetensors"))
    (model_dir / "htdemucs_config.json").write_text(
        json.dumps({"klass": "demucs.htdemucs.HTDemucs", "args": [], "kwargs": tiny_kwargs}),
        encoding="utf-8",
    )

    mock_mm = MagicMock()
    mock_mm.models_dir = tmp_path
    mock_mm.resolve_verified_path.return_value = model_dir

    preserver = DemucsAmbientPreserver(enabled=True, model_manager=mock_mm, offline_mode=True)

    with patch("demucs.pretrained.get_model", side_effect=AssertionError("No hub calls offline")):
        loaded = preserver._load_separator_sync()

    assert isinstance(loaded, HTDemucs)
    assert loaded.sources == ["drums", "bass", "other", "vocals"]
    mock_mm.resolve_verified_path.assert_called_once_with("htdemucs", offline_mode=True)


def test_offline_missing_htdemucs_raises_without_hub_call(tmp_path: Path):
    """In offline mode, missing htdemucs weights raises AudioProcessingError without network call."""
    mock_mm = MagicMock()
    mock_mm.models_dir = tmp_path
    mock_mm.resolve_verified_path.side_effect = FileNotFoundError("missing")

    preserver = DemucsAmbientPreserver(enabled=True, model_manager=mock_mm, offline_mode=True)

    with (
        patch("demucs.pretrained.get_model", side_effect=AssertionError("No hub calls offline")),
        pytest.raises(AudioProcessingError, match="OFFLINE_MODE=true"),
    ):
        preserver._load_separator_sync()


def test_corrupted_th_checksum_is_never_bypassed(tmp_path: Path):
    """A corrupted .th artifact raises ConfigurationError even if htdemucs.safetensors exists."""
    import hashlib

    models_dir = tmp_path / "models"
    model_dir = models_dir / "htdemucs"
    model_dir.mkdir(parents=True)

    valid_th = b"original-htdemucs-weights-payload"
    expected_sha = hashlib.sha256(valid_th).hexdigest()

    # Write 1-byte corrupted .th AND a valid-looking safetensors file alongside it
    corrupted_th = b"X" + valid_th[1:]
    (model_dir / "955717e8-8726e21a.th").write_bytes(corrupted_th)

    tiny_kwargs = {
        "sources": ["drums", "bass", "other", "vocals"],
        "channels": 4,
        "depth": 2,
        "t_layers": 1,
        "t_heads": 2,
        "nfft": 512,
        "stride": 4,
        "kernel_size": 4,
    }
    tiny_model = HTDemucs(**tiny_kwargs)
    save_file(tiny_model.state_dict(), str(model_dir / "htdemucs.safetensors"))
    (model_dir / "htdemucs_config.json").write_text(
        json.dumps({"klass": "demucs.htdemucs.HTDemucs", "args": [], "kwargs": tiny_kwargs}),
        encoding="utf-8",
    )

    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "generated_at": "2026-12-19T00:00:00Z",
                "models": [
                    {
                        "id": "htdemucs",
                        "source": "direct",
                        "repo_id": "facebookresearch/demucs",
                        "download_url": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
                        "revision": "e976d93ecc3865e5757426930257e200846a520a",
                        "files": [
                            {
                                "path": "955717e8-8726e21a.th",
                                "bytes": len(valid_th),
                                "sha256": expected_sha,
                            }
                        ],
                        "format": "safetensors",
                        "license_spdx": "MIT",
                        "commercial_safe": True,
                        "tier": ["tier1"],
                        "min_vram_gb": 1.0,
                        "min_ram_gb": 2.0,
                        "languages": ["en"],
                        "role": "separation",
                        "gated": False,
                        "isolated_weights_only": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    mm = ModelManager(manifest_path=manifest_path, models_dir=models_dir, offline_mode=True)
    preserver = DemucsAmbientPreserver(enabled=True, model_manager=mm, offline_mode=True)

    with (
        patch("demucs.pretrained.get_model", side_effect=AssertionError("No hub calls")),
        pytest.raises(ConfigurationError, match="SHA-256"),
    ):
        preserver._load_separator_sync()


def test_offline_unverified_safetensors_without_th_is_blocked(tmp_path: Path):
    """In offline_mode=True, unverified htdemucs.safetensors is rejected when resolve_verified_path fails."""
    models_dir = tmp_path / "models"
    model_dir = models_dir / "htdemucs"
    model_dir.mkdir(parents=True)

    tiny_model = HTDemucs(
        sources=["drums", "bass", "other", "vocals"],
        channels=4,
        depth=2,
        t_layers=1,
        t_heads=2,
        nfft=512,
        stride=4,
        kernel_size=4,
    )
    save_file(tiny_model.state_dict(), str(model_dir / "htdemucs.safetensors"))

    mock_mm = MagicMock()
    mock_mm.models_dir = models_dir
    mock_mm.resolve_verified_path.side_effect = ConfigurationError("Model 'htdemucs' is missing required files")

    preserver = DemucsAmbientPreserver(enabled=True, model_manager=mock_mm, offline_mode=True)

    with (
        patch("demucs.pretrained.get_model", side_effect=AssertionError("No hub calls offline")),
        pytest.raises(AudioProcessingError, match="OFFLINE_MODE=true"),
    ):
        preserver._load_separator_sync()


@pytest.mark.asyncio
async def test_chunked_overlapping_separation_and_wav_encoding():
    """Chunked Demucs separation stitches >1 chunk with exact sample length and valid WAV bytes."""
    preserver = DemucsAmbientPreserver(enabled=True, fallback_to_spectral=False)
    preserver.CHUNK_SECONDS = 0.25
    preserver.OVERLAP_SECONDS = 0.05

    fake_model = MagicMock()
    fake_model.sources = ["drums", "bass", "other", "vocals"]
    preserver._separator = fake_model

    call_lengths: list[int] = []

    def fake_apply_model(model, batch_waveform, device="cpu"):
        b, c, n = batch_waveform.shape
        call_lengths.append(n)
        out = torch.zeros((b, 4, c, n), dtype=batch_waveform.dtype)
        out[:, 3, :, :] = batch_waveform * 0.8
        out[:, 0, :, :] = batch_waveform * 0.1
        return out

    wav_bytes = _make_stereo_wav_bytes(duration_s=0.6, sr=44100)

    with patch("demucs.apply.apply_model", side_effect=fake_apply_model):
        res = await preserver.separate(wav_bytes)

    assert len(call_lengths) >= 3
    assert res.vocals_bytes[:4] == b"RIFF"
    assert res.ambient_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(res.vocals_bytes), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 44100
        assert wf.getnframes() == int(0.6 * 44100)


def test_tensor_to_wav_bytes_fallback_when_torchaudio_save_fails():
    """_tensor_to_wav_bytes falls back cleanly when torchaudio.save lacks torchcodec."""
    tensor = torch.zeros((2, 1600), dtype=torch.float32)
    with patch("torchaudio.save", side_effect=ImportError("TorchCodec required")):
        wav_bytes = DemucsAmbientPreserver._tensor_to_wav_bytes(tensor, 44100)
    assert wav_bytes[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 44100
        assert wf.getnframes() == 1600
