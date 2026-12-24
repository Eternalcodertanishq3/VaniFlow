"""
Unit tests for AmbientAudioPreserver.
Tests separation and remix with mocked scipy.
"""

import io
import wave
from unittest.mock import patch

import numpy as np
import pytest

from vaaniflow.audio.ambient_separator import AmbientAudioPreserver, SeparationResult


@pytest.fixture
def preserver():
    return AmbientAudioPreserver(enabled=True)


@pytest.fixture
def disabled_preserver():
    return AmbientAudioPreserver(enabled=False)


@pytest.mark.asyncio
async def test_disabled_returns_original(disabled_preserver):
    """Disabled preserver should return original audio unchanged."""
    audio = b"original_audio_bytes" * 100
    result = await disabled_preserver.separate(audio)
    assert result.vocals_bytes == audio
    assert result.ambient_bytes == b""
    assert result.has_significant_ambient is False


@pytest.mark.asyncio
async def test_scipy_unavailable_returns_original(preserver):
    """If scipy is not installed, return original audio."""
    preserver._scipy_available = False
    audio = b"original_audio" * 100
    result = await preserver.separate(audio)
    assert result.vocals_bytes == audio
    assert result.ambient_bytes == b""


@pytest.mark.asyncio
async def test_separation_result_structure():
    """SeparationResult should have correct fields."""
    result = SeparationResult(
        vocals_bytes=b"vocals",
        ambient_bytes=b"ambient",
        ambient_level_db=-20.0,
        has_significant_ambient=True,
    )
    assert result.vocals_bytes == b"vocals"
    assert result.ambient_bytes == b"ambient"
    assert result.ambient_level_db == -20.0
    assert result.has_significant_ambient is True


@pytest.mark.asyncio
async def test_remix_no_ambient_returns_dubbed(preserver):
    """Remix with empty ambient should return dubbed audio unchanged."""
    dubbed = b"dubbed_audio_bytes"
    result = await preserver.remix(dubbed, b"")
    assert result == dubbed


@pytest.mark.asyncio
async def test_remix_disabled_returns_dubbed(disabled_preserver):
    """Disabled preserver remix should return dubbed audio unchanged."""
    dubbed = b"dubbed_audio_bytes"
    result = await disabled_preserver.remix(dubbed, b"ambient")
    assert result == dubbed


@pytest.mark.asyncio
async def test_separation_error_graceful(preserver):
    """Separation errors should fall back gracefully."""
    preserver._scipy_available = True
    with patch.object(preserver, "_separate_sync", side_effect=Exception("STFT failed")):
        result = await preserver.separate(b"audio" * 100)
        assert result.vocals_bytes == b"audio" * 100
        assert result.ambient_bytes == b""


def _make_dual_tone_noise_wav(duration_s: float = 2.0, sr: int = 16000) -> bytes:
    """Create a 2s 16kHz mono WAV with dual tones and background noise."""
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    signal = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.08 * rng.normal(0.0, 1.0, size=len(t))
    )
    pcm = (np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.mark.asyncio
async def test_real_separate_and_remix_wav_without_winerror(preserver):
    """Real AmbientAudioPreserver.separate() and remix() succeed on Windows without WinError 5."""
    wav_bytes = _make_dual_tone_noise_wav(duration_s=2.0, sr=16000)
    sep = await preserver.separate(wav_bytes)

    assert len(sep.vocals_bytes) > 44
    assert len(sep.ambient_bytes) > 44
    assert sep.vocals_bytes[:4] == b"RIFF"
    assert sep.ambient_bytes[:4] == b"RIFF"

    remixed = await preserver.remix(wav_bytes, sep.ambient_bytes)
    assert len(remixed) > 44
    with wave.open(io.BytesIO(remixed), "rb") as wf:
        assert wf.getnframes() > 0
        assert wf.getframerate() == 16000
