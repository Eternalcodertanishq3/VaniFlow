"""
Unit tests for EmotionPreserver.
Tests neutral fallback, emotion classification, and TTS param mapping.
"""

import io
import wave
from unittest.mock import patch

import numpy as np
import pytest

from vaaniflow.emotion.detector import (
    EMOTION_TTS_PARAMS,
    EmotionLabel,
    EmotionPreserver,
    EmotionResult,
)
from vaaniflow.emotion.neural_detector import NeuralEmotionPreserver


@pytest.fixture
def preserver():
    return EmotionPreserver(enabled=True)


@pytest.fixture
def disabled_preserver():
    return EmotionPreserver(enabled=False)


@pytest.mark.asyncio
async def test_disabled_returns_neutral(disabled_preserver):
    """Disabled preserver should always return neutral."""
    result = await disabled_preserver.detect(b"fake_audio_data" * 100)
    assert result.label == EmotionLabel.NEUTRAL
    assert result.confidence == 1.0
    assert result.speaking_rate == 1.0
    assert result.pitch_shift == 0.0


@pytest.mark.asyncio
async def test_short_audio_returns_neutral(preserver):
    """Audio <500 bytes should return neutral."""
    result = await preserver.detect(b"short")
    assert result.label == EmotionLabel.NEUTRAL


@pytest.mark.asyncio
async def test_empty_audio_returns_neutral(preserver):
    """Empty audio should return neutral."""
    result = await preserver.detect(b"")
    assert result.label == EmotionLabel.NEUTRAL


@pytest.mark.asyncio
async def test_librosa_unavailable_returns_neutral(preserver):
    """If librosa is not installed, return neutral gracefully."""
    preserver._librosa_available = False
    result = await preserver.detect(b"fake_audio" * 100)
    assert result.label == EmotionLabel.NEUTRAL


def test_emotion_tts_params_complete():
    """All emotion labels should have TTS parameter mappings."""
    for label in EmotionLabel:
        assert label in EMOTION_TTS_PARAMS
        params = EMOTION_TTS_PARAMS[label]
        assert "speaking_rate" in params
        assert "pitch_shift" in params
        assert "stability" in params


def test_classify_emotion_excited(preserver):
    """High energy + fast tempo + high pitch → excited."""
    result = preserver._classify_emotion(
        pitch_mean=250,
        energy_rms=0.12,
        tempo=180,
        spectral_centroid=3500,
        zcr=0.1,
    )
    assert result == EmotionLabel.EXCITED


def test_classify_emotion_sad(preserver):
    """Low pitch + slow tempo + low energy → sad."""
    result = preserver._classify_emotion(
        pitch_mean=100,
        energy_rms=0.01,
        tempo=70,
        spectral_centroid=1500,
        zcr=0.02,
    )
    assert result == EmotionLabel.SAD


def test_classify_emotion_neutral(preserver):
    """Mid-range features → neutral."""
    result = preserver._classify_emotion(
        pitch_mean=170,
        energy_rms=0.05,
        tempo=120,
        spectral_centroid=2000,
        zcr=0.05,
    )
    assert result == EmotionLabel.NEUTRAL


def test_neutral_result_structure(preserver):
    """Neutral result should have correct structure."""
    result = preserver._neutral_result()
    assert isinstance(result, EmotionResult)
    assert result.label == EmotionLabel.NEUTRAL
    assert result.confidence == 1.0
    assert result.pitch_mean_hz == 0.0
    assert result.energy_rms == 0.0
    assert result.tempo_bpm == 0.0


# --- Language-Aware Router Tests ---


@pytest.fixture
def neural_preserver():
    return NeuralEmotionPreserver(enabled=True)


@pytest.mark.asyncio
async def test_neural_preserver_disabled_returns_neutral():
    """Disabled neural preserver should return neutral."""
    preserver = NeuralEmotionPreserver(enabled=False)
    result = await preserver.detect(b"fake_audio" * 100)
    assert result.label == EmotionLabel.NEUTRAL


@pytest.mark.asyncio
async def test_neural_preserver_short_audio_returns_neutral(neural_preserver):
    """Short audio should return neutral regardless of language."""
    result = await neural_preserver.detect(b"short", language="hi")
    assert result.label == EmotionLabel.NEUTRAL


@pytest.mark.asyncio
async def test_neural_preserver_empty_audio_returns_neutral(neural_preserver):
    """Empty audio returns neutral."""
    result = await neural_preserver.detect(b"", language="ta")
    assert result.label == EmotionLabel.NEUTRAL


def test_neural_preserver_language_routing_english(neural_preserver):
    """English should route to wav2vec2 model."""
    model_id = neural_preserver._get_model_id_for_language("en")
    assert "wav2vec2" in model_id.lower() or "xlsr" in model_id.lower()


def test_neural_preserver_language_routing_hindi(neural_preserver):
    """Hindi should route to IndicWav2Vec model."""
    model_id = neural_preserver._get_model_id_for_language("hi")
    assert "indic" in model_id.lower() or "ai4bharat" in model_id.lower()


def test_neural_preserver_language_routing_tamil(neural_preserver):
    """Tamil should route to IndicWav2Vec model."""
    model_id = neural_preserver._get_model_id_for_language("ta")
    assert "indic" in model_id.lower() or "ai4bharat" in model_id.lower()


def test_neural_preserver_language_routing_unknown(neural_preserver):
    """Unknown language should fall back to English model."""
    model_id = neural_preserver._get_model_id_for_language("xx")
    assert "wav2vec2" in model_id.lower() or "xlsr" in model_id.lower()


def _make_energetic_wav_bytes(duration_s: float = 0.8, sr: int = 16000) -> bytes:
    """Synthesize a high-pitch, high-energy, fast-pulsing WAV (>= 0.5s) for prosodic fallback."""
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    # 300 Hz fundamental + harmonics + 3 Hz amplitude modulation (~180 BPM)
    carrier = (
        0.5 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 3200.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 4500.0 * t)
    )
    envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.0 * t)
    y = np.clip(carrier * envelope * 0.5, -1.0, 1.0)
    pcm = (y * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.mark.asyncio
async def test_scipy_fallback_classifies_energetic_wav_and_warns(preserver):
    """With librosa unavailable, valid energetic WAV classifies via scipy fallback and logs warning."""
    preserver._librosa_available = False
    wav_bytes = _make_energetic_wav_bytes(duration_s=0.8)

    with patch("vaaniflow.emotion.detector.log.warning") as mock_warn:
        result = await preserver.detect(wav_bytes, language="en")

    assert mock_warn.called
    assert result.label != EmotionLabel.NEUTRAL
    assert result.pitch_mean_hz > 220.0
    assert result.energy_rms > 0.08
    assert result.confidence == pytest.approx(0.70)


@pytest.mark.asyncio
async def test_neural_preserver_emits_warning_on_rule_based_fallback(neural_preserver):
    """NeuralEmotionPreserver emits WARNING telemetry when falling back to rule-based detection."""
    wav_bytes = _make_energetic_wav_bytes(duration_s=0.8)

    with (
        patch.object(neural_preserver, "_check_dependencies", return_value=False),
        patch("vaaniflow.emotion.neural_detector.log.warning") as mock_warn,
    ):
        result = await neural_preserver.detect(wav_bytes, language="hi")

    assert isinstance(result, EmotionResult)
    warn_events = [call.args[0] for call in mock_warn.call_args_list if call.args]
    assert "neural_emotion_fallback_to_rule_based" in warn_events


def test_decode_mono_16k_ffmpeg_enforces_nostdin_and_protocol_whitelist():
    """_decode_mono_16k ffmpeg pipe invocation includes -nostdin and -protocol_whitelist file,pipe before -i."""
    from unittest.mock import MagicMock

    from vaaniflow.emotion.detector import _decode_mono_16k

    captured: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured.append(cmd)
        res = MagicMock()
        res.returncode = 0
        res.stdout = b"\x00\x01" * 100
        res.stderr = b""
        return res

    with (
        patch("vaaniflow.emotion.detector.shutil.which", return_value="ffmpeg"),
        patch("vaaniflow.emotion.detector.subprocess.run", side_effect=fake_run),
    ):
        decoded = _decode_mono_16k(b"ID3\x04\x00" + b"\x00" * 64, use_librosa=False)

    assert decoded is not None
    assert len(captured) == 1
    cmd = captured[0]
    assert cmd[1] == "-nostdin"
    i_idx = cmd.index("-i")
    assert cmd[i_idx - 2 : i_idx] == ["-protocol_whitelist", "file,pipe"]
    assert cmd[i_idx + 1] == "pipe:0"
