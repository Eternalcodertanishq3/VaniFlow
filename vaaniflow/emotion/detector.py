"""
EmotionPreserver — detect emotional tone from audio and preserve it in TTS.

This is a unique original feature of VaaniFlow.
Most dubbing pipelines translate words. We preserve feelings.

Emotion detection pipeline:
  1. Extract audio features (pitch, energy, tempo) using librosa
  2. Classify into 5 emotions: neutral, happy, sad, angry, excited
  3. Map emotion -> TTS voice parameters (speaking_rate, pitch, stability)
  4. Inject parameters into TTS synthesis request

This is designed to be fast and local — no API call needed.
Runs in executor to avoid blocking the event loop.
"""

import asyncio
import importlib.util
import io
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import structlog

log = structlog.get_logger(__name__)


class EmotionLabel(StrEnum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    EXCITED = "excited"
    FEARFUL = "fearful"


@dataclass
class EmotionResult:
    label: EmotionLabel
    confidence: float  # 0.0 - 1.0
    pitch_mean_hz: float  # mean pitch of segment
    energy_rms: float  # RMS energy
    tempo_bpm: float  # estimated speaking tempo
    # Derived TTS parameters
    speaking_rate: float  # inject into TTSSynthesisRequest
    pitch_shift: float  # inject into TTSSynthesisRequest
    tts_stability: float  # inject into ElevenLabs voice settings


# Emotion -> TTS parameter mapping
EMOTION_TTS_PARAMS = {
    EmotionLabel.NEUTRAL: {"speaking_rate": 1.0, "pitch_shift": 0.0, "stability": 0.75},
    EmotionLabel.HAPPY: {"speaking_rate": 1.1, "pitch_shift": 0.15, "stability": 0.6},
    EmotionLabel.SAD: {"speaking_rate": 0.88, "pitch_shift": -0.1, "stability": 0.85},
    EmotionLabel.ANGRY: {"speaking_rate": 1.15, "pitch_shift": 0.05, "stability": 0.45},
    EmotionLabel.EXCITED: {"speaking_rate": 1.2, "pitch_shift": 0.2, "stability": 0.4},
    EmotionLabel.FEARFUL: {"speaking_rate": 1.05, "pitch_shift": 0.1, "stability": 0.55},
}


def _decode_mono_16k(
    audio_bytes: bytes, *, use_librosa: bool = True
) -> tuple[np.ndarray, int] | None:
    """
    Decode raw audio bytes to a mono 16 kHz float32 waveform in [-1.0, 1.0].

    Uses librosa when available and permitted, otherwise decodes WAV via stdlib
    wave + scipy.signal.resample_poly or decodes compressed formats via ffmpeg pipe.
    Returns None cleanly on empty, invalid, or unparseable bytes.
    """
    if not audio_bytes:
        return None

    if use_librosa and importlib.util.find_spec("librosa") is not None:
        try:
            import librosa

            y, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
            arr = np.asarray(y, dtype=np.float32)
            if len(arr) > 0 and int(sr) > 0:
                return arr, int(sr)
        except Exception:
            pass

    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                nframes = wf.getnframes()
                if nchannels < 1 or framerate <= 0 or nframes <= 0 or sampwidth not in (1, 2, 3, 4):
                    return None
                raw = wf.readframes(nframes)

            if not raw:
                return None

            if sampwidth == 1:
                samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sampwidth == 2:
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 3:
                raw_u8 = np.frombuffer(raw, dtype=np.uint8)
                usable = (len(raw_u8) // 3) * 3
                if usable == 0:
                    return None
                triples = raw_u8[:usable].reshape(-1, 3).astype(np.int32)
                vals = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
                vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
                samples = vals.astype(np.float32) / 8388608.0
            else:
                samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0

            if nchannels > 1:
                usable_ch = (len(samples) // nchannels) * nchannels
                if usable_ch == 0:
                    return None
                samples = samples[:usable_ch].reshape(-1, nchannels).mean(axis=1).astype(np.float32)

            if framerate != 16000:
                from scipy.signal import resample_poly

                g = math.gcd(16000, framerate)
                samples = resample_poly(samples, 16000 // g, framerate // g).astype(np.float32)

            if len(samples) == 0:
                return None
            return samples, 16000
        except Exception:
            return None

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is not None:
        try:
            res = subprocess.run(
                [
                    ffmpeg_path,
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    "pipe:0",
                    "-f",
                    "s16le",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "pipe:1",
                ],
                input=audio_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            if res.returncode == 0 and len(res.stdout) >= 2:
                usable_bytes = (len(res.stdout) // 2) * 2
                samples = (
                    np.frombuffer(res.stdout[:usable_bytes], dtype=np.int16).astype(np.float32)
                    / 32768.0
                )
                if len(samples) > 0:
                    return samples, 16000
        except Exception:
            return None

    return None


def _extract_pitch_scipy(y: np.ndarray, sr: int) -> float:
    """Estimate mean fundamental frequency (75-500 Hz) via frame-wise YIN CMNDF."""
    if len(y) == 0 or sr <= 0:
        return 0.0

    overall_rms = float(np.sqrt(np.mean(y**2)))
    if overall_rms < 1e-6:
        return 0.0

    frame_len = max(int(0.040 * sr), 256)
    hop_len = max(int(0.020 * sr), 128)
    min_lag = max(1, int(sr / 500.0))
    max_lag = int(sr / 75.0)
    if frame_len <= max_lag + 4 or len(y) < frame_len:
        return 0.0

    from numpy.lib.stride_tricks import sliding_window_view

    window_w = frame_len - max_lag
    taus = np.arange(1, max_lag + 1, dtype=np.float64)
    voiced_f0s: list[float] = []
    energy_thresh = max(1e-5, 0.1 * overall_rms)

    for start in range(0, len(y) - frame_len + 1, hop_len):
        frame = y[start : start + frame_len].astype(np.float64)
        frame = frame - np.mean(frame)
        if float(np.sqrt(np.mean(frame**2))) < energy_thresh:
            continue

        x0 = frame[:window_w]
        shifted = sliding_window_view(frame, window_w)[1 : max_lag + 1]
        diff = np.mean((x0[None, :] - shifted) ** 2, axis=1)
        cum_mean = np.cumsum(diff) / taus
        cmndf = np.where(cum_mean > 1e-12, diff / cum_mean, 1.0)

        sub = cmndf[min_lag - 1 :]
        below = np.flatnonzero(sub < 0.2)
        if len(below) > 0:
            idx = int(below[0])
            while idx + 1 < len(sub) and sub[idx + 1] < sub[idx]:
                idx += 1
        elif float(np.min(sub)) < 0.35:
            idx = int(np.argmin(sub))
        else:
            continue

        tau_idx = (min_lag - 1) + idx
        tau = float(tau_idx + 1)
        if 0 < tau_idx < len(cmndf) - 1:
            y0, y1, y2 = cmndf[tau_idx - 1], cmndf[tau_idx], cmndf[tau_idx + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                if -1.0 <= delta <= 1.0:
                    tau += delta

        if tau > 0:
            f0 = sr / tau
            if 75.0 <= f0 <= 500.0:
                voiced_f0s.append(f0)

    return float(np.mean(voiced_f0s)) if voiced_f0s else 0.0


def _estimate_tempo_scipy(y: np.ndarray, sr: int) -> float:
    """Estimate speech/syllable tempo (BPM) from short-time energy onset autocorrelation."""
    hop = max(1, int(0.010 * sr))
    win = max(hop, int(0.025 * sr))
    if len(y) < win + hop:
        return 120.0

    from numpy.lib.stride_tricks import sliding_window_view

    frames = sliding_window_view(y, win)[::hop]
    env = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    onset = np.maximum(0.0, np.diff(env))
    if len(onset) < 10 or float(np.std(onset)) < 1e-7:
        return 120.0

    env_sr = sr / float(hop)
    min_lag = max(1, int(env_sr * 60.0 / 220.0))
    max_lag = min(len(onset) - 2, int(env_sr * 60.0 / 50.0))
    if max_lag <= min_lag:
        return 120.0

    centered = onset - np.mean(onset)
    acf = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
    if acf[0] <= 1e-12:
        return 120.0
    norm_acf = acf / acf[0]
    window = norm_acf[min_lag : max_lag + 1]
    best_offset = int(np.argmax(window))
    if float(window[best_offset]) <= 0.1:
        return 120.0
    best_lag = min_lag + best_offset
    return float(60.0 * env_sr / best_lag)


class EmotionPreserver:
    """
    Detects emotion from original audio segments and maps it to TTS parameters.

    Usage:
        preserver = EmotionPreserver()
        emotion = await preserver.detect(segment_audio_bytes)
        tts_request.speaking_rate = emotion.speaking_rate
        tts_request.pitch = emotion.pitch_shift
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._librosa_available: bool | None = None

    def _check_librosa(self) -> bool:
        if self._librosa_available is None:
            self._librosa_available = importlib.util.find_spec("librosa") is not None
            if not self._librosa_available:
                log.warning(
                    "librosa_not_installed",
                    message="pip install librosa for emotion detection",
                    fallback="using scipy/numpy prosodic fallback",
                )
        return self._librosa_available

    async def detect(self, audio_bytes: bytes, language: str = "en") -> EmotionResult:
        """
        Detect emotion from raw audio bytes.
        Uses scipy/numpy prosodic fallback if librosa is unavailable,
        and returns neutral if disabled, too short, or unparseable.
        """
        if not self.enabled or len(audio_bytes) < 500:
            return self._neutral_result()

        if not self._check_librosa():
            log.warning(
                "emotion_librosa_unavailable_using_scipy_fallback",
                language=language,
            )
            try:
                return await asyncio.to_thread(self._detect_scipy_sync, audio_bytes)
            except Exception as e:
                log.warning("emotion_detection_failed", error=str(e))
                return self._neutral_result()

        try:
            return await asyncio.to_thread(self._detect_sync, audio_bytes)
        except Exception as e:
            log.warning("emotion_detection_failed", error=str(e))
            return self._neutral_result()

    def _detect_scipy_sync(self, audio_bytes: bytes) -> EmotionResult:
        """Synchronous emotion detection using scipy/numpy prosodic features."""
        from scipy.signal import stft

        decoded = _decode_mono_16k(audio_bytes, use_librosa=False)
        if decoded is None:
            return self._neutral_result()
        y, sr = decoded

        if len(y) < sr * 0.3:
            return self._neutral_result()

        energy_rms = float(np.sqrt(np.mean(y**2)))
        zcr = float(np.mean(np.diff(np.signbit(y)))) if len(y) > 1 else 0.0
        pitch_mean = _extract_pitch_scipy(y, sr)
        tempo = _estimate_tempo_scipy(y, sr)

        nperseg = min(2048, len(y))
        freqs, _, zxx = stft(y, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        mag = np.abs(zxx)
        mag_sum = np.sum(mag, axis=0)
        valid = mag_sum > 1e-12
        if np.any(valid):
            centroids = np.sum(freqs[:, None] * mag[:, valid], axis=0) / mag_sum[valid]
            spectral_centroid = float(np.mean(centroids))
        else:
            spectral_centroid = 0.0

        label = self._classify_emotion(
            pitch_mean=pitch_mean,
            energy_rms=energy_rms,
            tempo=tempo,
            spectral_centroid=spectral_centroid,
            zcr=zcr,
        )

        params = EMOTION_TTS_PARAMS[label]

        log.debug(
            "emotion_detected_scipy_fallback",
            label=label,
            pitch_hz=round(pitch_mean, 1),
            energy=round(energy_rms, 4),
            tempo_bpm=round(tempo, 1),
        )

        return EmotionResult(
            label=label,
            confidence=0.70,
            pitch_mean_hz=pitch_mean,
            energy_rms=energy_rms,
            tempo_bpm=tempo,
            speaking_rate=params["speaking_rate"],
            pitch_shift=params["pitch_shift"],
            tts_stability=params["stability"],
        )

    def _detect_sync(self, audio_bytes: bytes) -> EmotionResult:
        """Synchronous emotion detection using librosa audio features."""
        import librosa

        decoded = _decode_mono_16k(audio_bytes, use_librosa=True)
        if decoded is None:
            return self._neutral_result()
        y, sr = decoded

        if len(y) < sr * 0.3:  # Less than 0.3 seconds
            return self._neutral_result()

        # Feature extraction
        pitch_mean = self._extract_pitch(y, sr)
        energy_rms = float(np.sqrt(np.mean(y**2)))
        tempo_val = librosa.beat.beat_track(y=y, sr=sr)
        tempo = (
            float(tempo_val[0])
            if hasattr(tempo_val[0], "__float__")
            else float(tempo_val[0].item())
            if hasattr(tempo_val[0], "item")
            else 120.0
        )

        # Spectral features for additional discrimination
        spectral_centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=y)))

        # Rule-based emotion classification
        label = self._classify_emotion(
            pitch_mean=pitch_mean,
            energy_rms=energy_rms,
            tempo=tempo,
            spectral_centroid=spectral_centroid,
            zcr=zcr,
        )

        params = EMOTION_TTS_PARAMS[label]

        log.debug(
            "emotion_detected",
            label=label,
            pitch_hz=round(pitch_mean, 1),
            energy=round(energy_rms, 4),
            tempo_bpm=round(tempo, 1),
        )

        return EmotionResult(
            label=label,
            confidence=0.75,
            pitch_mean_hz=pitch_mean,
            energy_rms=energy_rms,
            tempo_bpm=tempo,
            speaking_rate=params["speaking_rate"],
            pitch_shift=params["pitch_shift"],
            tts_stability=params["stability"],
        )

    def _extract_pitch(self, y, sr) -> float:
        """Extract mean fundamental frequency (F0)."""
        import librosa
        import numpy as np

        try:
            f0, voiced_flag, _ = librosa.pyin(
                y, fmin=float(librosa.note_to_hz("C2")), fmax=float(librosa.note_to_hz("C7")), sr=sr
            )
            voiced_f0 = f0[voiced_flag > 0.5] if f0 is not None else np.array([])
            return float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
        except Exception:
            return 0.0

    def _classify_emotion(
        self,
        pitch_mean: float,
        energy_rms: float,
        tempo: float,
        spectral_centroid: float,
        zcr: float,
    ) -> EmotionLabel:
        """
        Rule-based emotion classifier.
        Based on prosodic feature research for speech emotion recognition.
        """
        HIGH_PITCH = pitch_mean > 220
        LOW_PITCH = pitch_mean < 130 and pitch_mean > 0
        HIGH_ENERGY = energy_rms > 0.08
        LOW_ENERGY = energy_rms < 0.02
        FAST_TEMPO = tempo > 150
        SLOW_TEMPO = tempo < 90
        HIGH_CENTROID = spectral_centroid > 3000

        if HIGH_ENERGY and FAST_TEMPO and HIGH_PITCH:
            return EmotionLabel.EXCITED
        elif HIGH_ENERGY and HIGH_CENTROID and FAST_TEMPO:
            return EmotionLabel.ANGRY
        elif HIGH_PITCH and FAST_TEMPO and not HIGH_ENERGY:
            return EmotionLabel.HAPPY
        elif LOW_PITCH and SLOW_TEMPO and LOW_ENERGY:
            return EmotionLabel.SAD
        elif HIGH_PITCH and HIGH_ENERGY and not FAST_TEMPO:
            return EmotionLabel.FEARFUL
        else:
            return EmotionLabel.NEUTRAL

    def _neutral_result(self) -> EmotionResult:
        params = EMOTION_TTS_PARAMS[EmotionLabel.NEUTRAL]
        return EmotionResult(
            label=EmotionLabel.NEUTRAL,
            confidence=1.0,
            pitch_mean_hz=0.0,
            energy_rms=0.0,
            tempo_bpm=0.0,
            speaking_rate=params["speaking_rate"],
            pitch_shift=params["pitch_shift"],
            tts_stability=params["stability"],
        )
