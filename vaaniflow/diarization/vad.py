"""
Voice Activity Detection (Silero VAD ONNX with deterministic numpy energy fallback).
Uses stdlib wave decoding so it runs reliably on Windows and Linux without pydub.
"""

from __future__ import annotations

import asyncio
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from vaaniflow.config import settings
from vaaniflow.models_manager import ModelManager

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class SpeechRegion:
    """Detected contiguous speech segment in milliseconds."""

    start_ms: float
    end_ms: float
    confidence: float = 1.0

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


def load_wav_mono_float32(audio_path: Path) -> tuple[np.ndarray, int]:
    """Decode PCM WAV into mono float32 array in [-1.0, 1.0] and sample rate."""
    with wave.open(str(audio_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if not raw or n_frames == 0:
        return np.zeros(0, dtype=np.float32), sample_rate

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        usable = (samples.size // n_channels) * n_channels
        samples = samples[:usable].reshape(-1, n_channels).mean(axis=1)

    return samples.astype(np.float32, copy=False), sample_rate


def _resample_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or samples.size == 0:
        return samples
    new_len = max(1, int(round(samples.size * target_sr / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class SileroVAD:
    """
    Silero VAD (MIT, ONNX) wrapper with zero-network energy-based fallback.
    """

    MANIFEST_MODEL_ID = "silero-vad"
    SAMPLE_RATE = 16000

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        min_speech_ms: float = 200.0,
        min_silence_ms: float = 250.0,
        model_manager: ModelManager | None = None,
        offline_mode: bool | None = None,
    ) -> None:
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms
        self._model_manager = model_manager
        self._offline_mode = offline_mode
        self._session: Any = None
        self._load_attempted = False
        self._lock = asyncio.Lock()

    def unload(self) -> None:
        self._session = None
        self._load_attempted = False

    def _load_onnx_sync(self) -> Any:
        if self._session is not None or self._load_attempted:
            return self._session
        self._load_attempted = True
        is_offline = (
            bool(settings.offline_mode)
            if self._offline_mode is None
            else bool(self._offline_mode)
        )
        try:
            manager = self._model_manager or ModelManager(
                manifest_path=settings.model_manifest_path,
                models_dir=settings.models_dir,
                offline_mode=is_offline,
            )
            model_dir = manager.resolve_verified_path(
                self.MANIFEST_MODEL_ID, offline_mode=is_offline
            )
            onnx_path = model_dir / "onnx" / "model.onnx"
            if not onnx_path.exists():
                onnx_path = model_dir / "model.onnx"
            if not onnx_path.exists():
                return None

            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            log.info("silero_vad_onnx_loaded", path=str(onnx_path))
        except Exception as err:
            log.debug("silero_vad_onnx_unavailable_using_energy_fallback", reason=str(err))
            self._session = None
        return self._session

    async def detect_speech(self, audio_path: Path) -> list[SpeechRegion]:
        """Detect speech regions inside a WAV file."""
        async with self._lock:
            session = await asyncio.to_thread(self._load_onnx_sync)
        return await asyncio.to_thread(self._detect_file_sync, audio_path, session)

    def detect_array(self, samples: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        """Detect speech regions directly from a mono float32 waveform."""
        wav16 = _resample_linear(samples, sample_rate, self.SAMPLE_RATE)
        if self._session is not None:
            try:
                return self._detect_onnx(wav16, self._session)
            except Exception as err:
                log.debug("silero_vad_onnx_inference_failed", reason=str(err))
        return self._detect_energy(wav16, self.SAMPLE_RATE)

    def _detect_file_sync(self, audio_path: Path, session: Any) -> list[SpeechRegion]:
        samples, sr = load_wav_mono_float32(audio_path)
        wav16 = _resample_linear(samples, sr, self.SAMPLE_RATE)
        if wav16.size == 0:
            return []
        if session is not None:
            try:
                return self._detect_onnx(wav16, session)
            except Exception as err:
                log.debug("silero_vad_onnx_inference_failed", reason=str(err))
        return self._detect_energy(wav16, self.SAMPLE_RATE)

    def _detect_onnx(self, wav16: np.ndarray, session: Any) -> list[SpeechRegion]:
        """Run Silero VAD v5 ONNX framewise inference (512 samples @ 16 kHz = 32 ms)."""
        frame_size = 512
        context_size = 64
        sr_tensor = np.array(self.SAMPLE_RATE, dtype=np.int64)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, context_size), dtype=np.float32)

        probs: list[float] = []
        n_frames = (wav16.size + frame_size - 1) // frame_size
        for i in range(n_frames):
            chunk = wav16[i * frame_size : (i + 1) * frame_size]
            if chunk.size < frame_size:
                chunk = np.pad(chunk, (0, frame_size - chunk.size))
            inp = np.concatenate([context, chunk[None, :]], axis=1).astype(np.float32)
            out, state = session.run(None, {"input": inp, "state": state, "sr": sr_tensor})
            probs.append(float(np.squeeze(out)))
            context = inp[:, -context_size:]

        frame_ms = (frame_size / float(self.SAMPLE_RATE)) * 1000.0
        total_ms = (wav16.size / float(self.SAMPLE_RATE)) * 1000.0
        return self._probs_to_regions(probs, frame_ms, total_ms)

    def _detect_energy(self, samples: np.ndarray, sample_rate: int) -> list[SpeechRegion]:
        """Deterministic RMS energy VAD fallback when ONNX weights are not present."""
        if samples.size == 0:
            return []
        frame_len = max(1, int(sample_rate * 0.02))  # 20 ms
        n_frames = samples.size // frame_len
        if n_frames == 0:
            rms = float(np.sqrt(np.mean(samples * samples)))
            if rms > 0.01:
                return [SpeechRegion(0.0, (samples.size / float(sample_rate)) * 1000.0, 1.0)]
            return []

        framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
        peak = float(np.max(rms))
        if peak < 1e-4:
            return []

        noise_floor = float(np.percentile(rms, 15))
        dyn_thresh = max(0.01, noise_floor * 2.5, peak * 0.12)
        probs = [float(min(1.0, r / max(dyn_thresh, 1e-6) * 0.5)) for r in rms]
        frame_ms = (frame_len / float(sample_rate)) * 1000.0
        total_ms = (samples.size / float(sample_rate)) * 1000.0
        return self._probs_to_regions(probs, frame_ms, total_ms)

    def _probs_to_regions(
        self, probs: list[float], frame_ms: float, total_ms: float
    ) -> list[SpeechRegion]:
        regions: list[SpeechRegion] = []
        in_speech = False
        start_idx = 0
        conf_acc: list[float] = []

        for idx, p in enumerate(probs):
            active = p >= self.threshold
            if active and not in_speech:
                in_speech = True
                start_idx = idx
                conf_acc = [p]
            elif active and in_speech:
                conf_acc.append(p)
            elif not active and in_speech:
                in_speech = False
                start_ms = start_idx * frame_ms
                end_ms = min(total_ms, idx * frame_ms)
                conf = float(np.mean(conf_acc)) if conf_acc else 0.5
                regions.append(SpeechRegion(start_ms, end_ms, conf))
                conf_acc = []

        if in_speech:
            start_ms = start_idx * frame_ms
            conf = float(np.mean(conf_acc)) if conf_acc else 0.5
            regions.append(SpeechRegion(start_ms, total_ms, conf))

        if not regions:
            return []

        # Merge short silences < min_silence_ms
        merged: list[SpeechRegion] = [regions[0]]
        for reg in regions[1:]:
            prev = merged[-1]
            if (reg.start_ms - prev.end_ms) <= self.min_silence_ms:
                dur_a = max(1.0, prev.duration_ms)
                dur_b = max(1.0, reg.duration_ms)
                avg_conf = (prev.confidence * dur_a + reg.confidence * dur_b) / (dur_a + dur_b)
                merged[-1] = SpeechRegion(prev.start_ms, reg.end_ms, avg_conf)
            else:
                merged.append(reg)

        return [r for r in merged if r.duration_ms >= self.min_speech_ms]
