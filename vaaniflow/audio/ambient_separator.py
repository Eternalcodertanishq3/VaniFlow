"""
AmbientAudioPreserver — separate background audio from speech and re-layer after dubbing.

This is a unique original feature of VaaniFlow.
Most dubbing pipelines discard background music/ambient. We preserve it.

Technique: Spectral subtraction using scipy.
  1. Compute STFT of mixed audio
  2. Estimate noise/ambient profile from non-speech regions
  3. Subtract speech spectrum to isolate ambient
  4. After dubbing: layer dubbed speech + original ambient
"""

import asyncio
import io
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog

from vaaniflow.audio.stitcher import _read_wav_duration_sec, compute_ffmpeg_timeout
from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.exceptions import AudioProcessingError
from vaaniflow.storage.artifact_store import make_atomic_temp_path
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

log = structlog.get_logger(__name__)


def _decode_audio_to_float32(
    audio_bytes: bytes,
    target_sr: int | None = None,
    target_channels: int = 1,
) -> tuple[np.ndarray, int]:
    """
    Decode WAV or compressed audio bytes to float32 numpy array without temp files or pydub.

    Returns:
        (samples, sample_rate) where samples has shape (N,) if target_channels == 1
        or (2, N) if target_channels == 2.
    """
    if not audio_bytes:
        raise AudioProcessingError("Empty audio bytes")

    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            from scipy.io import wavfile
            from scipy.signal import resample_poly

            sr, data = wavfile.read(io.BytesIO(audio_bytes))
            if data.size == 0 or sr <= 0:
                raise ValueError("Empty WAV payload")

            if data.dtype == np.uint8:
                arr = (data.astype(np.float32) - 128.0) / 128.0
            elif data.dtype == np.int16:
                arr = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                arr = data.astype(np.float32) / 2147483648.0
            elif np.issubdtype(data.dtype, np.floating):
                arr = data.astype(np.float32)
            else:
                arr = data.astype(np.float32)

            if target_channels == 1:
                if arr.ndim == 2:
                    arr = arr.mean(axis=1)
            elif target_channels == 2:
                if arr.ndim == 1:
                    arr = np.stack([arr, arr], axis=0)
                else:
                    if arr.shape[1] == 1:
                        arr = np.repeat(arr, 2, axis=1).T
                    else:
                        arr = arr[:, :2].T

            if target_sr is not None and int(sr) != int(target_sr):
                g = math.gcd(int(sr), int(target_sr))
                up = int(target_sr) // g
                down = int(sr) // g
                arr = resample_poly(arr, up, down, axis=-1).astype(np.float32)
                sr = int(target_sr)

            return arr.astype(np.float32, copy=False), int(sr)
        except Exception:
            # Fall through to ffmpeg pipe for non-standard/24-bit WAV
            pass

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise AudioProcessingError("ffmpeg not found in PATH for audio decoding")

    sr_out = int(target_sr) if target_sr is not None else 44100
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
                str(target_channels),
                "-ar",
                str(sr_out),
                "pipe:1",
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
    except (subprocess.SubprocessError, OSError) as e:
        raise AudioProcessingError(f"ffmpeg decode failed: {e}") from e

    if res.returncode != 0 or len(res.stdout) < 2:
        err = res.stderr.decode(errors="replace").strip() if res.stderr else "empty output"
        raise AudioProcessingError(f"ffmpeg decode failed: {err[:300]}")

    usable = len(res.stdout) - (len(res.stdout) % (2 * target_channels))
    if usable < 2 * target_channels:
        raise AudioProcessingError("Decoded PCM output too short")

    arr = np.frombuffer(res.stdout[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if target_channels == 2:
        arr = arr.reshape(-1, 2).T
    return arr, sr_out


@dataclass
class SeparationResult:
    vocals_bytes: bytes
    ambient_bytes: bytes
    ambient_level_db: float
    has_significant_ambient: bool


class AmbientAudioPreserver:
    """
    Separates ambient/background audio from speech.
    Re-layers it after dubbing for a natural sound.
    """

    def __init__(self, enabled: bool = True, ambient_gain_db: float = -6.0):
        self.enabled = enabled
        self.ambient_gain_db = ambient_gain_db
        self._scipy_available: bool | None = None

    def _check_scipy(self) -> bool:
        if self._scipy_available is None:
            import importlib.util

            scipy_spec = importlib.util.find_spec("scipy")
            numpy_spec = importlib.util.find_spec("numpy")
            self._scipy_available = scipy_spec is not None and numpy_spec is not None
            if not self._scipy_available:
                log.warning(
                    "scipy_not_installed",
                    message="pip install scipy numpy for ambient separation",
                )
        return self._scipy_available

    async def separate(self, audio_bytes: bytes) -> SeparationResult:
        """
        Separate vocals from ambient audio.
        Returns both streams as bytes.
        """
        if not self.enabled or not self._check_scipy():
            return SeparationResult(
                vocals_bytes=audio_bytes,
                ambient_bytes=b"",
                ambient_level_db=-96.0,
                has_significant_ambient=False,
            )

        try:
            return await asyncio.to_thread(self._separate_sync, audio_bytes)
        except Exception as e:
            log.warning("ambient_separation_failed", error=str(e))
            return SeparationResult(
                vocals_bytes=audio_bytes,
                ambient_bytes=b"",
                ambient_level_db=-96.0,
                has_significant_ambient=False,
            )

    def _separate_sync(self, audio_bytes: bytes) -> SeparationResult:
        """Synchronous spectral subtraction."""
        from scipy.signal import istft, stft

        try:
            data, sr = _decode_audio_to_float32(audio_bytes, target_sr=16000, target_channels=1)

            # STFT
            nperseg = 1024
            _f, _t, Zxx = stft(data, fs=sr, nperseg=nperseg)

            magnitude = np.abs(Zxx)
            phase = np.angle(Zxx)

            # Estimate ambient: use the bottom 20th percentile of magnitude as noise floor
            noise_estimate = np.percentile(magnitude, 20, axis=1, keepdims=True)

            # Spectral subtraction
            vocals_mag = np.maximum(magnitude - noise_estimate * 1.5, 0)
            ambient_mag = np.minimum(magnitude, noise_estimate * 2.0)

            # Reconstruct
            vocals_complex = vocals_mag * np.exp(1j * phase)
            ambient_complex = ambient_mag * np.exp(1j * phase)

            _, vocals_signal = istft(vocals_complex, fs=sr, nperseg=nperseg)
            _, ambient_signal = istft(ambient_complex, fs=sr, nperseg=nperseg)

            # Compute ambient level
            ambient_rms = float(np.sqrt(np.mean(ambient_signal**2)))
            ambient_db = float(20 * np.log10(max(ambient_rms, 1e-10)))
            has_significant = ambient_db > -40

            # Convert back to bytes
            vocals_bytes = self._signal_to_bytes(vocals_signal, sr)
            ambient_bytes_out = self._signal_to_bytes(ambient_signal, sr)

            log.info(
                "ambient_separated",
                ambient_db=round(ambient_db, 1),
                has_significant_ambient=has_significant,
            )

            return SeparationResult(
                vocals_bytes=vocals_bytes,
                ambient_bytes=ambient_bytes_out,
                ambient_level_db=ambient_db,
                has_significant_ambient=has_significant,
            )

        except Exception as e:
            log.warning("spectral_subtraction_failed", error=str(e))
            return SeparationResult(
                vocals_bytes=audio_bytes,
                ambient_bytes=b"",
                ambient_level_db=-96.0,
                has_significant_ambient=False,
            )

    async def remix_files(
        self,
        dubbed_path: Path,
        ambient_path: Path,
        output_path: Path,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        """
        Streaming FFmpeg ambient remix with sidechain ducking and true-peak limiting.
        Avoids full-file RAM buffering and int16 clipping on long-form media.
        """
        if not self.enabled or not ambient_path.exists() or ambient_path.stat().st_size == 0:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if dubbed_path.resolve() != output_path.resolve():
                await asyncio.to_thread(shutil.copyfile, dubbed_path, output_path)
            return output_path

        ffmpeg_path = shutil.which("ffmpeg")
        if not ffmpeg_path:
            raise AudioProcessingError("ffmpeg not found in PATH for streaming ambient remix")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = make_atomic_temp_path(output_path)
        gain_linear = 10.0 ** (self.ambient_gain_db / 20.0)
        # Sidechain-duck ambient under active speech, mix, and limit peak below -1.0 dBTP
        filtergraph = (
            f"[0:a]aformat=sample_rates=44100:channel_layouts=mono,asplit=2[vox_mix][vox_sc];"
            f"[1:a]aformat=sample_rates=44100:channel_layouts=mono,volume={gain_linear:.4f}[amb];"
            f"[amb][vox_sc]sidechaincompress=threshold=0.05:ratio=6:attack=20:release=250[amb_duck];"
            f"[vox_mix][amb_duck]amix=inputs=2:duration=first:normalize=0,"
            f"alimiter=limit=0.891:level=disabled[outa]"
        )
        cmd = [
            ffmpeg_path,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(dubbed_path),
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(ambient_path),
            "-filter_complex",
            filtergraph,
            "-map",
            "[outa]",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            "-f",
            "wav",
            str(tmp_out),
        ]
        dur_s = await asyncio.to_thread(_read_wav_duration_sec, dubbed_path)
        timeout_s = compute_ffmpeg_timeout((dur_s or 0.0) * 1000.0, minimum=120.0)
        try:
            rc, _stdout, stderr = await run_subprocess_cancellable(
                cmd,
                timeout=timeout_s,
                cancellation_token=cancellation_token,
            )
            if rc != 0 or not tmp_out.exists():
                err = stderr.decode(errors="replace") if stderr else "unknown error"
                raise AudioProcessingError(f"FFmpeg ambient remix failed: {err[:400]}")
            await asyncio.to_thread(os.replace, tmp_out, output_path)
            log.info(
                "ambient_remixed_streaming",
                output=str(output_path),
                ambient_gain_db=self.ambient_gain_db,
            )
            return output_path
        except (AudioProcessingError, JobCancelledError):
            tmp_out.unlink(missing_ok=True)
            raise
        except Exception as e:
            tmp_out.unlink(missing_ok=True)
            raise AudioProcessingError(f"Streaming ambient remix failed: {e}") from e

    async def remix(self, dubbed_audio_bytes: bytes, ambient_bytes: bytes) -> bytes:
        """
        Layer dubbed speech with original ambient audio.
        """
        if not ambient_bytes or not self.enabled:
            return dubbed_audio_bytes

        try:
            return await asyncio.to_thread(self._remix_sync, dubbed_audio_bytes, ambient_bytes)
        except Exception as e:
            log.warning("ambient_remix_failed", error=str(e))
            return dubbed_audio_bytes

    def _remix_sync(self, dubbed_bytes: bytes, ambient_bytes: bytes) -> bytes:
        """Synchronous remix using numpy/scipy without temp files or pydub."""
        dubbed, dubbed_sr = _decode_audio_to_float32(
            dubbed_bytes, target_sr=None, target_channels=1
        )
        ambient, _ = _decode_audio_to_float32(
            ambient_bytes, target_sr=dubbed_sr, target_channels=1
        )

        # Match lengths
        if len(ambient) > len(dubbed):
            ambient = ambient[: len(dubbed)]
        elif len(ambient) < len(dubbed):
            ambient = np.pad(ambient, (0, len(dubbed) - len(ambient)))

        # Apply gain to ambient and overlay
        gain = 10.0 ** (self.ambient_gain_db / 20.0)
        mixed = np.clip(dubbed + ambient * gain, -1.0, 1.0)
        return self._signal_to_bytes(mixed, dubbed_sr)

    def _signal_to_bytes(self, signal, sr: int) -> bytes:
        """Convert numpy signal to WAV bytes."""
        from scipy.io import wavfile

        signal = np.clip(signal, -1.0, 1.0)
        signal_int16 = (signal * 32767).astype(np.int16)

        buffer = io.BytesIO()
        wavfile.write(buffer, sr, signal_int16)
        return buffer.getvalue()
