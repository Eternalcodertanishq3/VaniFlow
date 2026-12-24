"""
Audio normalization utilities.
Volume leveling and sample rate conversion.
"""

import asyncio
import shutil
from pathlib import Path

import structlog

from vaaniflow.audio.stitcher import _read_wav_duration_sec, compute_ffmpeg_timeout
from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.exceptions import AudioProcessingError
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

log = structlog.get_logger(__name__)


def _resolve_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


class AudioNormalizer:
    """
    Audio normalization — volume leveling and sample rate conversion.
    Uses ffmpeg for reliable cross-platform processing.
    """

    @staticmethod
    async def normalize_volume(
        input_path: Path,
        output_path: Path | None = None,
        target_lufs: float = -16.0,
        *,
        target_rate: int | None = 16000,
        true_peak_db: float = -1.5,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        """
        Normalize audio volume using EBU R128 loudness normalization.

        Args:
            input_path: Path to input audio.
            output_path: Path to output audio. If None, creates sibling .normalized.wav.
            target_lufs: Target loudness in LUFS (default -16.0).
            target_rate: Output sample rate in Hz (None preserves input sample rate).
            true_peak_db: True peak ceiling in dBTP (default -1.5).

        Returns:
            Path to normalized audio file.
        """
        if not input_path.exists():
            raise AudioProcessingError(f"Input file not found: {input_path}")

        if output_path is None:
            output_path = input_path.with_suffix(".normalized.wav")

        ffmpeg_path = _resolve_ffmpeg()
        if not ffmpeg_path:
            raise AudioProcessingError("ffmpeg not found in PATH")

        dur_s = await asyncio.to_thread(_read_wav_duration_sec, input_path)
        timeout_s = compute_ffmpeg_timeout((dur_s or 0.0) * 1000.0, minimum=120.0)

        try:
            cmd = [
                ffmpeg_path,
                "-nostdin",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(input_path),
                "-af",
                f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA=11",
            ]
            if target_rate is not None:
                cmd.extend(["-ar", str(target_rate)])
            cmd.extend(
                [
                    "-ac",
                    "1",
                    "-y",
                    str(output_path),
                ]
            )

            rc, _stdout, stderr = await run_subprocess_cancellable(
                cmd,
                timeout=timeout_s,
                cancellation_token=cancellation_token,
            )
            if rc != 0:
                err = stderr.decode(errors="replace") if stderr else "Unknown error"
                raise AudioProcessingError(f"Volume normalization failed: {err[:500]}")

            log.info(
                "volume_normalized",
                input=str(input_path),
                output=str(output_path),
                target_lufs=target_lufs,
            )

            return output_path

        except (AudioProcessingError, JobCancelledError):
            raise
        except Exception as e:
            raise AudioProcessingError(f"Volume normalization failed ({type(e).__name__}): {e}") from e

    @staticmethod
    async def convert_sample_rate(
        input_path: Path,
        output_path: Path | None = None,
        target_rate: int = 16000,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        """
        Convert audio sample rate.

        Args:
            input_path: Path to input audio.
            output_path: Output path. If None, creates new file.
            target_rate: Target sample rate in Hz.

        Returns:
            Path to resampled audio file.
        """
        if output_path is None:
            output_path = input_path.with_suffix(f".{target_rate}hz.wav")

        ffmpeg_path = _resolve_ffmpeg()
        if not ffmpeg_path:
            raise AudioProcessingError("ffmpeg not found in PATH")

        dur_s = await asyncio.to_thread(_read_wav_duration_sec, input_path)
        timeout_s = compute_ffmpeg_timeout((dur_s or 0.0) * 1000.0, minimum=120.0)
        try:
            cmd = [
                ffmpeg_path,
                "-nostdin",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(input_path),
                "-ar",
                str(target_rate),
                "-ac",
                "1",
                "-y",
                str(output_path),
            ]

            rc, _stdout, _stderr = await run_subprocess_cancellable(
                cmd,
                timeout=timeout_s,
                cancellation_token=cancellation_token,
            )
            if rc != 0:
                raise AudioProcessingError("Sample rate conversion failed")

            log.info(
                "sample_rate_converted",
                input=str(input_path),
                output=str(output_path),
                target_rate=target_rate,
            )

            return output_path

        except (AudioProcessingError, JobCancelledError):
            raise
        except Exception as e:
            raise AudioProcessingError(f"Sample rate conversion failed ({type(e).__name__}): {e}") from e
