"""
Audio stitching — reassemble TTS segments with original timing.
Uses native FFmpeg filtergraphs for highly efficient stream processing.
"""

import asyncio
import math
import os
import shutil
import tempfile
from pathlib import Path

import structlog

from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.config import settings
from vaaniflow.exceptions import AudioProcessingError, AudioStitchingError
from vaaniflow.models import AudioSegment
from vaaniflow.storage.artifact_store import make_atomic_temp_path
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

log = structlog.get_logger(__name__)


def _resolve_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _resolve_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def _detect_audio_suffix(audio_bytes: bytes) -> str:
    """Detect container/codec suffix from audio magic bytes."""
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return ".wav"
    if audio_bytes[:3] == b"ID3" or (
        len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0
    ):
        return ".mp3"
    if audio_bytes[:4] == b"OggS":
        return ".ogg"
    if audio_bytes[:4] == b"fLaC":
        return ".flac"
    return ".wav"


class AudioStitcher:
    """
    Stitch TTS audio segments back together with original timing.
    Uses FFmpeg filtergraphs to assemble audio efficiently without
    loading the entire uncompressed stream into Python's memory.
    """

    def __init__(self, output_dir: Path | None = None):
        self.output_dir = Path(output_dir) if output_dir else Path(settings.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.last_segment_timings: list[dict[str, float]] = []

    async def stitch(
        self,
        segments: list[AudioSegment],
        total_duration_ms: float,
        job_id: str,
        *,
        preserve_timing: bool = True,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        """
        Stitch all TTS segments into a single audio file atomically.

        Args:
            segments: List of AudioSegments with audio_bytes populated.
            total_duration_ms: Total duration of the original audio.
            job_id: Job ID for output filename.
            preserve_timing: When False, disables atempo speedup/clamping and trailing padding.
            cancellation_token: Optional cooperative cancellation token.

        Returns:
            Path to the stitched output audio file.
        """
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()

        log.info(
            "stitching_started_ffmpeg",
            segments=len(segments),
            total_duration_ms=total_duration_ms,
            job_id=job_id,
            preserve_timing=preserve_timing,
        )

        self.last_segment_timings = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"dubbed_{job_id}.wav"
        tmp_output_path = make_atomic_temp_path(output_path)

        ffmpeg_path = _resolve_ffmpeg()
        if not ffmpeg_path:
            raise AudioProcessingError("ffmpeg not found in PATH")

        try:
            # Use a temporary directory to store individual segments for ffmpeg
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_dir_path = Path(temp_dir)
                inputs: list[str] = []
                filter_parts: list[str] = []
                concat_inputs: list[str] = []

                cursor_ms: float = 0.0
                input_idx = 0

                for i, segment in enumerate(segments):
                    if cancellation_token is not None:
                        cancellation_token.raise_if_cancelled()

                    if not segment.audio_bytes:
                        log.warning("segment_missing_audio", index=segment.index)
                        continue

                    # Pre-silence / overlap handling based on cumulative cursor_ms
                    gap_ms = segment.start_ms - cursor_ms
                    overlap_ms = 0.0
                    if preserve_timing and gap_ms > 0.5:
                        gap_sec = gap_ms / 1000.0
                        silence_label = f"silence{i}"
                        filter_parts.append(
                            f"aevalsrc=exprs=0:d={gap_sec:.6f}:s=44100:c=mono[{silence_label}]"
                        )
                        concat_inputs.append(f"[{silence_label}]")
                        cursor_ms += gap_ms
                        log.debug("gap_silence_added", index=i, gap_ms=round(gap_ms, 1))
                    elif preserve_timing and gap_ms < -0.5:
                        overlap_ms = -gap_ms
                        log.warning(
                            "segment_overlap_shift",
                            index=segment.index,
                            overlap_ms=round(overlap_ms, 1),
                            cursor_ms=round(cursor_ms, 1),
                            start_ms=round(segment.start_ms, 1),
                        )

                    # Save TTS audio bytes to temp file with detected format suffix
                    suffix = _detect_audio_suffix(segment.audio_bytes)
                    seg_file = temp_dir_path / f"seg_{i}{suffix}"
                    await asyncio.to_thread(seg_file.write_bytes, segment.audio_bytes)
                    inputs.append(str(seg_file))

                    # Get actual duration to determine time-fit adjustments
                    duration_sec = await self._get_duration(
                        seg_file, cancellation_token=cancellation_token
                    )
                    actual_ms = duration_sec * 1000.0
                    expected_ms = max(0.0, segment.end_ms - segment.start_ms)

                    audio_label = f"audio{i}"
                    overflow_ms = 0.0
                    placed_ms = 0.0

                    if not preserve_timing:
                        filter_parts.append(
                            f"[{input_idx}:a]aformat=sample_rates=44100:channel_layouts=mono[{audio_label}]"
                        )
                        concat_inputs.append(f"[{audio_label}]")
                        placed_ms = actual_ms if actual_ms > 0 else expected_ms
                        cursor_ms += placed_ms
                    elif expected_ms > 0 and actual_ms > expected_ms + 1.0:
                        ratio = actual_ms / expected_ms
                        if ratio <= 1.5:
                            filter_parts.append(
                                f"[{input_idx}:a]atempo={ratio:.6f},"
                                f"aformat=sample_rates=44100:channel_layouts=mono[{audio_label}]"
                            )
                            placed_ms = expected_ms
                            log.debug("segment_sped_up", index=i, factor=round(ratio, 3))
                        elif ratio <= 1.75:
                            stage = math.sqrt(ratio)
                            filter_parts.append(
                                f"[{input_idx}:a]atempo={stage:.6f},atempo={stage:.6f},"
                                f"aformat=sample_rates=44100:channel_layouts=mono[{audio_label}]"
                            )
                            placed_ms = expected_ms
                            log.debug("segment_sped_up_two_stage", index=i, factor=round(ratio, 3))
                        else:
                            stage = math.sqrt(1.75)
                            filter_parts.append(
                                f"[{input_idx}:a]atempo={stage:.6f},atempo={stage:.6f},"
                                f"aformat=sample_rates=44100:channel_layouts=mono[{audio_label}]"
                            )
                            placed_ms = actual_ms / 1.75
                            overflow_ms = placed_ms - expected_ms
                            log.warning(
                                "segment_atempo_overflow",
                                index=segment.index,
                                ratio=round(ratio, 3),
                                overflow_ms=round(overflow_ms, 1),
                            )
                        concat_inputs.append(f"[{audio_label}]")
                        cursor_ms += placed_ms
                    elif expected_ms > 0 and actual_ms > 0 and actual_ms < expected_ms - 1.0:
                        filter_parts.append(
                            f"[{input_idx}:a]aformat=sample_rates=44100:channel_layouts=mono[{audio_label}]"
                        )
                        concat_inputs.append(f"[{audio_label}]")
                        trail_ms = expected_ms - actual_ms
                        trail_label = f"trail{i}"
                        filter_parts.append(
                            f"aevalsrc=exprs=0:d={trail_ms / 1000.0:.6f}:s=44100:c=mono[{trail_label}]"
                        )
                        concat_inputs.append(f"[{trail_label}]")
                        placed_ms = expected_ms
                        cursor_ms += expected_ms
                    else:
                        filter_parts.append(
                            f"[{input_idx}:a]aformat=sample_rates=44100:channel_layouts=mono[{audio_label}]"
                        )
                        concat_inputs.append(f"[{audio_label}]")
                        placed_ms = actual_ms if actual_ms > 0 else expected_ms
                        cursor_ms += placed_ms

                    self.last_segment_timings.append(
                        {
                            "index": float(segment.index),
                            "start_ms": float(segment.start_ms),
                            "end_ms": float(segment.end_ms),
                            "actual_ms": float(actual_ms),
                            "placed_ms": float(placed_ms),
                            "cursor_ms": float(cursor_ms),
                            "overflow_ms": float(overflow_ms),
                            "overlap_ms": float(overlap_ms),
                        }
                    )
                    input_idx += 1

                # Add final padding to match total duration when preserve_timing is enabled
                if preserve_timing and concat_inputs and total_duration_ms > cursor_ms + 0.5:
                    pad_ms = total_duration_ms - cursor_ms
                    pad_sec = pad_ms / 1000.0
                    filter_parts.append(
                        f"aevalsrc=exprs=0:d={pad_sec:.6f}:s=44100:c=mono[padding]"
                    )
                    concat_inputs.append("[padding]")

                if not concat_inputs:
                    # Fallback if no valid segments
                    total_sec = max(total_duration_ms, 100.0) / 1000.0
                    filter_parts.append(
                        f"aevalsrc=exprs=0:d={total_sec:.6f}:s=44100:c=mono[outa]"
                    )
                else:
                    concat_filter = (
                        "".join(concat_inputs) + f"concat=n={len(concat_inputs)}:v=0:a=1[outa]"
                    )
                    filter_parts.append(concat_filter)

                filtergraph = ";".join(filter_parts)

                # Construct FFmpeg command writing to sibling atomic temp file first
                cmd = [ffmpeg_path, "-nostdin", "-y"]
                for inp in inputs:
                    cmd.extend(["-protocol_whitelist", "file,pipe", "-i", inp])

                cmd.extend(
                    [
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
                        str(tmp_output_path),
                    ]
                )

                log.debug("ffmpeg_stitching_cmd", command=" ".join(cmd))

                rc, _stdout, stderr = await run_subprocess_cancellable(
                    cmd,
                    timeout=120.0,
                    cancellation_token=cancellation_token,
                )
                if rc != 0:
                    err = stderr.decode(errors="replace") if stderr else "Unknown error"
                    log.error("ffmpeg_stitching_failed", stderr=err[:500])
                    raise AudioProcessingError(f"FFmpeg stitching failed: {err[:500]}")

                if not tmp_output_path.exists():
                    raise AudioProcessingError("FFmpeg completed but output file is missing")

                await asyncio.to_thread(os.replace, tmp_output_path, output_path)

                log.info(
                    "stitching_completed",
                    output_path=str(output_path),
                    output_size_bytes=output_path.stat().st_size,
                )

                return output_path

        except (AudioProcessingError, JobCancelledError):
            tmp_output_path.unlink(missing_ok=True)
            raise
        except Exception as e:
            tmp_output_path.unlink(missing_ok=True)
            raise AudioProcessingError(f"Audio stitching failed ({type(e).__name__}): {e}")

    async def merge_video_and_audio(
        self,
        original_video_path: Path,
        dubbed_audio_path: Path,
        job_id: str,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        """Combine original video stream with new dubbed audio track atomically."""
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        ext = original_video_path.suffix.lower() or ".mp4"
        output_video_path = self.output_dir / f"dubbed_video_{job_id}{ext}"
        tmp_video_path = make_atomic_temp_path(output_video_path)
        mux_fmt_map = {
            ".mp4": "mp4",
            ".mov": "mov",
            ".mkv": "matroska",
            ".webm": "webm",
            ".avi": "avi",
        }
        ffmpeg_path = _resolve_ffmpeg()
        if not ffmpeg_path:
            raise AudioStitchingError("ffmpeg not found in PATH")
        if not original_video_path.exists():
            raise AudioStitchingError(f"Original video not found: {original_video_path}")
        if not dubbed_audio_path.exists():
            raise AudioStitchingError(f"Dubbed audio not found: {dubbed_audio_path}")

        cmd = [
            ffmpeg_path,
            "-nostdin",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(original_video_path),
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(dubbed_audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
        ]
        if ext in mux_fmt_map:
            cmd.extend(["-f", mux_fmt_map[ext]])
        cmd.append(str(tmp_video_path))

        try:
            rc, _stdout, stderr = await run_subprocess_cancellable(
                cmd,
                timeout=120.0,
                cancellation_token=cancellation_token,
            )
        except JobCancelledError:
            tmp_video_path.unlink(missing_ok=True)
            raise
        except Exception as e:
            tmp_video_path.unlink(missing_ok=True)
            log.error("video_audio_merge_failed", error=str(e), output=str(output_video_path))
            raise AudioStitchingError(f"FFmpeg video/audio merge failed: {e}") from e

        if rc == 0 and tmp_video_path.exists():
            await asyncio.to_thread(os.replace, tmp_video_path, output_video_path)
            log.info("video_audio_merged", output=str(output_video_path))
            return output_video_path

        err = stderr.decode(errors="replace") if stderr else "Unknown error"
        tmp_video_path.unlink(missing_ok=True)
        log.error(
            "video_audio_merge_failed",
            returncode=rc,
            stderr=err[:500],
        )
        raise AudioStitchingError(f"FFmpeg video/audio merge failed (code {rc}): {err[:500]}")

    async def _get_duration(
        self,
        file_path: Path,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> float:
        """Get audio file duration using cancellable async ffprobe."""
        ffprobe_path = _resolve_ffprobe()
        if not ffprobe_path:
            return 0.0

        cmd = [
            ffprobe_path,
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ]
        try:
            rc, stdout, _stderr = await run_subprocess_cancellable(
                cmd,
                timeout=30.0,
                cancellation_token=cancellation_token,
            )
            if rc == 0:
                return float(stdout.decode().strip())
        except JobCancelledError:
            raise
        except Exception:
            pass
        return 0.0
