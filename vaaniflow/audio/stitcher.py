"""
Audio stitching — reassemble TTS segments with original timing.
Uses native FFmpeg filtergraphs for highly efficient stream processing.
"""

import asyncio
import io
import math
import os
import shutil
import tempfile
import wave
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


def compute_ffmpeg_timeout(duration_ms: float, minimum: float = 120.0) -> float:
    """Compute a duration-scaled FFmpeg timeout for long-form media."""
    duration_s = max(0.0, float(duration_ms) / 1000.0)
    return max(minimum, duration_s * 1.5)


def _read_wav_duration_sec(file_path: Path) -> float | None:
    """Read PCM WAV duration directly from headers in O(1) without spawning ffprobe."""
    try:
        with wave.open(str(file_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate > 0 and frames >= 0:
                return float(frames) / float(rate)
    except Exception:
        return None
    return None


def _escape_concat_path(path: Path) -> str:
    """Escape a filesystem path for FFmpeg concat demuxer single-quoted entries."""
    return str(path).replace("\\", "/").replace("'", "'\\''")


def _write_silence_wav(path: Path, duration_ms: float, sample_rate: int = 44100) -> None:
    """Write a mono 16-bit PCM silence WAV file in pure Python (no subprocess)."""
    n_frames = max(1, int(round((duration_ms / 1000.0) * sample_rate)))
    zero_block = b"\x00\x00" * 4096
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        remaining = n_frames
        while remaining > 0:
            take = min(remaining, 4096)
            wf.writeframes(zero_block[: take * 2])
            remaining -= take


def _read_pcm_wav_header_bytes(
    audio_bytes: bytes,
) -> tuple[float, bool] | None:
    """
    Parse WAV header directly from bytes in O(1).
    Returns (duration_sec, is_uniform_44k_mono_pcm16) or None if not a valid WAV.
    """
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0 or frames < 0:
                return None
            is_uniform = (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and rate == 44100
                and wf.getcomptype() == "NONE"
            )
            return float(frames) / float(rate), is_uniform
    except Exception:
        return None


def _concat_pcm_wavs_streaming(
    ops: list[tuple[str, Path | bytes | float]],
    output_path: Path,
    sample_rate: int = 44100,
    cancellation_token: CancellationToken | None = None,
) -> None:
    """
    Stream uniform 44100Hz mono 16-bit PCM WAV data and silence gaps directly into
    a single output WAV with O(1) memory and zero subprocess/FD fan-out.
    """
    zero_block = b"\x00\x00" * 4096
    with wave.open(str(output_path), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sample_rate)
        for kind, val in ops:
            if cancellation_token is not None:
                cancellation_token.raise_if_cancelled()
            if kind == "sil" and isinstance(val, (int, float)):
                duration_ms = float(val)
                remaining = max(1, int(round((duration_ms / 1000.0) * sample_rate)))
                while remaining > 0:
                    take = min(remaining, 4096)
                    out_wf.writeframes(zero_block[: take * 2])
                    remaining -= take
            elif kind == "bytes" and isinstance(val, (bytes, bytearray)):
                with wave.open(io.BytesIO(val), "rb") as in_wf:
                    while True:
                        chunk = in_wf.readframes(16384)
                        if not chunk:
                            break
                        out_wf.writeframes(chunk)
            elif isinstance(val, Path):
                with wave.open(str(val), "rb") as in_wf:
                    while True:
                        chunk = in_wf.readframes(16384)
                        if not chunk:
                            break
                        out_wf.writeframes(chunk)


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
            # Use a temporary directory for normalized PCM WAV pieces + concat_list.txt.
            # This keeps FFmpeg CLI length and open file descriptors O(1) for N=2,000+ segments.
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_dir_path = Path(temp_dir)
                concat_ops: list[tuple[str, Path | bytes | float]] = []
                used_ffmpeg_seg = False

                cursor_ms: float = 0.0
                piece_idx = 0

                def _next_piece(prefix: str) -> Path:
                    nonlocal piece_idx
                    p = temp_dir_path / f"{prefix}_{piece_idx:05d}.wav"
                    piece_idx += 1
                    return p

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
                        concat_ops.append(("sil", gap_ms))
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

                    # Prefer O(1) in-memory WAV-header duration read (0 ffprobe spawns for PCM WAVs)
                    suffix = _detect_audio_suffix(segment.audio_bytes)
                    seg_file = temp_dir_path / f"seg_{i}{suffix}"
                    wav_info = (
                        _read_pcm_wav_header_bytes(segment.audio_bytes)
                        if suffix == ".wav"
                        else None
                    )
                    if wav_info is not None:
                        duration_sec, is_uniform_pcm = wav_info
                    else:
                        is_uniform_pcm = False
                        seg_file.write_bytes(segment.audio_bytes)
                        duration_sec = await self._get_duration(
                            seg_file, cancellation_token=cancellation_token
                        )
                    actual_ms = duration_sec * 1000.0
                    expected_ms = max(0.0, segment.end_ms - segment.start_ms)

                    af_filters: list[str] = []
                    overflow_ms = 0.0
                    placed_ms = 0.0
                    trail_ms = 0.0

                    if not preserve_timing:
                        placed_ms = actual_ms if actual_ms > 0 else expected_ms
                        cursor_ms += placed_ms
                    elif expected_ms > 0 and actual_ms > expected_ms + 1.0:
                        ratio = actual_ms / expected_ms
                        if ratio <= 1.5:
                            af_filters.append(f"atempo={ratio:.6f}")
                            placed_ms = expected_ms
                            log.debug("segment_sped_up", index=i, factor=round(ratio, 3))
                        elif ratio <= 1.75:
                            stage = math.sqrt(ratio)
                            af_filters.append(f"atempo={stage:.6f},atempo={stage:.6f}")
                            placed_ms = expected_ms
                            log.debug("segment_sped_up_two_stage", index=i, factor=round(ratio, 3))
                        else:
                            stage = math.sqrt(1.75)
                            af_filters.append(f"atempo={stage:.6f},atempo={stage:.6f}")
                            placed_ms = actual_ms / 1.75
                            overflow_ms = placed_ms - expected_ms
                            log.warning(
                                "segment_atempo_overflow",
                                index=segment.index,
                                ratio=round(ratio, 3),
                                overflow_ms=round(overflow_ms, 1),
                            )
                        cursor_ms += placed_ms
                    elif expected_ms > 0 and actual_ms > 0 and actual_ms < expected_ms - 1.0:
                        trail_ms = expected_ms - actual_ms
                        placed_ms = expected_ms
                        cursor_ms += expected_ms
                    else:
                        placed_ms = actual_ms if actual_ms > 0 else expected_ms
                        cursor_ms += placed_ms

                    # Fast-path: stream uniform 44.1kHz mono 16-bit PCM WAV directly (zero temp file I/O)
                    if not af_filters and is_uniform_pcm:
                        concat_ops.append(("bytes", segment.audio_bytes))
                    else:
                        used_ffmpeg_seg = True
                        if not seg_file.exists():
                            seg_file.write_bytes(segment.audio_bytes)
                        norm_path = _next_piece("norm")
                        seg_cmd = [
                            ffmpeg_path,
                            "-nostdin",
                            "-y",
                            "-v",
                            "error",
                            "-protocol_whitelist",
                            "file,pipe",
                            "-i",
                            str(seg_file),
                        ]
                        if af_filters:
                            seg_cmd.extend(["-af", ",".join(af_filters)])
                        seg_cmd.extend(
                            [
                                "-ac",
                                "1",
                                "-ar",
                                "44100",
                                "-c:a",
                                "pcm_s16le",
                                "-f",
                                "wav",
                                str(norm_path),
                            ]
                        )
                        rc_seg, _out_seg, err_seg = await run_subprocess_cancellable(
                            seg_cmd,
                            timeout=compute_ffmpeg_timeout(actual_ms, minimum=120.0),
                            cancellation_token=cancellation_token,
                        )
                        if rc_seg != 0:
                            err_txt = err_seg.decode(errors="replace") if err_seg else "Unknown"
                            raise AudioProcessingError(
                                f"FFmpeg segment normalization failed (seg {segment.index}): {err_txt[:400]}"
                            )
                        concat_ops.append(("wav", norm_path))

                    if trail_ms > 0.5:
                        concat_ops.append(("sil", trail_ms))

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

                # Add final padding to match total duration when preserve_timing is enabled
                if preserve_timing and concat_ops and total_duration_ms > cursor_ms + 0.5:
                    pad_ms = total_duration_ms - cursor_ms
                    concat_ops.append(("sil", pad_ms))

                if not concat_ops:
                    fallback_ms = max(total_duration_ms, 100.0)
                    concat_ops.append(("sil", fallback_ms))

                if not used_ffmpeg_seg:
                    # Fast streaming pure-Python PCM concat (O(1) RAM, zero subprocess/FD fan-out)
                    await asyncio.to_thread(
                        _concat_pcm_wavs_streaming,
                        concat_ops,
                        tmp_output_path,
                        44100,
                        cancellation_token,
                    )
                    if not tmp_output_path.exists():
                        raise AudioProcessingError("Streaming PCM stitch produced missing output")
                    await asyncio.to_thread(os.replace, tmp_output_path, output_path)
                    log.info(
                        "stitching_completed",
                        output_path=str(output_path),
                        output_size_bytes=output_path.stat().st_size,
                        entries=len(concat_ops),
                        mode="streaming_pcm",
                    )
                    return output_path

                concat_entries: list[Path] = []
                for kind, val in concat_ops:
                    if kind == "sil" and isinstance(val, (int, float)):
                        sil_path = _next_piece("sil")
                        await asyncio.to_thread(_write_silence_wav, sil_path, float(val))
                        concat_entries.append(sil_path)
                    elif kind == "bytes" and isinstance(val, (bytes, bytearray)):
                        raw_path = _next_piece("raw")
                        await asyncio.to_thread(raw_path.write_bytes, bytes(val))
                        concat_entries.append(raw_path)
                    elif isinstance(val, Path):
                        concat_entries.append(val)

                concat_list_path = temp_dir_path / "concat_list.txt"
                concat_lines = [f"file '{_escape_concat_path(p)}'" for p in concat_entries]
                await asyncio.to_thread(
                    concat_list_path.write_text,
                    "\n".join(concat_lines) + "\n",
                    "utf-8",
                )

                # Single O(1) CLI-length concat command with 1 demuxer list FD
                cmd = [
                    ffmpeg_path,
                    "-nostdin",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-i",
                    str(concat_list_path),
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

                log.debug(
                    "ffmpeg_stitching_concat_cmd",
                    argv_len=sum(len(a) for a in cmd),
                    entries=len(concat_entries),
                )

                timeout_s = compute_ffmpeg_timeout(max(total_duration_ms, cursor_ms))
                rc, _stdout, stderr = await run_subprocess_cancellable(
                    cmd,
                    timeout=timeout_s,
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
                    entries=len(concat_entries),
                    mode="ffmpeg_concat",
                )

                return output_path

        except (AudioProcessingError, JobCancelledError):
            tmp_output_path.unlink(missing_ok=True)
            raise
        except Exception as e:
            tmp_output_path.unlink(missing_ok=True)
            raise AudioProcessingError(f"Audio stitching failed ({type(e).__name__}): {e}")

    @staticmethod
    def _try_fast_copy_pcm_wav(src: Path, dst: Path) -> bool:
        """Fast-copy a mono 44100Hz 16-bit PCM WAV without spawning ffmpeg."""
        try:
            with wave.open(str(src), "rb") as wf:
                if (
                    wf.getnchannels() == 1
                    and wf.getsampwidth() == 2
                    and wf.getframerate() == 44100
                    and wf.getcomptype() == "NONE"
                ):
                    shutil.copyfile(src, dst)
                    return True
        except Exception:
            return False
        return False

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

        audio_dur_s = await asyncio.to_thread(_read_wav_duration_sec, dubbed_audio_path)
        merge_timeout = compute_ffmpeg_timeout((audio_dur_s or 0.0) * 1000.0)
        try:
            rc, _stdout, stderr = await run_subprocess_cancellable(
                cmd,
                timeout=merge_timeout,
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
