"""
SubtitleGenerator — generate SRT/VTT subtitle files from dubbed segments,
and optionally burn them into the output video via ffmpeg.
"""

import asyncio
import os
from pathlib import Path

import structlog

from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.exceptions import AudioProcessingError
from vaaniflow.models import AudioSegment
from vaaniflow.storage.artifact_store import make_atomic_temp_path, write_text_atomic
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

log = structlog.get_logger(__name__)


def _format_srt_timestamp(ms: float) -> str:
    total_seconds = int(ms / 1000)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    millis = int(ms % 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _format_vtt_timestamp(ms: float) -> str:
    total_seconds = int(ms / 1000)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    millis = int(ms % 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def escape_ffmpeg_filter_path(path: Path | str) -> str:
    """
    Escape a filesystem path for FFmpeg's libavfilter filtergraph syntax.
    Normalizes backslashes to forward slashes first, then applies FFmpeg's
    multi-level filtergraph escaping for :, ', ,, [, ], ;, =, and spaces so
    that unquoted `subtitles=<escaped>` handles Windows drive colons and
    special characters safely.
    """
    normalized = str(path).replace("\\", "/")
    # Level 1 + 2 filtergraph escaping for ':' and '\'' (av_get_token + av_opt)
    normalized = normalized.replace(":", "\\\\:")
    normalized = normalized.replace("'", "\\\\\\'")
    for ch in (",", "[", "]", ";", "=", " "):
        normalized = normalized.replace(ch, f"\\{ch}")
    return normalized


class SubtitleGenerator:
    """Generates SRT and WebVTT subtitle files, and burns subtitles into video."""

    def __init__(self, enabled: bool = True, output_dir: str = "outputs"):
        self.enabled = enabled
        self.output_dir = Path(output_dir)

    def generate_srt(
        self, segments: list[AudioSegment], job_id: str, use_translated: bool = True
    ) -> Path | None:
        if not self.enabled:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        srt_path = self.output_dir / f"{job_id}.srt"

        lines = []
        for i, seg in enumerate(segments, start=1):
            text = (seg.translated_text if use_translated else seg.original_text) or ""
            lines.append(f"{i}")
            lines.append(
                f"{_format_srt_timestamp(seg.start_ms)} --> {_format_srt_timestamp(seg.end_ms)}"
            )
            lines.append(text)
            lines.append("")

        write_text_atomic(srt_path, "\n".join(lines), encoding="utf-8")
        log.info("srt_generated", path=str(srt_path), segments=len(segments))
        return srt_path

    def generate_vtt(
        self, segments: list[AudioSegment], job_id: str, use_translated: bool = True
    ) -> Path | None:
        if not self.enabled:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        vtt_path = self.output_dir / f"{job_id}.vtt"

        lines = ["WEBVTT", ""]
        for seg in segments:
            text = (seg.translated_text if use_translated else seg.original_text) or ""
            lines.append(
                f"{_format_vtt_timestamp(seg.start_ms)} --> {_format_vtt_timestamp(seg.end_ms)}"
            )
            lines.append(text)
            lines.append("")

        write_text_atomic(vtt_path, "\n".join(lines), encoding="utf-8")
        log.info("vtt_generated", path=str(vtt_path), segments=len(segments))
        return vtt_path

    async def generate_srt_async(
        self, segments: list[AudioSegment], job_id: str, use_translated: bool = True
    ) -> Path | None:
        """Asynchronously generate SRT subtitle file without blocking the event loop."""
        return await asyncio.to_thread(self.generate_srt, segments, job_id, use_translated)

    async def generate_vtt_async(
        self, segments: list[AudioSegment], job_id: str, use_translated: bool = True
    ) -> Path | None:
        """Asynchronously generate WebVTT subtitle file without blocking the event loop."""
        return await asyncio.to_thread(self.generate_vtt, segments, job_id, use_translated)

    async def burn_subtitles(
        self,
        video_path: Path,
        srt_path: Path,
        output_path: Path,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        import shutil

        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()

        if not video_path.exists():
            raise AudioProcessingError(f"Video file not found: {video_path}")
        if not srt_path.exists():
            raise AudioProcessingError(f"Subtitle file not found: {srt_path}")

        ffmpeg_path = shutil.which("ffmpeg")
        if not ffmpeg_path:
            raise AudioProcessingError("ffmpeg not found in PATH")

        video_resolved = video_path.resolve()
        srt_resolved = srt_path.resolve()
        output_resolved = output_path.resolve()
        output_resolved.parent.mkdir(parents=True, exist_ok=True)
        tmp_output = make_atomic_temp_path(output_resolved)
        ext = output_resolved.suffix.lower() or ".mp4"
        mux_fmt_map = {
            ".mp4": "mp4",
            ".mov": "mov",
            ".mkv": "matroska",
            ".webm": "webm",
            ".avi": "avi",
        }

        srt_escaped = escape_ffmpeg_filter_path(srt_resolved.name)
        cmd = [
            ffmpeg_path,
            "-nostdin",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(video_resolved),
            "-vf",
            f"subtitles={srt_escaped}",
            "-c:a",
            "copy",
        ]
        if ext in mux_fmt_map:
            cmd.extend(["-f", mux_fmt_map[ext]])
        cmd.append(str(tmp_output))

        try:
            rc, _stdout, stderr = await run_subprocess_cancellable(
                cmd,
                cwd=str(srt_resolved.parent),
                timeout=120.0,
                cancellation_token=cancellation_token,
            )
            if rc != 0:
                err = stderr.decode(errors="replace") if stderr else "Unknown error"
                raise AudioProcessingError(f"Subtitle burn-in failed: {err[:500]}")
            await asyncio.to_thread(os.replace, tmp_output, output_resolved)
        except (AudioProcessingError, JobCancelledError):
            tmp_output.unlink(missing_ok=True)
            raise
        except Exception:
            tmp_output.unlink(missing_ok=True)
            raise

        log.info("subtitles_burned", output=str(output_path))
        return output_path
