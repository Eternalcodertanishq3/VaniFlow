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


def wrap_subtitle_text(text: str, max_chars: int = 42, max_lines: int = 2) -> str:
    """
    Wrap subtitle text on whitespace word boundaries to avoid splitting Indic
    grapheme clusters/ligatures mid-character. Caps lines at `max_lines` and
    respects `max_chars` per line wherever possible.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    words = cleaned.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)

    if len(lines) <= max_lines:
        return "\n".join(lines)

    # Collapse overflow lines into the final permitted line so text is never silently dropped
    kept = lines[: max_lines - 1]
    remainder = " ".join(lines[max_lines - 1 :])
    kept.append(remainder)
    return "\n".join(kept)


def _split_long_cue_into_subcues(
    start_ms: float,
    end_ms: float,
    text: str,
    max_chars: int = 42,
    max_lines: int = 2,
) -> list[tuple[float, float, str]]:
    """Split an overly long cue into timed word-wrapped sub-cues strictly honoring max_chars/max_lines."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return [(start_ms, end_ms, "")]

    words = cleaned.split(" ")
    wrapped_lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                wrapped_lines.append(current)
            current = word
    if current:
        wrapped_lines.append(current)

    chunks: list[str] = [
        "\n".join(wrapped_lines[i : i + max_lines])
        for i in range(0, len(wrapped_lines), max_lines)
    ]

    if len(chunks) == 1:
        return [(start_ms, end_ms, chunks[0])]

    total_chars = max(1, sum(len(c.replace("\n", " ")) for c in chunks))
    duration = max(100.0 * len(chunks), end_ms - start_ms)
    cursor = start_ms
    subcues: list[tuple[float, float, str]] = []
    for idx, chunk in enumerate(chunks):
        if idx == len(chunks) - 1:
            cue_end = max(cursor + 100.0, start_ms + duration)
        else:
            share = duration * (len(chunk.replace("\n", " ")) / total_chars)
            cue_end = cursor + max(100.0, share)
        subcues.append((cursor, cue_end, chunk))
        cursor = cue_end
    return subcues


def _build_aligned_cues(
    segments: list[AudioSegment],
    *,
    use_translated: bool = True,
    max_chars: int = 42,
    max_lines: int = 2,
    segment_timings: list[dict[str, float]] | None = None,
) -> list[tuple[float, float, str]]:
    """
    Build monotonic, non-overlapping, broadcast-wrapped subtitle cues optionally
    aligned to AudioStitcher.last_segment_timings cursor positions.
    """
    timing_by_index: dict[int, dict[str, float]] = {}
    if segment_timings:
        for entry in segment_timings:
            timing_by_index[int(round(entry.get("index", -1)))] = entry

    cues: list[tuple[float, float, str]] = []
    prev_end_ms = 0.0
    for seg in segments:
        text = (seg.translated_text if use_translated else seg.original_text) or ""
        t_info = timing_by_index.get(seg.index)
        if t_info is not None:
            end_ms = float(t_info.get("cursor_ms", seg.end_ms))
            placed_ms = float(t_info.get("placed_ms", max(0.0, seg.end_ms - seg.start_ms)))
            start_ms = max(0.0, end_ms - placed_ms)
        else:
            start_ms = max(0.0, float(seg.start_ms))
            end_ms = max(start_ms, float(seg.end_ms))

        # Enforce monotonic non-overlapping cue timing
        if start_ms < prev_end_ms:
            start_ms = prev_end_ms
        if end_ms <= start_ms:
            end_ms = start_ms + 100.0

        for c_start, c_end, c_text in _split_long_cue_into_subcues(
            start_ms, end_ms, text, max_chars=max_chars, max_lines=max_lines
        ):
            if c_start < prev_end_ms:
                c_start = prev_end_ms
            if c_end <= c_start:
                c_end = c_start + 100.0
            cues.append((c_start, c_end, c_text))
            prev_end_ms = c_end
    return cues


class SubtitleGenerator:
    """Generates SRT and WebVTT subtitle files, and burns subtitles into video."""

    def __init__(
        self,
        enabled: bool = True,
        output_dir: str = "outputs",
        max_chars_per_line: int = 42,
        max_lines: int = 2,
    ):
        self.enabled = enabled
        self.output_dir = Path(output_dir)
        self.max_chars_per_line = max_chars_per_line
        self.max_lines = max_lines

    def generate_srt(
        self,
        segments: list[AudioSegment],
        job_id: str,
        use_translated: bool = True,
        segment_timings: list[dict[str, float]] | None = None,
    ) -> Path | None:
        if not self.enabled:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        srt_path = self.output_dir / f"{job_id}.srt"

        cues = _build_aligned_cues(
            segments,
            use_translated=use_translated,
            max_chars=self.max_chars_per_line,
            max_lines=self.max_lines,
            segment_timings=segment_timings,
        )
        lines: list[str] = []
        for i, (start_ms, end_ms, text) in enumerate(cues, start=1):
            lines.append(f"{i}")
            lines.append(f"{_format_srt_timestamp(start_ms)} --> {_format_srt_timestamp(end_ms)}")
            lines.append(text)
            lines.append("")

        write_text_atomic(srt_path, "\n".join(lines), encoding="utf-8")
        log.info("srt_generated", path=str(srt_path), segments=len(segments), cues=len(cues))
        return srt_path

    def generate_vtt(
        self,
        segments: list[AudioSegment],
        job_id: str,
        use_translated: bool = True,
        segment_timings: list[dict[str, float]] | None = None,
    ) -> Path | None:
        if not self.enabled:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        vtt_path = self.output_dir / f"{job_id}.vtt"

        cues = _build_aligned_cues(
            segments,
            use_translated=use_translated,
            max_chars=self.max_chars_per_line,
            max_lines=self.max_lines,
            segment_timings=segment_timings,
        )
        lines: list[str] = ["WEBVTT", ""]
        for start_ms, end_ms, text in cues:
            lines.append(f"{_format_vtt_timestamp(start_ms)} --> {_format_vtt_timestamp(end_ms)}")
            lines.append(text)
            lines.append("")

        write_text_atomic(vtt_path, "\n".join(lines), encoding="utf-8")
        log.info("vtt_generated", path=str(vtt_path), segments=len(segments), cues=len(cues))
        return vtt_path

    async def generate_srt_async(
        self,
        segments: list[AudioSegment],
        job_id: str,
        use_translated: bool = True,
        segment_timings: list[dict[str, float]] | None = None,
    ) -> Path | None:
        """Asynchronously generate SRT subtitle file without blocking the event loop."""
        return await asyncio.to_thread(
            self.generate_srt, segments, job_id, use_translated, segment_timings
        )

    async def generate_vtt_async(
        self,
        segments: list[AudioSegment],
        job_id: str,
        use_translated: bool = True,
        segment_timings: list[dict[str, float]] | None = None,
    ) -> Path | None:
        """Asynchronously generate WebVTT subtitle file without blocking the event loop."""
        return await asyncio.to_thread(
            self.generate_vtt, segments, job_id, use_translated, segment_timings
        )

    async def burn_subtitles(
        self,
        video_path: Path,
        srt_path: Path,
        output_path: Path,
        *,
        duration_ms: float | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        import shutil

        from vaaniflow.audio.stitcher import compute_ffmpeg_timeout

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

        effective_duration_ms = float(duration_ms) if duration_ms is not None else 0.0
        if effective_duration_ms <= 0.0:
            ffprobe_path = shutil.which("ffprobe")
            if ffprobe_path and "ffprobe" in Path(ffprobe_path).name.lower():
                probe_cmd = [
                    ffprobe_path,
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(video_resolved),
                ]
                probe_rc, probe_out, _probe_err = await run_subprocess_cancellable(
                    probe_cmd,
                    timeout=30.0,
                    cancellation_token=cancellation_token,
                )
                if probe_rc == 0 and probe_out:
                    try:
                        parsed_s = float(probe_out.decode(errors="replace").strip())
                        if parsed_s > 0.0:
                            effective_duration_ms = parsed_s * 1000.0
                    except ValueError:
                        pass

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

        burn_timeout = compute_ffmpeg_timeout(effective_duration_ms, minimum=300.0)
        try:
            rc, _stdout, stderr = await run_subprocess_cancellable(
                cmd,
                cwd=str(srt_resolved.parent),
                timeout=burn_timeout,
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
