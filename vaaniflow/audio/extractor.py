"""
Extract audio track from video/audio files.
Supports ffmpeg (preferred) and pydub (fallback) for format conversion.
WAV files are passed through with minimal processing when ffmpeg is unavailable.
"""

import asyncio
import shutil
import tempfile
import wave
from pathlib import Path

import structlog

from vaaniflow.audio.stitcher import compute_ffmpeg_timeout
from vaaniflow.cancellation import CancellationToken, JobCancelledError
from vaaniflow.exceptions import AudioProcessingError
from vaaniflow.utils.subprocess_utils import run_subprocess_cancellable

log = structlog.get_logger(__name__)

# Target format for downstream processing (Whisper expects 16kHz mono)
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1

# Demuxers blocked during ffprobe preflight (playlist / network / image-sequence SSRF vectors)
BLOCKED_DEMUXERS = frozenset(
    {
        "hls",
        "applehttp",
        "concat",
        "subfile",
        "tty",
        "http",
        "https",
        "rtp",
        "rtsp",
        "sdp",
        "image2",
        "image2pipe",
    }
)


def _resolve_ffmpeg() -> str | None:
    """Resolve ffmpeg to its full path. Returns None if not found."""
    return shutil.which("ffmpeg")


def _resolve_ffprobe() -> str | None:
    """Resolve ffprobe to its full path. Returns None if not found."""
    return shutil.which("ffprobe")


def _allocate_temp_wav(output_dir: Path | None = None) -> Path:
    """Allocate a closed temporary WAV path to avoid Windows file-lock conflicts."""
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        dir=str(output_dir) if output_dir else None,
        delete=False,
    ) as tmp:
        return Path(tmp.name)


class AudioExtractor:
    """
    Extract audio from video/audio files.
    Uses ffmpeg when available; falls back to pydub for audio-only files.
    Outputs normalized WAV for downstream processing.
    """

    @property
    def _has_ffmpeg(self) -> bool:
        """Check ffmpeg availability dynamically (not cached at init)."""
        return _resolve_ffmpeg() is not None

    async def extract(
        self,
        input_path: Path,
        output_dir: Path | None = None,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        """
        Extract audio from a video/audio file.

        Strategy:
        1. If ffmpeg is available → use it (handles all formats)
        2. If input is .wav → copy/resample with pure Python
        3. Otherwise → try pydub (needs ffmpeg for non-wav, but handles more gracefully)

        Args:
            input_path: Path to input video/audio file.
            output_dir: Optional directory for extracted WAV output.
            cancellation_token: Optional cooperative cancellation token.

        Returns:
            Path to extracted WAV audio file (16kHz mono).

        Raises:
            AudioProcessingError on failure.
            JobCancelledError if cancelled.
        """
        if cancellation_token is not None:
            cancellation_token.raise_if_cancelled()

        if not input_path.exists():
            raise AudioProcessingError(f"Input file not found: {input_path}")

        suffix = input_path.suffix.lower()

        log.info(
            "audio_extraction_started",
            input=str(input_path),
            format=suffix,
            ffmpeg_available=self._has_ffmpeg,
        )

        # Strategy 1: Use ffmpeg if available (handles everything)
        if self._has_ffmpeg:
            return await self._extract_with_ffmpeg(
                input_path, output_dir=output_dir, cancellation_token=cancellation_token
            )

        # Strategy 2: WAV files — use pure Python wave module
        if suffix == ".wav":
            return await self._passthrough_wav(input_path, output_dir=output_dir)

        # Strategy 3: Non-WAV audio files — try pydub
        if suffix in {".mp3", ".ogg", ".flac", ".m4a", ".aac", ".webm"}:
            return await self._extract_with_pydub(input_path, output_dir=output_dir)

        # Strategy 4: Video files absolutely need ffmpeg
        if suffix in {".mp4", ".mkv", ".avi", ".mov"}:
            raise AudioProcessingError(
                f"Video files ({suffix}) require ffmpeg for audio extraction. "
                f"Install ffmpeg: winget install ffmpeg  OR  "
                f"choco install ffmpeg  OR  download from https://ffmpeg.org/download.html "
                f"and add to PATH."
            )

        raise AudioProcessingError(
            f"Unsupported format '{suffix}' and ffmpeg is not installed. "
            f"Install ffmpeg for full format support."
        )

    async def _extract_with_ffmpeg(
        self,
        input_path: Path,
        output_dir: Path | None = None,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> Path:
        """Extract audio using cancellable async ffmpeg subprocess (preferred method)."""
        output_path = _allocate_temp_wav(output_dir)

        try:
            ffmpeg_path = _resolve_ffmpeg()
            if not ffmpeg_path:
                raise AudioProcessingError("ffmpeg not found in PATH")

            ffprobe_path = _resolve_ffprobe()
            probed_duration_ms = 0.0
            if ffprobe_path:
                probe_cmd = [
                    ffprobe_path,
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-show_entries",
                    "format=format_name,duration",
                    "-of",
                    "default=noprint_wrappers=1",
                    str(input_path),
                ]
                probe_rc, probe_stdout, probe_stderr = await run_subprocess_cancellable(
                    probe_cmd,
                    timeout=30.0,
                    cancellation_token=cancellation_token,
                )
                if probe_rc != 0:
                    probe_err = (
                        probe_stderr.decode(errors="replace")
                        if probe_stderr
                        else "ffprobe preflight failed"
                    )
                    raise AudioProcessingError(
                        f"ffprobe preflight rejected input (code {probe_rc}): {probe_err[:500]}"
                    )
                raw_probe = probe_stdout.decode(errors="replace").strip()
                format_name = ""
                for line in raw_probe.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if "=" in stripped:
                        key, val = stripped.split("=", 1)
                        k_low = key.strip().lower()
                        if k_low == "format_name":
                            format_name = val.strip().lower()
                        elif k_low == "duration":
                            try:
                                parsed_s = float(val.strip())
                                if parsed_s > 0.0:
                                    probed_duration_ms = parsed_s * 1000.0
                            except ValueError:
                                pass
                    elif not format_name:
                        format_name = stripped.lower()
                demuxers = {tok.strip() for tok in format_name.split(",") if tok.strip()}
                if not demuxers or (demuxers & BLOCKED_DEMUXERS):
                    raise AudioProcessingError(
                        f"Blocked or unsupported media demuxer: '{format_name}'"
                    )

            cmd = [
                ffmpeg_path,  # use full resolved path (Windows compat)
                "-nostdin",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(input_path),
                "-vn",  # no video
                "-acodec",
                "pcm_s16le",  # 16-bit PCM
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-y",  # overwrite
                str(output_path),
            ]

            rc, _stdout, stderr = await run_subprocess_cancellable(
                cmd,
                timeout=compute_ffmpeg_timeout(probed_duration_ms, minimum=120.0),
                cancellation_token=cancellation_token,
            )

            if rc != 0:
                error_msg = stderr.decode(errors="replace") if stderr else "Unknown ffmpeg error"
                raise AudioProcessingError(
                    f"ffmpeg extraction failed (code {rc}): {error_msg[:500]}"
                )

            if not output_path.exists() or output_path.stat().st_size == 0:
                raise AudioProcessingError("ffmpeg produced empty output file")

            log.info(
                "audio_extraction_completed",
                method="ffmpeg",
                output=str(output_path),
                size_bytes=output_path.stat().st_size,
            )
            return output_path

        except (AudioProcessingError, JobCancelledError):
            output_path.unlink(missing_ok=True)
            raise
        except FileNotFoundError as e:
            output_path.unlink(missing_ok=True)
            raise AudioProcessingError("ffmpeg not found. Install: winget install ffmpeg") from e
        except Exception as e:
            output_path.unlink(missing_ok=True)
            raise AudioProcessingError(f"Audio extraction failed ({type(e).__name__}): {e}") from e

    async def _extract_with_pydub(
        self, input_path: Path, output_dir: Path | None = None
    ) -> Path:
        """
        Extract audio using pydub (requires ffmpeg for MP3/OGG decoding).
        This provides better error messages than raw subprocess.
        """

        def _convert() -> Path:
            try:
                from pydub import AudioSegment as PydubSegment
            except ImportError as e:
                raise AudioProcessingError("pydub is not installed. Run: pip install pydub") from e

            output_path: Path | None = None
            try:
                audio = PydubSegment.from_file(str(input_path))

                # Convert to 16kHz mono 16-bit
                audio = audio.set_frame_rate(TARGET_SAMPLE_RATE)
                audio = audio.set_channels(TARGET_CHANNELS)
                audio = audio.set_sample_width(2)  # 16-bit

                output_path = _allocate_temp_wav(output_dir)
                audio.export(str(output_path), format="wav")

                if not output_path.exists() or output_path.stat().st_size == 0:
                    raise AudioProcessingError("pydub produced empty output")

                return output_path

            except AudioProcessingError:
                if output_path is not None:
                    output_path.unlink(missing_ok=True)
                raise
            except Exception as e:
                if output_path is not None:
                    output_path.unlink(missing_ok=True)
                error_str = str(e).lower()
                if "ffmpeg" in error_str or "ffprobe" in error_str or "errno" in error_str:
                    raise AudioProcessingError(
                        f"Cannot decode '{input_path.suffix}' without ffmpeg. "
                        f"Install ffmpeg: winget install ffmpeg  OR  "
                        f"choco install ffmpeg  OR  download from "
                        f"https://ffmpeg.org/download.html and add to PATH."
                    ) from e
                raise AudioProcessingError(f"pydub conversion failed: {e}") from e

        output_path = await asyncio.to_thread(_convert)
        log.info(
            "audio_extraction_completed",
            method="pydub",
            output=str(output_path),
            size_bytes=output_path.stat().st_size,
        )
        return output_path

    async def _passthrough_wav(
        self, input_path: Path, output_dir: Path | None = None
    ) -> Path:
        """
        Handle WAV files without ffmpeg.
        Checks if already 16kHz mono — if so, just copies.
        Otherwise resamples with pure Python (basic quality).
        """

        def _process_wav() -> Path:
            output_path: Path | None = None
            try:
                with wave.open(str(input_path), "rb") as wav_in:
                    framerate = wav_in.getframerate()
                    channels = wav_in.getnchannels()
                    sampwidth = wav_in.getsampwidth()
                    frames = wav_in.readframes(wav_in.getnframes())

                # If already correct format, just copy
                if framerate == TARGET_SAMPLE_RATE and channels == TARGET_CHANNELS:
                    output_path = _allocate_temp_wav(output_dir)
                    shutil.copy2(str(input_path), str(output_path))
                    if not output_path.exists() or output_path.stat().st_size == 0:
                        raise AudioProcessingError("WAV passthrough produced empty output")
                    return output_path

                # Basic resampling: convert to target format
                # For production quality, ffmpeg is strongly recommended
                import struct

                # Convert to mono if stereo
                if channels == 2 and sampwidth == 2:
                    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
                    mono_samples = [
                        (samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)
                    ]
                    frames = struct.pack(f"<{len(mono_samples)}h", *mono_samples)
                    channels = 1

                # Simple sample rate conversion (nearest-neighbor)
                if framerate != TARGET_SAMPLE_RATE and sampwidth == 2:
                    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
                    ratio = TARGET_SAMPLE_RATE / framerate
                    new_length = int(len(samples) * ratio)
                    resampled = [
                        samples[min(int(i / ratio), len(samples) - 1)] for i in range(new_length)
                    ]
                    frames = struct.pack(f"<{len(resampled)}h", *resampled)
                    framerate = TARGET_SAMPLE_RATE

                output_path = _allocate_temp_wav(output_dir)
                with wave.open(str(output_path), "wb") as wav_out:
                    wav_out.setnchannels(TARGET_CHANNELS)
                    wav_out.setsampwidth(2)  # 16-bit
                    wav_out.setframerate(TARGET_SAMPLE_RATE)
                    wav_out.writeframes(frames)

                if not output_path.exists() or output_path.stat().st_size == 0:
                    raise AudioProcessingError("WAV passthrough produced empty output")
                return output_path

            except Exception as e:
                if output_path is not None:
                    output_path.unlink(missing_ok=True)
                if isinstance(e, AudioProcessingError):
                    raise
                raise AudioProcessingError(f"WAV processing failed: {e}") from e

        output_path = await asyncio.to_thread(_process_wav)
        log.info(
            "audio_extraction_completed",
            method="wave_passthrough",
            output=str(output_path),
            size_bytes=output_path.stat().st_size,
        )
        return output_path

    async def get_duration_ms(self, audio_path: Path) -> float:
        """Get duration of an audio file in milliseconds."""
        suffix = audio_path.suffix.lower()

        # For WAV files, use pure Python — no ffprobe needed
        if suffix == ".wav":
            return await self._get_wav_duration_ms(audio_path)

        # For other formats, try ffprobe
        if _resolve_ffprobe():
            return await self._get_duration_ffprobe(audio_path)

        # Last resort: try pydub
        return await self._get_duration_pydub(audio_path)

    async def _get_wav_duration_ms(self, audio_path: Path) -> float:
        """Get WAV duration using pure Python wave module."""

        def _read_duration():
            try:
                with wave.open(str(audio_path), "rb") as wav:
                    frames = wav.getnframes()
                    rate = wav.getframerate()
                    return (frames / rate) * 1000
            except Exception as e:
                raise AudioProcessingError(f"Failed to get WAV duration: {e}")

        return await asyncio.to_thread(_read_duration)

    async def _get_duration_ffprobe(
        self,
        audio_path: Path,
        *,
        cancellation_token: CancellationToken | None = None,
    ) -> float:
        """Get duration using cancellable async ffprobe."""
        ffprobe_path = _resolve_ffprobe()
        if not ffprobe_path:
            raise AudioProcessingError("ffprobe not found in PATH")
        cmd = [
            ffprobe_path,  # use full resolved path (Windows compat)
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]

        try:
            rc, stdout, _stderr = await run_subprocess_cancellable(
                cmd,
                timeout=30.0,
                cancellation_token=cancellation_token,
            )
            if rc != 0:
                raise AudioProcessingError("ffprobe failed")
            duration_s = float(stdout.decode().strip())
            return duration_s * 1000
        except JobCancelledError:
            raise
        except (ValueError, AudioProcessingError) as e:
            raise AudioProcessingError(f"Failed to get audio duration: {e}")

    async def _get_duration_pydub(self, audio_path: Path) -> float:
        """Get duration using pydub as fallback."""

        def _read():
            try:
                from pydub import AudioSegment as PydubSegment

                audio = PydubSegment.from_file(str(audio_path))
                return len(audio)  # pydub returns duration in ms
            except Exception as e:
                raise AudioProcessingError(f"Failed to get duration: {e}")

        return await asyncio.to_thread(_read)
