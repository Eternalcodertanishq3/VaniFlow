"""
Quality Control Pipeline.
Validates each TTS segment before audio stitching.

What it checks per segment:
  1. Silence ratio — is the audio mostly empty?
  2. Length ratio — is TTS wildly longer/shorter than original?
  3. Minimum size — did the TTS provider return garbage?
  4. Audio integrity — can WAV/FFmpeg decode the bytes?
"""

import asyncio
import io
import math
import shutil
import subprocess
import wave

import numpy as np
import structlog

from vaaniflow.exceptions import AudioProcessingError
from vaaniflow.models import AudioSegment
from vaaniflow.qc.models import PipelineQCResult, QCConfig, QCStatus, SegmentQCResult

log = structlog.get_logger(__name__)


class QualityController:
    """
    Validates synthesized audio segments before stitching.
    Runs in parallel across all segments for speed.
    """

    def __init__(self, config: QCConfig | None = None):
        self.config = config or QCConfig()

    async def validate_pipeline_output(
        self,
        segments: list[AudioSegment],
    ) -> PipelineQCResult:
        """
        Validate all segments concurrently.
        Returns a PipelineQCResult with per-segment status.
        """
        tasks = [self._validate_segment(seg) for seg in segments]
        results: list[SegmentQCResult] = await asyncio.gather(*tasks)

        pass_count = sum(1 for r in results if r.status == QCStatus.PASS)
        warn_count = sum(1 for r in results if r.status == QCStatus.WARN)
        fail_count = sum(1 for r in results if r.status == QCStatus.FAIL)
        retry_segments = [r.segment_index for r in results if r.should_retry]

        if fail_count > 0:
            overall = QCStatus.FAIL
        elif warn_count > 0:
            overall = QCStatus.WARN
        else:
            overall = QCStatus.PASS

        log.info(
            "qc_pipeline_complete",
            overall=overall,
            pass_count=pass_count,
            warn_count=warn_count,
            fail_count=fail_count,
            retry_segments=retry_segments,
        )

        return PipelineQCResult(
            overall_status=overall,
            segments=results,
            pass_count=pass_count,
            warn_count=warn_count,
            fail_count=fail_count,
            retry_segments=retry_segments,
        )

    async def _validate_segment(self, segment: AudioSegment) -> SegmentQCResult:
        """Validate a single segment asynchronously."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._validate_sync, segment)

    def _validate_sync(self, segment: AudioSegment) -> SegmentQCResult:
        """Synchronous validation — runs in thread pool."""
        issues: list[str] = []
        status = QCStatus.PASS
        should_retry = False

        audio_bytes = segment.audio_bytes or b""

        # Check 1: Minimum audio size
        if len(audio_bytes) < self.config.min_audio_bytes:
            issues.append(f"Audio too small: {len(audio_bytes)} bytes")
            status = QCStatus.FAIL
            should_retry = True
            return SegmentQCResult(
                segment_index=segment.index,
                status=status,
                silence_ratio=1.0,
                length_ratio=0.0,
                issues=issues,
                should_retry=should_retry,
            )

        # Check 2: Silence ratio via PCM decoding
        try:
            silence_ratio = self._compute_silence_ratio(audio_bytes)
        except Exception as e:
            issues.append(f"audio_decode_error: {e}")
            log.warning(
                "qc_segment_decode_failed",
                index=segment.index,
                error=str(e),
            )
            return SegmentQCResult(
                segment_index=segment.index,
                status=QCStatus.FAIL,
                silence_ratio=1.0,
                length_ratio=0.0,
                issues=issues,
                should_retry=True,
            )

        if silence_ratio > self.config.max_silence_ratio:
            issues.append(f"Too much silence: {silence_ratio:.1%}")
            status = QCStatus.FAIL
            should_retry = True

        # Check 3: Length ratio
        length_ratio = 1.0
        if segment.duration_ms > 0:
            try:
                tts_duration_ms = self._estimate_duration_ms(audio_bytes)
            except Exception as e:
                issues.append(f"audio_decode_error: {e}")
                length_ratio = 0.0
                if status == QCStatus.PASS:
                    status = QCStatus.FAIL
                    should_retry = True
            else:
                length_ratio = tts_duration_ms / segment.duration_ms

                if length_ratio > self.config.max_length_ratio:
                    issues.append(f"TTS too long: {length_ratio:.1f}x original")
                    if status == QCStatus.PASS:
                        status = QCStatus.WARN

                elif length_ratio < self.config.min_length_ratio:
                    issues.append(f"TTS too short: {length_ratio:.1f}x original")
                    if status == QCStatus.PASS:
                        status = QCStatus.WARN

        if status == QCStatus.PASS:
            log.debug("qc_segment_pass", index=segment.index)
        else:
            log.warning(
                "qc_segment_issue",
                index=segment.index,
                status=status,
                issues=issues,
            )

        return SegmentQCResult(
            segment_index=segment.index,
            status=status,
            silence_ratio=silence_ratio,
            length_ratio=length_ratio,
            issues=issues,
            should_retry=should_retry,
        )

    def _decode_pcm(self, audio_bytes: bytes) -> tuple[np.ndarray, int]:
        """Decode WAV or compressed audio bytes to mono float32 PCM and sample rate."""
        if not audio_bytes:
            raise AudioProcessingError("audio_decode_error: empty audio bytes")

        # WAV path using stdlib wave
        if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
            try:
                with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
                    nchannels = wav.getnchannels()
                    sampwidth = wav.getsampwidth()
                    framerate = wav.getframerate()
                    nframes = wav.getnframes()

                    if nframes <= 0 or framerate <= 0 or nchannels < 1:
                        raise ValueError(
                            f"invalid WAV header (nframes={nframes}, framerate={framerate}, nchannels={nchannels})"
                        )
                    if sampwidth not in (1, 2, 3, 4):
                        raise ValueError(f"unsupported WAV sample width: {sampwidth}")

                    raw = wav.readframes(nframes)
            except (wave.Error, ValueError, EOFError) as e:
                raise AudioProcessingError(f"audio_decode_error: {e}") from e

            frame_size = nchannels * sampwidth
            usable = len(raw) - (len(raw) % frame_size)
            if usable < frame_size:
                raise AudioProcessingError("audio_decode_error: truncated WAV frames")
            raw = raw[:usable]

            if sampwidth == 1:
                samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            elif sampwidth == 2:
                samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            elif sampwidth == 3:
                b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
                signed = (
                    b[:, 0].astype(np.int32)
                    | (b[:, 1].astype(np.int32) << 8)
                    | (b[:, 2].astype(np.int32) << 16)
                )
                signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
                samples = signed.astype(np.float32) / 8388608.0
            else:
                samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0

            if nchannels > 1:
                samples = samples.reshape(-1, nchannels).mean(axis=1)

            return samples.astype(np.float32, copy=False), int(framerate)

        # Non-WAV path via ffmpeg pipe
        ffmpeg_path = shutil.which("ffmpeg")
        if not ffmpeg_path:
            raise AudioProcessingError("audio_decode_error: ffmpeg not found")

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
        except (subprocess.SubprocessError, OSError) as e:
            raise AudioProcessingError(f"audio_decode_error: {e}") from e

        if res.returncode != 0 or len(res.stdout) < 2:
            err = res.stderr.decode(errors="replace").strip() if res.stderr else "empty decode output"
            raise AudioProcessingError(f"audio_decode_error: {err}")

        usable = len(res.stdout) - (len(res.stdout) % 2)
        samples = np.frombuffer(res.stdout[:usable], dtype="<i2").astype(np.float32) / 32768.0
        return samples, 16000

    def _compute_silence_ratio(self, audio_bytes: bytes) -> float:
        """Compute ratio of silence using 100ms RMS windows and -40 dBFS threshold."""
        samples, sr = self._decode_pcm(audio_bytes)
        win = max(1, int(sr * 0.1))
        total_windows = 0
        silent_windows = 0
        for start in range(0, len(samples), win):
            chunk = samples[start : start + win]
            if len(chunk) == 0:
                continue
            total_windows += 1
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            dbfs = 20.0 * math.log10(max(rms, 1e-12))
            if dbfs <= -40.0:
                silent_windows += 1
        if total_windows == 0:
            return 1.0
        return silent_windows / total_windows

    def _estimate_duration_ms(self, audio_bytes: bytes) -> float:
        """Estimate duration in milliseconds from decoded PCM samples."""
        samples, sr = self._decode_pcm(audio_bytes)
        return (len(samples) / sr) * 1000.0
