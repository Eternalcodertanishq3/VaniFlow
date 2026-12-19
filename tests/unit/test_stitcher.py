"""
Unit tests for AudioStitcher.
"""
import io
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from vaaniflow.audio.stitcher import AudioStitcher, _detect_audio_suffix
from vaaniflow.exceptions import AudioStitchingError
from vaaniflow.models import AudioSegment


def _make_sine_wav(duration_ms: int, freq: float = 440.0, sr: int = 44100) -> bytes:
    """Create a 16-bit mono PCM WAV payload of exact duration_ms."""
    n_samples = int(sr * duration_ms / 1000.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            sample = int(16000 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class TestAudioStitcher:

    @pytest.mark.asyncio
    async def test_stitch_empty_segments_creates_silence(self, tmp_path):
        stitcher = AudioStitcher(output_dir=tmp_path)
        segments = []

        with patch("vaaniflow.audio.stitcher._resolve_ffmpeg", return_value="ffmpeg"):
            with patch("subprocess.run") as mock_run:
                mock_res = MagicMock()
                mock_res.returncode = 0
                mock_run.return_value = mock_res

                out_path = tmp_path / "dubbed_test-job.wav"
                out_path.write_bytes(b"stitched audio")

                res = await stitcher.stitch(segments, total_duration_ms=5000.0, job_id="test-job")
                assert res.exists()

    @pytest.mark.asyncio
    async def test_stitch_with_segments(self, tmp_path):
        stitcher = AudioStitcher(output_dir=tmp_path)
        segments = [
            AudioSegment(
                index=0, start_ms=0, end_ms=2000, duration_ms=2000,
                original_text="hello", audio_bytes=b"fake_pcm"
            )
        ]

        with patch("vaaniflow.audio.stitcher._resolve_ffmpeg", return_value="ffmpeg"):
            with patch.object(stitcher, "_get_duration", return_value=2.0):
                with patch("subprocess.run") as mock_run:
                    mock_res = MagicMock()
                    mock_res.returncode = 0
                    mock_run.return_value = mock_res

                    out_path = tmp_path / "dubbed_test-job-2.wav"
                    out_path.write_bytes(b"stitched audio content")

                    res = await stitcher.stitch(segments, total_duration_ms=2000.0, job_id="test-job-2")
                    assert res.exists()

    @pytest.mark.asyncio
    async def test_stitch_real_ffmpeg_10_mixed_duration_segments_aligned(self, tmp_path):
        """Real ffmpeg+ffprobe: 10 mixed 0.5x/1.4x segments align within +/-50ms of 10000ms."""
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            pytest.skip("ffmpeg/ffprobe not available on PATH")

        stitcher = AudioStitcher(output_dir=tmp_path)
        segments = []
        for i in range(10):
            actual_ms = 500 if i % 2 == 0 else 1400
            freq = 440.0 if i % 2 == 0 else 880.0
            segments.append(
                AudioSegment(
                    index=i,
                    start_ms=float(i * 1000),
                    end_ms=float((i + 1) * 1000),
                    duration_ms=1000.0,
                    original_text=f"seg {i}",
                    audio_bytes=_make_sine_wav(actual_ms, freq=freq),
                )
            )

        out_path = await stitcher.stitch(segments, total_duration_ms=10000.0, job_id="align10")
        assert out_path.exists()
        assert len(stitcher.last_segment_timings) == 10

        probe = subprocess.run(
            [
                shutil.which("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(out_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        actual_total_ms = float(probe.stdout.decode().strip()) * 1000.0
        assert abs(actual_total_ms - 10000.0) <= 50.0

    @pytest.mark.asyncio
    async def test_mp3_header_detection_avoids_wav_extension(self, tmp_path):
        """ID3 and MPEG sync MP3 headers use .mp3 extension, never .wav."""
        assert _detect_audio_suffix(b"ID3\x04\x00\x00\x00\x00\x00\x00") == ".mp3"
        assert _detect_audio_suffix(b"\xff\xfb\x90\x00" + b"\x00" * 20) == ".mp3"

        stitcher = AudioStitcher(output_dir=tmp_path)
        segments = [
            AudioSegment(
                index=0,
                start_ms=0,
                end_ms=1000,
                duration_ms=1000,
                original_text="id3",
                audio_bytes=b"ID3\x04\x00" + b"\x00" * 64,
            ),
            AudioSegment(
                index=1,
                start_ms=1000,
                end_ms=2000,
                duration_ms=1000,
                original_text="sync",
                audio_bytes=b"\xff\xfb\x90\x00" + b"\x00" * 64,
            ),
        ]

        recorded_inputs = []

        def fake_run(cmd, **kwargs):
            for idx, token in enumerate(cmd):
                if token == "-i":
                    recorded_inputs.append(cmd[idx + 1])
            (tmp_path / "dubbed_mp3ext.wav").write_bytes(b"RIFF" + b"\x00" * 40)
            mock_res = MagicMock()
            mock_res.returncode = 0
            mock_res.stderr = b""
            return mock_res

        with patch("vaaniflow.audio.stitcher._resolve_ffmpeg", return_value="ffmpeg"), \
             patch.object(stitcher, "_get_duration", return_value=1.0), \
             patch("subprocess.run", side_effect=fake_run):
            await stitcher.stitch(segments, total_duration_ms=2000.0, job_id="mp3ext")

        assert len(recorded_inputs) == 2
        assert all(p.endswith(".mp3") for p in recorded_inputs)

    @pytest.mark.asyncio
    async def test_merge_video_and_audio_raises_and_cleans_partial_on_failure(self, tmp_path):
        """merge_video_and_audio raises AudioStitchingError and deletes partial output on ffmpeg failure."""
        stitcher = AudioStitcher(output_dir=tmp_path)
        video_path = tmp_path / "input.mp4"
        audio_path = tmp_path / "dubbed.wav"
        video_path.write_bytes(b"fake mp4")
        audio_path.write_bytes(b"fake wav")
        expected_out = tmp_path / "dubbed_video_failjob.mp4"

        def failing_ffmpeg(cmd, **kwargs):
            expected_out.write_bytes(b"partial corrupt mp4")
            mock_res = MagicMock()
            mock_res.returncode = 1
            mock_res.stderr = b"mux failed"
            return mock_res

        with patch("vaaniflow.audio.stitcher._resolve_ffmpeg", return_value="ffmpeg"), \
             patch("subprocess.run", side_effect=failing_ffmpeg):
            with pytest.raises(AudioStitchingError):
                await stitcher.merge_video_and_audio(video_path, audio_path, "failjob")

        assert not expected_out.exists()

    @pytest.mark.asyncio
    async def test_ffmpeg_and_ffprobe_commands_enforce_nostdin_and_protocol_whitelist(self, tmp_path):
        """Every -i in stitch() and merge_video_and_audio() is preceded by -protocol_whitelist file,pipe."""
        stitcher = AudioStitcher(output_dir=tmp_path)
        segments = [
            AudioSegment(index=0, start_ms=0, end_ms=1000, duration_ms=1000, original_text="a", audio_bytes=b"RIFF\x00\x00\x00\x00WAVEfmt "),
            AudioSegment(index=1, start_ms=1000, end_ms=2000, duration_ms=1000, original_text="b", audio_bytes=b"ID3\x04\x00\x00"),
        ]
        captured_cmds: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            captured_cmds.append(cmd)
            if "ffmpeg" in cmd[0]:
                Path(cmd[-1]).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            res = MagicMock()
            res.returncode = 0
            res.stdout = b"1.0\n"
            res.stderr = b""
            return res

        with patch("vaaniflow.audio.stitcher._resolve_ffmpeg", return_value="ffmpeg"), \
             patch("vaaniflow.audio.stitcher._resolve_ffprobe", return_value="ffprobe"), \
             patch("subprocess.run", side_effect=fake_run):
            dubbed = await stitcher.stitch(segments, total_duration_ms=2000.0, job_id="wljob")
            video_in = tmp_path / "orig.mp4"
            video_in.write_bytes(b"mp4")
            await stitcher.merge_video_and_audio(video_in, dubbed, "wljob")

        probe_cmds = [c for c in captured_cmds if "ffprobe" in c[0]]
        ffmpeg_cmds = [c for c in captured_cmds if "ffmpeg" in c[0]]
        assert len(probe_cmds) == 2
        assert len(ffmpeg_cmds) == 2

        for pc in probe_cmds:
            wl_idx = pc.index("-protocol_whitelist")
            assert pc[wl_idx + 1] == "file,pipe"
            assert wl_idx < len(pc) - 1

        for fc in ffmpeg_cmds:
            assert fc[1] == "-nostdin"
            i_indices = [idx for idx, tok in enumerate(fc) if tok == "-i"]
            assert len(i_indices) == 2
            for idx in i_indices:
                assert fc[idx - 2 : idx] == ["-protocol_whitelist", "file,pipe"]
