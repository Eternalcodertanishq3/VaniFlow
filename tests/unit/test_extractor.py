"""
Unit tests for AudioExtractor.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from vaaniflow.audio.extractor import AudioExtractor, _resolve_ffmpeg
from vaaniflow.exceptions import AudioProcessingError


class TestAudioExtractor:
    def test_ffmpeg_resolution(self):
        """Test ffmpeg path resolution."""
        res = _resolve_ffmpeg()
        assert res is None or isinstance(res, str)

    @pytest.mark.asyncio
    async def test_nonexistent_file_raises_error(self):
        extractor = AudioExtractor()
        with pytest.raises(AudioProcessingError) as exc_info:
            await extractor.extract(Path("/nonexistent/file.wav"))
        assert "not found" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_extract_with_mocked_ffmpeg(self, tmp_path):
        input_file = tmp_path / "test.mp3"
        input_file.write_bytes(b"ID3\x04\x00" + b"\x00" * 64)
        out_dir = tmp_path / "job_tmp"

        extractor = AudioExtractor()
        recorded_cmds: list[list[str]] = []

        async def fake_subprocess(cmd, **kwargs):
            recorded_cmds.append(cmd)
            if "ffprobe" in cmd[0]:
                return (0, b"mp3\n", b"")
            Path(cmd[-1]).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            return (0, b"", b"")

        with (
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
            patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=fake_subprocess),
        ):
            res = await extractor.extract(input_file, output_dir=out_dir)
            assert res.exists()
            assert res.parent == out_dir
            assert res.suffix == ".wav"

        assert len(recorded_cmds) == 2
        probe_cmd, ffmpeg_cmd = recorded_cmds
        assert probe_cmd[:4] == ["ffprobe", "-v", "error", "-protocol_whitelist"]
        assert probe_cmd[4] == "file,pipe"
        assert ffmpeg_cmd[1] == "-nostdin"
        i_idx = ffmpeg_cmd.index("-i")
        assert ffmpeg_cmd[i_idx - 2 : i_idx] == ["-protocol_whitelist", "file,pipe"]

    @pytest.mark.asyncio
    async def test_failed_extract_cleans_up_temp_wav(self, tmp_path):
        input_file = tmp_path / "broken.mp3"
        input_file.write_bytes(b"corrupt content")
        out_dir = tmp_path / "job_tmp"

        extractor = AudioExtractor()

        async def failing_ffmpeg(cmd, **kwargs):
            if "ffprobe" in cmd[0]:
                return (0, b"mp3\n", b"")
            return (1, b"", b"Invalid data found")

        with (
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
            patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=failing_ffmpeg),
        ):
            with pytest.raises(AudioProcessingError):
                await extractor.extract(input_file, output_dir=out_dir)

        leftover_wavs = list(out_dir.glob("*.wav")) if out_dir.exists() else []
        assert leftover_wavs == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "demuxer",
        ["hls", "applehttp", "concat", "subfile", "tty", "http", "https", "rtp", "rtsp", "sdp", "image2", "image2pipe"],
    )
    async def test_preflight_ffprobe_rejects_blocked_demuxer_before_ffmpeg(self, tmp_path, demuxer):
        """Blocked SSRF-capable demuxers are rejected by ffprobe preflight without invoking ffmpeg."""
        input_file = tmp_path / "playlist.mp4"
        input_file.write_bytes(b"#EXTM3U\nhttp://169.254.169.254/latest\n")
        out_dir = tmp_path / "job_tmp"

        extractor = AudioExtractor()
        cmds: list[list[str]] = []

        async def fake_probe(cmd, **kwargs):
            cmds.append(cmd)
            return (0, f"{demuxer}\n".encode(), b"")

        with (
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
            patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=fake_probe),
        ):
            with pytest.raises(AudioProcessingError, match="Blocked or unsupported media demuxer"):
                await extractor.extract(input_file, output_dir=out_dir)

        assert len(cmds) == 1
        assert "ffprobe" in cmds[0][0]
        assert list(out_dir.glob("*.wav")) == []

    @pytest.mark.asyncio
    async def test_get_duration_ffprobe_enforces_protocol_whitelist(self, tmp_path):
        """_get_duration_ffprobe places -protocol_whitelist file,pipe before input path."""
        audio_file = tmp_path / "clip.mp3"
        audio_file.write_bytes(b"ID3")
        extractor = AudioExtractor()
        captured: list[list[str]] = []

        async def fake_probe(cmd, **kwargs):
            captured.append(cmd)
            return (0, b"2.5\n", b"")

        with (
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
            patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=fake_probe),
        ):
            dur = await extractor._get_duration_ffprobe(audio_file)

        assert dur == pytest.approx(2500.0)
        assert "-protocol_whitelist" in captured[0]
        wl_idx = captured[0].index("-protocol_whitelist")
        assert captured[0][wl_idx + 1] == "file,pipe"
        assert wl_idx < captured[0].index(str(audio_file))

    @pytest.mark.asyncio
    async def test_passthrough_wav_copy_and_stereo_resample(self, tmp_path):
        """Pure-Python WAV passthrough copies 16kHz mono and resamples stereo 44.1kHz."""
        import struct
        import wave

        mono_16k = tmp_path / "mono16k.wav"
        with wave.open(str(mono_16k), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<" + "h" * 1600, *([1000] * 1600)))

        stereo_44k = tmp_path / "stereo44k.wav"
        with wave.open(str(stereo_44k), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(struct.pack("<" + "h" * 4410, *([500, -500] * 2205)))

        extractor = AudioExtractor()
        out_dir = tmp_path / "out"

        with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value=None):
            copied = await extractor.extract(mono_16k, output_dir=out_dir)
            assert copied.exists()
            assert await extractor.get_duration_ms(copied) == pytest.approx(100.0, abs=1.0)

            resampled = await extractor.extract(stereo_44k, output_dir=out_dir)
            with wave.open(str(resampled), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getframerate() == 16000
            assert await extractor.get_duration_ms(resampled) == pytest.approx(50.0, abs=2.0)

    @pytest.mark.asyncio
    async def test_extract_without_ffmpeg_rejects_video_and_unknown(self, tmp_path):
        extractor = AudioExtractor()
        video = tmp_path / "clip.mp4"
        video.write_bytes(b"ftypisom")
        weird = tmp_path / "clip.xyz"
        weird.write_bytes(b"unknown")
        with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value=None):
            with pytest.raises(AudioProcessingError, match="require ffmpeg"):
                await extractor.extract(video)

            with pytest.raises(AudioProcessingError, match="Unsupported format"):
                await extractor.extract(weird)

    @pytest.mark.asyncio
    async def test_real_ffmpeg_extract_synthetic_wav(self, tmp_path):
        """Real FFmpeg extraction produces valid 16kHz mono PCM WAV."""
        import shutil
        import struct
        import wave

        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not installed on host")

        src = tmp_path / "input.wav"
        with wave.open(str(src), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(struct.pack("<" + "h" * 9600, *([1200, 1200] * 4800)))

        extractor = AudioExtractor()
        out_dir = tmp_path / "extracted"
        extracted = await extractor.extract(src, output_dir=out_dir)
        assert extracted.exists()
        with wave.open(str(extracted), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getframerate() == 16000
        assert await extractor.get_duration_ms(extracted) == pytest.approx(200.0, abs=15.0)

    @pytest.mark.asyncio
    async def test_extract_cancelled_raises_before_work(self, tmp_path):
        from vaaniflow.cancellation import CancellationToken, JobCancelledError

        token = CancellationToken()
        token.cancel()
        extractor = AudioExtractor()
        src = tmp_path / "a.wav"
        src.write_bytes(b"RIFF")
        with pytest.raises(JobCancelledError):
            await extractor.extract(src, cancellation_token=token)

    @pytest.mark.asyncio
    async def test_extract_ffmpeg_preflight_error_and_empty_output(self, tmp_path):
        src = tmp_path / "clip.mp3"
        src.write_bytes(b"ID3")
        out_dir = tmp_path / "tmp_out"
        extractor = AudioExtractor()

        async def preflight_fail(cmd, **kwargs):
            return (1, b"", b"corrupt header")

        with (
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
            patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=preflight_fail),
        ):
            with pytest.raises(AudioProcessingError, match="preflight rejected"):
                await extractor.extract(src, output_dir=out_dir)

        async def empty_output(cmd, **kwargs):
            if "ffprobe" in cmd[0]:
                return (0, b"format_name=mp3\nduration=1.25\n", b"")
            Path(cmd[-1]).write_bytes(b"")
            return (0, b"", b"")

        with (
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
            patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=empty_output),
        ):
            with pytest.raises(AudioProcessingError, match="empty output"):
                await extractor.extract(src, output_dir=out_dir)
        assert list(out_dir.glob("*.wav")) == []

    @pytest.mark.asyncio
    async def test_extract_ffmpeg_file_not_found_and_generic_error(self, tmp_path):
        src = tmp_path / "clip.mp3"
        src.write_bytes(b"ID3")
        out_dir = tmp_path / "tmp_err"
        extractor = AudioExtractor()

        with (
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value=None),
            patch(
                "vaaniflow.audio.extractor.run_subprocess_cancellable",
                side_effect=FileNotFoundError("ffmpeg missing"),
            ),
        ):
            with pytest.raises(AudioProcessingError, match="ffmpeg not found"):
                await extractor.extract(src, output_dir=out_dir)

        with (
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value=None),
            patch(
                "vaaniflow.audio.extractor.run_subprocess_cancellable",
                side_effect=RuntimeError("boom"),
            ),
        ):
            with pytest.raises(AudioProcessingError, match="RuntimeError"):
                await extractor.extract(src, output_dir=out_dir)
        assert list(out_dir.glob("*.wav")) == []

    @pytest.mark.asyncio
    async def test_extract_with_pydub_fallback_and_duration_paths(self, tmp_path):
        import sys
        import types

        src = tmp_path / "voice.mp3"
        src.write_bytes(b"ID3")
        out_dir = tmp_path / "pydub_out"
        extractor = AudioExtractor()

        class FakeAudio:
            def set_frame_rate(self, _r):
                return self

            def set_channels(self, _c):
                return self

            def set_sample_width(self, _w):
                return self

            def export(self, path, format="wav"):
                Path(path).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

            def __len__(self):
                return 345

        fake_pydub = types.SimpleNamespace(AudioSegment=types.SimpleNamespace(from_file=lambda _p: FakeAudio()))
        with (
            patch.dict(sys.modules, {"pydub": fake_pydub}),
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value=None),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value=None),
        ):
            out = await extractor.extract(src, output_dir=out_dir)
            assert out.exists() and out.stat().st_size > 0
            assert await extractor.get_duration_ms(src) == 345

        def raise_ffmpeg(_p):
            raise RuntimeError("No ffmpeg found")

        failing_pydub = types.SimpleNamespace(AudioSegment=types.SimpleNamespace(from_file=raise_ffmpeg))
        with (
            patch.dict(sys.modules, {"pydub": failing_pydub}),
            patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value=None),
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value=None),
        ):
            with pytest.raises(AudioProcessingError, match="without ffmpeg"):
                await extractor.extract(src, output_dir=out_dir)
            with pytest.raises(AudioProcessingError, match="Failed to get duration"):
                await extractor.get_duration_ms(src)

        bad_wav = tmp_path / "bad.wav"
        bad_wav.write_bytes(b"not a wav")
        with pytest.raises(AudioProcessingError, match="Failed to get WAV duration"):
            await extractor.get_duration_ms(bad_wav)

        async def bad_probe(cmd, **kwargs):
            return (1, b"", b"err")

        with (
            patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"),
            patch("vaaniflow.audio.extractor.run_subprocess_cancellable", side_effect=bad_probe),
        ):
            with pytest.raises(AudioProcessingError, match="Failed to get audio duration"):
                await extractor.get_duration_ms(src)
