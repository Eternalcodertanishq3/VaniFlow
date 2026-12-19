"""
Unit tests for AudioExtractor.
"""
from pathlib import Path
from unittest.mock import MagicMock, patch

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

        def fake_subprocess(cmd, **kwargs):
            recorded_cmds.append(cmd)
            mock_res = MagicMock()
            mock_res.returncode = 0
            mock_res.stderr = b""
            if "ffprobe" in cmd[0]:
                mock_res.stdout = b"mp3\n"
            else:
                Path(cmd[-1]).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
                mock_res.stdout = b""
            return mock_res

        with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"), \
             patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"), \
             patch("subprocess.run", side_effect=fake_subprocess):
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

        def failing_ffmpeg(cmd, **kwargs):
            mock_res = MagicMock()
            if "ffprobe" in cmd[0]:
                mock_res.returncode = 0
                mock_res.stdout = b"mp3\n"
                mock_res.stderr = b""
                return mock_res
            mock_res.returncode = 1
            mock_res.stderr = b"Invalid data found"
            return mock_res

        with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"), \
             patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"), \
             patch("subprocess.run", side_effect=failing_ffmpeg):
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

        def fake_probe(cmd, **kwargs):
            cmds.append(cmd)
            res = MagicMock()
            res.returncode = 0
            res.stdout = f"{demuxer}\n".encode()
            res.stderr = b""
            return res

        with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"), \
             patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"), \
             patch("subprocess.run", side_effect=fake_probe):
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

        def fake_probe(cmd, **kwargs):
            captured.append(cmd)
            res = MagicMock()
            res.returncode = 0
            res.stdout = b"2.5\n"
            res.stderr = b""
            return res

        with patch("vaaniflow.audio.extractor._resolve_ffprobe", return_value="ffprobe"), \
             patch("subprocess.run", side_effect=fake_probe):
            dur = await extractor._get_duration_ffprobe(audio_file)

        assert dur == pytest.approx(2500.0)
        assert "-protocol_whitelist" in captured[0]
        wl_idx = captured[0].index("-protocol_whitelist")
        assert captured[0][wl_idx + 1] == "file,pipe"
        assert wl_idx < captured[0].index(str(audio_file))
