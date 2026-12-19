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
        input_file.write_bytes(b"dummy audio content")
        out_dir = tmp_path / "job_tmp"

        extractor = AudioExtractor()

        def fake_ffmpeg(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            mock_res = MagicMock()
            mock_res.returncode = 0
            mock_res.stderr = b""
            return mock_res

        with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"):
            with patch("subprocess.run", side_effect=fake_ffmpeg):
                res = await extractor.extract(input_file, output_dir=out_dir)
                assert res.exists()
                assert res.parent == out_dir
                assert res.suffix == ".wav"

    @pytest.mark.asyncio
    async def test_failed_extract_cleans_up_temp_wav(self, tmp_path):
        input_file = tmp_path / "broken.mp3"
        input_file.write_bytes(b"corrupt content")
        out_dir = tmp_path / "job_tmp"

        extractor = AudioExtractor()

        def failing_ffmpeg(cmd, **kwargs):
            mock_res = MagicMock()
            mock_res.returncode = 1
            mock_res.stderr = b"Invalid data found"
            return mock_res

        with patch("vaaniflow.audio.extractor._resolve_ffmpeg", return_value="ffmpeg"):
            with patch("subprocess.run", side_effect=failing_ffmpeg):
                with pytest.raises(AudioProcessingError):
                    await extractor.extract(input_file, output_dir=out_dir)

        leftover_wavs = list(out_dir.glob("*.wav")) if out_dir.exists() else []
        assert leftover_wavs == []
