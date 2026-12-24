"""
Unit tests for file upload validation.
"""

from io import BytesIO
from unittest.mock import patch

import pytest
from fastapi import HTTPException, UploadFile

VALID_MAGIC_BY_EXT: dict[str, bytes] = {
    ".mp3": b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 32,
    ".mp4": b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2",
    ".wav": b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32,
    ".webm": b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x84webm",
    ".ogg": b"OggS\x00\x02" + b"\x00" * 32,
    ".m4a": b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00M4A isom",
    ".flac": b"fLaC\x00\x00\x00\x22" + b"\x00" * 32,
    ".mkv": b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x88matroska",
}


class TestUploadValidation:
    """Tests for upload file validation."""

    @pytest.fixture(autouse=True)
    def mock_settings(self):
        """Mock settings for all tests."""
        with patch("api.middleware.upload_validation.settings") as mock:
            mock.max_upload_size_mb = 100
            mock.allowed_upload_formats = ".mp3,.mp4,.wav,.webm,.ogg,.m4a,.flac,.mkv"
            yield mock

    def _make_upload(self, filename: str, content: bytes, content_type: str = "audio/wav") -> UploadFile:
        """Create a mock UploadFile."""
        file = UploadFile(
            filename=filename,
            file=BytesIO(content),
            headers={"content-type": content_type},
        )
        return file

    @pytest.mark.asyncio
    async def test_valid_wav_upload(self):
        """Valid WAV file should pass validation."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload("test.wav", VALID_MAGIC_BY_EXT[".wav"], "audio/wav")
        content = await validate_upload(file)
        assert len(content) > 0

    @pytest.mark.asyncio
    async def test_valid_mp4_upload(self):
        """Valid MP4 file should pass validation."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload("video.mp4", VALID_MAGIC_BY_EXT[".mp4"], "video/mp4")
        content = await validate_upload(file)
        assert len(content) > 0

    @pytest.mark.asyncio
    async def test_reject_unsupported_extension(self):
        """Files with unsupported extensions should be rejected."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload("malware.exe", b"bad_content", "application/octet-stream")
        with pytest.raises(HTTPException) as exc_info:
            await validate_upload(file)
        assert exc_info.value.status_code == 400
        assert "Unsupported file format" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_reject_no_filename(self):
        """Files without a filename should be rejected."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload("", b"content", "audio/wav")
        file.filename = ""
        with pytest.raises(HTTPException) as exc_info:
            await validate_upload(file)
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_reject_oversized_file(self):
        """Files exceeding the size limit should be rejected."""
        from api.middleware.upload_validation import validate_upload

        # Create content larger than the limit
        huge_content = b"x" * (101 * 1024 * 1024)  # 101MB
        file = self._make_upload("large.wav", huge_content, "audio/wav")
        with pytest.raises(HTTPException) as exc_info:
            await validate_upload(file)
        assert exc_info.value.status_code == 413
        assert "too large" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_reject_empty_file(self):
        """Empty files should be rejected."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload("empty.wav", b"", "audio/wav")
        with pytest.raises(HTTPException) as exc_info:
            await validate_upload(file)
        assert exc_info.value.status_code == 400
        assert "empty" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_reject_bad_content_type(self):
        """Files with non-audio/video content types should be rejected."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload("file.wav", VALID_MAGIC_BY_EXT[".wav"], "text/html")
        with pytest.raises(HTTPException) as exc_info:
            await validate_upload(file)
        assert exc_info.value.status_code == 400
        assert "content type" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_accept_all_allowed_formats(self):
        """All allowed formats with valid magic bytes should pass validation."""
        from api.middleware.upload_validation import validate_upload

        for ext, magic_bytes in VALID_MAGIC_BY_EXT.items():
            file = self._make_upload(f"test{ext}", magic_bytes, "application/octet-stream")
            content = await validate_upload(file)
            assert len(content) > 0, f"Format {ext} should be accepted"

    @pytest.mark.asyncio
    async def test_accept_valid_mpeg_frame_sync_mp3(self):
        """Raw MP3 starting with valid MPEG-1 Layer III frame sync (0xFF 0xFB) passes."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload("raw.mp3", b"\xff\xfb\x90\x00" + b"\x00" * 64, "audio/mpeg")
        content = await validate_upload(file)
        assert len(content) > 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "filename,payload",
        [
            ("evil.mp4", b"#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:0\nhttp://169.254.169.254/latest\n"),
            ("evil_ws.mp4", b"  \r\n#EXTM3U\nhttp://evil.example/ssrf\n"),
            ("concat.mp4", b"ffconcat version 1.0\nfile '/etc/passwd'\n"),
            ("pls.mp3", b"[playlist]\nFile1=http://evil.example/a\n"),
            ("html.wav", b"<!DOCTYPE html><html><body>hi</body></html>"),
            ("svg.wav", b"<svg onload='alert(1)'></svg>"),
            ("sh.mp3", b"#!/bin/sh\nid\n"),
            ("png_spoof.wav", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32),
            ("jpg_spoof.mp3", b"\xff\xd8\xff\xe0" + b"\x00" * 32),
            ("pdf_spoof.mp4", b"%PDF-1.7\n" + b"\x00" * 32),
            ("zip_spoof.mp4", b"PK\x03\x04" + b"\x00" * 32),
            ("exe_spoof.wav", b"MZ\x90\x00" + b"\x00" * 32),
            ("elf_spoof.mp4", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 32),
            ("utf16_bom.mp3", b"\xff\xfeH\x00e\x00l\x00l\x00o\x00"),
            ("bad_sync.mp3", b"\xff\xe0\x00\x00" + b"\x00" * 32),
            ("wav_as_mp4.mp4", VALID_MAGIC_BY_EXT[".wav"]),
            ("mp3_as_wav.wav", VALID_MAGIC_BY_EXT[".mp3"]),
        ],
    )
    async def test_reject_disguised_or_spoofed_magic_bytes(self, filename, payload):
        """Disguised playlists, scripts, non-media binaries, and mismatched containers return 400."""
        from api.middleware.upload_validation import validate_upload

        file = self._make_upload(filename, payload, "application/octet-stream")
        with pytest.raises(HTTPException) as exc_info:
            await validate_upload(file)
        assert exc_info.value.status_code == 400
        assert "Invalid or spoofed media file signature" in exc_info.value.detail

    def test_detect_canonical_extension_family_compatibility(self):
        """ISO BMFF (.mp4/.m4a) and EBML (.webm/.mkv) container detection works accurately."""
        from api.middleware.upload_validation import detect_canonical_extension

        assert detect_canonical_extension(VALID_MAGIC_BY_EXT[".wav"]) == ".wav"
        assert detect_canonical_extension(VALID_MAGIC_BY_EXT[".mp4"]) == ".mp4"
        assert detect_canonical_extension(VALID_MAGIC_BY_EXT[".m4a"]) == ".m4a"
        assert detect_canonical_extension(b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00") == ".mov"
        assert detect_canonical_extension(VALID_MAGIC_BY_EXT[".webm"]) == ".webm"
        assert detect_canonical_extension(VALID_MAGIC_BY_EXT[".mkv"]) == ".mkv"
        assert detect_canonical_extension(b"\x1a\x45\xdf\xa3" + b"\x00" * 20) == ".mkv"
        assert detect_canonical_extension(b"#EXTM3U\nhttp://evil") is None
