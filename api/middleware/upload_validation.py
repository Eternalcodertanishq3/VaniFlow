"""
File upload validation for dubbing job creation.
Enforces file size limits, format whitelist, and content-type checks.
"""

from pathlib import Path

import structlog
from fastapi import HTTPException, UploadFile

from vaaniflow.config import settings

log = structlog.get_logger(__name__)

_ISO_BMFF_FAMILY = frozenset({".mp4", ".m4a", ".mov"})
_EBML_FAMILY = frozenset({".webm", ".mkv"})

_DENY_TEXT_PREFIXES = (
    b"#extm3u",
    b"ffconcat",
    b"[playlist]",
    b"<html",
    b"<!doctype",
    b"<?xml",
    b"<svg",
    b"#!",
)

_DENY_BINARY_PREFIXES = (
    b"\x89PNG",
    b"\xff\xd8\xff",
    b"\xff\xfe",
    b"GIF8",
    b"%PDF",
    b"PK\x03\x04",
    b"MZ",
    b"\x7fELF",
)

_MP4_BRANDS = frozenset(
    {
        b"isom",
        b"iso2",
        b"mp41",
        b"mp42",
        b"avc1",
        b"dash",
        b"msnv",
        b"f4v ",
        b"m4v ",
        b"M4V ",
    }
)


def _is_valid_mpeg_frame_header(data: bytes) -> bool:
    """Validate 4-byte MPEG audio frame sync header (rejects random 0xFF bytes)."""
    if len(data) < 4:
        return False
    if data[0] != 0xFF or (data[1] & 0xE0) != 0xE0:
        return False
    version = (data[1] >> 3) & 0x03
    layer = (data[1] >> 1) & 0x03
    bitrate = (data[2] >> 4) & 0x0F
    sample_rate = (data[2] >> 2) & 0x03
    if version == 0x01 or layer == 0x00:
        return False
    if bitrate in (0x00, 0x0F) or sample_rate == 0x03:
        return False
    return True


def detect_canonical_extension(data: bytes, declared_ext: str | None = None) -> str | None:
    """
    Detect canonical media extension from magic bytes.
    Checks explicit deny-list signatures first (playlists, HTML/XML/SVG, scripts,
    images, PDFs, archives, executables) before checking allowlist media containers.
    """
    if not data:
        return None

    head_stripped = data[:512].lstrip()
    head_lower = head_stripped.lower()

    for prefix in _DENY_BINARY_PREFIXES:
        if data.startswith(prefix) or head_stripped.startswith(prefix):
            return None

    for prefix in _DENY_TEXT_PREFIXES:
        if head_lower.startswith(prefix):
            return None

    # WAV / AVI (RIFF container)
    if len(data) >= 12 and data[:4] == b"RIFF":
        riff_type = data[8:12]
        if riff_type == b"WAVE":
            return ".wav"
        if riff_type == b"AVI ":
            return ".avi" if ".avi" in get_allowed_extensions() else None
        return None

    # FLAC
    if data[:4] == b"fLaC":
        return ".flac"

    # Ogg
    if data[:4] == b"OggS":
        return ".ogg"

    # MP3 (ID3 tag or validated MPEG audio frame header)
    if data[:3] == b"ID3" or _is_valid_mpeg_frame_header(data):
        return ".mp3"

    # ISO Base Media File Format (MP4 / M4A / MOV)
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand == b"qt  ":
            return ".mov"
        if brand in (b"M4A ", b"M4B "):
            return ".m4a"
        if brand in _MP4_BRANDS:
            return ".mp4"
        return None

    # EBML (WebM / Matroska)
    if data[:4] == b"\x1a\x45\xdf\xa3":
        ebml_head = data[:128].lower()
        if b"webm" in ebml_head:
            return ".webm"
        if b"matroska" in ebml_head:
            return ".mkv"
        return ".mkv"

    return None


def _is_compatible_extension(canonical_ext: str, declared_ext: str) -> bool:
    """Return True if detected container matches or shares a container family with declared_ext."""
    if canonical_ext == declared_ext:
        return True
    if canonical_ext in _ISO_BMFF_FAMILY and declared_ext in _ISO_BMFF_FAMILY:
        return True
    if canonical_ext in _EBML_FAMILY and declared_ext in _EBML_FAMILY:
        return True
    return False

# Allowed content types for audio/video uploads
ALLOWED_CONTENT_TYPES = {
    "audio/mpeg",
    "audio/mp3",
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/ogg",
    "audio/flac",
    "audio/x-flac",
    "audio/m4a",
    "audio/mp4",
    "audio/webm",
    "audio/aac",
    "video/mp4",
    "video/webm",
    "video/x-matroska",
    "video/ogg",
    "video/quicktime",
    "video/x-msvideo",
    "application/octet-stream",  # Accept generic binary (common for programmatic uploads)
}


def get_allowed_extensions() -> set[str]:
    """Dynamically get allowed extensions from settings."""
    return set(
        ext.strip().lower() for ext in settings.allowed_upload_formats.split(",") if ext.strip()
    )


def get_max_upload_bytes() -> int:
    """Dynamically get max upload bytes from settings."""
    return settings.max_upload_size_mb * 1024 * 1024


async def validate_upload(file: UploadFile) -> bytes:
    """
    Validate an uploaded file and return its content.

    Checks:
    1. Filename exists and has an allowed extension
    2. Content-type is a known audio/video type
    3. File size is within the configured limit

    Returns:
        File content as bytes

    Raises:
        HTTPException(400): Invalid format or missing filename
        HTTPException(413): File too large
    """
    # Check filename exists
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    # Check file extension
    ext = Path(file.filename).suffix.lower()
    allowed_extensions = get_allowed_extensions()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(allowed_extensions))}",
        )

    # Check content type
    content_type = file.content_type or ""
    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        log.warning(
            "upload_content_type_rejected",
            filename=file.filename,
            content_type=content_type,
        )
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{content_type}'. Expected audio or video file.",
        )

    # Stream file in 1MB chunks to check size limit efficiently before accumulating memory
    chunks = []
    total_size = 0
    max_upload_bytes = get_max_upload_bytes()
    chunk_size = 1024 * 1024  # 1MB chunk

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large ({total_size / 1024 / 1024:.1f}MB). Maximum: {settings.max_upload_size_mb}MB",
            )
        chunks.append(chunk)

    content = b"".join(chunks)

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    canonical_ext = detect_canonical_extension(content, declared_ext=ext)
    if canonical_ext is None or not _is_compatible_extension(canonical_ext, ext):
        log.warning(
            "upload_magic_bytes_rejected",
            filename=file.filename,
            declared_ext=ext,
            detected_ext=canonical_ext,
        )
        raise HTTPException(
            status_code=400,
            detail="Invalid or spoofed media file signature",
        )

    log.info(
        "upload_validated",
        filename=file.filename,
        size_bytes=len(content),
        content_type=content_type,
        canonical_ext=canonical_ext,
    )

    return content
