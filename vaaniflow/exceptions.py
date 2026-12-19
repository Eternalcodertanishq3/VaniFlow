"""
Custom exception hierarchy for VaaniFlow.
Sarvam specifically wants engineers who distinguish between
different failure types — rate limits vs auth errors vs server failures.
Every external API call must raise the right exception type.
"""

import re

from vaaniflow.utils.logging import redact_sensitive_text

_TRACEBACK_BLOCK_RE = re.compile(
    r"Traceback\s*\(most recent call last\):(?:\r?\n[ \t]+.*)*",
    re.IGNORECASE,
)
_TRACEBACK_WORD_RE = re.compile(r"Traceback", re.IGNORECASE)
_FILE_URI_RE = re.compile(r"file://[^\s'\"<>|]+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))[^\s'\"<>|]*")
_UNIX_PATH_RE = re.compile(
    r"(?<![:/A-Za-z0-9_])/(?:tmp|var|app|home|Users|etc|opt|usr|mnt|root)(?:/[^\s'\"<>|]*)?"
)


def _scrub_error_text(text: str) -> str:
    """Strip stack traces, local filesystem paths, and secret patterns from text."""
    cleaned = _TRACEBACK_BLOCK_RE.sub("", text)
    cleaned = _TRACEBACK_WORD_RE.sub("", cleaned)
    cleaned = redact_sensitive_text(cleaned)
    cleaned = _FILE_URI_RE.sub("[path]", cleaned)
    cleaned = _WIN_PATH_RE.sub("[path]", cleaned)
    cleaned = _UNIX_PATH_RE.sub("[path]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class VaaniFlowError(Exception):
    """Base exception for all VaaniFlow errors."""

    pass


# Provider errors — these are what retry logic acts on
class ProviderError(VaaniFlowError):
    """Base class for all provider failures."""

    def __init__(self, provider: str, message: str):
        self.provider = provider
        super().__init__(f"[{provider}] {message}")


class RateLimitError(ProviderError):
    """HTTP 429 — provider is throttling us. Retry with backoff."""

    pass


class AuthenticationError(ProviderError):
    """HTTP 401/403 — bad API key. Do NOT retry, fail immediately."""

    pass


class ProviderServerError(ProviderError):
    """HTTP 500/502/503 — provider is down. Retry with backoff."""

    pass


class ProviderTimeoutError(ProviderError):
    """Request timed out. Retry once, then fall back to alternate provider."""

    pass


class ProviderUnavailableError(ProviderError):
    """Provider is completely unavailable. Use fallback immediately."""

    pass


# Pipeline errors
class PipelineError(VaaniFlowError):
    """Pipeline orchestration failed."""

    pass


class TranscriptionError(PipelineError):
    pass


class TranslationError(PipelineError):
    pass


class TTSError(PipelineError):
    pass


class AudioProcessingError(PipelineError):
    pass


class AudioStitchingError(AudioProcessingError):
    pass


# Config errors
class ConfigurationError(VaaniFlowError):
    """Invalid configuration provided."""

    pass


def sanitize_user_error(exc: Exception | str, stage: str | None = None) -> str:
    """Return a safe, user-facing error message without stack traces, paths, or secrets."""
    if isinstance(exc, AuthenticationError):
        return "Upstream provider authentication failed"
    if isinstance(exc, RateLimitError):
        return "Upstream provider rate limit exceeded"
    if isinstance(exc, ProviderTimeoutError):
        return "Upstream provider request timed out"
    if isinstance(exc, (ProviderServerError, ProviderUnavailableError)):
        return "Upstream provider temporarily unavailable"
    if isinstance(exc, ConfigurationError):
        reason = _scrub_error_text(str(exc))
        return reason or "Invalid configuration"
    if isinstance(exc, (AudioStitchingError, AudioProcessingError)):
        return "Media processing failed"
    if isinstance(exc, TranscriptionError):
        return "Speech transcription failed"
    if isinstance(exc, TranslationError):
        return "Translation failed"
    if isinstance(exc, TTSError):
        return "Speech synthesis failed"

    if isinstance(exc, str):
        scrubbed = _scrub_error_text(exc)
        if scrubbed:
            return scrubbed

    if stage:
        safe_stage = _scrub_error_text(stage)
        if safe_stage:
            return f"Dubbing pipeline failed at stage '{safe_stage}'"
    return "Dubbing pipeline failed"
