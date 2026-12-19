"""
Structured logging with structlog.
Every log event must be JSON-serializable with consistent fields.
Includes secret redaction for URLs, query parameters, headers, provider keys,
and configured credentials.
"""

import io
import json
import logging
import re
import sys
from typing import Any, TextIO

import structlog
from structlog.types import EventDict, ExcInfo, Processor, WrappedLogger

from vaaniflow.config import settings

_URL_CREDENTIALS_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^:/@\s]*):([^\s/?\"<>]+)@([^\s/?#\"<>]+)"
)
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|token|access_token|secret|password)=)[^&\s'\"]+",
    re.IGNORECASE,
)
_BEARER_TOKEN_RE = re.compile(
    r"(Bearer\s+)[A-Za-z0-9._~+/=-]+",
    re.IGNORECASE,
)
_PROVIDER_PREFIX_RES = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"sk_[A-Za-z0-9_-]{16,}"),
)

_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "token",
    "authorization",
    "credential",
    "x-api-key",
    "x-goog-api-key",
    "xi-api-key",
    "api-subscription-key",
)

_CONFIGURED_SECRET_FIELDS = (
    "api_key",
    "sarvam_api_key",
    "elevenlabs_api_key",
    "google_translate_api_key",
    "assemblyai_api_key",
    "metrics_scrape_token",
    "cache_key_pepper",
)


def _iter_configured_secrets() -> list[str]:
    """Collect configured literal secrets (length >= 6), longest first."""
    secrets: set[str] = set()
    for field in _CONFIGURED_SECRET_FIELDS:
        val = getattr(settings, field, "")
        if isinstance(val, str) and len(val) >= 6:
            secrets.add(val)

    raw_api_keys = getattr(settings, "api_keys", "")
    if isinstance(raw_api_keys, str) and raw_api_keys.strip():
        stripped = raw_api_keys.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    for v in parsed.values():
                        if isinstance(v, str) and len(v) >= 6:
                            secrets.add(v)
            except Exception:
                pass
        else:
            for entry in stripped.split(","):
                parts = entry.strip().split(":", 2)
                if len(parts) == 3 and len(parts[2]) >= 6:
                    secrets.add(parts[2])

    return sorted(secrets, key=len, reverse=True)


def redact_sensitive_text(text: str) -> str:
    """Scrub URL credentials, secret query params, Bearer tokens, and configured secrets."""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return text

    scrubbed = _URL_CREDENTIALS_RE.sub(r"\1***:***@\4", text)
    scrubbed = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", scrubbed)
    for pattern in _PROVIDER_PREFIX_RES:
        scrubbed = pattern.sub("[REDACTED]", scrubbed)

    for secret in _iter_configured_secrets():
        if secret in scrubbed:
            scrubbed = scrubbed.replace(secret, "[REDACTED]")

    return scrubbed


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in _SENSITIVE_KEY_PARTS)


def _scrub_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if isinstance(k, str) and _is_sensitive_key(k) else _scrub_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_value(item) for item in value)
    if isinstance(value, BaseException):
        return redact_sensitive_text(f"{type(value).__name__}: {value}")
    return value


def redact_secrets(
    logger: WrappedLogger, method: str, event_dict: EventDict
) -> EventDict:
    """Structlog processor that recursively scrubs sensitive values and keys."""
    for key in list(event_dict.keys()):
        if key == "exc_info" and not isinstance(event_dict[key], str):
            continue
        if isinstance(key, str) and _is_sensitive_key(key):
            event_dict[key] = "[REDACTED]"
        else:
            event_dict[key] = _scrub_value(event_dict[key])
    return event_dict


def _redacting_console_exception_formatter(sio: TextIO, exc_info: ExcInfo) -> None:
    """Format console exceptions and scrub secrets before writing to output."""
    buf = io.StringIO()
    structlog.dev.plain_traceback(buf, exc_info)
    sio.write(redact_sensitive_text(buf.getvalue()))


def add_job_context(logger: WrappedLogger, method: str, event_dict: EventDict) -> EventDict:
    """Add standard job context to every log event."""
    return event_dict


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configure structlog for production JSON logging with secret redaction.
    Every log event includes: timestamp, level, logger, event, + context fields.
    """
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if sys.stderr.isatty():
        # Development: pretty colored output with redacted exceptions & fields
        processors = shared_processors + [
            redact_secrets,
            structlog.dev.ConsoleRenderer(
                colors=True,
                exception_formatter=_redacting_console_exception_formatter,
            ),
        ]
    else:
        # Production: JSON output for log aggregators; redact after dict_tracebacks
        processors = shared_processors + [
            structlog.processors.dict_tracebacks,
            redact_secrets,
            structlog.processors.JSONRenderer(),
        ]

    level = getattr(logging, log_level.upper(), logging.INFO) if isinstance(log_level, str) else log_level

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
