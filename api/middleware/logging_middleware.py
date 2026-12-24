"""
Request/Response structured logging middleware.
Logs every HTTP request with method, path, status, and duration,
scrubbing any sensitive values before emitting logs.
"""

import time

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from vaaniflow.utils.logging import redact_sensitive_text

log = structlog.get_logger(__name__)


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that logs every request/response with structured fields.
    Adds request timing measurement and scrubs sensitive values.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        start_time = time.perf_counter()

        method = request.method
        path = redact_sensitive_text(request.url.path)
        client_ip = request.client.host if request.client else "unknown"

        log.info(
            "http_request_started",
            method=method,
            path=path,
            client_ip=client_ip,
        )

        try:
            response = await call_next(request)
            duration_ms = (time.perf_counter() - start_time) * 1000

            log.info(
                "http_request_completed",
                method=method,
                path=path,
                status_code=response.status_code,
                duration_ms=round(duration_ms, 2),
            )

            response.headers["X-Process-Time-Ms"] = str(round(duration_ms, 2))
            return response

        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000
            log.error(
                "http_request_failed",
                method=method,
                path=path,
                error_type=type(e).__name__,
                error=redact_sensitive_text(str(e)),
                duration_ms=round(duration_ms, 2),
            )
            raise
