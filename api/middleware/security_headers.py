"""
Security response headers middleware (CSP, X-Frame-Options, nosniff, HSTS, etc.).
"""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from vaaniflow.config import Settings, settings

_UI_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "font-src 'self' data:; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

_API_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


def apply_security_headers(
    request: Request,
    response: Response,
    app_settings: Settings | None = None,
) -> Response:
    """Apply baseline HTTP security headers to a response."""
    cfg = app_settings if app_settings is not None else settings

    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"

    if request.url.path in ("/", "/ui"):
        response.headers["Content-Security-Policy"] = _UI_CSP
    else:
        response.headers["Content-Security-Policy"] = _API_CSP

    forwarded_proto = request.headers.get("x-forwarded-proto", "").lower()
    is_https = request.url.scheme == "https" or forwarded_proto == "https"
    env = getattr(cfg, "environment", "")
    is_prod = isinstance(env, str) and env.strip().lower() == "production"
    if is_https or is_prod:
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"

    return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline HTTP security headers to every response."""

    def __init__(self, app, app_settings: Settings | None = None) -> None:
        super().__init__(app)
        self._app_settings = app_settings

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        return apply_security_headers(request, response, self._app_settings)
