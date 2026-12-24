"""
FastAPI application with hardened ingress, fail-closed auth, and lifespan management.
"""

import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from api.middleware.auth_middleware import APIKeyAuthMiddleware, validate_startup_security
from api.middleware.logging_middleware import LoggingMiddleware
from api.middleware.security_headers import SecurityHeadersMiddleware, apply_security_headers
from api.routes import compliance, health, jobs, metrics, models, stats, voices
from vaaniflow.config import Settings, apply_offline_env_guards, settings
from vaaniflow.utils.logging import redact_sensitive_text, setup_logging

log = structlog.get_logger(__name__)

UI_INDEX_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"
FRONTEND_DIST_INDEX_PATH = Path(__file__).resolve().parent.parent / "frontend" / "dist" / "index.html"

_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    "<defs>"
    '<radialGradient id="g" cx="32%" cy="28%" r="72%">'
    '<stop offset="0%" stop-color="#8B7FF0"/>'
    '<stop offset="100%" stop-color="#4F46E5"/>'
    "</radialGradient>"
    "</defs>"
    '<circle cx="16" cy="16" r="15" fill="url(#g)"/>'
    '<circle cx="11" cy="10" r="3.5" fill="#fff" fill-opacity="0.55"/>'
    "</svg>"
)


def _build_lifespan(app_settings: Settings | None = None):
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        """Startup and shutdown lifecycle management with composition root."""
        from api.dependencies import build_app_container

        cfg = app_settings if app_settings is not None else settings
        setup_logging(cfg.log_level)
        apply_offline_env_guards(cfg)
        validate_startup_security(cfg)
        container = build_app_container(cfg)
        await container.init()
        app.state.settings = cfg
        app.state.container = container
        log.info(
            "vaaniflow_starting",
            version="2.0.0",
            env=cfg.environment,
            storage_backend="sqlite" if container.db_manager.is_sqlite else "postgres",
        )
        try:
            yield
        finally:
            log.info("vaaniflow_shutting_down")
            await container.close()
            app.state.container = None

    return _lifespan


lifespan = _build_lifespan()


def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    cfg = app_settings if app_settings is not None else settings
    is_prod = cfg.environment.strip().lower() != "development"

    application = FastAPI(
        title="VaaniFlow",
        description="Multilingual async dubbing pipeline API — supports 10 Indian languages + English",
        version="2.0.0",
        lifespan=_build_lifespan(app_settings),
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )

    allowed_hosts = [h.strip() for h in cfg.allowed_hosts.split(",") if h.strip()]
    cors_origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]

    # Starlette add_middleware() wraps LIFO (first added = innermost, last added = outermost).
    # Order: SecurityHeaders(TrustedHost(CORS(Logging(APIKeyAuth(router)))))
    application.add_middleware(APIKeyAuthMiddleware, app_settings=app_settings)
    application.add_middleware(LoggingMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"],
    )
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    application.add_middleware(SecurityHeadersMiddleware, app_settings=app_settings)

    application.include_router(health.router, prefix="/health", tags=["health"])
    application.include_router(jobs.router, prefix="/jobs", tags=["jobs"])
    application.include_router(voices.router, prefix="/voices", tags=["voices"])
    application.include_router(models.router, tags=["models-and-config"])
    application.include_router(compliance.router, tags=["compliance-and-provenance"])
    application.include_router(metrics.router, tags=["observability"])
    application.include_router(stats.router, tags=["cost-optimization"])

    @application.get("/", include_in_schema=False)
    @application.get("/ui", include_in_schema=False)
    async def serve_ui():
        """Serve the offline-ready VaaniFlow Workstation SPA (fallback to legacy single-file UI)."""
        if FRONTEND_DIST_INDEX_PATH.exists():
            return FileResponse(str(FRONTEND_DIST_INDEX_PATH))
        if UI_INDEX_PATH.exists():
            return FileResponse(str(UI_INDEX_PATH))
        return JSONResponse({"message": "VaaniFlow API v2.0.0. UI not found."})

    @application.get("/favicon.ico", include_in_schema=False)
    async def serve_favicon():
        """Serve inline SVG favicon matching the VaaniFlow brand mark."""
        return Response(
            content=_FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        def _sanitize(val: Any) -> Any:
            if isinstance(val, float) and not math.isfinite(val):
                return str(val)
            if isinstance(val, dict):
                return {k: _sanitize(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [_sanitize(v) for v in val]
            return val

        sanitized_errors = _sanitize(jsonable_encoder(exc.errors()))
        resp = JSONResponse(status_code=422, content={"detail": sanitized_errors})
        return apply_security_headers(request, resp, app_settings)

    @application.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        if isinstance(exc, HTTPException):
            resp = JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
                headers=getattr(exc, "headers", None),
            )
            return apply_security_headers(request, resp, app_settings)

        log.error(
            "unhandled_exception",
            error_type=type(exc).__name__,
            error=redact_sensitive_text(str(exc)),
            path=redact_sensitive_text(request.url.path),
        )
        resp = JSONResponse(status_code=500, content={"detail": "Internal server error"})
        return apply_security_headers(request, resp, app_settings)

    return application


app = create_app()
