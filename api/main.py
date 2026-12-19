"""
FastAPI application with hardened ingress, fail-closed auth, and lifespan management.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse

from api.middleware.auth_middleware import APIKeyAuthMiddleware, validate_startup_security
from api.middleware.logging_middleware import LoggingMiddleware
from api.middleware.security_headers import SecurityHeadersMiddleware, apply_security_headers
from api.routes import health, jobs, metrics, stats, voices
from vaaniflow.config import Settings, settings
from vaaniflow.utils.logging import redact_sensitive_text, setup_logging

log = structlog.get_logger(__name__)

UI_INDEX_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"


def _build_lifespan(app_settings: Settings | None = None):
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        """Startup and shutdown lifecycle management."""
        cfg = app_settings if app_settings is not None else settings
        setup_logging(cfg.log_level)
        validate_startup_security(cfg)
        log.info("vaaniflow_starting", version="2.0.0", env=cfg.environment)
        try:
            yield
        finally:
            log.info("vaaniflow_shutting_down")
            from api import dependencies

            for name, resource in (
                ("jobs.pipeline", jobs.pipeline),
                ("jobs.job_repo", jobs.job_repo),
                ("dependencies._pipeline", dependencies._pipeline),
                ("dependencies._cache", dependencies._cache),
            ):
                if resource is not None:
                    try:
                        await resource.close()
                    except Exception as e:
                        log.warning(
                            "shutdown_close_failed",
                            resource=name,
                            error=redact_sensitive_text(str(e)),
                        )
            dependencies._pipeline = None
            dependencies._cache = None

    return _lifespan


lifespan = _build_lifespan()


def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    cfg = app_settings if app_settings is not None else settings
    is_prod = cfg.environment.strip().lower() != "development"

    application = FastAPI(
        title="VaaniFlow",
        description="Multilingual async dubbing pipeline API — supports 11 Indian languages",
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
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Request-ID"],
    )
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    application.add_middleware(SecurityHeadersMiddleware, app_settings=app_settings)

    application.include_router(health.router, prefix="/health", tags=["health"])
    application.include_router(jobs.router, prefix="/jobs", tags=["jobs"])
    application.include_router(voices.router, prefix="/voices", tags=["voices"])
    application.include_router(metrics.router, tags=["observability"])
    application.include_router(stats.router, tags=["cost-optimization"])

    @application.get("/", include_in_schema=False)
    @application.get("/ui", include_in_schema=False)
    async def serve_ui():
        """Serve single-page HTML web interface."""
        if UI_INDEX_PATH.exists():
            return FileResponse(str(UI_INDEX_PATH))
        return JSONResponse({"message": "VaaniFlow API v2.0.0. UI not found."})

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
