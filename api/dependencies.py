"""
FastAPI dependency injection.
Provides pipeline, cache, settings, and authenticated principal as injectable dependencies.
"""

from fastapi import HTTPException, Request

from api.middleware.auth_middleware import AuthPrincipal
from vaaniflow.cache.redis_cache import TranslationCache
from vaaniflow.config import Settings, settings
from vaaniflow.pipeline import VaaniFlowPipeline

# Singleton pipeline instance
_pipeline: VaaniFlowPipeline | None = None
_cache: TranslationCache | None = None


def get_settings() -> Settings:
    """Dependency: inject application settings."""
    return settings


def get_current_principal(request: Request) -> AuthPrincipal:
    """Dependency: return authenticated principal from request state."""
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, AuthPrincipal):
        raise HTTPException(status_code=401, detail="Authentication required")
    return principal


def get_pipeline() -> VaaniFlowPipeline:
    """Dependency: inject the dubbing pipeline (singleton)."""
    global _pipeline
    if _pipeline is None:
        _pipeline = VaaniFlowPipeline()
    return _pipeline


def get_cache() -> TranslationCache:
    """Dependency: inject the translation cache (singleton)."""
    global _cache
    if _cache is None:
        _cache = TranslationCache()
    return _cache
