"""
Fail-closed API key authentication middleware, startup security guard,
and constant-time principal resolution.
"""

import hmac
import json
import secrets
import threading
from dataclasses import dataclass
from typing import Literal

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from api.middleware.rate_limit import auth_failure_limiter
from vaaniflow.config import Settings, settings
from vaaniflow.utils.logging import redact_sensitive_text

log = structlog.get_logger(__name__)

# Exact paths that bypass authentication (no prefix exemptions)
AUTH_EXEMPT_EXACT: frozenset[str] = frozenset({"/", "/ui", "/favicon.ico", "/health", "/health/"})
AUTH_EXEMPT_PREFIXES: tuple[str, ...] = ()
SCRAPE_TOKEN_PATHS: frozenset[str] = frozenset({"/metrics", "/health/ready"})

_ephemeral_dev_key: str | None = None
_ephemeral_lock = threading.Lock()


@dataclass(frozen=True)
class AuthPrincipal:
    """Authenticated caller identity attached to request.state.principal."""

    user_id: str
    tenant_id: str
    auth_method: Literal["api_key", "ephemeral_dev", "oidc", "scrape_token"]
    is_admin: bool = False


def _parse_multi_api_keys(raw_api_keys: object) -> list[tuple[str, AuthPrincipal]]:
    """
    Parse VAANIFLOW_API_KEYS from JSON object (`{"user_id": "secret"}` or
    `{"user_id@tenant_id": "secret"}`) or comma-separated `user_id:tenant_id:secret`.
    """
    if not isinstance(raw_api_keys, str) or not raw_api_keys.strip():
        return []

    stripped = raw_api_keys.strip()
    entries: list[tuple[str, AuthPrincipal]] = []

    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            log.warning("invalid_vaaniflow_api_keys_json")
            return []
        if isinstance(parsed, dict):
            for identity, secret in parsed.items():
                if not isinstance(identity, str) or not isinstance(secret, str):
                    continue
                if not identity.strip() or not secret.strip():
                    continue
                if "@" in identity:
                    user_id, _, tenant_id = identity.partition("@")
                    user_id = user_id.strip()
                    tenant_id = tenant_id.strip() or user_id
                else:
                    user_id = identity.strip()
                    tenant_id = user_id
                if user_id and tenant_id:
                    entries.append(
                        (
                            secret,
                            AuthPrincipal(
                                user_id=user_id,
                                tenant_id=tenant_id,
                                auth_method="api_key",
                                is_admin=False,
                            ),
                        )
                    )
        return entries

    for raw_entry in stripped.split(","):
        parts = raw_entry.strip().split(":", 2)
        if len(parts) == 3:
            user_id = parts[0].strip()
            tenant_id = parts[1].strip()
            secret = parts[2]
            if user_id and tenant_id and secret.strip():
                entries.append(
                    (
                        secret,
                        AuthPrincipal(
                            user_id=user_id,
                            tenant_id=tenant_id,
                            auth_method="api_key",
                            is_admin=False,
                        ),
                    )
                )

    return entries


def _has_configured_auth(app_settings: Settings) -> bool:
    api_key = getattr(app_settings, "api_key", "")
    api_keys = getattr(app_settings, "api_keys", "")
    oidc_issuer = getattr(app_settings, "oidc_issuer", "")
    return bool(
        (isinstance(api_key, str) and api_key.strip())
        or (isinstance(oidc_issuer, str) and oidc_issuer.strip())
        or _parse_multi_api_keys(api_keys)
    )


def _is_development_env(app_settings: Settings) -> bool:
    env = getattr(app_settings, "environment", "development")
    return isinstance(env, str) and env.strip().lower() == "development"


def get_or_create_ephemeral_dev_key(app_settings: Settings | None = None) -> str:
    """
    Generate or return the process-scoped ephemeral CSPRNG dev API key.
    Only valid in development mode when no explicit auth credentials are configured.
    """
    global _ephemeral_dev_key
    cfg = app_settings if app_settings is not None else settings
    if not _is_development_env(cfg) or _has_configured_auth(cfg):
        raise RuntimeError("Ephemeral dev API key is only available in development without configured auth")
    with _ephemeral_lock:
        if _ephemeral_dev_key is None:
            _ephemeral_dev_key = secrets.token_urlsafe(32)
        return _ephemeral_dev_key


def reset_ephemeral_dev_key() -> None:
    """Clear the cached ephemeral dev API key (primarily for tests)."""
    global _ephemeral_dev_key
    with _ephemeral_lock:
        _ephemeral_dev_key = None


def validate_startup_security(app_settings: Settings) -> None:
    """
    Enforce fail-closed startup security invariants.
    Non-development environments require configured auth and non-wildcard CORS.
    Development without configured auth initializes an ephemeral CSPRNG token.
    """
    has_auth = _has_configured_auth(app_settings)
    if not _is_development_env(app_settings):
        if not has_auth:
            raise RuntimeError(
                "Startup aborted: non-development environment requires VAANIFLOW_API_KEY, "
                "VAANIFLOW_API_KEYS, or OIDC_ISSUER to be configured."
            )
        cors_raw = getattr(app_settings, "cors_origins", "")
        cors_list = [o.strip() for o in cors_raw.split(",") if o.strip()] if isinstance(cors_raw, str) else []
        if (isinstance(cors_raw, str) and cors_raw.strip() == "*") or "*" in cors_list:
            raise RuntimeError("Startup aborted: wildcard CORS_ORIGINS='*' is forbidden outside development.")
    else:
        if not has_auth:
            get_or_create_ephemeral_dev_key(app_settings)
            log.warning(
                "dev_ephemeral_api_key_generated",
                message=(
                    "No VAANIFLOW_API_KEY configured in development; generated ephemeral session key for this process."
                ),
            )


def _collect_valid_api_keys(cfg: Settings) -> list[tuple[str, AuthPrincipal]]:
    """Collect all currently valid API key secrets and their corresponding principals."""
    candidates: list[tuple[str, AuthPrincipal]] = []

    primary_key = getattr(cfg, "api_key", "")
    if isinstance(primary_key, str) and primary_key.strip():
        candidates.append(
            (
                primary_key,
                AuthPrincipal(
                    user_id="local_admin",
                    tenant_id="local",
                    auth_method="api_key",
                    is_admin=True,
                ),
            )
        )

    candidates.extend(_parse_multi_api_keys(getattr(cfg, "api_keys", "")))

    if _is_development_env(cfg) and not _has_configured_auth(cfg):
        candidates.append(
            (
                get_or_create_ephemeral_dev_key(cfg),
                AuthPrincipal(
                    user_id="local_admin",
                    tenant_id="local",
                    auth_method="ephemeral_dev",
                    is_admin=True,
                ),
            )
        )

    return candidates


def _match_api_key(provided_key: str, cfg: Settings) -> AuthPrincipal | None:
    """Constant-time verification across all configured API key entries."""
    candidates = _collect_valid_api_keys(cfg)
    if not provided_key or not candidates:
        return None

    provided_bytes = provided_key.encode("utf-8")
    matched: AuthPrincipal | None = None
    for expected_secret, principal in candidates:
        if hmac.compare_digest(provided_bytes, expected_secret.encode("utf-8")):
            matched = principal
    return matched


def _extract_scrape_token(request: Request) -> str:
    """Extract scrape token from X-Metrics-Token or Authorization: Bearer <token>."""
    metrics_header = request.headers.get("X-Metrics-Token", "")
    if metrics_header:
        return metrics_header
    auth_header = request.headers.get("Authorization", "")
    if len(auth_header) > 7 and auth_header[:7].lower() == "bearer ":
        return auth_header[7:].strip()
    return ""


def _match_scrape_token(request: Request, cfg: Settings) -> AuthPrincipal | None:
    """Constant-time verification of METRICS_SCRAPE_TOKEN."""
    expected = getattr(cfg, "metrics_scrape_token", "")
    if not isinstance(expected, str) or not expected.strip():
        return None
    provided = _extract_scrape_token(request)
    if not provided:
        return None
    if hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        return AuthPrincipal(
            user_id="metrics_scraper",
            tenant_id="system",
            auth_method="scrape_token",
            is_admin=False,
        )
    return None


async def _match_prefixed_db_api_key(request: Request, provided_key: str, cfg: Settings) -> AuthPrincipal | None:
    """Verify a prefixed `vf_<env>_<key_id>_<secret>` API key against hashed `api_keys` DB rows."""
    import hashlib
    from datetime import datetime, timezone

    from sqlalchemy import select

    from vaaniflow.crypto.api_keys import parse_api_key, verify_api_key_digest
    from vaaniflow.db.models import ApiKeyRow

    parsed = parse_api_key(provided_key)
    if parsed is None:
        return None
    container = getattr(request.app.state, "container", None)
    db_manager = getattr(container, "db_manager", None) if container is not None else None
    if db_manager is None:
        return None
    if cfg.api_key_pepper.strip():
        pepper = cfg.api_key_pepper.strip().encode("utf-8")
    elif cfg.api_key.strip():
        pepper = hashlib.sha256(f"vaaniflow-apikey-pepper:{cfg.api_key.strip()}".encode("utf-8")).digest()
    else:
        pepper = b"vaaniflow-dev-apikey-pepper"

    try:
        async with db_manager.session_factory() as session:
            row = (
                await session.execute(select(ApiKeyRow).where(ApiKeyRow.key_id == parsed.key_id))
            ).scalar_one_or_none()
    except Exception:
        return None
    if row is None or row.revoked_at is not None:
        return None
    if row.expires_at is not None:
        exp = row.expires_at if row.expires_at.tzinfo is not None else row.expires_at.replace(tzinfo=timezone.utc)
        if exp <= datetime.now(timezone.utc):
            return None
    if not verify_api_key_digest(provided_key, row.token_hash, pepper):
        return None
    return AuthPrincipal(
        user_id=row.user_id,
        tenant_id=row.tenant_id,
        auth_method="api_key",
        is_admin=bool(row.is_admin),
    )


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    """Fail-closed constant-time API key authentication middleware."""

    def __init__(self, app, app_settings: Settings | None = None) -> None:
        super().__init__(app)
        self._app_settings = app_settings

    async def dispatch(self, request: Request, call_next):
        cfg = self._app_settings if self._app_settings is not None else settings
        path = request.url.path
        if path in AUTH_EXEMPT_EXACT:
            return await call_next(request)

        provided_key = request.headers.get("X-API-Key", "")
        principal = _match_api_key(provided_key, cfg)

        if principal is None and provided_key.startswith("vf_"):
            principal = await _match_prefixed_db_api_key(request, provided_key, cfg)

        if principal is None and path in SCRAPE_TOKEN_PATHS:
            principal = _match_scrape_token(request, cfg)

        if principal is None:
            client_ip = request.client.host if request.client else "unknown"
            failure_limit = getattr(cfg, "rate_limit_auth_failures_per_minute", 20)
            if not isinstance(failure_limit, int):
                failure_limit = 20

            allowed, retry_after = auth_failure_limiter.check_and_consume(
                key=client_ip,
                limit=failure_limit,
                window_seconds=60.0,
            )
            log.warning(
                "auth_failed",
                path=redact_sensitive_text(path),
                client=client_ip,
                rate_limited=not allowed,
            )
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many authentication failures"},
                    headers={"Retry-After": str(retry_after)},
                )
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

        request.state.principal = principal
        return await call_next(request)
