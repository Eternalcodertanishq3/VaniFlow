"""
Unit tests for fail-closed API key authentication middleware and startup security guard.
"""

from unittest.mock import patch

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from api.middleware.auth_middleware import (
    AUTH_EXEMPT_EXACT,
    AUTH_EXEMPT_PREFIXES,
    APIKeyAuthMiddleware,
    AuthPrincipal,
    get_or_create_ephemeral_dev_key,
    reset_ephemeral_dev_key,
    validate_startup_security,
)
from api.middleware.rate_limit import auth_failure_limiter
from vaaniflow.config import Settings, settings


async def hello(request):
    principal = getattr(request.state, "principal", None)
    return JSONResponse(
        {
            "message": "ok",
            "user_id": principal.user_id if principal else None,
            "tenant_id": principal.tenant_id if principal else None,
            "auth_method": principal.auth_method if principal else None,
            "is_admin": principal.is_admin if principal else None,
        }
    )


async def health(request):
    return JSONResponse({"status": "ok"})


async def metrics(request):
    principal = getattr(request.state, "principal", None)
    return JSONResponse(
        {
            "metrics": "ok",
            "auth_method": principal.auth_method if principal else None,
        }
    )


def create_test_app() -> Starlette:
    app = Starlette(
        routes=[
            Route("/", hello),
            Route("/ui", hello),
            Route("/api/test", hello),
            Route("/health", health),
            Route("/health/", health),
            Route("/health/ready", health),
            Route("/metrics", metrics),
        ]
    )
    app.add_middleware(APIKeyAuthMiddleware)
    return app


class TestAPIKeyAuth:
    """Tests for fail-closed API key authentication middleware."""

    def test_auth_exempt_rules_have_no_prefix_bypass(self):
        assert AUTH_EXEMPT_PREFIXES == ()
        assert AUTH_EXEMPT_EXACT == frozenset({"/", "/ui", "/favicon.ico", "/health", "/health/"})

    def test_fail_closed_in_dev_when_no_key_configured(self, monkeypatch):
        """Empty VAANIFLOW_API_KEY in development still rejects unauthenticated requests."""
        monkeypatch.setattr(settings, "environment", "development")
        monkeypatch.setattr(settings, "api_key", "")
        monkeypatch.setattr(settings, "api_keys", "")
        monkeypatch.setattr(settings, "oidc_issuer", "")
        reset_ephemeral_dev_key()

        client = TestClient(create_test_app())
        unauth = client.get("/api/test")
        assert unauth.status_code == 401
        assert "Invalid or missing API key" in unauth.json()["detail"]

        ephemeral_key = get_or_create_ephemeral_dev_key()
        assert len(ephemeral_key) >= 32
        authed = client.get("/api/test", headers={"X-API-Key": ephemeral_key})
        assert authed.status_code == 200
        assert authed.json()["auth_method"] == "ephemeral_dev"
        assert authed.json()["user_id"] == "local_admin"
        assert authed.json()["is_admin"] is True

        # Setting a real api_key immediately invalidates the ephemeral dev key
        monkeypatch.setattr(settings, "api_key", "explicit-secret-key")
        revoked = client.get("/api/test", headers={"X-API-Key": ephemeral_key})
        assert revoked.status_code == 401

    def test_auth_rejects_missing_and_wrong_key(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "test-secret-key")
        monkeypatch.setattr(settings, "api_keys", "")
        client = TestClient(create_test_app())

        missing = client.get("/api/test")
        assert missing.status_code == 401
        assert "Invalid or missing API key" in missing.json()["detail"]

        wrong = client.get("/api/test", headers={"X-API-Key": "wrong-key"})
        assert wrong.status_code == 401

    def test_auth_uses_constant_time_hmac_compare_digest(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "test-secret-key")
        monkeypatch.setattr(settings, "api_keys", "")
        client = TestClient(create_test_app())

        with patch(
            "api.middleware.auth_middleware.hmac.compare_digest", return_value=True
        ) as mock_cmp:
            resp = client.get("/api/test", headers={"X-API-Key": "test-secret-key"})
            assert resp.status_code == 200
            assert mock_cmp.called

    def test_auth_accepts_primary_key_and_multi_keys(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "primary-admin-key")
        monkeypatch.setattr(
            settings,
            "api_keys",
            '{"alice@acme": "alice-secret", "bob": "bob-secret"}',
        )
        client = TestClient(create_test_app())

        admin_resp = client.get("/api/test", headers={"X-API-Key": "primary-admin-key"})
        assert admin_resp.status_code == 200
        assert admin_resp.json()["user_id"] == "local_admin"
        assert admin_resp.json()["tenant_id"] == "local"
        assert admin_resp.json()["is_admin"] is True

        alice_resp = client.get("/api/test", headers={"X-API-Key": "alice-secret"})
        assert alice_resp.status_code == 200
        assert alice_resp.json()["user_id"] == "alice"
        assert alice_resp.json()["tenant_id"] == "acme"
        assert alice_resp.json()["is_admin"] is False

        bob_resp = client.get("/api/test", headers={"X-API-Key": "bob-secret"})
        assert bob_resp.status_code == 200
        assert bob_resp.json()["user_id"] == "bob"
        assert bob_resp.json()["tenant_id"] == "bob"
        assert bob_resp.json()["is_admin"] is False

    def test_comma_separated_multi_keys(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "")
        monkeypatch.setattr(settings, "api_keys", "carol:gamma:carol-secret,dave:delta:dave-secret")
        client = TestClient(create_test_app())

        resp = client.get("/api/test", headers={"X-API-Key": "carol-secret"})
        assert resp.status_code == 200
        assert resp.json()["user_id"] == "carol"
        assert resp.json()["tenant_id"] == "gamma"

    def test_public_liveness_and_ui_exempt_but_ready_and_metrics_gated(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "test-secret-key")
        monkeypatch.setattr(settings, "metrics_scrape_token", "prom-scrape-secret")
        client = TestClient(create_test_app())

        for public_path in ("/", "/ui", "/health", "/health/"):
            assert client.get(public_path).status_code == 200

        # /health/ready and /metrics require auth
        assert client.get("/health/ready").status_code == 401
        assert client.get("/metrics").status_code == 401

        # Valid X-API-Key passes both
        assert client.get("/health/ready", headers={"X-API-Key": "test-secret-key"}).status_code == 200
        assert client.get("/metrics", headers={"X-API-Key": "test-secret-key"}).status_code == 200

        # Valid METRICS_SCRAPE_TOKEN via X-Metrics-Token or Bearer passes both
        r1 = client.get("/metrics", headers={"X-Metrics-Token": "prom-scrape-secret"})
        assert r1.status_code == 200
        assert r1.json()["auth_method"] == "scrape_token"

        r2 = client.get(
            "/health/ready",
            headers={"Authorization": "Bearer prom-scrape-secret"},
        )
        assert r2.status_code == 200

        # Invalid scrape token rejected
        assert client.get("/metrics", headers={"X-Metrics-Token": "wrong"}).status_code == 401

    def test_auth_failure_rate_limit_enforced(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "test-secret-key")
        monkeypatch.setattr(settings, "rate_limit_auth_failures_per_minute", 2)
        auth_failure_limiter.reset()
        client = TestClient(create_test_app())

        assert client.get("/api/test", headers={"X-API-Key": "bad1"}).status_code == 401
        assert client.get("/api/test", headers={"X-API-Key": "bad2"}).status_code == 401
        limited = client.get("/api/test", headers={"X-API-Key": "bad3"})
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers


class TestStartupSecurityGuard:
    """Tests for validate_startup_security()."""

    def test_non_dev_startup_fails_with_empty_auth(self):
        cfg = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ENVIRONMENT="production",
            VAANIFLOW_API_KEY="",
            VAANIFLOW_API_KEYS="",
            OIDC_ISSUER="",
        )
        with pytest.raises(RuntimeError, match="VAANIFLOW_API_KEY"):
            validate_startup_security(cfg)

    def test_non_dev_startup_rejects_wildcard_cors(self):
        cfg = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ENVIRONMENT="production",
            VAANIFLOW_API_KEY="prod-key",
            CORS_ORIGINS="*",
        )
        with pytest.raises(RuntimeError, match="CORS_ORIGINS"):
            validate_startup_security(cfg)

    def test_non_dev_startup_succeeds_with_api_key_or_oidc(self):
        cfg_key = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ENVIRONMENT="production",
            VAANIFLOW_API_KEY="prod-key",
        )
        validate_startup_security(cfg_key)

        cfg_oidc = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ENVIRONMENT="staging",
            OIDC_ISSUER="https://idp.example.com",
        )
        validate_startup_security(cfg_oidc)

    @pytest.mark.parametrize(
        "malformed_keys",
        ["{bad json", "{}", '{"alice": ""}', '{"alice": "   "}', "not_three_parts", "a:b:   "],
    )
    def test_non_dev_startup_rejects_malformed_api_keys(self, malformed_keys):
        cfg = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ENVIRONMENT="production",
            VAANIFLOW_API_KEY="",
            VAANIFLOW_API_KEYS=malformed_keys,
            OIDC_ISSUER="",
        )
        with pytest.raises(RuntimeError, match="VAANIFLOW_API_KEY"):
            validate_startup_security(cfg)

    def test_auth_principal_dataclass(self):
        p = AuthPrincipal(user_id="u1", tenant_id="t1", auth_method="api_key", is_admin=False)
        assert p.user_id == "u1"
        assert p.tenant_id == "t1"
        assert p.is_admin is False
