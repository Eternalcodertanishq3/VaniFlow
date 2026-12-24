"""
Integration tests for P0-07, P0-09, P0-10 (Compose), and P0-12 (API rate/concurrency limits).
"""

import io
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app, create_app
from api.middleware.rate_limit import auth_failure_limiter, job_submission_limiter
from vaaniflow.config import Settings, settings
from vaaniflow.models import DubbingJob, DubbingJobConfig, JobStatus, SupportedLanguage


def _make_valid_wav_bytes() -> bytes:
    pcm_data = b"\x00\x00" * 400
    data_size = len(pcm_data)
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16)
    data_chunk = struct.pack("<4sI", b"data", data_size) + pcm_data
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_chunk


class TestIngressAndStartupSecurity:
    """Tests for startup guard, TrustedHostMiddleware, CORS, security headers, and docs."""

    def test_lifespan_fails_in_production_with_empty_key(self, monkeypatch):
        monkeypatch.setattr(settings, "environment", "production")
        monkeypatch.setattr(settings, "api_key", "")
        monkeypatch.setattr(settings, "api_keys", "")
        monkeypatch.setattr(settings, "oidc_issuer", "")

        with pytest.raises(RuntimeError, match="VAANIFLOW_API_KEY"):
            with TestClient(app, base_url="http://localhost"):
                pass

    def test_unauthenticated_endpoints_fail_closed_even_when_key_empty(self, monkeypatch):
        monkeypatch.setattr(settings, "environment", "development")
        monkeypatch.setattr(settings, "api_key", "")
        monkeypatch.setattr(settings, "api_keys", "")
        monkeypatch.setattr(settings, "oidc_issuer", "")

        client = TestClient(app, base_url="http://localhost")
        for path in ("/jobs/", "/voices/", "/stats", "/metrics", "/health/ready"):
            resp = client.get(path)
            assert resp.status_code == 401, f"Expected 401 on {path}, got {resp.status_code}"

    def test_trusted_host_rejects_disallowed_host_with_security_headers(self):
        client = TestClient(app, base_url="http://evil.example")
        resp = client.get("/health/")
        assert resp.status_code == 400
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        assert resp.headers["Referrer-Policy"] == "no-referrer"
        assert "Content-Security-Policy" in resp.headers

    def test_strict_cors_preflight_and_disallowed_origin(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "cors-test-key")
        client = TestClient(app, base_url="http://localhost")

        allowed = client.options(
            "/jobs/",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-API-Key",
            },
        )
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8000"
        assert allowed.headers["X-Frame-Options"] == "DENY"

        disallowed = client.options(
            "/jobs/",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in disallowed.headers

    def test_security_headers_and_csp_on_ui_vs_api(self, api_client):
        ui_resp = api_client.get("/ui")
        assert ui_resp.status_code == 200
        assert ui_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert ui_resp.headers["X-Frame-Options"] == "DENY"
        assert ui_resp.headers["Referrer-Policy"] == "no-referrer"
        assert ui_resp.headers["Permissions-Policy"] == "camera=(), microphone=(), geolocation=()"
        assert "'unsafe-inline'" in ui_resp.headers["Content-Security-Policy"]

        api_resp = api_client.get("/stats")
        assert api_resp.status_code == 200
        assert (
            api_resp.headers["Content-Security-Policy"]
            == "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )

        # 401 response also receives security headers
        unauth = TestClient(app, base_url="http://localhost").get("/stats")
        assert unauth.status_code == 401
        assert unauth.headers["X-Frame-Options"] == "DENY"
        assert unauth.headers["X-Content-Type-Options"] == "nosniff"

    def test_hsts_header_on_https_forwarded_proto(self, api_client):
        resp = api_client.get("/health/", headers={"X-Forwarded-Proto": "https"})
        assert resp.status_code == 200
        assert resp.headers["Strict-Transport-Security"] == "max-age=63072000; includeSubDomains"

    def test_metrics_and_ready_accept_scrape_token(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "main-api-key")
        monkeypatch.setattr(settings, "metrics_scrape_token", "scrape-secret-123")
        client = TestClient(app, base_url="http://localhost")

        assert client.get("/metrics").status_code == 401
        assert client.get("/health/ready").status_code == 401

        r_metrics = client.get("/metrics", headers={"X-Metrics-Token": "scrape-secret-123"})
        assert r_metrics.status_code == 200
        assert "vaaniflow" in r_metrics.text or r_metrics.headers["content-type"].startswith("text/plain")

        r_ready = client.get(
            "/health/ready",
            headers={"Authorization": "Bearer scrape-secret-123"},
        )
        assert r_ready.status_code == 200
        assert "checks" in r_ready.json()

    def test_docs_and_openapi_disabled_in_production(self):
        prod_settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ENVIRONMENT="production",
            VAANIFLOW_API_KEY="prod-secret-key",
        )
        prod_app = create_app(prod_settings)
        with TestClient(
            prod_app,
            base_url="http://localhost",
            headers={"X-API-Key": "prod-secret-key"},
        ) as client:
            assert client.get("/docs").status_code == 404
            assert client.get("/redoc").status_code == 404
            assert client.get("/openapi.json").status_code == 404

    def test_unhandled_500_response_includes_all_security_headers(self, monkeypatch):
        """Unhandled exceptions caught by ServerErrorMiddleware still include all security headers."""
        prod_settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ENVIRONMENT="production",
            VAANIFLOW_API_KEY="prod-secret-key",
        )
        prod_app = create_app(prod_settings)

        @prod_app.get("/_test_boom")
        async def _boom():
            raise RuntimeError(r"C:\Users\secret\boom.txt redis://:pw@host:6379")

        client = TestClient(
            prod_app,
            base_url="http://localhost",
            headers={"X-API-Key": "prod-secret-key"},
            raise_server_exceptions=False,
        )
        resp = client.get("/_test_boom")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error"}
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        assert resp.headers["Referrer-Policy"] == "no-referrer"
        assert resp.headers["Permissions-Policy"] == "camera=(), microphone=(), geolocation=()"
        assert (
            resp.headers["Content-Security-Policy"]
            == "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        assert resp.headers["Strict-Transport-Security"] == "max-age=63072000; includeSubDomains"

    def test_favicon_served_without_auth_with_security_headers(self):
        client = TestClient(app, base_url="http://localhost")
        resp = client.get("/favicon.ico")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("image/svg+xml")
        assert "<svg" in resp.text
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        assert "public" in resp.headers.get("Cache-Control", "")

    def test_ui_index_p2_12_fixes_present(self):
        ui_html = Path("ui/index.html").read_text(encoding="utf-8")
        assert '<link rel="icon" type="image/svg+xml" href="/favicon.ico">' in ui_html
        assert "${window.location.hostname}:8000" not in ui_html
        assert 'window.location.protocol.startsWith("http")' in ui_html
        assert 'id="videoPlayer"' in ui_html
        assert 'id="downloadSrtBtn"' in ui_html
        assert 'id="downloadVttBtn"' in ui_html
        assert 'id="translationProvider"' in ui_html
        assert "URL.createObjectURL(blob)" in ui_html
        assert "URL.revokeObjectURL" in ui_html
        assert "alert(" not in ui_html
        assert 'data.status === "cancelled"' in ui_html
        assert "loadVoices(" in ui_html and "headers" in ui_html


class TestRateAndConcurrencyLimits:
    """Tests for P0-12 sliding-window job/auth rate limits and concurrent job caps."""

    def test_job_submission_rate_limit_returns_429(self, api_client, monkeypatch):
        monkeypatch.setattr(settings, "rate_limit_jobs_per_minute", 2)
        monkeypatch.setattr(settings, "max_concurrent_jobs_per_tenant", 100)
        monkeypatch.setattr(settings, "max_concurrent_jobs_global", 100)
        job_submission_limiter.reset()

        for _ in range(2):
            resp = api_client.post(
                "/jobs/",
                files={"file": ("test.wav", io.BytesIO(_make_valid_wav_bytes()), "audio/wav")},
                data={"target_language": "hi", "source_language": "en", "tts_provider": "sarvam"},
            )
            assert resp.status_code == 202

        flood_resp = api_client.post(
            "/jobs/",
            files={"file": ("test.wav", io.BytesIO(_make_valid_wav_bytes()), "audio/wav")},
            data={"target_language": "hi", "source_language": "en", "tts_provider": "sarvam"},
        )
        assert flood_resp.status_code == 429
        assert "Retry-After" in flood_resp.headers
        assert flood_resp.headers["X-Frame-Options"] == "DENY"

    async def test_concurrent_job_cap_returns_429(self, api_client, monkeypatch):
        from api.dependencies import get_or_create_container

        monkeypatch.setattr(settings, "rate_limit_jobs_per_minute", 50)
        monkeypatch.setattr(settings, "max_concurrent_jobs_per_tenant", 1)
        monkeypatch.setattr(settings, "max_concurrent_jobs_global", 10)

        repo = get_or_create_container(app).job_repo
        active_job = DubbingJob(
            owner_id="local_admin",
            tenant_id="local",
            status=JobStatus.SYNTHESIZING,
            config=DubbingJobConfig(target_language=SupportedLanguage.HINDI),
        )
        await repo.save(active_job)

        try:
            resp = api_client.post(
                "/jobs/",
                files={"file": ("test.wav", io.BytesIO(_make_valid_wav_bytes()), "audio/wav")},
                data={"target_language": "hi", "source_language": "en", "tts_provider": "sarvam"},
            )
            assert resp.status_code == 429
            assert resp.headers["Retry-After"] == "5"
        finally:
            await repo.delete(active_job.job_id)

    def test_auth_failure_rate_limit_returns_429(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "real-secret")
        monkeypatch.setattr(settings, "rate_limit_auth_failures_per_minute", 3)
        auth_failure_limiter.reset()

        client = TestClient(app, base_url="http://localhost")
        for i in range(3):
            r = client.get("/stats", headers={"X-API-Key": f"bad-{i}"})
            assert r.status_code == 401

        r_blocked = client.get("/stats", headers={"X-API-Key": "bad-4"})
        assert r_blocked.status_code == 429
        assert "Retry-After" in r_blocked.headers
        assert r_blocked.headers["X-Frame-Options"] == "DENY"


def test_docker_compose_hardening_invariants():
    """Verify docker/docker-compose.yml requires secrets, uses Redis ACLs, and exposes no Redis port."""
    compose_path = Path(__file__).resolve().parent.parent.parent / "docker" / "docker-compose.yml"
    content = compose_path.read_text(encoding="utf-8")

    assert "6379:6379" not in content
    assert "VAANIFLOW_API_KEY:?set VAANIFLOW_API_KEY" in content
    assert "REDIS_PASSWORD:?set REDIS_PASSWORD" in content
    assert "--aclfile /tmp/users.acl" in content
    assert "service_healthy" in content
    assert "vaaniflow.worker" in content
