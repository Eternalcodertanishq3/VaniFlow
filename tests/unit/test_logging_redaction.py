"""Unit tests for Milestone 0: log secret redaction, error sanitization, models, and config."""

import io
import json
import sys

import pytest
import structlog
from pydantic import ValidationError

from vaaniflow.config import Settings, build_redis_kwargs, settings
from vaaniflow.exceptions import (
    AudioProcessingError,
    AudioStitchingError,
    AuthenticationError,
    ConfigurationError,
    PipelineError,
    ProviderServerError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    TranscriptionError,
    TranslationError,
    TTSError,
    sanitize_user_error,
)
from vaaniflow.models import (
    VOICE_ID_PATTERN,
    DubbingJob,
    DubbingJobConfig,
    DubbingJobRequest,
    SupportedLanguage,
)
from vaaniflow.utils.logging import (
    _redacting_console_exception_formatter,
    redact_secrets,
    redact_sensitive_text,
    setup_logging,
)


class TestRedactSensitiveText:
    """Tests for redact_sensitive_text()."""

    def test_redacts_redis_url_password_only(self):
        raw = "Connecting to redis://:supersecretpass@redis-host:6379/0"
        redacted = redact_sensitive_text(raw)
        assert "supersecretpass" not in redacted
        assert "redis://***:***@redis-host:6379/0" in redacted

    def test_redacts_redis_url_user_and_password(self):
        raw = "Connecting to rediss://vaaniflow:my_pass_123@redis.internal:6380/1"
        redacted = redact_sensitive_text(raw)
        assert "my_pass_123" not in redacted
        assert "vaaniflow" not in redacted
        assert "rediss://***:***@redis.internal:6380/1" in redacted

    @pytest.mark.parametrize(
        "raw,expected,forbidden",
        [
            (
                "redis://:p@ss:word@host:6379/0",
                "redis://***:***@host:6379/0",
                ("p@ss", "word", "ss:word"),
            ),
            (
                "redis://user:p@ss:word@host:6379/0",
                "redis://***:***@host:6379/0",
                ("user", "p@ss", "word", "ss:word"),
            ),
            (
                "rediss://:my!@#p@ss@redis.internal:6380/1",
                "rediss://***:***@redis.internal:6380/1",
                ("my!@#p@ss", "#p@ss"),
            ),
            (
                "https://user:pass@host?email=a@b.com",
                "https://***:***@host?email=a@b.com",
                ("user", "pass"),
            ),
            (
                "redis://u1:p1@h1 redis://u2:p2@h2",
                "redis://***:***@h1 redis://***:***@h2",
                ("u1", "p1", "u2", "p2"),
            ),
            (
                "https://example.com:8080/path?email=a@b.com",
                "https://example.com:8080/path?email=a@b.com",
                ("***:***",),
            ),
        ],
    )
    def test_redacts_url_credentials_with_at_and_special_chars(self, raw, expected, forbidden):
        redacted = redact_sensitive_text(raw)
        assert redacted == expected
        for secret in forbidden:
            assert secret not in redacted

    def test_redacts_query_parameter_secrets(self):
        raw = (
            "GET https://translation.googleapis.com/language/translate/v2"
            "?key=AIzaSyDummyGoogleKey1234567890&q=hello"
        )
        redacted = redact_sensitive_text(raw)
        assert "AIzaSyDummyGoogleKey1234567890" not in redacted
        assert "?key=[REDACTED]&q=hello" in redacted

        multi = "https://example.com/cb?api_key=k123456&token=tok999&access_token=at888&secret=s777&password=p666"
        redacted_multi = redact_sensitive_text(multi)
        for leaked in ("k123456", "tok999", "at888", "s777", "p666"):
            assert leaked not in redacted_multi
        assert "?api_key=[REDACTED]&token=[REDACTED]&access_token=[REDACTED]&secret=[REDACTED]&password=[REDACTED]" in redacted_multi

    def test_redacts_bearer_header(self):
        raw = "Request failed with Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def"
        redacted = redact_sensitive_text(raw)
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in redacted
        assert "Authorization: Bearer [REDACTED]" in redacted

    def test_redacts_provider_key_prefixes(self):
        google_key = "AIzaSyDummyKey123456789012345"
        openai_key = "sk-proj1234567890abcdef"
        eleven_key = "sk_live1234567890abcdef"
        raw = f"keys: {google_key} {openai_key} {eleven_key}"
        redacted = redact_sensitive_text(raw)
        assert google_key not in redacted
        assert openai_key not in redacted
        assert eleven_key not in redacted
        assert redacted == "keys: [REDACTED] [REDACTED] [REDACTED]"

    def test_redacts_configured_settings_secrets(self, monkeypatch):
        monkeypatch.setattr(settings, "api_key", "vf-master-secret-999")
        monkeypatch.setattr(settings, "sarvam_api_key", "sarvam-key-abcdef")
        monkeypatch.setattr(settings, "elevenlabs_api_key", "eleven-key-abcdef")
        monkeypatch.setattr(settings, "google_translate_api_key", "google-key-abcdef")
        monkeypatch.setattr(settings, "assemblyai_api_key", "aai-key-abcdef")
        monkeypatch.setattr(settings, "metrics_scrape_token", "scrape-token-abcdef")
        monkeypatch.setattr(settings, "cache_key_pepper", "pepper-secret-abcdef")
        monkeypatch.setattr(
            settings,
            "api_keys",
            '{"alice@acme": "alice-secret-key", "bob@beta": "bob-secret-key"}',
        )

        raw = (
            "leaked vf-master-secret-999, sarvam-key-abcdef, eleven-key-abcdef, "
            "google-key-abcdef, aai-key-abcdef, scrape-token-abcdef, "
            "pepper-secret-abcdef, alice-secret-key, bob-secret-key"
        )
        redacted = redact_sensitive_text(raw)
        for secret in (
            "vf-master-secret-999",
            "sarvam-key-abcdef",
            "eleven-key-abcdef",
            "google-key-abcdef",
            "aai-key-abcdef",
            "scrape-token-abcdef",
            "pepper-secret-abcdef",
            "alice-secret-key",
            "bob-secret-key",
        ):
            assert secret not in redacted


class TestRedactSecretsProcessor:
    """Tests for structlog redact_secrets processor and setup_logging()."""

    def test_redacts_nested_structures_and_sensitive_keys(self):
        event_dict = {
            "event": "calling redis://:my_redis_pw@redis:6379",
            "api_key": "plaintext-api-key",
            "X-Goog-Api-Key": "AIzaSyDummyKey123456789012345",
            "password": "db-password",
            "Authorization": "Bearer topsecret",
            "token": "jwt-token",
            "headers": {
                "x-api-key": "val1",
                "xi-api-key": "val2",
                "api-subscription-key": "val3",
                "X-Request-ID": "req-123",
            },
            "urls": [
                "https://api.example.com/v1?api_key=abc123&token=xyz789",
                ("nested", "Bearer inline_bearer_secret"),
            ],
            "err_obj": ValueError("failed with redis://user:pw123@host:6379"),
        }

        cleaned = redact_secrets(None, "info", event_dict)  # type: ignore[arg-type]

        assert "my_redis_pw" not in cleaned["event"]
        assert cleaned["api_key"] == "[REDACTED]"
        assert cleaned["X-Goog-Api-Key"] == "[REDACTED]"
        assert cleaned["password"] == "[REDACTED]"
        assert cleaned["Authorization"] == "[REDACTED]"
        assert cleaned["token"] == "[REDACTED]"
        assert cleaned["headers"]["x-api-key"] == "[REDACTED]"
        assert cleaned["headers"]["xi-api-key"] == "[REDACTED]"
        assert cleaned["headers"]["api-subscription-key"] == "[REDACTED]"
        assert cleaned["headers"]["X-Request-ID"] == "req-123"
        assert "abc123" not in cleaned["urls"][0]
        assert "xyz789" not in cleaned["urls"][0]
        assert "inline_bearer_secret" not in cleaned["urls"][1][1]
        assert "pw123" not in cleaned["err_obj"]

    def test_json_non_tty_mode_with_dict_tracebacks(self, monkeypatch, capsys):
        monkeypatch.setattr(sys.stderr, "isatty", lambda: False)
        structlog.reset_defaults()
        try:
            setup_logging("INFO")
            logger = structlog.get_logger("test.json")

            secret_url = "redis://:json_tb_secret@redis:6379/0"
            try:
                local_secret_header = "Bearer local_tb_bearer_xyz"
                raise RuntimeError(f"Connection failed for {secret_url} with {local_secret_header}")
            except RuntimeError:
                logger.exception("pipeline_crash", api_key="secret-field-val")

            captured = capsys.readouterr().out.strip()
            assert "json_tb_secret" not in captured
            assert "local_tb_bearer_xyz" not in captured
            assert "secret-field-val" not in captured

            parsed = json.loads(captured.splitlines()[-1])
            assert parsed["api_key"] == "[REDACTED]"
            assert "exception" in parsed
            assert isinstance(parsed["exception"], list)
            assert "redis://***:***@redis:6379/0" in parsed["exception"][0]["exc_value"]
        finally:
            structlog.reset_defaults()

    def test_console_tty_mode_exception_formatter(self, monkeypatch, capsys):
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
        structlog.reset_defaults()
        try:
            setup_logging("INFO")
            logger = structlog.get_logger("test.tty")

            try:
                raise ValueError("Bad URL https://host?key=AIzaSyDummyKey123456789012345")
            except ValueError:
                logger.exception("tty_crash", authorization="Bearer secret-tty-token")

            captured = capsys.readouterr().out
            assert "AIzaSyDummyKey123456789012345" not in captured
            assert "secret-tty-token" not in captured
            assert "?key=[REDACTED]" in captured
        finally:
            structlog.reset_defaults()

    def test_direct_console_exception_formatter_redacts(self):
        buf = io.StringIO()
        try:
            raise RuntimeError("Failed redis://user:direct_pw@host:6379")
        except RuntimeError:
            _redacting_console_exception_formatter(buf, sys.exc_info())
        rendered = buf.getvalue()
        assert "direct_pw" not in rendered
        assert "redis://***:***@host:6379" in rendered


class TestSanitizeUserError:
    """Tests for sanitize_user_error() across all exception types in SPEC §2.3.2."""

    @pytest.mark.parametrize(
        "exc,expected",
        [
            (
                AuthenticationError("google", "401 AIzaSyDummyKey123456789012345"),
                "Upstream provider authentication failed",
            ),
            (
                RateLimitError("sarvam", "429 limit hit"),
                "Upstream provider rate limit exceeded",
            ),
            (
                ProviderTimeoutError("elevenlabs", "timed out after 30s"),
                "Upstream provider request timed out",
            ),
            (
                ProviderServerError("google", "502 raw upstream html body"),
                "Upstream provider temporarily unavailable",
            ),
            (
                ProviderUnavailableError("sarvam", "503 down"),
                "Upstream provider temporarily unavailable",
            ),
            (
                AudioStitchingError("ffmpeg failed on /tmp/seg1.wav"),
                "Media processing failed",
            ),
            (
                AudioProcessingError(r"ffmpeg failed on C:\Users\Acer\in.mp4"),
                "Media processing failed",
            ),
            (
                TranscriptionError("whisper failed at /app/cache/model.bin"),
                "Speech transcription failed",
            ),
            (
                TranslationError("google failed ?key=AIzaSyDummyKey123456789012345"),
                "Translation failed",
            ),
            (
                TTSError("elevenlabs sk_live1234567890abcdef failed"),
                "Speech synthesis failed",
            ),
        ],
    )
    def test_mapped_exceptions(self, exc, expected):
        out = sanitize_user_error(exc)
        assert out == expected
        assert "Traceback" not in out

    def test_configuration_error_scrubbed(self):
        exc = ConfigurationError(
            r"Traceback (most recent call last): missing C:\Users\admin\creds.json "
            r"and /etc/vaaniflow/key.pem with Bearer my_secret_token"
        )
        out = sanitize_user_error(exc)
        assert "Traceback" not in out
        assert "C:\\Users" not in out
        assert "/etc/vaaniflow" not in out
        assert "my_secret_token" not in out
        assert "[path]" in out
        assert "Bearer [REDACTED]" in out

        assert sanitize_user_error(ConfigurationError("")) == "Invalid configuration"

    def test_pipeline_error_and_generic_exception_hide_internals(self):
        raw_msg = (
            "Traceback (most recent call last):\n"
            '  File "/app/vaaniflow/pipeline.py", line 99, in run\n'
            '    raise RuntimeError("boom")\n'
            r"RuntimeError: C:\Users\dev\secret.wav redis://:pw@redis:6379 AIzaSyDummyKey123456789012345"
        )
        for exc in (PipelineError(raw_msg), RuntimeError(raw_msg)):
            no_stage = sanitize_user_error(exc)
            with_stage = sanitize_user_error(exc, stage="translation")
            assert no_stage == "Dubbing pipeline failed"
            assert with_stage == "Dubbing pipeline failed at stage 'translation'"
            for check in (no_stage, with_stage):
                assert "Traceback" not in check
                assert "/app/" not in check
                assert "C:\\" not in check
                assert "AIza" not in check
                assert "redis://" not in check

    def test_string_input_scrubs_paths_tracebacks_and_secrets(self):
        raw = (
            "Traceback (most recent call last):\n"
            '  File "/tmp/worker.py", line 12, in <module>\n'
            r"Failed reading C:\Users\Acer\audio.wav and file:///var/data/secret.mp4 "
            "with https://api.example.com?api_key=supersecret123"
        )
        out = sanitize_user_error(raw)
        assert "Traceback" not in out
        assert "/tmp/worker.py" not in out
        assert "C:\\Users\\Acer\\audio.wav" not in out
        assert "/var/data/secret.mp4" not in out
        assert "supersecret123" not in out
        assert "[path]" in out
        assert "[REDACTED]" in out

        only_tb = "Traceback (most recent call last):\n  File \"/app/a.py\", line 1"
        assert sanitize_user_error(only_tb, stage="audio") == "Dubbing pipeline failed at stage 'audio'"


class TestModelsAndConfigContracts:
    """Tests for VOICE_ID_PATTERN, DubbingJob defaults, Settings, and build_redis_kwargs."""

    @pytest.mark.parametrize("valid_id", ["Rachel", "voice_01-prod", "A", "a" * 64])
    def test_valid_voice_ids_accepted(self, valid_id):
        assert VOICE_ID_PATTERN.fullmatch(valid_id)
        cfg = DubbingJobConfig(target_language=SupportedLanguage.HINDI, voice_id=valid_id)
        req = DubbingJobRequest(target_language=SupportedLanguage.HINDI, voice_id=valid_id)
        assert cfg.voice_id == valid_id
        assert req.voice_id == valid_id

    @pytest.mark.parametrize("empty_id", [None, ""])
    def test_empty_or_none_voice_id_normalizes_to_none(self, empty_id):
        cfg = DubbingJobConfig(target_language=SupportedLanguage.HINDI, voice_id=empty_id)
        req = DubbingJobRequest(target_language=SupportedLanguage.HINDI, voice_id=empty_id)
        assert cfg.voice_id is None
        assert req.voice_id is None

    @pytest.mark.parametrize(
        "invalid_id",
        ["../../etc", "voice with spaces", "a" * 65, "voice/1", "voice?key=1", "   "],
    )
    def test_invalid_voice_id_raises_validation_error(self, invalid_id):
        with pytest.raises(ValidationError):
            DubbingJobConfig(target_language=SupportedLanguage.HINDI, voice_id=invalid_id)
        with pytest.raises(ValidationError):
            DubbingJobRequest(target_language=SupportedLanguage.HINDI, voice_id=invalid_id)

    def test_dubbing_job_ownership_defaults(self):
        cfg = DubbingJobConfig(target_language=SupportedLanguage.HINDI)
        job = DubbingJob(config=cfg)
        assert job.owner_id == "local_admin"
        assert job.tenant_id == "local"

    def test_build_redis_kwargs(self, monkeypatch):
        monkeypatch.setattr(settings, "redis_ssl_ca_certs", "/etc/ssl/certs/ca.pem")
        assert build_redis_kwargs("rediss://redis:6379") == {
            "ssl_ca_certs": "/etc/ssl/certs/ca.pem"
        }
        assert build_redis_kwargs("redis://redis:6379") == {}

        monkeypatch.setattr(settings, "redis_ssl_ca_certs", "   ")
        assert build_redis_kwargs("rediss://redis:6379") == {}

    def test_settings_phase2_defaults_and_aliases(self, monkeypatch):
        s_default = Settings(_env_file=None)  # type: ignore[call-arg]
        assert s_default.strict_privacy_mode is True
        assert s_default.allow_unauthenticated_consumer_fallback is False
        assert s_default.cors_origins == "http://localhost:8000,http://127.0.0.1:8000"
        assert s_default.allowed_hosts == "localhost,127.0.0.1"
        assert s_default.rate_limit_jobs_per_minute == 20
        assert s_default.rate_limit_auth_failures_per_minute == 20
        assert s_default.max_concurrent_jobs_per_tenant == 5
        assert s_default.max_concurrent_jobs_global == 10

        monkeypatch.setenv("OIDC_ISSUER", "https://issuer.example.com")
        monkeypatch.setenv("OIDC_AUDIENCE", "vaaniflow-api")
        monkeypatch.setenv("VAANIFLOW_API_KEYS", '{"u1@t1": "secret123"}')
        monkeypatch.setenv("METRICS_SCRAPE_TOKEN", "scrape-123")
        monkeypatch.setenv("CACHE_KEY_PEPPER", "pepper-123")
        monkeypatch.setenv("REDIS_SSL_CA_CERTS", "/ca.pem")
        monkeypatch.setenv("STRICT_PRIVACY_MODE", "false")
        monkeypatch.setenv("ALLOW_UNAUTHENTICATED_CONSUMER_FALLBACK", "true")

        s_env = Settings(_env_file=None)  # type: ignore[call-arg]
        assert s_env.oidc_issuer == "https://issuer.example.com"
        assert s_env.oidc_audience == "vaaniflow-api"
        assert s_env.api_keys == '{"u1@t1": "secret123"}'
        assert s_env.metrics_scrape_token == "scrape-123"
        assert s_env.cache_key_pepper == "pepper-123"
        assert s_env.redis_ssl_ca_certs == "/ca.pem"
        assert s_env.strict_privacy_mode is False
        assert s_env.allow_unauthenticated_consumer_fallback is True
