"""
Application configuration using Pydantic Settings.
Loads from environment variables / .env file.
"""

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

if TYPE_CHECKING:
    from vaaniflow.runtime.hardware_profile import HardwareProfile

VALID_HARDWARE_TIERS = frozenset({"auto", "tier1", "tier2", "tier3"})


class Settings(BaseSettings):
    """
    Centralized application configuration.
    All values can be overridden via environment variables.
    """

    # Application
    environment: str = Field(default="development", alias="ENVIRONMENT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # TTS Provider Keys
    elevenlabs_api_key: str = Field(default="", alias="ELEVENLABS_API_KEY")
    sarvam_api_key: str = Field(default="", alias="SARVAM_API_KEY")

    # Translation Provider Keys
    google_translate_api_key: str = Field(default="", alias="GOOGLE_TRANSLATE_API_KEY")

    # AssemblyAI
    assemblyai_api_key: str = Field(default="", alias="ASSEMBLYAI_API_KEY")

    # Redis
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    cache_ttl_seconds: int = Field(default=86400, alias="CACHE_TTL_SECONDS")  # 24 hours

    # Provider settings
    provider_timeout_seconds: int = Field(default=30, alias="PROVIDER_TIMEOUT_SECONDS")
    max_retries: int = Field(default=3, alias="MAX_RETRIES")

    # Output & Durable Data Storage
    output_dir: str = Field(default="outputs", alias="OUTPUT_DIR")
    data_dir: str = Field(default="data", alias="DATA_DIR")
    database_url: str = Field(default="", alias="DATABASE_URL")
    job_storage_backend: str = Field(default="db", alias="JOB_STORAGE_BACKEND")

    # Worker & Retention GC
    worker_id: str = Field(default="", alias="WORKER_ID")
    worker_lease_seconds: int = Field(default=60, alias="WORKER_LEASE_SECONDS")
    worker_heartbeat_seconds: int = Field(default=15, alias="WORKER_HEARTBEAT_SECONDS")
    worker_poll_interval_seconds: float = Field(default=1.0, alias="WORKER_POLL_INTERVAL_SECONDS")
    worker_max_attempts: int = Field(default=3, alias="WORKER_MAX_ATTEMPTS")
    artifact_retention_seconds: int = Field(default=86400 * 7, alias="ARTIFACT_RETENTION_SECONDS")
    tmp_orphan_max_age_seconds: int = Field(default=3600, alias="TMP_ORPHAN_MAX_AGE_SECONDS")
    gc_interval_seconds: float = Field(default=300.0, alias="GC_INTERVAL_SECONDS")

    # Whisper model
    whisper_model_size: str = Field(default="base", alias="WHISPER_MODEL_SIZE")
    whisper_device: str = Field(default="cpu", alias="WHISPER_DEVICE")
    whisper_compute_type: str = Field(default="int8", alias="WHISPER_COMPUTE_TYPE")
    whisper_language_routing_enabled: bool = Field(
        default=True,
        alias="WHISPER_LANGUAGE_ROUTING_ENABLED",
    )

    # Phase 2: Feature toggles
    emotion_detection_enabled: bool = Field(default=True, alias="EMOTION_DETECTION_ENABLED")
    back_translation_enabled: bool = Field(default=True, alias="BACK_TRANSLATION_ENABLED")
    back_translation_threshold: float = Field(default=0.30, alias="BACK_TRANSLATION_THRESHOLD")
    boundary_optimization_enabled: bool = Field(default=True, alias="BOUNDARY_OPTIMIZATION_ENABLED")
    pronunciation_correction_enabled: bool = Field(default=True, alias="PRONUNCIATION_CORRECTION_ENABLED")
    ambient_separation_enabled: bool = Field(default=True, alias="AMBIENT_SEPARATION_ENABLED")
    emotion_model_english: str = Field(
        default="ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
        alias="EMOTION_MODEL_ENGLISH",
    )
    emotion_model_indic: str = Field(
        default="ai4bharat/indicwav2vec_v1_hindi",
        alias="EMOTION_MODEL_INDIC",
    )
    emotion_device: str = Field(default="auto", alias="EMOTION_DEVICE")
    qc_enabled: bool = Field(default=True, alias="QC_ENABLED")
    qc_max_silence_ratio: float = Field(default=0.7, alias="QC_MAX_SILENCE_RATIO")
    qc_max_length_ratio: float = Field(default=3.0, alias="QC_MAX_LENGTH_RATIO")

    # Phase 3: Showcase features
    lipsync_export_enabled: bool = Field(default=False, alias="LIPSYNC_EXPORT_ENABLED")
    code_switch_normalization_enabled: bool = Field(default=True, alias="CODE_SWITCH_NORMALIZATION_ENABLED")
    subtitle_generation_enabled: bool = Field(default=True, alias="SUBTITLE_GENERATION_ENABLED")

    # API Security & Auth
    api_key: str = Field(default="", alias="VAANIFLOW_API_KEY")
    api_keys: str = Field(default="", alias="VAANIFLOW_API_KEYS")
    oidc_issuer: str = Field(default="", alias="OIDC_ISSUER")
    oidc_audience: str = Field(default="", alias="OIDC_AUDIENCE")
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000",
        alias="CORS_ORIGINS",
    )
    allowed_hosts: str = Field(default="localhost,127.0.0.1", alias="ALLOWED_HOSTS")
    metrics_scrape_token: str = Field(default="", alias="METRICS_SCRAPE_TOKEN")

    # Cache & Redis Security
    cache_key_pepper: str = Field(default="", alias="CACHE_KEY_PEPPER")
    redis_ssl_ca_certs: str = Field(default="", alias="REDIS_SSL_CA_CERTS")
    redis_ssl_certfile: str = Field(default="", alias="REDIS_SSL_CERTFILE")
    redis_ssl_keyfile: str = Field(default="", alias="REDIS_SSL_KEYFILE")

    # Phase 9: Transport Security (TLS 1.3 / PQC), Envelope Encryption, Consent & Provenance
    enforce_tls13_outbound: bool = Field(default=False, alias="ENFORCE_TLS13_OUTBOUND")
    outbound_tls_ca_certs: str = Field(default="", alias="OUTBOUND_TLS_CA_CERTS")
    encryption_at_rest_enabled: bool = Field(default=False, alias="ENCRYPTION_AT_REST_ENABLED")
    master_keys_json: str = Field(default="", alias="VAANIFLOW_MASTER_KEYS")
    active_key_id: str = Field(default="", alias="VAANIFLOW_ACTIVE_KEY_ID")
    api_key_pepper: str = Field(default="", alias="API_KEY_PEPPER")
    api_key_rotation_days: int = Field(default=90, ge=1, le=365, alias="API_KEY_ROTATION_DAYS")
    enterprise_zero_retention: bool = Field(default=False, alias="ENTERPRISE_ZERO_RETENTION")
    require_consent_ledger_id: bool = Field(default=False, alias="REQUIRE_CONSENT_LEDGER_ID")
    c2pa_signing_enabled: bool = Field(default=True, alias="C2PA_SIGNING_ENABLED")
    c2pa_signing_alg: str = Field(default="ecdsa-p256", alias="C2PA_SIGNING_ALG")
    audio_watermark_enabled: bool = Field(default=False, alias="AUDIO_WATERMARK_ENABLED")

    # Privacy & Rate Limiting
    strict_privacy_mode: bool = Field(default=True, alias="STRICT_PRIVACY_MODE")
    allow_unauthenticated_consumer_fallback: bool = Field(
        default=False, alias="ALLOW_UNAUTHENTICATED_CONSUMER_FALLBACK"
    )
    rate_limit_jobs_per_minute: int = Field(default=20, alias="RATE_LIMIT_JOBS_PER_MINUTE")
    rate_limit_auth_failures_per_minute: int = Field(default=20, alias="RATE_LIMIT_AUTH_FAILURES_PER_MINUTE")
    max_concurrent_jobs_per_tenant: int = Field(default=5, alias="MAX_CONCURRENT_JOBS_PER_TENANT")
    max_concurrent_jobs_global: int = Field(default=10, alias="MAX_CONCURRENT_JOBS_GLOBAL")

    # Upload limits & Phase 6 long-form streaming / concurrency
    max_upload_size_mb: int = Field(default=2048, alias="MAX_UPLOAD_SIZE_MB")
    upload_chunk_timeout_seconds: float = Field(default=30.0, gt=0.0, alias="UPLOAD_CHUNK_TIMEOUT_SECONDS")
    max_audio_bytes: int = Field(default=524_288_000, alias="MAX_AUDIO_BYTES")  # 500MB
    allowed_upload_formats: str = Field(
        default=".mp3,.mp4,.wav,.webm,.ogg,.m4a,.flac,.mkv",
        alias="ALLOWED_UPLOAD_FORMATS",
    )
    max_provider_concurrency: int = Field(default=6, ge=1, le=64, alias="MAX_PROVIDER_CONCURRENCY")
    demucs_chunk_seconds: float = Field(default=240.0, ge=10.0, alias="DEMUCS_CHUNK_SECONDS")
    subtitle_max_chars_per_line: int = Field(default=42, ge=16, le=80, alias="SUBTITLE_MAX_CHARS_PER_LINE")
    subtitle_max_lines: int = Field(default=2, ge=1, le=4, alias="SUBTITLE_MAX_LINES")

    # Sarvam Model Versions
    sarvam_tts_model: str = Field(default="bulbul:v3", alias="SARVAM_TTS_MODEL")
    sarvam_translation_model: str = Field(default="mayura:v1", alias="SARVAM_TRANSLATION_MODEL")

    # Phase 4: Offline-First Local AI Core & Hardware Runtime
    offline_mode: bool = Field(default=False, alias="OFFLINE_MODE")
    hardware_tier: str = Field(default="auto", alias="VAANIFLOW_HARDWARE_TIER")
    models_dir: str = Field(default="models", alias="MODELS_DIR")
    model_cache_dir: str = Field(default="", alias="MODEL_CACHE_DIR")
    model_manifest_path: str = Field(default="models/manifest.json", alias="MODEL_MANIFEST_PATH")
    vram_budget_gb: float = Field(default=0.0, ge=0.0, alias="VAANIFLOW_VRAM_BUDGET_GB")
    espeak_ng_bin: str = Field(default="espeak-ng", alias="ESPEAK_NG_BIN")
    local_tts_prefer_fast_cpu: bool = Field(default=True, alias="LOCAL_TTS_PREFER_FAST_CPU")

    # Phase 5: Multi-Speaker Diarization, Forced Alignment, Voice Cloning & Indic NLP
    diarization_enabled: bool = Field(default=True, alias="DIARIZATION_ENABLED")
    diarization_chunk_seconds: float = Field(default=300.0, gt=0.0, alias="DIARIZATION_CHUNK_SECONDS")
    speaker_similarity_threshold: float = Field(default=0.72, ge=0.0, le=1.0, alias="SPEAKER_SIMILARITY_THRESHOLD")
    forced_alignment_enabled: bool = Field(default=True, alias="FORCED_ALIGNMENT_ENABLED")
    direct_semantic_qe_enabled: bool = Field(default=False, alias="DIRECT_SEMANTIC_QE_ENABLED")
    sarvam_max_translation_concurrency: int = Field(default=5, ge=1, le=20, alias="SARVAM_MAX_TRANSLATION_CONCURRENCY")
    sarvam_odia_fallback_enabled: bool = Field(default=True, alias="SARVAM_ODIA_FALLBACK_ENABLED")
    sarvam_tts_temperature: float = Field(default=0.6, ge=0.01, le=1.0, alias="SARVAM_TTS_TEMPERATURE")
    allow_cpu_voice_cloning: bool = Field(default=False, alias="ALLOW_CPU_VOICE_CLONING")

    @field_validator("hardware_tier")
    @classmethod
    def validate_hardware_tier(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in VALID_HARDWARE_TIERS:
            raise ValueError(f"Invalid hardware_tier '{v}'; must be one of {sorted(VALID_HARDWARE_TIERS)}")
        return normalized

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "populate_by_name": True,
        "protected_namespaces": ("settings_",),
    }


# Singleton settings instance
settings = Settings()


# Verified on Google FLEURS (n=25/lang, RTX 4050, cuda/float16):
# - 'ta' (Tamil): medium 50.67% WER / 13.66% CER vs large-v3-turbo 64.00% WER / 22.01% CER
# - 'en', 'hi', 'bn': large-v3-turbo is both more accurate and 1.48x-5.68x faster
WHISPER_BENCHMARK_LANGUAGE_OVERRIDES: dict[str, str] = {
    "ta": "medium",
}


def resolve_whisper_model_size(
    cfg: Settings,
    profile: "HardwareProfile",
    source_language: str | None = None,
) -> str:
    """Resolve Whisper model size honoring explicit overrides before benchmark-backed routing.

    Tier 1 (CPU / low-VRAM ``small`` default) is never automatically upgraded to ``medium``.
    """
    if "whisper_model_size" in cfg.model_fields_set:
        return cfg.whisper_model_size
    env_override = os.environ.get("WHISPER_MODEL_SIZE", "").strip()
    if env_override:
        return env_override
    if cfg.whisper_model_size != "base":
        return cfg.whisper_model_size
    tier_val = getattr(profile, "whisper_model_size", "")
    base_size = (
        tier_val
        if isinstance(tier_val, str) and tier_val
        else ("small" if str(getattr(profile, "tier", "")) == "tier1" else "large-v3-turbo")
    )
    if cfg.whisper_language_routing_enabled and source_language and base_size != "small":
        lang_code = source_language.strip().lower()
        routed = WHISPER_BENCHMARK_LANGUAGE_OVERRIDES.get(lang_code)
        if routed:
            return routed
    return base_size


def apply_offline_env_guards(cfg: Settings | None = None) -> None:
    """Set strict zero-egress environment variables only when offline_mode=True."""
    active = cfg if cfg is not None else settings
    if not active.offline_mode:
        return
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TORCH_HOME"] = str(Path(active.models_dir) / "torch_cache")


def build_redis_kwargs(url: str) -> dict[str, Any]:
    """Return TLS 1.3 / mTLS keyword arguments for rediss:// URLs when configured."""
    if not url.lower().startswith("rediss://"):
        return {}
    kwargs: dict[str, Any] = {}
    if settings.redis_ssl_ca_certs.strip():
        kwargs["ssl_ca_certs"] = settings.redis_ssl_ca_certs.strip()
    if settings.redis_ssl_certfile.strip():
        kwargs["ssl_certfile"] = settings.redis_ssl_certfile.strip()
    if settings.redis_ssl_keyfile.strip():
        kwargs["ssl_keyfile"] = settings.redis_ssl_keyfile.strip()
    return kwargs


def resolve_database_url(cfg: Settings | None = None) -> str:
    """Resolve DATABASE_URL, defaulting to zero-daemon SQLite WAL under DATA_DIR."""
    active = cfg if cfg is not None else settings
    configured = active.database_url.strip()
    if configured:
        return configured

    db_path = Path(active.data_dir).resolve() / "vaaniflow.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite+aiosqlite:///{db_path.as_posix()}"
