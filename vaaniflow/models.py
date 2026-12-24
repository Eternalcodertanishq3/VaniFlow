"""
All data models using Pydantic v2.
Sarvam wants typed Python — every input/output/config must be typed.
"""

import re
import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

VOICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class SupportedLanguage(StrEnum):
    """10+ Indian languages supported by VaaniFlow."""

    AUTO = "auto"
    HINDI = "hi"
    BENGALI = "bn"
    TELUGU = "te"
    MARATHI = "mr"
    TAMIL = "ta"
    GUJARATI = "gu"
    KANNADA = "kn"
    MALAYALAM = "ml"
    PUNJABI = "pa"
    ODIA = "or"
    ENGLISH = "en"


class TTSProvider(StrEnum):
    ELEVENLABS = "elevenlabs"
    SARVAM = "sarvam"
    GTTS = "gtts"  # deprecated fallback
    INDIC_PARLER = "indic_parler"
    KOKORO = "kokoro"
    PIPER = "piper"
    INDIC_F5 = "indicf5"
    CHATTERBOX = "chatterbox"


CLONING_TTS_PROVIDERS = frozenset({TTSProvider.INDIC_F5, TTSProvider.CHATTERBOX})


class TranslationProvider(StrEnum):
    GOOGLE = "google"
    SARVAM = "sarvam"
    INDICTRANS2 = "indictrans2"


class TranscriptionProvider(StrEnum):
    WHISPER = "whisper"
    ASSEMBLY = "assemblyai"
    INDIC_CONFORMER = "indic_conformer"


class JobStatus(StrEnum):
    PENDING = "pending"
    QUEUED = "queued"
    TRANSCRIBING = "transcribing"
    TRANSLATING = "translating"
    SYNTHESIZING = "synthesizing"
    STITCHING = "stitching"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    FAILED = "failed"


class DubbingJobConfig(BaseModel):
    """
    Configuration for a single dubbing job.
    Pydantic v2 with full validation.
    """

    source_language: SupportedLanguage = SupportedLanguage.AUTO
    target_language: SupportedLanguage
    tts_provider: TTSProvider = TTSProvider.SARVAM
    translation_provider: TranslationProvider = TranslationProvider.SARVAM
    transcription_provider: TranscriptionProvider = TranscriptionProvider.WHISPER
    preserve_timing: bool = True
    preserve_ambient: bool = True
    voice_id: Optional[str] = None
    speaker_gender: Literal["Male", "Female"] = Field(
        default="Male", description="Speaker gender for Sarvam translation (Male/Female)"
    )
    translation_mode: Literal["formal", "informal"] = Field(
        default="formal", description="Translation mode (formal/informal)"
    )
    loudness: float = Field(default=1.5, ge=0.5, le=2.5, description="TTS loudness multiplier")
    burn_subtitles: bool = Field(
        default=False, description="Hardcode/burn generated subtitles into output video"
    )
    max_retries: int = Field(default=3, ge=1, le=5)
    timeout_seconds: int = Field(default=30, ge=5, le=120)
    # Phase 5: Multi-speaker diarization, voice casting, cloning consent & glossary
    enable_diarization: bool = True
    speaker_voice_map: dict[str, str] = Field(default_factory=dict)
    glossary: dict[str, str] = Field(default_factory=dict)
    enable_voice_cloning: bool = False
    clone_consent_attested: bool = False

    @field_validator("voice_id")
    @classmethod
    def validate_voice_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        if not VOICE_ID_PATTERN.fullmatch(v):
            raise ValueError("voice_id must match ^[A-Za-z0-9_-]{1,64}$")
        return v

    @field_validator("speaker_voice_map")
    @classmethod
    def validate_speaker_voice_map(cls, v: dict[str, str]) -> dict[str, str]:
        for spk, vid in v.items():
            if not spk or not VOICE_ID_PATTERN.fullmatch(spk):
                raise ValueError(f"Invalid speaker_id key in speaker_voice_map: {spk!r}")
            if not VOICE_ID_PATTERN.fullmatch(vid):
                raise ValueError(f"Invalid voice_id in speaker_voice_map for {spk!r}: {vid!r}")
        return v

    @field_validator("target_language")
    @classmethod
    def source_and_target_must_differ(cls, v, info):
        if (
            "source_language" in info.data
            and info.data["source_language"] != SupportedLanguage.AUTO
            and v == info.data["source_language"]
        ):
            raise ValueError("Source and target language must be different")
        return v

    @model_validator(mode="after")
    def validate_cloning_consent(self) -> "DubbingJobConfig":
        if (
            self.enable_voice_cloning or self.tts_provider in CLONING_TTS_PROVIDERS
        ) and not self.clone_consent_attested:
            raise ValueError(
                "Zero-shot voice cloning requires explicit clone_consent_attested=True"
            )
        return self


class WordTimestamp(BaseModel):
    """Word-level forced alignment timestamp."""

    word: str
    start_ms: float
    end_ms: float
    score: Optional[float] = None


class SpeakerProfile(BaseModel):
    """Per-speaker profile discovered via diarization or configured via voice casting."""

    speaker_id: str
    display_name: str = ""
    detected_gender: Literal["Male", "Female", "Unknown"] = "Unknown"
    target_voice_id: Optional[str] = None
    clone_reference_artifact_id: Optional[str] = None
    clone_consent_attested: bool = False
    embedding_centroid: Optional[list[float]] = None

    @field_validator("speaker_id")
    @classmethod
    def validate_speaker_id(cls, v: str) -> str:
        cleaned = v.strip()
        if not VOICE_ID_PATTERN.fullmatch(cleaned):
            raise ValueError(f"Invalid speaker_id: {v!r}")
        return cleaned

    @field_validator("target_voice_id")
    @classmethod
    def validate_target_voice_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        if not VOICE_ID_PATTERN.fullmatch(v):
            raise ValueError("target_voice_id must match ^[A-Za-z0-9_-]{1,64}$")
        return v


class SpeakerUpdateRequest(BaseModel):
    """Partial update payload for PATCH /jobs/{job_id}/speakers/{speaker_id}."""

    display_name: Optional[str] = Field(default=None, max_length=128)
    detected_gender: Optional[Literal["Male", "Female", "Unknown"]] = None
    target_voice_id: Optional[str] = None
    clone_reference_artifact_id: Optional[str] = Field(default=None, max_length=64)
    clone_consent_attested: Optional[bool] = None

    @field_validator("target_voice_id")
    @classmethod
    def validate_target_voice_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        if not VOICE_ID_PATTERN.fullmatch(v):
            raise ValueError("target_voice_id must match ^[A-Za-z0-9_-]{1,64}$")
        return v


class AudioSegment(BaseModel):
    """A single transcribed/translated audio segment with timing."""

    index: int
    start_ms: float
    end_ms: float
    duration_ms: float
    original_text: str
    translated_text: Optional[str] = None
    audio_bytes: Optional[bytes] = None
    speaker_id: Optional[str] = None
    word_timestamps: Optional[list[WordTimestamp]] = None

    model_config = {"arbitrary_types_allowed": True}


class TranscriptionResult(BaseModel):
    """Output from transcription provider."""

    segments: list[AudioSegment]
    source_language: str
    total_duration_ms: float
    provider_used: TranscriptionProvider
    speakers: list[SpeakerProfile] = Field(default_factory=list)


class TranslationResult(BaseModel):
    """Output from translation provider."""

    segments: list[AudioSegment]
    source_language: SupportedLanguage
    target_language: SupportedLanguage
    provider_used: TranslationProvider
    cache_hits: int = 0


class TTSResult(BaseModel):
    """Output from TTS provider."""

    segments: list[AudioSegment]
    provider_used: TTSProvider
    total_audio_bytes: int


class DubbingJob(BaseModel):
    """Full dubbing job state — persisted in SQLite WAL / PostgreSQL (or optional Redis)."""

    job_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    owner_id: str = Field(default="local_admin")
    tenant_id: str = Field(default="local")
    status: JobStatus = JobStatus.PENDING
    config: DubbingJobConfig
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    error_message: Optional[str] = None
    error_code: Optional[str] = None
    output_path: Optional[str] = None
    input_path: Optional[str] = None
    input_sha256: Optional[str] = None
    current_stage: Optional[str] = None
    cancel_requested: bool = False
    worker_id: Optional[str] = None
    lease_expires_at: Optional[datetime] = None
    attempt_count: int = 0
    progress_pct: float = 0.0


class DubbingJobRequest(BaseModel):
    """API request to create a dubbing job."""

    target_language: SupportedLanguage
    source_language: SupportedLanguage = SupportedLanguage.ENGLISH
    tts_provider: TTSProvider = TTSProvider.SARVAM
    translation_provider: Optional[TranslationProvider] = None
    transcription_provider: Optional[TranscriptionProvider] = None
    voice_id: Optional[str] = None
    speaker_gender: Literal["Male", "Female"] = Field(
        default="Male", description="Speaker gender (Male/Female)"
    )
    translation_mode: Literal["formal", "informal"] = Field(
        default="formal", description="Translation mode (formal/informal)"
    )
    loudness: float = Field(default=1.5, ge=0.5, le=2.5, description="TTS loudness")
    preserve_ambient: bool = Field(
        default=True, description="Preserve background music/ambient audio"
    )
    enable_diarization: bool = Field(
        default=True, description="Enable multi-speaker diarization and voice consistency"
    )
    speaker_voice_map: dict[str, str] = Field(
        default_factory=dict, description="Optional mapping of speaker_id -> target voice_id"
    )
    glossary: dict[str, str] = Field(
        default_factory=dict, description="Optional source->target glossary terms"
    )
    enable_voice_cloning: bool = Field(
        default=False, description="Enable zero-shot voice cloning (requires consent attestation)"
    )
    clone_consent_attested: bool = Field(
        default=False, description="Explicit attestation of speaker consent for voice cloning"
    )

    @field_validator("voice_id")
    @classmethod
    def validate_voice_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        if not VOICE_ID_PATTERN.fullmatch(v):
            raise ValueError("voice_id must match ^[A-Za-z0-9_-]{1,64}$")
        return v

    def to_config(self) -> DubbingJobConfig:
        """Convert API request to internal job config."""
        return DubbingJobConfig(
            source_language=self.source_language,
            target_language=self.target_language,
            tts_provider=self.tts_provider,
            translation_provider=(
                self.translation_provider
                if self.translation_provider is not None
                else TranslationProvider.SARVAM
            ),
            transcription_provider=(
                self.transcription_provider
                if self.transcription_provider is not None
                else TranscriptionProvider.WHISPER
            ),
            voice_id=self.voice_id,
            speaker_gender=self.speaker_gender,
            translation_mode=self.translation_mode,
            loudness=self.loudness,
            preserve_ambient=self.preserve_ambient,
            enable_diarization=self.enable_diarization,
            speaker_voice_map=self.speaker_voice_map,
            glossary=self.glossary,
            enable_voice_cloning=self.enable_voice_cloning,
            clone_consent_attested=self.clone_consent_attested,
        )


class SegmentUpdateRequest(BaseModel):
    """Partial update payload for PATCH /jobs/{job_id}/segments/{idx}."""

    speaker_id: Optional[str] = None
    start_ms: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    end_ms: Optional[float] = Field(default=None, ge=0.0, allow_inf_nan=False)
    original_text: Optional[str] = Field(default=None, max_length=10000)
    translated_text: Optional[str] = Field(default=None, max_length=10000)

    @field_validator("speaker_id")
    @classmethod
    def validate_speaker_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None or v == "":
            return None
        cleaned = v.strip()
        if not VOICE_ID_PATTERN.fullmatch(cleaned):
            raise ValueError("speaker_id must match ^[A-Za-z0-9_-]{1,64}$")
        return cleaned

    @model_validator(mode="after")
    def validate_times(self) -> "SegmentUpdateRequest":
        if (
            self.start_ms is not None
            and self.end_ms is not None
            and self.end_ms <= self.start_ms
        ):
            raise ValueError("end_ms must be greater than start_ms")
        return self


class DubbingJobResponse(BaseModel):
    """API response for job creation/status."""

    job_id: str
    status: JobStatus
    progress_pct: float
    output_url: Optional[str] = None
    error: Optional[str] = None
    source_language: Optional[str] = None
    target_language: Optional[str] = None
    tts_provider: Optional[str] = None
    translation_provider: Optional[str] = None
    current_stage: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    has_video: Optional[bool] = None
