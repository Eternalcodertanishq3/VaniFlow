"""
Pydantic v2 schema and strict security/license validators for models/manifest.json.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

REVISION_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
GIT_BLOB_SHA1_RE = re.compile(r"^[0-9a-fA-F]{40}$")
MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")

ALLOWED_LANGUAGES = frozenset(
    {"en", "hi", "bn", "te", "mr", "ta", "gu", "kn", "ml", "pa", "or"}
)
ALLOWED_TIERS = ("tier1", "tier2", "tier3")
BANNED_PICKLE_SUFFIXES = (".pt", ".pth", ".pkl", ".pickle", ".ckpt")
BANNED_LICENSE_RE = re.compile(
    r"(?:^|[^a-z])nc(?:[^a-z]|$)"
    r"|non[-_\s]?commercial"
    r"|cpml"
    r"|all\s+rights\s+reserved"
    r"|qwen\s+research"
    r"|lrs2"
    r"|\ba?gpl(?:-[0-9.]+)?\b",
    re.IGNORECASE,
)


class ManifestFile(BaseModel):
    """Single pinned artifact file inside a model manifest entry."""

    path: str
    bytes: int = Field(gt=0)
    sha256: str | None = None
    git_blob_sha1: str | None = None

    @field_validator("path")
    @classmethod
    def validate_relative_path(cls, v: str) -> str:
        normalized = v.replace("\\", "/").strip()
        if not normalized:
            raise ValueError("Manifest file path must not be empty")
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
            raise ValueError(f"Manifest file path must be relative: {v!r}")
        posix = PurePosixPath(normalized)
        if ".." in posix.parts or "." in posix.parts:
            raise ValueError(f"Manifest file path contains unsafe traversal segment: {v!r}")
        return posix.as_posix()

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        if not SHA256_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid SHA-256 digest: {v!r}")
        return cleaned

    @field_validator("git_blob_sha1")
    @classmethod
    def validate_git_blob_sha1(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip().lower()
        if not GIT_BLOB_SHA1_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid Git blob SHA-1 digest: {v!r}")
        return cleaned

    @model_validator(mode="after")
    def validate_digest_present(self) -> "ManifestFile":
        if not self.sha256 and not self.git_blob_sha1:
            raise ValueError(
                f"Manifest file {self.path!r} must pin either sha256 or git_blob_sha1"
            )
        return self


class ModelManifestEntry(BaseModel):
    """Pinned model specification with strict commercial-license and zero-pickle rules."""

    id: str
    source: Literal["huggingface", "torch_hub", "direct"] = "huggingface"
    repo_id: str = ""
    download_url: str | None = None
    revision: str
    files: list[ManifestFile] = Field(min_length=1)
    format: Literal["safetensors", "ctranslate2", "onnx"]
    license_spdx: str
    commercial_safe: bool
    tier: list[Literal["tier1", "tier2", "tier3"]] = Field(min_length=1)
    min_vram_gb: float = Field(default=0.0, ge=0.0)
    min_ram_gb: float = Field(default=0.0, ge=0.0)
    languages: list[str] = Field(min_length=1)
    role: Literal["asr", "mt", "tts", "ser", "embeddings", "separation", "vad", "diarization", "alignment"]
    gated: bool = False
    isolated_weights_only: bool = False

    @field_validator("id")
    @classmethod
    def validate_id(cls, v: str) -> str:
        cleaned = v.strip()
        if not MODEL_ID_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid model id: {v!r}")
        return cleaned

    @field_validator("revision")
    @classmethod
    def validate_revision(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not REVISION_SHA_RE.fullmatch(cleaned):
            raise ValueError(
                f"revision must be an immutable 40-char lowercase hex commit SHA, got {v!r}"
            )
        return cleaned

    @field_validator("commercial_safe")
    @classmethod
    def validate_commercial_safe(cls, v: bool) -> bool:
        if v is not True:
            raise ValueError("Non-commercial models (commercial_safe != True) are forbidden")
        return v

    @field_validator("license_spdx")
    @classmethod
    def validate_license_spdx(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("license_spdx must not be empty")
        if BANNED_LICENSE_RE.search(cleaned):
            raise ValueError(f"Disallowed non-commercial or GPL license: {cleaned!r}")
        return cleaned

    @field_validator("languages")
    @classmethod
    def validate_languages(cls, v: list[str]) -> list[str]:
        invalid = [lang for lang in v if lang not in ALLOWED_LANGUAGES]
        if invalid:
            raise ValueError(f"Unsupported manifest languages: {invalid}")
        return v

    @model_validator(mode="after")
    def validate_source_and_artifact_formats(self) -> "ModelManifestEntry":
        if self.source == "huggingface" and not self.repo_id.strip():
            raise ValueError(f"Model {self.id!r} with source='huggingface' requires repo_id")
        if self.source in {"direct", "torch_hub"} and not (self.download_url or "").strip():
            raise ValueError(f"Model {self.id!r} with source={self.source!r} requires download_url")

        seen_paths: set[str] = set()
        for f in self.files:
            if f.path in seen_paths:
                raise ValueError(f"Duplicate file path {f.path!r} in model {self.id!r}")
            seen_paths.add(f.path)

            lower = f.path.lower()
            if lower.endswith(BANNED_PICKLE_SUFFIXES):
                raise ValueError(
                    f"Banned pickle/checkpoint artifact {f.path!r} in model {self.id!r}"
                )
            if lower.endswith(".th") and not (
                self.source == "direct" and self.isolated_weights_only
            ):
                raise ValueError(
                    f"Raw .th artifact {f.path!r} in model {self.id!r} requires source='direct' and isolated_weights_only=True"
                )
            if lower.endswith(".bin"):
                is_ct2 = self.format == "ctranslate2"
                is_kokoro_voice = self.id == "kokoro-82m-onnx" and lower.startswith("voices/")
                if not (is_ct2 or is_kokoro_voice):
                    raise ValueError(
                        f"Banned raw .bin artifact {f.path!r} in model {self.id!r}"
                    )
        return self


class ModelManifest(BaseModel):
    """Top-level manifest container for pinned commercial-safe offline models."""

    schema_version: str = "1.0.0"
    generated_at: str
    models: list[ModelManifestEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "ModelManifest":
        seen: set[str] = set()
        for entry in self.models:
            if entry.id in seen:
                raise ValueError(f"Duplicate model id in manifest: {entry.id!r}")
            seen.add(entry.id)
        return self

    def get_model(self, model_id: str) -> ModelManifestEntry:
        for entry in self.models:
            if entry.id == model_id:
                return entry
        raise KeyError(f"Model {model_id!r} not found in manifest")

    def models_for_tier(self, tier: str) -> list[ModelManifestEntry]:
        normalized = tier.strip().lower()
        return [entry for entry in self.models if normalized in entry.tier]
