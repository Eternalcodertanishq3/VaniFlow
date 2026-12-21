"""Transcription providers."""

from vaaniflow.providers.transcription.indic_conformer_provider import (
    INDIC_CONFORMER_SUPPORTED_LANGUAGES,
    IndicConformerProvider,
)
from vaaniflow.providers.transcription.whisper_provider import (
    WHISPER_SUPPORTED_LANGUAGES,
    WhisperProvider,
)

__all__ = [
    "INDIC_CONFORMER_SUPPORTED_LANGUAGES",
    "IndicConformerProvider",
    "WHISPER_SUPPORTED_LANGUAGES",
    "WhisperProvider",
]
