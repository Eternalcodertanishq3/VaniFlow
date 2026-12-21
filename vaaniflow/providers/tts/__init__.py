"""TTS providers."""

from vaaniflow.providers.tts.base import BaseTTSProvider, TTSSynthesisRequest, TTSSynthesisResponse
from vaaniflow.providers.tts.indic_parler_provider import IndicParlerTTSProvider
from vaaniflow.providers.tts.kokoro_provider import KokoroTTSProvider
from vaaniflow.providers.tts.piper_provider import PiperTTSProvider

__all__ = [
    "BaseTTSProvider",
    "TTSSynthesisRequest",
    "TTSSynthesisResponse",
    "IndicParlerTTSProvider",
    "KokoroTTSProvider",
    "PiperTTSProvider",
]
