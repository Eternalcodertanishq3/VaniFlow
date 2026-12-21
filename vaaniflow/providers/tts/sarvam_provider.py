"""
Sarvam AI TTS Provider implementation.
Primary provider for Indian language text-to-speech.
"""

import asyncio

import aiohttp
import structlog

from vaaniflow.config import settings
from vaaniflow.exceptions import (
    AuthenticationError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    TTSError,
)
from vaaniflow.providers.tts.base import BaseTTSProvider, TTSSynthesisRequest, TTSSynthesisResponse
from vaaniflow.utils.logging import redact_sensitive_text
from vaaniflow.utils.retry import no_retry_on_auth_error, retry_on_rate_limit, retry_on_server_error

log = structlog.get_logger(__name__)

SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"
SARVAM_SUPPORTED_LANGUAGES = {
    "hi",
    "bn",
    "te",
    "mr",
    "ta",
    "gu",
    "kn",
    "ml",
    "pa",
    "or",
    "en",
}

# Full official Sarvam bulbul:v3 speaker roster (37 named speakers)
SARVAM_V3_SPEAKERS: list[dict[str, str]] = [
    {"id": "shubh", "name": "Shubh", "gender": "Male", "description": "Default bulbul:v3 - Clear & Balanced"},
    {"id": "aditya", "name": "Aditya", "gender": "Male", "description": "bulbul:v3 - Clear & Authoritative"},
    {"id": "ritu", "name": "Ritu", "gender": "Female", "description": "bulbul:v3 - Expressive & Warm"},
    {"id": "priya", "name": "Priya", "gender": "Female", "description": "bulbul:v3 - Bright & Friendly"},
    {"id": "neha", "name": "Neha", "gender": "Female", "description": "bulbul:v3 - Calm & Conversational"},
    {"id": "simran", "name": "Simran", "gender": "Female", "description": "bulbul:v3 - Expressive & Natural"},
    {"id": "pooja", "name": "Pooja", "gender": "Female", "description": "bulbul:v3 - Warm & Clear"},
    {"id": "rahul", "name": "Rahul", "gender": "Male", "description": "bulbul:v3 - Warm & Natural"},
    {"id": "rohan", "name": "Rohan", "gender": "Male", "description": "bulbul:v3 - Energetic & Clear"},
    {"id": "kavya", "name": "Kavya", "gender": "Female", "description": "bulbul:v3 - Soft & Professional"},
    {"id": "amit", "name": "Amit", "gender": "Male", "description": "bulbul:v3 - Conversational Male"},
    {"id": "dev", "name": "Dev", "gender": "Male", "description": "bulbul:v3 - Professional Male"},
    {"id": "ishita", "name": "Ishita", "gender": "Female", "description": "bulbul:v3 - Crisp & Clear"},
    {"id": "shreya", "name": "Shreya", "gender": "Female", "description": "bulbul:v3 - Bright & Articulate"},
    {"id": "ratan", "name": "Ratan", "gender": "Male", "description": "bulbul:v3 - Deep & Formal"},
    {"id": "varun", "name": "Varun", "gender": "Male", "description": "bulbul:v3 - Neutral Narrative"},
    {"id": "manan", "name": "Manan", "gender": "Male", "description": "bulbul:v3 - Friendly & Smooth"},
    {"id": "sumit", "name": "Sumit", "gender": "Male", "description": "bulbul:v3 - Steady & Clear"},
    {"id": "roopa", "name": "Roopa", "gender": "Female", "description": "bulbul:v3 - Melodic & Natural"},
    {"id": "kabir", "name": "Kabir", "gender": "Male", "description": "bulbul:v3 - Deep & Resonant"},
    {"id": "aayan", "name": "Aayan", "gender": "Male", "description": "bulbul:v3 - Youthful & Clear"},
    {"id": "ashutosh", "name": "Ashutosh", "gender": "Male", "description": "bulbul:v3 - Authoritative & Formal"},
    {"id": "advait", "name": "Advait", "gender": "Male", "description": "bulbul:v3 - Calm & Measured"},
    {"id": "anand", "name": "Anand", "gender": "Male", "description": "bulbul:v3 - Warm & Expressive"},
    {"id": "tanya", "name": "Tanya", "gender": "Female", "description": "bulbul:v3 - Lively & Clear"},
    {"id": "tarun", "name": "Tarun", "gender": "Male", "description": "bulbul:v3 - Clear & Direct"},
    {"id": "sunny", "name": "Sunny", "gender": "Male", "description": "bulbul:v3 - Upbeat & Friendly"},
    {"id": "mani", "name": "Mani", "gender": "Male", "description": "bulbul:v3 - Conversational South Indian"},
    {"id": "gokul", "name": "Gokul", "gender": "Male", "description": "bulbul:v3 - Warm & Steady"},
    {"id": "vijay", "name": "Vijay", "gender": "Male", "description": "bulbul:v3 - Clear & Confident"},
    {"id": "shruti", "name": "Shruti", "gender": "Female", "description": "bulbul:v3 - Gentle & Clear"},
    {"id": "suhani", "name": "Suhani", "gender": "Female", "description": "bulbul:v3 - Pleasant & Natural"},
    {"id": "mohit", "name": "Mohit", "gender": "Male", "description": "bulbul:v3 - Clear & Balanced"},
    {"id": "kavitha", "name": "Kavitha", "gender": "Female", "description": "bulbul:v3 - Expressive South Indian"},
    {"id": "rehan", "name": "Rehan", "gender": "Male", "description": "bulbul:v3 - Smooth & Modern"},
    {"id": "soham", "name": "Soham", "gender": "Male", "description": "bulbul:v3 - Natural & Clear"},
    {"id": "rupali", "name": "Rupali", "gender": "Female", "description": "bulbul:v3 - Rich & Expressive"},
]

# Default Sarvam voice per language (bulbul:v3 compatible)
SARVAM_DEFAULT_VOICES = {
    "hi": "shubh",   # Default bulbul:v3
    "bn": "roopa",   # Female Bengali
    "te": "kavitha", # Female Telugu
    "mr": "soham",   # Male Marathi
    "ta": "vijay",   # Male Tamil
    "gu": "pooja",   # Female Gujarati
    "kn": "shubh",   # Male Kannada
    "ml": "kavitha", # Female Malayalam
    "pa": "anand",   # Male Punjabi
    "or": "shubh",   # Male Odia
    "en": "aditya",  # Male English
}

# Backward-compatible aliases from legacy bulbul:v1 names to official bulbul:v3 speakers
SARVAM_VOICE_MAP = {
    "arvind": "aditya",
    "amartya": "aditya",
    "ratan": "ratan",
    "meera": "simran",
    "kavya": "kavya",
    "anvita": "priya",
}
SARVAM_DEPRECATED_VOICE_ALIASES = {
    "arvind": "aditya",
    "amartya": "aditya",
    "meera": "simran",
    "anvita": "priya",
}

# Sarvam language code mapping (Odia uses od-IN per official docs.sarvam.ai)
SARVAM_LANG_MAP = {
    "en": "en-IN",
    "hi": "hi-IN",
    "bn": "bn-IN",
    "te": "te-IN",
    "mr": "mr-IN",
    "ta": "ta-IN",
    "gu": "gu-IN",
    "kn": "kn-IN",
    "ml": "ml-IN",
    "pa": "pa-IN",
    "or": "od-IN",
}
SARVAM_ODIA_FALLBACK_CODE = "or-IN"


class SarvamTTSProvider(BaseTTSProvider):
    """Sarvam AI TTS provider — optimized for Indian languages."""

    provider_name = "sarvam"

    def __init__(self):
        self.api_key = settings.sarvam_api_key
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=settings.provider_timeout_seconds)
            self._session = aiohttp.ClientSession(
                headers={
                    "API-Subscription-Key": self.api_key,
                    "Content-Type": "application/json",
                },
                timeout=timeout,
            )
        return self._session

    def supports_language(self, language_code: str) -> bool:
        return language_code in SARVAM_SUPPORTED_LANGUAGES

    @no_retry_on_auth_error
    @retry_on_rate_limit(max_attempts=3)
    @retry_on_server_error(max_attempts=2)
    async def synthesize(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
        """Synthesize speech using Sarvam AI TTS API (bulbul:v3 contract by default)."""
        lang_code = request.language
        sarvam_lang = SARVAM_LANG_MAP.get(lang_code, lang_code)
        raw_voice = request.voice_id or SARVAM_DEFAULT_VOICES.get(lang_code, "shubh")
        if raw_voice in SARVAM_DEPRECATED_VOICE_ALIASES:
            log.warning(
                "sarvam_deprecated_voice_alias",
                requested=raw_voice,
                mapped_to=SARVAM_DEPRECATED_VOICE_ALIASES[raw_voice],
            )
        voice = SARVAM_VOICE_MAP.get(raw_voice, raw_voice)
        model = str(settings.sarvam_tts_model)
        is_legacy_model = model.startswith(("bulbul:v1", "bulbul:v2"))

        payload = self._build_payload(request, sarvam_lang, voice, model, is_legacy_model)

        session = await self._get_session()
        try:
            async with session.post(SARVAM_TTS_URL, json=payload) as resp:
                if resp.status == 400 and lang_code == "or" and sarvam_lang == "od-IN" and settings.sarvam_odia_fallback_enabled:
                    log.warning("sarvam_tts_odia_retrying_or_in")
                    fallback_payload = self._build_payload(
                        request, SARVAM_ODIA_FALLBACK_CODE, voice, model, is_legacy_model
                    )
                    return await self._execute_post(session, fallback_payload)
                return await self._handle_response(resp)
        except asyncio.TimeoutError:
            raise ProviderTimeoutError(
                self.provider_name,
                f"Sarvam TTS timed out after {settings.provider_timeout_seconds}s",
            )

    @staticmethod
    def _build_payload(
        request: TTSSynthesisRequest,
        sarvam_lang: str,
        voice: str,
        model: str,
        is_legacy_model: bool,
    ) -> dict[str, object]:
        if is_legacy_model:
            return {
                "inputs": [request.text],
                "target_language_code": sarvam_lang,
                "speaker": voice,
                "pitch": request.pitch,
                "pace": request.speaking_rate,
                "loudness": min(2.5, max(0.5, request.loudness)),
                "speech_sample_rate": 22050,
                "enable_preprocessing": True,
                "model": model,
            }
        # Official bulbul:v3 REST contract (no deprecated pitch/loudness fields)
        temperature = (
            request.temperature
            if request.temperature is not None
            else settings.sarvam_tts_temperature
        )
        return {
            "text": request.text,
            "language_code": sarvam_lang,
            "speaker": voice,
            "pace": max(0.5, min(2.0, request.speaking_rate)),
            "temperature": max(0.01, min(1.0, float(temperature))),
            "speech_sample_rate": 22050,
            "output_audio_codec": "wav",
            "enable_preprocessing": True,
            "model": model,
        }

    async def _execute_post(
        self, session: aiohttp.ClientSession, payload: dict[str, object]
    ) -> TTSSynthesisResponse:
        async with session.post(SARVAM_TTS_URL, json=payload) as resp:
            return await self._handle_response(resp)

    async def _handle_response(self, resp: aiohttp.ClientResponse) -> TTSSynthesisResponse:
        if resp.status == 429:
            raise RateLimitError(self.provider_name, "Rate limited by Sarvam TTS")
        if resp.status in (401, 403):
            raise AuthenticationError(
                self.provider_name, f"Invalid Sarvam API key. Status: {resp.status}"
            )
        if resp.status == 400:
            err_msg = redact_sensitive_text(await resp.text())
            log.warning("sarvam_tts_bad_request", error=err_msg)
            raise TTSError(f"Sarvam TTS bad request (HTTP 400): {err_msg}")
        if resp.status >= 500:
            raise ProviderServerError(
                self.provider_name, f"Sarvam TTS server error: {resp.status}"
            )

        resp.raise_for_status()
        data = await resp.json()

        audios = data.get("audios", [])
        if not audios:
            raise TTSError("No audio returned from Sarvam TTS")

        import base64

        audio_bytes = base64.b64decode(audios[0])
        return TTSSynthesisResponse(
            audio_bytes=audio_bytes,
            duration_ms=len(audio_bytes) / 44100 * 1000,  # 22050Hz × 2 bytes
            provider=self.provider_name,
        )

    async def health_check(self) -> bool:
        """Check if Sarvam TTS is reachable."""
        try:
            request = TTSSynthesisRequest(text="test", language="hi")
            await self.synthesize(request)
            return True
        except Exception:
            return False

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
