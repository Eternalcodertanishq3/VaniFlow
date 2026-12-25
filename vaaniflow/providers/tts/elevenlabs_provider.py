"""
ElevenLabs TTS Provider implementation.
Shows how to translate HTTP errors into our custom exception hierarchy.
"""

import asyncio
import io
import wave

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
from vaaniflow.models import VOICE_ID_PATTERN
from vaaniflow.providers.tts.base import BaseTTSProvider, TTSSynthesisRequest, TTSSynthesisResponse
from vaaniflow.utils.retry import no_retry_on_auth_error, retry_on_rate_limit, retry_on_server_error

log = structlog.get_logger(__name__)

# eleven_multilingual_v2 supports only en, hi, ta among VaaniFlow's 11 target languages.
ELEVENLABS_SUPPORTED_LANGUAGES = {"en", "hi", "ta"}

ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"

# MPEG-1 Layer III bitrate table (kbps) and sample rate table (Hz)
_MPEG1_L3_BITRATES = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MPEG2_L3_BITRATES = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)
_MPEG1_SR = (44100, 48000, 32000, 0)
_MPEG2_SR = (22050, 24000, 16000, 0)
_MPEG25_SR = (11025, 12000, 8000, 0)


def estimate_audio_duration_ms(audio_bytes: bytes) -> float:
    """Parse WAV header or MPEG Layer III frame headers for accurate duration (ms)."""
    if not audio_bytes:
        return 0.0
    if audio_bytes.startswith(b"RIFF") and b"WAVE" in audio_bytes[:16]:
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                sr = wf.getframerate()
                if sr > 0:
                    return (wf.getnframes() / float(sr)) * 1000.0
        except Exception:
            pass

    # Skip optional ID3v2 header
    offset = 0
    if len(audio_bytes) >= 10 and audio_bytes[:3] == b"ID3":
        tag_size = (
            ((audio_bytes[6] & 0x7F) << 21)
            | ((audio_bytes[7] & 0x7F) << 14)
            | ((audio_bytes[8] & 0x7F) << 7)
            | (audio_bytes[9] & 0x7F)
        )
        offset = 10 + tag_size

    # Walk MP3 frame headers
    total_ms = 0.0
    frames = 0
    n = len(audio_bytes)
    pos = offset
    while pos + 4 <= n:
        b0, b1, b2 = audio_bytes[pos], audio_bytes[pos + 1], audio_bytes[pos + 2]
        if b0 == 0xFF and (b1 & 0xE0) == 0xE0:
            version_bits = (b1 >> 3) & 0x03
            layer_bits = (b1 >> 1) & 0x03
            br_idx = (b2 >> 4) & 0x0F
            sr_idx = (b2 >> 2) & 0x03
            padding = (b2 >> 1) & 0x01
            if layer_bits == 0x01 and version_bits != 0x01:
                if version_bits == 0x03:  # MPEG-1
                    bitrate = _MPEG1_L3_BITRATES[br_idx] * 1000
                    sr = _MPEG1_SR[sr_idx]
                    samples_per_frame = 1152
                    coef = 144
                else:  # MPEG-2 / 2.5
                    bitrate = _MPEG2_L3_BITRATES[br_idx] * 1000
                    sr = _MPEG2_SR[sr_idx] if version_bits == 0x02 else _MPEG25_SR[sr_idx]
                    samples_per_frame = 576
                    coef = 72
                if bitrate > 0 and sr > 0:
                    frame_len = (coef * bitrate) // sr + padding
                    if frame_len >= 4 and pos + frame_len <= n:
                        total_ms += (samples_per_frame / float(sr)) * 1000.0
                        frames += 1
                        pos += frame_len
                        continue
        pos += 1
        if frames == 0 and pos - offset > 4096:
            break

    if frames > 0:
        return round(total_ms, 2)
    return len(audio_bytes) / 16.0  # 128 kbps MP3 fallback (16 bytes/ms)


class ElevenLabsProvider(BaseTTSProvider):
    provider_name = "elevenlabs"

    def __init__(self):
        self.api_key = settings.elevenlabs_api_key
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            from vaaniflow.crypto.tls import build_outbound_ssl_context

            ssl_ctx = build_outbound_ssl_context(settings)
            connector = aiohttp.TCPConnector(ssl=ssl_ctx) if ssl_ctx is not None else None
            timeout = aiohttp.ClientTimeout(total=settings.provider_timeout_seconds)
            self._session = aiohttp.ClientSession(
                headers={"xi-api-key": self.api_key},
                timeout=timeout,
                connector=connector,
            )
        return self._session

    def supports_language(self, language_code: str) -> bool:
        return language_code in ELEVENLABS_SUPPORTED_LANGUAGES

    @no_retry_on_auth_error
    @retry_on_rate_limit(max_attempts=3)
    @retry_on_server_error(max_attempts=2)
    async def synthesize(self, request: TTSSynthesisRequest) -> TTSSynthesisResponse:
        lang = str(request.language).strip().lower()
        if not self.supports_language(lang):
            raise TTSError(
                f"ElevenLabs eleven_multilingual_v2 does not support language '{lang}' "
                f"(supported: {sorted(ELEVENLABS_SUPPORTED_LANGUAGES)})"
            )
        voice_id = request.voice_id or DEFAULT_VOICE_ID
        if not VOICE_ID_PATTERN.fullmatch(voice_id):
            raise TTSError("Invalid voice_id format")
        url = ELEVENLABS_TTS_URL.format(voice_id=voice_id)
        speed = max(0.7, min(1.2, float(request.speaking_rate)))
        stability = max(0.0, min(1.0, float(request.stability)))
        payload = {
            "text": request.text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": stability,
                "similarity_boost": 0.75,
                "speed": speed,
            },
        }

        session = await self._get_session()
        try:
            async with session.post(url, json=payload) as resp:
                # Distinguish error types — this is exactly what Sarvam wants
                if resp.status == 429:
                    retry_after = resp.headers.get("Retry-After", "unknown")
                    raise RateLimitError(self.provider_name, f"Rate limited. Retry-After: {retry_after}")
                if resp.status in (401, 403):
                    raise AuthenticationError(self.provider_name, f"Invalid API key. Status: {resp.status}")
                if resp.status >= 500:
                    raise ProviderServerError(self.provider_name, f"Server error. Status: {resp.status}")

                resp.raise_for_status()
                audio_bytes = await resp.read()

                return TTSSynthesisResponse(
                    audio_bytes=audio_bytes,
                    duration_ms=estimate_audio_duration_ms(audio_bytes),
                    provider=self.provider_name,
                )

        except asyncio.TimeoutError as e:
            raise ProviderTimeoutError(
                self.provider_name, f"Request timed out after {settings.provider_timeout_seconds}s"
            ) from e

    async def health_check(self) -> bool:
        try:
            session = await self._get_session()
            async with session.get("https://api.elevenlabs.io/v1/user") as resp:
                return resp.status == 200
        except Exception:
            return False

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
