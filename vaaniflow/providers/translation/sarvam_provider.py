"""
Sarvam AI Translation API provider.
Primary provider for Indian language translation.
"""

import asyncio
from enum import Enum
from typing import Any

import aiohttp
import structlog

from vaaniflow.config import settings
from vaaniflow.exceptions import (
    AuthenticationError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    TranslationError,
)
from vaaniflow.models import SupportedLanguage
from vaaniflow.providers.translation.base import BaseTranslationProvider
from vaaniflow.providers.translation.glossary import (
    lock_glossary_terms,
    restore_glossary_terms,
    split_text_for_limit,
)
from vaaniflow.utils.logging import redact_sensitive_text
from vaaniflow.utils.retry import no_retry_on_auth_error, retry_on_rate_limit, retry_on_server_error

log = structlog.get_logger(__name__)

SARVAM_TRANSLATE_URL = "https://api.sarvam.ai/translate"
SARVAM_MAX_CHARS = 900  # Strictly below mayura:v1 1,000-char limit
SARVAM_SUPPORTED_LANGUAGES = {
    "en",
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
}

# Sarvam language codes (Odia uses od-IN per official docs.sarvam.ai)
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


class SarvamTranslationProvider(BaseTranslationProvider):
    """Sarvam AI Translation API provider — optimized for Indian languages."""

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
    async def translate(
        self,
        text: str,
        source_language: SupportedLanguage | str,
        target_language: SupportedLanguage | str,
        speaker_gender: str | None = None,
        translation_mode: str | None = None,
        glossary: dict[str, str] | None = None,
        context_prev: str | None = None,
        context_next: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Translate text using Sarvam AI API (chunking <= 900 chars + glossary preservation)."""
        source = (
            source_language.value
            if isinstance(source_language, Enum)
            else str(source_language)
        )
        target = (
            target_language.value
            if isinstance(target_language, Enum)
            else str(target_language)
        )

        if not text or not text.strip():
            return text

        if source == target:
            return text

        source_sarvam = SARVAM_LANG_MAP.get(source, source)
        target_sarvam = SARVAM_LANG_MAP.get(target, target)

        if source_sarvam == target_sarvam:
            return text

        active_glossary = glossary if glossary is not None else kwargs.get("glossary")
        locked_text, replacements = lock_glossary_terms(text, active_glossary)
        chunks = split_text_for_limit(locked_text, max_chars=SARVAM_MAX_CHARS)

        gender = speaker_gender or kwargs.get("speaker_gender") or "Male"
        mode = translation_mode or kwargs.get("translation_mode") or "formal"

        if context_prev or context_next:
            log.debug(
                "sarvam_translate_with_context",
                has_prev=bool(context_prev),
                has_next=bool(context_next),
                source=source,
                target=target,
            )

        session = await self._get_session()
        translated_chunks: list[str] = []
        for chunk in chunks:
            translated_chunk = await self._translate_single_chunk(
                session,
                chunk,
                source,
                target,
                source_sarvam,
                target_sarvam,
                gender,
                mode,
            )
            translated_chunks.append(translated_chunk)

        combined = " ".join(translated_chunks)
        return restore_glossary_terms(combined, replacements)

    async def _translate_single_chunk(
        self,
        session: aiohttp.ClientSession,
        text: str,
        source: str,
        target: str,
        source_sarvam: str,
        target_sarvam: str,
        gender: str,
        mode: str,
    ) -> str:
        payload = {
            "input": text,
            "source_language_code": source_sarvam,
            "target_language_code": target_sarvam,
            "speaker_gender": gender,
            "mode": mode,
            "model": settings.sarvam_translation_model,
            "enable_preprocessing": True,
        }

        try:
            async with session.post(SARVAM_TRANSLATE_URL, json=payload) as resp:
                if (
                    resp.status == 400
                    and settings.sarvam_odia_fallback_enabled
                    and (source_sarvam == "od-IN" or target_sarvam == "od-IN")
                ):
                    err_body = await resp.text()
                    log.warning(
                        "sarvam_translate_odia_retrying_or_in",
                        error=redact_sensitive_text(err_body),
                    )
                    fb_src = SARVAM_ODIA_FALLBACK_CODE if source_sarvam == "od-IN" else source_sarvam
                    fb_tgt = SARVAM_ODIA_FALLBACK_CODE if target_sarvam == "od-IN" else target_sarvam
                    fb_payload = {
                        **payload,
                        "source_language_code": fb_src,
                        "target_language_code": fb_tgt,
                    }
                    async with session.post(SARVAM_TRANSLATE_URL, json=fb_payload) as fb_resp:
                        return await self._parse_translate_response(fb_resp, source, target, len(text))
                return await self._parse_translate_response(resp, source, target, len(text))
        except asyncio.TimeoutError:
            raise ProviderTimeoutError(
                self.provider_name,
                f"Sarvam request timed out after {settings.provider_timeout_seconds}s",
            )

    async def _parse_translate_response(
        self,
        resp: aiohttp.ClientResponse,
        source: str,
        target: str,
        input_length: int,
    ) -> str:
        if resp.status == 429:
            raise RateLimitError(self.provider_name, "Rate limited by Sarvam API")
        if resp.status in (401, 403):
            raise AuthenticationError(
                self.provider_name, f"Invalid Sarvam API key. Status: {resp.status}"
            )
        if resp.status >= 500:
            raise ProviderServerError(
                self.provider_name, f"Sarvam server error: {resp.status}"
            )
        if resp.status == 400:
            err_msg = redact_sensitive_text(await resp.text())
            log.warning("sarvam_translate_bad_request", error=err_msg, source=source, target=target)
            raise TranslationError(f"Sarvam translation bad request (HTTP 400): {err_msg}")

        resp.raise_for_status()
        data = await resp.json()

        translated_text = data.get("translated_text", "")
        if not translated_text:
            raise TranslationError("No translation returned from Sarvam API")

        log.debug(
            "sarvam_translate_success",
            source_lang=source,
            target_lang=target,
            input_length=input_length,
            output_length=len(translated_text),
        )
        return translated_text

    async def translate_batch(
        self,
        texts: list[str],
        source_language: SupportedLanguage | str,
        target_language: SupportedLanguage | str,
        speaker_gender: str | None = None,
        translation_mode: str | None = None,
        glossary: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """
        Sarvam API is single-text only.
        Translate texts with bounded concurrency Semaphore to avoid HTTP 429 storms.
        """
        source = (
            source_language.value
            if isinstance(source_language, Enum)
            else str(source_language)
        )
        target = (
            target_language.value
            if isinstance(target_language, Enum)
            else str(target_language)
        )
        if source == target:
            return texts
        max_conc = max(1, int(settings.sarvam_max_translation_concurrency))
        sem = asyncio.Semaphore(max_conc)
        forwarded_kwargs = {
            k: v for k, v in kwargs.items() if k not in ("context_prev", "context_next")
        }

        async def _bounded_one(idx: int, txt: str) -> str:
            prev_txt = texts[idx - 1] if idx > 0 else None
            next_txt = texts[idx + 1] if idx + 1 < len(texts) else None
            async with sem:
                return await self.translate(
                    txt,
                    source_language,
                    target_language,
                    speaker_gender=speaker_gender,
                    translation_mode=translation_mode,
                    glossary=glossary,
                    context_prev=prev_txt,
                    context_next=next_txt,
                    **forwarded_kwargs,
                )

        return await asyncio.gather(*(_bounded_one(i, t) for i, t in enumerate(texts)))

    async def health_check(self) -> bool:
        try:
            result = await self.translate("hello", "en", "hi")
            return bool(result)
        except Exception:
            return False

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
