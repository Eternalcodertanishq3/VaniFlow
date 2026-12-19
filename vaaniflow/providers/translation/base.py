"""
Abstract base class for translation providers.
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import structlog

from vaaniflow.models import SupportedLanguage

log = structlog.get_logger(__name__)


class BaseTranslationProvider(ABC):
    """
    Abstract translation provider interface.
    All providers (Google, Sarvam) must implement these methods.
    """

    provider_name: str = "base"

    @abstractmethod
    async def translate(
        self,
        text: str,
        source_language: SupportedLanguage | str,
        target_language: SupportedLanguage | str,
        speaker_gender: str | None = None,
        translation_mode: str | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Translate text from source to target language.

        Args:
            text: Text to translate.
            source_language: Source language code.
            target_language: Target language code.

        Returns:
            Translated text string.

        Raises:
            ProviderError subclasses on failure.
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True if provider is reachable."""
        ...

    @abstractmethod
    def supports_language(self, language_code: str) -> bool:
        """Return True if this provider supports the given language."""
        ...

    async def translate_batch(
        self,
        texts: list[str],
        source_language: SupportedLanguage | str,
        target_language: SupportedLanguage | str,
        speaker_gender: str | None = None,
        translation_mode: str | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """
        Translate multiple texts concurrently.
        Default implementation calls translate() N times concurrently (override for efficiency).
        """
        import asyncio

        tasks = [
            self.translate(
                text,
                source_language,
                target_language,
                speaker_gender=speaker_gender,
                translation_mode=translation_mode,
                **kwargs,
            )
            for text in texts
        ]
        return await asyncio.gather(*tasks)

    async def translate_with_logging(
        self,
        text: str,
        source_language: SupportedLanguage | str,
        target_language: SupportedLanguage | str,
        speaker_gender: str | None = None,
        translation_mode: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Wrapper that adds structured logging to every translation call."""
        source_code = (
            source_language.value if isinstance(source_language, Enum) else str(source_language)
        )
        target_code = (
            target_language.value if isinstance(target_language, Enum) else str(target_language)
        )
        log.info(
            "translation_started",
            provider=self.provider_name,
            source_lang=source_code,
            target_lang=target_code,
            text_length=len(text),
        )
        try:
            result = await self.translate(
                text,
                source_language,
                target_language,
                speaker_gender=speaker_gender,
                translation_mode=translation_mode,
                **kwargs,
            )
            log.info(
                "translation_completed",
                provider=self.provider_name,
                source_lang=source_code,
                target_lang=target_code,
                result_length=len(result),
            )
            return result
        except Exception as e:
            log.error(
                "translation_failed",
                provider=self.provider_name,
                error_type=type(e).__name__,
                error=str(e),
            )
            raise
