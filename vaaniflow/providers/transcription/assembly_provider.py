"""
AssemblyAI cloud transcription provider.
Cloud fallback when local Whisper is unavailable or too slow.
"""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import aiohttp
import structlog

from vaaniflow.config import settings
from vaaniflow.exceptions import (
    AuthenticationError,
    ProviderServerError,
    ProviderTimeoutError,
    RateLimitError,
    TranscriptionError,
)
from vaaniflow.models import AudioSegment, TranscriptionProvider, TranscriptionResult, WordTimestamp
from vaaniflow.providers.transcription.base import BaseTranscriptionProvider
from vaaniflow.utils.logging import redact_sensitive_text
from vaaniflow.utils.retry import no_retry_on_auth_error, retry_on_rate_limit, retry_on_server_error

log = structlog.get_logger(__name__)

ASSEMBLYAI_UPLOAD_URL = "https://api.assemblyai.com/v2/upload"
ASSEMBLYAI_TRANSCRIPT_URL = "https://api.assemblyai.com/v2/transcript"
ASSEMBLYAI_SUPPORTED_LANGUAGES = {
    "en",
    "hi",
    "bn",
    "te",
    "ta",
    "mr",
    "gu",
    "kn",
    "ml",
    "pa",
    "or",
}
_UPLOAD_CHUNK_BYTES = 1_048_576  # 1 MiB


def _normalize_assembly_speaker(raw_speaker: Any) -> str | None:
    if raw_speaker is None or raw_speaker == "":
        return None
    val = str(raw_speaker).strip()
    if not val:
        return None
    if val.upper().startswith("SPEAKER_"):
        return val.upper()
    if len(val) == 1 and val.upper().isalpha():
        return f"SPEAKER_{ord(val.upper()) - ord('A'):02d}"
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in val)
    return f"SPEAKER_{safe}"


class AssemblyAIProvider(BaseTranscriptionProvider):
    """
    AssemblyAI cloud transcription provider.
    Used as fallback when local Whisper isn't available.
    """

    provider_name = "assemblyai"

    def __init__(self):
        self.api_key = settings.assemblyai_api_key
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            from vaaniflow.crypto.tls import build_outbound_ssl_context

            ssl_ctx = build_outbound_ssl_context(settings)
            connector = aiohttp.TCPConnector(ssl=ssl_ctx) if ssl_ctx is not None else None
            timeout = aiohttp.ClientTimeout(total=120)  # Transcription can be slow
            self._session = aiohttp.ClientSession(
                headers={"Authorization": self.api_key},
                timeout=timeout,
                connector=connector,
            )
        return self._session

    def supports_language(self, language_code: str) -> bool:
        return language_code in ASSEMBLYAI_SUPPORTED_LANGUAGES

    @no_retry_on_auth_error
    @retry_on_rate_limit(max_attempts=3)
    @retry_on_server_error(max_attempts=2)
    async def transcribe(self, audio_path: Path, source_language: str) -> TranscriptionResult:
        """Upload audio and get transcription from AssemblyAI, then delete remote transcript."""
        session = await self._get_session()
        transcript_id: str | None = None

        try:
            # Step 1: Upload audio file via async chunked streaming
            upload_url = await self._upload_file(session, audio_path)
            log.info("assemblyai_file_uploaded", has_upload_url=bool(upload_url))

            # Step 2: Create transcription request
            src = str(source_language).strip().lower()
            payload: dict[str, Any] = {
                "audio_url": upload_url,
                "speaker_labels": True,
            }
            if src in ("", "auto"):
                payload["language_detection"] = True
            else:
                payload["language_code"] = src

            async with session.post(ASSEMBLYAI_TRANSCRIPT_URL, json=payload) as resp:
                self._handle_http_error(resp.status)
                data = await resp.json()
                transcript_id = str(data["id"])

            # Step 3: Poll for completion
            result = await self._poll_transcription(session, transcript_id)
            return result

        except (RateLimitError, AuthenticationError, ProviderServerError, ProviderTimeoutError):
            raise
        except asyncio.TimeoutError as e:
            raise ProviderTimeoutError(self.provider_name, "Request timed out") from e
        except Exception as e:
            raise TranscriptionError(f"AssemblyAI transcription failed: {e}") from e
        finally:
            if transcript_id:
                await self._delete_transcript(session, transcript_id)

    async def _delete_transcript(self, session: aiohttp.ClientSession, transcript_id: str) -> None:
        """Best-effort post-transcription DELETE for data-retention hygiene."""
        try:
            url = f"{ASSEMBLYAI_TRANSCRIPT_URL}/{transcript_id}"
            async with session.delete(url) as resp:
                if resp.status not in (200, 204, 404):
                    log.warning(
                        "assemblyai_transcript_delete_unexpected_status",
                        transcript_id=transcript_id,
                        status=resp.status,
                    )
        except Exception as err:
            log.warning(
                "assemblyai_transcript_delete_failed",
                transcript_id=transcript_id,
                error=redact_sensitive_text(str(err)),
            )

    @staticmethod
    async def _iter_file_chunks(audio_path: Path, chunk_size: int = _UPLOAD_CHUNK_BYTES) -> AsyncIterator[bytes]:
        def _read_chunk(fh: Any) -> bytes:
            return fh.read(chunk_size)

        fh = await asyncio.to_thread(open, audio_path, "rb")
        try:
            while True:
                chunk = await asyncio.to_thread(_read_chunk, fh)
                if not chunk:
                    break
                yield chunk
        finally:
            await asyncio.to_thread(fh.close)

    async def _upload_file(self, session: aiohttp.ClientSession, audio_path: Path) -> str:
        """Upload audio file to AssemblyAI (off-loop read for <=1 MiB, async chunk stream above)."""
        file_size = (await asyncio.to_thread(audio_path.stat)).st_size
        if file_size <= _UPLOAD_CHUNK_BYTES:
            payload: Any = await asyncio.to_thread(audio_path.read_bytes)
        else:
            payload = self._iter_file_chunks(audio_path)
        async with session.post(ASSEMBLYAI_UPLOAD_URL, data=payload) as resp:
            self._handle_http_error(resp.status)
            data = await resp.json()
            return str(data["upload_url"])

    async def _poll_transcription(
        self,
        session: aiohttp.ClientSession,
        transcript_id: str,
        max_polls: int = 60,
        poll_interval: float = 3.0,
    ) -> TranscriptionResult:
        """Poll AssemblyAI until transcription is complete."""
        url = f"{ASSEMBLYAI_TRANSCRIPT_URL}/{transcript_id}"

        for _ in range(max_polls):
            async with session.get(url) as resp:
                self._handle_http_error(resp.status)
                data = await resp.json()

            status = data["status"]
            if status == "completed":
                return self._parse_result(data)
            elif status == "error":
                raise TranscriptionError(f"AssemblyAI error: {data.get('error', 'Unknown')}")

            await asyncio.sleep(poll_interval)

        raise ProviderTimeoutError(self.provider_name, "Transcription polling timed out")

    def _parse_result(self, data: dict) -> TranscriptionResult:
        """Parse AssemblyAI response into our TranscriptionResult model."""
        segments: list[AudioSegment] = []
        raw_items = data.get("utterances") or data.get("words") or []
        for idx, utterance in enumerate(raw_items):
            start_ms = float(utterance.get("start", 0) or 0)
            end_ms = float(utterance.get("end", 0) or 0)
            raw_words = utterance.get("words") or []
            word_ts: list[WordTimestamp] | None = None
            if isinstance(raw_words, list) and raw_words:
                word_ts = [
                    WordTimestamp(
                        word=str(w.get("text", "")),
                        start_ms=float(w.get("start", 0) or 0),
                        end_ms=float(w.get("end", 0) or 0),
                        score=float(w["confidence"]) if w.get("confidence") is not None else None,
                    )
                    for w in raw_words
                    if isinstance(w, dict) and w.get("text")
                ] or None
            segments.append(
                AudioSegment(
                    index=idx,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    duration_ms=max(0.0, end_ms - start_ms),
                    original_text=str(utterance.get("text", "")),
                    speaker_id=_normalize_assembly_speaker(utterance.get("speaker")),
                    word_timestamps=word_ts,
                )
            )

        # If no utterances/words, create a single segment from full text
        audio_duration = float((data.get("audio_duration") or 0) * 1000)
        if not segments and data.get("text"):
            segments.append(
                AudioSegment(
                    index=0,
                    start_ms=0.0,
                    end_ms=audio_duration,
                    duration_ms=audio_duration,
                    original_text=str(data["text"]),
                )
            )

        return TranscriptionResult(
            segments=segments,
            source_language=str(data.get("language_code") or "en"),
            total_duration_ms=audio_duration,
            provider_used=TranscriptionProvider.ASSEMBLY,
        )

    def _handle_http_error(self, status: int):
        """Map HTTP status codes to our exception hierarchy."""
        if status == 429:
            raise RateLimitError(self.provider_name, "Rate limited")
        if status in (401, 403):
            raise AuthenticationError(self.provider_name, f"Auth failed: {status}")
        if status >= 500:
            raise ProviderServerError(self.provider_name, f"Server error: {status}")

    async def health_check(self) -> bool:
        try:
            session = await self._get_session()
            async with session.get(ASSEMBLYAI_TRANSCRIPT_URL) as resp:
                return resp.status in (200, 401)  # 401 means API is up, key may be bad
        except Exception:
            return False

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
