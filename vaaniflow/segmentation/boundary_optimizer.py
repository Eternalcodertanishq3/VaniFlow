"""
SmartSegmentBoundaryOptimizer — fix Whisper's raw segment cuts.

Problem: Whisper segments on silence, not sentence boundaries.
  Segment 1: "The quick brown fox"       (end_ms: 2000)
  Segment 2: "jumped over the lazy dog"  (start_ms: 2050)

These should be one segment for translation quality.
Splitting them causes unnatural TTS and awkward dubbing.

Solution:
  1. Run spaCy sentence tokenizer (or regex/Indic danda fallback when unavailable)
     on all transcription text without ever making runtime network downloads
  2. Detect which Whisper segments break natural sentence boundaries
  3. Merge adjacent segments that form complete sentences
  4. Preserve original timing (merged segment spans both time ranges)
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any

import structlog

from vaaniflow.config import settings
from vaaniflow.models import AudioSegment, TranscriptionResult

log = structlog.get_logger(__name__)

MAX_MERGE_GAP_MS = 800  # Only merge segments within 800ms of each other
MAX_MERGED_WORDS = 50  # Don't create segments longer than 50 words
MAX_MERGED_CHARS = 900  # Stay safely below Sarvam mayura:v1 1,000-char request limit

# Matches sentence-ending punctuation across Latin and Indic scripts (।, ॥, ., ?, !)
_SENTENCE_END_RE = re.compile(r"[.!?।॥]+(?:[\"'”’\)\]]+)?(?=\s|$)")


@dataclass(frozen=True)
class _RegexSpan:
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class _RegexDoc:
    sents: list[_RegexSpan]


class _RegexSentenceSplitter:
    """Offline regex + Indic danda (।, ॥) sentence splitter compatible with spaCy's doc.sents."""

    def __call__(self, text: str) -> _RegexDoc:
        spans: list[_RegexSpan] = []
        start = 0
        for match in _SENTENCE_END_RE.finditer(text):
            end = match.end()
            while start < end and text[start].isspace():
                start += 1
            if end > start:
                spans.append(_RegexSpan(text=text[start:end], start_char=start, end_char=end))
            start = end

        tail_start = start
        while tail_start < len(text) and text[tail_start].isspace():
            tail_start += 1
        if tail_start < len(text):
            spans.append(
                _RegexSpan(
                    text=text[tail_start:],
                    start_char=tail_start,
                    end_char=len(text),
                )
            )
        return _RegexDoc(sents=spans)


class SmartSegmentBoundaryOptimizer:
    """
    Merges incomplete Whisper segments into complete sentences
    using spaCy's sentence boundary detection or regex/Indic danda fallback.
    """

    def __init__(
        self,
        enabled: bool = True,
        language: str = "en",
        offline_mode: bool | None = None,
    ):
        self.enabled = enabled
        self.language = language
        self._offline_mode = offline_mode
        self._nlp: Any = None
        self._nlp_lock = asyncio.Lock()
        self._regex_splitter = _RegexSentenceSplitter()

    def _get_nlp(self) -> Any:
        """Lazy-load local spaCy model without network downloads, else regex/Indic danda fallback."""
        if self._nlp is None:
            is_offline = (
                bool(settings.offline_mode)
                if self._offline_mode is None
                else bool(self._offline_mode)
            )
            if self.language != "en":
                self._nlp = self._regex_splitter
                return self._nlp
            try:
                import spacy

                self._nlp = spacy.load("en_core_web_sm")
            except (ImportError, OSError) as err:
                log.info(
                    "spacy_model_unavailable_using_regex_fallback",
                    language=self.language,
                    offline_mode=is_offline,
                    reason=str(err),
                )
                self._nlp = self._regex_splitter
        return self._nlp

    async def _ensure_nlp(self) -> Any:
        if self._nlp is not None:
            return self._nlp
        async with self._nlp_lock:
            if self._nlp is None:
                return await asyncio.to_thread(self._get_nlp)
            return self._nlp

    async def optimize(self, transcription: TranscriptionResult) -> TranscriptionResult:
        """
        Optimize segment boundaries.
        Returns same TranscriptionResult with merged segments where appropriate.
        Never merges across speaker turns or loads English spaCy for Indic scripts.
        """
        if not self.enabled or len(transcription.segments) <= 1:
            return transcription

        src_lang = str(transcription.source_language or self.language or "en").strip().lower()
        if src_lang == "en" or self.language != "en":
            nlp = await self._ensure_nlp()
            if nlp is None:
                return transcription
        else:
            nlp = self._regex_splitter

        try:
            optimized_segments = await asyncio.to_thread(
                self._optimize_sync, transcription.segments, nlp
            )

            log.info(
                "segment_boundaries_optimized",
                source_language=src_lang,
                original_count=len(transcription.segments),
                optimized_count=len(optimized_segments),
                merged=len(transcription.segments) - len(optimized_segments),
            )

            return TranscriptionResult(
                segments=optimized_segments,
                source_language=transcription.source_language,
                total_duration_ms=transcription.total_duration_ms,
                provider_used=transcription.provider_used,
                speakers=transcription.speakers,
            )
        except Exception as e:
            log.warning("boundary_optimization_failed", error=str(e))
            return transcription

    def _optimize_sync(self, segments: list[AudioSegment], nlp: Any) -> list[AudioSegment]:
        """Synchronous boundary optimization."""
        if not segments:
            return segments

        full_text = " ".join(seg.original_text.strip() for seg in segments)
        doc = nlp(full_text)
        sentence_boundaries = {sent.end_char for sent in doc.sents}
        if "।" in full_text or "॥" in full_text:
            sentence_boundaries |= {
                sent.end_char for sent in self._regex_splitter(full_text).sents
            }

        merged: list[AudioSegment] = []
        buffer_segments = [segments[0]]
        char_pos = len(segments[0].original_text.strip())

        for seg in segments[1:]:
            prev = buffer_segments[-1]
            gap_ms = seg.start_ms - prev.end_ms

            at_sentence_end = char_pos in sentence_boundaries
            speaker_changed = (
                prev.speaker_id != seg.speaker_id
                and (prev.speaker_id is not None or seg.speaker_id is not None)
            )
            current_words = sum(len(s.original_text.split()) for s in buffer_segments)
            current_chars = sum(len(s.original_text.strip()) for s in buffer_segments) + max(
                0, len(buffer_segments) - 1
            )
            next_seg_text = seg.original_text.strip()
            too_long = (
                current_words >= MAX_MERGED_WORDS
                or (current_words + len(next_seg_text.split())) > MAX_MERGED_WORDS
                or (current_chars + 1 + len(next_seg_text)) > MAX_MERGED_CHARS
            )
            gap_too_large = gap_ms > MAX_MERGE_GAP_MS

            if speaker_changed or at_sentence_end or too_long or gap_too_large:
                merged.append(self._merge_segments(buffer_segments, len(merged)))
                buffer_segments = [seg]
            else:
                buffer_segments.append(seg)

            char_pos += 1 + len(seg.original_text.strip())  # +1 for space

        if buffer_segments:
            merged.append(self._merge_segments(buffer_segments, len(merged)))

        return merged

    def _merge_segments(self, segments: list[AudioSegment], new_index: int) -> AudioSegment:
        """Merge multiple segments of the same speaker into one, preserving timing & word timestamps."""
        merged_text = " ".join(s.original_text.strip() for s in segments)
        combined_words = []
        for seg in segments:
            if seg.word_timestamps:
                combined_words.extend(seg.word_timestamps)
        return AudioSegment(
            index=new_index,
            start_ms=segments[0].start_ms,
            end_ms=segments[-1].end_ms,
            duration_ms=segments[-1].end_ms - segments[0].start_ms,
            original_text=merged_text,
            speaker_id=segments[0].speaker_id,
            word_timestamps=combined_words or None,
        )
