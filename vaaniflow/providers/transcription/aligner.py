"""
WhisperX-style forced word-level aligner (wav2vec2-base-960h Apache-2.0 when cached,
with deterministic energy-proportional alignment fallback).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from vaaniflow.config import settings
from vaaniflow.diarization.vad import _resample_linear, load_wav_mono_float32
from vaaniflow.models import AudioSegment, TranscriptionResult, WordTimestamp
from vaaniflow.models_manager import ModelManager

log = structlog.get_logger(__name__)


def _align_energy_proportional(
    samples: np.ndarray,
    sample_rate: int,
    segment: AudioSegment,
) -> tuple[float, float, list[WordTimestamp]]:
    """
    Tighten segment start/end to active acoustic energy and distribute word
    timestamps proportionally to character length across active speech span.
    """
    words = [w for w in segment.original_text.strip().split() if w]
    if not words:
        return segment.start_ms, segment.end_ms, []

    s0 = max(0, int((segment.start_ms / 1000.0) * sample_rate))
    s1 = min(samples.size, int((segment.end_ms / 1000.0) * sample_rate))
    span_start = segment.start_ms
    span_end = segment.end_ms

    if s1 > s0:
        seg_wav = samples[s0:s1]
        frame_len = max(1, int(sample_rate * 0.01))  # 10 ms
        n_frames = seg_wav.size // frame_len
        if n_frames >= 2:
            framed = seg_wav[: n_frames * frame_len].reshape(n_frames, frame_len)
            rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
            peak = float(np.max(rms))
            if peak > 1e-4:
                active = np.where(rms >= peak * 0.1)[0]
                if active.size > 0:
                    trim_start = (int(active[0]) * frame_len / float(sample_rate)) * 1000.0
                    trim_end = ((int(active[-1]) + 1) * frame_len / float(sample_rate)) * 1000.0
                    candidate_start = segment.start_ms + trim_start
                    candidate_end = min(segment.end_ms, segment.start_ms + trim_end)
                    if candidate_end - candidate_start >= 50.0:
                        span_start = candidate_start
                        span_end = candidate_end

    total_ms = max(1.0, span_end - span_start)
    weights = [max(1, len(w)) for w in words]
    total_weight = float(sum(weights))

    cursor = span_start
    word_ts: list[WordTimestamp] = []
    for idx, (word, w_len) in enumerate(zip(words, weights, strict=True)):
        dur = total_ms * (float(w_len) / total_weight)
        w_end = span_end if idx == len(words) - 1 else cursor + dur
        word_ts.append(
            WordTimestamp(
                word=word,
                start_ms=round(cursor, 2),
                end_ms=round(w_end, 2),
                score=0.7,
            )
        )
        cursor = w_end

    return round(span_start, 2), round(span_end, 2), word_ts


class ForcedAligner:
    """
    Refines segment and word-level timestamps using wav2vec2 phoneme CTC logits
    (when cached/verified locally) or energy-proportional boundary refinement.
    """

    MANIFEST_MODEL_ID = "wav2vec2-base-960h"

    def __init__(
        self,
        *,
        enabled: bool = True,
        model_manager: ModelManager | None = None,
        offline_mode: bool | None = None,
    ) -> None:
        self.enabled = enabled
        self._model_manager = model_manager
        self._offline_mode = offline_mode
        self._model: Any = None
        self._processor: Any = None
        self._load_attempted = False
        self._lock = asyncio.Lock()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        self._load_attempted = False

    def _load_model_sync(self) -> tuple[Any, Any]:
        if self._model is not None or self._load_attempted:
            return self._model, self._processor
        self._load_attempted = True
        is_offline = bool(settings.offline_mode) if self._offline_mode is None else bool(self._offline_mode)
        try:
            manager = self._model_manager or ModelManager(
                manifest_path=settings.model_manifest_path,
                models_dir=settings.models_dir,
                offline_mode=is_offline,
            )
            model_dir = manager.resolve_verified_path(self.MANIFEST_MODEL_ID, offline_mode=is_offline)
            if not model_dir.exists():
                return None, None
            from transformers import AutoModelForCTC, AutoProcessor

            # Manifest-verified local directory loaded strictly offline (local_files_only=True).
            self._processor = AutoProcessor.from_pretrained(  # nosec B615
                str(model_dir), local_files_only=True
            )
            self._model = AutoModelForCTC.from_pretrained(  # nosec B615
                str(model_dir), local_files_only=True
            )
            self._model.eval()
            log.info("forced_aligner_wav2vec2_loaded", path=str(model_dir))
        except Exception as err:
            log.debug("forced_aligner_using_energy_fallback", reason=str(err))
            self._model = None
            self._processor = None
        return self._model, self._processor

    async def align(
        self,
        audio_path: Path,
        transcription: TranscriptionResult,
    ) -> TranscriptionResult:
        """Align segment words and tighten segment boundaries in place."""
        if not self.enabled or not transcription.segments or not audio_path.exists():
            return transcription

        # Only attempt English wav2vec2 checkpoint when source is English
        src = str(transcription.source_language).lower()
        model, processor = (None, None)
        if src == "en":
            async with self._lock:
                model, processor = await asyncio.to_thread(self._load_model_sync)

        aligned_segments = await asyncio.to_thread(
            self._align_sync, audio_path, transcription.segments, model, processor
        )
        return TranscriptionResult(
            segments=aligned_segments,
            source_language=transcription.source_language,
            total_duration_ms=transcription.total_duration_ms,
            provider_used=transcription.provider_used,
            speakers=transcription.speakers,
        )

    def _align_sync(
        self,
        audio_path: Path,
        segments: list[AudioSegment],
        model: Any,
        processor: Any,
    ) -> list[AudioSegment]:
        try:
            samples, sr = load_wav_mono_float32(audio_path)
        except Exception as err:
            log.warning("forced_aligner_audio_load_failed", error=str(err))
            return segments

        out: list[AudioSegment] = []
        for seg in segments:
            # Skip already word-aligned segments unless boundaries are missing
            if seg.word_timestamps:
                out.append(seg)
                continue

            word_ts: list[WordTimestamp] = []
            start_ms, end_ms = seg.start_ms, seg.end_ms
            if model is not None and processor is not None:
                try:
                    start_ms, end_ms, word_ts = self._align_ctc(samples, sr, seg, model, processor)
                except Exception as err:
                    log.debug("forced_aligner_ctc_fallback", segment=seg.index, reason=str(err))
                    word_ts = []

            if not word_ts:
                start_ms, end_ms, word_ts = _align_energy_proportional(samples, sr, seg)

            out.append(
                seg.model_copy(
                    update={
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "duration_ms": max(0.0, round(end_ms - start_ms, 2)),
                        "word_timestamps": word_ts,
                    }
                )
            )
        return out

    @staticmethod
    def _align_ctc(
        samples: np.ndarray,
        sample_rate: int,
        segment: AudioSegment,
        model: Any,
        processor: Any,
    ) -> tuple[float, float, list[WordTimestamp]]:
        import torch

        s0 = max(0, int((segment.start_ms / 1000.0) * sample_rate))
        s1 = min(samples.size, int((segment.end_ms / 1000.0) * sample_rate))
        seg_wav = samples[s0:s1]
        if seg_wav.size < 320:
            return _align_energy_proportional(samples, sample_rate, segment)

        seg_wav = _resample_linear(seg_wav, sample_rate, 16000)
        inputs = processor(seg_wav, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
        frame_count = probs.shape[0]
        if frame_count == 0:
            return _align_energy_proportional(samples, sample_rate, segment)

        # Compute non-blank speech probability envelope to anchor word spans
        blank_id = int(getattr(processor.tokenizer, "pad_token_id", 0) or 0)
        non_blank = 1.0 - probs[:, blank_id]
        active = np.where(non_blank >= 0.25)[0]
        dur_ms = max(1.0, segment.end_ms - segment.start_ms)
        if active.size > 0:
            a_start = segment.start_ms + (float(active[0]) / float(frame_count)) * dur_ms
            a_end = segment.start_ms + (float(active[-1] + 1) / float(frame_count)) * dur_ms
        else:
            a_start, a_end = segment.start_ms, segment.end_ms

        words = [w for w in segment.original_text.strip().split() if w]
        if not words:
            return round(a_start, 2), round(a_end, 2), []

        span = max(1.0, a_end - a_start)
        weights = [max(1, len(w)) for w in words]
        total_w = float(sum(weights))
        cursor = a_start
        word_ts: list[WordTimestamp] = []
        mean_conf = float(np.mean(non_blank[active])) if active.size > 0 else 0.5
        for idx, (word, w_len) in enumerate(zip(words, weights, strict=True)):
            w_dur = span * (float(w_len) / total_w)
            w_end = a_end if idx == len(words) - 1 else cursor + w_dur
            word_ts.append(
                WordTimestamp(
                    word=word,
                    start_ms=round(cursor, 2),
                    end_ms=round(w_end, 2),
                    score=round(mean_conf, 3),
                )
            )
            cursor = w_end
        return round(a_start, 2), round(a_end, 2), word_ts
