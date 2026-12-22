"""
Reference vocal clip extractor for zero-shot voice cloning (IndicF5 / Chatterbox).
Selects the highest-SNR 5–10 second vocal span per SpeakerProfile and writes it atomically.
"""

from __future__ import annotations

import asyncio
import os
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog

from vaaniflow.diarization.vad import load_wav_mono_float32
from vaaniflow.models import AudioSegment, SpeakerProfile

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class ReferenceClip:
    speaker_id: str
    path: Path
    duration_ms: float
    snr_db: float
    reference_text: str


def _estimate_snr_db(samples: np.ndarray, sample_rate: int) -> float:
    if samples.size == 0:
        return -96.0
    frame_len = max(1, int(sample_rate * 0.02))
    n_frames = samples.size // frame_len
    if n_frames < 2:
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        return float(20.0 * np.log10(max(rms, 1e-6)))
    framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    noise = float(np.percentile(rms, 15))
    signal = float(np.percentile(rms, 90))
    return float(20.0 * np.log10(max(signal, 1e-6) / max(noise, 1e-6)))


def _write_wav_atomic(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
    tmp_path = path.parent / f"{path.name}.tmp.{os.getpid()}"
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class ReferenceClipExtractor:
    """Extracts clean 5–10s per-speaker reference clips for consented voice cloning."""

    def __init__(self, *, min_duration_s: float = 5.0, max_duration_s: float = 10.0) -> None:
        self.min_duration_ms = min_duration_s * 1000.0
        self.max_duration_ms = max_duration_s * 1000.0

    async def extract_all(
        self,
        vocal_audio_path: Path,
        segments: list[AudioSegment],
        speakers: list[SpeakerProfile],
        output_dir: Path,
    ) -> dict[str, ReferenceClip]:
        return await asyncio.to_thread(
            self._extract_all_sync, vocal_audio_path, segments, speakers, output_dir
        )

    def _extract_all_sync(
        self,
        vocal_audio_path: Path,
        segments: list[AudioSegment],
        speakers: list[SpeakerProfile],
        output_dir: Path,
    ) -> dict[str, ReferenceClip]:
        if not vocal_audio_path.exists():
            return {}
        samples, sr = load_wav_mono_float32(vocal_audio_path)
        if samples.size == 0:
            return {}

        clips: dict[str, ReferenceClip] = {}
        for sp in speakers:
            sp_segs = [s for s in segments if s.speaker_id == sp.speaker_id]
            if not sp_segs:
                continue

            # Rank candidate segments by SNR, preferring segments in [min_duration_ms, max_duration_ms]
            scored: list[tuple[bool, float, AudioSegment, np.ndarray]] = []
            for seg in sp_segs:
                i0 = max(0, int((seg.start_ms / 1000.0) * sr))
                i1 = min(samples.size, int((seg.end_ms / 1000.0) * sr))
                if i1 <= i0:
                    continue
                wav_slice = samples[i0:i1]
                snr = _estimate_snr_db(wav_slice, sr)
                in_target = self.min_duration_ms <= seg.duration_ms <= self.max_duration_ms
                scored.append((in_target, snr, seg, wav_slice))

            if not scored:
                continue
            scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

            # Accumulate highest-SNR segments up to max_duration_ms
            selected_wavs: list[np.ndarray] = []
            selected_texts: list[str] = []
            total_samples = 0
            max_samples = int((self.max_duration_ms / 1000.0) * sr)
            min_samples = int((self.min_duration_ms / 1000.0) * sr)
            best_snr = scored[0][1]

            for _, _, seg, wav_slice in scored:
                if total_samples >= min_samples and selected_wavs:
                    break
                remaining = max_samples - total_samples
                if remaining <= 0:
                    break
                clipped = wav_slice[:remaining]
                selected_wavs.append(clipped)
                raw_text = seg.original_text.strip()
                if raw_text:
                    if clipped.size < wav_slice.size and wav_slice.size > 0:
                        # Proportionally trim reference_text so ref_text matches truncated audio
                        ratio = float(clipped.size) / float(wav_slice.size)
                        words = raw_text.split()
                        if words:
                            keep = max(1, int(round(len(words) * ratio)))
                            selected_texts.append(" ".join(words[:keep]))
                    else:
                        selected_texts.append(raw_text)
                total_samples += clipped.size

            if not selected_wavs:
                continue
            combined = np.concatenate(selected_wavs, axis=0)
            out_path = output_dir / f"ref_{sp.speaker_id}.wav"
            _write_wav_atomic(out_path, combined, sr)
            dur_ms = (combined.size / float(sr)) * 1000.0
            clips[sp.speaker_id] = ReferenceClip(
                speaker_id=sp.speaker_id,
                path=out_path,
                duration_ms=dur_ms,
                snr_db=best_snr,
                reference_text=" ".join(selected_texts),
            )
            log.info(
                "speaker_reference_clip_extracted",
                speaker_id=sp.speaker_id,
                duration_ms=round(dur_ms, 1),
                snr_db=round(best_snr, 1),
            )
        return clips
