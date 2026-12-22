"""
SpeakerDiarizer: Silero VAD + WeSpeaker ONNX / pyannote 3.1 (optional) / acoustic
F0+spectral-envelope embedding fallback + agglomerative clustering + cross-chunk
SpeakerRegistry Re-ID.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from vaaniflow.config import settings
from vaaniflow.diarization.speaker_registry import (
    SpeakerRegistry,
    cosine_similarity,
    estimate_f0_hz,
)
from vaaniflow.diarization.vad import (
    SileroVAD,
    SpeechRegion,
    _resample_linear,
    load_wav_mono_float32,
)
from vaaniflow.models import AudioSegment, SpeakerProfile
from vaaniflow.models_manager import ModelManager

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class DiarizationTurn:
    """Attributed speaker turn in milliseconds."""

    start_ms: float
    end_ms: float
    speaker_id: str
    confidence: float = 1.0

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


@dataclass
class DiarizationResult:
    turns: list[DiarizationTurn] = field(default_factory=list)
    speakers: list[SpeakerProfile] = field(default_factory=list)
    backend_used: str = "acoustic"


def _compute_acoustic_embedding(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Deterministic, zero-dependency speaker embedding combining:
    - F0 pitch encoding (log-F0, heavily weighted for speaker separation)
    - Log-spectral energy bands (24 bands across 80–7600 Hz)
    - Spectral centroid & rolloff & ZCR
    Outputs an L2-normalized 32-d vector suitable for CPU-only / offline fallback.
    """
    if samples.size < 256:
        return np.zeros(32, dtype=np.float32)

    f0 = estimate_f0_hz(samples, sample_rate)
    if f0 is not None and f0 > 0.0:
        log_f0 = float((np.log2(f0) - np.log2(160.0)) * 2.5)
        f0_norm = float((f0 - 170.0) / 80.0)
    else:
        log_f0 = 0.0
        f0_norm = 0.0

    n_fft = 512
    hop = 256
    win = np.hanning(n_fft).astype(np.float32)
    mags: list[np.ndarray] = []
    if samples.size < n_fft:
        padded = np.pad(samples, (0, n_fft - samples.size))
        mags.append(np.abs(np.fft.rfft(padded * win)))
    else:
        for start in range(0, samples.size - n_fft + 1, hop):
            mags.append(np.abs(np.fft.rfft(samples[start : start + n_fft] * win)))
    spec = np.mean(np.stack(mags, axis=0), axis=0) + 1e-8
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    # 24 log-spaced energy bands
    edges = np.geomspace(80.0, min(7600.0, sample_rate / 2.0 - 1.0), num=25)
    bands = np.zeros(24, dtype=np.float32)
    for i in range(24):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            bands[i] = float(np.log10(float(np.mean(spec[mask])) + 1e-8))
    # Remove overall loudness gain so embeddings are volume-invariant
    bands = bands - float(np.mean(bands))
    bstd = float(np.std(bands))
    if bstd > 1e-6:
        bands = bands / bstd * 0.25

    spec_sum = float(np.sum(spec))
    centroid = float(np.sum(freqs * spec) / spec_sum) / max(1.0, sample_rate / 2.0)
    cum = np.cumsum(spec) / spec_sum
    rolloff_idx = int(np.searchsorted(cum, 0.85))
    rolloff = float(freqs[min(rolloff_idx, freqs.size - 1)]) / max(1.0, sample_rate / 2.0)
    zcr = float(np.mean(samples[:-1] * samples[1:] < 0)) if samples.size > 1 else 0.0

    # Weight F0 strongly so male vs female / distinct pitches cluster cleanly across chunks
    feat = np.concatenate(
        [
            np.array(
                [
                    log_f0,
                    log_f0,
                    f0_norm,
                    f0_norm,
                    centroid * 0.5,
                    rolloff * 0.5,
                    zcr * 0.5,
                    0.5 if f0 is not None else 0.0,
                ],
                dtype=np.float32,
            ),
            bands,
        ]
    )
    norm = float(np.linalg.norm(feat))
    return (feat / norm).astype(np.float32) if norm > 1e-8 else np.zeros(32, dtype=np.float32)


def _agglomerative_cluster(
    embeddings: list[np.ndarray],
    similarity_threshold: float,
) -> list[int]:
    """Simple average-linkage cosine agglomerative clustering."""
    n = len(embeddings)
    if n == 0:
        return []
    clusters: list[list[int]] = [[i] for i in range(n)]

    while len(clusters) > 1:
        best_sim = -1.0
        best_pair: tuple[int, int] | None = None
        for i in range(len(clusters)):
            ci = np.mean([embeddings[idx] for idx in clusters[i]], axis=0)
            for j in range(i + 1, len(clusters)):
                cj = np.mean([embeddings[idx] for idx in clusters[j]], axis=0)
                sim = cosine_similarity(ci, cj)
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if best_pair is None or best_sim < similarity_threshold:
            break
        i, j = best_pair
        clusters[i].extend(clusters[j])
        del clusters[j]

    labels = [0] * n
    for cluster_id, members in enumerate(clusters):
        for idx in members:
            labels[idx] = cluster_id
    return labels


def assign_speakers_to_segments(
    segments: list[AudioSegment],
    turns: list[DiarizationTurn],
    *,
    default_speaker_id: str | None = None,
) -> list[AudioSegment]:
    """Assign each AudioSegment the speaker_id with maximum temporal overlap."""
    if not segments:
        return segments
    if not turns:
        if default_speaker_id:
            for seg in segments:
                seg.speaker_id = seg.speaker_id or default_speaker_id
        return segments

    for seg in segments:
        best_speaker: str | None = None
        best_overlap = 0.0
        for turn in turns:
            overlap = min(seg.end_ms, turn.end_ms) - max(seg.start_ms, turn.start_ms)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn.speaker_id
        if best_speaker is None:
            # Nearest turn midpoint fallback
            seg_mid = 0.5 * (seg.start_ms + seg.end_ms)
            nearest = min(
                turns,
                key=lambda t: abs(0.5 * (t.start_ms + t.end_ms) - seg_mid),
            )
            best_speaker = nearest.speaker_id
        seg.speaker_id = best_speaker
    return segments


class SpeakerDiarizer:
    """
    Multi-speaker diarization engine supporting:
    1. Optional WeSpeaker ResNet34-LM ONNX embeddings (commercial-safe CC-BY-4.0)
    2. Optional pyannote 3.1 hook (if installed and pre-bundled locally)
    3. Zero-dependency numpy F0 + spectral-envelope embedding fallback
    With cross-chunk SpeakerRegistry persistence for long-form media.
    """

    EMBEDDER_MODEL_ID = "wespeaker-voxceleb-resnet34-lm"

    def __init__(
        self,
        *,
        enabled: bool = True,
        similarity_threshold: float = 0.72,
        chunk_seconds: float = 300.0,
        vad: SileroVAD | None = None,
        model_manager: ModelManager | None = None,
        offline_mode: bool | None = None,
    ) -> None:
        self.enabled = enabled
        self.similarity_threshold = similarity_threshold
        self.chunk_seconds = max(5.0, float(chunk_seconds))
        self.vad = vad or SileroVAD(model_manager=model_manager, offline_mode=offline_mode)
        self._model_manager = model_manager
        self._offline_mode = offline_mode
        self._embed_session: Any = None
        self._load_attempted = False
        self._lock = asyncio.Lock()

    def unload(self) -> None:
        self._embed_session = None
        self._load_attempted = False
        self.vad.unload()

    def _load_embedder_sync(self) -> Any:
        if self._embed_session is not None or self._load_attempted:
            return self._embed_session
        self._load_attempted = True
        is_offline = (
            bool(settings.offline_mode)
            if self._offline_mode is None
            else bool(self._offline_mode)
        )
        try:
            manager = self._model_manager or ModelManager(
                manifest_path=settings.model_manifest_path,
                models_dir=settings.models_dir,
                offline_mode=is_offline,
            )
            model_dir = manager.resolve_verified_path(
                self.EMBEDDER_MODEL_ID, offline_mode=is_offline
            )
            onnx_path = model_dir / "onnx" / "model.onnx"
            if not onnx_path.exists():
                return None
            import onnxruntime as ort

            self._embed_session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )
            log.info("wespeaker_onnx_loaded", path=str(onnx_path))
        except Exception as err:
            log.debug("wespeaker_unavailable_using_acoustic_fallback", reason=str(err))
            self._embed_session = None
        return self._embed_session

    def _embed_waveform(self, samples: np.ndarray, sample_rate: int, session: Any) -> np.ndarray:
        if session is not None:
            try:
                # WeSpeaker ONNX expects log-mel fbank [1, T, 80] or waveform; compute simple fallback on mismatch
                inp_name = session.get_inputs()[0].name
                inp_shape = session.get_inputs()[0].shape
                if len(inp_shape) == 3 and inp_shape[-1] == 80:
                    wav16 = _resample_linear(samples, sample_rate, 16000)
                    fbank = self._compute_fbank80(wav16, 16000)
                    out = session.run(None, {inp_name: fbank[None, :, :]})
                    vec = np.asarray(out[0], dtype=np.float32).ravel()
                    norm = float(np.linalg.norm(vec))
                    if norm > 1e-8:
                        return vec / norm
            except Exception as err:
                log.debug("wespeaker_inference_fallback", reason=str(err))
        return _compute_acoustic_embedding(samples, sample_rate)

    @staticmethod
    def _compute_fbank80(samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """Minimal 80-bin log-mel filterbank for WeSpeaker ONNX input."""
        n_fft = 512
        hop = 160
        win = np.hanning(n_fft).astype(np.float32)
        if samples.size < n_fft:
            samples = np.pad(samples, (0, n_fft - samples.size))
        frames = [
            np.abs(np.fft.rfft(samples[i : i + n_fft] * win)) ** 2
            for i in range(0, samples.size - n_fft + 1, hop)
        ]
        power = np.stack(frames, axis=0)  # [T, F]
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
        n_mels = 80
        mel_min = 2595.0 * np.log10(1.0 + 20.0 / 700.0)
        mel_max = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
        mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
        hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
        fb = np.zeros((freqs.size, n_mels), dtype=np.float32)
        for m in range(n_mels):
            lo, mid, hi = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
            up = (freqs - lo) / max(1e-6, mid - lo)
            down = (hi - freqs) / max(1e-6, hi - mid)
            fb[:, m] = np.maximum(0.0, np.minimum(up, down))
        feat = np.log(np.maximum(power @ fb, 1e-10))
        feat -= np.mean(feat, axis=0, keepdims=True)
        return feat.astype(np.float32)

    async def diarize(
        self,
        audio_path: Path,
        *,
        registry: SpeakerRegistry | None = None,
        speaker_voice_map: dict[str, str] | None = None,
    ) -> DiarizationResult:
        """Diarize a WAV file across chunks while preserving consistent speaker IDs."""
        if not self.enabled:
            return DiarizationResult(backend_used="disabled")
        if not audio_path.exists():
            return DiarizationResult(backend_used="missing_audio")

        async with self._lock:
            session = await asyncio.to_thread(self._load_embedder_sync)

        speech_regions = await self.vad.detect_speech(audio_path)
        return await asyncio.to_thread(
            self._diarize_sync,
            audio_path,
            speech_regions,
            session,
            registry,
            speaker_voice_map,
        )

    def _diarize_sync(
        self,
        audio_path: Path,
        speech_regions: list[SpeechRegion],
        session: Any,
        registry: SpeakerRegistry | None,
        speaker_voice_map: dict[str, str] | None,
    ) -> DiarizationResult:
        samples, sr = load_wav_mono_float32(audio_path)
        if samples.size == 0 or not speech_regions:
            return DiarizationResult(backend_used="empty")

        active_registry = registry or SpeakerRegistry(
            similarity_threshold=self.similarity_threshold
        )
        chunk_ms = self.chunk_seconds * 1000.0

        # Group detected speech regions into chunks for bounded memory & cross-chunk Re-ID testing
        chunks: dict[int, list[SpeechRegion]] = {}
        for region in speech_regions:
            cid = int(region.start_ms // chunk_ms)
            chunks.setdefault(cid, []).append(region)

        turns: list[DiarizationTurn] = []
        for cid in sorted(chunks.keys()):
            chunk_regions = chunks[cid]
            embeddings: list[np.ndarray] = []
            f0s: list[float | None] = []
            valid_regions: list[SpeechRegion] = []
            for reg in chunk_regions:
                s0 = max(0, int((reg.start_ms / 1000.0) * sr))
                s1 = min(samples.size, int((reg.end_ms / 1000.0) * sr))
                if s1 - s0 < max(160, int(0.05 * sr)):
                    continue
                seg_wav = samples[s0:s1]
                embeddings.append(self._embed_waveform(seg_wav, sr, session))
                f0s.append(estimate_f0_hz(seg_wav, sr))
                valid_regions.append(reg)

            if not valid_regions:
                continue

            local_labels = _agglomerative_cluster(embeddings, self.similarity_threshold)
            cluster_to_global: dict[int, str] = {}
            for label in sorted(set(local_labels)):
                idxs = [i for i, lbl in enumerate(local_labels) if lbl == label]
                mean_emb = np.mean([embeddings[i] for i in idxs], axis=0)
                valid_f0s = [val for i in idxs if (val := f0s[i]) is not None]
                med_f0 = float(np.median(valid_f0s)) if valid_f0s else None
                total_dur = sum(valid_regions[i].duration_ms for i in idxs)
                cluster_to_global[label] = active_registry.match_or_register(
                    mean_emb, f0_hz=med_f0, weight=max(0.5, total_dur / 1000.0)
                )

            for reg, lbl in zip(valid_regions, local_labels):
                turns.append(
                    DiarizationTurn(
                        start_ms=reg.start_ms,
                        end_ms=reg.end_ms,
                        speaker_id=cluster_to_global[lbl],
                        confidence=reg.confidence,
                    )
                )

        # Merge consecutive turns belonging to the same speaker separated by tiny gaps
        merged_turns: list[DiarizationTurn] = []
        for turn in sorted(turns, key=lambda t: t.start_ms):
            if (
                merged_turns
                and merged_turns[-1].speaker_id == turn.speaker_id
                and (turn.start_ms - merged_turns[-1].end_ms) <= 300.0
            ):
                prev = merged_turns[-1]
                merged_turns[-1] = DiarizationTurn(
                    start_ms=prev.start_ms,
                    end_ms=max(prev.end_ms, turn.end_ms),
                    speaker_id=prev.speaker_id,
                    confidence=0.5 * (prev.confidence + turn.confidence),
                )
            else:
                merged_turns.append(turn)

        profiles = active_registry.export_profiles(speaker_voice_map=speaker_voice_map)
        backend = "wespeaker_onnx" if session is not None else "acoustic_f0_spectral"
        log.info(
            "diarization_complete",
            backend=backend,
            turns=len(merged_turns),
            speakers=len(profiles),
        )
        return DiarizationResult(turns=merged_turns, speakers=profiles, backend_used=backend)
