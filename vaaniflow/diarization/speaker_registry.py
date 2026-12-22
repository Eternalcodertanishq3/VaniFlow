"""
Persistent cross-chunk SpeakerRegistry using L2-normalized speaker embeddings
and F0-based gender baseline estimation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from vaaniflow.models import SpeakerProfile


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two vectors."""
    va = _l2_normalize(a)
    vb = _l2_normalize(b)
    if va.size == 0 or vb.size == 0 or va.size != vb.size:
        return 0.0
    return float(np.clip(np.dot(va, vb), -1.0, 1.0))


def estimate_f0_hz(samples: np.ndarray, sample_rate: int) -> float | None:
    """Estimate median voiced fundamental frequency (F0) via autocorrelation."""
    if samples.size < int(sample_rate * 0.04):
        return None
    frame_len = max(256, int(sample_rate * 0.04))  # 40 ms
    hop = max(128, frame_len // 2)
    min_lag = max(1, int(sample_rate / 400.0))  # 400 Hz max
    max_lag = min(frame_len - 1, int(sample_rate / 65.0))  # 65 Hz min
    if max_lag <= min_lag:
        return None

    f0_values: list[float] = []
    window = np.hanning(frame_len).astype(np.float32)
    for start in range(0, samples.size - frame_len + 1, hop):
        frame = samples[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.015:
            continue
        centered = (frame - float(np.mean(frame))) * window
        energy = float(np.dot(centered, centered))
        if energy <= 1e-8:
            continue
        # FFT-accelerated autocorrelation
        n_fft = 1 << (2 * frame_len - 1).bit_length()
        spec = np.fft.rfft(centered, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:frame_len]
        ac0 = float(ac[0])
        if ac0 <= 1e-8:
            continue
        segment = ac[min_lag : max_lag + 1] / ac0
        peak_idx = int(np.argmax(segment))
        peak_val = float(segment[peak_idx])
        if peak_val >= 0.45:
            lag = min_lag + peak_idx
            f0_values.append(float(sample_rate) / float(lag))

    if not f0_values:
        return None
    return float(np.median(np.asarray(f0_values, dtype=np.float32)))


def classify_gender_from_f0(f0_hz: float | None) -> Literal["Male", "Female", "Unknown"]:
    """Map median F0 (Hz) to coarse Male / Female / Unknown baseline."""
    if f0_hz is None or f0_hz <= 0.0:
        return "Unknown"
    if f0_hz < 165.0:
        return "Male"
    if f0_hz >= 180.0:
        return "Female"
    return "Unknown"


@dataclass
class RegisteredSpeaker:
    speaker_id: str
    centroid: np.ndarray
    sample_count: int = 1
    f0_samples: list[float] = field(default_factory=list)
    display_name: str = ""
    target_voice_id: str | None = None
    clone_reference_artifact_id: str | None = None
    clone_consent_attested: bool = False
    fallback_gender: Literal["Male", "Female", "Unknown"] = "Unknown"

    @property
    def detected_gender(self) -> Literal["Male", "Female", "Unknown"]:
        if not self.f0_samples:
            return self.fallback_gender
        return classify_gender_from_f0(float(np.median(self.f0_samples)))

    def to_profile(self) -> SpeakerProfile:
        return SpeakerProfile(
            speaker_id=self.speaker_id,
            display_name=self.display_name or self.speaker_id.replace("_", " ").title(),
            detected_gender=self.detected_gender,
            target_voice_id=self.target_voice_id,
            clone_reference_artifact_id=self.clone_reference_artifact_id,
            clone_consent_attested=self.clone_consent_attested,
            embedding_centroid=[round(float(x), 6) for x in _l2_normalize(self.centroid).tolist()],
        )


class SpeakerRegistry:
    """
    Maintains persistent speaker IDs (`SPEAKER_00`, `SPEAKER_01`, ...) across
    long-form chunk boundaries using cosine similarity matching.
    """

    def __init__(self, similarity_threshold: float = 0.72) -> None:
        self.similarity_threshold = similarity_threshold
        self._speakers: dict[str, RegisteredSpeaker] = {}

    @property
    def speakers(self) -> dict[str, RegisteredSpeaker]:
        return dict(self._speakers)

    def _next_speaker_id(self) -> str:
        idx = 0
        while True:
            candidate = f"SPEAKER_{idx:02d}"
            if candidate not in self._speakers:
                return candidate
            idx += 1

    def seed_profiles(self, profiles: list[SpeakerProfile]) -> None:
        """Restore persisted SpeakerProfiles (including centroids) into the registry."""
        for p in profiles:
            if p.embedding_centroid:
                centroid = _l2_normalize(np.asarray(p.embedding_centroid, dtype=np.float32))
            else:
                centroid = np.zeros(0, dtype=np.float32)
            self._speakers[p.speaker_id] = RegisteredSpeaker(
                speaker_id=p.speaker_id,
                centroid=centroid,
                sample_count=1,
                display_name=p.display_name,
                target_voice_id=p.target_voice_id,
                clone_reference_artifact_id=p.clone_reference_artifact_id,
                clone_consent_attested=p.clone_consent_attested,
                fallback_gender=p.detected_gender,
            )

    def match_or_register(
        self,
        embedding: np.ndarray,
        *,
        f0_hz: float | None = None,
        weight: float = 1.0,
    ) -> str:
        """Match an embedding to an existing speaker (>= threshold) or register a new one."""
        norm_emb = _l2_normalize(embedding)
        best_id: str | None = None
        best_sim = -1.0

        for spk_id, reg in self._speakers.items():
            if reg.centroid.size == 0 or reg.centroid.size != norm_emb.size:
                continue
            sim = cosine_similarity(reg.centroid, norm_emb)
            if sim > best_sim:
                best_sim = sim
                best_id = spk_id

        if best_id is not None and best_sim >= self.similarity_threshold:
            reg = self._speakers[best_id]
            alpha = min(0.5, max(0.05, float(weight) / float(reg.sample_count + weight)))
            reg.centroid = _l2_normalize((1.0 - alpha) * reg.centroid + alpha * norm_emb)
            reg.sample_count += 1
            if f0_hz is not None and f0_hz > 0.0:
                reg.f0_samples.append(f0_hz)
            return best_id

        new_id = self._next_speaker_id()
        f0_list = [f0_hz] if (f0_hz is not None and f0_hz > 0.0) else []
        self._speakers[new_id] = RegisteredSpeaker(
            speaker_id=new_id,
            centroid=norm_emb,
            sample_count=1,
            f0_samples=f0_list,
        )
        return new_id

    def export_profiles(
        self,
        speaker_voice_map: dict[str, str] | None = None,
    ) -> list[SpeakerProfile]:
        """Export ordered SpeakerProfile models, applying explicit voice overrides."""
        vmap = speaker_voice_map or {}
        profiles: list[SpeakerProfile] = []
        for spk_id in sorted(self._speakers.keys()):
            prof = self._speakers[spk_id].to_profile()
            if spk_id in vmap:
                prof.target_voice_id = vmap[spk_id]
            profiles.append(prof)
        return profiles
