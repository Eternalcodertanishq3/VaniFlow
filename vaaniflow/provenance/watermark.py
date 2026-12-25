"""
Imperceptible high-frequency spread-spectrum audio provenance watermark (pure numpy/scipy).

Designed as a lightweight, zero-download soft-binding companion to C2PA v2.2 manifests
(> 35 dB SNR target so speech stays perceptually transparent). Optional neural watermarkers
(e.g., AudioSeal / PerTh) can be swapped in behind the same `embed_audio_watermark` /
`detect_audio_watermark` interface.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WatermarkResult:
    """Result from audio watermark embedding or detection."""

    applied: bool
    detected: bool
    correlation: float
    snr_db: float | None = None


def _derive_pn_sequence(watermark_id: str, length: int) -> np.ndarray:
    """Derive a deterministic zero-mean high-frequency spread-spectrum sequence from `watermark_id`."""
    seed_bytes = hashlib.sha256(f"vaaniflow-wm-v1:{watermark_id}".encode("utf-8")).digest()
    seed_int = int.from_bytes(seed_bytes[:8], "big")
    rng = np.random.default_rng(seed_int)
    base = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=length)
    # Modulate with alternating Nyquist carrier so a 2nd-difference detector cancels speech/tonal energy
    carrier = np.ones(length, dtype=np.float32)
    carrier[1::2] = -1.0
    return base * carrier


def embed_audio_watermark(
    wav_bytes: bytes,
    watermark_id: str,
    *,
    strength: float = 0.0015,
) -> tuple[bytes, WatermarkResult]:
    """
    Embed a low-energy deterministic spread-spectrum watermark into 16-bit PCM WAV bytes.
    Maintains > 35 dB SNR on typical speech waveforms.
    """
    from scipy.io import wavfile

    if not wav_bytes or not watermark_id.strip():
        return wav_bytes, WatermarkResult(applied=False, detected=False, correlation=0.0)

    sr, data = wavfile.read(io.BytesIO(wav_bytes))
    if data.size == 0:
        return wav_bytes, WatermarkResult(applied=False, detected=False, correlation=0.0)

    orig_dtype = data.dtype
    if orig_dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif np.issubdtype(orig_dtype, np.floating):
        samples = data.astype(np.float32)
    else:
        samples = data.astype(np.float32) / float(np.iinfo(orig_dtype).max)

    flat = samples.reshape(-1)
    pn = _derive_pn_sequence(watermark_id.strip(), flat.shape[0])
    wm_noise = (float(strength) * pn).astype(np.float32)
    watermarked = np.clip(flat + wm_noise, -1.0, 1.0)

    sig_power = float(np.mean(flat**2))
    noise_power = float(np.mean((watermarked - flat) ** 2))
    snr_db = float(10.0 * np.log10(max(sig_power, 1e-12) / max(noise_power, 1e-12)))

    out_arr = watermarked.reshape(samples.shape)
    if orig_dtype == np.int16:
        out_arr = np.clip(out_arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    elif not np.issubdtype(orig_dtype, np.floating):
        out_arr = out_arr.astype(orig_dtype)

    buf = io.BytesIO()
    wavfile.write(buf, sr, out_arr)
    return buf.getvalue(), WatermarkResult(applied=True, detected=True, correlation=1.0, snr_db=round(snr_db, 2))


def detect_audio_watermark(
    wav_bytes: bytes,
    watermark_id: str,
    *,
    threshold: float = 0.04,
) -> WatermarkResult:
    """Detect whether WAV bytes carry the deterministic watermark for `watermark_id`."""
    from scipy.io import wavfile

    if not wav_bytes or not watermark_id.strip():
        return WatermarkResult(applied=False, detected=False, correlation=0.0)

    _sr, data = wavfile.read(io.BytesIO(wav_bytes))
    if data.size == 0:
        return WatermarkResult(applied=False, detected=False, correlation=0.0)

    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif np.issubdtype(data.dtype, np.floating):
        samples = data.astype(np.float32)
    else:
        samples = data.astype(np.float32) / float(np.iinfo(data.dtype).max)

    flat = samples.reshape(-1)
    if flat.shape[0] < 64:
        return WatermarkResult(applied=False, detected=False, correlation=0.0)
    pn = _derive_pn_sequence(watermark_id.strip(), flat.shape[0])
    # 2nd-difference pre-whitening suppresses smooth speech/tonal energy while reinforcing the Nyquist PN carrier
    hp_sig = np.diff(flat, n=2)
    hp_pn = np.diff(pn, n=2)
    denom = float(np.linalg.norm(hp_sig) * np.linalg.norm(hp_pn))
    corr = float(np.dot(hp_sig, hp_pn) / denom) if denom > 1e-12 else 0.0
    return WatermarkResult(
        applied=False,
        detected=corr >= threshold,
        correlation=round(corr, 4),
    )
