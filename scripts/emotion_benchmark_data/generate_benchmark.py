"""
Deterministic acoustic benchmark generator for VaniFlow Speech Emotion Recognition (SER).

Generates 36 labeled 16 kHz mono PCM WAV clips (6 EmotionLabel classes x 6 clips each,
covering both English ("en") and Hindi ("hi") language tags) with controlled prosodic
and spectral properties (F0 contour, vocal tremor, RMS energy, onset tempo, spectral tilt).
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
DURATION_S = 1.4

EMOTION_SPECS = {
    "neutral": {
        "f0_base": 162.0,
        "f0_mod_amp": 5.0,
        "f0_mod_hz": 1.2,
        "rms_target": 0.045,
        "tempo_bpm": 115.0,
        "harmonics": [(1.0, 0.72), (2.0, 0.35), (4.0, 0.16), (8.0, 0.08), (14.0, 0.05)],
        "noise_std": 0.002,
    },
    "happy": {
        "f0_base": 225.0,
        "f0_mod_amp": 22.0,
        "f0_mod_hz": 2.2,
        "rms_target": 0.056,
        "tempo_bpm": 164.0,
        "harmonics": [(1.0, 0.65), (2.0, 0.42), (4.0, 0.25), (8.0, 0.16), (13.0, 0.12)],
        "noise_std": 0.003,
    },
    "sad": {
        "f0_base": 105.0,
        "f0_mod_amp": 4.0,
        "f0_mod_hz": 0.8,
        "rms_target": 0.013,
        "tempo_bpm": 74.0,
        "harmonics": [(1.0, 0.85), (2.0, 0.25), (4.0, 0.10), (8.0, 0.04)],
        "noise_std": 0.0006,
    },
    "angry": {
        "f0_base": 180.0,
        "f0_mod_amp": 16.0,
        "f0_mod_hz": 3.0,
        "rms_target": 0.145,
        "tempo_bpm": 134.0,
        "harmonics": [(1.0, 0.45), (3.0, 0.35), (8.0, 0.32), (16.0, 0.34), (24.0, 0.28)],
        "noise_std": 0.028,
    },
    "excited": {
        "f0_base": 265.0,
        "f0_mod_amp": 28.0,
        "f0_mod_hz": 2.8,
        "rms_target": 0.135,
        "tempo_bpm": 178.0,
        "harmonics": [(1.0, 0.55), (2.0, 0.40), (6.0, 0.32), (12.0, 0.30), (18.0, 0.22)],
        "noise_std": 0.010,
    },
    "fearful": {
        "f0_base": 245.0,
        "f0_mod_amp": 48.0,
        "f0_mod_hz": 4.8,
        "rms_target": 0.068,
        "tempo_bpm": 112.0,
        "harmonics": [(1.0, 0.58), (2.0, 0.36), (6.0, 0.24), (11.0, 0.20), (16.0, 0.12)],
        "noise_std": 0.007,
    },
}


def synthesize_clip(spec: dict, rng: np.random.Generator, lang_offset: float) -> bytes:
    """Synthesize a deterministic 16 kHz mono WAV clip matching the acoustic spec."""
    n = int(SAMPLE_RATE * DURATION_S)
    t = np.linspace(0.0, DURATION_S, n, endpoint=False)

    f0_base = spec["f0_base"] * (1.0 + lang_offset + rng.uniform(-0.03, 0.03))
    mod_amp = spec["f0_mod_amp"] * rng.uniform(0.92, 1.08)
    mod_hz = spec["f0_mod_hz"] * rng.uniform(0.95, 1.05)

    inst_f0 = f0_base + mod_amp * np.sin(2.0 * np.pi * mod_hz * t)
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / SAMPLE_RATE

    signal = np.zeros_like(t)
    for mult, amp in spec["harmonics"]:
        signal += amp * np.sin(mult * phase)

    beat_hz = spec["tempo_bpm"] / 60.0
    envelope = 0.58 + 0.42 * np.sin(2.0 * np.pi * beat_hz * t)
    signal = signal * envelope + rng.normal(0.0, spec["noise_std"], size=n)

    current_rms = float(np.sqrt(np.mean(signal**2)))
    target_rms = spec["rms_target"] * rng.uniform(0.92, 1.08)
    if current_rms > 1e-8:
        signal = signal * (target_rms / current_rms)

    signal = np.clip(signal, -0.99, 0.99)
    pcm = (signal * 32767.0).astype(np.int16)

    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def generate_benchmark_dataset(output_dir: Path, seed: int = 20261219) -> list[dict]:
    """Generate 36 deterministic labeled WAV files + manifest.json in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    entries: list[dict] = []

    for emotion, spec in EMOTION_SPECS.items():
        for lang in ("en", "hi"):
            lang_offset = 0.02 if lang == "hi" else -0.01
            for idx in range(1, 4):
                filename = f"{emotion}_{lang}_{idx:02d}.wav"
                wav_bytes = synthesize_clip(spec, rng, lang_offset)
                (output_dir / filename).write_bytes(wav_bytes)
                entries.append(
                    {
                        "file": filename,
                        "label": emotion,
                        "language": lang,
                    }
                )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"seed": seed, "sample_rate": SAMPLE_RATE, "clips": entries}, indent=2),
        encoding="utf-8",
    )
    return entries


if __name__ == "__main__":
    target = Path(__file__).resolve().parent
    clips = generate_benchmark_dataset(target)
    print(f"Generated {len(clips)} benchmark clips in {target}")
