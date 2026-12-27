"""
Deterministic synthetic multi-stem audio fixtures and starter real-media manifest generator.

All synthetic audio generated here is explicitly flagged with `is_synthetic_media=True`
and is intended for source-separation SDR/SI-SDR probes, timing/RTF measurements, and
smoke tests — NOT as a substitute for real human speech WER/CER benchmarks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from vaaniflow.bench.schema import (
    BenchClipSpec,
    BenchDatasetManifest,
    BenchLanguage,
    SegmentTimingSpec,
)


def _synth_vocal_surrogate(sr: int, duration_s: float, seed: int) -> np.ndarray:
    """Generate a syllable-modulated harmonic tone resembling speech formant energy."""
    rng = np.random.default_rng(seed)
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Pitch contour drifting between 120 Hz and 210 Hz
    f0 = 155.0 + 30.0 * np.sin(2.0 * np.pi * 0.45 * t) + 12.0 * np.sin(2.0 * np.pi * 1.15 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(sr)

    # Speech-like harmonic stack (formant rolloff)
    sig = (
        0.50 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.22 * np.sin(3.0 * phase)
        + 0.14 * np.sin(4.0 * phase)
        + 0.08 * np.sin(5.0 * phase)
    )

    # Syllable amplitude envelope (~4 Hz modulation with pauses)
    syl = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.8 * t + rng.uniform(0, np.pi)))
    pause_gate = (np.sin(2.0 * np.pi * 0.55 * t) > -0.65).astype(np.float64)
    env = (0.15 + 0.85 * syl) * pause_gate

    # Smooth fade in/out to avoid clicks
    fade = min(int(0.03 * sr), n // 10)
    if fade > 0:
        env[:fade] *= np.linspace(0.0, 1.0, fade)
        env[-fade:] *= np.linspace(1.0, 0.0, fade)

    out = sig * env
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out = out / peak * 0.55
    return out.astype(np.float32)


def _synth_ambient_music_bed(sr: int, duration_s: float, seed: int) -> np.ndarray:
    """Generate a low/high-band harmonic pad + soft rhythmic pulse (non-speech bed)."""
    rng = np.random.default_rng(seed + 101)
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Bass drone (65 Hz & 98 Hz) + airy high pad (2640 Hz & 3520 Hz)
    bass = 0.45 * np.sin(2.0 * np.pi * 65.41 * t) + 0.25 * np.sin(2.0 * np.pi * 98.0 * t)
    pad = 0.18 * np.sin(2.0 * np.pi * 2640.0 * t) + 0.12 * np.sin(2.0 * np.pi * 3520.0 * t)

    # Rhythmic pulse every 0.5 s (120 BPM)
    beat_phase = np.mod(t, 0.5)
    pulse = np.exp(-beat_phase * 28.0) * np.sin(2.0 * np.pi * 110.0 * beat_phase) * 0.35

    # Subtle filtered room noise
    noise = rng.normal(0.0, 0.015, size=n)

    out = bass + pad + pulse + noise
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out = out / peak * 0.35
    return out.astype(np.float32)


def generate_synthetic_separation_fixture(
    out_dir: Path,
    *,
    duration_s: float = 6.0,
    sample_rate: int = 44100,
    seed: int = 42,
    clip_id: str = "sep_synth_01",
    language: BenchLanguage = BenchLanguage.EN,
) -> BenchClipSpec:
    """Write deterministic mix.wav, vocals.wav, and ambient.wav stems and return a BenchClipSpec."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals = _synth_vocal_surrogate(sample_rate, duration_s, seed)
    ambient = _synth_ambient_music_bed(sample_rate, duration_s, seed)
    mix = np.clip(vocals + ambient, -0.99, 0.99).astype(np.float32)

    mix_path = out_dir / f"{clip_id}_mix.wav"
    vox_path = out_dir / f"{clip_id}_vocals.wav"
    amb_path = out_dir / f"{clip_id}_ambient.wav"

    sf.write(str(mix_path), mix, sample_rate, subtype="PCM_16")
    sf.write(str(vox_path), vocals, sample_rate, subtype="PCM_16")
    sf.write(str(amb_path), ambient, sample_rate, subtype="PCM_16")

    dur_ms = duration_s * 1000.0
    mid_ms = round(dur_ms / 2.0, 1)
    return BenchClipSpec(
        clip_id=clip_id,
        language=language,
        target_language="hi" if language == BenchLanguage.EN else "en",
        media_path=mix_path.name,
        clean_vocals_path=vox_path.name,
        clean_ambient_path=amb_path.name,
        expected_duration_ms=dur_ms,
        segments=[
            SegmentTimingSpec(segment_id="seg_1", start_ms=0.0, end_ms=mid_ms, text="[synthetic probe 1]"),
            SegmentTimingSpec(segment_id="seg_2", start_ms=mid_ms, end_ms=dur_ms, text="[synthetic probe 2]"),
        ],
        speaker_count=1,
        is_synthetic_media=True,
        license="CC0-1.0 (synthetic generated locally)",
        source_corpus="vaaniflow-synthetic-stem-probe",
        tags=["synthetic", "separation", "timing"],
    )


def build_starter_manifest(
    out_dir: Path,
    *,
    include_synthetic_separation: bool = True,
    duration_s: float = 6.0,
) -> Path:
    """
    Create a starter benchmark manifest covering en, hi, ta, bn, or, and hi-en (Hinglish).

    Real-media slots have `media_path=None` placeholders (so the harness honestly skips
    them until you supply licensed recordings, e.g. from FLEURS / IndicVoices / Kathbath).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[BenchClipSpec] = []

    if include_synthetic_separation:
        clips.append(
            generate_synthetic_separation_fixture(
                out_dir,
                duration_s=duration_s,
                clip_id="sep_synth_en_01",
                language=BenchLanguage.EN,
                seed=42,
            )
        )
        clips.append(
            generate_synthetic_separation_fixture(
                out_dir,
                duration_s=duration_s,
                clip_id="sep_synth_hi_01",
                language=BenchLanguage.HI,
                seed=99,
            )
        )

    templates: list[tuple[str, BenchLanguage, str, str, str]] = [
        (
            "real_en_01",
            BenchLanguage.EN,
            "hi",
            "Welcome to VaaniFlow, our local-first multilingual dubbing workstation.",
            "हमारे लोकल-फर्स्ट बहुभाषी डबिंग वर्कस्टेशन वाणीफ्लो में आपका स्वागत है।",
        ),
        (
            "real_hi_01",
            BenchLanguage.HI,
            "en",
            "आज हम भारत की प्रमुख भाषाओं में ऑडियो डबिंग की गुणवत्ता माप रहे हैं।",
            "Today we are measuring audio dubbing quality across major Indian languages.",
        ),
        (
            "real_ta_01",
            BenchLanguage.TA,
            "en",
            "இன்று நாம் தமிழ் ஒலி மொழிமாற்றத்தின் தரத்தைச் சோதிக்கிறோம்.",
            "Today we are testing the quality of Tamil audio dubbing.",
        ),
        (
            "real_bn_01",
            BenchLanguage.BN,
            "en",
            "আজ আমরা বাংলা অডিও ডাবিংয়ের মান পরীক্ষা করছি।",
            "Today we are testing the quality of Bengali audio dubbing.",
        ),
        (
            "real_or_01",
            BenchLanguage.OR,
            "en",
            "ଆଜି ଆମେ ଓଡ଼ିଆ ଅଡିଓ ଡବିଂର ଗୁଣବତ୍ତା ପରୀକ୍ଷା କରୁଛୁ।",
            "Today we are testing the quality of Odia audio dubbing.",
        ),
        (
            "real_hien_01",
            BenchLanguage.HINGLISH,
            "en",
            "Yeh dubbing workflow kaafi fast hai aur offline mode mein bhi kaam karta hai.",
            "This dubbing workflow is quite fast and also works in offline mode.",
        ),
    ]

    for cid, lang, tgt, ref_tr, ref_mt in templates:
        clips.append(
            BenchClipSpec(
                clip_id=cid,
                language=lang,
                target_language=tgt,
                media_path=None,
                reference_transcript=ref_tr,
                reference_translation=ref_mt,
                is_synthetic_media=False,
                license="replace-with-source-license",
                source_corpus="placeholder-supply-real-media",
                tags=["real-media-template", lang.value],
            )
        )

    manifest = BenchDatasetManifest(
        name="vaaniflow-bench-starter",
        description=(
            "Starter benchmark manifest covering English, Hindi, Tamil, Bengali, Odia, and Hinglish. "
            "Synthetic stem fixtures enable immediate offline SDR/SI-SDR & timing probes; supply licensed "
            "human recordings in the real_* entries for credible WER/CER and chrF++ proof numbers."
        ),
        license="CC0-1.0 for synthetic probes; user-supplied license for real media",
        clips=clips,
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest_path
