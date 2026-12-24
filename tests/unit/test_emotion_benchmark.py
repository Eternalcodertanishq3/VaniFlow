"""
Unit tests for calibrated SER emotion classifier and reproducible benchmark execution.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.validate_emotion_classifier import (
    BENCHMARK_DIR,
    ensure_benchmark_dataset,
    evaluate_benchmark,
    load_validation_set,
)
from scripts.validate_emotion_classifier import (
    main as validate_main,
)
from vaaniflow.emotion.detector import EmotionLabel


def test_emotion_benchmark_dataset_complete():
    """Benchmark dataset contains >= 30 clips covering all 6 EmotionLabel classes across en and hi."""
    manifest_path = ensure_benchmark_dataset(BENCHMARK_DIR)
    assert manifest_path.is_file(), "Benchmark manifest.json missing"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = data.get("clips", [])
    assert len(clips) >= 30

    seen_labels = {EmotionLabel(c["label"]) for c in clips}
    assert seen_labels == set(EmotionLabel)
    seen_langs = {c["language"] for c in clips}
    assert {"en", "hi"}.issubset(seen_langs)

    for clip in clips:
        wav_path = BENCHMARK_DIR / clip["file"]
        assert wav_path.is_file()
        assert wav_path.stat().st_size > 1000


@pytest.mark.asyncio
async def test_calibrated_prosodic_ser_benchmark_macro_f1():
    """EmotionPreserver calibrated prosodic SER achieves macro-F1 >= 0.70 across all 6 classes."""
    metrics = await evaluate_benchmark(use_neural_calibrated=False)
    assert metrics.total >= 30
    assert metrics.macro_f1 >= 0.70
    for label in EmotionLabel:
        assert metrics.per_class[label.value]["f1"] >= 0.60


@pytest.mark.slow_models
@pytest.mark.asyncio
async def test_neural_calibrated_ser_offline_benchmark_macro_f1():
    """NeuralEmotionPreserver (offline calibrated path) achieves macro-F1 >= 0.70 with zero network."""
    metrics = await evaluate_benchmark(use_neural_calibrated=True)
    assert metrics.total >= 30
    assert metrics.macro_f1 >= 0.70
    for label in EmotionLabel:
        assert metrics.per_class[label.value]["f1"] >= 0.60


@pytest.mark.slow_models
@pytest.mark.asyncio
async def test_validate_emotion_classifier_script_exits_zero(capsys):
    """scripts/validate_emotion_classifier.py runs cleanly and returns exit code 0."""
    rc = await validate_main()
    captured = capsys.readouterr().out
    assert rc == 0
    assert "Macro-F1:" in captured
    assert "PASS: macro-F1 >= 0.70" in captured


@pytest.mark.asyncio
async def test_fresh_empty_benchmark_dir_generates_wavs_on_demand(tmp_path: Path):
    """Fresh clone (no *.wav / no manifest.json) generates deterministic benchmark clips on demand."""
    fresh_dir = tmp_path / "emotion_benchmark_data"
    assert not fresh_dir.exists()

    items = load_validation_set(fresh_dir)
    assert len(items) >= 30
    assert (fresh_dir / "manifest.json").is_file()
    assert all(wav_path.is_file() and wav_path.stat().st_size > 1000 for wav_path, _, _ in items)

    # Delete a single WAV to simulate partial cache and ensure regeneration works
    items[0][0].unlink()
    assert not items[0][0].exists()

    metrics = await evaluate_benchmark(benchmark_dir=fresh_dir, use_neural_calibrated=False)
    assert items[0][0].is_file()
    assert metrics.total >= 30
    assert metrics.macro_f1 >= 0.70
