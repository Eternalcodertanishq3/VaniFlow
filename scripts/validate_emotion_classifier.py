"""
Validation & benchmark script for VaaniFlow Speech Emotion Recognition (SER).

Runs calibrated EmotionPreserver and NeuralEmotionPreserver (in zero-egress offline
calibrated mode) against the reproducible labeled benchmark dataset under
`scripts/emotion_benchmark_data/` (covering all 6 EmotionLabel classes across
English and Hindi tags), prints per-class Precision/Recall/F1, macro-F1, overall
accuracy, and confusion matrix, and enforces macro-F1 >= 0.70.

Run manually: python scripts/validate_emotion_classifier.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vaaniflow.emotion.detector import EmotionLabel, EmotionPreserver
from vaaniflow.emotion.neural_detector import NeuralEmotionPreserver

BENCHMARK_DIR = Path(__file__).resolve().parent / "emotion_benchmark_data"
MANIFEST_FILE = BENCHMARK_DIR / "manifest.json"
MIN_MACRO_F1 = 0.70


def _generate_benchmark_dataset(benchmark_dir: Path) -> list[dict[str, Any]]:
    gen_path = Path(__file__).resolve().parent / "emotion_benchmark_data" / "generate_benchmark.py"
    spec = importlib.util.spec_from_file_location("vaaniflow_emotion_benchmark_gen", gen_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load benchmark generator at {gen_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_benchmark_dataset(benchmark_dir)


@dataclass(frozen=True)
class BenchmarkMetrics:
    total: int
    correct: int
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]
    confusion: dict[str, dict[str, int]]


def ensure_benchmark_dataset(benchmark_dir: Path = BENCHMARK_DIR) -> Path:
    """Ensure manifest.json and all labeled WAV clips exist on disk (handles .gitignore *.wav)."""
    manifest_path = benchmark_dir / "manifest.json"
    needs_generate = not manifest_path.is_file()

    if not needs_generate:
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            clips = data.get("clips", [])
            if not clips:
                needs_generate = True
            else:
                for clip in clips:
                    wav_path = benchmark_dir / clip["file"]
                    if not wav_path.is_file() or wav_path.stat().st_size == 0:
                        needs_generate = True
                        break
        except Exception:
            needs_generate = True

    if needs_generate:
        _generate_benchmark_dataset(benchmark_dir)

    return manifest_path


def load_validation_set(benchmark_dir: Path = BENCHMARK_DIR) -> list[tuple[Path, EmotionLabel, str]]:
    """Load labeled benchmark clips, generating deterministic WAVs on demand if missing."""
    manifest_path = ensure_benchmark_dataset(benchmark_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    items: list[tuple[Path, EmotionLabel, str]] = []
    for clip in data.get("clips", []):
        wav_path = benchmark_dir / clip["file"]
        label = EmotionLabel(clip["label"])
        lang = str(clip.get("language", "en"))
        items.append((wav_path, label, lang))
    return items


def compute_classification_metrics(
    truths: list[EmotionLabel],
    preds: list[EmotionLabel],
) -> BenchmarkMetrics:
    """Compute per-class Precision/Recall/F1, macro-F1, accuracy, and confusion matrix."""
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    correct = 0
    for actual, pred in zip(truths, preds, strict=True):
        confusion[actual.value][pred.value] += 1
        if actual == pred:
            correct += 1

    per_class: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for label in EmotionLabel:
        key = label.value
        tp = confusion[key][key]
        fp = sum(confusion[other.value][key] for other in EmotionLabel if other != label)
        fn = sum(confusion[key][other.value] for other in EmotionLabel if other != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[key] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(tp + fn),
        }
        f1_values.append(f1)

    total = len(truths)
    accuracy = correct / total if total > 0 else 0.0
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    return BenchmarkMetrics(
        total=total,
        correct=correct,
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class=per_class,
        confusion={k: dict(v) for k, v in confusion.items()},
    )


async def evaluate_benchmark(
    benchmark_dir: Path = BENCHMARK_DIR,
    use_neural_calibrated: bool = False,
) -> BenchmarkMetrics:
    """Run SER evaluation across all labeled clips in benchmark_dir."""
    validation_set = load_validation_set(benchmark_dir)
    if not validation_set:
        raise RuntimeError(f"Benchmark set in {benchmark_dir} is empty")

    if use_neural_calibrated:
        detector: EmotionPreserver | NeuralEmotionPreserver = NeuralEmotionPreserver(
            enabled=True, offline_mode=True
        )
    else:
        detector = EmotionPreserver(enabled=True)

    truths: list[EmotionLabel] = []
    preds: list[EmotionLabel] = []

    for wav_path, ground_truth, lang in validation_set:
        audio_bytes = wav_path.read_bytes()
        result = await detector.detect(audio_bytes, language=lang)
        truths.append(ground_truth)
        preds.append(result.label)

    return compute_classification_metrics(truths, preds)


def _print_report(title: str, metrics: BenchmarkMetrics) -> None:
    print(f"=== {title} ===")
    print(f"Samples: {metrics.total} | Accuracy: {metrics.accuracy * 100:.1f}% ({metrics.correct}/{metrics.total})")
    print(f"Macro-F1: {metrics.macro_f1:.4f}")
    print("\nPer-class metrics:")
    print(f"  {'Class':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>8}")
    for cls_name, stats in metrics.per_class.items():
        print(
            f"  {cls_name:<10} {stats['precision']:>10.4f} {stats['recall']:>10.4f} "
            f"{stats['f1']:>10.4f} {int(stats['support']):>8d}"
        )
    print("\nConfusion matrix (rows=actual, cols=predicted):")
    for actual, row in metrics.confusion.items():
        print(f"  {actual:<10}: {row}")
    print()


async def main() -> int:
    prosodic_metrics = await evaluate_benchmark(use_neural_calibrated=False)
    _print_report("Calibrated Prosodic SER (EmotionPreserver)", prosodic_metrics)

    neural_metrics = await evaluate_benchmark(use_neural_calibrated=True)
    _print_report("Language-Aware Calibrated SER (NeuralEmotionPreserver, offline)", neural_metrics)

    if prosodic_metrics.macro_f1 < MIN_MACRO_F1 or neural_metrics.macro_f1 < MIN_MACRO_F1:
        print(
            f"FAIL: macro-F1 below threshold {MIN_MACRO_F1:.2f} "
            f"(prosodic={prosodic_metrics.macro_f1:.4f}, neural={neural_metrics.macro_f1:.4f})"
        )
        return 1

    print(f"PASS: macro-F1 >= {MIN_MACRO_F1:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
