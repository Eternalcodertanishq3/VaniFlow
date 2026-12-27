# VaaniFlow Benchmark Suite (`vaaniflow-bench`)

Repeatable, honest benchmark harness measuring **English + Indic (`hi`, `ta`, `bn`, `or`, Hinglish `hi-en`)** dubbing quality and performance across **offline local** vs. **hybrid cloud** profiles.

## Metrics Measured

- **WER / CER** (micro-averaged corpus rate + per-clip): Unicode NFC normalized, preserving Indic combining marks (matras, nukta, halant — Unicode categories `L*`, `M*`, `N*`). Punctuation including Devanagari danda (`।` / `॥`) is normalized to whitespace.
- **chrF++** (`0–100` scale): Popović (2017) / `sacrebleu`-compatible defaults (`char_order=6`, `word_order=2`, `beta=2.0`, `char_whitespace=False`).
- **SDR / SI-SDR (dB)**: Aligned energy-ratio SDR and Le Roux et al. (2019) zero-mean scale-invariant SI-SDR for vocal and ambient stems against clean references.
- **Timing Drift (`ms` & `%`)**: Segment-level and end-to-end duration alignment error.
- **RTF (`x`)**: Wall-clock processing time divided by audio duration (`< 1.0x` = faster than real time).

## Zero-Fabrication Policy

- Any missing media, gated HF weight (e.g., AI4Bharat `indic-conformer-600m`, `indictrans2-*`, `indic-parler-tts`), unsupported language pair (`faster-whisper` does not support Odia `or`), or unopted cloud API is explicitly reported as `skipped` or `unavailable` with the reason — **never** filled with placeholder scores.
- Synthetic stem probes are always tagged `is_synthetic_media: true` and banner-labeled in Markdown reports. Because synthetic vocal surrogates are harmonic sine stacks (no human formants/fricatives), neural HTDemucs classifies them primarily as `other`/instrumental rather than `vocals`. Never quote synthetic probe outputs as human speech WER/CER or as a comparison between `spectral-stft` and `HTDemucs`.
- Timing-clamp probes (when no real TTS audio is synthesized) exercise `vaaniflow.utils.timing.calculate_speed_factor` boundary clamping (`[0.7, 1.5]`) deterministically and are explicitly labeled `timing-clamp-probe(...)`, never real TTS duration drift.
- API keys are never printed or written into reports (boolean presence only). Cloud APIs are **never** invoked unless `--allow-cloud` is explicitly passed with a non-offline profile.
- Optional `--warmup-asr` executes one untimed `beam_size=1` CUDA warmup pass before the first timed Whisper clip so cold-start kernel JIT never inflates the first language's RTF.
- Identical local Whisper checkpoints reuse cached per-clip ASR outputs across profiles in the same run by default (disable with `--no-reuse-asr`) to eliminate non-deterministic FP16 drift.
- Dispersion tables report sample `std` and deterministic percentile bootstrap 95% CIs (`1,000` resamples, `seed=42`) whenever `n >= 5`.

## Quick Start

```bash
# 1. Inspect local hardware, cached models, FFmpeg, and key presence (no secrets)
vaaniflow-bench env-check

# 2. Generate a starter manifest (en, hi, ta, bn, or, hi-en) + synthetic stem fixtures
vaaniflow-bench init-manifest --out-dir benchmarks/work --duration 6.0

# 3. Run offline baseline (zero network egress; deterministic HTDemucs shifts=0)
vaaniflow-bench run \
  --manifest benchmarks/work/manifest.json \
  --profiles offline \
  --separator both \
  --demucs-shifts 0 \
  --out-json benchmarks/reports/offline-run.json \
  --out-md benchmarks/reports/offline-run.md

# 4. Run offline vs. hybrid comparison (explicit cloud opt-in required!)
vaaniflow-bench run \
  --manifest benchmarks/work/manifest.json \
  --profiles offline,hybrid \
  --allow-cloud \
  --out-json benchmarks/reports/compare-run.json \
  --out-md benchmarks/reports/compare-run.md

# 5. Score externally produced predictions (e.g., partner studio outputs)
vaaniflow-bench score \
  --predictions predictions.jsonl \
  --out-json benchmarks/reports/scored.json \
  --out-md benchmarks/reports/scored.md

# 6. Compare two saved JSON reports (optional --baseline-profile / --candidate-profile for multi-profile reports)
vaaniflow-bench compare \
  --baseline benchmarks/reports/offline-run.json \
  --candidate benchmarks/reports/compare-run.json \
  --out-md benchmarks/reports/diff.md
```

You can also invoke via module path without reinstalling: `python -m vaaniflow.bench ...`.

## Supplying Real Licensed Media for Public Proof Numbers

For credible external OTT/studio proof numbers, populate the `real_*` entries in `manifest.json` with properly licensed real human recordings (never commit restricted audio into Git — `*.wav` and `*.mp3` are gitignored):

| Language | Code | Suggested Open Corpora | Notes |
|---|---|---|---|
| English | `en` | Google FLEURS (`en_us`/`en_in`), LibriSpeech | Clean + accented Indian English |
| Hindi | `hi` | AI4Bharat Kathbath, IndicVoices, FLEURS (`hi_in`) | Devanagari reference transcripts |
| Tamil | `ta` | AI4Bharat Kathbath, IndicVoices, FLEURS (`ta_in`) | Tamil script, agglutinative WER+CER |
| Bengali | `bn` | AI4Bharat Kathbath, IndicVoices, FLEURS (`bn_in`) | Bengali script, NFC normalized |
| Odia | `or` | AI4Bharat Kathbath, IndicVoices, FLEURS (`or_in`) | Requires `indic-conformer-600m` (Whisper lacks `or`) |
| Hinglish | `hi-en` | Licensed conversational podcasts / studio clips | Mixed Devanagari/Roman code-switch |

For source-separation SDR proof on real media, supply aligned `clean_vocals_path` and `clean_ambient_path` stems (e.g., MUSDB18-HQ or licensed studio M&E stems).

## Measured Local Reports

- [`reports/fleurs-n25-large-v3-turbo-gpu.md`](reports/fleurs-n25-large-v3-turbo-gpu.md) / [`reports/fleurs-n25-large-v3-turbo-gpu.json`](reports/fleurs-n25-large-v3-turbo-gpu.json) — **Upgraded 125-clip parallel Google FLEURS (CC BY 4.0) benchmark (`n=25`/lang: `en`, `hi`, `ta`, `bn`, `or`)** on `NVIDIA GeForce RTX 4050 Laptop GPU` (peak `nvidia-smi used=2381 MiB`, CUDA warmup enabled, cold-load excluded & reused ASR latency included in `end_to_end_rtf`, bootstrap 95% CIs):
  - **Offline ASR (`faster-whisper large-v3-turbo`, `cuda/float16`)**: `en` **4.52% WER** (`0.101x`), `hi` **27.87% WER** (`0.152x`), `ta` **64.00% WER** (`0.226x`), `bn` **83.20% WER** (`0.182x`), `or` unavailable (requires gated AI4Bharat `IndicConformer-600M`).
  - **Hybrid MT (`Sarvam mayura:v1`, oracle reference transcripts)**: `bn→en` **61.64** (n=25), `hi→en` **57.51** (n=25), `or→en` **54.01** (n=25), `en→hi` **53.65** (n=15; 10 clips hit transient HTTP 500), `ta→en` **52.97** (n=25). Offline `IndicTrans2` unavailable pending `HF_TOKEN`.
  - Charts: [`reports/charts/fleurs_n25_turbo_dashboard_summary.png`](reports/charts/fleurs_n25_turbo_dashboard_summary.png), [`fleurs_n25_turbo_asr_wer_cer.png`](reports/charts/fleurs_n25_turbo_asr_wer_cer.png), [`fleurs_n25_turbo_mt_chrf_comparison.png`](reports/charts/fleurs_n25_turbo_mt_chrf_comparison.png), [`fleurs_n25_turbo_latency_rtf.png`](reports/charts/fleurs_n25_turbo_latency_rtf.png), [`fleurs_n25_turbo_mt_latency_ms.png`](reports/charts/fleurs_n25_turbo_mt_latency_ms.png).
- [`reports/fleurs-n25-medium-gpu.md`](reports/fleurs-n25-medium-gpu.md) / [`reports/fleurs-n25-medium-gpu.json`](reports/fleurs-n25-medium-gpu.json) & [`reports/fleurs-n25-medium-vs-turbo.md`](reports/fleurs-n25-medium-vs-turbo.md) — **Apples-to-apples `faster-whisper medium` vs `large-v3-turbo` comparison** on the exact same `n=25`/lang clips (`cuda/float16`, CUDA warmup enabled, peak `nvidia-smi used=2253 MiB`). `large-v3-turbo` is **1.5×–5.7× faster** and improves `en`/`hi`/`bn` accuracy, while `medium` achieves lower Tamil (`ta`) error rate (`50.67%` vs `64.00%` micro WER).
  - Chart: [`reports/charts/fleurs_n25_medium_vs_turbo.png`](reports/charts/fleurs_n25_medium_vs_turbo.png).
  - Regenerate clips (gitignored under `benchmarks/data/fleurs_n25/`): `python benchmarks/fetch_fleurs.py --clips-per-lang 25 --out-dir benchmarks/data/fleurs_n25`
  - Note: Pass `WHISPER_DEVICE=cuda WHISPER_COMPUTE_TYPE=float16` to run Whisper on GPU (default `Settings` uses `cpu/int8`).
- [`reports/fleurs-offline-vs-hybrid-gpu.md`](reports/fleurs-offline-vs-hybrid-gpu.md) / [`reports/fleurs-offline-vs-hybrid-gpu.json`](reports/fleurs-offline-vs-hybrid-gpu.json) — Initial **pilot 25-clip (`n=5`/lang) Google FLEURS** run (`faster-whisper medium/cuda/float16` vs `Sarvam mayura:v1`, pre-warmup, pre-ASR-reuse). Retained for reproducibility; charts in [`reports/charts/fleurs_*.{png,svg}`](reports/charts/).
- [`reports/local-baseline-cpu.md`](reports/local-baseline-cpu.md) / [`reports/local-baseline-cpu.json`](reports/local-baseline-cpu.json) — Real CPU-only local measurements captured with `vaaniflow-bench` on this workstation (clearly separates synthetic multi-stem separation probes from unavailable real-media/gated/cloud metrics).
