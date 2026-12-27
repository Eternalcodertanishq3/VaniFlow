# VaaniFlow Local CPU Baseline (Offline)

> **Note on Synthetic Fixtures:** This report includes synthetic multi-stem audio probes (`is_synthetic_media=true`). Synthetic stem metrics verify separation pipeline mechanics and repeatability, **not** real human speech recognition accuracy or neural vocal separation quality (e.g., HTDemucs classifies pure synthetic sine surrogates as `other`/instrumental rather than `vocals`). Never quote synthetic probes as production WER/CER or HTDemucs SDR.

> **Note on Timing Probe:** Rows tagged `timing-clamp-probe` / `timing-fit-probe` measure `vaaniflow.utils.timing` math deterministically under simulated expansion/contraction factors (including clamping boundaries), **not** real synthesized TTS audio duration.

## Run Provenance

| Field | Value |
|---|---|
| Run ID | `98bb0e6b49ad` |
| Schema Version | `1.0.0` |
| Timestamp (UTC) | `2026-12-25T11:51:18.367330+00:00` |
| Git Commit | `a94b325 (dirty)` |
| Dataset | `vaaniflow-bench-starter` |
| Platform | `Windows-10-10.0.26300-SP0` |
| Python | `3.11.0` |
| CPU / GPU | `20 cores` / `cpu` |
| PyTorch | `2.13.0+cpu` (CUDA=False) |
| FFmpeg | `ffmpeg version 8.1.2-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers` |
| Offline Guard | `True` |
| Cloud Opt-In | `False` |
| Provider Keys (presence only) | `ASSEMBLYAI_API_KEY=EMPTY, ELEVENLABS_API_KEY=EMPTY, GOOGLE_TRANSLATE_API_KEY=EMPTY, HF_TOKEN=EMPTY, SARVAM_API_KEY=SET` |

## Aggregate Results by Profile & Language

| Profile | Lang | Clips (Synth) | WER (micro) | CER (micro) | chrF++ | SDR Vocals (dB) | SI-SDR Vocals (dB) | SDR Ambient (dB) | Timing Drift (ms) | ASR RTF | Sep RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `offline` | `bn` | 1 (0) | — | — | — | — | — | — | — | — | — |
| `offline` | `en` | 3 (2) | — | — | — | see breakdown | see breakdown | see breakdown | 600.0 (n=2) | — | see breakdown |
| `offline` | `hi` | 3 (2) | — | — | — | see breakdown | see breakdown | see breakdown | 0.0 (n=2) | — | see breakdown |
| `offline` | `hi-en` | 1 (0) | — | — | — | — | — | — | — | — | — |
| `offline` | `or` | 1 (0) | — | — | — | — | — | — | — | — | — |
| `offline` | `ta` | 1 (0) | — | — | — | — | — | — | — | — | — |

## Separation Backend Breakdown

> Distinct separation backends are never pooled in the Aggregate table above; use this table for apples-to-apples per-backend metrics.

| Profile | Backend | Clips | SDR Vocals (dB) | SI-SDR Vocals (dB) | SDR Ambient (dB) | SI-SDR Ambient (dB) | Sep RTF (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| `offline` | `htdemucs-local-hf-cache:cbc8a9b1` | 2 | 0.01 (n=2) | -13.08 (n=2) | -3.37 (n=2) | -3.40 (n=2) | 0.969x (n=2) |
| `offline` | `spectral-stft` | 2 | 21.99 (n=2) | 22.13 (n=2) | 17.36 (n=2) | 17.30 (n=2) | 0.198x (n=2) |

## Per-Clip Results

| Clip | Profile | Lang | Dur (s) | ASR | WER | CER | chrF++ | Sep Backend | SDR Voc (dB) | SDR Amb (dB) | TTS/Probe | Drift (ms) | Notes / Skip Reasons |
|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|
| `sep_synth_en_01__spectral` | `offline` | `en` | 6.00 | `—` | skipped | skipped | skipped | `spectral-stft` | 22.04 | 17.47 | `timing-clamp-probe(1.65x)` | 600.0 | synthetic non-speech stem probe (skipped ASR to avoid hallucination metrics); synthetic timing-clamp probe (1.65x through calculate_speed_factor [0.7, 1.5], not real TTS) |
| `sep_synth_en_01__demucs` | `offline` | `en` | 6.00 | `—` | skipped | skipped | skipped | `htdemucs-local-hf-cache:cbc8a9b1` | 0.01 | -3.41 | `timing-clamp-probe(1.65x)` | 600.0 | asr measured once on primary separator row; mt measured once on primary separator row; synthetic timing-clamp probe (1.65x through calculate_speed_factor [0.7, 1.5], not real TTS) |
| `sep_synth_hi_01__spectral` | `offline` | `hi` | 6.00 | `—` | skipped | skipped | skipped | `spectral-stft` | 21.93 | 17.25 | `timing-clamp-probe(0.65x)` | 0.0 | synthetic non-speech stem probe (skipped ASR to avoid hallucination metrics); synthetic timing-clamp probe (0.65x through calculate_speed_factor [0.7, 1.5], not real TTS) |
| `sep_synth_hi_01__demucs` | `offline` | `hi` | 6.00 | `—` | skipped | skipped | skipped | `htdemucs-local-hf-cache:cbc8a9b1` | 0.00 | -3.33 | `timing-clamp-probe(0.65x)` | 0.0 | asr measured once on primary separator row; mt measured once on primary separator row; synthetic timing-clamp probe (0.65x through calculate_speed_factor [0.7, 1.5], not real TTS) |
| `real_en_01` | `offline` | `en` | — | `—` | skipped | skipped | unavail | `—` | skipped | skipped | `—` | skipped | asr skipped: no media_path provided; indictrans2-en-indic-dist-200m local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `real_hi_01` | `offline` | `hi` | — | `—` | skipped | skipped | unavail | `—` | skipped | skipped | `—` | skipped | asr skipped: no media_path provided; indictrans2-indic-en-dist-200m local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `real_ta_01` | `offline` | `ta` | — | `—` | skipped | skipped | unavail | `—` | skipped | skipped | `—` | skipped | asr skipped: no media_path provided; indictrans2-indic-en-dist-200m local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `real_bn_01` | `offline` | `bn` | — | `—` | skipped | skipped | unavail | `—` | skipped | skipped | `—` | skipped | asr skipped: no media_path provided; indictrans2-indic-en-dist-200m local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `real_or_01` | `offline` | `or` | — | `—` | skipped | skipped | unavail | `—` | skipped | skipped | `—` | skipped | asr skipped: no media_path provided; indictrans2-indic-en-dist-200m local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `real_hien_01` | `offline` | `hi-en` | — | `—` | skipped | skipped | unavail | `—` | skipped | skipped | `—` | skipped | asr skipped: no media_path provided; indictrans2-indic-en-dist-200m local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |

## Reproducibility

```bash
vaaniflow-bench run --manifest 'C:\Users\Acer\AppData\Local\Temp\vaaniflow-bench-verify-run\manifest.json' --profiles offline --separator both --demucs-shifts 0 --whisper-model small --stages asr,mt,separation,timing --title 'VaaniFlow Local CPU Baseline (Offline)' --out-json benchmarks/reports/local-baseline-cpu.json --out-md benchmarks/reports/local-baseline-cpu.md
```

## Methodology

- WER/CER use Unicode NFC normalization preserving Indic combining marks (categories L*, M*, N*); punctuation including Devanagari danda ('।'/'॥') is mapped to whitespace.
- chrF++ follows Popovic (2017) / sacrebleu defaults: char_order=6, word_order=2, beta=2.0, char_whitespace=False, scaled to [0, 100].
- SDR uses aligned energy ratio 10*log10(||ref||^2 / ||ref - est||^2); SI-SDR follows Le Roux et al. (2019) with zero-mean scale-invariant projection; finite bounds [-100, +100] dB.
- HTDemucs benchmark inference uses shifts=0 (0 = deterministic, no random shift).
- RTF = wall-clock processing_seconds / audio_duration_seconds (lower is faster; <1.0x is faster than real time).

## Honest Limitations & Unverified Items

- Any skipped or unavailable metric reflects genuinely missing real media, gated model weights (e.g., AI4Bharat IndicConformer / IndicTrans2 / IndicParler), unsupported language pairs (faster-whisper does not support Odia 'or'), or unopted cloud API credentials.
- Do not extrapolate synthetic stem-probe SDR/timing results to real broadcast speech WER/CER.
- Synthetic vocal surrogates are harmonic sine stacks without human formants/fricatives; neural HTDemucs classifies them primarily into the 'other' (instrumental) stem rather than 'vocals'. Do NOT compare spectral-stft vs. HTDemucs SDR on synthetic sine probes — use real human speech / MUSDB18-HQ stems.
- PyTorch CUDA was NOT available during this run (CPU-only torch or no CUDA); neural RTF numbers are CPU-bound and are not representative of GPU production throughput.
