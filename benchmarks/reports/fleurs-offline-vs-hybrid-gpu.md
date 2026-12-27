# VaaniFlow Real Speech Benchmark: Offline vs. Hybrid (FLEURS, RTX 4050)

## Run Provenance

| Field | Value |
|---|---|
| Run ID | `b0d1ee5e075b` |
| Schema Version | `1.0.0` |
| Timestamp (UTC) | `2026-12-25T17:22:29.405066+00:00` |
| Git Commit | `a94b325 (dirty)` |
| Dataset | `fleurs-indic-5lang-dev-subset` |
| Platform | `Windows-10-10.0.26300-SP0` |
| Python | `3.11.0` |
| CPU / GPU | `20 cores` / `NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB VRAM)` |
| PyTorch | `2.14.1+cu126` (CUDA=True) |
| FFmpeg | `ffmpeg version 8.1.2-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers` |
| Offline Guard | `False` |
| Cloud Opt-In | `True` |
| Provider Keys (presence only) | `ASSEMBLYAI_API_KEY=EMPTY, ELEVENLABS_API_KEY=EMPTY, GOOGLE_TRANSLATE_API_KEY=EMPTY, HF_TOKEN=EMPTY, SARVAM_API_KEY=SET` |

## Aggregate Results by Profile & Language

| Profile | Lang | Clips (Synth) | WER (micro) | CER (micro) | chrF++ | SDR Vocals (dB) | SI-SDR Vocals (dB) | SDR Ambient (dB) | Timing Drift (ms) | ASR RTF | Sep RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hybrid` | `bn` | 5 (0) | 1.0337 | 0.5850 | 62.69 (n=5) | — | — | — | — | 0.790x (n=5) | — |
| `hybrid` | `en` | 5 (0) | 0.1609 | 0.0523 | 56.48 (n=5) | — | — | — | — | 0.177x (n=5) | — |
| `hybrid` | `hi` | 5 (0) | 0.4508 | 0.1561 | 56.72 (n=5) | — | — | — | — | 0.393x (n=5) | — |
| `hybrid` | `or` | 5 (0) | — | — | 51.86 (n=5) | — | — | — | — | — | — |
| `hybrid` | `ta` | 5 (0) | 0.6452 | 0.2425 | 53.16 (n=5) | — | — | — | — | 1.276x (n=5) | — |
| `offline` | `bn` | 5 (0) | 1.0449 | 0.5564 | — | — | — | — | — | 0.608x (n=5) | — |
| `offline` | `en` | 5 (0) | 0.1609 | 0.0523 | — | — | — | — | — | 0.590x (n=5) | — |
| `offline` | `hi` | 5 (0) | 0.4508 | 0.1561 | — | — | — | — | — | 0.632x (n=5) | — |
| `offline` | `or` | 5 (0) | — | — | — | — | — | — | — | — | — |
| `offline` | `ta` | 5 (0) | 0.5000 | 0.1346 | — | — | — | — | — | 0.660x (n=5) | — |

## Profile Comparison (Measured Deltas)

| Language | Metric | Baseline | Candidate | Delta | Direction |
|---|---|---:|---:|---:|---|
| `bn` | `wer` | 1.0485 (offline) | 1.0360 (hybrid) | -0.0125 ratio | lower is better |
| `bn` | `cer` | 0.5523 (offline) | 0.5925 (hybrid) | +0.0402 ratio | lower is better |
| `bn` | `asr_rtf` | 0.6077 (offline) | 0.7898 (hybrid) | +0.1821 x | lower is better |
| `bn` | `end_to_end_rtf` | 0.6086 (offline) | 0.9044 (hybrid) | +0.2958 x | lower is better |
| `en` | `wer` | 0.1894 (offline) | 0.1894 (hybrid) | +0.0000 ratio | lower is better |
| `en` | `cer` | 0.0817 (offline) | 0.0817 (hybrid) | +0.0000 ratio | lower is better |
| `en` | `asr_rtf` | 0.5896 (offline) | 0.1774 (hybrid) | -0.4122 x | lower is better |
| `en` | `end_to_end_rtf` | 1.6794 (offline) | 0.4119 (hybrid) | -1.2675 x | lower is better |
| `hi` | `wer` | 0.4702 (offline) | 0.4702 (hybrid) | +0.0000 ratio | lower is better |
| `hi` | `cer` | 0.1550 (offline) | 0.1550 (hybrid) | +0.0000 ratio | lower is better |
| `hi` | `asr_rtf` | 0.6323 (offline) | 0.3932 (hybrid) | -0.2391 x | lower is better |
| `hi` | `end_to_end_rtf` | 0.6332 (offline) | 0.5113 (hybrid) | -0.1219 x | lower is better |
| `or` | `end_to_end_rtf` | 0.0002 (offline) | 0.1389 (hybrid) | +0.1387 x | lower is better |
| `ta` | `wer` | 0.4907 (offline) | 0.5914 (hybrid) | +0.1007 ratio | lower is better |
| `ta` | `cer` | 0.1194 (offline) | 0.1981 (hybrid) | +0.0787 ratio | lower is better |
| `ta` | `asr_rtf` | 0.6600 (offline) | 1.2765 (hybrid) | +0.6165 x | lower is better |
| `ta` | `end_to_end_rtf` | 0.6612 (offline) | 1.4203 (hybrid) | +0.7591 x | lower is better |

## Per-Clip Results

| Clip | Profile | Lang | Dur (s) | ASR | WER | CER | chrF++ | Sep Backend | SDR Voc (dB) | SDR Amb (dB) | TTS/Probe | Drift (ms) | Notes / Skip Reasons |
|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|
| `fleurs_en_1548` | `offline` | `en` | 6.54 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-en-indic-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_en_1620` | `offline` | `en` | 16.38 | `whisper:medium/cuda/float16` | 0.152 | 0.029 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-en-indic-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_en_1510` | `offline` | `en` | 7.92 | `whisper:medium/cuda/float16` | 0.095 | 0.009 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-en-indic-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_en_1578` | `offline` | `en` | 4.14 | `whisper:medium/cuda/float16` | 0.700 | 0.370 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-en-indic-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_en_1652` | `offline` | `en` | 4.92 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-en-indic-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_hi_1602` | `offline` | `hi` | 12.24 | `whisper:medium/cuda/float16` | 0.467 | 0.118 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_hi_1601` | `offline` | `hi` | 10.26 | `whisper:medium/cuda/float16` | 0.407 | 0.167 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_hi_1607` | `offline` | `hi` | 6.42 | `whisper:medium/cuda/float16` | 0.545 | 0.140 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_hi_1514` | `offline` | `hi` | 13.62 | `whisper:medium/cuda/float16` | 0.323 | 0.134 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_hi_1591` | `offline` | `hi` | 14.22 | `whisper:medium/cuda/float16` | 0.609 | 0.216 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_ta_1644` | `offline` | `ta` | 11.10 | `whisper:medium/cuda/float16` | 0.333 | 0.059 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_ta_1635` | `offline` | `ta` | 10.68 | `whisper:medium/cuda/float16` | 0.765 | 0.253 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_ta_1561` | `offline` | `ta` | 8.04 | `whisper:medium/cuda/float16` | 0.300 | 0.091 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_ta_1531` | `offline` | `ta` | 6.18 | `whisper:medium/cuda/float16` | 0.556 | 0.097 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_ta_1621` | `offline` | `ta` | 16.20 | `whisper:medium/cuda/float16` | 0.500 | 0.098 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_bn_1592` | `offline` | `bn` | 17.52 | `whisper:medium/cuda/float16` | 0.917 | 0.591 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_bn_1654` | `offline` | `bn` | 9.48 | `whisper:medium/cuda/float16` | 1.062 | 0.527 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_bn_1601` | `offline` | `bn` | 13.80 | `whisper:medium/cuda/float16` | 1.000 | 0.654 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_bn_1510` | `offline` | `bn` | 13.62 | `whisper:medium/cuda/float16` | 1.263 | 0.438 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_bn_1659` | `offline` | `bn` | 8.04 | `whisper:medium/cuda/float16` | 1.000 | 0.552 | unavail | `—` | skipped | skipped | `—` | skipped | indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_or_1594` | `offline` | `or` | 10.08 | `whisper` | unavail | unavail | unavail | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights); indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_or_1516` | `offline` | `or` | 9.96 | `whisper` | unavail | unavail | unavail | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights); indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_or_1532` | `offline` | `or` | 14.82 | `whisper` | unavail | unavail | unavail | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights); indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_or_1621` | `offline` | `or` | 8.94 | `whisper` | unavail | unavail | unavail | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights); indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_or_1609` | `offline` | `or` | 7.86 | `whisper` | unavail | unavail | unavail | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights); indictrans2-indic-en-1b local weights not installed (gated AI4Bharat HF repo); cloud Sarvam MT requires --profiles hybrid --allow-cloud |
| `fleurs_en_1548` | `hybrid` | `en` | 6.54 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | 45.33 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1620` | `hybrid` | `en` | 16.38 | `whisper:medium/cuda/float16` | 0.152 | 0.029 | 60.82 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1510` | `hybrid` | `en` | 7.92 | `whisper:medium/cuda/float16` | 0.095 | 0.009 | 54.97 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1578` | `hybrid` | `en` | 4.14 | `whisper:medium/cuda/float16` | 0.700 | 0.370 | 36.32 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1652` | `hybrid` | `en` | 4.92 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | 84.95 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1602` | `hybrid` | `hi` | 12.24 | `whisper:medium/cuda/float16` | 0.467 | 0.118 | 64.25 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1601` | `hybrid` | `hi` | 10.26 | `whisper:medium/cuda/float16` | 0.407 | 0.167 | 50.83 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1607` | `hybrid` | `hi` | 6.42 | `whisper:medium/cuda/float16` | 0.545 | 0.140 | 28.36 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1514` | `hybrid` | `hi` | 13.62 | `whisper:medium/cuda/float16` | 0.323 | 0.134 | 70.14 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1591` | `hybrid` | `hi` | 14.22 | `whisper:medium/cuda/float16` | 0.609 | 0.216 | 70.04 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1644` | `hybrid` | `ta` | 11.10 | `whisper:medium/cuda/float16` | 0.778 | 0.307 | 38.31 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1635` | `hybrid` | `ta` | 10.68 | `whisper:medium/cuda/float16` | 0.824 | 0.398 | 60.62 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1561` | `hybrid` | `ta` | 8.04 | `whisper:medium/cuda/float16` | 0.300 | 0.091 | 40.66 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1531` | `hybrid` | `ta` | 6.18 | `whisper:medium/cuda/float16` | 0.556 | 0.097 | 63.25 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1621` | `hybrid` | `ta` | 16.20 | `whisper:medium/cuda/float16` | 0.500 | 0.098 | 62.95 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1592` | `hybrid` | `bn` | 17.52 | `whisper:medium/cuda/float16` | 0.917 | 0.591 | 42.05 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1654` | `hybrid` | `bn` | 9.48 | `whisper:medium/cuda/float16` | 1.000 | 0.659 | 66.31 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1601` | `hybrid` | `bn` | 13.80 | `whisper:medium/cuda/float16` | 1.000 | 0.654 | 51.90 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1510` | `hybrid` | `bn` | 13.62 | `whisper:medium/cuda/float16` | 1.263 | 0.438 | 68.52 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1659` | `hybrid` | `bn` | 8.04 | `whisper:medium/cuda/float16` | 1.000 | 0.621 | 84.65 | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_or_1594` | `hybrid` | `or` | 10.08 | `whisper` | unavail | unavail | 56.90 | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1516` | `hybrid` | `or` | 9.96 | `whisper` | unavail | unavail | 39.87 | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1532` | `hybrid` | `or` | 14.82 | `whisper` | unavail | unavail | 50.56 | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1621` | `hybrid` | `or` | 8.94 | `whisper` | unavail | unavail | 61.32 | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1609` | `hybrid` | `or` | 7.86 | `whisper` | unavail | unavail | 50.66 | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |

## Reproducibility

```bash
vaaniflow-bench run --manifest benchmarks/data/fleurs/manifest.json --profiles offline,hybrid --allow-cloud --whisper-model medium --stages asr,mt --title 'VaaniFlow Real Speech Benchmark: Offline vs. Hybrid (FLEURS, RTX 4050)' --out-json benchmarks/reports/fleurs-offline-vs-hybrid-gpu.json --out-md benchmarks/reports/fleurs-offline-vs-hybrid-gpu.md
```

## Methodology

- WER/CER use Unicode NFC normalization preserving Indic combining marks (categories L*, M*, N*); punctuation including Devanagari danda ('।'/'॥') is mapped to whitespace.
- Whisper ASR matches VaaniFlow production WhisperProvider decoding settings (beam_size=5, condition_on_previous_text=False, script initial_prompt, vad_filter=True with non-VAD fallback; word_timestamps disabled for text-only scoring).
- MT evaluates reference transcripts (oracle source) when reference_transcript is present, isolating translation quality from upstream ASR errors.
- chrF++ follows Popovic (2017) / sacrebleu defaults: char_order=6, word_order=2, beta=2.0, char_whitespace=False, scaled to [0, 100].
- SDR uses aligned energy ratio 10*log10(||ref||^2 / ||ref - est||^2); SI-SDR follows Le Roux et al. (2019) with zero-mean scale-invariant projection; finite bounds [-100, +100] dB.
- HTDemucs benchmark inference uses shifts=0 (0 = deterministic, no random shift).
- RTF = wall-clock processing_seconds / audio_duration_seconds (lower is faster; <1.0x is faster than real time).

## Honest Limitations & Unverified Items

- Any skipped or unavailable metric reflects genuinely missing real media, gated model weights (e.g., AI4Bharat IndicConformer / IndicTrans2 / IndicParler), unsupported language pairs (faster-whisper does not support Odia 'or'), or unopted cloud API credentials.
- Do not extrapolate synthetic stem-probe SDR/timing results to real broadcast speech WER/CER.
- Mixed offline+cloud profiles ran in one process (process-wide offline_mode_enforced=False); the offline profile still enforced local_files_only=True and zero cloud calls per stage.
