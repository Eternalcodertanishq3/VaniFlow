# VaaniFlow Real Speech Benchmark: Offline Baseline (FLEURS n=25, medium, RTX 4050)

## Run Provenance

| Field | Value |
|---|---|
| Run ID | `78d4ddd86908` |
| Schema Version | `1.0.0` |
| Timestamp (UTC) | `2026-12-27T11:56:22.562348+00:00` |
| Git Commit | `c60e0a0 (dirty)` |
| Dataset | `fleurs-indic-5lang-dev-subset` |
| Platform | `Windows-10-10.0.26300-SP0` |
| Python | `3.11.0` |
| CPU / GPU | `20 cores` / `NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB VRAM)` |
| Peak VRAM / GPU Mem | `torch alloc=0.00 GB · torch reserved=0.00 GB · nvidia-smi used=2253 MiB` |
| PyTorch | `2.14.1+cu126` (CUDA=True) |
| FFmpeg | `ffmpeg version 8.1.2-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers` |
| Offline Guard | `True` |
| Cloud Opt-In | `False` |
| Provider Keys (presence only) | `ASSEMBLYAI_API_KEY=EMPTY, ELEVENLABS_API_KEY=EMPTY, GOOGLE_TRANSLATE_API_KEY=EMPTY, HF_TOKEN=EMPTY, SARVAM_API_KEY=SET` |

## Aggregate Results by Profile & Language

| Profile | Lang | Clips (Synth) | WER (micro) | CER (micro) | chrF++ | SDR Vocals (dB) | SI-SDR Vocals (dB) | SDR Ambient (dB) | Timing Drift (ms) | ASR RTF | Sep RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `offline` | `bn` | 25 (0) | 1.0814 | 0.5843 | — | — | — | — | — | 1.033x (n=25) | — |
| `offline` | `en` | 25 (0) | 0.0491 | 0.0245 | — | — | — | — | — | 0.149x (n=25) | — |
| `offline` | `hi` | 25 (0) | 0.3426 | 0.1270 | — | — | — | — | — | 0.325x (n=25) | — |
| `offline` | `or` | 25 (0) | — | — | — | — | — | — | — | — | — |
| `offline` | `ta` | 25 (0) | 0.5067 | 0.1366 | — | — | — | — | — | 0.558x (n=25) | — |

## Dispersion & Bootstrap 95% CI (1,000 resamples, seed=42)

| Profile | Lang | Metric | n | Mean | Std | 95% Bootstrap CI | Median | p95 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `offline` | `bn` | `wer` | 25 | 1.095 | 0.157 | [1.040, 1.154] | 1.091 | 1.386 |
| `offline` | `bn` | `cer` | 25 | 0.578 | 0.117 | [0.533, 0.622] | 0.591 | 0.746 |
| `offline` | `bn` | `asr_rtf` | 25 | 1.033x | 0.792x | [0.743, 1.345]x | 0.924x | 2.437x |
| `offline` | `en` | `wer` | 25 | 0.060 | 0.143 | [0.018, 0.124] | 0.000 | 0.172 |
| `offline` | `en` | `cer` | 25 | 0.033 | 0.078 | [0.009, 0.066] | 0.000 | 0.115 |
| `offline` | `en` | `asr_rtf` | 25 | 0.149x | 0.044x | [0.133, 0.166]x | 0.148x | 0.225x |
| `offline` | `hi` | `wer` | 25 | 0.346 | 0.120 | [0.304, 0.392] | 0.323 | 0.542 |
| `offline` | `hi` | `cer` | 25 | 0.125 | 0.048 | [0.108, 0.143] | 0.118 | 0.214 |
| `offline` | `hi` | `asr_rtf` | 25 | 0.325x | 0.061x | [0.302, 0.348]x | 0.328x | 0.416x |
| `offline` | `ta` | `wer` | 25 | 0.505 | 0.231 | [0.422, 0.594] | 0.444 | 0.849 |
| `offline` | `ta` | `cer` | 25 | 0.130 | 0.108 | [0.094, 0.177] | 0.098 | 0.387 |
| `offline` | `ta` | `asr_rtf` | 25 | 0.558x | 0.579x | [0.377, 0.828]x | 0.397x | 1.673x |

## Per-Clip Results

| Clip | Profile | Lang | Dur (s) | ASR | WER | CER | chrF++ | Sep Backend | SDR Voc (dB) | SDR Amb (dB) | TTS/Probe | Drift (ms) | Notes / Skip Reasons |
|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|---|
| `fleurs_en_1548` | `offline` | `en` | 6.54 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1620` | `offline` | `en` | 16.38 | `whisper:medium/cuda/float16` | 0.152 | 0.029 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1510` | `offline` | `en` | 7.92 | `whisper:medium/cuda/float16` | 0.095 | 0.009 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1578` | `offline` | `en` | 4.14 | `whisper:medium/cuda/float16` | 0.700 | 0.370 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1652` | `offline` | `en` | 4.92 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1531` | `offline` | `en` | 4.44 | `whisper:medium/cuda/float16` | 0.133 | 0.113 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1528` | `offline` | `en` | 6.84 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1595` | `offline` | `en` | 10.02 | `whisper:medium/cuda/float16` | 0.036 | 0.020 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1559` | `offline` | `en` | 9.32 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1633` | `offline` | `en` | 9.48 | `whisper:medium/cuda/float16` | 0.053 | 0.065 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1560` | `offline` | `en` | 7.32 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1536` | `offline` | `en` | 8.16 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1598` | `offline` | `en` | 7.54 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1549` | `offline` | `en` | 10.06 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1583` | `offline` | `en` | 17.54 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1605` | `offline` | `en` | 12.58 | `whisper:medium/cuda/float16` | 0.038 | 0.033 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1593` | `offline` | `en` | 8.52 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1551` | `offline` | `en` | 7.80 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1596` | `offline` | `en` | 6.78 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1573` | `offline` | `en` | 8.16 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1629` | `offline` | `en` | 8.16 | `whisper:medium/cuda/float16` | 0.038 | 0.035 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1615` | `offline` | `en` | 6.78 | `whisper:medium/cuda/float16` | 0.176 | 0.116 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1526` | `offline` | `en` | 13.74 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1550` | `offline` | `en` | 10.68 | `whisper:medium/cuda/float16` | 0.087 | 0.026 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_en_1518` | `offline` | `en` | 11.76 | `whisper:medium/cuda/float16` | 0.000 | 0.000 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1602` | `offline` | `hi` | 12.24 | `whisper:medium/cuda/float16` | 0.467 | 0.118 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1601` | `offline` | `hi` | 10.26 | `whisper:medium/cuda/float16` | 0.407 | 0.167 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1607` | `offline` | `hi` | 6.42 | `whisper:medium/cuda/float16` | 0.545 | 0.140 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1514` | `offline` | `hi` | 13.62 | `whisper:medium/cuda/float16` | 0.323 | 0.134 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1591` | `offline` | `hi` | 14.22 | `whisper:medium/cuda/float16` | 0.609 | 0.216 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1609` | `offline` | `hi` | 9.48 | `whisper:medium/cuda/float16` | 0.250 | 0.112 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1526` | `offline` | `hi` | 14.16 | `whisper:medium/cuda/float16` | 0.379 | 0.223 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1551` | `offline` | `hi` | 9.12 | `whisper:medium/cuda/float16` | 0.174 | 0.071 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1585` | `offline` | `hi` | 9.72 | `whisper:medium/cuda/float16` | 0.280 | 0.102 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1559` | `offline` | `hi` | 9.24 | `whisper:medium/cuda/float16` | 0.320 | 0.067 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1513` | `offline` | `hi` | 6.96 | `whisper:medium/cuda/float16` | 0.143 | 0.067 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1555` | `offline` | `hi` | 9.84 | `whisper:medium/cuda/float16` | 0.312 | 0.071 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1568` | `offline` | `hi` | 15.60 | `whisper:medium/cuda/float16` | 0.361 | 0.095 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1647` | `offline` | `hi` | 10.20 | `whisper:medium/cuda/float16` | 0.450 | 0.152 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1570` | `offline` | `hi` | 7.62 | `whisper:medium/cuda/float16` | 0.235 | 0.073 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1510` | `offline` | `hi` | 12.66 | `whisper:medium/cuda/float16` | 0.419 | 0.170 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1540` | `offline` | `hi` | 8.64 | `whisper:medium/cuda/float16` | 0.292 | 0.107 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1524` | `offline` | `hi` | 15.72 | `whisper:medium/cuda/float16` | 0.242 | 0.105 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1561` | `offline` | `hi` | 5.94 | `whisper:medium/cuda/float16` | 0.467 | 0.096 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1557` | `offline` | `hi` | 13.86 | `whisper:medium/cuda/float16` | 0.385 | 0.144 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1639` | `offline` | `hi` | 18.48 | `whisper:medium/cuda/float16` | 0.333 | 0.136 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1636` | `offline` | `hi` | 5.28 | `whisper:medium/cuda/float16` | 0.267 | 0.167 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1615` | `offline` | `hi` | 14.52 | `whisper:medium/cuda/float16` | 0.526 | 0.204 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1586` | `offline` | `hi` | 14.64 | `whisper:medium/cuda/float16` | 0.161 | 0.047 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_hi_1579` | `offline` | `hi` | 11.58 | `whisper:medium/cuda/float16` | 0.314 | 0.145 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1644` | `offline` | `ta` | 11.10 | `whisper:medium/cuda/float16` | 0.333 | 0.059 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1635` | `offline` | `ta` | 10.68 | `whisper:medium/cuda/float16` | 1.059 | 0.457 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1561` | `offline` | `ta` | 8.04 | `whisper:medium/cuda/float16` | 0.300 | 0.091 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1531` | `offline` | `ta` | 6.18 | `whisper:medium/cuda/float16` | 0.556 | 0.097 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1621` | `offline` | `ta` | 16.20 | `whisper:medium/cuda/float16` | 0.500 | 0.098 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1599` | `offline` | `ta` | 8.16 | `whisper:medium/cuda/float16` | 0.667 | 0.159 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1533` | `offline` | `ta` | 10.56 | `whisper:medium/cuda/float16` | 0.429 | 0.128 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1636` | `offline` | `ta` | 10.32 | `whisper:medium/cuda/float16` | 0.444 | 0.071 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1598` | `offline` | `ta` | 7.26 | `whisper:medium/cuda/float16` | 0.182 | 0.035 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1566` | `offline` | `ta` | 15.12 | `whisper:medium/cuda/float16` | 0.200 | 0.059 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1646` | `offline` | `ta` | 9.96 | `whisper:medium/cuda/float16` | 0.500 | 0.074 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1616` | `offline` | `ta` | 14.08 | `whisper:medium/cuda/float16` | 0.773 | 0.240 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1578` | `offline` | `ta` | 4.50 | `whisper:medium/cuda/float16` | 0.857 | 0.158 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1607` | `offline` | `ta` | 3.96 | `whisper:medium/cuda/float16` | 0.625 | 0.422 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1655` | `offline` | `ta` | 11.88 | `whisper:medium/cuda/float16` | 0.333 | 0.081 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1560` | `offline` | `ta` | 9.06 | `whisper:medium/cuda/float16` | 0.200 | 0.019 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1571` | `offline` | `ta` | 7.70 | `whisper:medium/cuda/float16` | 0.273 | 0.072 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1555` | `offline` | `ta` | 8.52 | `whisper:medium/cuda/float16` | 0.667 | 0.128 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1553` | `offline` | `ta` | 11.64 | `whisper:medium/cuda/float16` | 0.417 | 0.107 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1596` | `offline` | `ta` | 9.24 | `whisper:medium/cuda/float16` | 0.750 | 0.106 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1581` | `offline` | `ta` | 10.26 | `whisper:medium/cuda/float16` | 0.818 | 0.246 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1540` | `offline` | `ta` | 9.60 | `whisper:medium/cuda/float16` | 0.400 | 0.062 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1640` | `offline` | `ta` | 10.68 | `whisper:medium/cuda/float16` | 0.389 | 0.101 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1587` | `offline` | `ta` | 5.46 | `whisper:medium/cuda/float16` | 0.300 | 0.068 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_ta_1515` | `offline` | `ta` | 8.52 | `whisper:medium/cuda/float16` | 0.667 | 0.098 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1600` | `offline` | `bn` | 18.96 | `whisper:medium/cuda/float16` | 1.000 | 0.592 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1592` | `offline` | `bn` | 17.52 | `whisper:medium/cuda/float16` | 0.917 | 0.591 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1654` | `offline` | `bn` | 9.48 | `whisper:medium/cuda/float16` | 1.562 | 0.890 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1601` | `offline` | `bn` | 13.80 | `whisper:medium/cuda/float16` | 1.000 | 0.654 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1510` | `offline` | `bn` | 13.62 | `whisper:medium/cuda/float16` | 1.263 | 0.438 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1659` | `offline` | `bn` | 8.04 | `whisper:medium/cuda/float16` | 1.000 | 0.534 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1642` | `offline` | `bn` | 9.66 | `whisper:medium/cuda/float16` | 1.182 | 0.700 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1588` | `offline` | `bn` | 8.88 | `whisper:medium/cuda/float16` | 1.154 | 0.370 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1599` | `offline` | `bn` | 9.24 | `whisper:medium/cuda/float16` | 1.000 | 0.571 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1611` | `offline` | `bn` | 11.94 | `whisper:medium/cuda/float16` | 0.941 | 0.757 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1566` | `offline` | `bn` | 12.54 | `whisper:medium/cuda/float16` | 0.889 | 0.472 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1585` | `offline` | `bn` | 14.04 | `whisper:medium/cuda/float16` | 0.955 | 0.603 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1513` | `offline` | `bn` | 7.68 | `whisper:medium/cuda/float16` | 1.167 | 0.603 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1621` | `offline` | `bn` | 11.28 | `whisper:medium/cuda/float16` | 1.000 | 0.688 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1521` | `offline` | `bn` | 7.68 | `whisper:medium/cuda/float16` | 1.111 | 0.492 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1593` | `offline` | `bn` | 10.50 | `whisper:medium/cuda/float16` | 1.176 | 0.677 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1595` | `offline` | `bn` | 13.68 | `whisper:medium/cuda/float16` | 1.100 | 0.636 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1572` | `offline` | `bn` | 6.18 | `whisper:medium/cuda/float16` | 1.091 | 0.561 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1579` | `offline` | `bn` | 16.92 | `whisper:medium/cuda/float16` | 0.963 | 0.599 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1530` | `offline` | `bn` | 8.82 | `whisper:medium/cuda/float16` | 1.133 | 0.370 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1598` | `offline` | `bn` | 10.56 | `whisper:medium/cuda/float16` | 1.125 | 0.446 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1596` | `offline` | `bn` | 8.28 | `whisper:medium/cuda/float16` | 1.417 | 0.591 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1652` | `offline` | `bn` | 6.12 | `whisper:medium/cuda/float16` | 1.000 | 0.550 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1622` | `offline` | `bn` | 8.28 | `whisper:medium/cuda/float16` | 1.000 | 0.508 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_bn_1570` | `offline` | `bn` | 7.62 | `whisper:medium/cuda/float16` | 1.222 | 0.554 | skipped | `—` | skipped | skipped | `—` | skipped | — |
| `fleurs_or_1594` | `offline` | `or` | 10.08 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1516` | `offline` | `or` | 9.96 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1532` | `offline` | `or` | 14.82 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1621` | `offline` | `or` | 8.94 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1609` | `offline` | `or` | 7.86 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1555` | `offline` | `or` | 8.16 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1571` | `offline` | `or` | 9.66 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1603` | `offline` | `or` | 10.68 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1645` | `offline` | `or` | 7.38 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1553` | `offline` | `or` | 9.60 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1641` | `offline` | `or` | 13.26 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1608` | `offline` | `or` | 16.08 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1643` | `offline` | `or` | 17.70 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1610` | `offline` | `or` | 11.40 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1533` | `offline` | `or` | 8.88 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1649` | `offline` | `or` | 15.30 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1622` | `offline` | `or` | 6.54 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1512` | `offline` | `or` | 14.52 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1611` | `offline` | `or` | 14.94 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1569` | `offline` | `or` | 8.46 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1658` | `offline` | `or` | 9.72 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1633` | `offline` | `or` | 11.28 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1607` | `offline` | `or` | 5.52 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1530` | `offline` | `or` | 8.52 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |
| `fleurs_or_1585` | `offline` | `or` | 11.76 | `whisper` | unavail | unavail | skipped | `—` | skipped | skipped | `—` | skipped | faster-whisper does not support Odia ('or'); requires indic-conformer-600m (gated HF weights) |

## Reproducibility

```bash
WHISPER_DEVICE=cuda WHISPER_COMPUTE_TYPE=float16 vaaniflow-bench run --manifest benchmarks/data/fleurs_n25/manifest.json --profiles offline --warmup-asr --whisper-model medium --stages asr --title 'VaaniFlow Real Speech Benchmark: Offline Baseline (FLEURS n=25, medium, RTX 4050)' --out-json benchmarks/reports/fleurs-n25-medium-gpu.json --out-md benchmarks/reports/fleurs-n25-medium-gpu.md
```

## Methodology

- WER/CER use Unicode NFC normalization preserving Indic combining marks (categories L*, M*, N*); punctuation including Devanagari danda ('।'/'॥') is mapped to whitespace.
- Whisper ASR matches VaaniFlow production WhisperProvider decoding settings (beam_size=5, condition_on_previous_text=False, script initial_prompt, vad_filter=True with non-VAD fallback; word_timestamps disabled for text-only scoring).
- MT evaluates reference transcripts (oracle source) when reference_transcript is present, isolating translation quality from upstream ASR errors.
- chrF++ follows Popovic (2017) / sacrebleu defaults: char_order=6, word_order=2, beta=2.0, char_whitespace=False, scaled to [0, 100].
- SDR uses aligned energy ratio 10*log10(||ref||^2 / ||ref - est||^2); SI-SDR follows Le Roux et al. (2019) with zero-mean scale-invariant projection; finite bounds [-100, +100] dB.
- HTDemucs benchmark inference uses shifts=0 (0 = deterministic, no random shift).
- RTF = wall-clock processing_seconds / audio_duration_seconds (lower is faster; <1.0x is faster than real time).
- Aggregate dispersion table reports sample std and deterministic percentile bootstrap 95% CI (1,000 resamples, seed=42) for slices with n >= 5.
- CUDA warmup enabled (warmup_asr=True): one untimed beam_size=1 pass ran before the first timed Whisper clip so cold-start kernel JIT does not inflate the first language's RTF.
- Local ASR reuse enabled (reuse_identical_asr=True): identical local Whisper checkpoints share cached per-clip ASR outputs across profiles to eliminate non-deterministic FP16 drift; cached ASR latency is included in each reusing profile's end_to_end_latency_s and end_to_end_rtf.
- One-time Whisper model load and optional CUDA warmup time are excluded from per-clip end_to_end_latency_s / end_to_end_rtf so cold-start overhead does not inflate the first clip.

## Honest Limitations & Unverified Items

- Any skipped or unavailable metric reflects genuinely missing real media, gated model weights (e.g., AI4Bharat IndicConformer / IndicTrans2 / IndicParler), unsupported language pairs (faster-whisper does not support Odia 'or'), or unopted cloud API credentials.
- Do not extrapolate synthetic stem-probe SDR/timing results to real broadcast speech WER/CER.
