# Benchmark Comparison: `78d4ddd86908` vs `0fc9dd74081b`

> **Note:** `wer` / `cer` values below are per-clip macro means (see each report's Aggregate table for corpus micro-averaged WER/CER).

| Language | Metric | Baseline | Candidate | Delta | Status | Direction |
|---|---|---:|---:|---:|---|---|
| `bn` | `wer` | 1.0947 | 0.8551 | -0.2396 ratio | `compared` | lower is better |
| `bn` | `cer` | 0.5778 | 0.2995 | -0.2783 ratio | `compared` | lower is better |
| `bn` | `asr_rtf` | 1.0326 | 0.1818 | -0.8508 x | `compared` | lower is better |
| `bn` | `end_to_end_rtf` | 1.0331 | 0.1824 | -0.8507 x | `compared` | lower is better |
| `en` | `wer` | 0.0604 | 0.0538 | -0.0066 ratio | `compared` | lower is better |
| `en` | `cer` | 0.0326 | 0.0265 | -0.0061 ratio | `compared` | lower is better |
| `en` | `asr_rtf` | 0.1486 | 0.1005 | -0.0481 x | `compared` | lower is better |
| `en` | `end_to_end_rtf` | 0.1498 | 0.1020 | -0.0478 x | `compared` | lower is better |
| `hi` | `wer` | 0.3465 | 0.2873 | -0.0592 ratio | `compared` | lower is better |
| `hi` | `cer` | 0.1252 | 0.0905 | -0.0347 ratio | `compared` | lower is better |
| `hi` | `asr_rtf` | 0.3249 | 0.1519 | -0.1730 x | `compared` | lower is better |
| `hi` | `end_to_end_rtf` | 0.3257 | 0.1528 | -0.1729 x | `compared` | lower is better |
| `or` | `end_to_end_rtf` | 0.0000 | 0.0001 | +0.0001 x | `compared` | lower is better |
| `ta` | `wer` | 0.5055 | 0.6324 | +0.1269 ratio | `compared` | lower is better |
| `ta` | `cer` | 0.1295 | 0.1861 | +0.0566 ratio | `compared` | lower is better |
| `ta` | `asr_rtf` | 0.5579 | 0.2265 | -0.3314 x | `compared` | lower is better |
| `ta` | `end_to_end_rtf` | 0.5589 | 0.2276 | -0.3313 x | `compared` | lower is better |
