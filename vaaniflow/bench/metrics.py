"""
Zero-dependency, Unicode-safe Indic + English benchmark metrics.

Implements:
- Unicode NFC Indic-safe text normalization (preserves combining marks M*, unlike \\w regex)
- WER & CER with edit-count breakdown for corpus micro-averaging
- chrF++ (Popovic 2017, sacrebleu-compatible 0-100 scale, char_order=6, word_order=2, beta=2.0)
- SDR & SI-SDR in dB (energy-ratio and Le Roux et al. 2019 scale-invariant formulations)
- Timing drift (ms, %, and per-segment summary)
- Real-Time Factor (RTF)
"""

from __future__ import annotations

import math
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

_EPS = 1e-12
_MAX_FINITE_DB = 100.0


@dataclass(frozen=True)
class EditDistanceDetail:
    """Detailed Levenshtein error breakdown for corpus micro-averaging."""

    rate: float
    edits: int
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int


@dataclass(frozen=True)
class SegmentTimingSummary:
    """Summary of segment-level alignment drift."""

    count: int
    mean_abs_drift_ms: float
    max_abs_drift_ms: float
    p95_abs_drift_ms: float
    total_drift_ms: float
    total_drift_pct: float


def normalize_text(text: str, *, lowercase: bool = True, strip_punctuation: bool = True) -> str:
    """
    Normalize English, Indic (Devanagari/Tamil/Bengali/Odia), and Hinglish text.

    Uses Unicode NFC normalization and category filtering (L*, M*, N*) so that
    Indic combining marks (matras, nukta, halant, vowel signs) are NEVER stripped.
    """
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text)
    if lowercase:
        norm = norm.lower()

    out_chars: list[str] = []
    for ch in norm:
        if ch in ("\u200b", "\ufeff"):
            continue
        if ch in ("\u200c", "\u200d"):
            # Preserve ZWNJ/ZWJ as semantic joiners inside Indic words when not stripping
            out_chars.append(ch)
            continue
        cat = unicodedata.category(ch)
        if ch.isspace():
            out_chars.append(" ")
        elif strip_punctuation and (cat.startswith("P") or cat.startswith("S")):
            # Replace punctuation (including Devanagari danda '।'/'॥') with space
            out_chars.append(" ")
        else:
            out_chars.append(ch)

    return " ".join("".join(out_chars).split())


def tokenize_words_indic(text: str, *, lowercase: bool = False) -> list[str]:
    """Split text into words while preserving Indic combining marks (category M*)."""
    norm = normalize_text(text, lowercase=lowercase, strip_punctuation=True)
    if not norm:
        return []
    return norm.split()


def _levenshtein_counts(ref: Sequence[str], hyp: Sequence[str]) -> tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) between ref and hyp sequences."""
    n = len(ref)
    m = len(hyp)
    if n == 0:
        return (0, 0, m)
    if m == 0:
        return (0, n, 0)

    # DP storing (cost, subs, dels, ins) using two rolling rows for O(m) memory
    prev: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr: list[tuple[int, int, int, int]] = [(i, 0, i, 0)]
        ri = ref[i - 1]
        for j in range(1, m + 1):
            hj = hyp[j - 1]
            # Diagonal (match or substitution)
            p_cost, p_s, p_d, p_i = prev[j - 1]
            if ri == hj:
                best = (p_cost, p_s, p_d, p_i)
            else:
                best = (p_cost + 1, p_s + 1, p_d, p_i)

            # Up (deletion)
            u_cost, u_s, u_d, u_i = prev[j]
            cand_del = (u_cost + 1, u_s, u_d + 1, u_i)
            if cand_del[0] < best[0]:
                best = cand_del

            # Left (insertion)
            l_cost, l_s, l_d, l_i = curr[j - 1]
            cand_ins = (l_cost + 1, l_s, l_d, l_i + 1)
            if cand_ins[0] < best[0]:
                best = cand_ins

            curr.append(best)
        prev = curr

    _cost, subs, dels, ins = prev[m]
    return (subs, dels, ins)


def compute_wer_detail(reference: str, hypothesis: str, *, normalize: bool = True) -> EditDistanceDetail:
    """Compute word-level edit distance breakdown and WER ratio."""
    ref_norm = normalize_text(reference) if normalize else " ".join(reference.split())
    hyp_norm = normalize_text(hypothesis) if normalize else " ".join(hypothesis.split())
    ref_tokens = ref_norm.split() if ref_norm else []
    hyp_tokens = hyp_norm.split() if hyp_norm else []

    subs, dels, ins = _levenshtein_counts(ref_tokens, hyp_tokens)
    edits = subs + dels + ins
    if not ref_tokens:
        rate = 0.0 if not hyp_tokens else 1.0
    else:
        rate = edits / len(ref_tokens)
    return EditDistanceDetail(
        rate=rate,
        edits=edits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        ref_len=len(ref_tokens),
    )


def compute_wer(reference: str, hypothesis: str, *, normalize: bool = True) -> float:
    """Compute Word Error Rate (WER) as a non-negative ratio (0.0 = exact match)."""
    return compute_wer_detail(reference, hypothesis, normalize=normalize).rate


def compute_cer_detail(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    strip_whitespace: bool = False,
) -> EditDistanceDetail:
    """Compute character-level edit distance breakdown and CER ratio (Unicode NFC safe)."""
    ref_norm = normalize_text(reference) if normalize else unicodedata.normalize("NFC", reference)
    hyp_norm = normalize_text(hypothesis) if normalize else unicodedata.normalize("NFC", hypothesis)
    if strip_whitespace:
        ref_norm = "".join(ref_norm.split())
        hyp_norm = "".join(hyp_norm.split())

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    subs, dels, ins = _levenshtein_counts(ref_chars, hyp_chars)
    edits = subs + dels + ins
    if not ref_chars:
        rate = 0.0 if not hyp_chars else 1.0
    else:
        rate = edits / len(ref_chars)
    return EditDistanceDetail(
        rate=rate,
        edits=edits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        ref_len=len(ref_chars),
    )


def compute_cer(
    reference: str,
    hypothesis: str,
    *,
    normalize: bool = True,
    strip_whitespace: bool = False,
) -> float:
    """Compute Character Error Rate (CER) as a non-negative ratio (0.0 = exact match)."""
    return compute_cer_detail(
        reference,
        hypothesis,
        normalize=normalize,
        strip_whitespace=strip_whitespace,
    ).rate


def _extract_ngrams(items: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if n <= 0 or len(items) < n:
        return Counter()
    return Counter(tuple(items[i : i + n]) for i in range(len(items) - n + 1))


def compute_chrf_pp(
    reference: str,
    hypothesis: str,
    *,
    char_order: int = 6,
    word_order: int = 2,
    beta: float = 2.0,
    lowercase: bool = False,
    char_whitespace: bool = False,
) -> float:
    """
    Compute chrF++ score on the standard [0.0, 100.0] scale (Popovic, 2017).

    Matches sacrebleu defaults: char_order=6, word_order=2, beta=2.0, char_whitespace=False.
    Preserves Indic combining marks via Unicode NFC normalization and category filtering.
    """
    ref_nfc = unicodedata.normalize("NFC", reference.strip())
    hyp_nfc = unicodedata.normalize("NFC", hypothesis.strip())
    if lowercase:
        ref_nfc = ref_nfc.lower()
        hyp_nfc = hyp_nfc.lower()

    if not ref_nfc and not hyp_nfc:
        return 100.0
    if not ref_nfc or not hyp_nfc:
        return 0.0

    ref_chars = list(ref_nfc if char_whitespace else "".join(ref_nfc.split()))
    hyp_chars = list(hyp_nfc if char_whitespace else "".join(hyp_nfc.split()))
    ref_words = tokenize_words_indic(ref_nfc, lowercase=lowercase)
    hyp_words = tokenize_words_indic(hyp_nfc, lowercase=lowercase)

    avg_p = 0.0
    avg_r = 0.0
    active_orders = 0

    for n in range(1, char_order + 1):
        ref_ng = _extract_ngrams(ref_chars, n)
        hyp_ng = _extract_ngrams(hyp_chars, n)
        if not ref_ng and not hyp_ng:
            continue
        ref_total = sum(ref_ng.values())
        hyp_total = sum(hyp_ng.values())
        matches = sum((ref_ng & hyp_ng).values())
        p = matches / hyp_total if hyp_total > 0 else 0.0
        r = matches / ref_total if ref_total > 0 else 0.0
        avg_p += p
        avg_r += r
        active_orders += 1

    for n in range(1, word_order + 1):
        ref_ng = _extract_ngrams(ref_words, n)
        hyp_ng = _extract_ngrams(hyp_words, n)
        if not ref_ng and not hyp_ng:
            continue
        ref_total = sum(ref_ng.values())
        hyp_total = sum(hyp_ng.values())
        matches = sum((ref_ng & hyp_ng).values())
        p = matches / hyp_total if hyp_total > 0 else 0.0
        r = matches / ref_total if ref_total > 0 else 0.0
        avg_p += p
        avg_r += r
        active_orders += 1

    if active_orders == 0:
        return 0.0

    avg_p /= active_orders
    avg_r /= active_orders
    if avg_p <= 0.0 and avg_r <= 0.0:
        return 0.0

    beta_sq = beta * beta
    denom = beta_sq * avg_p + avg_r
    if denom <= 0.0:
        return 0.0
    return 100.0 * (1.0 + beta_sq) * (avg_p * avg_r) / denom


def _align_signals(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert audio arrays to float64, collapse multi-channel cleanly to mono if needed, and trim to min length."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)

    if ref.ndim == 2:
        # Handle both (channels, samples) and (samples, channels)
        if ref.shape[0] <= 8 and ref.shape[0] < ref.shape[1]:
            ref = ref.mean(axis=0)
        else:
            ref = ref.mean(axis=1)
    if est.ndim == 2:
        if est.shape[0] <= 8 and est.shape[0] < est.shape[1]:
            est = est.mean(axis=0)
        else:
            est = est.mean(axis=1)

    ref = ref.reshape(-1)
    est = est.reshape(-1)
    min_len = min(ref.shape[0], est.shape[0])
    return ref[:min_len], est[:min_len]


def compute_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    """
    Compute aligned Signal-to-Distortion Ratio (SDR) in dB.

    Returns None when reference is silent or empty. Caps exact-zero distortion at
    +100.0 dB to guarantee strictly finite JSON-serializable output.
    """
    ref, est = _align_signals(reference, estimate)
    if ref.size == 0:
        return None
    ref_energy = float(np.dot(ref, ref))
    if ref_energy <= _EPS:
        return None
    noise = ref - est
    noise_energy = float(np.dot(noise, noise))
    if noise_energy <= _EPS:
        return _MAX_FINITE_DB
    sdr = 10.0 * math.log10(ref_energy / noise_energy)
    return max(-_MAX_FINITE_DB, min(_MAX_FINITE_DB, sdr))


def compute_si_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    """
    Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB (Le Roux et al., 2019).

    Returns None when reference or estimate has near-zero energy. Caps exact-zero
    distortion at +100.0 dB to guarantee finite JSON output.
    """
    ref, est = _align_signals(reference, estimate)
    if ref.size == 0:
        return None
    # Zero-mean per Le Roux et al. (2019)
    ref = ref - float(np.mean(ref))
    est = est - float(np.mean(est))
    ref_energy = float(np.dot(ref, ref))
    est_energy = float(np.dot(est, est))
    if ref_energy <= _EPS or est_energy <= _EPS:
        return None

    alpha = float(np.dot(est, ref)) / ref_energy
    s_target = alpha * ref
    e_noise = est - s_target
    target_energy = float(np.dot(s_target, s_target))
    noise_energy = float(np.dot(e_noise, e_noise))
    if target_energy <= _EPS:
        return -_MAX_FINITE_DB
    if noise_energy <= _EPS:
        return _MAX_FINITE_DB
    si_sdr = 10.0 * math.log10(target_energy / noise_energy)
    return max(-_MAX_FINITE_DB, min(_MAX_FINITE_DB, si_sdr))


def compute_timing_drift(expected_duration_ms: float, actual_duration_ms: float) -> tuple[float | None, float | None]:
    """Return (signed_drift_ms, pct_drift) relative to expected duration."""
    if expected_duration_ms <= 0.0:
        return (None, None)
    drift_ms = float(actual_duration_ms) - float(expected_duration_ms)
    drift_pct = (drift_ms / float(expected_duration_ms)) * 100.0
    return (drift_ms, drift_pct)


def compute_segment_timing_summary(
    expected_durations_ms: Sequence[float],
    actual_durations_ms: Sequence[float],
) -> SegmentTimingSummary | None:
    """Compute aggregate timing drift statistics across aligned segments."""
    if not expected_durations_ms or len(expected_durations_ms) != len(actual_durations_ms):
        return None
    valid_pairs = [
        (float(e), float(a)) for e, a in zip(expected_durations_ms, actual_durations_ms, strict=True) if e > 0.0
    ]
    if not valid_pairs:
        return None

    abs_drifts = np.array([abs(a - e) for e, a in valid_pairs], dtype=np.float64)
    total_exp = sum(e for e, _ in valid_pairs)
    total_act = sum(a for _, a in valid_pairs)
    total_drift = total_act - total_exp
    total_pct = (total_drift / total_exp) * 100.0 if total_exp > 0 else 0.0

    return SegmentTimingSummary(
        count=len(valid_pairs),
        mean_abs_drift_ms=float(np.mean(abs_drifts)),
        max_abs_drift_ms=float(np.max(abs_drifts)),
        p95_abs_drift_ms=float(np.percentile(abs_drifts, 95)),
        total_drift_ms=float(total_drift),
        total_drift_pct=float(total_pct),
    )


def compute_rtf(processing_seconds: float, audio_duration_seconds: float) -> float | None:
    """Compute Real-Time Factor (processing_time / audio_duration). Lower is faster."""
    if audio_duration_seconds <= 0.0 or processing_seconds < 0.0:
        return None
    return float(processing_seconds) / float(audio_duration_seconds)
