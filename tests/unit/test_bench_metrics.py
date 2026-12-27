"""Unit tests for Indic-safe benchmark metrics in vaaniflow.bench.metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vaaniflow.bench.metrics import (
    compute_cer,
    compute_cer_detail,
    compute_chrf_pp,
    compute_rtf,
    compute_sdr_db,
    compute_segment_timing_summary,
    compute_si_sdr_db,
    compute_timing_drift,
    compute_wer,
    compute_wer_detail,
    normalize_text,
    tokenize_words_indic,
)


class TestNormalizeTextIndic:
    def test_preserves_devanagari_matras_and_strips_danda(self) -> None:
        text = "नमस्ते। यह हिंदी भाषा है॥"
        norm = normalize_text(text)
        assert norm == "नमस्ते यह हिंदी भाषा है"
        # Matras must remain intact (not split or dropped by ASCII \w regex)
        assert "ि" in norm
        assert "ी" in norm
        assert "ा" in norm

    def test_preserves_tamil_bengali_odia_marks(self) -> None:
        ta = "இன்று நாம் தமிழ் ஒலி மொழிமாற்றத்தின் தரத்தைச் சோதிக்கிறோம்."
        bn = "আজ আমরা বাংলা অডিও ডাবিংয়ের মান পরীক্ষা করছি।"
        od = "ଆଜି ଆମେ ଓଡ଼ିଆ ଅଡିଓ ଡବିଂର ଗୁଣବତ୍ତା ପରୀକ୍ଷା କରୁଛୁ।"
        assert normalize_text(ta) == "இன்று நாம் தமிழ் ஒலி மொழிமாற்றத்தின் தரத்தைச் சோதிக்கிறோம்"
        assert normalize_text(bn) == "আজ আমরা বাংলা অডিও ডাবিংয়ের মান পরীক্ষা করছি"
        assert normalize_text(od) == "ଆଜି ଆମେ ଓଡ଼ିଆ ଅଡିଓ ଡବିଂର ଗୁଣବତ୍ତା ପରୀକ୍ଷା କରୁଛୁ"

    def test_nfc_normalization_unifies_decomposed_indic(self) -> None:
        # 'ड़' decomposed vs precomposed
        decomposed = "ड\u093c"
        precomposed = "\u095c"
        assert normalize_text(decomposed) == normalize_text(precomposed)

    def test_hinglish_mixed_script_and_bom(self) -> None:
        raw = "\ufeffYeh Workflow\u200b kaafi अच्छा hai!"
        assert normalize_text(raw) == "yeh workflow kaafi अच्छा hai"

    def test_preserves_zwj_zwnj(self) -> None:
        s = "ক\u200dয"
        assert "\u200d" in normalize_text(s)

    def test_empty_string(self) -> None:
        assert normalize_text("") == ""
        assert tokenize_words_indic("") == []


class TestWerAndCer:
    def test_exact_match_zero_error(self) -> None:
        assert compute_wer("Hello, world!", "hello world") == 0.0
        assert compute_cer("नमस्ते। दुनिया", "नमस्ते दुनिया") == 0.0

    def test_wer_substitution_deletion_insertion(self) -> None:
        d = compute_wer_detail("the quick brown fox", "the fast brown fox jumps")
        assert d.substitutions == 1
        assert d.deletions == 0
        assert d.insertions == 1
        assert d.edits == 2
        assert d.ref_len == 4
        assert math.isclose(d.rate, 0.5)

    def test_wer_hindi_with_danda_and_matras(self) -> None:
        d = compute_wer_detail("यह एक अच्छा परीक्षण है।", "यह एक परीक्षण है")
        assert d.deletions == 1
        assert d.edits == 1
        assert d.ref_len == 5
        assert math.isclose(d.rate, 0.2)

    def test_cer_indic_single_matra_substitution(self) -> None:
        d = compute_cer_detail("हिंदी", "हिन्दी")
        assert d.ref_len >= 4
        assert d.edits > 0
        assert compute_cer("हिंदी", "हिन्दी", strip_whitespace=True) == pytest.approx(d.rate)

    def test_empty_reference_edges(self) -> None:
        assert compute_wer("", "") == 0.0
        assert compute_wer("", "extra") == 1.0
        assert compute_cer("", "") == 0.0
        assert compute_cer("", "a") == 1.0
        assert compute_wer("hello world", "") == 1.0
        assert compute_cer("abc", "") == 1.0

    def test_raw_unnormalized_mode(self) -> None:
        assert compute_wer("Hello,", "hello", normalize=False) == 1.0
        assert compute_cer("Ab", "ab", normalize=False) == pytest.approx(0.5)


class TestChrfPlusPlus:
    def test_identical_is_100(self) -> None:
        assert compute_chrf_pp("Hello world!", "Hello world!") == pytest.approx(100.0)
        assert compute_chrf_pp("आज मौसम अच्छा है।", "आज मौसम अच्छा है।") == pytest.approx(100.0)

    def test_empty_cases(self) -> None:
        assert compute_chrf_pp("", "") == 100.0
        assert compute_chrf_pp("hello", "") == 0.0
        assert compute_chrf_pp("", "hello") == 0.0

    def test_disjoint_is_zero(self) -> None:
        assert compute_chrf_pp("abc def", "xyz uvw") == 0.0

    def test_partial_overlap_is_monotonic(self) -> None:
        ref = "Today we are measuring audio dubbing quality across Indian languages."
        close = "Today we are measuring audio dubbing quality for Indian languages."
        far = "Tomorrow cats will sleep quietly near the warm window."
        s_close = compute_chrf_pp(ref, close)
        s_far = compute_chrf_pp(ref, far)
        assert 70.0 < s_close < 100.0
        assert 0.0 <= s_far < 30.0
        assert s_close > s_far

    def test_indic_and_lowercase_and_whitespace_options(self) -> None:
        ref = "आज हम हिंदी डबिंग की गुणवत्ता माप रहे हैं।"
        hyp = "आज हम हिंदी डबिंग की गुणवत्ता जांच रहे हैं।"
        score = compute_chrf_pp(ref, hyp)
        assert 60.0 < score < 100.0
        assert compute_chrf_pp("Hello World", "hello world", lowercase=True) == pytest.approx(100.0)
        assert compute_chrf_pp("Hello World", "hello world", lowercase=False) < 100.0
        assert compute_chrf_pp("ab cd", "ab cd", char_whitespace=True) == pytest.approx(100.0)


class TestSdrAndSiSdr:
    def test_identical_signals_capped_finite(self) -> None:
        rng = np.random.default_rng(0)
        ref = rng.standard_normal(4000)
        assert compute_sdr_db(ref, ref) == 100.0
        assert compute_si_sdr_db(ref, ref) == 100.0

    def test_known_noise_ratio(self) -> None:
        rng = np.random.default_rng(7)
        ref = rng.standard_normal(16000)
        noise = rng.standard_normal(16000)
        # Normalize noise to exact 0.1x RMS of ref -> ~20 dB SDR
        noise = noise / np.linalg.norm(noise) * (np.linalg.norm(ref) * 0.1)
        est = ref + noise
        sdr = compute_sdr_db(ref, est)
        si_sdr = compute_si_sdr_db(ref, est)
        assert sdr is not None and 19.5 < sdr < 20.5
        assert si_sdr is not None and 19.5 < si_sdr < 20.5

    def test_si_sdr_is_scale_invariant(self) -> None:
        rng = np.random.default_rng(1)
        ref = rng.standard_normal(4000)
        scaled = ref * 5.0
        sdr = compute_sdr_db(ref, scaled)
        si_sdr = compute_si_sdr_db(ref, scaled)
        assert sdr is not None and sdr < 0.0
        assert si_sdr == 100.0

    def test_silent_and_empty_return_none(self) -> None:
        zeros = np.zeros(1000)
        ones = np.ones(1000)
        assert compute_sdr_db(zeros, ones) is None
        assert compute_si_sdr_db(zeros, ones) is None
        assert compute_si_sdr_db(ones, zeros) is None
        assert compute_sdr_db(np.array([]), np.array([])) is None
        assert compute_si_sdr_db(np.array([]), np.array([])) is None

    def test_stereo_shapes_and_length_mismatch(self) -> None:
        rng = np.random.default_rng(3)
        mono = rng.standard_normal(2000)
        stereo_cs = np.stack([mono, mono], axis=0)  # (2, 2000)
        stereo_sc = np.stack([mono, mono], axis=1)  # (2000, 2)
        assert compute_sdr_db(stereo_cs, mono[:1950]) == 100.0
        assert compute_si_sdr_db(stereo_sc, stereo_cs) == 100.0


class TestTimingAndRtf:
    def test_timing_drift(self) -> None:
        d_ms, d_pct = compute_timing_drift(2000.0, 2100.0)
        assert d_ms == pytest.approx(100.0)
        assert d_pct == pytest.approx(5.0)
        assert compute_timing_drift(0.0, 100.0) == (None, None)

    def test_segment_timing_summary(self) -> None:
        summary = compute_segment_timing_summary([1000.0, 2000.0, 3000.0], [1050.0, 1950.0, 3150.0])
        assert summary is not None
        assert summary.count == 3
        assert summary.max_abs_drift_ms == pytest.approx(150.0)
        assert summary.total_drift_ms == pytest.approx(150.0)
        assert summary.total_drift_pct == pytest.approx(2.5)
        assert compute_segment_timing_summary([], []) is None
        assert compute_segment_timing_summary([1000.0], [1000.0, 2000.0]) is None
        assert compute_segment_timing_summary([0.0], [100.0]) is None

    def test_rtf(self) -> None:
        assert compute_rtf(1.5, 3.0) == pytest.approx(0.5)
        assert compute_rtf(1.0, 0.0) is None
        assert compute_rtf(-0.1, 2.0) is None
