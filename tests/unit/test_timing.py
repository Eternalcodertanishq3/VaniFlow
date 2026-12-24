"""Unit tests for vaaniflow.utils.timing helpers."""

import pytest

from vaaniflow.utils.timing import (
    calculate_gap_silence_ms,
    calculate_silence_padding_ms,
    calculate_speed_factor,
    segments_overlap,
)


def test_calculate_speed_factor_nominal_and_clamped():
    assert calculate_speed_factor(1000.0, 1200.0) == pytest.approx(1.2)
    assert calculate_speed_factor(1000.0, 0.0) == 1.0
    assert calculate_speed_factor(1000.0, -50.0) == 1.0
    # Clamped to bounds
    assert calculate_speed_factor(1000.0, 5000.0, max_factor=1.5) == 1.5
    assert calculate_speed_factor(1000.0, 200.0, min_factor=0.7) == 0.7


def test_calculate_silence_padding_and_gap():
    assert calculate_silence_padding_ms(0.0, 2000.0, 1500.0) == pytest.approx(500.0)
    assert calculate_silence_padding_ms(0.0, 2000.0, 2500.0) == 0.0
    assert calculate_gap_silence_ms(1000.0, 1750.0) == pytest.approx(750.0)
    assert calculate_gap_silence_ms(2000.0, 1500.0) == 0.0


def test_segments_overlap():
    assert segments_overlap(0, 1000, 500, 1500) is True
    assert segments_overlap(0, 1000, 1000, 2000) is False
    assert segments_overlap(1500, 2500, 0, 1000) is False
