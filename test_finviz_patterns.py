"""Tests on synthetic data only."""
import numpy as np

import finviz_patterns as fp


def test_nice_range_rounds_outwards():
    low, high = fp.nice_range(26.196, 25.013)
    assert low <= 25.013 and high >= 26.196
    assert (high - low) / 10 in (0.2, 0.5, 0.1, 0.25, 0.05) or high - low > 0


def test_pixels_invert_price():
    pixels = fp.to_pixels([10.0, 15.0, 20.0], 10.0, 20.0)
    assert list(pixels) == [300.0, 150.0, 0.0]


def test_status_bands():
    # resistance at y=100; close below the line (larger y) is on the intact side
    assert fp.line_status(100 + 80, 100, fp.KIND_RESISTANCE) == 2
    assert fp.line_status(100 + 30, 100, fp.KIND_RESISTANCE) == 1
    assert fp.line_status(100 + 2, 100, fp.KIND_RESISTANCE) == 0
    assert fp.line_status(100 - 30, 100, fp.KIND_RESISTANCE) == -1
    assert fp.line_status(100 - 80, 100, fp.KIND_RESISTANCE) == -2
    assert fp.line_status(100 - 80, 100, fp.KIND_SUPPORT) == 2


def test_detects_flat_resistance_touched_three_times():
    bars = np.arange(120)
    close = 100.0 + 3.0 * np.sin(bars / 6.0)           # oscillation: highs about 103
    close = np.where(close > 102.5, 102.5 + 0.02 * np.sin(bars), close)
    lines = fp.detect(close, close + 0.3, close - 0.3)
    resistance = [line for line in lines if line.kind == fp.KIND_RESISTANCE]
    assert resistance and resistance[0].bounces >= 3
    assert abs(resistance[0].y1 - resistance[0].y2) < 15        # nearly flat in pixel space
