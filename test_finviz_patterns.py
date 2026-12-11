"""Tests on synthetic data only."""
import numpy as np

import finviz_patterns as fp


def test_nice_range_rounds_outwards_to_the_grid_unit():
    low, high = fp.nice_range(26.196, 25.013)
    unit = fp.nice_unit(26.196, 25.013)
    assert low <= 25.013 and high >= 26.196
    assert abs(low / unit - round(low / unit)) < 1e-9 and abs(high / unit - round(high / unit)) < 1e-9


def test_pixels_invert_price():
    pixels = fp.to_pixels([10.0, 15.0, 20.0], 10.0, 20.0)
    assert list(pixels) == [300.0, 150.0, 0.0]


def test_x_mapping_spans_the_canvas():
    assert fp.X[0] == 0 and fp.X[-1] == 600 and np.floor(fp.X[1]) == 3


def test_status_bands():
    assert fp.status_from_distance(80) == 2
    assert fp.status_from_distance(30) == 1
    assert fp.status_from_distance(2) == 0
    assert fp.status_from_distance(-10.5) == 0 and fp.status_from_distance(-11) == -1
    assert fp.status_from_distance(-30) == -1
    assert fp.status_from_distance(-80) == -2


def test_extremity_counts_bars_on_both_sides():
    series = np.array([5.0, 4.0, 1.0, 3.0, 2.0, 0.5])
    assert fp.extremity(series, 2, top=True) == (2, 2)


def _synthetic_window(seed=0):
    rng = np.random.default_rng(seed)
    bars = np.arange(200)
    close = 100 + 8 * np.sin(bars / 9.0) + 0.05 * bars + rng.normal(0, 0.3, 200)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + 0.4
    low = np.minimum(open_, close) - 0.4
    return open_, high, low, close


def test_detect_returns_finviz_shaped_records():
    records = fp.detect(*_synthetic_window())
    assert records
    for r in records:
        assert set(r) == {"kind", "strength", "status", "bounces", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"}
        assert 1 <= r["kind"] <= 15 and -2 <= r["status"] <= 2
    lines = [r for r in records if r["kind"] in (2, 3)]
    assert all(r["x2"] == 600 and r["strength"] >= fp.MIN_LINE_STRENGTH and r["bounces"] >= 1 for r in lines)


def test_two_line_pattern_uses_the_shown_lines():
    records = fp.detect(*_synthetic_window(1))
    lines = {r["kind"]: r for r in records if r["kind"] in (2, 3)}
    for r in records:
        if 4 <= r["kind"] <= 11:
            res, sup = lines[2], lines[3]
            assert (r["x1"], r["y1"], r["x3"], r["y3"]) == (res["x1"], res["y1"], sup["x1"], sup["y1"])
            assert abs(r["strength"] - (res["strength"] * sup["strength"]) ** 0.5) < 1e-9
            assert r["status"] == min(res["status"], sup["status"])
