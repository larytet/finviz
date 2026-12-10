"""Unofficial re-implementation of the parts of Finviz's chart-pattern output that could be reconstructed from its public JSON.

What is recovered (see README.md for the measured agreement):
  * the 600 x 300 pixel canvas and the price range (nice_range),
  * trendline status (-2..+2) from the distance of the last close to the line,
  * a candidate-line generator on closing prices (pairs of swing points that closes do not cross),
  * a bounce counter (approximate).
What is NOT recovered: the exact line selection and the `strength` score, horizontal levels (kind 1), the combined
patterns (kinds 4-11) and the shape patterns (kinds 12-17).
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np

CANVAS_WIDTH = 600.0
CANVAS_HEIGHT = 300.0
PIXELS_PER_BAR = 3.0
WINDOW_BARS = 200
KIND_RESISTANCE = 2
KIND_SUPPORT = 3

SWING_HALF_WINDOW = 2
CROSS_TOLERANCE_PX = 15.0
TOUCH_TOLERANCE_PX = 15.0
TOUCH_MERGE_GAP_BARS = 8
MIN_PIVOT_GAP_BARS = 3
STATUS_BAND_BELOW_PX = 10.0
STATUS_BAND_ABOVE_PX = 12.0
STATUS_FAR_PX = 50.0


@dataclass
class Line:
    kind: int
    x1: float
    y1: float
    x2: float
    y2: float
    bounces: int
    status: int
    anchor_bar: int
    second_bar: int
    score: float


def nice_range(high: float, low: float, intervals: int = 10) -> tuple[float, float]:
    """Price range of the canvas: the (max high, min low) of the window rounded outwards to a 1/2/5 x 10^n step (taken from Finviz's chart JS)."""
    step = (high - low) / intervals
    base = 10.0 ** math.floor(math.log10(step))
    multiple = math.ceil(step / base)
    multiple = 10 if multiple > 5 else 5 if multiple > 2 else 2 if multiple > 1 else multiple
    unit = multiple * base
    return math.floor(low / unit) * unit, math.ceil(high / unit) * unit


def to_pixels(prices, low_range: float, high_range: float) -> np.ndarray:
    """Pixel y on the 300-high canvas; y grows downwards, so a higher price has a smaller y."""
    return (high_range - np.asarray(prices, float)) * CANVAS_HEIGHT / (high_range - low_range)


def swing_mask(values: np.ndarray, half_window: int, find_max: bool) -> np.ndarray:
    count = len(values)
    mask = np.zeros(count, bool)
    for index in range(count):
        window = values[max(0, index - half_window): min(count, index + half_window + 1)]
        mask[index] = values[index] >= window.max() if find_max else values[index] <= window.min()
    return mask


def line_status(close_pixel_last: float, line_pixel_last: float, kind: int) -> int:
    """Status from the signed distance (px) of the last close to the line: positive on the intact side (below resistance, above support)."""
    intact = (close_pixel_last - line_pixel_last) if kind == KIND_RESISTANCE else (line_pixel_last - close_pixel_last)
    if intact > STATUS_FAR_PX:
        return 2
    if intact > STATUS_BAND_ABOVE_PX:
        return 1
    if intact >= -STATUS_BAND_BELOW_PX:
        return 0
    if intact >= -STATUS_FAR_PX:
        return -1
    return -2


def count_bounces(close_pixels: np.ndarray, line_pixels: np.ndarray, start_bar: int) -> int:
    """Approximate: clusters of closes within TOUCH_TOLERANCE_PX of the line after start_bar, clusters merged when closer than TOUCH_MERGE_GAP_BARS."""
    hits = np.flatnonzero(np.abs(close_pixels - line_pixels) <= TOUCH_TOLERANCE_PX)
    hits = hits[hits >= start_bar]
    count, last = 0, -10**9
    for bar in hits:
        if bar - last > TOUCH_MERGE_GAP_BARS:
            count += 1
        last = bar
    return count


def candidate_lines(close_pixels: np.ndarray, kind: int) -> list[Line]:
    """All lines through two close-swings of the same type that closes do not cross by more than CROSS_TOLERANCE_PX."""
    count = len(close_pixels)
    bars = np.arange(count)
    resistance = kind == KIND_RESISTANCE
    mask = swing_mask(close_pixels, SWING_HALF_WINDOW, find_max=not resistance)
    pivots = np.flatnonzero(mask)
    lines = []
    for first, second in itertools.combinations(pivots, 2):
        if second - first < MIN_PIVOT_GAP_BARS:
            continue
        slope = (close_pixels[second] - close_pixels[first]) / (second - first)
        line = close_pixels[first] + slope * (bars - first)
        beyond = (line[first:] - close_pixels[first:]) if resistance else (close_pixels[first:] - line[first:])
        if beyond.max() > CROSS_TOLERANCE_PX:
            continue
        touches = int(np.sum(mask[first:] & (np.abs(close_pixels[first:] - line[first:]) <= 6)))
        length = count - 1 - first
        end_x = (count - 1) * PIXELS_PER_BAR + PIXELS_PER_BAR
        lines.append(Line(kind, first * PIXELS_PER_BAR, float(close_pixels[first]), end_x, float(line[-1] + slope * 1), 0, 0, int(first), int(second), float(touches * length)))
    return lines


def detect(close, high, low) -> list[Line]:
    """Best resistance and best support line (highest touches x length) with status and bounce count, for one window of daily bars."""
    close = np.asarray(close, float)
    low_range, high_range = nice_range(float(np.max(high)), float(np.min(low)))
    close_pixels = to_pixels(close, low_range, high_range)
    bars = np.arange(len(close))
    result = []
    for kind in (KIND_RESISTANCE, KIND_SUPPORT):
        candidates = candidate_lines(close_pixels, kind)
        if not candidates:
            continue
        best = max(candidates, key=lambda line: line.score)
        slope = (best.y2 - best.y1) / (best.x2 - best.x1) * PIXELS_PER_BAR
        line_pixels = best.y1 + slope * (bars - best.anchor_bar)
        best.bounces = count_bounces(close_pixels, line_pixels, best.anchor_bar)
        best.status = line_status(close_pixels[-1], line_pixels[-1], kind)
        result.append(best)
    return result
