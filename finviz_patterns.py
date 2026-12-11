"""Unofficial re-implementation of Finviz's daily chart patterns (trendlines, levels, two-line patterns, double/multiple tops and bottoms),
reconstructed from the public JSON of the quote endpoint. Rules and their measured agreement are documented in NOTES.md (sessions 1-7).

detect(open, high, low, close) takes the last 200 daily bars and returns pattern records shaped like Finviz's:
    {"kind", "strength", "status", "bounces", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"}
on the 600 x 300 virtual canvas.

Exact (100% or within rounding on 1322 windows): canvas mapping, price range, x1, kinds 4-11 composition (kind, strength, status).
Near exact: status (96% on Finviz's own lines; the rest needs a live price that is not served), channel slope averaging (+-1 px),
kind 1 / flat-line levels on half-gridlines, kinds 12-15 labels (93-94% end to end).
Approximate (in-sample, all collections): which line is shown (56.5% match Finviz's strongest line), bounces given a matching line
(80-85%), strength (R^2 about 0.66 on log strength, 62% within a factor of 2), kind 1 level choice (47%), kinds 4-11 bounces (85-87%).
Rough: kind 1 strength (about 2000, within x2 for 52%). Not reproduced: the second line of a kind, kinds 16-17.
"""
import math

import numpy as np

CANVAS_WIDTH = 600.0
CANVAS_HEIGHT = 300.0
WINDOW_BARS = 200
X = np.arange(WINDOW_BARS) * CANVAS_WIDTH / (WINDOW_BARS - 1)  # bar 0 at x=0, bar 199 at x=600

KIND_LEVEL, KIND_RESISTANCE, KIND_SUPPORT = 1, 2, 3

# Line selection (exp. 104): candidate pairs (anchor i, second point j) and the linear pair score weights.
ANCHOR_MIN_ORDER = 7       # exp 215: anchor must be the body extreme for >= 7 bars on both sides (was 10)
SECOND_RECENT_BARS = 80    # exp 227: second point j within the last 80 bars
SECOND_MIN_ORDER = 3       # ... and a body extreme for >= 3 bars on both sides (or up to the last bar)
CROSS_TOL_PX = 10.0        # exp 220: a body crosses the line when it is more than 10 px beyond it (pivots within 10 px still touch)
TOUCH_TOL_PX = 8.0
TOUCH_GAP_BARS = 8
PAIR_WEIGHTS = (-2.773, -0.763, 0.415, 1.168, 0.445, 0.741, 1.563, -3.899, 3.166, 0.949)  # exp 227: top-1 search on sets 1-4 (last: log strength)
J_STAGE_DELTA = (-0.496, -0.156, 0.03, -0.18)  # exp 241: second-point re-choice for the chosen anchor
CHANNEL_SLOPE_DIFF = 0.1   # px/px: below this the resistance/support pair is a channel and both get the average slope
BOUNCE_TOL_PX = 7.0        # exp. 208: a bounce is a body pivot (order >= 3 relative to the line) within 7 px on the intact side
BOUNCE_BEYOND_PX = 10.0    # ... or up to 10 px beyond the line
BOUNCE_MAJOR = (9.0, 20)   # ... major pivots (order >= 20) count up to 9 px on the intact side
BOUNCE_PIVOT_ORDER = 3
BOUNCE_NEW_BARS, BOUNCE_NEW_PX = 10, 20.0  # exp 222: a new bounce needs > 10 bars after the last one and >= 20 px of excursion beyond both pivots
STRENGTH_COEF = (8.009, -0.617, -1.871, -0.375, -0.098, 0.087, -1.418, -0.082)  # exp 252: c0, n, |slope|, log v, sum log(1+|touch gap|),
#   sum log(1+pivot order), bars after the last touch / 60, |last-bar gap| / v (fit on sets 1-4)
SELECT_STRENGTH_COEF = (7.482, -0.614, -1.796, -0.184, -0.117, 0.094, -1.499, -0.073)  # exp 253: the pair score keeps the exp 218
#   strength (signed last-bar gap); it picks Finviz's line more often than the exp 252 fit
STRENGTH_TOUCH_TOL_PX = 10.0  # exp. 183: strength touches use a 10 px band and a 3-bar merge gap
STRENGTH_TOUCH_GAP_BARS = 3
MIN_LINE_STRENGTH = 100.0  # exp. 131: weaker lines are not shown
KIND1_SWING_ORDER = 15     # a kind 1 level needs a body swing of this order somewhere in the window
KIND1_VOTE_ORDERS = (5, 8, 10, 12, 15, 20, 25)
KIND1_FEATURES = tuple(f"votes{k}" for k in KIND1_VOTE_ORDERS) + (
    "nr", "ns", "bmax", "near3", "near5", "near10", "straddle", "cross", "dclose", "dmid", "age", "first", "npiv", "span", "ord1", "ord2",
    "pcross", "plast")
KIND1_WEIGHTS = (0.212, -0.088, 0.584, 0.202, 0.029, 0.167, 0.050, 0.209, 0.108, 0.301, 0.015, 0.012, -0.056, 0.001, -0.009, -0.057,
                 0.254, -1.836, -0.786, -0.087, 2.080, 0.601, 0.470, -0.088, 0.916)  # exp 258/259: joint fit on sets 1-4 + after close
KIND1_STRENGTH_COEF = (7.5, 0.05, 0.05)  # exp 237: log strength = c0 + c1 swing votes + c2 max one-sided bounces (rough)
SHAPE_EXTREME_PX = 16.0    # exp. 129
SHAPE_MAX_LENGTH_PX = 400.0
PARALLEL_TOL = 0.04


def nice_unit(high: float, low: float, intervals: int = 10) -> float:
    """Gridline spacing: one tenth of the span rounded up to 1, 2, 5 or 10 x 10^n."""
    step = (high - low) / intervals
    base = 10.0 ** math.floor(math.log10(step))
    multiple = math.ceil(step / base)
    multiple = 10 if multiple > 5 else 5 if multiple > 2 else 2 if multiple > 1 else multiple
    return multiple * base


def nice_range(high: float, low: float, intervals: int = 10) -> tuple[float, float]:
    """Price range of the canvas: (min low, max high) of the window rounded outwards to the gridline unit."""
    unit = nice_unit(high, low, intervals)
    return math.floor(low / unit) * unit, math.ceil(high / unit) * unit


def to_pixels(prices, low_range: float, high_range: float) -> np.ndarray:
    """Pixel y on the 300-high canvas; a higher price has a smaller y. Computed in float32 like Finviz (exp 247)."""
    f32 = np.float32
    high, low = f32(high_range), f32(low_range)
    return ((high - np.asarray(prices, dtype=f32)) * f32(CANVAS_HEIGHT) / (high - low)).astype(float)


def status_from_distance(intact_px: float) -> int:
    """Status from the distance of the last close to the line on the intact side (below resistance, above support)."""
    if intact_px > 50:
        return 2
    if intact_px > 10.5:  # exp 223: symmetric inner band
        return 1
    if intact_px >= -10.5:
        return 0
    if intact_px >= -50:
        return -1
    return -2


line_status = status_from_distance


def extremity(series: np.ndarray, bar: int, top: bool) -> tuple[int, int]:
    """Bars to the left and right of `bar` for which it stays the extreme of `series` (pixel space: top = smallest y)."""
    value = series[bar]
    left = 0
    k = bar - 1
    while k >= 0 and (series[k] >= value if top else series[k] <= value):
        left += 1
        k -= 1
    right = 0
    k = bar + 1
    while k < len(series) and (series[k] >= value if top else series[k] <= value):
        right += 1
        k += 1
    return left, right


def touch_clusters(gap_px: np.ndarray, start: int, tol: float = TOUCH_TOL_PX, merge_bars: int = TOUCH_GAP_BARS) -> list[int]:
    """Representative bar (closest to the line) of each cluster of bars within `tol` px of the line, from `start`."""
    hits = np.flatnonzero(np.abs(gap_px[start:]) <= tol) + start
    clusters, last = [], -10**9
    for bar in hits:
        if bar - last > merge_bars:
            clusters.append([bar])
        else:
            clusters[-1].append(bar)
        last = bar
    return [min(c, key=lambda b: abs(gap_px[b])) for c in clusters]


class _Line:
    """A resistance or support line: original geometry y = y0 + slope * (x - x0) through the anchor, plus the drawn geometry."""

    def __init__(self, kind, anchor, second, y0, slope, flat):
        self.kind, self.anchor, self.second, self.flat = kind, anchor, second, flat
        self.x0, self.y0, self.slope = X[anchor], y0, slope
        self.drawn_y0, self.drawn_slope = y0, slope

    def original(self, x):
        return self.y0 + self.slope * (np.asarray(x, float) - self.x0)

    def drawn(self, x):
        return self.drawn_y0 + self.drawn_slope * (np.asarray(x, float) - self.x0)


def _pivot_order(gap, k):
    """Bars on each side of k whose line distance is not smaller (min of left and right)."""
    left = 0
    while k - left - 1 >= 0 and gap[k - left - 1] >= gap[k]:
        left += 1
    right = 0
    while k + right + 1 < len(gap) and gap[k + right + 1] >= gap[k]:
        right += 1
    return min(left, right)


def _log_strength_of(gap, reps, anchor, typical_move, slope, for_selection=False):
    """Exp. 218: log strength over the touch points reps (>= 2):
    c0 + c1 n + sum log(e_k / v) + log(t / m) + c2 |slope| + c3 log v + c4 sum log(1 + |g_k|) + c5 sum log(1 + o_k) + c6 a / 60
    + c7 |g_last| / v, with e_k the excursions between touches, t the excursion after the last touch, m the largest excursion since
    the anchor (all px, >= 1), g_k the touch distances, o_k their pivot orders, a the bars after the last touch and g_last the
    last bar's distance from the line."""
    excursions = np.array([max(gap[a:b + 1].max(), 1.0) for a, b in zip(reps[:-1], reps[1:])])
    tail = max(gap[reps[-1]:].max(), 1.0)
    largest = max(gap[anchor:].max(), 1.0)
    closeness = np.log1p(np.abs(gap[np.array(reps)])).sum()
    orders = sum(math.log1p(min(_pivot_order(gap, k), 200)) for k in reps)
    c = SELECT_STRENGTH_COEF if for_selection else STRENGTH_COEF
    last = gap[-1] if for_selection else abs(gap[-1])
    return (c[0] + c[1] * len(reps) + np.log(excursions / typical_move).sum() + math.log(tail / largest) + c[2] * abs(slope)
            + c[3] * math.log(typical_move) + c[4] * closeness + c[5] * orders + c[6] * (WINDOW_BARS - 1 - reps[-1]) / 60
            + c[7] * last / typical_move)  # exp 252: absolute distance of the last bar (live-price factor)


def _log_strength(gap, anchor, second, typical_move, slope, for_selection=False):
    """Log strength over the bounce pivots; None with fewer than 2 pivots."""
    reps = _bounce_bars(gap, anchor, second)
    return _log_strength_of(gap, reps, anchor, typical_move, slope, for_selection) if len(reps) >= 2 else None


def _select_line(body, top, price, unit, high_range, px_per_price, typical_move):
    """Best (anchor, second point) pair by the exp. 212 linear score (exp. 104 features plus the log strength of the candidate);
    candidate lines run through the integer pixel points of both bodies (exp. 161); half-gridline snapping makes the line flat."""
    sign = 1 if top else -1
    pixel_body = np.floor(body)  # exp. 163: swings are measured on integer pixel rows (ties count as not exceeded)
    pixel_x = np.floor(X)
    orders = [extremity(pixel_body, k, top) for k in range(WINDOW_BARS)]
    anchors = [k for k in range(WINDOW_BARS) if min(orders[k]) >= ANCHOR_MIN_ORDER]
    seconds = [k for k in range(WINDOW_BARS - SECOND_RECENT_BARS, WINDOW_BARS)
               if min(orders[k]) >= SECOND_MIN_ORDER or (k >= WINDOW_BARS - SECOND_MIN_ORDER and orders[k][0] >= SECOND_MIN_ORDER)]
    w = PAIR_WEIGHTS
    scored = []
    for i in anchors:
        for j in seconds:
            if j - i < 5:
                continue
            level_i, level_j = round(price[i] / (unit / 2)), round(price[j] / (unit / 2))
            if level_i == level_j:
                y0 = (high_range - level_i * unit / 2) * px_per_price
                slope, flat = 0.0, True
                line = np.full(WINDOW_BARS, y0)
            else:
                slope, flat = (pixel_body[j] - pixel_body[i]) / (pixel_x[j] - pixel_x[i]), False
                line = pixel_body[i] + slope * (pixel_x - pixel_x[i])
            gap = sign * (body - line)
            crossed_before = int((gap[i + 1:j] < -CROSS_TOL_PX).sum())
            crossed_after = int((gap[j + 1:] < -CROSS_TOL_PX).sum())
            near = np.flatnonzero(np.abs(gap[i:]) <= 8) + i
            touches = 1 + int((np.diff(near) > 8).sum()) if len(near) else 0
            log_s = _log_strength(gap, i, j, typical_move, slope, for_selection=True)
            score = (w[0] * math.log1p(crossed_before) + w[1] * math.log1p(crossed_after) + w[2] * touches
                     + w[3] * (CANVAS_WIDTH - X[i]) / CANVAS_WIDTH + w[4] * math.log1p(min(orders[i])) + w[5] * math.log1p(orders[i][0])
                     + w[6] * math.log1p(orders[j][1]) + w[7] * (WINDOW_BARS - 1 - j) / 60 + w[8] * (j - i) / 200
                     + w[9] * (log_s if log_s is not None else -5.0))
            j_score = (score + J_STAGE_DELTA[0] * math.log1p(crossed_after) + J_STAGE_DELTA[1] * math.log1p(orders[j][1])
                       + J_STAGE_DELTA[2] * min(orders[j]) + J_STAGE_DELTA[3] * crossed_before)
            scored.append((score, j_score, i, j, flat, line[i] if flat else None))
    if not scored:
        return None
    best_anchor = max(scored, key=lambda t: t[0])[2]
    _, _, i, j, flat, level = max((t for t in scored if t[2] == best_anchor), key=lambda t: t[1])  # exp 241: second stage for j
    if flat:
        line = _Line(KIND_RESISTANCE if top else KIND_SUPPORT, i, j, level, 0.0, True)
    else:  # exp. 161: Finviz draws the line through the integer pixel points (floor x, floor y) of anchor and second point
        line = _Line(KIND_RESISTANCE if top else KIND_SUPPORT, i, j, body[i], 0.0, False)
        line.x0, line.y0 = math.floor(X[i]), math.floor(body[i])
        line.slope = (math.floor(body[j]) - line.y0) / (math.floor(X[j]) - line.x0)
        line.drawn_y0, line.drawn_slope = line.y0, line.slope
    return line


def _line_strength(gap, line, anchor, typical_move):
    """Strength of a shown line (exp. 216 formula over its bounce pivots; touch clusters if it has fewer than 2 pivots)."""
    reps = _bounce_bars(gap, anchor, line.second)
    if len(reps) < 2:
        reps = touch_clusters(gap, anchor, tol=STRENGTH_TOUCH_TOL_PX, merge_bars=STRENGTH_TOUCH_GAP_BARS)
    if len(reps) < 2:
        return None
    slope = abs(line.original(CANVAS_WIDTH) - line.original(X[anchor])) / (CANVAS_WIDTH - X[anchor])
    return math.exp(_log_strength_of(gap, reps, anchor, typical_move, slope))


def _classify(res, sup):
    """Kind 4-11 from the drawn resistance and support records; None if they cross at the later start or diverge."""
    def slope(p):
        return -(p["y2"] - p["y1"]) / (p["x2"] - p["x1"])

    def y_at(p, x):
        return p["y1"] + (p["y2"] - p["y1"]) * (x - p["x1"]) / (p["x2"] - p["x1"])
    sr, ss = slope(res), slope(sup)
    xs = max(res["x1"], sup["x1"])
    w0, w1 = y_at(sup, xs) - y_at(res, xs), y_at(sup, CANVAS_WIDTH) - y_at(res, CANVAS_WIDTH)
    if w0 <= 0 or w1 <= 0:  # exp 231: lines that meet before x = 600 are not reported
        return None
    if sr == 0 and ss == 0:
        return 11
    if abs(sr - ss) <= PARALLEL_TOL:
        return 9 if sr > 0 else 10 if sr < 0 else 11
    if w1 > w0:
        return None
    if sr == 0:
        return 6
    if ss == 0:
        return 7
    if sr > 0 and ss > 0:
        return 4
    if sr < 0 and ss < 0:
        return 5
    return 8


def _alternation_runs(res_touches, sup_touches, res_anchor, sup_anchor, skip_last=0):
    """Touches of both lines in time order from the later line's start; consecutive touches on the same line form one run."""
    later = max(res_anchor, sup_anchor)
    seq = sorted([(b, 0) for b in res_touches] + [(b, 1) for b in sup_touches])
    seq = [t for t in seq if later <= t[0] < WINDOW_BARS - skip_last]
    return 1 + sum(1 for a, b in zip(seq, seq[1:]) if a[1] != b[1]) if seq else 0


def _bounce_bars(gap, anchor, second):
    """Exp. 208: body pivots near the line (gap > 0 on the intact side), anchor and second point always eligible; a pivot is a new
    bounce if it is more than 10 bars after the last counted one and price moved >= 20 px further from the line in between (exp 222)."""
    n = len(gap)
    candidates = []
    for k in range(anchor, n):
        g = gap[k]
        if not -BOUNCE_BEYOND_PX <= g <= max(BOUNCE_TOL_PX, BOUNCE_MAJOR[0]):
            continue
        left = 0
        while k - left - 1 >= 0 and gap[k - left - 1] >= g:
            left += 1
        right = 0
        while k + right + 1 < n and gap[k + right + 1] >= g:
            right += 1
        if k == anchor:
            left = n
        if k == second:
            right = n
        o = min(left, right)
        if (g <= BOUNCE_TOL_PX and o >= BOUNCE_PIVOT_ORDER) or (g <= BOUNCE_MAJOR[0] and o >= BOUNCE_MAJOR[1]):
            candidates.append(k)
    bars = []
    for k in candidates:
        last = bars[-1] if bars else None
        if last is None or (k - last > BOUNCE_NEW_BARS and gap[last:k + 1].max() - max(gap[last], gap[k]) >= BOUNCE_NEW_PX):
            bars.append(k)
    return bars


def _pattern_bounces(res_touches, sup_touches, res_anchor, sup_anchor):
    """Kinds 4-11 bounces (exp. 146): alternation runs from the later start, last 2 bars ignored, at least 3."""
    return max(3, _alternation_runs(res_touches, sup_touches, res_anchor, sup_anchor, skip_last=2))


def _pattern_reported(res_touches, sup_touches, res_anchor, sup_anchor):
    """Exp. 147: a valid pair is reported if it has >= 3 alternation runs and the lines start within 80 bars of each other or the
    earlier line already has >= 2 touches before the later line starts."""
    if _alternation_runs(res_touches, sup_touches, res_anchor, sup_anchor) < 3:
        return False
    earlier_touches = res_touches if res_anchor <= sup_anchor else sup_touches
    later = max(res_anchor, sup_anchor)
    return abs(res_anchor - sup_anchor) <= 80 or sum(b < later for b in earlier_touches) >= 2


def _record(kind, strength, status, bounces, x1, y1, x2, y2, x3=0, y3=0, x4=0, y4=0):
    return {"kind": kind, "strength": strength, "status": status, "bounces": bounces,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2, "x3": x3, "y3": y3, "x4": x4, "y4": y4}


def _kind1_features(open_, close, unit, high_range, px_per_price):
    """Exp 258 candidate features of every half-gridline in the range (rows ordered like KIND1_FEATURES); also the level indices."""
    tops, bots = np.maximum(open_, close), np.minimum(open_, close)
    otop = np.array([min(extremity(-tops, k, True)) for k in range(len(close))])
    obot = np.array([min(extremity(bots, k, True)) for k in range(len(close))])
    rtop, rbot = np.round(tops / (unit / 2)), np.round(bots / (unit / 2))
    tpx, bpx, cpx = (high_range - tops) * px_per_price, (high_range - bots) * px_per_price, (high_range - close) * px_per_price
    v = max(float(np.abs(np.diff(cpx)).mean()), 1e-6)
    piv_t, piv_b = set(np.flatnonzero(otop >= 3)), set(np.flatnonzero(obot >= 3))
    low_range = high_range - CANVAS_HEIGHT / px_per_price
    last = len(close) - 1

    def bounces(gap):
        return len(_bounce_bars(gap, 0, -1)) if (np.abs(gap) <= BOUNCE_TOL_PX).any() else 0
    levels = list(range(int(math.ceil(low_range / (unit / 2) - 1e-9)), int(math.floor(high_range / (unit / 2) + 1e-9)) + 1))
    rows = []
    for level in levels:
        y = (high_range - level * unit / 2) * px_per_price
        f = [int(((rtop == level) & (otop >= k)).sum() + ((rbot == level) & (obot >= k)).sum()) for k in KIND1_VOTE_ORDERS]
        nr, ns = bounces(tpx - y), bounces(y - bpx)
        dist = np.minimum(np.abs(tpx - y), np.abs(bpx - y))
        side = np.sign(cpx - y)
        touched = np.flatnonzero(dist <= 5)
        near_t = {k for k in piv_t if abs(tpx[k] - y) <= 9.5}
        near_b = {k for k in piv_b if abs(bpx[k] - y) <= 9.5}
        pv = sorted(near_t | near_b)
        po = sorted([min(otop[k], 200) if k in near_t else 0 for k in pv] + [min(obot[k], 200) for k in pv if k in near_b], reverse=True)
        pcross = 0
        if len(pv) >= 2:
            sd = side[pv[0]:pv[-1] + 1]
            pcross = int((sd[1:] * sd[:-1] < 0).sum())
        f += [nr, ns, max(nr, ns), int((dist <= 3).sum()), int((dist <= 5).sum()), int((dist <= 10).sum()),
              int(((tpx < y) & (bpx > y)).sum()), int((side[1:] * side[:-1] < 0).sum()), abs(cpx[-1] - y) / v, abs(y - 150) / 150,
              (last - touched[-1]) / 200 if len(touched) else 1.0, touched[0] / 200 if len(touched) else 1.0, len(pv),
              (pv[-1] - pv[0]) / 200 if len(pv) >= 2 else 0.0, math.log1p(po[0]) if po else 0.0, math.log1p(po[1]) if len(po) > 1 else 0.0,
              pcross, (last - pv[-1]) / 200 if pv else 1.0]
        rows.append(f)
    return levels, np.array(rows, float)


def _kind1_level(open_, close, unit, high_range, px_per_price):
    """Kind 1 level (exp 259): the half-gridline with the highest linear score over the exp 258 features (major body swings at several
    orders, one-sided bounce counts, nearby bodies, crossings, distance to the close and the middle, age of the last touch, and the
    span / orders of the body pivots near the level); ties to the level nearest the last close. None without a major swing
    (order >= 15) anywhere in the window."""
    tops, bottoms = np.maximum(open_, close), np.minimum(open_, close)
    if not any(min(extremity(series, k, True)) >= KIND1_SWING_ORDER for series in (-tops, bottoms) for k in range(len(close))):
        return None
    levels, feats = _kind1_features(open_, close, unit, high_range, px_per_price)
    score = feats @ np.array(KIND1_WEIGHTS)
    dclose = feats[:, KIND1_FEATURES.index("dclose")]
    best = min(range(len(levels)), key=lambda i: (-score[i], dclose[i]))
    y = (high_range - levels[best] * unit / 2) * px_per_price
    votes, bmax = feats[best, KIND1_FEATURES.index("votes15")], feats[best, KIND1_FEATURES.index("bmax")]
    strength = math.exp(KIND1_STRENGTH_COEF[0] + KIND1_STRENGTH_COEF[1] * votes + KIND1_STRENGTH_COEF[2] * bmax)
    return math.floor(y + 1e-9), strength


def detect(open_, high, low, close) -> list[dict]:
    """Pattern records for the last 200 daily bars (OHLC sequences of equal length >= 200)."""
    open_, high, low, close = (np.asarray(a, float)[-WINDOW_BARS:] for a in (open_, high, low, close))
    low_range, high_range = nice_range(float(high.max()), float(low.min()))
    unit = nice_unit(float(high.max()), float(low.min()))
    px_per_price = CANVAS_HEIGHT / (high_range - low_range)
    o, c = to_pixels(open_, low_range, high_range), to_pixels(close, low_range, high_range)
    records = []

    found = _kind1_level(open_, close, unit, high_range, px_per_price)
    if found is not None:
        level, level_strength = found
        records.append(_record(KIND_LEVEL, level_strength, status_from_distance(abs(c[-1] - level)), 0, 0, level, 600, level))

    typical_move = max(float(np.abs(np.diff(c)).mean()), 1e-6)  # exp. 195: mean |close-to-close| move in px
    lines = {}
    for kind in (KIND_RESISTANCE, KIND_SUPPORT):
        top = kind == KIND_RESISTANCE
        body = np.minimum(o, c) if top else np.maximum(o, c)
        price = high_range - body / px_per_price
        line = _select_line(body, top, price, unit, high_range, px_per_price, typical_move)
        if line is not None:
            gap = (1 if top else -1) * (body - line.original(X))
            strength = _line_strength(gap, line, line.anchor, typical_move)
            if strength is not None and strength >= MIN_LINE_STRENGTH:  # weaker lines are not shown (and not averaged)
                lines[kind] = (line, body)

    if len(lines) == 2:  # channel slope averaging (exp. 61-65): rotate both about the midpoint of their drawn segment
        (r, _), (s, _) = lines[KIND_RESISTANCE], lines[KIND_SUPPORT]
        gaps = {kind: (1 if kind == KIND_RESISTANCE else -1) * (body - line.original(X)) for kind, (line, body) in lines.items()}
        reported = _pattern_reported(touch_clusters(gaps[KIND_RESISTANCE], r.anchor), touch_clusters(gaps[KIND_SUPPORT], s.anchor),
                                     r.anchor, s.anchor)  # exp 240: only channels that are reported get averaged
        if not (r.flat and s.flat) and abs(r.slope - s.slope) < CHANNEL_SLOPE_DIFF and reported:
            average = (r.slope + s.slope) / 2
            for line in (r, s):
                mid = (line.x0 + CANVAS_WIDTH) / 2
                line.drawn_y0 = float(line.original(mid)) - average * (mid - line.x0)
                line.drawn_slope = average

    shown, touches, pivots = {}, {}, {}
    for kind, (line, body) in lines.items():
        sign = 1 if kind == KIND_RESISTANCE else -1
        gap = sign * (body - line.original(X))
        strength = _line_strength(gap, line, line.anchor, typical_move)
        if strength is None or strength < MIN_LINE_STRENGTH:
            continue
        pivots[kind] = _bounce_bars(gap, line.anchor, line.second)  # exp. 208-209: also the kinds 4-11 bounce points
        bounces = max(2, len(pivots[kind]))  # Finviz never reports fewer than 2
        touches[kind] = touch_clusters(gap, line.anchor)  # kinds 4-11 reporting (exp. 147)
        x1, y1, y2 = int(math.floor(X[line.anchor])), int(math.floor(line.drawn(line.x0) + 1e-9)), int(math.floor(line.drawn(CANVAS_WIDTH) + 1e-9))
        end = float(line.original(CANVAS_WIDTH))  # exp 223: unrotated, unrounded line end
        status = status_from_distance((c[-1] - end) if kind == KIND_RESISTANCE else (end - c[-1]))
        rec = _record(kind, strength, status, bounces, x1, y1, 600, y2)
        records.append(rec)
        shown[kind] = (rec, line)
        if line.flat and bounces >= 2:  # kinds 12-15 (exp. 129)
            top = kind == KIND_RESISTANCE
            level_price = high_range - (y1 + 0.5) / px_per_price
            extreme = np.maximum(open_, close).max() if top else np.minimum(open_, close).min()
            distance = ((extreme - level_price) if top else (level_price - extreme)) * px_per_price
            if distance <= SHAPE_EXTREME_PX and CANVAS_WIDTH - x1 <= SHAPE_MAX_LENGTH_PX:
                shape = (12 if top else 13) + (2 if bounces >= 3 else 0)
                reps = touch_clusters(gap, line.anchor)
                depth = gap[reps[0]:reps[-1] + 1].max() if len(reps) >= 2 else 0.0
                grade = 3 if depth <= 120 else 2  # exp. 150: grade from the depth (px) between the first and last touch, 37/46
                records.append(_record(shape, grade, status, bounces, x1, y1, 600, y2))

    if len(shown) == 2:  # kinds 4-11: exact composition rules
        res, sup = shown[KIND_RESISTANCE][0], shown[KIND_SUPPORT][0]
        kind = _classify(res, sup)
        ra, sa = shown[KIND_RESISTANCE][1].anchor, shown[KIND_SUPPORT][1].anchor
        if kind is not None and _pattern_reported(touches[KIND_RESISTANCE], touches[KIND_SUPPORT], ra, sa):
            records.append(_record(kind, math.sqrt(res["strength"] * sup["strength"]), min(res["status"], sup["status"]),
                                   _pattern_bounces(pivots[KIND_RESISTANCE], pivots[KIND_SUPPORT], ra, sa),
                                   res["x1"], res["y1"], res["x2"], res["y2"], sup["x1"], sup["y1"], sup["x2"], sup["y2"]))
    return records
