# finviz

Unofficial notes and a re-implementation of how Finviz's chart page finds trendlines and chart patterns (daily charts).
Not affiliated with Finviz. No Finviz data or code is included: the repo has only code written from observed behaviour, the tests use synthetic data,
and `evaluate.py` runs on responses you collect yourself (check Finviz's terms before you do). Every experiment is logged in `NOTES.md`.

## How Finviz does it

1. **Server-side, deterministic, last 200 bars.** The chart page calls the quote endpoint (`/api/quote?...&patterns=true&timeframe=d`); the JSON holds
   the bars, a `patterns` array and `patternsMinRange` / `patternsMaxRange`. Detection always uses the last 200 daily bars (identical output for
   barsCount 100 to 1000) and is recomputed live: today's bar can change which lines are shown and their strength.
2. **Canvas.** 600 x 300 px. Bar b sits at x = b * 600 / 199; x1 = floor(x of the start bar). Price maps to y = (max - price) * 300 / (max - min), where
   max / min are the window's high / low rounded outwards to the gridline unit (1, 2, 5 or 10 x 10^n of one tenth of the span). Coordinates are floors.
   Finviz does this arithmetic in float32: the served range is float32 (all 1322 ranges match at float32), and float32 pixels put
   96.7% of sloped-line anchors exactly on floor(body) (93.7% in float64) and reproduce 90.6% of sloped lines exactly (86.0%).
3. **Lines (kind 2 resistance, 3 support) are built on candle bodies** (max(open, close) for resistance, min for support) through two points: an older
   major swing (extreme for >= 7 bars on both sides) and a recent swing in the last 80 bars. Crossings between the points are tolerated;
   a body counts as a crossing only when it lies more than 10 px beyond the line.
   The line runs through the integer pixel points (floor x, floor y) of the two bodies and is extrapolated to x = 600 (91% of lines
   reproduce y2 exactly this way). If both points round to the same half-gridline the line is flat at that level.
   Lines weaker than strength 100 are not shown; at most two lines per kind. Which candidate pair is shown is approximated by a
   linear score: crossings before / after the second point, touches, length, swing orders of both points, recency of the second
   point, their distance, and the candidate's own log strength (item 7); the strength term alone picks Finviz's line 15% of the time.
4. **Channels.** If the resistance and support slopes differ by less than about 0.1 px/px and the pair is reported as a pattern (item 8), both lines are rotated about the midpoint of their drawn
   segment to the average slope (this is why channel lines start off-price). This reproduces Finviz's channel ends within +-1 px in 89% of
   cases; the exact integer arithmetic is not found (NOTES.md exp 224).
5. **Status** (-2..+2) is the distance of the last close from the line end at x = 600 (unrounded, before channel rotation) on the intact
   side: > 50 px: +2, > 10.5: +1, >= -10.5: 0, >= -50: -1, else -2. Kind 1 uses the absolute distance. The remaining 4% of errors sit within a
   few px of a threshold and are consistent with a live price that the response does not carry (NOTES.md exp 223).
6. **Bounces** are body pivots near the line: bars whose distance to the line is a local minimum for >= 3 bars on both sides
   (the anchor and second point always qualify), lying within 7 px on the intact side (9 px for pivots of order >= 20) or up to
   10 px beyond the line. A pivot counts as a new bounce only if it is more than 10 bars after the last counted bounce and price
   moved at least 20 px further from the line than both pivots in between; at least 2 bounces are reported
   (85% exact on 1956 pixel-identified lines, up from 74% for plain touch clusters; errors are all +-1).
7. **Strength** of a line (approximate), a power law over the bounce pivots of item 6:
   S = exp(8.009 - 0.617 n) * prod(e_k / v) * (t / m) * exp(-1.871 |slope|) * v^-0.375 * prod(1 + |g_k|)^-0.098
       * prod(1 + o_k)^0.087 * exp(-1.418 a / 60 - 0.082 |g_last| / v),
   with n the number of pivots, e_k the excursion between consecutive pivots, t the excursion after the last pivot and m the
   largest excursion since the anchor (all px, at least 1), v the window's mean absolute close-to-close move (px), g_k each
   pivot's distance to the line, o_k its swing order, a the bars after the last pivot and g_last the last bar's distance from
   the line (px). So each bounce contributes the depth of the pullback before it in typical daily moves; the line gains when
   price has moved away from it since the last touch (t / m) and loses with age of that touch and with the current distance.
   R^2 about 0.66 on log strength of detect's matched lines over all collected windows; 62% within a factor of 2.
   The pair score of item 3 keeps an older fit of the same form with the signed last-bar gap (exp 253), which picks Finviz's line slightly more often.
   A gradient-boosting measuring stick with many more features reaches about the same. Twin ETFs (SPY / IVV,
   GLD / BAR) get near-identical strengths, so the remaining error is a missing input, not noise.
   The live input: same-day refetches change strengths by exact small fractions (48/49, 9/10, 16/15, ...), and all lines of a
   ticker move together: S scales like exp(-lambda |line - live price| / v), with lambda common to the window's lines and the sign
   set by the side of the price (a line above the price gains when the price rises, a line below loses). The live price is
   not in the response (patterns are cached; NOTES.md exps 206 and 252), which is why the last-bar term uses |g_last|.
8. **Kinds 4-11** always combine one shown resistance and one shown support line: strength = sqrt(Sa * Sb), status = min. Kind from the pixel slopes:
   both flat 11; parallel within 0.04: 9 up / 10 down; flat resistance 6; flat support 7; both up 4; both down 5; resistance down and support up 8.
   Not a pattern if the lines cross at the later start or diverge. Bounces of the pattern: take the bounce pivots (item 6) of both lines in time order from the
   later line's start (last 2 bars ignored), merge consecutive touches on the same line, and count the runs (at least 3).
   A valid pair is reported only with >= 3 such runs and if the lines start within 80 bars of each other or the earlier line already had
   >= 2 touches before the later one started (88-90% of valid pairs classified correctly).
9. **Kind 1** (horizontal level) is a body price snapped to the nearest half-gridline (multiple of half the gridline unit) when it lies within about
   9.5 px of it, else the body's own pixel row (92% of levels are on a half-gridline; all when the range spans 8+ units, where every price is within
   9.4 px of one; the 8% off-grid levels are all within 2 px of a body and >= 9.5 px from a half-gridline). It needs strength >= 1000;
   best rule: the half-gridline with the most major body swings (extreme for >= 15 bars on both sides) plus half the larger of its
   bounce counts (item 6) from below and from above. Kind 1 strength is barely related to the bar geometry (R^2 <= 0.19); detect returns
   exp(7.5 + 0.05 votes + 0.05 bounces), about 2000, which is within x2 for 56% of Finviz's levels.
10. **Kinds 12-15** (double / multiple top / bottom) copy a flat resistance or support line with >= 2 bounces whose level is within 16 px of the
    window's most extreme body and whose drawn length is <= 400 px; 2 bounces: double, 3+: multiple. Strength is a grade 1-3.
11. **Kinds 16-17** (head and shoulders / inverse): three body pivots, the middle one the window extreme. Reporting rule not found.

## Agreement of `finviz_patterns.detect` (evaluate.py, in-sample: all four collections are used for fitting; 287 / 192 / 282 / 561 windows)

| Piece | Set 1 | Set 2 | Set 3 | Set 4 |
|---|---|---|---|---|
| Price range exact (Finviz serves it as float32) | 100% | 100% | 100% | 100% |
| Line shown = Finviz's strongest line of that kind | 57.4% | 54.3% | 55.3% | 57.9% |
| Line shown = one of Finviz's lines | 60.7% | 59.6% | 59.1% | 60.4% |
| Given a matching line: status | 97.0% | 96.3% | 94.6% | 94.7% |
| Given a matching line: x1 and y2 exact (+-1 px) | 69.3% | 62.3% | 67.9% | 63.3% |
| Given a matching line: bounces exact | 83.9% | 79.5% | 85.6% | 83.0% |
| Given a matching line: strength within x2 | 63.0% | 64.7% | 59.9% | 61.5% |
| Kind 1 level exact | 42.1% | 36.0% | 38.8% | 38.8% |
| Kind 1 same level: strength within x2 | 54.8% | 46.7% | 47.4% | 49.4% |
| Kind 1 same level: status | 98.9% | 100% | 94.7% | 96.1% |
| Kinds 12-15 identical | 94.1% | 92.2% | 92.6% | 94.1% |
| Kinds 4-11 present in both or neither (end to end) | 70.0% | 67.7% | 70.6% | 71.5% |
| Kinds 4-11 kind from Finviz's own lines (validate.py) | 100% | 100% | 100% | 99.5% |
| Kinds 4-11 bounces from Finviz's own lines (alternation runs of bounce pivots) | 85.4% | 84.8% | 86.5% | 86.5% |
| Kind 2/3 bounces from Finviz's own lines (all lines, bounce pivots) | 81.7% | 79.2% | 84.9% | 80.9% |
| Kinds 4-11: valid pair of Finviz's lines reported or not | 87.9% | 90.4% | 87.8% | 86.1% |
| Status from Finviz's own lines (kinds 2/3, all sets pooled) | 96.2% | | | |
| Sloped line y2 reproduced by pixel-point construction (some body j) | 91.3% (sets 1-3) | | | 92.7% |

The strongest-line rate rose from 51% to 56.7% (1424 of 2511 window-kinds) with the 10 px crossing rule and second points up to 80 bars back;
the lines it adds are harder ones, so bounces and strength given a match fell a little at the same time.

Measuring sticks (gradient boosting / conditional logit on the same features): line choice 55.9% vs 55.6% for the linear score with 60-bar second points (Finviz's line is among the candidates in 86.7%; 89.6% with 80 bars),
kind 1 choice about 44%. The remaining part of Finviz's choices and of its strength score is not explained by the window's bar geometry.

## Use

```
pip install numpy pytest
python -m pytest -q
python evaluate.py DIRECTORY_WITH_YOUR_JSON_RESPONSES
```

```python
import finviz_patterns as fp
records = fp.detect(open_, high, low, close)   # last 200 daily bars -> list of Finviz-style pattern dicts
```

## How stable is Finviz itself?

Refetching the same ticker later the same day (only the last bar changes) keeps Finviz's strongest line within 4 px in 35 of 38
cases, and in 39 of 39 between two afternoon fetches. On twin ETFs (SPY / IVV and similar), whose charts differ by a nearly constant
vertical shift of 5-10 px, the strongest line agrees only 41-47% of the time (6 / 8 px tolerance after removing the shift) and the
kind 1 level never does. So Finviz is stable under last-bar noise but flips between near-tied candidates when the whole chart moves
a few pixels against the grid (the twins also differ in volume). See NOTES.md exps 198 and 204.

## Not reproduced

The second line of a kind, kind 1 strength (only a typical value), the exact strength formula and its intraday changes, kinds 16-17.
