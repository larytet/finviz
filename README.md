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
3. **Lines (kind 2 resistance, 3 support) are built on candle bodies** (max(open, close) for resistance, min for support) through two points: an older
   major swing (extreme for >= 10 bars on both sides) and a recent swing in the last 60 bars. Crossings between the points are tolerated.
   The line runs through the integer pixel points (floor x, floor y) of the two bodies and is extrapolated to x = 600 (91% of lines
   reproduce y2 exactly this way). If both points round to the same half-gridline the line is flat at that level.
   Lines weaker than strength 100 are not shown; at most two lines per kind.
4. **Channels.** If the resistance and support slopes differ by less than about 0.1 px/px, both lines are rotated about the midpoint of their drawn
   segment to the average slope (this is why channel lines start off-price).
5. **Status** (-2..+2) is the distance of the last close from the line end at x = 600 on the intact side: > 50 px: +2, > 10: +1, >= -12: 0,
   >= -50: -1, else -2. Kind 1 uses the absolute distance.
6. **Bounces** are clusters of bodies within about 7 px of the (original) line, merged when <= 8 bars apart, ignoring the last 3 bars.
7. **Strength** of a line (approximate): log S = 10.185 - 2.087 n + 0.432 sum log(d_k) + 0.723 sum log(1 + e_k / v) - 0.674 log L
   - 1.385 |slope| + 0.255 log(1 + t / v)  (n touch clusters: bodies within 10 px of the line, merged when <= 3 bars apart; d_k their
   spacing in px; e_k the excursion between them and t the excursion after the last touch, both in units of v = the window's mean
   absolute close-to-close move in px; L the length in px). R^2 about 0.53 on held-out windows; a gradient-boosting measuring stick
   with many more features reaches about the same. Twin ETFs (SPY / IVV, GLD / BAR) get near-identical strengths, so the remaining
   error is a missing input, not noise.
8. **Kinds 4-11** always combine one shown resistance and one shown support line: strength = sqrt(Sa * Sb), status = min. Kind from the pixel slopes:
   both flat 11; parallel within 0.04: 9 up / 10 down; flat resistance 6; flat support 7; both up 4; both down 5; resistance down and support up 8.
   Not a pattern if the lines cross at the later start or diverge. Bounces of the pattern: take the touches of both lines in time order from the
   later line's start (last 2 bars ignored), merge consecutive touches on the same line, and count the runs (at least 3).
   A valid pair is reported only with >= 3 such runs and if the lines start within 80 bars of each other or the earlier line already had
   >= 2 touches before the later one started (88-90% of valid pairs classified correctly).
9. **Kind 1** (horizontal level) sits on a half-gridline (multiple of half the gridline unit) in about 91% of cases and needs strength >= 1000;
   best rule: the half-gridline with the most major body swings (extreme for >= 15 bars on both sides).
10. **Kinds 12-15** (double / multiple top / bottom) copy a flat resistance or support line with >= 2 bounces whose level is within 16 px of the
    window's most extreme body and whose drawn length is <= 400 px; 2 bounces: double, 3+: multiple. Strength is a grade 1-3.
11. **Kinds 16-17** (head and shoulders / inverse): three body pivots, the middle one the window extreme. Reporting rule not found.

## Agreement of `finviz_patterns.detect` (evaluate.py; sets 1-3: 287 / 192 / 282 windows used for fitting, set 4: 561 held-out windows, 352 of them untouched by any fit)

| Piece | Set 1 | Set 2 | Set 3 | Set 4 (held out) |
|---|---|---|---|---|
| Price range exact | 99.0% | 99.5% | 99.6% | 99.6% |
| Line shown = Finviz's strongest line of that kind | 46.4% | 44.9% | 43.8% | 46.4% |
| Line shown = one of Finviz's lines | 50.2% | 50.4% | 48.9% | 49.3% |
| Given a matching line: status | 96.4% | 96.2% | 95.3% | 95.1% |
| Given a matching line: bounces exact | 81.2% | 78.6% | 79.9% | 78.4% |
| Given a matching line: strength within x2 | 54.9% | 59.3% | 56.8% | 55.8% |
| Kind 1 level exact | 40.7% | 35.2% | 36.2% | 38.5% |
| Kinds 12-15 identical | 93.4% | 92.7% | 90.4% | 91.8% |
| Kinds 4-11 kind from Finviz's own lines (validate.py) | 100% | 100% | 100% | 99.5% |
| Kinds 4-11 bounces from Finviz's own lines (alternation runs) | 81.1% | 82.1% | 78.0% | 79.9% |
| Kinds 4-11: valid pair of Finviz's lines reported or not | 87.9% | 90.4% | 87.8% | 86.1% |
| Sloped line y2 reproduced by pixel-point construction (some body j) | 91.3% (sets 1-3) | | | 92.7% |

Measuring sticks (gradient boosting / conditional logit on the same features): line choice about 54% conditional on the true pair being a candidate,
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

## Why line choice tops out near 50%

On near-identical charts (twin ETFs such as SPY / IVV, whose bodies differ by a nearly constant shift of a few pixels) Finviz picks the
same strongest line only 41-47% of the time and never the same kind 1 level; `detect` agrees with itself 59-76%. Finviz's choice is an
argmax over near-tied candidates that flips with pixel rounding, so a reimplementation that is not bit-exact plateaus at about the same
level as Finviz's own self-agreement (see NOTES.md exp 198).

## Not reproduced

The second line of a kind, kind 1 strength, the exact strength formula and its intraday changes, kinds 16-17.
