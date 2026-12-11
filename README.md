# finviz

Unofficial notes and a re-implementation of how Finviz's chart page finds trendlines and chart patterns on daily charts.
Not affiliated with Finviz. No Finviz data or code is included: the code is written from observed behaviour, the tests use synthetic
data, and `evaluate.py` runs on responses you collect yourself (check Finviz's terms first). Every experiment is logged in `NOTES.md`.

## What Finviz does

- **Client request, server-side patterns.** The chart page asks the quote endpoint (`/api/quote?...&patterns=true&timeframe=d`). The JSON
  carries the bars, a `patterns` array and `patternsMinRange` / `patternsMaxRange`. The browser only draws; detection runs on the server.
- **Deterministic and cached.** Detection uses the last 200 daily bars (same output for barsCount 100 to 1000). The line set is cached per
  ticker: an after-close refetch keeps the same lines in 57 of 59 tickers although the close changed (exp 255). Twin ETFs get near-identical strengths.
- **Canvas 600 x 300, float32.** Bar b sits at x = b * 600 / 199. Price maps to y = (max - price) * 300 / (max - min), with max / min the
  window's high / low rounded outwards to the gridline unit (1, 2, 5 or 10 x 10^n of a tenth of the span). The served range is float32
  (all 1322 ranges match) and pixels are float32 too (exp 247). Coordinates are floors.
- **Kinds.** 1 horizontal level, 2 resistance, 3 support, 4-11 two-line patterns (wedges, triangles, channels), 12-15 double / multiple
  top / bottom, 16-17 head and shoulders. Kinds 4-11 combine one shown resistance and one shown support line (strength = sqrt of the
  product, status = min); kinds 12-15 copy a flat line near the window extreme.
- **Lines** run on candle bodies through the integer pixel points of an older major swing and a recent swing (last 80 bars), extrapolated
  to x = 600; near-parallel reported pairs are rotated to a common slope. Kind 1 levels sit on half-gridlines (92%) or on a body row.
- **Status** (-2..+2) is the distance of the close from the line end in px (bands 10.5 and 50).
- **Strength** is log-linear in the line's geometry (bounce count, pullback depth between bounces in typical daily moves, recency, slope,
  closeness of the touches) times a factor exp(-0.08 |line - live price| / v) of a live price taken up to about 30 min before the patterns
  are cached. That price is not in the response (exps 206, 252, 254).

## What `finviz_patterns.detect` reproduces

`evaluate.py`, in-sample (all sets are used for fitting): sets 1-4 fetched 12-10 (287 / 192 / 282 / 561 windows), after close fetched 12-11 (59).

| Field | Set 1 | Set 2 | Set 3 | Set 4 | After close |
|---|---|---|---|---|---|
| Price range exact (float32) | 100% | 100% | 100% | 100% | 100% |
| Kind 2/3 line = Finviz's strongest line | 57.4% | 54.3% | 55.3% | 57.9% | 64.7% |
| Given a matching line: status | 97.0% | 96.3% | 94.6% | 94.7% | 90.9% |
| Given a matching line: bounces | 83.9% | 79.5% | 85.6% | 83.0% | 83.1% |
| Given a matching line: x1 and y2 exact (+-1 px) | 69.3% | 62.3% | 67.9% | 63.3% | 55.8% |
| Given a matching line: strength within x2 | 63.0% | 64.7% | 59.9% | 61.5% | 58.4% |
| Kind 1 level exact | 48.0% | 40.0% | 44.9% | 49.9% | 51.1% |
| Kind 1 same level: status | 99.1% | 98.0% | 94.3% | 95.5% | 95.7% |
| Kinds 12-15 identical | 94.1% | 92.2% | 92.6% | 94.1% | 89.8% |
| Kinds 4-11 present in both or neither | 70.0% | 67.7% | 70.6% | 71.5% | 69.5% |

From Finviz's own lines the composition rules are exact or nearly so: kinds 4-11 kind 99.5-100%, strength and status 206/206 (exps 1-3, 23),
kinds 2/3 status 96%, bounces 80-85%. Kinds 16-17 are not produced.

## Unsolved

- **Strength:** typical error about x1.7 (median |log error| 0.52; R^2 0.57-0.66). The missing part is an input, not noise; the live-price factor
  explains under 10% of it.
- **Kind 1 choice:** 40-47% (exp 258 joint score 0.474 in-sample; best earlier rule 0.394). Kind 1 strength is a typical value only.
- **Which line is shown** (about 57%) and the second line of a kind (16%); kinds 4-11 presence follows from that.

## Negative results

- The A/B cookie only drives a promotion test; it does not change patterns.
- Volume: no role in strength (exp 17), line choice (exps 100, 228) or kind 1 levels, which are not volume-profile nodes (exp 163).
- Stale data: lines are not computed on yesterday's window or a shifted window (exps 8, 57, 167, 239), and rebuilding the last bar at the
  compute time does not change line matches (exp 256).
- Live price: it explains the intraday strength ratios and some status flips, but adds under 10% to strength accuracy and nothing to line
  choice (exps 229, 254, 256, 257).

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
