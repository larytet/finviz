# finviz

Unofficial notes and a partial re-implementation of how Finviz's chart page finds trendlines and chart patterns (daily charts).
Not affiliated with Finviz. No Finviz data or code is included: the repo has only code written from observed behaviour, the tests use synthetic data,
and `evaluate.py` runs on responses you collect yourself (check Finviz's terms before you do).

## How Finviz does it (short)

1. **The detection runs on their server, not in the browser.** The chart page calls the quote endpoint (`/api/quote?...&patterns=true&timeframe=d`).
   The JSON holds the OHLC bars plus a `patterns` array and `patternsMinRange` / `patternsMaxRange`. The page's JavaScript only draws what it receives
   (it does detect candlestick patterns such as doji or engulfing in the browser, but not the lines and shapes).
2. **A fixed virtual canvas.** Coordinates are on a 600 x 300 canvas covering the last 200 bars (3 px per bar, x = 600 is the right edge, one bar past the
   last). Price maps to y as `(max - price) * 300 / (max - min)` (y grows downwards). `max` and `min` are the window's highest high and lowest low
   rounded outwards to a 1 / 2 / 5 x 10^n step of one tenth of the span (`nice_range`).
3. **Each pattern is a record**: `kind`, `strength`, `status`, `bounces`, and up to four points `x1 y1 ... x4 y4`.
   Kinds: 1 horizontal level, 2 resistance line, 3 support line; 4-11 two-line patterns (wedges, triangles, channels); 12 double top, 13 double bottom,
   14 multiple top, 15 multiple bottom, 16 head and shoulders, 17 inverse head and shoulders. Kinds 2, 3 and 13-17 are labelled in the page's draw
   code; the names of 1 and 4-12 are inferred (they match the order of Finviz's screener pattern list and the geometry).
4. **Lines are built on closing prices.** In 287 sample windows, resistance lines are almost never crossed by closes (median overshoot about 0 px) while highs
   and lows overshoot by 8 to 10 px. About 74% of line starts sit on a swing point of the close series (local extreme over +-2 bars). Lines run to the
   right edge. A line is a pair of swing points that closes do not cross by more than a few pixels.
5. **`bounces`** is the number of times price touched the line; reproduced only approximately here (see the table).
6. **`status`** is the distance of the last close from the line in canvas pixels, on the intact side of the line (below resistance, above support):
   `> 50 px` gives +2, `> 12` gives +1, `-10 to 12` gives 0, `-50 to -10` gives -1 and `< -50` gives -2 (the broken lines).
7. **Only the latest window is available.** Passing `dateTo` cuts the bars but the server returns today's patterns, so Finviz gives no history of
   patterns. Intraday timeframes need a paid account.

## What this repo recovers (measured on 287 daily windows, 2026-12-10)

| Piece | Result |
|---|---|
| Price range (`nice_range`) | exact in 284 / 287 windows |
| `status` from the last close and the line | 685 / 717 = 95.5% |
| `bounces` (approximate counter) | 403 / 717 = 56.2% exact |
| Finviz's strongest resistance / support line is among my candidate lines | 416 / 552 = 75.4% |

Not recovered: the rule that **selects** which lines are shown and the **`strength`** score (the best features explain about 30% of its variance; it grows
with line length and the number of touches), horizontal levels (kind 1), the two-line patterns (4-11) and the shapes (12-17).
`detect` returns the best resistance and support line by touches x length, which agrees with Finviz's choice only in a small share of windows.

## Use

```
pip install numpy pytest
python -m pytest -q
python evaluate.py DIRECTORY_WITH_YOUR_JSON_RESPONSES
```

```python
import finviz_patterns as fp
lines = fp.detect(close, high, low)     # 200 daily bars; returns Line(kind, x1, y1, x2, y2, bounces, status, ...)
```

## To do

A Go port; the strength formula and line selection; kinds 1 and 4-17; hourly and 5-minute bars (not available from Finviz without a paid account).
