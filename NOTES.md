# Research notes: Finviz daily trendlines (started 2026-12-10)

Data: 288 saved daily windows in /src/finviz_samples (287 with patterns, 717 kind 2/3 lines, 221 kind 1 levels, 206 two-line patterns).
Scripts live in research/ and run on the ML node venv (numpy 2.0.2, scipy 1.13.1, sklearn 1.6.1): the sandbox mounts are noexec, so numpy cannot load locally.

## Environment / data collection
- First curl to finviz.com: proxy CONNECT 403 (egress blocked). Later retry: HTTP 200 from finviz.com with curl.
- research/fetch_more.py (python urllib, honest UA, 4-6 s spacing): the very first request (MSFT) got HTTP 403 from Finviz. Stopped immediately as required. No further requests. No new samples.

## Experiments and measured agreement

| # | Experiment | Result |
|---|---|---|
| 1 | Two-line patterns (kinds 4-11): components | both lines are always an existing kind 2 line (x1..y2) and kind 3 line (x3..y4): 206/206 |
| 2 | Two-line strength = sqrt(strength_res * strength_sup) | 206/206 within 0.1% (exact to float precision) |
| 3 | Two-line status = min(status_res, status_sup) | 206/206 |
| 4 | Two-line bounces = f(component bounces): sum 0, min 25, max 91, first 52 of 206 | not solved |
| 5 | x mapping: x = 3*bar + c (old README) | x1 mod 3 takes all values; lines do not pass through bars |
| 6 | x mapping: x = bar*600/199, x1 = floor(x of start bar) | 717/717 exact (round(): 407/717) |
| 7 | y mapping: linear on patternsMin/MaxRange vs log range, raw hi/lo, close min/max | linear range clearly best (anchor median err 0.56 px vs >5 px) |
| 8 | Window shifted by k bars (cached patterns?) | k=0 best; no shift |
| 9 | Tangency to series (close, body, high/low, hlc3, SMA, EMA, Savitzky-Golay): overshoot<=1px share | close 0.37, body 0.28, extreme 0.02, smoothed up to 0.81 but then min gap 4-7 px. Lines are not strict tangents of any one series; isolated bars cross by 1-10 px |
| 10 | Anchor y1 at start bar (sloped lines) | y1 = floor(open_px or close_px) of the start bar in 497/650 = 76%; horizontal kind 2/3 lines (67) almost never anchored (3/67) |
| 11 | LS fit through the `bounces` nearest swing pivots | body k=1: endpoint err median 1.5 px, <=1 px 29%. Not the rule |
| 12 | Best 2-point line through body bars, first bar at x1 | median err 1.04 px, <=1 px 47%. Not an exact 2-point line either |
| 13 | Status with x = 600 end point and close | 688/717 = 96.0% (was 95.5%) bands: >50:+2, >10:+1, >=-12:0, >=-50:-1 else -2 |
| 14 | Kind 1 status: same bands on abs(close_px - level) | 216/221 = 97.7% |
| 15 | Bounces: clusters of BODY bars within 8 px of the line, merge gap 8 bars, from x1 | 518/717 = 72.2% exact, MAE 0.32 (old: 56.2%). Excursion rule and swing-pivot rules are worse |
| 16 | Strength (log) vs line geometry features, GBM grouped 5-fold CV | R^2 0.57; bounces dominate (corr 0.65); ~x3 per extra bounce |
| 17 | Strength vs volume, price, dollar range (partial corr after bounces + log L) | all abs < 0.06: volume plays no role |
| 18 | log strength ~ bounces + log L (linear) | R^2 0.48 |
