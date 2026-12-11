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
| 19 | log strength vs touch spacing (touches from exp. 15, 518 lines where bounce count matches) | n + sum log(gap px): R^2 0.51; product of gaps corr 0.69 |
| 20 | Window-level factor in strength? corr with other lines' strength in the same window | -0.08: none; strength is line-specific |
| 21 | Residual vs start position x1 (history before window?) | flat (resid std ~1.05 everywhere): no |
| 22 | Bounce amplitude (max gap between consecutive touches) | best linear model R^2 0.59 in-sample (see formula below); GBM CV 0.63 = ceiling with these features |
| 23 | Kinds 4-11 from the component slopes (pixel slope, up = positive) and end/start width ratio | 206/206 with the rule below; parallel tolerance anywhere in 0.02-0.08 |
| 24 | Which converging/parallel res+sup pairs are reported | 206 reported, 122 not; reported pairs start closer (median abs(x1-x3) 133 vs 271 px); depth-3 tree 80% (base 63%). Not solved |
| 25 | Two-line bounces vs component bounces / overlap touch counts | best ceil((bA+bB)/2) 51%. Not solved |
| 26 | Kind 1 level = argmax of a 1-D vote (closes, bodies, high-low ranges, pivots; several tolerances and start bars) | <= 7% within 3 px. Not the rule |
| 27 | Kind 1 level quantisation | 103/221 levels are multiples of 5 px (20% expected), y=150 (midline) 21 times. A coarse 5 px bin step plus refinement; not solved |
| 28 | Candidate generator (body swings, 2-point lines, x = bar*600/199, <= 5 body bars crossing by > 3 px) | recall of Finviz's strongest line per kind 495/552 = 89.7% (old: 75.4%) |
| 29 | Top-1 selection by score | strength proxy (exp. 22) 18.8% best (swing k=3); touches*length 10%; length 3%. Not solved |

## Best formulas so far

- Canvas: x(bar) = bar * 600/199, line start x1 = floor(x(start bar)), y = (max - price) * 300 / (max - min) with nice_range. x1 rule 717/717.
- Sloped line start: y1 = floor(pixel of open or close of the start bar) for 76% of sloped lines; horizontal lines are levels, not anchored.
- Status (kinds 2, 3): signed px of last close from the line at x = 600, intact side positive; >50: +2, >10: +1, >=-12: 0, >=-50: -1, else -2. 688/717 = 96.0%.
- Status (kind 1): same bands on abs(close_px - level). 216/221 = 97.7%.
- Status (kinds 4-11) = min(status of the two lines). 206/206.
- Strength (kinds 4-11) = sqrt(strength_res * strength_sup). 206/206.
- Kind (4-11), with sr, ss = slopes of resistance and support (pixel, up positive), w0/w1 = gap at later start / at x=600:
  both 0 -> 11; abs(sr-ss) <= 0.04 -> 9 if up, 10 if down; sr == 0 -> 6; ss == 0 -> 7; both up -> 4; both down -> 5; sr < 0 < ss -> 8. Diverging pairs never reported. 206/206.
- Bounces (kinds 2, 3): clusters of body bars (max(o,c) for resistance, min for support) within 8 px of the line from x1, clusters merged if <= 8 bars apart. 518/717 = 72.2% exact, MAE 0.32.
- Strength (kinds 2, 3), approximate: log S = 11.817 - 3.072 n + 0.741 sum_k log(d_k) + 0.347 sum_k log(1 + e_k) - 0.757 log L - 1.619 abs(slope)
  n = touches, d_k = px between consecutive touches, e_k = max px distance of the body from the line between touches k and k+1, L = 600 - x1, slope = dy/dx px.
  In-sample R^2 0.59 on 518 lines (log strength std 1.57). Multiplicative per touch, about x3 per extra touch. Volume plays no role.

## Session 2 (continued, 2026-12-10)

| # | Experiment | Result |
|---|---|---|
| 30 | Exact 2-point geometry via floor intervals: open/close bars consistent with the true float line after the start | >=1 consistent bar in 444/650 sloped lines vs ~240/650 with y2 shifted +-3 px (chance). Real signal, not universal |
| 31 | Do anchor failures cluster by window / universe / last-bar date? | no: 187 windows all anchors right, the rest fail line by line |
| 32 | Unanchored sloped lines (153): neighbours, high/low, LS refits | at chance level; body offset symmetric (-8..+9 px). Origin unknown |
| 33 | Anchor rate vs bounces (2: 81%, 3: 74%, 4: 67%) | weak; LS refit after collecting touches is not the explanation |
| 34 | Strength: pivot prominence (bars of extremity, reversal amplitude) | no gain (R^2 0.60, GBM 0.58) |
| 35 | Strength: kernel votes along the extended line, crossings before x1 | no gain (GBM 0.60) |
| 36 | Strength: percent-of-price touch bands, relative range, volatility | no gain (partials <= 0.12) |
| 37 | Horizontal kind 2/3 lines with near-identical pixel geometry (TQQQ, F, BAC, FDX, x1=66, touches ~bar 22 and ~186) | strengths 348, 1287, 924, 568: strength is NOT a function of pixel geometry, prices, volume or percent bands as measured. Missing input unknown |
| 38 | Kind 1 strength vs coinciding horizontal kind 2/3 line | 8 of 34 within 10% (AGG 0.99, RSP 1.00, EEM 1.02, GDX 1.04): same scoring, different touch sets |
| 39 | Anchor significance: bars of extremity left/right of the anchor | median left 43, right 66; 56% are the extreme of everything after |
| 40 | Hull tangent from the anchor over later bodies (min gap 5, last 3 bars excluded) | y2 within 1 px for 42% of anchored lines (close only 34%, open 29%) |
| 41 | Bodies crossing the Finviz line after the anchor | 0: 120, 1: 136, 2: 68, 3+: 173; crossings sit mid-line or at the end, not next to the anchor |
| 42 | Second defining point (anchored lines with exactly one consistent body bar, 234) | recent: median 15.5 bars before the end, 90% within 48; left extremity median 66 bars; hull tangent point only 35% |
| 43 | Selection v2: candidates = major anchor x recent pivot | top-1 by second point's left extremity 38.4% (was 18.8%) |
| 44 | Selection v3 (sequential): j = recent pivot (last 60 bars) with the largest left extremity; anchors with extremity >= 10 bars on both sides; <= 6 bodies crossing by > 3 px; choose the anchor with most touches (then longest) | top-1 = Finviz strongest line 241/552 = 43.7% (logistic regression on old candidates 13%, GBM ceiling 20%) |
| 45 | Strength vs anchor and second-point extremity (234 lines) | R^2 0.51 (vs 0.50 without): no gain |
| 46 | Kind 1 level on a major pivot (extremity >= 10, within 1 px) | about 45% for both quantised and non-quantised levels: no link |

### Updated best rules
- Line construction (partial): anchor = major body pivot (extreme for >= 10 bars both sides), second point = the most significant recent body pivot (last ~60 bars), line from anchor through it; a few later bodies may cross.
- Selection: experiment 44 reproduces Finviz's strongest resistance / support line in 43.7% of window-kinds.
- Strength (kinds 2, 3): still best = session 1 formula, R^2 ~0.59; pixel geometry provably does not determine it (exp. 37).

## Session 3: second collection /src/finviz_samples/new_2026-12-10 (193 new 200-bar windows, 192 with patterns; 20 known tickers with barsCount 100/300/500/1000)

| # | Experiment | Result |
|---|---|---|
| 47 | Same ticker, barsCount 100/300/500/1000 (fetched together) | patterns identical across all four (kinds, coordinates, strength, bounces, status), 20/20 tickers. Requested history does not matter |
| 48 | Which window/range is the pattern frame? | nice_range of the LAST 200 bars of the b1000 file = frame of the late patterns, 20/20. The patternsMinRange/MaxRange FIELD follows the requested bar count (b100 shows the last-100 range) while coordinates stay in the 200-bar frame: a Finviz quirk |
| 49 | Early (b200, ~12:40 UTC) vs late (b100..b1000) snapshots of the same tickers | only bar 199 (today's forming bar) differs in 17/17 same-date tickers; earlier bars identical. Patterns are recomputed on live data, not cached across days |
| 50 | Same-geometry, same-bounce lines across the two snapshots (57) | strength ratio 0.75-1.85 (log std 0.137), direction differs between lines of one ticker; corr with change in last-close gap -0.11, with last-bar range -0.19, with last-bar volume +0.17. Strength reads the current bar, mechanism unknown; small effect next to the cross-line residual (~1.0) |
| 51 | Out-of-sample validation (research/validate.py, rules frozen from sessions 1-2) on the 192 new windows | see table below |
| 52 | The one kind miss out of sample (CGCB, wedge whose lines cross 3 px before x=600) | rule change: reject a pair only if crossed at the later start; converging past the apex at x=600 stays a pattern. 206/206 and 145/145 after the fix |

### Validation: in-sample (287 windows) vs out-of-sample (192 new windows)

| Rule | In-sample | Out-of-sample |
|---|---|---|
| price range (nice_range) | 284/287 = 99.0% | 191/192 = 99.5% |
| x1 = floor(bar*600/199) | 717/717 | 457/457 |
| status kinds 2,3 | 688/717 = 96.0% | 438/457 = 95.8% |
| status kind 1 | 218/221 = 98.6% | 122/125 = 97.6% |
| kinds 4-11: components, sqrt strength, min status | 206/206 each | 145/145 each |
| kinds 4-11: kind from slopes (with exp. 52 fix) | 206/206 | 145/145 |
| sloped anchor y1 = floor(open or close px) | 497/650 = 76.5% | 306/411 = 74.5% |
| bounces kinds 2,3 exact | 518/717 = 72.2% | 298/457 = 65.2% |
| selection: top-1 = Finviz strongest line | 241/552 = 43.7% | 123/361 = 34.1% |
| strength formula, fixed coefficients, R^2 of log strength | 0.590 | 0.540 |
| 53 | Dividend/split adjustment as the cause of unanchored lines (both sets, 1061 sloped lines, research/explore_divadj.py) | rejected. Anchor rate with NO dividend in window 203/278 = 73.0%, start before an ex-date 538/711 = 75.7%, after all ex-dates 62/72 = 86.1%. Applying the adjustment to bars before each ex-date drops "before" lines to 5.6% (removing it: 4.6%); only 7-9 misses become hits. Splits in window: 11/12 anchored. Finviz builds lines on exactly the returned prices |
| 54 | VWAP-like series as line anchors (daily proxies: hlc3, ohlc4, hl2, body mid, rolling VWAP of typical price over 2/3/5/10 bars, window-anchored VWAP; no intraday data), research/explore_vwap.py, both sets | rejected. Unanchored lines (258): start on a series 0-6.6% vs chance (y1 +-3 px) 0-5.8%; a later bar on the line 10-33% vs chance 13-30%. Anchored lines (803) also at chance on every proxy. Volume in strength already rejected (exp. 17: partial corr <= 0.06; exp. 50: last-bar volume corr +0.17 on 57 pairs) |
| 55 | Unanchored lines (258): exact contact with any OHLC price anywhere in the window, incl. before the start (research/explore_unanch.py) | at chance (e.g. >=2 open/close contacts 36% vs 34-38% chance). Anchored lines: 2nd open/close contact 82% vs 49% chance |
| 56 | Unanchored lines as fits: OLS / Theil-Sen / LAD through nearby bodies, +-1.5 px band (explore_unanch2.py) | all at chance (exact endpoints 0-5% vs 1-3.5%). (Anchored lines: LAD tol 3 reproduces 19.7% vs 1%) |
| 57 | Stale geometry: line computed k=1..10 days earlier in that window's frame (exact range for the 20 long-history tickers) (explore_stale.py) | rejected: all shifts at chance; anchored lines 99.7-100% at k=0 only |
| 58 | Parallel copies: unanchored line parallel (within rounding) to an opposite-kind line in the same window (explore_parallel.py) | 50.4% vs 0.8% chance (other window); anchored 2.0%. Same-kind parallel 0% |
| 59 | Offset of parallel line = extreme of body/close/high-low from either start (envelope copy) | no (median error 5-22 px) |
| 60 | Regression channel (LS midline over bars s..199) for the 62 mutually parallel unanchored pairs (explore_regchan.py) | slope can be matched by choosing s, midline misses by 3-20 px: no |
| 61 | Joint parallel LS fit (common slope, two intercepts) through touches (explore_jointfit.py) | no (exact 0-2%, at chance) |
| 62 | Pairs reported as patterns; slope averaging (explore_avgslope.py) | all 62 pairs are reported channels (kind 10: 32, kind 9: 30). Averaging condition o_r/L_r + o_s/L_s = 0 (o = anchor price px - (y1+0.5), L = drawn length) holds within 1 px for 84%, within 2 px for 98% (control 11% / 24%) |
| 63 | Rotation centre of the averaged lines (explore_rotcenter.py): reconstructed original line hits a later body price within 0.5 px | midpoint of the drawn segment 83.4% vs control 67.3%; end x=600 62.0% vs 62.4%; start 36.1% vs 36.1%. Centre = midpoint |
| 64 | Membership of anchored / unanchored sloped lines (explore_rest.py) | unanchored: channel 199, no 2-line pattern 33, wedges/triangles 26. Anchored: channel only 27 (sub-px rotation). Unexplained share of sloped lines falls from 24% (258/1061) to 5.6% (59/1061) |
| 65 | Channel criterion on ORIGINAL (de-averaged) lines (explore_chanthr*.py) | abs slope difference separates channels from wedges/triangles at 97.1% (angle diff same): channels median 0.053 px/px (2.6 deg), others 0.41 (20 deg); cut-off about 0.1-0.13 px/px (5-7 deg). Original channel lines can diverge slightly (width ratio median 1.05) |

### Channel construction (new rule)
Both lines are built as normal anchored lines. If their slopes differ by less than about 0.1 px/px, the pair is a channel (kind 9 up, 10 down, 11 flat), and both lines are rotated about the midpoint of their drawn segment (x1..600) to the average slope. This explains why channel lines start off-price, and why the final channel slopes are identical (exp. 23: max diff 0.016 = rounding).
| 66 | rules.original_lines(): de-average channel lines (midpoint rotation, open/close choice minimising o_r/L_r + o_s/L_s); research/eval_original.py | start on price (original lines) 628/650 = 96.6% and 407/411 = 99.0%, BUT true by construction for channel lines; the evidence is exp. 62. Non-circular: bounces exact 71.8 -> 74.1% (set 1) and 65.2 -> 66.7% (set 2); strength R^2 (fixed coef) 0.587 -> 0.609 and 0.534 -> 0.553. Finviz likely counts touches on the original lines |
| 67 | Horizontal kind 2/3 lines (113) as flattened lines (rotated to slope 0 about the midpoint) (explore_flat.py) | weak: original hits a later body 47.8% vs control 38.1%; start offset median 4.4 px. 50/113 equal the kind 1 level, 32 are in triangles (6/7) or flat channels (11). Treat as levels from the (unsolved) horizontal routine |
| 68 | Remaining unexplained sloped lines after de-averaging | 26/1061 = 2.5% (no pattern 12, wedges/triangles 14) |
| 69 | Strength refit on original lines, cross-set (research/refit_orig.py) | fit set 1 -> test set 2 R^2 0.558; fit set 2 -> test set 1 R^2 0.588. Pooled: log S = 10.709 - 2.519 n + 0.609 sum log(d_k) + 0.342 sum log(1+e_k) - 0.650 log L - 1.333 abs(slope) |
| 70 | Selection (exp. 44 rule) scored against original geometry | set 1 43.1% (drawn 43.7%), set 2 35.5% (drawn 34.1%): no change |

## Session 4: third collection /src/finviz_samples/new_2026-12-10b (299 new tickers, 282 windows with patterns; 20 repeats _t2 ~3 h after the b-files)

| # | Experiment | Result |
|---|---|---|
| 71 | validate.py extended (channel averaging, original-line bounces, pooled strength coefficients; skips _b/_t files) on all three sets, rules frozen | see table below |
| 72 | Three same-day snapshots (t0 morning, t1, t2 = t1 + ~3 h), 187 identical-geometry, same-bounce line pairs (research/explore_t2.py) | only bar 199 changes; strength log-ratio std 0.109; best correlations: change in abs(close gap) -0.26, change in log today's volume +0.20 |
| 73 | F between t1 and t2: open/high/low identical, close +0.005 (~0.2 px), volume x1.9 (explore_t2b.py) | strengths still move -2.3% to +3.4%; kind 1 level and the horizontal support change by the SAME ratio 0.97959 -> a common multiplicative factor for horizontals |
| 74 | Window-level quantity matching the kind 1 ratio (sum/mean/last volume, last close, std, ATR, VWAP) (explore_t2c.py) | none: kind 1 falls as today's volume rises in 6/7 tickers but with inconsistent exponent (-0.01 to -0.06). Today's-bar effect stays unexplained; likely uses data not in the response |
| 75 | Shape kinds 12-17 strength (explore_shapes.py) | small integer grade 1-3 (not a score, not bounces). Grade rises with base-line strength (median 447 / 923 / 1280 for grade 1 / 2 / 3) |
| 76 | Kinds 12-15 vs horizontal kind 2/3 lines (explore_shapes2.py) | 55/55 copy the geometry of a horizontal line: double top 12 / double bottom 13 = horizontal resistance / support with 2 bounces (33/33); multiple top 14 / bottom 15 = 3+ bounces (20/22). Bounces equal base 53/55, status equal 52/55 |
| 77 | Which horizontal lines get a shape (explore_shapes3.py) | necessary: status >= 0 and drawn length <= 400 px (55/55, no misses) but 40 further lines satisfy it without a shape (accuracy 79%; depth-3 tree 82%) |

### Validation over three sets (rules frozen; set 3 never used for fitting)

| Rule | Set 1 | Set 2 | Set 3 |
|---|---|---|---|
| price range | 99.0% | 99.5% | 99.6% |
| x1 = floor(bar*600/199) | 717/717 | 457/457 | 684/684 |
| status kinds 2,3 | 96.0% | 95.8% | 95.9% |
| status kind 1 | 98.6% | 97.6% | 96.9% |
| kinds 4-11 components / sqrt strength / min status / kind | 100% | 100% | 100% |
| channel averaging condition <= 1 px | 85.0% | 81.1% | 91.2% |
| sloped anchor on open/close (drawn lines) | 76.5% | 74.5% | 80.2% |
| bounces exact (original lines) | 74.1% | 66.7% | 65.8% |
| selection top-1 | 43.7% | 34.1% | 36.6% |
| strength, pooled formula (original lines) R^2 | 0.607 | 0.570 | 0.551 |

## Session 5: horizontal levels (kind 1, flat kind 2/3 lines, kinds 12-15), all three sets (761 windows; 542 kind 1 levels, 190 flat kind 2/3 lines)

| # | Experiment | Result |
|---|---|---|
| 78 | Pixel periodicity of levels (research/explore_hz1.py) | kind 1: multiples of 30 px 17.2% (chance 3.3%), of 15 px 27.5% (6.7%), of 5 px 45.9% (20%); flat kind 2/3 lines the same. Gridlines (30 px = range/10) are over-represented |
| 79 | Round prices (explore_hz2.py) | multiple of $5 45.5% (control 5.9%), $1 67.4% (19.6%), $0.5 89.6% (32.2%) |
| 80 | Step scaling (explore_hz3.py) | step / (range/10) clusters at 5/k and 10/k (k = 7..12): the step is the nice_range unit (gridline spacing), not range/10 |
| 81 | Levels vs multiples of the nice_range unit U (explore_hz4.py) | multiple of U/2: 90.8% (control 4.8%); of U: 45.4%; finer fractions add <= 2.5 pts. Rounding the level to the nearest U/2 reproduces y exactly in 90.8%. LEVELS ARE HALF-GRIDLINES |
| 82 | Kind 1 choice among U/2 candidates by touch counts (explore_hz5.py) | best single count (body swings within 6 px) top-1 21.3%; chance ~5% |
| 83 | Pairwise linear ranking on 10 features, grouped 5-fold (explore_hz6.py) | top-1 23.3% |
| 84 | Kind 1 = candidate with best line-style score (touch clusters / pooled strength formula) (explore_hz7.py) | 24.3% at best |
| 85 | Flat kind 2/3 lines: start = first touch? (explore_hz7.py) | no (x1 = first touch <= 22%); body gap at x1 spread -9..+10 px |
| 86 | Flat kind 2/3 lines = lines snapped to the nearest U/2 level (explore_hz8.py) | the start bar's open or close rounds to the level in 84.2% (random bar 6.8%); within half a step 84.7% (6.8%) |
| 87 | Snapping rule check on sloped lines with an identified 2nd point (611) (explore_hz9.py) | both points round to the same U/2 level in only 2.3%; price change < 1 half-step in 4.1%. Consistent with: a line whose two points round to the same half-gridline is drawn flat at that level |
| 88 | Kind 1 = U/2 level whose band (+-U/4) collects the most major swings (explore_hz10/11.py) | body swings of order >= 15 bars, ties by nearest to last close: top-1 205/498 = 41.2% (in tied top 59.2%). K and tie-break chosen on all sets (not out-of-sample) |

### Horizontal rules (new)
- Candidate levels are multiples of half the nice_range unit (half-gridlines). 90.8% of kind 1 and flat kind 2/3 levels sit exactly there.
- Flat support / resistance lines (and, through them, double / multiple tops and bottoms, kinds 12-15) are ordinary lines whose two defining points round to the same half-gridline; the line is drawn flat at that level from the anchor bar.
- Kind 1: best approximation so far = the half-gridline with the most major body swings (extreme for >= 15 bars on both sides), ties to the level nearest the last close: 41.2%.
| 89 | rules.py: nice_unit, half_grid_index, kind1_level (exp. 88 rule), select_line with half-gridline snapping; validate.py extended | per set (1 / 2 / 3): kind 1 on half-gridline 93.7 / 90.4 / 90.8%; kind 1 chosen 40.7 / 35.2 / 36.2%; flat line on half-gridline 85.1 / 84.8 / 92.2%; flat line start bar rounds to its level 88.1 / 71.7 / 88.3% |
| 90 | Selection with snapping (exp. 44 rule + flatten when anchor and second point share a half-gridline) | 43.1 / 34.3 / 36.6% vs 43.7 / 34.1 / 36.6% without: no change |
| 91 | Selection when Finviz's strongest line is flat vs sloped (explore_hz12.py) | flat 27/132 = 20.5%, sloped 528/1309 = 40.3%: the recent-pivot rule rarely produces the flat lines |
| 92 | Levels off the half-gridlines (67) vs canvas coarseness (explore_hz13.py) | canvas spanning >= 8 gridline units: 99-100% on U/2. 5 / 6 / 7 units: 60 / 76 / 87% on U/2; misses sit near the middle between half-gridlines |
| 93 | Level step = nice step for N = 15..40 intervals of hi-lo or canvas range (explore_hz14.py) | best 69% (N=20): worse than U/2 (90.8%) |
| 94 | Off-grid levels inspected (explore_hz15.py) | many at finer round prices (EWTX 48.50, EXTR 21.50, ERX 97.50, FCF 21.75, MCD 285) but no single finer step fits; some not round (APD 272.6-272.8, F 11.26-11.28). Unsolved, coarse canvases only |
| 95 | Flat-line candidates (half-gridline with >= 2 major body swings; research/flat_cands.py, explore_flat2.py), 132 window-kinds whose strongest line is flat | level recall 61-80%, start recall only 30-43% |
| 96 | Start bar of flat lines among bars rounding to the level (explore_flat3.py) | first major swing (order >= 5) whose open/close rounds to the level: 57.4%; first such bar 17.4%; strongest swing 41% |
| 97 | Combined flat + sloped selection (select_combined.py), per set | worse than sloped-only in every variant (best 39.1 / 31.9 / 33.3% vs 43.7 / 34.1 / 36.6%); oracle "either is right" only 45.7 / 36.0 / 39.6%. Flat candidates are not the lever |
| 98 | Fibonacci retracements (23.6/38.2/50/61.8/78.6% of window high-low or close range) vs half-gridline candidates (explore_fib_vol.py) | kind 1 level is the candidate nearest a Fib level 5.0-5.2% (random ~5%); flat lines 1.6-2.6%. Rejected |
| 99 | Volume at line anchors vs comparable major swings (explore_vol2.py, >= 10 comparable swings, n=181) | mild: percentile mean 0.562 (0.5), relative volume median 1.12 vs 1.00, > 2x median volume 12.7% vs 7.4%. Kind 1 level swings: 0.496 (none) |
| 100 | Volume in the selection rule (select_vol.py), per set | anchor volume as tie-break or weight: 38.8 / 27.4 / 31.1% vs baseline 43.7 / 34.1 / 36.6% (worse); 2nd-point volume tie-break: no change. Rejected |

## Session 6 (goal run, started 2026-12-10T19:02Z): line selection via defining pairs

### Exp 101 - structural profile of identified (anchor i, second point j) pairs
885 sloped kind 2/3 lines where the anchor is the start-bar open/close and a unique later body bar j reproduces floor(y2).
| property | share |
|---|---|
| j within last 60 bars | 0.928 |
| j is a swing (order >= 1 both sides) | 0.911 |
| i order >= 10 both sides | 0.852 |
| j order >= 3 both sides | 0.840 |
| j is the extreme of [j, end] | 0.759 |
| no body crosses after j (> 0.5 px) | 0.710 |
| no body crosses between i and j | 0.579 |
| line is the hull tangent on [i, j] | 0.558 |
| j = hull tangent from i (all later bars) | 0.392 |
| i = hull tangent from j (all earlier bars) | 0.386 |
Median j - i = 90 bars; median right order of j = 13. So the line is not a convex-hull tangent: crossings are tolerated.

### Exp 102 - ranking candidate pairs (i order >= 10, j in last 60 with order >= 3)
True pair is in the candidate set for 551/778 window-sides. Top-1 hit among those:
-cross,touch,L 0.387; oi,oj 0.347; oi+oj 0.343; latest confirmed j 0.09; touch,L 0.005.

### Exp 103 - conditional logit as measuring stick (not deliverable)
5-fold CV top-1 0.528 (pooled), 0.552 (set 1 only). Weights (pooled): ln(1+cb) -1.8, ln(1+ca) -0.6, touches +0.7, L/600 +1.6,
ln(1+oi) +0.5, ln(1+oi_left) +0.8, ln(1+oj_right) +1.7, (199-j)/60 -5.2, (j-i)/200 +3.1; slope and oj_left about 0.
Reading: prefer a recent j that is already confirmed on the right, a long line with an old prominent anchor, and few bodies crossing between the two points.

### Exp 104 - linear pair score as deterministic selector (rules.select_line_score)
score = W . [ln(1+cb), ln(1+ca), touches, L/600, ln(1+oi), ln(1+oi_left), ln(1+oj_right), (199-j)/60, (j-i)/200], best pair wins, half-gridline snap kept.
Metric = selected line matches Finviz's strongest shown line of that kind (end to end, all windows).
| selector | set 1 | set 2 | set 3 |
|---|---|---|---|
| exp 44 rule (old best) | 0.437 | 0.341 | 0.366 |
| pair score, pooled weights | 0.471 | 0.432 | 0.426 |
| pair score, weights fit on set 1 only | 0.491 | 0.446 (held out) | 0.420 (held out) |
Held-out gain +6 to +10 points. Still a fitted score, not the exact Finviz rule; the logit ceiling with these features is about 53-55%.

### Exp 105 - predicted strength as selector
Top-1 by predicted strength (pooled formula) among candidate pairs: 0.020; with a crossing filter 0.245. Adding predicted log strength to the pair logit: CV 0.528 -> 0.537. Finviz does not show the line with the highest strength.

### Exp 106 - pivot definition of the anchor
Anchor order >= 10: bodies 0.852, highs/lows 0.590, closes 0.584; bodies with 1 px tie tolerance 0.882, 5 px 0.898. Of the 131 low-order anchors, 87 still have one side >= 20 bars (one-sided pivots, often left order 0 with right order > 100). No hard rule.

### Exp 107-112 - bounce counting variants (1858 kind 2/3 lines, original geometry)
| variant | exact |
|---|---|
| px tol 8-9, merge gap 8 (current) | 0.692-0.694 |
| tolerance in % of price (best 1%) or x ATR (best 0.5) | <= 0.687 |
| excursion merge (cluster ends when the body leaves by R px), best tol 7, signed | 0.700 |
| exact two-point geometry instead of de-averaged line (885 identified) | 0.732 vs 0.729: geometry is not the cause |
| drop a cluster still touching at bar 199 | 0.701 |
| drop single-bar touches farther than t px | <= 0.697 |
| count swing pivots (order k) within tol, merged by 8 bars; best body k=7 tol 10 | 0.710 |
Confusion: the main error is +1 (3 vs 2: 167, 4 vs 3: 99). The extra clusters look like normal ones (median closest approach 3.1 px vs 2.7 px). Bounce counting plateaus at about 70%; the exact Finviz rule is not one of these.

### Exp 113 - how many lines per kind
Per window and kind (2 or 3): 0 lines 81, 1 line 1024, 2 lines 417; never more. With two lines, one starts early (median x1 105; peak at bars 20-29) and one late (median x1 416; often bars 150-179, where single lines almost never start); 288/417 have opposite slope signs; the longer one is the stronger in 296/417.
Pair score (exp 104) rank of the true line: single 0.457 top-1, earlier-of-two 0.475, later-of-two 0.118 (23% not in candidate set). Pair score top-1 matches any shown line 0.496 (vs strongest 0.445).

### Exp 114 - second (short) line as a separate short-window pass
Same score, anchors restricted to i >= start with order capped at the sub-window: best (start 120) matches the later line 0.309. Better than 0.118 but not the mechanism. Pattern (kinds 4-11) membership by slot: single 0.55, earlier 0.41, later 0.61: not the driver either.

### Exp 115 - ZigZag pivots (2-10% on bodies)
2%: i in zigzag 0.94, j 0.87, but i and j are 5+ swings apart in 76%; 10%: i 0.68, j 0.59. Not consecutive-swing lines; order-based pivots describe the pair at least as well.

### Exp 116 - strength vs current-bar features (pooled, 1286 lines with exact bounces, grouped CV)
Base 6-feature formula CV R^2 0.572; + close gap 0.574; + bars since last touch 0.575; + sum touch distance 0.575; all nine extra 0.600. Within same-day snapshot pairs (187 identical lines, 54 pairs): ticker-pair fixed effect explains 0.19 of dlogS, + d|close gap| 0.29 (coef -0.004 per px, not stable: BAC fits, ARCO resistance lines move the other way). Intraday effect stays unexplained.

### Exp 117 - kind 1 conditional logit ceiling (499 windows, U/2 candidates; swing counts at 6 orders, crossings, touches, close distance, grid parity, midline distance)
CV top-1 0.437 vs rule 0.41: the simple major-swing count already captures what these features hold.

### Exp 118 - anatomy of pair-score misses (551 window-sides with the true pair in the set)
hit 291; same i wrong j 80; same j wrong i 103; both differ 77. Wider candidate sets with refitted logit, end-to-end top-1 over 778: (10,3,60) 0.370, (5,3,60) 0.364, (5,1,80) 0.356, (3,1,80) 0.361, (1,1,100) 0.355. The current candidate set is optimal.

### Exp 119 - smoothing before pivot detection
True anchor coverage at order >= 10: raw bodies 0.852 (5.1 candidates per side), SMA3 0.806 (4.7), EMA 0.5 0.686, SMA5 0.592. Smoothing hurts at every order: rejected.

### Exp 120 - pre-window history (20 tickers with 1000 bars)
16/16 true anchors whose left order is capped by the window start are also extremes in the longer history, but so are 89/89 of all such candidates: uninformative.

### Exp 121 - intraday line changes (same-day snapshot pairs, only bar 199 differs; explore_t2sel*.py)
Shown sets identical in 44/54 pairs (kind 1 52/54, kind 2 46/54, kind 3 48/54). The changes are j switches caused by today's bar: MRK resistance keeps anchor bar 124 but j moves from bar 175 to bar 195 once today's close drops below bar 195 (bar 195 becomes a swing with right order 4), even though the new line cuts the older swing at 175 by 17 px. FDX keeps anchor bar 74 and moves j from 175 to 124. So j depends on the right-side confirmation of recent swings, and crossings between i and j are tolerated.

### Exp 122 - j rule: latest confirmed swing (corrects the buggy filter of exp 104's "latest j" rows)
j = latest body swing with left order >= L and right order >= K: best L 15, K 8: 0.560 of 778 window-sides (score pick: 0.568). Recency rank of the true j among swings (L >= 5, K >= 3): 0: 275, 1: 183, 2: 112, 3: 53, missing 157.

### Exp 123 - anchor given the true j (753 pairs with order >= 10 anchors)
earliest anchor (order >= 10) whose line to j has <= 2 bodies crossing by > 3 px between them: 0.645; cb <= 6 0.628; backward tangent 0.580; most extreme price 0.552; max order 0.494; max touches 0.27; logit ceiling 0.684. Over all 885 pairs best grid: tol 8 px max 1 crossing 0.575, tol 5 max 2 0.563.

### Exp 124 - two-step rule (rules.select_line_rule, no fitted weights)
j = latest body swing with >= 15 bars on the left and >= 8 bars on the right not exceeding it; i = earliest body swing with order >= 10 such that at most 2 bodies cross the line i -> j by more than 5 px between them; half-gridline snapping.
| selector (matches Finviz strongest line) | set 1 | set 2 | set 3 |
|---|---|---|---|
| exp 44 rule | 0.437 | 0.341 | 0.366 |
| two-step rule | 0.453 | 0.427 | 0.392 |
| pair score (set 1 weights) | 0.491 | 0.446 | 0.420 |
Parameters (L, K, minA, tol, max_cross) chosen on pooled identified pairs; small grid.

### Exp 125 - the second shown line of a kind (107 two-line windows with both pairs identified)
Same j (fan into one recent swing) 44; chained (later line's anchor = earlier line's j) 37; same i 0. Generators from the two-step line A: chain (first acceptable anchor to j' = A's anchor) matches the other shown line 45/412, fan (latest acceptable anchor to the same j) 33/412; next qualifying swing J[1] 17.7%. When two lines are shown, line A is one of them 64% (single-line windows 44%). Second-line mechanism unresolved.

### Exp 126 - one rule line per qualifying j, then choose (explore_multij.py)
Oracle (any generated line = strongest) 0.457-0.547; best chooser "longest" (j L10 K5) 0.429, latest 0.415, max predicted strength 0.27-0.34. Fallback over j with validity checks (crossings after j, minimum j - i): best 0.357 end-to-end vs 0.356 plain. No gain.

### Exp 127 - gradient boosting as measuring stick for pair selection
HistGradientBoosting over 14 pair features, grouped 5-fold CV top-1 0.539 (logit 0.537, fitted linear score 0.52, best plain rule 0.387) among window-sides with the true pair in the candidate set. The linear pair score sits at the ceiling of what geometric features of the bars explain; the rest of Finviz's choice is driven by something not in these features.

## Final state after session 6 (validate.py, sets 1 / 2 / 3)
Exact (100% or within rounding): canvas mapping and x1 (100/100/100), price range (99.0/99.5/99.6), kinds 4-11 composition, strength sqrt(Sa*Sb), status = min, kind from slopes (100/100/100), barsCount independence.
Near exact: status kinds 2/3 (96.0/95.8/95.9), status kind 1 (98.6/97.6/96.9), kind 1 on half-gridline (93.7/90.4/90.8), channel slope averaging <= 1 px (85.0/81.1/91.2).
Approximate:
- Selection of the strongest kind 2/3 line: pair score 47.1/43.2/42.6 (set-1 weights 49.1/44.6/42.0, held out on 2 and 3); two-step rule without weights 45.3/42.7/39.2; old exp 44 rule 43.7/34.1/36.6. Ceiling with geometric features about 54% conditional.
- Bounces (original lines) 74.1/66.7/65.8; every counting variant plateaus at about 70% pooled.
- Strength R^2 on log strength (pooled formula, original lines) 0.607/0.570/0.551; with current-bar features 0.60 CV pooled.
- Kind 1 choice 40.7/35.2/36.2; logit ceiling 43.7%.
Not solved: the second shown line of a kind, the intraday strength effect, two-line pattern bounces, and which flat lines get kinds 12-15.

## Session 6 continued (goal not met, continuing)

### Exp 128 - bounce counting variants II
Removing the kind 1 change as a common intraday factor makes sloped-line strength changes noisier (residual std 0.20 vs 0.09): no common horizontal factor in general. Bounces: merge by excursion relative to the line's max excursion, best 0.702; counting the line extended before x1 worse (i-20: 0.663); i..j only 0.745 and up to bar 198 0.746 (exact two-point lines).
Ignoring the last bars (pooled 1858 lines): last 0 0.694, 1 0.707, 2 0.716, 3 0.721 (tol 9), 5 0.713, 8 0.691. A touch apparently needs a few later bars to count.
Per set (validate.py, original lines, tol 9, last 3 bars ignored): 0.752 / 0.687 / 0.712 (was 0.741 / 0.667 / 0.658).

### Exp 129 - which flat lines become kinds 12-15 (rules.shape_kind)
190 flat kind 2/3 lines with >= 2 bounces, 55 labelled. Labelled levels sit at the window extreme: level minus most extreme body (highest body top for resistance, lowest body bottom for support) in px, labelled -8.3..15.2 vs others median 51.
Rule: labelled iff that distance <= 16 px and drawn length <= 400 px; kind 12/13 for 2 bounces, 14/15 for 3+. Pooled tp 54, fp 4, fn 1 (0.974); status not needed. Grid-based thresholds (same U/2 level, within U/2, U/4) are worse (0.937-0.968); extreme after x1, or without bar 199, worse.
Per set (presence and kind): 66/67 = 0.985, 43/46 = 0.935, 74/77 = 0.961. Errors: WFC labelled though 70 px from the window extreme (but extreme after its start), FBNC at 15.8 px not labelled, LFST/DXYZ start at the extreme bar and are not labelled, GOOS extreme is today's bar.

### Exp 130 - kind 1 "nearest qualifying level" variants (explore_k1near.py)
Nearest U/2 level to the close with >= N major swings (any side / above / below): best 0.325 (K 10, N >= 2), below the most-swings rule 0.378 (K 15). Swing series for kind 1: bodies 0.378, closes 0.356, high/low or mixed <= 0.32.

### Exp 131 - display thresholds (explore_thresh.py)
Minimum shown strength per kind: kind 1 1010.3, kind 2 101.4, kind 3 97.0 (two sloped supports at 97.0 and 98.4), kinds 4-11 >= 144. Kind 1 histogram is cut hard at 1000 with the highest density right above it; kind 2/3 taper toward 100. So Finviz hides kind 1 levels below 1000 and lines below about 100. The 219 windows without kind 1 presumably have no candidate reaching 1000; presence is only weakly predicted by swing counts (AUC 0.63).

### Exp 132 - second line slots vs anchor extremeness
Anchor is the extreme of [i, end]: single 0.57, earlier 0.53, later 0.43; window extreme 0.43 / 0.40 / 0.22. Not a slot separator.

### Exp 133 - kind 1 strength
Level features (swing counts at orders 3-40 and tolerances 4-15 px, crossings, closes in band, distance to close): linear CV R^2 0.20, GBM 0.06. Line-style touch clusters on either side: 0.15. 111 touch features (body/wick/close, tol 2-15, merge 0-8): GBM -0.01, forward linear 0.16. Window level: corr with log range% -0.27, log ATR% -0.26, mean line strength +0.40. Largest values are T-bill and bond ETFs (BIL 3.8e8, TBLL 2.0e7, SGOV 5.4e6). Kind 1 strength is not a function of the level's geometry in the window: unsolved.

### Exp 134 - line strength vs volatility and touch residuals
Low-volatility tickers also have huge line strengths, but the pixel formula already accounts for them (residual vs log range% corr -0.02). Adding touch residuals (sum/mean log |g|) or candle size in px: CV R^2 0.572 -> 0.581 at best.

### Exp 135 - kind 1 over longer history (18 tickers with 1000 bars)
Most-swings rule over the last 200/300/400/600 bars: 7/7/7/3 of 18 at K 15. Inconclusive (sample too small).

### Exp 136 - strength ranking and 2-bounce lines
Pooled strength formula orders the two shown lines of a kind correctly in 0.753 of 417 windows (longer = stronger 0.710). 2-bounce lines only (696): log d, log(1+e), log L, |slope| CV R^2 0.261, all 17 geometric features 0.387, GBM 0.462; wick touch/cross features add nothing (0.285). Residual correlates with bars since the last touch (-0.17) and end level (-0.12).

### Exp 137 - line extended before x1
Pre-window history (44 lines, 1000-bar tickers): partial corr (ctrl slope, length) of the strength residual with bodies touching or crossing the backward extension in the 50 bars before the window -0.46. In-window version on all 1286 lines: CV R^2 0.572 -> 0.586 (pre10 crossings), 0.590 -> 0.597 for lines with >= 50 bars before x1. Real but small. No line starts at x1 = 0, so lines are not clipped from a longer detection window.

### Exp 138 - kinds 16/17 (head and shoulders top / inverse), 17 + 1 cases (explore_hs*.py)
Points: (x1,y1) left shoulder, (x2,y2) head, (x3,y3) right shoulder, all on body extremes (open or close); the head is also the start of a shown kind 2 (16) or kind 3 (17) line. Head = window's extreme body in 16/18; left shoulder is usually the extreme of everything before it, right shoulder the extreme of everything after it (right order = bars to the end, typically 20-25 bars before the end).
Three consecutive body pivots with order >= 20 (right edge >= 5) and the middle one most extreme: exact triple 11/18. Reporting filter not found: triples exist in 340 non-reported window sides; conjunction prom >= 19 px, depth >= 85, width >= 84 bars, close >= 20 px beyond the right shoulder, right shoulder within 68 bars, keeps 12/13 with 74 false positives. Strength is a grade 1-2. Partial.

### Exp 139 - end-to-end generator (finviz_patterns.detect rewritten, evaluate.py end to end)
detect(open, high, low, close) now outputs Finviz-style records for kinds 1, 2/3, 4-11 and 12-15 from the best rules (pair-score selection, half-gridline
snapping, channel averaging, bounces tol 9 ignoring last 3 bars, exp. 69 strength with the 100 display threshold, exact kinds 4-11 composition, shape rule).
| metric | set 1 | set 2 | set 3 |
|---|---|---|---|
| kind 2/3 presence agrees | 0.955 | 0.922 | 0.927 |
| line = strongest Finviz line | 0.467 | 0.438 | 0.428 |
| line = any Finviz line | 0.504 | 0.496 | 0.479 |
| given match: status | 0.960 | 0.961 | 0.945 |
| given match: bounces | 0.813 | 0.788 | 0.775 |
| given match: x1 and y2 within 1 px | 0.669 | 0.648 | 0.613 |
| given match: strength within x2 (median abs log err 0.67, bias -0.15) | 0.518 | 0.514 | 0.502 |
| kind 1 exact | 0.407 | 0.352 | 0.362 |
| kinds 4-11 presence agrees | 0.571 | 0.625 | 0.638 |
| both present: same kind | 0.613 | 0.640 | 0.537 |
| kinds 12-15 identical set | 0.930 | 0.927 | 0.908 |
Synthetic tests updated (7 pass). README rewritten with the current algorithm.

### Exp 140 - strength units and functional form
Excursions in px (CV R^2 0.572) beat % of price (0.554) and ATR multiples (0.571); slope in % per canvas 0.542. Sum-of-segments form log sum_k d_k^a (1+e_k)^b: 0.552; product + log sum: 0.572. The log-linear pixel form stays best.

### Exp 141 - strength ceiling from the raw distance profile
GBM on the body-to-line distance profile (40 points), 10 segment minima, length, slope and Finviz's bounces, all 1858 lines, grouped CV: R^2 0.62. Same ceiling as hand features (0.63): the unexplained part of strength is not in the bodies around the line.

### Exp 142 - strength residual by capture date
Mean residual 0.10 (day 1, 187 lines) vs -0.05 (day 2, 1097 lines), sd about 1.0: no date factor.

### Exp 143 - second line of a kind via suppression or a short-scale pass (247 two-line windows whose first line matched)
Non-maximum suppression over pair-score candidates, "similar" = x1 within 60 px 0.271, same anchor 0.259, y2 within 20 px 0.259, geometric 0.219, same j 0.150. Second pass with small orders and anchors after the first line's anchor: best 0.279 (recent 20). Not the mechanism.

### Exp 144 - bounce confirmation and bounce ceiling
Touch counted only if price moves >= R px away within N bars: best 0.706 (R 8, N 3), below "ignore last 3 bars" (0.721). GBM over 40 counting variants (tol 4-12, merge 3/8, skip 0-10 last bars): CV 0.738 vs best single variant 0.715. About a quarter of Finviz's bounce counts are not reproducible from body distances to the line.

### Exp 145 - kind 1 strength vs a flat line at the same level (83 pairs)
corr log S1 vs log S_flat 0.634; log ratio quantiles 10/50/90%: -0.67 / 0.50 / 2.96. Line formula applied to kind 1 with touches from both sides over the full width (L = 600): corr 0.23-0.30 for all side and tolerance variants. log(S1/S_flat) from touches before the flat line's start, length ratio, crossings: in-sample R^2 0.30 at most. Kind 1 strength is not a line strength over a longer span.

### Exp 146 - bounces of kinds 4-11 = alternation runs (explore_k411b*.py)
Two-line bounces B are always >= 3; (2, 2) components always give 3, so B is not a function of the component counts (best formula max(3, ceil mean) 0.67).
Rule: collect the touch bars of both (original) lines, keep those from the later line's start onward, ignore the last 2 bars, sort by time,
merge consecutive touches on the same line into one run, B = max(3, number of runs). A bounce of a pattern is a move from one line to the other.
| touches used | set 1 | set 2 | set 3 |
|---|---|---|---|
| my touches (tol 8, merge 8), all patterns | 167/206 = 0.811 | 119/145 = 0.821 | 156/200 = 0.780 |
| patterns whose component touch counts I reproduce (268) | 0.910 pooled | | |
| old: max(3, ceil mean of Finviz counts) | 0.680 | 0.655 | 0.670 |
End cut-off: 0 bars 0.896, 2 bars 0.910, 5 bars 0.881 (268 clean patterns). Counting from the earlier line's last touch before the later start: 0.04.
Wired into finviz_patterns.detect (end to end, same two lines as Finviz: 30/32 bounces) and validate.py.

### Exp 147 - which valid line pairs become kinds 4-11 (explore_k411pres*.py)
Of all shown resistance x support pairs: 551 valid and reported, 302 valid but not reported, 284 diverging (never reported), 0 crossed.
Channels are almost always reported (9: 60/63, 10: 110/115), symmetric triangles (8) less than half (103/231).
Alternation runs (exp 146, from the later start, no end cut-off): reported pairs have runs 1/2/3/4/5+ = 5/20/290/145/91, unreported 17/160/100/20/5. runs >= 3 alone: 0.824.
Within runs == 3, a depth-2 tree splits on the start gap (<= 81 bars: reported) and then on the earlier line's touches before the later start (>= 2: reported); CV 0.877 vs 0.777 depth 1.
Rule: reported iff runs >= 3 and (start gap <= 80 bars or the earlier line has >= 2 touches before the later start). Pooled 0.885 (gap 70: 0.887, 60: 0.859, 100: 0.850). Counting from earlier than the later start makes it worse.
Per set (validate.py, Finviz's lines): 291/331 = 0.879, 198/219 = 0.904, 266/303 = 0.878.
End to end (evaluate.py, my lines): kinds 4-11 presence agreement 0.571 -> 0.690, 0.625 -> 0.656, 0.638 -> 0.663; same kind when both present 0.725 / 0.873 / 0.663.
Reading: a two-line pattern needs price to have travelled between the lines at least three times since both exist.

### Exp 148 - single-line bounces separated by opposite-line touches
Own touches counted as separate bounces only when a touch of the opposite shown line lies between: 0.460 vs baseline 0.689 (1758 lines). Single-line bounces do not use the other line.

### Exp 149 - selection misses and chains
Inspection of misses shows chain cases where Finviz takes the later segment (anchor = my second point). Moving forward along the chain when the next segment scores within delta of the best: delta 0 0.445 (no change), 0.5 0.437, 1 0.427, 2 0.396. The long segment is right as often as the later one: no rule.

### Exp 150 - grade (strength 1-3) of kinds 12-15 (46 shapes with >= 2 touch clusters; explore_grade.py)
Not monotone in base-line strength. Medians by grade 1/2/3 (n 2/13/31): trough depth between first and last touch 160/148/72 px; last close distance from the level 181/84/46 px.
Depth in px separates best: <= 116 px all grade 3 except 2; deeper mostly 2 (two grade-1 at 157/163 px). Rule grade = 3 if depth <= 120 px else 2: 37/46 = 0.80. Depth in % of price separates worse.

### Exp 151 - status misses (76 of 1858)
Misses cluster at the band edges (distance 9-15 px and 45-61 px): rounding noise. Bands in other units, best grid: px 0.962, % of price 0.689, ATR14 0.840, ATR200 0.864. Status is pixel-based.

### Exp 152 - kind 1 level vs points of the shown lines (542 windows)
Half-gridline rounding of a shown line's anchor equals the kind 1 level 0.410 (about 3 lines over about 16 levels: chance about 0.19); end y2 0.295; flat line at the level 0.153; identified second point 0.146; last close 0.085; any 0.568. Related (anchors are major swings) but kind 1 is not composed from the shown lines.

### Exp 153 - kind 1 as the strongest flat candidate
Flat candidates from pairs of major body swings rounding to the same half-gridline, scored with the line strength formula from the earlier swing: best 0.319 (order >= 10), below the most-swings rule 0.378.

### Exp 154 - head and shoulders (16/17) from the shown lines (explore_hs6-9.py)
17 of 18 H&S have a shown kind 2/3 line starting at the head (BIZD has none). The right shoulder is that line's second touch in 10 of 17 (within 2 px); in the rest it lies 4-35 px off the line.
Every such line's anchor is the window extreme on both sides and sits at bars 104-148, so candidates = shown lines whose anchor is the window extreme at bar 100-150: 170 lines, 17 with H&S (recall 1.00, precision 0.10).
Further filters (right shoulder >= 20 px below the head, a left shoulder below the head, shoulder gaps, bounces <= 3) remove false positives only down to 128 lines with all 17 kept.
Shape features within the 170 candidates (shoulder symmetry, shoulder heights over the neckline, neckline tilt, time symmetry, last close, strength): H&S has more symmetric shoulders (median 28 vs 43 px) and a level neckline (21 vs 63 px), but with heavy overlap.
Measuring stick: gradient boosting (CV) on these features ranks 3 of 17 into its top 17. Reporting among the candidates cannot be explained from these features; the shoulders are probably chosen with a pivot definition I have not found.
Best rule kept: candidate set above (recall 17/17, precision 17/170). Not wired into detect.

### Exp 155 - second line of a kind (explore_second1-3.py)
417 of 1522 window-kinds show two lines. In the 107 two-line cases with both pairs identified: the two lines never share the anchor (0/107); they share the second point in 44; in 24 the weaker line starts at the stronger line's second point (chain). Strength ratio stronger/weaker: median 3.7 (p10 1.45, p90 42).
Given Finviz's first line, the weaker line is the best-scoring exp-101 candidate with a different anchor and an end more than 8 px away in 36 of 74 (0.49; same as the first-line conditional rate). Any distance 4-12 px gives 35-36; requiring a different second point too gives 16.
Presence of a second line: predicting it from my second candidate's strength (thresholds 100-1500), the score gap to the first, or the strength ratio is always worse than "never" (0.726). Gradient boosting on (first strength, second strength, score gap) gets 0.719 CV. Whether a second line is shown is not explained by these quantities; detect keeps emitting one line per kind.

### Exp 156 - strength vs history before the window, all 1000-bar files (explore_prewin3-4.py, 55 lines)
Exp 37's identical-geometry horizontals (TQQQ, F, BAC, FDX supports): bars back to the first crossing of the backward-extended level 168 / 135 / 135 / 15, strengths 362 / 1314 / 915 / 685. Not monotone.
On all 55 lines with long history, the strength residual (exp 69 formula) vs the clean backward length correlates 0.21 (log 0.31), and vs crossings in the 50 bars before the window -0.30. Touches in the clean backward segment: 0.03. A small real effect (residual variance about 9%); it can't explain exp 37 and needs history the window does not include.

### Exp 157 - strength vs relative volume at the touches (explore_relvol.py, 1823 lines)
Residual vs sum / mean of log(volume at touch / window mean volume): +0.08 / +0.10. Mean volume, today's relative volume, the line's share of window volume and anchor volume: all |corr| <= 0.04. Volume is not the hidden part of strength.

### Exp 158 - is the unexplained part of strength per window or per line? (explore_fe.py)
Window fixed effects (694 windows with >= 2 lines, 1757 lines): within-window refit R^2 0.526 (pooled 0.475 with the same 6 terms). The within-window share of residual variance is 0.56. Independent per-line noise alone would give 0.61, so window-level factors (today's bar, ticker, price level, volume) carry only about 8% of the residual. The hidden input is per line.

### Exp 159 - strength residual vs selection-stage features (explore_spair.py, 879 identified pairs)
Correlations with the exp 69 residual: crossings after j -0.21, sum of |touch distance| -0.22, anchor left order +0.18, others |r| <= 0.08. All 11 together explain 0.118 of the residual (in-sample), the same gain as the earlier "nine extra" terms (CV R^2 0.57 -> 0.60). Within the measured ceiling.

### Exp 160 - candidate recall and anchor relaxation (explore_recall*.py)
609/885 identified Finviz pairs are exp-101 candidates (0.69). Misses: 131 anchors with min order < 10 (95 of them only the left order < 10), 64 second points older than 60 bars, 135 second points that are not swings (47 with left order 0).
Relaxing the anchor to right order >= 10 and left order >= L: strongest-line hit L=10 0.445, 7 0.441, 5 0.443, 0 0.443. More recall brings in as many confusers: no gain.

### Exp 161 - lines are built through integer pixel points (explore_logscale.py, explore_jseries*.py, explore_jnear.py, explore_jround*.py, explore_px*.py)
Log-price construction is worse than linear (some consistent body j: 967 vs 1181 of 1628 anchored sloped lines). Lines with no exact body j (447) are not a special subset (rank, bounces, pattern membership all about 27%), but 84% of them have a body j within 1.5 px of y2 (random offset 34%).
Building the line through (floor X, floor body y) of anchor and second point and flooring the extrapolated y at x=600 (1238 non-channel sloped lines whose y1 = floor(anchor body)):
floor x, floor y: some j 0.913, unique j 0.750; exact x, floor y 0.736; floor x, exact y 0.580; exact 0.556; round variants 0.48-0.69. Chance (y2 shifted by 7-15 px) 0.17-0.20.
So Finviz rasterises both defining points to integer pixels before extrapolating. The 108 remaining lines: 22 fit a high, 12 a low.
With this identification: 1130 pairs (was 885), candidate recall 0.726 (was 0.69). Refit conditional logit on these labels: conditional 0.495, end to end 0.375 (exact-pixel labels 0.523 / 0.370). Selection does not improve.
detect now draws sloped lines through the floored points: strongest line 0.467 -> 0.469, 0.438 -> 0.443, 0.428 -> 0.432; status given match 0.960/0.961/0.945 -> 0.961/0.962/0.957; exact x1,y2 given match 0.669/0.648/0.613 -> 0.664/0.676/0.622.

### Exp 162 - exact pixels of channel lines (explore_chanpx*.py, 170 kind 9/10 pairs)
Originals through floored pixel points, slopes averaged, rotated about the midpoint of x1..600: both lines' y1 and y2 within 1 px for 156/170, within 2 px 167/170, but exact (floor) only 2/170. Round / ceil / integer-midpoint variants: at most 28/170.
Drawn channel lines are not exactly parallel: only 110/170 admit one common slope given flooring of y1, y2. The mean (56), mean angle (60), length-weighted (44) and inverse-length-weighted (33) averages are each feasible in only some pairs.
The midpoint-rotation model is right to about 1 px; the exact arithmetic is not recovered (it has no visible effect).

### Exp 163 - kind 1 level vs volume-at-price profile (explore_k1vp.py, 498 levels on half-gridlines)
Profiles over half-gridline bins (volume or bar count, spread over high-low, body or close; full window or last 100 bars). Top-1 of the most-populated bin 0.052-0.078, of the least-populated 0.004-0.058, chance 0.060, top-3 0.26-0.28. The swing rule gets 0.412 on the same set. Kind 1 is not a volume profile node (no POC or HVN/LVN).

### Exp 164 - swing orders on integer pixel rows (explore_floororder.py, explore_k1px.py)
Orders measured on floor(body px), with ties not exceeding: identified pairs (exp 161) with anchor order >= 10 968 -> 996 of 1130, second point order >= 3 1031 -> 1066, both 886 -> 943. Pixel rows fit Finviz's swing test better.
In detect (weights unchanged): strongest line 0.469/0.443/0.432 -> 0.464/0.446/0.436 (pooled 647 = 647), kinds 4-11 presence 0.690/0.656/0.663 -> 0.686/0.672/0.670. Neutral; kept for consistency with exp 161.
Kind 1 with pixel orders: K 10/15/20 0.360/0.352/0.338 vs price 0.352/0.378/0.367. Kind 1 swings stay in price space.

### Exp 165 - held-out fourth collection (/src/finviz_samples/new_2026-12-10c, partial copy: 231 files, 22 error placeholders, 209 usable windows; not used for any fitting)
research/hz_common.py knows it as set 4 (FV_SETS=4); the default stays 1,2,3.
evaluate.py (detect end to end): price range 0.995; kind 2/3 presence 0.952; strongest line 0.474; one of Finviz's lines 0.501; given a match status 0.945, bounces 0.735, x1 and y2 within 1 px 0.545, strength within x2 0.455 (median abs log error 0.78); kind 1 0.371; kinds 4-11 presence 0.679, same kind 0.663, same-two-lines bounces 21/23; kinds 12-15 0.919.
validate.py (Finviz's own lines): status 2/3 0.943, kind 1 status 0.979; kinds 4-11 composition, strength sqrt and status min 156/156, kind from slopes 155/156, alternation bounces 0.827, reported-or-not 0.876; kind 1 on half-gridline 0.943, chosen 0.371; bounces (exp 128) 0.686; selection pair score 0.469 (set-1 weights 0.489, two-step rule 0.404); kinds 12-15 0.946; channel averaging within 1 px 0.745; strength formula R^2 0.387 (pooled refit 0.431).
Pixel-point construction (exp 161): a body j reproduces y2 for 293/326 = 0.899 (chance 0.15-0.22).
H&S candidates (exp 154): shown lines anchored at the window extreme at bars 100-150: 45, containing 3/3 H&S.
Out of sample, every structural rule holds at its in-sample level. Selection holds (0.47) and strength drops (R^2 0.57 -> 0.39-0.43).

### Exp 166 - strength and bounces on pixel geometry (explore_spx.py, explore_bpx.py)
Strength (5 terms, sets 1-4, 1411 lines): CV R^2 0.484 on exact geometry vs 0.489 with the line through floored points and floored bodies.
Bounces (1130 pixel-identified lines, grid tol 6-11, merge 5/8/10, skip 0/2/3/5): best exact 0.750, pixel 0.750, pixel with integer line 0.750 (all tol 7, merge 8, skip 3). Integer pixels do not explain the leftover in strength or bounces.

### Exp 167 - is selection made on yesterday's data? (explore_stalesel.py, 1130 pixel-identified pairs)
Pair score run on the window truncated by k bars (same frame), exact (i, j) match: k 0 0.316, 1 0.316, 2 0.303, 3 0.305, 5 0.291, 10 0.258. Selection uses today's bars (no lag or persistence).

### Exp 168 - is the shown line the argmax of strength? (explore_argmaxS.py, 623 strongest lines)
Among all exp-101 candidates, Finviz's strongest line has the highest predicted strength (exp 69 formula) in 3.2% of windows; 431/623 rank 10 or lower. Its strength residual barely depends on that rank (rank 0: -0.32, 1-2: -0.13, 3-9: -0.06, 10+: +0.03).
So candidates are not ranked by the strength score. Selection comes first and strength is scored afterwards; the hidden part of strength is not what decides the selection.

### Exp 169 - pivot votes in the pair score (explore_px2.py EXTRA=1, explore_px3.py)
Extra features: later pivots (order >= 3/5/10) within 3/6 px of the line, later pivots crossing it, earlier pivots crossing the backward line. 5-fold CV on sets 1-3: conditional 0.523 -> 0.544, end to end 0.370 -> 0.386.
Fit on sets 1-3 and tested on held-out set 4: base 14 features 0.577 conditional (0.391 end to end), with pivot votes 0.547 (0.371). The CV gain does not hold out of sample: rejected.

### Exp 170 - which windows show a kind 1 level (explore_k1pres.py, sets 1-4, 970 windows, 70.3% with kind 1)
Means with / without kind 1: most major swings on one half-gridline (order 15) 2.19 / 1.77, (order 5) 4.98 / 4.63; flat kind 2/3 lines 0.32 / 0.10; volatility, trend, span in grid units and line count about equal.
Gradient boosting: 0.715 CV vs 0.703 always-yes. Presence (strength >= 1000) cannot be predicted from these features. Kind 1 strength stays unexplained.

### Exp 171 - strength with calendar time and earnings events (explore_sdates.py, sets 1-4, 2305 lines)
5-term strength fit CV R^2: touch spacing in px 0.453, in calendar days 0.451; with earnings events in the line span and touches within 3 days of earnings 0.456. Strength uses neither calendar time nor earnings dates.

### Exp 172 - wick crossings in the pair score (explore_px3.py EXTRA=2)
Wick (high for resistance, low for support) crossings between i and j (> 3 px, > 8 px) and after j, added to the 14 base features, fit on sets 1-3: set 4 conditional 0.569 vs base 0.577. Rejected: selection counts body crossings only.

### Exp 173 - where anchors and second points sit (explore_ihist.py, sets 1-4, pixel-identified pairs)
Anchor bars spread over 0-160 (few after 160). Second points pile up on a few bars: 13 bars before the end 254 of 1442, 10 bars 104, 24 bars 115, 12 bars 51. The same spikes appear in all four sets, which were fetched on the same day.
These are market-wide swing dates (all windows share the calendar), not part of the algorithm. Caveat for every measurement here: windows are cross-sectionally correlated, so the effective sample is smaller than the window count.
Check (explore_mktj.py, 1101 strongest lines): my pair score picks those dates as often as Finviz does (j 13 / 10 / 24 bars back: mine 195 / 84 / 99, Finviz 169 / 80 / 96). The market calendar is not a hidden input to selection.

### Exp 174 - strength residual vs line context (explore_sctx.py, explore_sstat.py, sets 1-4, 2305 lines)
Residual of the fixed exp 69 formula by context: lines in a kinds 4-11 pattern -0.17 vs -0.28; in a shape (12-15) +0.02 vs -0.23; window with kind 1 -0.16 vs -0.38; two lines of the kind -0.32 vs -0.14; by status -2..+2: -1.00 / -0.71 / -0.56 / 0.00 / -0.19.
Status looks strong, but after a refit it is absorbed by the base terms. Adding the close distance on each side, the broken flag, bars beyond the line, the trailing run beyond it and crossings after the last touch to the 5-term model (fit on sets 1-3): train R^2 0.473 -> 0.504, held-out set 4 0.422 -> 0.424. No gain.

## State at 2026-12-10T20:50Z (after exp 174)
Solved (exact or within rounding): canvas and price range (99.5%); x mapping (100%); lines through integer pixel points of two body bars (90-91% reproduce y2 exactly, in and out of sample); half-gridline snapping of flat lines; channel slope averaging (within 1 px); status bands in px (95-96%); display thresholds (lines >= 100, kind 1 >= 1000); kinds 4-11 composition, strength, status and kind (99-100%); kinds 4-11 bounces (78-83%) and reporting (88-90%); kinds 12-15 (90-98%).
At measured ceilings: line choice (conditional about 54-58%, end to end 43-47%); bounces of single lines (about 75% vs ceiling 74-75%); strength (R^2 0.45-0.57 in sample, 0.39-0.43 held out, ceiling about 0.62); kind 1 choice (about 38% vs 44%).
Unsolved, with negative measuring sticks: whether a second line of a kind is shown (GBM no better than "never"); kind 1 presence and strength (GBM no better than "always"); H&S reporting (candidate set has recall 1.0, precision 0.10); the per-line hidden part of strength (not volume, dates, earnings, pre-window history beyond about 9%, wicks, context or status).

### Exp 175 - selection ceiling re-measured with set 4 (explore_pairs2.py + explore_pairs_gbm.py, FV_SETS=1,2,3,4)
688 window-sides where the exact-pixel identified pair is a candidate: grouped-CV gradient boosting top-1 0.555 (sets 1-3: 0.54). More data does not raise the ceiling, so the selection plateau is not a sample-size effect.

### Exp 176 - joint selection of resistance and support (explore_joint.py, oracle)
Given Finviz's strongest line of the other kind, the true line forms a valid (non-crossing, non-diverging) pair with it in 0.757 of 445 cases, the average candidate in 0.738. Adding a bonus for valid pairs to the exp-101 score: beta 0 248, 0.5 244, 1 240, 2 232, 4 215 hits. The two kinds are selected independently.

### Exp 177 - selection by flat vs sloped, and the user's round-number hypothesis (explore_flatsel.py, explore_round1-3.py, sets 1-4)
Detect vs Finviz's strongest line: Finviz sloped 1667 (detect sloped 1616, hits 777 = 0.48; detect flat 41, hits 0); Finviz flat 173 (detect flat 42, hits 30 = 0.71; detect sloped 125, hits 29). Flat lines are missed mostly because a sloped candidate wins.
Hypothesis (user): Finviz counts touches of a round-number level, and with one or more touches the horizontal R/S line starts or ends there.
(a) Which "round number": share of levels (floor-pixel row) containing a multiple, kind 1 / flat 2-3 (chance in brackets): U/2 0.924 / 0.858 (0.05), U 0.443 / 0.451 (0.03), whole dollars 0.688 / 0.667 (0.20), $0.5 0.908 / 0.878 (0.31-0.33), $5 0.449 / 0.398 (0.04-0.05), $10 0.257 / 0.232 (0.02), price decade/10 0.579 / 0.589 (0.08). Half the gridline unit is the round number. Full gridlines are no more preferred than half ones, and whole-dollar or decade levels are less specific than the grid.
(b) Touch counts at half-gridline levels on the intact side (not broken by > 6 bodies), predicting whether Finviz's strongest line is flat (173 of 1840): flat mean 2.03 vs sloped 1.42 clusters (tol 9). Thresholds: >= 2 recall 0.65 precision 0.15; >= 3 0.29 / 0.30; >= 4 0.11 / 0.42. Counting only major swings (order >= 10, within 6 px): >= 2 0.25 / 0.24. Touch counts at round levels do not decide when a horizontal line is shown.
(c) Start of flat lines (246): first touch after the last body break of the level (break > 3 px, touch <= 9 px) = start bar 0.301, within 2 bars 0.553. Start bar is a major swing (order >= 10) 0.776, order >= 5 0.915. 61% of flat lines are crossed by a body after their start. The start is the anchor swing, not the first touch of the round level.

### Exp 178 - how flat lines are snapped (explore_flat2-4.py, sets 1-4)
Of 173 windows whose strongest line is flat, only 78 have that flat line among the exp-101 candidates (anchor and j rounding to the same half-gridline); when present it ranks top in 37 (median rank 1).
On-grid flat lines (212): round(anchor) = level 0.769; floor or ceil of the anchor in U/2 units 0.986; some recent swing j with round(mean(anchor, j)) = level 0.925; both round to the level 0.651. The anchor is above or below the level about equally (0.481 more extreme); offset -0.72..+0.64 U/2 (5-95%).
Mean-level snapping (flat if |price_i - price_j| <= t * U/2, level = round of the mean), strongest-line hits of 1840 (flat+sloped): same-level rule 836; t 0.3 837; 0.5 832; 0.75 821; 1.0 808. Flat hits rise (30 -> 48 at t 1.0) but sloped hits fall more. No net gain; the same-level rule stays.

### Exp 179 - flat candidates from the anchor's two adjacent half-gridlines (explore_flat5.py, oracle: line known to be flat)
Candidates (anchor order >= 10, level = floor or ceil of the anchor in U/2 units) contain Finviz's flat line in 121/173. Choice among them: longest with <= 2 crossings 61, fewest crossings 54, touches - 0.5 log crossings 45, most touches 24, latest touch 20, nearest level 24. Even knowing the line is flat, this does not beat the current detect (59 of 173 flat lines matched).

### Exp 180 - pivot series and per-j construction (explore_pivdef.py, explore_perj.py, sets 1-4)
Anchor recall (order >= 10) and candidates per side: floored body 0.876 / 6.3, body 0.848 / 5.8, wick 0.592 / 5.8, close 0.571 / 5.8, body midpoint 0.597 / 5.5. Pivots are found on bodies in integer pixel rows.
One candidate per recent swing j (earliest anchor with <= c crossings between), then ranked (1840 window-kinds, strongest-line hit): by pair score c 4 0.443, 2 0.442, 1 0.429, 0 0.392; by touches 0.22-0.23; latest j 0.18; longest 0.18. Full pair-score search 0.450. Restricting to per-j earliest anchors loses a little.

### Exp 181 - held-out strength ceiling (explore_sgbm4.py, fit on sets 1-3, R^2 on set 4)
5-term linear (exp 69 form, refit) 0.422; linear on 36 features (5 terms, anchor orders, crossings, sum |touch gap|, close gap, flat, side, max/min spacing, max excursion, anchor bar, 20-segment minimum-gap profile) 0.475; gradient boosting on the same 0.534.
Permutation importance (set 4): sum log(1+e) 0.30, slope 0.13, sum log d 0.12, anchor left order 0.04, min gap in bars 180-189 0.03, the rest <= 0.024 each. GBM on subsets: 5 terms 0.402, + spacing/excursion extremes 0.441, + crossings/close/anchor order 0.468.
The extra explainable variance (about 0.06-0.11) is spread thinly over many features, with no compact term to add. The exp 69 formula stays as the deliverable.

### Exp 182 - functional form of the excursion term (explore_sform.py, fit sets 1-3, set 4 R^2)
sum log(1+e) 0.422; log(e+c) for c 0.3/3/10/30: 0.423/0.422/0.421/0.419; sum sqrt(e) 0.415; log(1+e*d) 0.422; area under the gap profile (+/- with log1p e) 0.408/0.420; per-gap area 0.425; extremes added 0.417. The form is flat around sum log(1+e); nothing better.

### Exp 183 - touch band for strength (explore_stol.py, explore_sfit.py; fit sets 1-3, R^2 on set 4)
Exp 69 form with touch clusters at tol t px and merge gap g bars: t 9 g 8 (old) 0.422; t 9 g 3 0.447; t 10 g 3 0.460 (best; t 10 g 2/4 0.439/0.452; t 8 g 3 0.430; t 11 g 3 0.420; t 3-5 0.33-0.38; t 12-15 0.24-0.40). Strength counts touches in a wider band with a shorter merge gap than the bounce count (tol 9, merge 8).
Refit on sets 1-3: log S = 10.401 - 2.466 n + 0.578 sum log d + 0.273 sum log(1+e) - 0.528 log L - 1.440 |slope| (on all four sets: 10.443, -2.495, 0.587, 0.268, -0.531, -1.443).
In detect: strength within x2 given a match 0.520/0.544/0.516/0.455 -> 0.523/0.560/0.552/0.483 (sets 1/2/3/4), set 4 median abs log error 0.784 -> 0.723; strongest line 0.464/0.446/0.436/0.474 -> 0.464/0.449/0.438/0.476 (via the 100 display threshold).

### Exp 184 - touch representative and tail segment in strength (explore_srep.py, explore_stail.py; tol 10, merge 3; set 4 R^2)
Representative bar of a touch cluster: closest 0.460, first 0.461, last 0.444, most extreme 0.456, least extreme 0.450, middle 0.457. Tail after the last touch (log length, log1p max excursion): 0.462 (train 0.478 -> 0.496), length only 0.459. No held-out gain; exp 183 form kept.

### Exp 185 - bounce tolerance re-tuned on four sets (explore_bpx.py, 1442 pixel-identified lines)
Grid tol 6-10 px, merge 2-12 bars, skip 2-3: best tol 7, merge 8, skip 3 0.746 (tol 9: 0.735; tol 8: 0.741).
detect with tol 7: bounces given a match 0.809/0.775/0.771/0.735 -> 0.812/0.786/0.799/0.756 (sets 1/2/3/4); kinds 12-15 unchanged within one window per set.

### Exp 186 - touch band for kinds 4-11 bounces and reporting (explore_k411tol.py, sets 1-4, 1078 valid pairs, 707 reported)
Alternation-run bounces: tol 7 0.815, 8 (current) 0.808, 9 0.809 (merge 8). Reporting: tol 8 merge 5 0.888 vs current 0.883. Differences under 1 point; settings unchanged.

### Exp 187 - head and shoulders points: shoulders are prefix / suffix extremes (explore_hs10-13.py, sets 1-4, 21 H&S: 20 kind 16, 1 kind 17)
Points (x1, x2, x3 = left shoulder, head, right shoulder; x4 = 0, bounces 0, strength a grade 1-3). Left shoulder: its left order reaches the window start in 19/21, i.e. it is the most extreme body of everything before it, with right order 10-77. Right shoulder: its right order reaches the last bar in 19/21 (most extreme of everything after it), with left order 13-58. The head is the extreme between them, at bars 104-148. Right shoulders sit at bars 171-178 in 16/21, the same market-wide swing date as exp 173.
Rule search: H = window extreme at bars 100-150, LS = prefix extreme with right order >= R1, RS = suffix extreme with left order >= L2: best R1 = L2 = 20, tp 17 fp 184 fn 4, all three points exact in 10/17.
Among the 405 triples (R1 10, L2 9, H 90-160; 18 positive), shoulder symmetry, neckline tilt, time symmetry, shoulder heights, orders and end distance overlap. Gradient boosting (CV) puts 3 positives in its top 18. The geometry of H&S points is now described exactly, but whether a triple is reported is not explained.
Adding "a shown kind 2/3 line starts at the head" (explore_hs14.py): R1 20, L2 20: tp 16 fp 139 fn 5; R1 5, L2 5: tp 18 fp 196 fn 3. Precision stays about 0.1.

### Exp 188 - do kind 2/3 lines depend on the kind 1 level? (explore_k1avoid.py, explore_k1bonus.py, sets 1-4)
Where detect and Finviz disagree (712): Finviz's line ends within 8 px of the kind 1 level in 0.145 (mine 0.096); it is a flat line at the kind 1 level in 0.081 (mine 0.014).
Score bonus for candidates at the kind 1 level, strongest-line hits of 1840: oracle level (Finviz's kind 1) best 0.4516 vs 0.4500 without; my kind 1 level best 0.4505. No dependency worth using.

### Exp 189 - kind 1 vs level-crossing features (explore_k1cands.py, sets 1-4, 630 levels on grid, about 17 half-gridlines per window)
True level vs other half-gridlines (medians): bodies straddling 6 vs 4, close side changes 7 vs 4, distance to last close 3.1 vs 4.8 U/2, distance to window middle 3 vs 4 U/2. Top-1 by side changes 0.048, straddling bodies 0.048, nearest to close 0.083, nearest to middle 0.092 (chance about 0.06). The swing-count rule (0.38-0.41) is far better; kind 1 is not a "most crossed" level.

### Exp 190 - kind 1 swing-rule variants (explore_k1var.py, sets 1-4, 682 windows)
Swings counted with min order >= 15 (current) 0.377; letting the window edge count as confirmation 0.349-0.362; sqrt / log / linear order weights 0.261-0.365; L + R >= 40 0.327; recent half double weight 0.339. The current rule stays.

### Exp 191 - complete fourth collection as held-out set (564 usable windows; 561 with patterns; 352 of them never seen before = "fresh", research set 5)
The first 209 windows of collection 4 (exp 165) were used to choose the strength touch band (exp 183) and, together with sets 1-3, the bounce tolerance (exp 185). The 352 fresh windows have touched no fit. Rules frozen at commit before this entry.
| rule | full set 4 (561) | fresh (352) |
|---|---|---|
| price range exact | 0.996 | 0.997 |
| kind 2/3 present in both or neither (detect) | 0.952 | 0.950 |
| selection: detect line = Finviz strongest | 0.464 | 0.458 |
| selection: detect line = one of Finviz's lines | 0.493 | 0.486 |
| selection, Finviz's lines: pair score / set-1 weights / two-step rule | 0.451 / 0.469 / 0.398 | 0.441 / 0.458 / 0.395 |
| status 2/3 (Finviz's lines) / given a detect match | 0.948 / 0.951 | 0.951 / 0.957 |
| status kind 1 | 0.970 | 0.965 |
| bounces 2/3 given a detect match (tol 7) | 0.784 | 0.801 |
| bounces 2/3 on Finviz's lines (tol 9, skip 3, validate.py) | 0.688 | 0.689 |
| pixel-point construction reproduces y2 | 0.927 | 0.943 |
| strength, fixed coefficients on Finviz's lines, R^2: exp 69 / exp 183 | 0.394 / 0.482 | 0.428 / 0.494 |
| strength within x2 given a detect match | 0.526 | 0.552 |
| kind 1 on a half-gridline / chosen | 0.929 / 0.385 | 0.922 / 0.393 |
| kinds 4-11 composition, strength sqrt, status min | 437/437 | 281/281 |
| kinds 4-11 kind from slopes | 0.995 | 0.996 |
| kinds 4-11 bounces (alternation runs) | 0.799 | 0.783 |
| kinds 4-11 valid pair reported or not | 0.861 | 0.853 |
| kinds 4-11 present in both or neither (detect) / same kind | 0.660 / 0.673 | 0.648 / 0.679 |
| kinds 4-11 same two lines: bounces (detect) | 61/66 | 40/43 |
| kinds 12-15 label (Finviz's flat lines) / identical set (detect) | 0.948 / 0.918 | 0.949 / 0.912 |
| channel averaging within 1 px | 0.766 | 0.779 |
| H&S: head = window extreme / LS prefix extreme / RS suffix extreme | 9/9, 7/9, 7/9 | 6/6, 5/6, 4/6 |
| H&S triple rule (exp 187, R1 = L2 = 20, head at 100-150): tp / fp / fn | 7 / 103 / 2 | 5 / 71 / 1 |
| H&S shown line at window extreme (exp 154): tp / fp / fn | 9 / 117 / 0 | 6 / 78 / 0 |
Every structural rule holds out of sample. The exp 183 strength refit generalises (fresh R^2 0.428 -> 0.494). Selection (0.46) and kind 1 (0.39) stay at their earlier levels, and H&S reporting stays at about 7% precision.

### Exp 192 - H&S status and a status filter (explore_hs15-16.py, sets 1-4 full, 27 H&S)
H&S status = the usual px bands on the last close's distance from the right shoulder body (intact side below a top): 26/27 (y3 floor 25, head/LS 20, troughs/neckline 5-7). This field is solved.
Rule search with the status filter added (head = window extreme at 90-100..150-160, LS prefix extreme with right order >= R1, RS suffix extreme with left order >= L2, status >= s): best Jaccard 0.111 (tp 12, fp 81, fn 15). Status does not separate the reported triples.
H&S grade (1-3) vs shoulder asymmetry, shoulder depths, time asymmetry, neckline tilt, close vs RS, width (27 cases): no split (grade 1 widths 112-151, grade 2 79-141; asymmetries overlap). Not solved.

### Exp 193 - second-line presence, more data (explore_second3.py, explore_second5.py, sets 1-4 full)
With the exp 183 strength: thresholds, score gap and strength ratio all below "never" (0.737); GBM 0.735. Using Finviz's own first line (strength, bounces, status, x1, slope, flat, y2, other kind, kind 1) GBM 0.728 vs base 0.723.
Two lines are shown for 35.4% of supports but 19.5% of resistances (falling resistances 13.9%, rising 29.9%). This is probably market state on the shared date rather than a rule.
User note (2026-12-10 ~21:25Z): the backend is deterministic and the sample is large, so a function that fits almost all cases is probably the real one. Plan: search for exact fits on the simplest subsets instead of approximate models.

### Exp 194 - exact-fit search on the simplest strength cases (explore_exact1-5.py, explore_six*.py, explore_nearmiss.py, explore_nbars.py, explore_scale.py)
Linear model on gap histograms (bars after the anchor binned by px distance, plus second-half histogram, log L, slope, bounces), ridge CV R^2: all lines 0.537, bounces = 2 0.243, bounces = 3 0.173. With the bounce count fixed, the body-gap distribution explains little.
2-bounce pixel-identified lines (1014, log S std 0.835): GBM CV R^2 in px 0.411 (+ price, volatility, volume, span 0.456), % of price 0.327, ATR 0.359. Pixels again.
Near-identical pairs of 2-bounce lines (26 pairs with i, j, excursions and slope within 2 bars / 10 px): median |log ratio| 0.21. Twin ETFs agree (SPY 3005 vs IVV 3159, GLD 276 vs BAR 267, BBUS 927 vs IVV 906, HELO 2058 vs IOO 2134), so strength is a deterministic function of the chart. But ECL 120 vs ACN 1124 (same i 175, j 195/196, e 69/70, slope) and nine supports anchored at bars 22 and 186 range from 845 (QQQ) to 3159 (IVV), with excursion and slope not ordering them.
Tested on those cases and then on all lines (fit sets 1-3, R^2 on the fresh 352 windows; base 0.496): min clipped gap of non-touch bars (log) 0.501; min gap after the last touch 0.498; bars within 15/20 px 0.493/0.487; soft kernel sum exp(-g/5) 0.499; bars within t px (3-20) added or replacing n 0.408-0.496; vertical scale from the actual high-low or body range instead of the nice range 0.500/0.497; scale as % of close 0.254. Pre-anchor gaps of the nine supports are all intact and do not order them.
The input that separates QQQ from SPY (same window geometry up to about 10-20 px of gap differences) is still unidentified.

### Exp 195 - candle scale and the tail excursion in strength (explore_nine*.py, explore_candle.py, explore_volnorm*.py)
Within the 67 two-bounce supports anchored at bars 21-23 with the second touch at 184-188 (same n, d, L), strength correlates with mean candle range in px after the anchor (Spearman -0.52), body size (-0.50), max excursion after the last touch (+0.40); e and slope only -0.23 / -0.30. LOO R^2 in the family: max excursion after the last touch + mean |close move| 0.514.
All lines (fit sets 1-3; R^2 on fresh / full set 4): exp 183 form 0.496 / 0.483; + log mean |close move| of the window 0.516 / 0.502; excursions divided by that move 0.514 / 0.507; + tail excursion after the last touch (same unit) 0.532 / 0.520; + tail and the log move separately 0.535 / 0.516.
New formula: log S = 10.185 - 2.087 n + 0.432 sum log d + 0.723 sum log(1 + e/v) - 0.674 log L - 1.385 |slope| + 0.255 log(1 + tail/v), v = mean |close-to-close| px over the window.
detect, strength within x2 given a match: 0.523/0.560/0.552/0.526/0.552 -> 0.549/0.593/0.568/0.558/0.604 (sets 1/2/3/4/fresh); median abs log error on the fresh set 0.606 -> 0.554. Other metrics unchanged.
Excursions are scored relative to the stock's typical daily move on the chart: a deep pullback counts for more in a calm chart.

### Exp 196 - choice of the volatility unit and touch band (explore_volnorm3.py, explore_voltol.py; fit sets 1-3, R^2 fresh / set 4)
Unit v for excursions: mean |close move| 0.532 / 0.520 (kept); std of close moves 0.534 / 0.523; open-and-close moves 0.537 / 0.522; median move 0.522; mean range 0.510; mean body 0.516. Dividing by v * sqrt(bars) instead: same within 0.003. The unit is "typical move" in some form; differences are within noise.
Touch band: fixed 10 px 0.532 (8 px 0.529, 12 px 0.531); scaled by v (1-4 v) 0.512 down to 0.297. Touches are found in fixed pixels, but excursions are scored in volatility units.

### Exp 197 - within-family residuals (explore_family.py, explore_pre2.py)
19 families (>= 4 lines with the same i, j, side and touch count across windows, 148 lines); mean within-family Spearman of the exp 195 residual: mean clipped gap before the anchor (backward extension, in v) +0.42, candle range / v -0.30, mean gap after the anchor +0.25, touch volume +0.18, bars within 10 px -0.19, status/close/wicks about 0.
As global terms (fit sets 1-3; R^2 fresh / set 4; exp 195 0.532 / 0.520): pre-anchor mean 0.533 / 0.524; pre-anchor max 0.535 / 0.527; last 20 pre-anchor bars + their crossings 0.537 / 0.530; mean gap 0.538 / 0.523; four together 0.543 / 0.530. Gains of about 0.01, not adopted.

### Exp 198 - twin charts: how stable is Finviz itself? (explore_twins*.py, sets 1-4 full)
Twin tickers (daily-return correlation > 0.995: SPY/IVV/VOO/VTI/BBUS, GLD/BAR, GOOG/GOOGL, TLT/SCHQ, QQQ/QQQM, ...): Finviz shows the same lines in only 7 of 87 window-kinds.
SPY vs IVV: same nice range 620-800, charts identical up to a nearly constant vertical shift of 5.6 px (max body difference 6.6 px). Finviz: same main support (x1 66, strength 3005 vs 3159), different resistance (x1 461 vs 473 and 509), kind 1 at the same pixel row 66 with strength 81087 vs 19076. detect gives both the same lines.
Pairs whose open/close pixels differ by <= 10 px after removing a constant shift (9 pairs, 17 window-kinds): Finviz's strongest line agrees with itself 8/17 = 0.47; number of lines 15/17; kinds 4-11 set 9/9; kind 1 level 0/5. detect agrees with itself 13/17 = 0.76. With <= 15 px (15 pairs): Finviz 12/29 = 0.41, detect 17/29 = 0.59, kind 1 0/10.
Reading: Finviz's line choice is an argmax over near-tied candidates and flips under pixel-level perturbations (shifts relative to the half-gridlines and integer rounding). Kind 1 is tied to the grid, so a few px of shift moves the bars relative to every candidate level. Its self-agreement on near-identical charts (0.41-0.47) is the same size as detect's agreement with it (0.46). Any reimplementation that is not bit-exact should expect a selection plateau near this level, which matches every measuring stick so far (GBM 0.55 conditional). Strength of the same line is stable across twins (5%), so strength's missing input is not perturbation noise.
Open question: twins also differ strongly in volume (SPY 56M vs IVV 7.5M a day), so volume could explain both the instability and part of the selection. Earlier volume tests (exp 17, 99, 100, 157) found nothing, and these 9 pairs are too few to separate volume from the pixel shift.

### Exp 199 - suffix and prefix extremes in the defining points (explore_twins4.py, explore_suffix.py, 1956 pixel-identified pairs, sets 1-4)
In the SPY/IVV/VOO/VTI/BBUS family Finviz's resistances share j = bar 174 (left order 3, right order to the end), and my score ranks those lines 3rd-7th.
Overall: j is a suffix extreme (no later body more extreme) 0.748, within 2 px 0.780; i is the extreme of [i, j] 0.583; i is a prefix extreme 0.586. The earliest suffix extreme with left order >= 3 in the last 60 bars = j 0.438; latest with left order >= 10 0.388 (two-step rule 0.40). The pair score already rewards this through j's right order; nothing new.

### Exp 200 - kind 1 strength again (explore_k1s2.py, explore_k1s3.py; fit sets 1-3, fresh set)
Two-sided touch clusters (tol 5/10 px, merge 3) and their spacing, straddling bodies, share above, log typical move, close distance (px and v), level row, log mean volume, log dollar volume, log price: linear train R^2 0.15, fresh -0.08; GBM fresh -0.04. Spearman with log S: volume 0.01, dollar volume 0.03, price 0.06. Twin charts give the same kind 1 row with 4x different strength (SPY 81087 vs IVV 19076). Kind 1 strength stays unexplained.

### Exp 201 - kind 1 strength from bodies resting on / straddling the level (explore_k1twin.py, explore_k1rr.py)
Twins (same row, different strength): SPY 81087 vs IVV 19076 and VOO 65701 vs VTI 22925. In SPY, bars 121-167 rest just above the level (bodies 3-11 px above, none straddling); in IVV (5.6 px lower) several straddle.
Global test (fit sets 1-3, fresh set): bodies resting within 8 px above / below, within one typical move, straddling bodies, side switches, a sum of exp(-distance/3): Spearman 0.11-0.20; linear log1p model train 0.05, fresh -0.02. Kind 1 strength is not a simple function of the bodies around its level.

### Exp 202 - second line: fans and chains (explore_fan.py, sets 1-4)
Twin charts show the number of lines of a kind is stable under small perturbations (15/17 agree, exp 198), so presence should be a robust property of the chart. But P(two lines) is 0.20 with a valid fan candidate (another anchor through the same j, <= 2 crossings) vs 0.18 without, and 0.22 with a valid chain candidate (anchor at the first line's j) vs 0.14 without. Not the rule.

### Exp 203 - pair-score weights re-checked on the fresh set (explore_refitW.py)
Strongest-line top-1 on Finviz's lines (train = sets 1-3 + the non-fresh part of set 4, 1840 window-kinds; fresh 671): W101 0.450 / 0.441; set-1 weights W101_SET1 0.461 / 0.458; conditional logit refit on train 0.456 / 0.449.
detect switched to W101_SET1: strongest line 0.464/0.449/0.438/0.464/0.458 -> 0.489/0.463/0.430/0.479/0.471 (sets 1/2/3/4/fresh; set 1 is in-sample for these weights). Out of sample (sets 2-4) pooled 0.454 -> 0.462. Kinds 4-11 presence set 4 0.660 -> 0.645; kinds 12-15 set 4 0.918 -> 0.927.

## Session 6 (2026-12-10 ~21:40Z): user checks; from now on fit on ALL samples (user: Finviz is deterministic, ~1,400 windows, in-sample agreement is what counts)

### Exp 204 - same-ticker repeats with a pixel tolerance (user check 2; explore_repeat.py, 20 tickers)
t1 (16:15, _b1000) vs t2 (17:45, _t2), last close changed in all 20: Finviz lines identical in every coordinate (strongest 39/39, all lines 55/55, kind 1 18/18). Strengths still move a few % (exp 73).
t0 (14:16 morning, set 1) vs t1 or t2: Finviz strongest line exact 29/38, within 4 px 35/38 (0.92); lines kept within 4 px 49/54 (user: 85/96 = 0.885); kind 1 row within 4 px 17/18. detect: 34/40 exact, 40/40 within 4 px.
So Finviz is stable under last-bar changes. The exp 198 twin figure (0.47, already measured with 6 px / 8 px tolerance after removing the constant shift) applies only to charts shifted by 5-10 px against the grid (and with different volume). It is not general self-inconsistency, so it does not by itself explain the selection plateau. README reworded.

### Exp 205 - kind 1 grid and touch scores (user check 3; explore_k1user.py, explore_k1step.py, explore_k1miss.py, explore_k1snap*.py, sets 1-4, 939 kind 1 windows)
On a half-gridline row 0.923; within 1 px of a 12.5 px grid 0.346. The 12.5 px grid is an artifact of 6-unit ranges (U/2 = 25 px: 0.86 on it), otherwise 0.10-0.51.
On-grid share by units in the range: 5: 0.67, 6: 0.78, 7: 0.92, 8-11: 0.99-1.00. Finer steps (U/4, U/10) and range/20 or range/24 do not rescue 5-6-unit ranges.
The 72 off-grid levels are 10-14 px from the nearest half-gridline (i.e. near the midpoint between gridlines) and within 1.6 px of some body, but often of only 1-2 bodies and no swing of order >= 5. Their prices (363.333, 384.167, ...) are integer pixel rows converted back, so the level is a pixel row.
Snapping swings to the grid only within T px (6-12) before voting: kind 1 exact 0.381 -> 0.28-0.377 (worse; raw rows split the votes).
Choice among half-gridline candidates (867 on-grid windows, median 17 candidates): touches within 0.5% top-1 0.053, recency-weighted 0.068, volume-weighted 0.054, role reversal (min of touches from above / below) 0.051, crossings 0.045, nearest to close 0.092, major swings (order >= 15, current rule) 0.414 (median rank 2).

### Exp 206 - intraday strength ratios are exact fractions (explore_t2ratio.py, explore_t2frac.py, explore_t2count.py, explore_t2X.py, explore_t2R.py, explore_t3.py, explore_bcount.py)
Same-day snapshots with identical lines (16:15 _b1000 vs 17:45 _t2, 20 tickers): kind 1-3 strength ratios are exact fractions with denominators <= 200 (median relative error 7.9e-08 = float32 precision; random numbers 2.0e-05), e.g. F 48/49 (both flat lines), BCAT 9/10, FDX 26/27, NEE 16/15, WMB 31/32, BAC 49/48. A few are not exact (F kind 2, one BCAT support, RGTI). Kinds 4-11 (sqrt products) are not rational, as expected.
Reading: strength is proportional to a whole-number quantity (or a ratio of two) that changes by a few units. Prices sit on a 0.005 tick, so a distance from a live price to a reference price on the cent grid is a whole number of ticks. For F's two flat lines, S ∝ (11.70 - close) gives exactly 49 -> 48 ticks.
But the input is not the served last bar: strengths are identical across barsCount 100/300/500/1000 fetched minutes apart even when the served close differs (AAL 12.102 vs 12.105, FDX 299.92 vs 300, PCG 14.17 vs 14.185, BAC 46.045 vs 46.085). F's morning snapshot (close 11.528) has the same flat-line strengths as 17:45 (11.46) while 16:15 (11.455) differs by 49/48. Patterns are cached and computed from a price the response does not carry.
Ruled out as the varying quantity: counts of bars above/below the last close (OHLC, whole window or from the anchor), counts between the close and the line, volume ranks, floor or round of the close row, distance from close to the line end.
Consequence: the strength formula contains a factor linear in a price distance in ticks (computed in price space at least in part), and a live input moves strengths by 1-10%. That is small next to the remaining error of the fitted formula (factor about 1.8), so it does not explain the R^2 gap.

### Exp 207 - refit on all samples, in-sample (explore_refitAll.py, explore_sall.py, explore_sfit_e2e.py, sets 1-4)
Pair score, top-1 among candidates on 2511 window-kinds (the true line is a candidate in 0.79): W101 0.448, W101_SET1 0.460, conditional logit on all 0.452, coordinate search on top-1 from the logit start 0.4675 -> PAIR_WEIGHTS = (-1.573, -0.664, 0.768, 1.775, 0.437, 0.672, 1.861, -5.4, 3.333).
Strength refit on Finviz's own lines (3183): R^2 0.5158 vs exp-195 coefficients 0.5151, i.e. no change. End to end that refit is slightly worse (within x2 0.526 vs 0.536 on set 1), because detect scores its own lines. Fit on detect's matched lines instead (1282): R^2 0.527 -> 0.543, within x2 0.544 -> 0.556 -> STRENGTH_COEF = (13.376, -2.695, 0.46, 1.068, -1.201, -1.575, 0.342).
End to end, sets 1/2/3/4 (in-sample): strongest line 0.491/0.465/0.441/0.482 (was 0.489/0.463/0.430/0.479); one of Finviz's lines 0.527/0.526/0.489/0.507; strength within x2 0.574/0.595/0.527/0.547 (was 0.546/0.593/0.560/0.557 with mean bias -0.30 on set 1, now -0.13); status 0.962/0.958/0.953/0.948; bounces 0.821/0.789/0.787/0.762; kind 1 0.407/0.352/0.362/0.385; kinds 12-15 0.937/0.938/0.908/0.929; kinds 4-11 presence 0.672/0.672/0.674/0.658.

### Exp 208 - bounces as pivots near the line (explore_bhyst.py, explore_berr.py, explore_bscale.py, explore_bseries.py, explore_bpiv*.py; 1956 pixel-identified lines, sets 1-4)
Baseline (touch clusters, 7 px, merge 8, skip 3): 0.740. Errors: 2-bounce lines over-counted (152), 3-5-bounce lines under-counted (96 + 57 + 18).
Rejected: hysteresis (re-arm after moving E px away) best 0.674; tolerance scaled by volatility / range / % of price <= 0.733; touch series close 0.589, wick 0.626, body midpoint 0.577, wick-to-body range 0.698 (body stays best); a separate beyond-tolerance after the second point (no gain).
Pivots: a touch must be a local minimum of the line distance g (order >= K on both sides, the anchor free on the left). Symmetric 7 px, K 2: 0.765. Asymmetric band (7 px on the intact side, 10 px beyond), K 3, merge 10: 0.811. Major pivots (order >= 20) up to 9 px: 0.817. Second point j always eligible: 0.822. A new bounce only if > 10 bars AND >= 15 px of excursion since the previous pivot: 0.827.
detect end to end, bounces given a match, sets 1/2/3/4: 0.821/0.789/0.787/0.762 -> 0.869/0.879/0.849/0.820. Kinds 12-15 0.937/0.938/0.908/0.929 -> 0.941/0.938/0.911/0.930.

### Exp 209 - the same pivots for kinds 4-11 bounces (explore_k411piv.py, validate.py on Finviz's own lines, sets 1-4)
Alternation runs over the exp-208 bounce pivots of both lines instead of 8 px / 8-bar touch clusters: kinds 4-11 bounces 0.811/0.821/0.780/0.799 -> 0.854/0.855/0.855/0.872 (sets 1/2/3/4; pooled 0.801 -> 0.859 on 988 reported pairs).
Single-line bounces on all of Finviz's lines (validate.py, original lines, including flat and channel lines): 0.752/0.687/0.712/0.688 (exp 128 rule) -> 0.791/0.788/0.803/0.760.
Reporting (whether a valid pair is shown) with pivots: 0.875 -> 0.880 (0.888 with order 2), but end to end presence fell about 1 point, so reporting keeps the cluster touches. detect end to end, same two lines: bounces 126/143 -> 123/143 (3 cases, small sample); kept, given the 988-pair result.

### Exp 210 - strength over the bounce pivots (explore_sfit_piv.py, explore_spiv_own*.py)
Same formula shape, with the touch points taken from the exp-208 bounce pivots instead of 10 px / 3-bar clusters:
- detect's matched lines (1279): R^2 0.543 -> 0.576 (both feature sets together 0.592);
- pixel-identified lines with j known (1941): 0.520 -> 0.556;
- Finviz's original lines without j (3111): 0.519 -> 0.511 (j is often in the last bars and is lost without it).
Adopted with a cluster fallback when a line has < 2 pivots (otherwise 9 window-kinds lose their line): STRENGTH_COEF = (14.113, -2.774, 0.466, 1.191, -1.345, -1.524, 0.321).
End to end, strength within x2 given a match, sets 1/2/3/4: 0.574/0.595/0.527/0.547 -> 0.598/0.555/0.570/0.567 (pooled 0.556 -> 0.573); median abs log error 0.607/0.558/0.636/0.609 -> 0.571/0.613/0.573/0.580. Other metrics unchanged within 1 window.

### Exp 211 - strength as a pure power law over the pivots (explore_sunits.py, 1280 detect-matched lines)
Unit of the excursions in the log(1 + e/u) form: v 0.577, 0.5 v 0.581, 2 v 0.571, mean true range 0.565, px 0.541, ATR14 0.514, % of price 0.504. Pure logs, log(e/v) without the 1 +: 0.585. With e_k and the tail in px (floored at 1) plus (n-1) log v and log v terms, free fit 0.589: sum log e 1.09, (n-1) log v -0.80, sum log d 0.42, log t 0.30, log L -1.27, slope -1.41.
Pinning the exponents: sum log e = 1 -> 0.5885; plus (n-1) log v = -1 -> 0.5863; plus sum log d = 0.5 -> 0.5863; plus log L = -1 -> 0.583; log t = 0.5 -> 0.579.
Adopted: S = exp(13.067 - 2.371 n) * prod(e_k / v) * prod(sqrt(d_k)) * L^-1.314 * exp(-1.438 |slope|) * t^0.305 * v^-0.082. Each bounce multiplies the score by (pullback depth in typical moves) x sqrt(spacing in px) / 10.7.
End to end, strength within x2, sets 1/2/3/4: 0.598/0.555/0.570/0.567 -> 0.608/0.602/0.574/0.554 (pooled 0.573 -> 0.578); median abs log error 0.583/0.608/0.565/0.560.

### Exp 212 - candidate strength in the pair score (explore_selpiv.py, explore_selpiv2.py; 2511 window-kinds, sets 1-4)
Candidates rebuilt as in detect but with pixel-point lines (floor x, floor y of both bodies) for scoring; Finviz's strongest line is a candidate in 0.811.
Top-1: exp-207 weights 0.4747; refit of the 9 weights 0.4783; argmax of the exp-211 strength alone 0.150 (old formula: 0.032, exp 168); + pivot count 0.4807; + log strength 0.4958 -> 0.4962 after refinement; + both 0.4843 (local search).
PAIR_WEIGHTS = (-1.982, -0.631, 0.806, 1.42, 0.424, 0.672, 1.489, -4.32, 3.166, 0.405), the last for the candidate's log strength (-5 with < 2 pivots); _select_line now scores the pixel-point line.
End to end, sets 1/2/3/4: strongest line 0.491/0.465/0.441/0.482 -> 0.507/0.476/0.466/0.507 (pooled 0.473 -> 0.494); one of Finviz's lines 0.527/0.529/0.489/0.507 -> 0.540/0.526/0.506/0.535; kinds 4-11 presence 0.676/0.672/0.674/0.658 -> 0.690/0.677/0.691/0.668; bounces given a match 0.876/0.879/0.835/0.827; strength within x2 0.597/0.563/0.562/0.544 (more, harder lines matched).
With the improved strength formula, selection and strength are partly the same function: Finviz plausibly shows high-strength lines, and the old formula was too poor to show it.

### Exp 213 - is the shown line the strongest valid candidate? (explore_selfilter.py, explore_selphi.py, explore_seljoint*.py, explore_slen.py, explore_selpiv3.py)
Argmax of the exp-211 log strength among candidates with <= 3 crossings before and <= 3 after j (>= 2 pivots): top-1 0.372 (filters 0-99 crossings and j recency tried; 3/3/60 best).
Fitting the strength parameters to maximise that top-1 instead: 0.456, with parameters (up to scale) n -5.6, sum log(e/v) 2.06, sum log d 0.94, log L -0.28, |slope| -0.90, log t 0.99. The bounce terms agree with the regression at about twice its values (n -4.7, e 2, d 1). Length, slope and tail do not. As a strength predictor this parameter set gives R^2 0.465 (regression 0.591).
Joint search (top-1 + R^2) from both starts converges to about the same parameters (normalised to sum log(e/v) = 1): n -2.0, sum log d 0.41, log L -0.29, slope -0.63, log t 0.28, log v 0.10. Top-1 0.438 and R^2 0.567 at the same time. So "Finviz shows its strongest valid candidate" fits both quantities with one function. Length is where they disagree: regression -1.3, selection -0.3.
Length variants in the regression (1280 detect-matched lines, free coefficients, base 0.593): + log pivot span 0.599; + bars after the last pivot 0.604 (-1.08 per 60 bars); + log distance from the last pivot to x=600 0.594; + log of the first pivot's offset 0.593; L replaced by span + after-last 0.587.
As the pair-score feature, the joint strength gives 0.4974 vs the regression strength's 0.4962: kept as is.

### Exp 214 - second line and kind 1 with the pivot strength (explore_second6*.py, explore_k1piv*.py, sets 1-4)
Second line of a kind (2511 window-kinds, P(two) 0.277): threshold on the second-best candidate's log strength 0.712, on the score gap 0.715, on the first line's strength 0.713, vs "never" 0.723. When Finviz shows two lines, our second-best distinct candidate is its second line in 0.147. Still unpredictable.
Kind 1 strength vs two-sided pivot strength at the true level (939): Spearman resistance-from-below 0.18, support-from-above 0.17, max 0.23, sum of both 0.29, product 0.13; one combined two-sided touch sequence 0.21-0.23. Better than earlier features (0.1-0.2) but still weak.
Kind 1 choice among half-gridlines (867 on-grid windows): two-sided pivot strength alone 0.310; swing votes 0.413; votes + 0.7 x log strength 0.423 (+9 windows). Not adopted.

### Exp 215 - looser anchors (explore_miss2.py, explore_miss3.py, explore_anchor2.py)
Finviz's strongest line is missing from the candidates in 474 of 2511 window-kinds: 70 flat, 404 sloped. Of the sloped, 282 have no candidate at that x1 and 122 have the right anchor but the wrong second point.
Sloped strongest lines whose anchor has order < 10 (285): 207 are not channel lines and start on a body, 72 are channel lines. Their min order is spread over 2-9; right order >= 10 in 0.64, left in 0.28.
Candidates and top-1 with the exp-212 weights (refit in brackets): min order 10 0.811 / 0.496; 7 0.867 / 0.501 (0.501); 5 0.897 / 0.499 (0.499); right >= 10 and left >= 3 0.880 / 0.495 (0.496). Coverage rises 6-9 points but the score barely uses it.
detect with order 7, sets 1/2/3/4: strongest line 0.507/0.476/0.466/0.507 -> 0.502/0.476/0.475/0.515 (pooled 1241 -> 1251 of 2511); one of Finviz's lines 0.534/0.524/0.519/0.545; kinds 4-11 presence 0.686/0.688/0.691/0.670; bounces given a match 0.881/0.873/0.843/0.822. Adopted.

### Exp 216 - strength: touch closeness, pivot order, age of the last touch (explore_svar.py, explore_selW216.py)
On 1341 detect-matched lines (exp-211 form, base R^2 0.585): excursions from the far body side 0.582, the far wick 0.575, closes 0.581 (body stays best); + sum log(1+|pivot gap|) 0.592; + sum log(1+pivot order) 0.588; + bars after the last pivot 0.595; all three 0.608 (free), 0.603 with the e and d exponents fixed at 1 and 1/2.
Adopted: STRENGTH_COEF = (12.267, -2.48, -1.211, -1.429, 0.425, -0.184, -0.129, 0.086, -0.82). The selection feature and the shown line's strength now share one function (_log_strength_of).
Pair weights re-searched on a new candidate cache (anchor order 7, new strength): 0.4962 -> 0.5010; PAIR_WEIGHTS = (-1.883, -0.593, 0.806, 1.118, 0.424, 0.706, 1.489, -4.32, 3.166, 0.405).
End to end, sets 1/2/3/4: strongest line 0.504/0.474/0.481/0.514 (pooled 1253 of 2511); one of Finviz's lines 0.540/0.518/0.527/0.544; strength within x2 0.604/0.615/0.558/0.560 (pooled 0.556 -> 0.577); bounces 0.886/0.877/0.853/0.818; kinds 4-11 presence 0.700/0.698/0.699/0.677; kinds 12-15 0.941/0.927/0.911/0.929.

### Exp 217 - bounce tolerance on steep lines; kind 2/3 presence errors (explore_bperp.py, explore_pres*.py)
Bounce pivots with perpendicular instead of vertical distance (g / sqrt(1 + slope^2)^p): p 0.5 0.823, 1 0.821, 2 0.808 vs vertical 0.827. By |slope| bin, accuracy is 0.85 (flat), 0.82, 0.78, 0.86, 0.85: no trend.
Kind 2/3 presence (2644 window-kinds): both 2503, neither 3, Finviz only 8 (our strength 42-83, below 100), ours only 130. Our extra lines vs our lines where Finviz also has one: median strength 611 vs 1347, crossings before j 1.26 vs 0.62 (mean), j older (171 vs 176), anchor later (84 vs 68); status mix the same (no rule on broken lines).
Display threshold (detect, all sets): 100 presence 0.962/0.938/0.934/0.951, strongest line pooled 1253; 200 0.956/0.924/0.931/0.945; 300 and 400 worse everywhere. Kept at 100.

### Exp 218 - strength: largest excursion and the last bar's distance (explore_sresid.py, explore_svar2.py, explore_svar3.py, explore_selW218.py)
Residual screen of the exp-216 formula (1345 detect-matched lines, residual std 0.95). Largest excursion since the anchor: Spearman -0.196, R^2 gain 0.036. Last bar's distance from the line: -0.145, gain 0.046. Everything else <= 0.004: pivot volume and range, body size, crossings, pre-anchor features, band counts, price, mean volume, flatness, kind.
Added to the exp-216 regression: + last-bar gap 0.617 -> 0.661; + log largest excursion 0.660; both 0.681 (log m -1.28, gap/v -0.065). Fit on sets 1-3 and tested on set 4: 0.518 -> 0.597, so the signal is real.
Structural free fit: sum log e 1.37, (n-1) log v -1.13, log t 0.95, log m -1.34, log L +0.28, sum log d -0.24. Fixing e^1, d^0, t^1, m^-1 and L^0 gives 0.675 in-sample and 0.590 on set 4 from sets 1-3.
Adopted: log S = 7.482 - 0.614 n + sum log(e_k/v) + log(t/m) - 1.796 |slope| - 0.184 log v - 0.117 sum log(1+|g_k|) + 0.094 sum log(1+o_k) - 1.499 a/60 - 0.073 g_last/v. The spacing between touches and the length drop out once t/m is in.
Pair weights re-searched (strength weight 0.405 -> 0.759): top-1 among candidates 0.4934 -> 0.5106.
End to end, sets 1/2/3/4: strongest line 0.522/0.490/0.473/0.526 (pooled 1253 -> 1278 of 2511); one of Finviz's lines 0.554/0.537/0.515/0.550; strength within x2 0.663/0.686/0.618/0.628 (was 0.604/0.615/0.558/0.560); median abs log error 0.45-0.52; kinds 4-11 presence 0.714/0.698/0.695/0.688; bounces 0.882/0.887/0.853/0.834; kinds 12-15 0.944/0.938/0.911/0.932.

### Exp 219 - second residual screen (explore_sresid2.py, explore_svar4.py)
After exp 218 (residual std 0.87): bodies beyond the line after the anchor (sum, px) R^2 gain 0.024, crossings after j 0.016, bars beyond after the last pivot 0.016, last-bar volume / mean -0.074 Spearman (gain 0.007). Last bar's close/open/wick distances, last move, position of the largest excursion: <= 0.006.
Free regression: + log1p(beyond / v) 0.675 -> 0.684 (sets 1-3 -> 4: 0.618 -> 0.631); + log1p crossings after 0.678; + last-bar volume 0.677; all three 0.688 / 0.634. In the fixed-exponent form the beyond term adds only 0.003 (0.6748 -> 0.6777). Not adopted.

### Exp 220 - crossing tolerance in the pair score (explore_selerr.py, explore_selcross*.py, explore_selgbm2.py)
Error analysis of selection misses: Finviz's chosen lines have more "crossings" before j than our picks, so the 3 px crossing threshold counts touches as breaks.
Crossing = body more than T px beyond the line, top-1 among candidates (weights refit each time): T 3 0.5106, 6 0.5333, 10 0.5564, 15 0.5436; close-based crossings 0.5213; summed depth beyond the line 0.4962. Separate thresholds before / after j: best Tb 10 with any Ta (10/12 0.5571, 10/10 0.5564). Adopted T = 10 for both.
PAIR_WEIGHTS = (-2.224, -0.581, 0.395, 1.062, 0.445, 0.741, 1.563, -4.104, 3.166, 0.759).
End to end, sets 1/2/3/4: strongest line 0.545/0.548/0.545/0.564 (pooled 1278 -> 1390 of 2511, 0.554); one of Finviz's lines 0.574/0.593/0.581/0.590; status 0.943/0.949/0.948/0.935; bounces 0.855/0.836/0.837/0.796 and strength within x2 0.615/0.645/0.560/0.591 (both lower because harder lines are now matched); kinds 4-11 presence 0.704/0.677/0.706/0.711; kinds 12-15 0.951/0.932/0.933/0.939.
Strength refit on the new matched population (explore_svar4.py): exp-218 form free R^2 0.650; + log1p(beyond / v) 0.656; all three extra terms 0.657. Gains too small to adopt.

### Exp 221 - selection: measuring stick and 16 extra features at 10 px crossings (explore_selgbm3.py, explore_selx.py)
GBM measuring stick on the 10 pair features + linear score and rank (5-fold CV): 0.5591 vs linear 0.5560; coverage 0.8674.
782 misses with Finviz's line among the candidates. Paired differences (true - ours): true lines have more pre-anchor touches (+0.79) and crossings before the anchor, more 3 px touches, a smaller largest excursion; none separates (true > ours in 20-59%).
Each feature added to the linear score with a scanned weight: |slope|, last gap/v, pivot count, log largest excursion, depth beyond 10 px, 3 px touches, pre-anchor crossings / touches, y2 off canvas, flat, status, j left order, 4 px touches, crossing counts, fraction beyond: best 0.5560 (no gain). Selection is saturated on bar geometry.

### Exp 222 - bounce merging measured from the last counted bounce (explore_bpiv9.py - explore_bpiv12.py; 1956 pixel-identified lines)
Confusion of the exp-208 rule (0.827): errors are all +-1 (2 -> 3: 92, 3 -> 2: 72, 3 -> 4: 49, 4 -> 3: 40, 4 -> 5: 25); 16 lines get 1 bounce but Finviz never reports fewer than 2. Clamping to >= 2: 0.833.
Prominence-based pivots (topographic prominence >= P instead of order >= 3): best 0.793 (P 20). Rejected.
Merging: compare a candidate with the last counted bounce instead of the last candidate, and measure the excursion between them above the higher of the two pivot gaps: 0.848 (M 10, E 20). Excursion relative to the last pivot 0.847, to the lower 0.843, to the current 0.846; keeping the better pivot of a merged pair 0.847. Re-grid of tolerances with the new merge: flat at 0.848-0.849 (7/10/3/9/20 kept).
Adopted: BOUNCE_NEW_PX = 20 relative to max(gap of both pivots), reference = last counted bounce, reported bounces = max(2, pivots).
validate.py on Finviz's own lines (all kinds 2/3 incl. channel lines), sets 1/2/3/4: 0.791/0.788/0.803/0.760 -> 0.802/0.770/0.833/0.786 (pooled 0.780 -> 0.798); kinds 4-11 bounces 0.854/0.848/0.865/0.865 (unchanged pooled).
End to end, sets 1/2/3/4: bounces given a match 0.847/0.791/0.856/0.822 (pooled 0.823 -> 0.830); strongest line 0.542/0.554/0.553/0.558 (pooled 1390 -> 1388); one of Finviz's lines 0.569/0.596/0.591/0.587; strength within x2 0.615/0.633/0.580/0.596; status 0.946/0.949/0.949/0.935; kinds 4-11 presence 0.704/0.677/0.706/0.711; kinds 12-15 0.944/0.927/0.933/0.938. Strength formula R^2 on the new pivots 0.649 (refit 0.650): kept.

### Exp 223 - status: unrotated line end and a symmetric 10.5 px band (explore_status*.py; 3206 Finviz lines, 939 kind 1 levels)
Status from the last close vs Finviz's drawn y2 with (-50, -12, 10, 50): 0.9545. 146 errors, all one class off and within a few px of a threshold (1 <-> 0: 55, 1 <-> 2: 56, 0 <-> -1: 25).
Other distances, best thresholds each: open 0.850, body midpoint 0.918, previous close 0.784, % of line price 0.713, ATR units 0.869, close 0.9585. The last close in px stays.
By line type: channel lines 0.927, flat lines 0.895, others 0.961. Distance to the unrotated, unrounded line end: 0.9607 (0.9623 with -50/-10.5/10.5/50; free optimum -52.2/-10.4/10.8/50.6 gives 0.9651).
Kind 1 (absolute distance): inner threshold 10 -> 10.5 gives 0.9744 -> 0.9776.
Live-price check: 135 of 143 windows with a status error become fully consistent with one common price shift (median 2 px, 0.21 of a mean daily move, 90th percentile 5.4 px), 130 of 138 multi-line windows. Consistent with status being computed from a live price that is not in the response (as for strength, exp 206), though the test is weak.
Adopted: thresholds (-50, -10.5, 10.5, 50); kinds 2/3 status from line.original(600).
End to end, status given a match, sets 1/2/3/4: 0.946/0.949/0.949/0.935 -> 0.965/0.958/0.946/0.939 (pooled 0.942 -> 0.949). Nothing else changes.

### Exp 224 - exact channel rotation arithmetic (explore_chan*.py; 306 kinds 9-11 patterns, sets 1-4)
Search over both second points j_r, j_s for pixel-point original lines rotated to a common slope, all four drawn ends (y1, y2 of both lines) compared with Finviz:
rotation about the midpoint of x1..600 with the mean slope: within +-1 px 0.892, exact 0.020; angle mean 0.889 / 0.023; about the anchor 0.124 / 0.026; raw body y 0.840 / 0.092.
Rotating the integer drawn ends (y1 = floor body, y2 = floor extrapolation) about their midpoint and rounding: exact 0.281 (angle mean 0.291); other rounding of the inputs / outputs (floor, round, trunc, raw, raw X) 0.00-0.27.
Drawn slopes of the two lines agree to +-0.008 px/px (rounding only); drawn start minus anchor body: median 0, IQR +-3.9 px.
Conclusion: the midpoint rotation to a common slope is right to +-1 px, the exact integer arithmetic is not found. Nothing adopted.

### Exp 225 - selection as "strongest valid candidate" and with separate strength terms (explore_selargmax.py, explore_selcomp.py)
Argmax of the exp-218 log strength among candidates with <= K1 crossings (10 px) before j and <= K2 after: best K1 0, K2 2: 0.426 (exp 213 with the exp-211 strength and 3 px crossings: 0.372). The pair score stays ahead (0.556).
Pair score with the eight strength terms as separate features (n, sum log e/v, log t/m, |slope|, closeness, orders, age, last gap) instead of the combined log strength, weights searched: 0.5548 vs 0.5544 for the current score on the same cache. No gain.

### Exp 226 - where off-grid kind 1 levels come from (explore_k1off.py, explore_k1snapT.py, explore_k1snap2.py, explore_k1snap3.py; 939 kind 1 levels)
The 72 kind 1 levels that are not on a half-gridline: ranges of 5-7 units (one of 10), every one within 2 px of a candle body (median 0.5 px), and their distance from the nearest half-gridline row is >= 9.5 px in 69 of 72 (the other 3 are 0.5 px off, rounding cases). They sit near the quarter points only because those are the rows farthest from a half-gridline.
So kind 1 is a body price that is snapped to the nearest half-gridline when it lies within about 9.5 px of it and kept as its own pixel row otherwise. That explains why ranges of 8+ units are always on the grid: there half-gridlines are <= 18.75 px apart, so every price is within 9.4 px of one.
Flat kind 2/3 lines do not follow this: the 41 off-grid flat lines have anchor bodies 0.2-14 px from a half-gridline.
Using it in the vote rule: swings > T px from a half-gridline vote for their own row (T 7-11, grouping 0-4 px): 0.318-0.376 vs 0.381; keeping the vote and outputting the raw row of the voters' mean / median / closest / latest / earliest swing when it is > T px from the level: <= 0.381. The vote rule does not find the right body for the off-grid cases, so nothing adopted; the snapping rule is recorded in the README.

### Exp 227 - second points up to 80 bars back (explore_selderot.py, explore_jage.py, explore_selj100.py)
Selection labels de-rotated for channel lines (compare candidates with Finviz's original, pre-averaging line end): top-1 0.5544 -> 0.5595 with the same weights (label fix only; detect unchanged by it).
Second point age on 1956 pixel-identified Finviz lines: median 21 bars, 9.1% >= 60 bars, 4.6% >= 80. j min order < 3 in 5.6%.
Candidates with j up to A bars back (weights searched each time): A 60 coverage 0.869 top-1 0.5599; 70 0.884 / 0.5651; 75 0.892 / 0.5675; 80 0.896 / 0.5743; 85 0.5747; 90 0.902 / 0.5751; 100 0.903 / 0.5747.
Adopted: SECOND_RECENT_BARS = 80, PAIR_WEIGHTS = (-2.773, -0.763, 0.415, 1.168, 0.445, 0.741, 1.563, -3.899, 3.166, 0.949).
End to end, sets 1/2/3/4: strongest line 0.554/0.554/0.555/0.579 (pooled 1388 -> 1418 of 2511, 0.565); one of Finviz's lines 0.582/0.607/0.591/0.603 (1469 -> 1497); status 0.969/0.959/0.949/0.943; bounces 0.835/0.795/0.853/0.817; strength within x2 0.601/0.621/0.571/0.600; kinds 4-11 presence 0.697/0.688/0.716/0.720; kinds 12-15 0.944/0.932/0.929/0.939; kind 1 unchanged.

### Exp 228 - looser swing orders and volume in the pair score (explore_selwide.py, explore_selvol.py; j up to 80 bars back)
Anchor / second point min order (weights searched each time): 7/3 coverage 0.896 top-1 0.5743; 6/3 0.913 / 0.5759; 5/3 0.928 / 0.5743; 7/2 0.900 / 0.5719; 7/1 0.904 / 0.5695; 6/2 0.917 / 0.5719. Coverage rises but the score does not use it; kept 7/3.
Volume (log volume minus the window mean) at the anchor, at j, mean over the bounce pivots, 7-bar means around i and j, each added with a scanned weight: 0.5723-0.5743 vs 0.5743. Volume plays no visible role in which line is shown.

### Exp 229 - the live-price factor as a distance term (explore_svar6.py; detect-matched lines)
Added to the free exp-218 regression (R^2 0.6430): log max(close distance from the line end, 1) 0.6471 (coef +0.13); with floor 0.5 0.6475; log(1+|d|) 0.6434; d/v 0.6430; log max(last body gap, 1) 0.6453; a broken-line flag (close beyond the line) 0.6480 (coef -0.46). None is the missing factor; the intraday tick-distance factor of exp 206 is not visible in the served bars.

### Exp 230 - suppressing our extra kind 2/3 lines (explore_pres2.py)
Our shown lines: 2628 window-kinds, Finviz shows none of that kind in 123. Medians with vs without a Finviz line: strength 1636 vs 570, pivots 3 vs 2, |slope| 0.22 vs 0.37, j age 22 vs 31, j - i 110 vs 83; crossings and last gap equal. A single threshold on any of these (strength, crossings, last gap, j age, span, pivots, slope, v) does not beat always showing (0.9532).

### Exp 231 - kinds 4-11 reporting: lines that meet inside the chart (explore_rep2.py; 1493 valid pairs of Finviz's own lines, sets 1-4)
Exp-147 rule: cluster touches 0.8747, bounce pivots (exp 222) 0.8821 (R 3, G 80, E 2 stay best; R 2/4, G 40-200, E 1/3 worse).
Errors by kind: 8 (converging) 53 false positives; accuracy by kind 4 0.90, 5 0.91, 6 0.79, 7 0.81, 8 0.86, 9 0.94, 10 0.95, 11 0.60 (n 20). Not-reported pairs are wider at the start (median 182 vs 138 px) and narrower at x = 600 relative to the start.
Extra condition: the lines must not have met by x = 600 (width at x = 600 > t): t 0: clusters 0.8821, pivots 0.8895 (t -10..5: 0.878-0.890).
detect: _classify returns None when the width at x = 600 is <= 0. Kinds 4-11 presence, sets 1/2/3/4: 0.697/0.688/0.713/0.725 (pooled 938 -> 940 of 1322). Reporting with pivots instead of cluster touches end to end: 933, so clusters stay.
GBM measuring stick for selection with j up to 80 bars back and the strength terms (explore_selgbm4.py): 0.5751 vs linear 0.5743.

### Exp 232 - kind 1: swing votes plus one-sided bounce counts (explore_k1bp.py, explore_k1bp2.py; 939 kind 1 levels)
For every half-gridline in the range: bounce pivots (exp 222 rule, whole window) of the body tops against it from below (nr) and of the body bottoms from above (ns).
Score votes + lam x (nr + ns): 0.374-0.380 (lam 0.1-0.25), worse above; votes + lam x min(nr, ns) (role reversal) 0.367; votes + lam x max(nr, ns): lam 0.5 0.3930 (vs 0.3813); nr + ns alone 0.232.
Swing order K for the votes, alone / with 0.5 x max: K 10 0.365 / 0.372, 12 0.390 / 0.389, 15 0.381 / 0.393, 20 0.361 / 0.387, 25 0.331 / 0.377.
Adopted: K 15 and KIND1_BOUNCE_WEIGHT 0.5, candidates = all half-gridlines in the range. Kind 1 exact, sets 1/2/3/4: 0.407/0.352/0.362/0.385 -> 0.421/0.360/0.388/0.388 (pooled 358 -> 368 of 939).
Variants (explore_k1bp3.py): + 0.5 x votes at K 12 0.3962, + b x min(nr, ns) and a distance-to-close term no further gain; not adopted (3 windows).

### Exp 233 - kinds 12-15 grade (explore_grade.py, explore_grade2.py; 98 labels: grade 3 62, 2 33, 1 3)
Current rule (depth between first and last touch cluster <= 120 px -> 3, else 2): 0.765. Two thresholds on any single feature (depth over clusters or pivots, depth as % of price, depth / mean move, bounces, pivot or cluster span, length, line strength): best 0.776. Grade 3 lines are shallower (median depth 74 vs 150 px) and shorter (266 vs 326 px). Kept.

### Exp 234 - second point given the right anchor (explore_exact.py, explore_jchoice*.py)
detect's matched lines (tolerance 6 px x1 / 8 px y2): same x1 and y2 within 1 px 918, same x1 but y2 off by 2-8 px 507, other x1 72. So most inexact matches have the right anchor and a nearby second point.
On 1440 pixel-identified Finviz lines with a unique j that is a candidate (134 more are not candidates): the pair score picks the true j among the anchor's candidates in 1047 (0.727). Rules: zero 10 px crossings then score 948, then strength 893, then swing order 927, then touches 887, most recent 810, extreme slope 817; true j has no crossing after it in 1257 and none at all in 1166.
A separate j score (16 features incl. j orders, crossing counts, 1.5 px touches, signed slope; coordinate search): 1076 (+29). Too small to justify a second stage; not adopted.

### Exp 235 - is strength computed in price units? (explore_svar7.py; detect-matched lines)
Refit of the fixed exp-218 form on the current matched lines: R^2 0.638 -> 0.639, within x2 0.597 -> 0.602 (kept).
Scale terms added to the free regression (0.6430): n x log(px per price) 0.6439, n x log(price) 0.6437, both 0.6439, log(range / price) 0.6436, n x log(range / price) 0.6431, log price 0.6433. The pixel-based, dimensionless form (excursions in mean daily moves) is already scale-free; no sign of %-of-price units.

### Exp 236 - crossing episodes instead of crossing bars (explore_selepi.py; j up to 80 bars back)
Pair score with the number of separate crossing episodes (runs of bodies > 10 px beyond) before / after j instead of crossing bar counts: 0.5607 vs 0.5743; both together 0.5743; plus the deepest crossing before / after: 0.5743. Bar counts stay.

### Exp 237 - a rough kind 1 strength (explore_k1str.py; 939 kind 1 levels, features at Finviz's level)
Log strength mean 8.50, sd 1.38. Least squares on swing votes, one-sided bounce counts nr / ns, 3 px touches, close distance, log v, span, first touch: R^2 0.08-0.19; within x2 0.43 (the median constant 0.468). Least absolute deviations 0.49-0.51. Max of the two one-sided pivot strengths: corr 0.33.
Within x2 is mode-seeking: best constant 2101 gives 0.540; grid over log S = a + b votes + c max(nr, ns): a 7.5, b 0.05, c 0.05 gives 0.563.
Adopted in detect (KIND1_STRENGTH_COEF; was None). End to end, level exact and strength within x2, sets 1/2/3/4: 51/93, 21/45, 36/76, 76/154 (pooled 184/368 = 0.50); kind 1 status given the same level 0.989/1.000/0.947/0.961. evaluate.py reports both.

### Exp 238 - flat lines in the selection (explore_flatsel.py, explore_flatbonus.py)
Finviz's strongest line is flat in 247 of 2511 window-kinds; detect matches 105 of those (0.43) against 1313 of 2264 sloped (0.58). In 132 flat misses detect shows a sloped line; detect shows a flat line only 104 times in all.
A flat-candidate bonus in the pair score (flat candidates are 9.9% of all): b -1..3 gives 0.5205-0.5747 vs 0.5743 at 0; flat hits are bought with sloped misses. Not adopted.

### Exp 239 - are lines computed on a stale window? (explore_shift.py)
Non-channel kind 2/3 lines whose y1 equals floor(open or close px) of served bar b + s, where x1 = floor(X[b]), sets 1/2/3/4: s 0 0.823/0.845/0.829/0.836; s -1 0.06-0.07; s +1 and +-2 <= 0.023. Anchors sit on the served window's own bars, so detection is not done on a window shifted by a day (the rest are flat lines at half-gridline levels).

### Exp 240 - only reported channels are averaged (explore_chanthr.py)
Pairs of shown resistance / support lines (1962, original slopes; 306 reported as kinds 9-11): "slope difference < t" vs reported channel: t 0.06 0.914, 0.08 0.928, 0.1 0.945 (95 false positives, 13 misses), 0.12 0.910. Of the 95 near-parallel pairs that are not reported, 52 have both anchors on their bodies, i.e. were not rotated (69 are in windows with two lines of a kind).
detect now averages the slopes only when the pair also passes the kinds 4-11 reporting rule (exp 147, cluster touches). End to end, sets 1/2/3/4: strongest line 0.565/0.557/0.561/0.579 (pooled 1418 -> 1428); one of Finviz's lines 0.598/0.609/0.597/0.603 (1497 -> 1510); matched lines exact to +-1 px 0.667/0.618/0.660/0.614 (918/1497 -> 960/1510); status 0.970/0.959/0.946/0.943; kinds 4-11 presence and kinds 12-15 unchanged.
Threshold check with the reporting condition (end to end, strongest line / exact +-1): 0.08 1428 / 955, 0.1 1428 / 960, 0.12 1394 / 933, 0.15 1343 / 891. Kept 0.1.

### Exp 241 - second stage: re-choose j for the chosen anchor (exp 234 j score)
After the pair score picks the anchor, j is re-chosen among that anchor's candidates with the exp-234 j score (pair score plus -0.496 log1p(crossings after), -0.156 log1p(j right order), +0.03 min j order, -0.18 crossings before).
End to end, sets 1/2/3/4: strongest line 0.569/0.554/0.559/0.580 (pooled 1428 -> 1430); one of Finviz's lines 0.601/0.607/0.595/0.607 (1510 -> 1514); matched lines exact to +-1 px 0.690/0.626/0.672/0.622 (960 -> 981); bounces 0.840/0.790/0.854/0.827 (pooled 0.825 -> 0.830); strength within x2 0.605/0.635/0.580/0.607; status 0.970/0.954/0.949/0.948; kinds 4-11 presence 0.704/0.677/0.706/0.717 (940 -> 933); kinds 12-15 0.941/0.927/0.929/0.941. Adopted (line exactness is the larger gain).

### Exp 242 - where kinds 4-11 presence fails end to end (explore_reprot.py, explore_rep3.py)
Windows where both our lines match Finviz lines (455): presence right 356; Finviz has a pattern and we do not 84, of which 69 use a different line of Finviz (a second line of a kind), 14 are refused by our reporting rule and 1 by the classification. Windows where our lines differ (867): presence right 577, Finviz only 181, ours only 109.
Contingency (all 1322): we show none but Finviz has one 265, neither 408, both 525, ours only 124. Where we show none with two lines, Finviz has one in 40%, so trying further candidate pairs blindly cannot help; the missing patterns need Finviz's second lines, which are not predictable (exp 214).

### Exp 243 - second line with the current score (explore_second7.py)
Finviz shows two lines of a kind in 695 of 2644 window-kinds. Our best candidate distinct from the first (> 6 px in x1 or > 8 px in y2) is Finviz's second line in 111 (0.16) and any Finviz line in 214. Still not predictable; detect keeps one line per kind.

### Exp 244 - flat-line strength vs distance to the close (explore_flatS.py; 344 flat Finviz lines)
log S vs log(|close - level| / price): corr -0.19; vs log distance in px: 0.00. log S = a + b log(d / price) + c bounces: R^2 0.50, b -0.14, c 1.25. In the 20 windows with two flat lines the strength ratio does not follow the distance ratio (e.g. 0.80 vs 0.30, 20.3 vs 1.32). The F example of exp 206 (S proportional to ticks between 11.70 and the close) does not generalise across lines; the bounce count dominates.

### Exp 245 - channel bounces on the drawn vs original line (explore_bchan.py; 612 channel member lines)
Bounce pivots against the original (pre-averaging) line 494 exact (0.807), against the drawn line 452 (0.739). Bounces are counted on the original line, as detect does.

### Exp 246 - the 7 price-range misses are float32 (explore_range.py)
SGOV, TBLL, XHLF, BIL, NEAR, CLIP, PAAA: Finviz's patternsMinRange / MaxRange equal nice_range rounded to float32 (100.3499984741211 = float32(100.35)). evaluate.py compares at float32: 287/287, 192/192, 282/282, 561/561. The range rule is exact.

### Exp 247 - pixels are computed in float32 (explore_f32.py, explore_f32b.py, explore_f32c.py, explore_self32.py)
Non-channel sloped Finviz lines (2274): anchor y1 = floor(open or close px) with float64 pixels 2130, with float32 pixels ((M - p) * 300 / (M - m), all float32) 2199 (73 only in float32, 4 only in float64). Other float32 operation orders 2196-2202.
Whole line reproduced (anchor y1 and y2 through the pixel point of some later body): float64 1956 (0.860), float32 2061 (0.906). With exp 246 (float32 range), Finviz evidently does its chart arithmetic in float32.
detect: to_pixels now computes in float32 (research pxw helpers too). End to end, sets 1/2/3/4: strongest line 0.574/0.543/0.553/0.579 (pooled 1430 -> 1424); one of Finviz's lines 0.607/0.596/0.591/0.604 (1514 -> 1508); matched lines exact to +-1 px 0.693/0.623/0.679/0.633 (981 -> 987); bounces 0.839/0.795/0.856/0.830 (0.832); status 0.970/0.963/0.946/0.947; strength within x2 0.612/0.637/0.583/0.608; kinds 4-11 presence 0.700/0.677/0.706/0.715; kinds 12-15 0.941/0.922/0.926/0.941.
Selection weights re-searched on a float32 candidate cache: 0.5719 with no improving step (float64 cache 0.5743); the -6 windows are within the noise of the weight fit. Adopted for fidelity.

### Exp 248 - channel rotation again, with float32 pixels (explore_chan.py, explore_chan4.py, explore_chan5.py, explore_chan7.py, explore_chan8.py)
Midpoint rotation to the mean slope: within +-1 px 0.892 -> 0.902, exact still 0.020; integer-end rotation with rounding 0.281 -> 0.284 (angle mean 0.301). float32 does not make the channel arithmetic exact.
Only 70 of 612 channel member lines start on their anchor body (132 within 1 px, 270 within 3 px), so they are rotated. Inferring the pivot from the slope-matched j pair gives fraction ~0 along x1..600, but that is an artefact of picking j by the average slope alone (extreme original slopes put the intersection at the anchor). Not pursued further.

### Exp 249 - half-gridline rows in float32 (explore_f32grid.py)
Kind 1 rows (939) on the nearest half-gridline: float64 with epsilon 867, float64 without 866, float32 866-865; flat lines (344): 303-304 in all variants. The grid rows are unaffected by float precision.

### Exp 250 - bounce rule under float32 pixels (explore_bpiv9.py, explore_bpiv12.py, explore_bpiv14b.py)
Pixel-identified lines with float32 pixels: 2061 (float64 1956). Current rule 0.845 (0.847 with the floor at 2); tolerance / order re-grid best 0.8476 (7/10/3/9/30), i.e. unchanged. Errors: over-counts 190 (2 -> 3: 108, 3 -> 4: 57, 4 -> 5: 25), under-counts 100. Of the over-counts the extra bounce is after j in 100 and j is the last pivot in 96; the last pivot is 6-20 bars old in 97. Ignoring the last 1-8 bars (j kept): 0.843-0.847. No change.

Code check after exp 247: detect now drops lines below strength 100 before the channel step, so a hidden line can no longer cause its partner to be rotated. No measured change (all end-to-end counts identical).

### Exp 251 - bounce-pivot count instead of the touch count in the pair score (explore_selpivcnt.py; float32 cache)
Base 0.5719; pivot count replacing touches 0.5739 (+5 windows, weights re-searched); both 0.5719. Too small to change the score.

### Exp 252 - the live-price factor decays with the absolute distance (explore_t2pred.py, explore_svar8.py, explore_svar9.py)
Same-day snapshots with identical lines (16:15 _b1000 vs 17:45 _t2, 21 tickers, 62 kind 1-3 lines). Per line: kappa = dlog S / (s x served close change / v), s = +1 if the line (kind 1: level) is above the price, -1 if below.
Within a ticker kappa is nearly common to all lines: AAL 0.045-0.061, AJG 0.093-0.161, BAC 0.032-0.040, BCAT 0.149-0.209, IAI 0.093-0.135, MRK 0.128-0.225, NEE 0.030-0.082, PCG 0.026-0.084, TQQQ 0.082-0.144, TTD 0.153-0.220; FDX (-0.23..-0.47) and PFLT (-0.032..-0.036) all negative, i.e. the live price moved against the served close. Exceptions: lines with the price at the line (status 0; RGTI, F kind 1) and CNNE / WMB (one or two lines). SMR and XLY did not change at all (not recomputed).
A power law in the distance (beta = dlog S / dlog d) is not consistent (-19 to +6). So strength carries a factor exp(-lambda |line - live price| / v) with one lambda per window, sign by the side of the price, not by the intact side. The served-close moves differ from the live moves, so lambda is not identified per ticker (kappa 0.03-0.2).
Cross-section (detect-matched lines, free form): last-bar term signed gap / v R^2 0.6532 (coef -0.068); |gap| / v 0.6627 (-0.091); signed close distance 0.6526; |close distance| 0.6615; none 0.6311. Fixed exp-218 form with |gap|: current coefficients 0.6559 / within x2 0.615 (signed 0.6377 / 0.597); refit 0.6576 / 0.621: STRENGTH_COEF = (8.009, -0.617, -1.871, -0.375, -0.098, 0.087, -1.418, -0.082) with c7 on |g_last| / v.
End to end (detect with the new term): set 1 strongest line 314/552 (was 317), one of Finviz's lines 332 (335), status 0.976 (0.970), bounces 0.837 (0.839), exact +-1 0.684 (0.693), strength within x2 0.627 (0.612), kinds 4-11 presence 0.707 (0.700), kinds 12-15 0.944. Sets 2-4 could not be run: the ML node was unreachable from 01:00Z to the end of the session. Adopted on the regression evidence (all sets) and set 1; previous coefficients: (7.482, -0.614, -1.796, -0.184, -0.117, 0.094, -1.499, -0.073) with the signed gap.

### Exp 252 - sets 2-4 (ML node back)
Full detect with the exp 252 coefficients in both the pair score and the reported strength: strongest line 314 / 196 / 290 / 615 (total 1415, exp 247 1424), one of Finviz's lines 332 / 215 / 309 / 640 (1496, was 1508), strength within x2 0.627 / 0.642 / 0.599 / 0.613 (was 0.612 / 0.637 / 0.583 / 0.608). The strength gain holds on every set, but the pair score loses 9 strongest-line picks.

### Exp 253 - exp 218 strength in the pair score, exp 252 strength for the reported value
SELECT_STRENGTH_COEF = the exp 218 coefficients with the signed last-bar gap, used only for the log-strength feature of the pair score; the reported strength uses STRENGTH_COEF (exp 252).
Sets 1-4: strongest line 317 / 196 / 292 / 619 = 1424 / 2511 (0.567, same as exp 247), one of Finviz's lines 335 / 215 / 312 / 646 = 1508, given a match status 0.970 / 0.963 / 0.946 / 0.947, bounces 0.839 / 0.795 / 0.856 / 0.830, exact x1 and y2 +-1 0.693 / 0.623 / 0.679 / 0.633, strength within x2 0.630 / 0.647 / 0.599 / 0.615 (pooled 934 / 1508 = 0.619), kinds 4-11 presence 0.700 / 0.677 / 0.706 / 0.715, kinds 12-15 0.941 / 0.922 / 0.926 / 0.941, kind 1 exact 0.421 / 0.360 / 0.388 / 0.388. Adopted: selection is unchanged from exp 247 and strength keeps the exp 252 gain. Unit tests pass (7).

## Session 7 (2026-12-11): restated after the container loss, kind 1 fit adopted
Exps 254-257 and the first kind 1 fit (exp 258) ran in a container that was lost in a reboot before anything was committed. Their scripts are gone; the results below are restated from the session summary and the kind 1 log on the ML node (~/fvr/k1fit.log). Only exp 255 and exp 258 were re-checked (cheap); the rest are not re-derived.
User note: the A/B cookie of the chart page only drives a promotion test; it has no effect on patterns.

### Exp 254 - live price from Nasdaq minute bars (restated; ~/minute_bars_1m/2026-12-10, 60 tickers, 2026-12-09, 8)
The Nasdaq minute price at the response's lastTime matches Finviz's served last price within cents. Finviz caches patterns per ticker: strengths are identical across fetches hours apart for XLY and SMR.
Strength carries a factor exp(-lambda |line - live price| / v), lambda about 0.08 (the cross-section's last-bar coefficient is 0.082, exp 252), with the price taken up to about 30 min before serving. It explains under 10% of the strength error. Nothing adopted (the live price is not in the response).

### Exp 255 - after-close refetch (restated; after_close_2026-12-11, fetched 12-11 08:15Z)
39 of 40 tickers have the same pattern set as in the 12-10 in-session fetch although the served close changed in 33. Status values fit the final close in 19 of 20 cases; when the close fails, an earlier price of the day fits.
Re-check (any 12-10 fetch of the ticker incl. _b / _t snapshots; kind, x1, y1, y2, x3, y4 and bounces): 57 of 59 identical (ARCO, BAR differ), closes differ in 53, but strengths are identical in only 7. Line sets are cached; strength (and status) follow a price.

### Exp 256 - detect on a last bar rebuilt at the compute time (restated)
Rebuilding the last bar from minute bars as of the inferred compute time does not change line matches (30/80). Status given an exact line 0.967; kind 1 exact 14/36. No change to detect.

### Exp 257 - identical-geometry pairs and the cross-section (restated)
145 Finviz lines with identical pixel geometry across fetches: median |dlog S| 0.017; the live-price formula predicts the direction (corr 0.76) at about half the size.
Cross-section of 3277 Finviz lines: R^2 0.569, about 0.60 with free excursion weights. No change to detect.

### Exp 258 - kind 1 choice: joint candidate score (explore_k1fit.py; 984 windows with a Finviz kind 1, sets 1-4 plus after close)
Candidates: all half-gridlines in the range; Finviz's row is among them in 911. 27 features per level: swing votes at orders 5-25, one-sided bounce counts, bodies within 3/5/10 px, straddles, close crossings, distance to the close (in v) and to the middle, age of the last and first touch, and the body pivots within 9.5 px (count, span, top two orders, crossings between them, age of the last).
Top-1 (in-sample): current rule 388 (0.394); joint, conditional logit 394 (0.400), plus a direct search on top-1 466 (0.474), per set 106/221 50/125 89/196 198/397 23/45; pivot-line features only 422 / 441 (0.448); joint without the pivot-line features 400 / 443 (0.450). Held-out checks waived by the user.
The saved k1fit_weights_joint.npy holds the last family (without pivot-line features, 21 weights): the script named both files by the first word. The all-feature weights are the 3-decimal values in the log; on the old cache and on a cache rebuilt from the current repo they give 465 (0.473).

### Exp 259 - exp 258 weights in detect
_kind1_level scores every half-gridline with KIND1_WEIGHTS over KIND1_FEATURES (exp 258, logged values; logord and bmin weigh 0), ties to the nearest level, and still returns nothing without a swing of order >= 15. Strength keeps the exp 237 formula.
Kind 1 exact, sets 1/2/3/4/after close: 93/45/76/154/20 = 388 -> 106/50/88/198/23 = 465 of 984 (0.394 -> 0.473), up on every set. Same level, strength within x2: 194/388 (0.500) -> 243/465 (0.523); status 376/388 (0.969) -> 448/465 (0.963). Kinds 2-15 unchanged. Adopted; unit tests pass (7).
