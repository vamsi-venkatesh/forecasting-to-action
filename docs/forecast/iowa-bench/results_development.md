# Iowa benchmark results: development window (may be looked at; not the test)

Generated 2026-11-14T22:21:26Z by `tools/iowa_bench.py score` from the run records. Commit `431a381` (worker code uncommitted); Apple M4, 10 cores, 16.0 GB; python 3.12.13, pandas 2.3.3, numpy 2.5.3, pyarrow 25.0.1, scipy 1.18.1, statsforecast 2.1.1, mlforecast 1.1.0, lightgbm 4.7.0. **Every number here is development window.**

## Samples (seed 20261114, decision D1 proportional, nested; D2 census)

| list | series | smooth | erratic | intermittent | lumpy | sha256 of sorted ids |
|---|---:|---:|---:|---:|---:|---|
| in_100 | 100 | 1 | 0 | 71 | 28 | `cb90619c65e4a45e…` |
| in_1000 | 1,000 | 5 | 1 | 712 | 282 | `a7ebce64bba96ad4…` |
| in_10000 | 10,000 | 47 | 8 | 7,117 | 2,828 | `6ab1a2dfeddfe722…` |
| in_100000 | 100,000 | 474 | 78 | 71,176 | 28,272 | `ad08091acf195af9…` |
| census | 863 | 742 | 121 | 0 | 0 | `de05636bba277726…` |

Notes: **coverage_50:** not available on the scale path: rule2.py computes 50 % bounds and drops them before any file (forecast_worker/scale/rule2.py, '50 % is used by no later table or file'); rule 1 and the default path write one range (80 %) only. **pinball:** pinball_10 / pinball_90 use the 80 % range's lower / upper bound as the 10 % / 90 % quantile (assumes the range is the central 80 % interval); pinball_50_point uses the point forecast, which is a mean, not a median. Mean pinball loss in bottles per point.. **mase:** decision D2: MASE only in the smooth + erratic census and in classes with >= 100 series. **dollars:** decision D3: each series weighted by sum(sales_dollars) / sum(bottles) over the 52 weeks before the holdout. **classes:** per-class tables use the sample's class (I2 profile, history to the holdout start); the worker classifies at its first backtest origin and can differ (agreement reported). **common_points:** every method's figures in a table are on the points all methods of that panel forecast. **ma13:** the scale path fits moving_average_13 only for series it classes intermittent / lumpy; for the others the harness computes the same 13-week average at the same holdout origins (checked equal to the worker's rows where both exist; no range for the filled points).

## Panel `census` (development window)

863 series, 430,438 weekly rows; zero-filled weeks 67,324; negative weeks set to 0: 24 before the holdout, 0 in it; source rows after the last week read: 0. Leak check: True (last week 2025-10-20, holdout from 2025-09-01). Common holdout points: 6,888 (863 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 46.26 | 18.66 | 537.3 | 1320.9 | 1.6 | 0.0 | 18.2 | 0.5 | 1.3 | 1.6 | 0.2 | 20.0 | 0.0 |
| rule1 | finished | 46.15 | 18.7 | 409.3 | 1347.7 | 1.7 | — | 19.0 | 0.2 | 1.1 | 0.2 | 0.0 | 21.6 | 0.8 |

Selected: rule3 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; rule1 ets_theta

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.8041 | 0.9427 | 0.1146 | 0.6568 | 0.59 | 0.9184 | 5,134 | 0.9589 | 5,134 | 101.3046 | 4.9934 | 14.586 | 8.0371 | 6,888 | 863 |
| ma13 | 0.5444 | 0.6808 | 0.0601 | 0.4609 | 0.446 | 0.883 | 94 | 0.9362 | 94 | 48.8101 | 3.0268 | 10.2357 | 2.8984 | 6,888 | 863 |
| rule1 | 0.5427 | 0.6769 | 0.0696 | 0.46 | 0.4321 | 0.8938 | 5,170 | — | 0 | 89.3077 | 4.7001 | 10.2156 | 5.7105 | 6,888 | 863 |
| rule3 | 0.5452 | 0.6812 | 0.0941 | 0.4641 | 0.4334 | 0.8944 | 5,170 | 0.9478 | 5,170 | 82.6585 | 3.9543 | 10.3068 | 5.7588 | 6,888 | 863 |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 742 | True | snaive | 0.8427 | 0.9611 | 0.1216 | 0.648 | 0.9163 (4,408) | 105.9583 |
| smooth | 742 | True | ma13 | 0.5673 | 0.6882 | 0.051 | 0.4449 | 0.8659 (82) | 49.728 |
| smooth | 742 | True | rule1 | 0.5698 | 0.6914 | 0.0675 | 0.4502 | 0.8965 (4,444) | 91.5656 |
| smooth | 742 | True | rule3 | 0.5734 | 0.6972 | 0.0928 | 0.4558 | 0.8954 (4,444) | 85.7345 |
| erratic | 121 | True | snaive | 0.5672 | 0.8304 | 0.0512 | 0.7367 | 0.9311 (726) | 73.0496 |
| erratic | 121 | True | ma13 | 0.4043 | 0.6357 | 0.1434 | 0.6069 | 1.0 (12) | 42.5385 |
| erratic | 121 | True | rule1 | 0.3766 | 0.5877 | 0.0888 | 0.5495 | 0.8774 (726) | 75.4866 |
| erratic | 121 | True | rule3 | 0.3719 | 0.5831 | 0.1056 | 0.54 | 0.8884 (726) | 63.8294 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| A3 rule3 vs rule1 | 863 | 0.4283 | 0.4273 | 0.00096 | [-0.0015, 0.00339] | 0.971358 | 435 / 428 | 0.5447 | 0.5422 | 0.46 |
| rule3 vs seasonal naive | 863 | 0.4288 | 0.8427 | -0.41389 | [-0.45913, -0.37108] | 0.0 | 751 / 112 | 0.5452 | 0.8041 | -32.2 |
| rule3 vs 13-week average | 863 | 0.4283 | 0.4422 | -0.01393 | [-0.03116, -0.00081] | 0.557087 | 442 / 421 | 0.5447 | 0.5438 | 0.16 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 128, 'checked_points': 128, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 847, 'filled_points': 6776} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 845 of 863; {'erratic->erratic': 118, 'erratic->lumpy': 2, 'erratic->smooth': 1, 'smooth->erratic': 1, 'smooth->intermittent': 14, 'smooth->smooth': 727}.

Point checks: ma13: 6904 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule1: 6904 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 6904 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 6888 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0

## Panel `n100` (development window)

100 series, 44,159 weekly rows; zero-filled weeks 35,632; negative weeks set to 0: 0 before the holdout, 0 in it; source rows after the last week read: 0. Leak check: True (last week 2025-10-20, holdout from 2025-09-01). Common holdout points: 796 (100 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 6.43 | 15.55 | 267.0 | 1243.9 | 0.2 | 0.0 | 2.5 | 0.1 | 0.3 | 1.1 | 0.1 | 0.6 | 0.0 |
| rule1 | finished | 3.99 | 25.06 | 142.5 | 1232.0 | 0.2 | — | 2.2 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 |
| rule3_ces | finished | 14.56 | 6.87 | 273.4 | 1249.5 | 0.2 | 0.0 | 5.5 | 0.1 | 5.1 | 1.3 | 0.1 | 0.6 | 0.0 |
| default | finished | 157.71 | 0.63 | 292.1 | — | — | — | — | — | — | — | — | — | — |

Selected: rule3 {'smooth': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; rule1 seasonal_naive_52; rule3_ces {'smooth': 'r3_fast_ces', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; default lgbm_lags

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.906 | too few series | 1.8121 | 3.298 | 2.7715 | 0.9319 | 573 | 0.9756 | 573 | 25.5061 | 0.7654 | 2.9334 | 2.6613 | 796 | 100 |
| ma13 | 0.5535 | too few series | 2.5952 | 3.9673 | 3.495 | 0.9392 | 592 | 0.9679 | 592 | 20.6375 | 0.1662 | 3.5287 | 2.4073 | 796 | 100 |
| rule1 | 0.906 | too few series | 1.8121 | 3.298 | 2.7715 | 0.9319 | 573 | — | 0 | 44.2792 | 2.6428 | 2.9334 | 2.6613 | 796 | 100 |
| rule3 | 0.5448 | too few series | 2.1646 | 3.5023 | 3.114 | 0.9047 | 598 | 0.9565 | 598 | 19.8511 | 0.2009 | 3.1152 | 2.271 | 796 | 100 |
| rule3_ces | 0.5447 | too few series | 2.1666 | 3.5018 | 3.1136 | 0.9047 | 598 | 0.9582 | 598 | 19.8511 | 0.2008 | 3.1147 | 2.2705 | 796 | 100 |
| default | 0.5677 | too few series | -0.6866 | 1.1828 | 1.1914 | 0.8342 | 796 | — | 0 | 29.401 | 1.6053 | 1.052 | 1.821 | 796 | 100 |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 1 | False | snaive | 0.9613 | too few series | -0.2143 | 0.6429 | 1.0 (6) | 54.0 |
| smooth | 1 | False | ma13 | 0.9343 | too few series | -0.0989 | 0.7253 | — (0) | — |
| smooth | 1 | False | rule1 | 0.9613 | too few series | -0.2143 | 0.6429 | 1.0 (6) | 72.0 |
| smooth | 1 | False | rule3 | 0.891 | too few series | -0.061 | 0.6757 | 0.8333 (6) | 44.5181 |
| smooth | 1 | False | rule3_ces | 0.8825 | too few series | -0.0436 | 0.6712 | 0.8333 (6) | 44.5154 |
| smooth | 1 | False | default | 1.3361 | too few series | -0.79 | 0.9831 | 0.625 (8) | 53.223 |
| intermittent | 71 | False | snaive | 0.9533 | too few series | 0.4848 | 2.2245 | 0.9373 (399) | 10.5288 |
| intermittent | 71 | False | ma13 | 0.5987 | too few series | 0.0795 | 1.6525 | 0.934 (424) | 7.0702 |
| intermittent | 71 | False | rule1 | 0.9533 | too few series | 0.4848 | 2.2245 | 0.9373 (399) | 17.1479 |
| intermittent | 71 | False | rule3 | 0.5891 | too few series | 0.1367 | 1.6997 | 0.9009 (424) | 7.3214 |
| intermittent | 71 | False | rule3_ces | 0.5891 | too few series | 0.1367 | 1.6997 | 0.9009 (424) | 7.3214 |
| intermittent | 71 | False | default | 0.6207 | too few series | -0.734 | 1.168 | 0.8298 (564) | 11.1174 |
| lumpy | 28 | False | snaive | 0.7841 | too few series | 6.0784 | 7.2269 | 0.9167 (168) | 60.0595 |
| lumpy | 28 | False | ma13 | 0.4251 | too few series | 10.1416 | 11.2702 | 0.9524 (168) | 54.8787 |
| lumpy | 28 | False | rule1 | 0.7841 | too few series | 6.0784 | 7.2269 | 0.9167 (168) | 107.7262 |
| lumpy | 28 | False | rule3 | 0.42 | too few series | 8.273 | 9.3317 | 0.9167 (168) | 50.5927 |
| lumpy | 28 | False | rule3_ces | 0.42 | too few series | 8.273 | 9.3317 | 0.9167 (168) | 50.5927 |
| lumpy | 28 | False | default | 0.4058 | too few series | -0.5197 | 1.3138 | 0.8527 (224) | 74.5857 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| A2 rule3 vs default | 100 | 0.5094 | 0.5528 | -0.04341 | [-0.10291, 0.02361] | 0.018682 | 59 / 41 | 0.5444 | 0.568 | -4.16 |
| A3 rule3 vs rule1 | 100 | 0.5096 | 1.1818 | -0.67221 | [-0.87664, -0.49906] | 0.0 | 85 / 15 | 0.5448 | 0.906 | -39.87 |
| rule3 vs seasonal naive | 100 | 0.5096 | 1.1818 | -0.67221 | [-0.87664, -0.49906] | 0.0 | 85 / 15 | 0.5448 | 0.906 | -39.87 |
| rule3 vs 13-week average | 100 | 0.5094 | 0.5226 | -0.01321 | [-0.03281, 0.00456] | 0.367673 | 50 / 50 | 0.5444 | 0.5529 | -1.55 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 792, 'checked_points': 792, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 1, 'filled_points': 8} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 97 of 100; {'intermittent->intermittent': 70, 'intermittent->lumpy': 1, 'lumpy->intermittent': 2, 'lumpy->lumpy': 26, 'smooth->smooth': 1}.

Point checks: default: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; ma13: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule1: 796 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3_ces: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 796 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0

## Panel `n1000` (development window)

1,000 series, 437,322 weekly rows; zero-filled weeks 348,526; negative weeks set to 0: 10 before the holdout, 0 in it; source rows after the last week read: 0. Leak check: True (last week 2025-10-20, holdout from 2025-09-01). Common holdout points: 7,988 (1,000 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 29.26 | 34.18 | 790.1 | 1359.7 | 1.6 | 0.0 | 15.5 | 0.5 | 1.7 | 2.1 | 0.2 | 4.1 | 0.0 |
| rule1 | finished | 19.56 | 51.12 | 437.9 | 1335.9 | 1.5 | — | 15.2 | 0.2 | 0.1 | 0.2 | 0.0 | 0.0 | 0.8 |
| rule3_ces | finished | 117.07 | 8.54 | 770.1 | 1308.3 | 1.6 | 0.0 | 50.4 | 0.6 | 53.9 | 2.4 | 0.2 | 4.1 | 0.0 |
| default | finished | 1631.9 | 0.61 | 941.9 | — | — | — | — | — | — | — | — | — | — |

Selected: rule3 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; rule1 seasonal_naive_52; rule3_ces {'smooth': 'r3_fast_ces', 'erratic': 'r3_fast_ces', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; default lgbm_lags

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.8286 | too few series | 0.2223 | 1.4609 | 1.5124 | 0.9275 | 5,864 | 0.9673 | 5,864 | 14.4751 | 0.7278 | 1.8724 | 1.6386 | 7,988 | 1,000 |
| ma13 | 0.5743 | too few series | 0.2896 | 1.4665 | 1.5376 | 0.9221 | 5,958 | 0.9604 | 5,958 | 9.9647 | 0.2179 | 1.8796 | 1.4131 | 7,988 | 1,000 |
| rule1 | 0.8286 | too few series | 0.2223 | 1.4609 | 1.5124 | 0.9275 | 5,864 | — | 0 | 24.162 | 1.6965 | 1.8724 | 1.6386 | 7,988 | 1,000 |
| rule3 | 0.5632 | too few series | 0.2601 | 1.4201 | 1.4953 | 0.9064 | 5,994 | 0.9533 | 5,994 | 10.8868 | 0.2342 | 1.8201 | 1.4653 | 7,988 | 1,000 |
| rule3_ces | 0.5632 | too few series | 0.2593 | 1.419 | 1.4946 | 0.9064 | 5,994 | 0.9533 | 5,994 | 10.8966 | 0.235 | 1.8187 | 1.4655 | 7,988 | 1,000 |
| default | 0.5627 | too few series | -0.671 | 0.9743 | 1.0647 | 0.8792 | 7,988 | — | 0 | 14.3591 | 0.8945 | 1.2487 | 1.2653 | 7,988 | 1,000 |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 5 | False | snaive | 0.7177 | too few series | 0.1364 | 0.4161 | 1.0 (30) | 285.6 |
| smooth | 5 | False | ma13 | 0.6056 | too few series | 0.1684 | 0.6665 | — (0) | — |
| smooth | 5 | False | rule1 | 0.7177 | too few series | 0.1364 | 0.4161 | 1.0 (30) | 410.4 |
| smooth | 5 | False | rule3 | 0.6009 | too few series | 0.1904 | 0.6638 | 0.9667 (30) | 207.4286 |
| smooth | 5 | False | rule3_ces | 0.5994 | too few series | 0.1858 | 0.6575 | 0.9667 (30) | 209.1775 |
| smooth | 5 | False | default | 0.8756 | too few series | -0.4265 | 0.4428 | 0.8 (40) | 387.6076 |
| erratic | 1 | False | snaive | 0.3827 | too few series | 0.4286 | 1.5714 | 1.0 (6) | 23.0 |
| erratic | 1 | False | ma13 | 0.1195 | too few series | 0.0989 | 0.4505 | — (0) | — |
| erratic | 1 | False | rule1 | 0.3827 | too few series | 0.4286 | 1.5714 | 1.0 (6) | 36.0 |
| erratic | 1 | False | rule3 | 0.1393 | too few series | 0.3786 | 0.6328 | 1.0 (6) | 16.3497 |
| erratic | 1 | False | rule3_ces | 0.1411 | too few series | 0.3768 | 0.6266 | 1.0 (6) | 17.3682 |
| erratic | 1 | False | default | 0.1797 | too few series | -0.7984 | 0.8895 | 0.875 (8) | 21.9814 |
| intermittent | 712 | True | snaive | 0.8741 | too few series | 0.1306 | 1.5681 | 0.9288 (4,142) | 10.5792 |
| intermittent | 712 | True | ma13 | 0.5911 | too few series | 0.1298 | 1.4011 | 0.9276 (4,266) | 7.7905 |
| intermittent | 712 | True | rule1 | 0.8741 | too few series | 0.1306 | 1.5681 | 0.9288 (4,142) | 17.6717 |
| intermittent | 712 | True | rule3 | 0.5828 | too few series | 0.1444 | 1.4052 | 0.9076 (4,266) | 7.9401 |
| intermittent | 712 | True | rule3_ces | 0.5828 | too few series | 0.1444 | 1.4052 | 0.9076 (4,266) | 7.9401 |
| intermittent | 712 | True | default | 0.5838 | too few series | -0.6913 | 1.0832 | 0.8848 (5,684) | 10.3792 |
| lumpy | 282 | True | snaive | 0.7173 | too few series | 0.4285 | 1.8521 | 0.9229 (1,686) | 19.1916 |
| lumpy | 282 | True | ma13 | 0.533 | too few series | 0.6367 | 2.0309 | 0.9084 (1,692) | 15.4467 |
| lumpy | 282 | True | rule1 | 0.7173 | too few series | 0.4285 | 1.8521 | 0.9229 (1,686) | 33.1922 |
| lumpy | 282 | True | rule3 | 0.5145 | too few series | 0.4998 | 1.8704 | 0.9019 (1,692) | 14.8123 |
| lumpy | 282 | True | rule3_ces | 0.5145 | too few series | 0.4998 | 1.8704 | 0.9019 (1,692) | 14.8123 |
| lumpy | 282 | True | default | 0.5052 | too few series | -0.7701 | 1.0793 | 0.8666 (2,256) | 17.7416 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| A2 rule3 vs default | 1000 | 0.6553 | 0.6972 | -0.0419 | [-0.05479, -0.02986] | 9.7e-05 | 502 / 498 | 0.5631 | 0.5625 | 0.1 |
| A3 rule3 vs rule1 | 1000 | 0.6555 | 1.1222 | -0.46676 | [-0.51912, -0.41423] | 0.0 | 804 / 196 | 0.5632 | 0.8286 | -32.03 |
| rule3 vs seasonal naive | 1000 | 0.6555 | 1.1222 | -0.46676 | [-0.51912, -0.41423] | 0.0 | 804 / 196 | 0.5632 | 0.8286 | -32.03 |
| rule3 vs 13-week average | 1000 | 0.6553 | 0.6751 | -0.01983 | [-0.02952, -0.01178] | 0.000101 | 525 / 475 | 0.5631 | 0.5743 | -1.96 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 7952, 'checked_points': 7952, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 6, 'filled_points': 48} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 986 of 1000; {'erratic->erratic': 1, 'intermittent->intermittent': 706, 'intermittent->lumpy': 6, 'lumpy->intermittent': 8, 'lumpy->lumpy': 274, 'smooth->smooth': 5}.

Point checks: default: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; ma13: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule1: 7988 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3_ces: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 7988 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0
