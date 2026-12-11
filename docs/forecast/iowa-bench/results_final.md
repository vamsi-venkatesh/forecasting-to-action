# Iowa benchmark results: final

Generated 2026-11-15T04:15:53Z by `tools/iowa_bench.py score` from the run records. Commit `f080312`; Apple M4, 10 cores, 16.0 GB; python 3.12.13, pandas 2.3.3, numpy 2.5.3, pyarrow 25.0.1, scipy 1.18.1, statsforecast 2.1.1, mlforecast 1.1.0, lightgbm 4.7.0. **Every number here is final.**

## Samples (seed 20261114, decision D1 proportional, nested; D2 census)

| list | series | smooth | erratic | intermittent | lumpy | sha256 of sorted ids |
|---|---:|---:|---:|---:|---:|---|
| in_100 | 100 | 1 | 0 | 71 | 28 | `535377829d310f72…` |
| in_1000 | 1,000 | 4 | 1 | 710 | 285 | `6eef909486693cbe…` |
| in_10000 | 10,000 | 44 | 8 | 7,098 | 2,850 | `b30635137f7241a7…` |
| in_100000 | 100,000 | 442 | 84 | 70,976 | 28,498 | `9afd7afa81fecfb7…` |
| census | 798 | 671 | 127 | 0 | 0 | `c2de42530f128c1e…` |

## Claims (computed from this file by `claims()`; final window; one look)

| claim | pass rule | measured | verdict | note |
|---|---|---|---|---|
| A1 | rule 3 overall RMSSE lower than both baselines (seasonal naive, 13-week average) at 10,000 series | rule 3 0.568; seasonal naive 0.8301; 13-week average 0.5722 | **PASS** |  |
| A2 | at 1,000 series rule 3 RMSSE not more than 1 % above the old default path's (reading 1), and the paired test (per-series squared scaled error, rule 3 minus default; bootstrap 95 % interval) does not show rule 3 worse, i.e. lower end of the interval not above 0 (reading 2). Both shown; both must pass; if they differ the verdict says so | RMSSE rule 3 0.5622 vs default 0.8437 (gap -33.36 %, literal |gap| <= 1 %: False); paired mean diff -0.56123, bootstrap 95 % [-0.64717, -0.48409], Wilcoxon p 0.0, rule 3 better on 812 series / default better on 188 | **PASS** | reading 1 passes, reading 2 passes |
| A3 | rule 3 overall RMSSE lower than rule 1 at 10,000 series | rule 3 0.568; rule 1 0.8301 | **PASS** |  |
| S1 | 10,000 series finish in under 15 min (900 s) on the Mac at 6 workers (rule 3, the default) | rule 3 325.8 s (5.43 min); rule 1 210.92 s | **PASS** |  |
| S2 | 100,000 series: the run finishes; time and peak memory recorded | finished in 3951.7 s; peak footprint (parent + workers) 15879.1 MB, parent 15879.1 MB; swap used max 4.94 GB | **PASS** |  |
| R1 | rule 3's 80 % ranges cover 75 to 85 % of holdout values per class, judged for classes with >= 100 series (D5): intermittent and lumpy on the 10,000 panel, smooth and erratic on the census | 10,000 smooth (n=44): no verdict (< 100 series); 10,000 erratic (n=8): no verdict (< 100 series); 10,000 intermittent (n=7098): 80 % coverage 0.9118 -> outside band; 10,000 lumpy (n=2850): 80 % coverage 0.9132 -> outside band; census smooth (n=671): 80 % coverage 0.8048 -> in band; census erratic (n=127): 80 % coverage 0.8058 -> in band | **FAIL** | ranges not validated on real data: 10,000 intermittent, 10,000 lumpy |
| B1 | overall bias (mean forecast minus mean actual, over mean actual) of rule 3 at 10,000 series no lower than -0.05 | overall +0.0841; per class smooth +0.0884, erratic -0.0191, intermittent +0.0900, lumpy +0.0741 | **PASS** |  |

## Timing and memory

| panel | method | series | status | wall s | series/s | load | classify | backtest | selection | tail | calibration | holdout | issue | write | peak footprint MB (parent + workers) | parent footprint MB | parent RSS MB | workers RSS MB (sum) | swap max GB | free disk min GB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| census | rule3 | 798 | finished | 47.78 | 16.7 | 1.5 | 0.0 | 19.5 | 0.1 | 1.2 | 2.0 | 0.1 | 20.4 | 0.0 | 1435.7 | 445.9 | 500.8 | 1301.7 | 2.62 | 21.59 |
| census | rule1 | 798 | finished | 26.48 | 30.14 | 1.6 | — | 20.1 | 0.2 | 0.1 | 0.2 | 0.0 | 2.0 | 0.8 | 1337.2 | 369.7 | 436.1 | 1279.2 | 2.62 | 21.6 |
| census | rule3_v1 | 798 | finished | 51.01 | 15.64 | 1.5 | 0.0 | 21.4 | 0.1 | 1.4 | 1.6 | 0.1 | 22.2 | 0.0 | 1447.5 | 457.2 | 512.2 | 1302.3 | 2.62 | 21.58 |
| n100 | rule3 | 100 | finished | 6.78 | 14.75 | 0.2 | 0.0 | 2.6 | 0.0 | 0.3 | 1.2 | 0.1 | 0.7 | 0.0 | 1119.7 | 184.9 | 242.8 | 1246.4 | 2.74 | 21.7 |
| n100 | rule1 | 100 | finished | 4.03 | 24.81 | 0.2 | — | 2.2 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 1028.3 | 104.1 | 143.8 | 1235.7 | 2.74 | 21.7 |
| n100 | rule3_ces | 100 | finished | 15.2 | 6.58 | 0.2 | 0.0 | 5.8 | 0.0 | 5.3 | 1.4 | 0.1 | 0.7 | 0.0 | 1137.6 | 199.4 | 254.5 | 1249.9 | 2.74 | 21.7 |
| n100 | default | 100 | finished | 183.95 | 0.54 | — | — | — | — | — | — | — | — | — | 216.9 | 207.5 | 290.7 | — | 2.74 | 21.7 |
| n1000 | rule3 | 1,000 | finished | 32.16 | 31.09 | 1.6 | 0.0 | 17.3 | 0.2 | 1.7 | 3.0 | 0.1 | 4.3 | 0.0 | 1621.3 | 557.7 | 613.7 | 1375.2 | 2.74 | 21.59 |
| n1000 | rule1 | 1,000 | finished | 20.92 | 47.8 | 1.6 | — | 16.5 | 0.2 | 0.1 | 0.2 | 0.0 | 0.0 | 0.8 | 1382.4 | 401.2 | 446.0 | 1292.7 | 2.74 | 21.65 |
| n1000 | rule3_ces | 1,000 | finished | 135.88 | 7.36 | 1.6 | 0.0 | 57.5 | 0.2 | 64.6 | 3.4 | 0.1 | 4.3 | 0.0 | 1537.4 | 469.6 | 581.3 | 1390.7 | 2.74 | 21.59 |
| n1000 | default | 1,000 | finished | 1566.28 | 0.64 | — | — | — | — | — | — | — | — | — | 777.2 | 768.0 | 922.8 | — | 2.74 | 21.58 |
| n1000 | rule3_v1 | 1,000 | finished | 31.1 | 32.15 | 1.6 | 0.0 | 17.4 | 0.2 | 1.8 | 2.0 | 0.1 | 4.3 | 0.0 | 1637.9 | 571.7 | 627.7 | 1377.9 | 2.62 | 21.56 |
| n10000 | rule3 | 10,000 | finished | 325.8 | 30.69 | 17.4 | 0.2 | 199.4 | 1.5 | 20.5 | 22.9 | 0.4 | 37.7 | 0.3 | 3835.2 | 1993.4 | 2031.2 | 1985.2 | 2.62 | 20.61 |
| n10000 | rule1 | 10,000 | finished | 210.92 | 47.41 | 17.4 | — | 179.5 | 1.8 | 1.0 | 1.3 | 0.1 | 0.4 | 7.5 | 4680.0 | 3198.3 | 3113.2 | 1771.4 | 2.62 | 21.14 |
| n10000 | rule3_ces | 10,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| n10000 | default | 10,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| n10000 | rule3_v1 | 10,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | rule3 | 100,000 | finished | 3951.7 | 25.31 | 189.4 | 2.0 | 2148.8 | 16.9 | 222.2 | 248.3 | 4.1 | 24.6 | 2.8 | 15879.1 | 15879.1 | 7673.8 | 3329.5 | 4.94 | 10.99 |
| n100000 | rule1 | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | rule3_ces | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | default | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | rule3_v1 | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

Log-log fit of wall seconds on series (sizes 100 to 100,000 that finished; the panels are nested proportional samples): rule3: slope 0.93 over sizes [100, 1000, 10000, 100000], seconds [6.78, 32.16, 325.8, 3951.7]; rule1: slope 0.859 over sizes [100, 1000, 10000], seconds [4.03, 20.92, 210.92]. One machine (Apple M4 laptop), not a server; one run per cell.


Notes: **coverage_50:** not available on the scale path: rule2.py computes 50 % bounds and drops them before any file (forecast_worker/scale/rule2.py, '50 % is used by no later table or file'); rule 1 and the default path write one range (80 %) only. **pinball:** pinball_10 / pinball_90 use the 80 % range's lower / upper bound as the 10 % / 90 % quantile (assumes the range is the central 80 % interval); pinball_50_point uses the point forecast, which is a mean, not a median. Mean pinball loss in bottles per point.. **mase:** decision D2: MASE only in the smooth + erratic census and in classes with >= 100 series. **dollars:** decision D3: each series weighted by sum(sales_dollars) / sum(bottles) over the 52 weeks before the holdout. **classes:** per-class tables use the sample's class (I2 profile, history to the holdout start); the worker classifies at its first backtest origin and can differ (agreement reported). **common_points:** every method's figures in a table are on the points all methods of that panel forecast. **ma13:** the scale path fits moving_average_13 only for series it classes intermittent / lumpy; for the others the harness computes the same 13-week average at the same holdout origins (checked equal to the worker's rows where both exist; no range for the filled points).

## Panel `census` (final)

798 series, 425,635 weekly rows; zero-filled weeks 66,586; negative weeks set to 0: 26 before the holdout, 0 in it; source rows after the last week read: 0. Leak check: True (last week 2026-10-19, holdout from 2026-08-31). Common holdout points: 6,384 (798 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 47.78 | 16.7 | 500.8 | 1301.7 | 1.5 | 0.0 | 19.5 | 0.1 | 1.2 | 2.0 | 0.1 | 20.4 | 0.0 |
| rule1 | finished | 26.48 | 30.14 | 436.1 | 1279.2 | 1.6 | — | 20.1 | 0.2 | 0.1 | 0.2 | 0.0 | 2.0 | 0.8 |
| rule3_v1 | finished | 51.01 | 15.64 | 512.2 | 1302.3 | 1.5 | 0.0 | 21.4 | 0.1 | 1.4 | 1.6 | 0.1 | 22.2 | 0.0 |


Selected: rule3 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'moving_average_13'}; rule1 ets; rule3_v1 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'moving_average_13'}

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.8217 | 0.9884 | 0.1627 | 0.7019 | 0.6464 | 0.8103 | 4,766 | 0.9068 | 4,766 | 81.5317 | 5.5214 | 14.4785 | 7.4567 | 6,384 | 798 |
| ma13 | 0.5757 | 0.7341 | 0.1131 | 0.5091 | 0.5014 | 0.9167 | 108 | 0.963 | 108 | 39.8682 | 2.1139 | 10.5026 | 2.4006 | 6,384 | 798 |
| rule1 | 0.5909 | 0.7546 | 0.1198 | 0.5081 | 0.4866 | 0.8626 | 4,788 | — | 0 | 76.5995 | 4.3068 | 10.4816 | 5.7415 | 6,384 | 798 |
| rule3 | 0.5811 | 0.7383 | 0.1209 | 0.5026 | 0.4775 | 0.8049 | 4,788 | 0.9006 | 4,788 | 61.3731 | 4.5805 | 10.3684 | 5.4246 | 6,384 | 798 |

### D7: bias with sign, and the share of actuals above the upper / below the lower bound

| scope | method | bias_rel | above_80 | below_80 | coverage_80 | above_90 | below_90 | coverage_90 | coverage_50 | ranged_50 | above_50 | below_50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | snaive | 0.1627 | 0.0919 | 0.0978 | 0.8103 | 0.047 | 0.0462 | 0.9068 | 0.5143 | 4,766 | 0.2289 | 0.2568 |
| overall | ma13 | 0.1131 | 0.0833 | 0.0 | 0.9167 | 0.037 | 0.0 | 0.963 | 0.75 | 108 | 0.25 | 0.0 |
| overall | rule1 | 0.1198 | 0.0702 | 0.0673 | 0.8626 | — | — | — | — | 0 | — | — |
| overall | rule3 | 0.1209 | 0.1011 | 0.094 | 0.8049 | 0.052 | 0.0474 | 0.9006 | 0.4891 | 4,788 | 0.2456 | 0.2652 |
| smooth | snaive | 0.1548 | 0.0949 | 0.0977 | 0.8074 | 0.0502 | 0.0477 | 0.9021 | 0.5112 | 4,004 | 0.2315 | 0.2572 |
| smooth | ma13 | 0.0764 | 0.0778 | 0.0 | 0.9222 | 0.0444 | 0.0 | 0.9556 | 0.7778 | 90 | 0.2222 | 0.0 |
| smooth | rule1 | 0.094 | 0.073 | 0.0688 | 0.8582 | — | — | — | — | 0 | — | — |
| smooth | rule3 | 0.1045 | 0.1048 | 0.0904 | 0.8048 | 0.0551 | 0.0435 | 0.9014 | 0.4831 | 4,026 | 0.2484 | 0.2685 |
| erratic | snaive | 0.2209 | 0.0761 | 0.0984 | 0.8255 | 0.0302 | 0.0381 | 0.9318 | 0.5302 | 762 | 0.2152 | 0.2546 |
| erratic | ma13 | 0.3829 | 0.1111 | 0.0 | 0.8889 | 0.0 | 0.0 | 1.0 | 0.6111 | 18 | 0.3889 | 0.0 |
| erratic | rule1 | 0.3094 | 0.0551 | 0.0591 | 0.8858 | — | — | — | — | 0 | — | — |
| erratic | rule3 | 0.2409 | 0.0814 | 0.1129 | 0.8058 | 0.0354 | 0.0682 | 0.8963 | 0.521 | 762 | 0.231 | 0.248 |

### Information only (not part of any claim): rule 3 with calibration v3 (default) vs v1, same points

| scope | calibration | rmsse | bias | coverage 80 | above 80 | below 80 | width 80 | coverage 90 | above 90 | below 90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | v3 (rule3) | 0.5811 | 0.1209 | 0.8049 | 0.1011 | 0.094 | 61.3731 | 0.9006 | 0.052 | 0.0474 |
| overall | v1 (rule3_v1) | 0.5811 | 0.1209 | 0.8574 | 0.0664 | 0.0762 | 72.468 | 0.9267 | 0.0405 | 0.0328 |
| smooth | v3 (rule3) | 0.6034 | 0.1045 | 0.8048 | 0.1048 | 0.0904 | 63.3326 | 0.9014 | 0.0551 | 0.0435 |
| smooth | v1 (rule3_v1) | 0.6034 | 0.1045 | 0.852 | 0.0676 | 0.0805 | 71.9548 | 0.9232 | 0.0417 | 0.035 |
| erratic | v3 (rule3) | 0.4633 | 0.2409 | 0.8058 | 0.0814 | 0.1129 | 51.0205 | 0.8963 | 0.0354 | 0.0682 |
| erratic | v1 (rule3_v1) | 0.4633 | 0.2409 | 0.8858 | 0.0604 | 0.0538 | 75.1792 | 0.9449 | 0.0341 | 0.021 |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 671 | True | snaive | 0.8678 | 1.0115 | 0.1548 | 0.683 | 0.8074 (4,004) | 84.8144 |
| smooth | 671 | True | ma13 | 0.5883 | 0.7099 | 0.0764 | 0.4622 | 0.9222 (90) | 44.3576 |
| smooth | 671 | True | rule1 | 0.6118 | 0.7485 | 0.094 | 0.4766 | 0.8582 (4,026) | 75.6706 |
| smooth | 671 | True | rule3 | 0.6034 | 0.7355 | 0.1045 | 0.475 | 0.8048 (4,026) | 63.3326 |
| erratic | 127 | True | snaive | 0.578 | 0.8664 | 0.2209 | 0.8407 | 0.8255 (762) | 64.2824 |
| erratic | 127 | True | ma13 | 0.5092 | 0.862 | 0.3829 | 0.8544 | 0.8889 (18) | 17.4211 |
| erratic | 127 | True | rule1 | 0.4805 | 0.7867 | 0.3094 | 0.7401 | 0.8858 (762) | 81.5073 |
| erratic | 127 | True | rule3 | 0.4633 | 0.753 | 0.2409 | 0.7053 | 0.8058 (762) | 51.0205 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| A3 rule3 vs rule1 | 798 | 0.4628 | 0.4834 | -0.02066 | [-0.03038, -0.01191] | 0.625565 | 370 / 428 | 0.5811 | 0.5909 | -1.66 |
| rule3 vs seasonal naive | 798 | 0.4628 | 0.8602 | -0.39747 | [-0.43862, -0.35847] | 0.0 | 700 / 98 | 0.5811 | 0.8217 | -29.29 |
| rule3 vs 13-week average | 798 | 0.4628 | 0.4668 | -0.00405 | [-0.02157, 0.01082] | 0.005423 | 366 / 429 | 0.5811 | 0.5757 | 0.93 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 144, 'checked_points': 144, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 780, 'filled_points': 6240} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 773 of 798; {'erratic->erratic': 118, 'erratic->lumpy': 3, 'erratic->smooth': 6, 'smooth->erratic': 1, 'smooth->intermittent': 15, 'smooth->smooth': 655}.

Point checks: ma13: 6384 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule1: 6384 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 6384 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3_v1: 6384 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 6384 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0

## Panel `n100` (final)

100 series, 44,691 weekly rows; zero-filled weeks 35,494; negative weeks set to 0: 2 before the holdout, 0 in it; source rows after the last week read: 0. Leak check: True (last week 2026-10-19, holdout from 2026-08-31). Common holdout points: 800 (100 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 6.78 | 14.75 | 242.8 | 1246.4 | 0.2 | 0.0 | 2.6 | 0.0 | 0.3 | 1.2 | 0.1 | 0.7 | 0.0 |
| rule1 | finished | 4.03 | 24.81 | 143.8 | 1235.7 | 0.2 | — | 2.2 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 |
| rule3_ces | finished | 15.2 | 6.58 | 254.5 | 1249.9 | 0.2 | 0.0 | 5.8 | 0.0 | 5.3 | 1.4 | 0.1 | 0.7 | 0.0 |
| default | finished | 183.95 | 0.54 | 290.7 | — | — | — | — | — | — | — | — | — | — |


Selected: rule3 {'smooth': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; rule1 naive; rule3_ces {'smooth': 'r3_fast_ces', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; default ets

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.8244 | too few series | 0.1489 | 1.4539 | 1.5797 | 0.9133 | 600 | 0.965 | 600 | 8.7449 | 0.2393 | 1.8619 | 1.2081 | 800 | 100 |
| ma13 | 0.4901 | too few series | 0.0698 | 1.2439 | 1.4039 | 0.9175 | 594 | 0.9697 | 594 | 7.9172 | 0.2367 | 1.593 | 0.9537 | 800 | 100 |
| rule1 | 0.5688 | too few series | 0.1166 | 1.1581 | 1.5076 | 0.97 | 600 | — | 0 | 20.14 | 1.0243 | 1.4831 | 1.2747 | 800 | 100 |
| rule3 | 0.497 | too few series | 0.1743 | 1.2768 | 1.4408 | 0.92 | 600 | 0.965 | 600 | 8.0864 | 0.2393 | 1.6351 | 0.9407 | 800 | 100 |
| rule3_ces | 0.4974 | too few series | 0.1744 | 1.2779 | 1.4421 | 0.9183 | 600 | 0.9633 | 600 | 8.0906 | 0.2393 | 1.6366 | 0.9414 | 800 | 100 |
| default | 0.4869 | too few series | 0.049 | 1.261 | 1.3977 | 0.9213 | 800 | — | 0 | 12.9375 | 0.6416 | 1.6149 | 0.9863 | 800 | 100 |

### D7: bias with sign, and the share of actuals above the upper / below the lower bound

| scope | method | bias_rel | above_80 | below_80 | coverage_80 | above_90 | below_90 | coverage_90 | coverage_50 | ranged_50 | above_50 | below_50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | snaive | 0.1489 | 0.0867 | 0.0 | 0.9133 | 0.035 | 0.0 | 0.965 | 0.8783 | 600 | 0.12 | 0.0017 |
| overall | ma13 | 0.0698 | 0.0825 | 0.0 | 0.9175 | 0.0303 | 0.0 | 0.9697 | 0.8333 | 594 | 0.1667 | 0.0 |
| overall | rule1 | 0.1166 | 0.0167 | 0.0133 | 0.97 | — | — | — | — | 0 | — | — |
| overall | rule3 | 0.1743 | 0.08 | 0.0 | 0.92 | 0.035 | 0.0 | 0.965 | 0.775 | 600 | 0.22 | 0.005 |
| overall | rule3_ces | 0.1744 | 0.0817 | 0.0 | 0.9183 | 0.0367 | 0.0 | 0.9633 | 0.7783 | 600 | 0.22 | 0.0017 |
| overall | default | 0.049 | 0.0712 | 0.0075 | 0.9213 | — | — | — | — | 0 | — | — |
| smooth | snaive | 1.6 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.6667 | 6 | 0.1667 | 0.1667 |
| smooth | ma13 | 0.4154 | — | — | — | — | — | — | — | 0 | — | — |
| smooth | rule1 | -0.6 | 0.1667 | 0.0 | 0.8333 | — | — | — | — | 0 | — | — |
| smooth | rule3 | 1.0767 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.3333 | 6 | 0.1667 | 0.5 |
| smooth | rule3_ces | 1.0875 | 0.1667 | 0.0 | 0.8333 | 0.1667 | 0.0 | 0.8333 | 0.6667 | 6 | 0.1667 | 0.1667 |
| smooth | default | 1.1654 | 0.125 | 0.0 | 0.875 | — | — | — | — | 0 | — | — |
| intermittent | snaive | 0.0907 | 0.0892 | 0.0 | 0.9108 | 0.0352 | 0.0 | 0.9648 | 0.8826 | 426 | 0.1174 | 0.0 |
| intermittent | ma13 | 0.0376 | 0.0892 | 0.0 | 0.9108 | 0.0305 | 0.0 | 0.9695 | 0.8216 | 426 | 0.1784 | 0.0 |
| intermittent | rule1 | 0.1057 | 0.0094 | 0.0094 | 0.9812 | — | — | — | — | 0 | — | — |
| intermittent | rule3 | 0.1497 | 0.0869 | 0.0 | 0.9131 | 0.0376 | 0.0 | 0.9624 | 0.7629 | 426 | 0.2371 | 0.0 |
| intermittent | rule3_ces | 0.1497 | 0.0869 | 0.0 | 0.9131 | 0.0376 | 0.0 | 0.9624 | 0.7629 | 426 | 0.2371 | 0.0 |
| intermittent | default | 0.0219 | 0.0792 | 0.0106 | 0.9102 | — | — | — | — | 0 | — | — |
| lumpy | snaive | 0.2667 | 0.0833 | 0.0 | 0.9167 | 0.0357 | 0.0 | 0.9643 | 0.875 | 168 | 0.125 | 0.0 |
| lumpy | ma13 | 0.1678 | 0.0655 | 0.0 | 0.9345 | 0.0298 | 0.0 | 0.9702 | 0.8631 | 168 | 0.1369 | 0.0 |
| lumpy | rule1 | 0.2095 | 0.0298 | 0.0238 | 0.9464 | — | — | — | — | 0 | — | — |
| lumpy | rule3 | 0.2035 | 0.0655 | 0.0 | 0.9345 | 0.0298 | 0.0 | 0.9702 | 0.8214 | 168 | 0.1786 | 0.0 |
| lumpy | rule3_ces | 0.2035 | 0.0655 | 0.0 | 0.9345 | 0.0298 | 0.0 | 0.9702 | 0.8214 | 168 | 0.1786 | 0.0 |
| lumpy | default | 0.0727 | 0.0491 | 0.0 | 0.9509 | — | — | — | — | 0 | — | — |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 1 | False | snaive | 1.5785 | too few series | 1.6 | 3.2 | 1.0 (6) | 33.0 |
| smooth | 1 | False | ma13 | 0.855 | too few series | 0.4154 | 1.7846 | — (0) | — |
| smooth | 1 | False | rule1 | 0.7755 | too few series | -0.6 | 1.2 | 0.8333 (6) | 38.6667 |
| smooth | 1 | False | rule3 | 0.8786 | too few series | 1.0767 | 2.1913 | 1.0 (6) | 24.442 |
| smooth | 1 | False | rule3_ces | 0.9161 | too few series | 1.0875 | 2.2706 | 0.8333 (6) | 24.8654 |
| smooth | 1 | False | default | 0.8834 | too few series | 1.1654 | 2.2272 | 0.875 (8) | 18.1467 |
| intermittent | 71 | False | snaive | 0.8308 | too few series | 0.0907 | 1.3577 | 0.9108 (426) | 9.3697 |
| intermittent | 71 | False | ma13 | 0.4785 | too few series | 0.0376 | 1.2066 | 0.9108 (426) | 8.8772 |
| intermittent | 71 | False | rule1 | 0.5375 | too few series | 0.1057 | 1.055 | 0.9812 (426) | 19.9577 |
| intermittent | 71 | False | rule3 | 0.4943 | too few series | 0.1497 | 1.2452 | 0.9131 (426) | 8.8857 |
| intermittent | 71 | False | rule3_ces | 0.4943 | too few series | 0.1497 | 1.2452 | 0.9131 (426) | 8.8857 |
| intermittent | 71 | False | default | 0.4815 | too few series | 0.0219 | 1.2329 | 0.9102 (568) | 12.1711 |
| lumpy | 28 | False | snaive | 0.7812 | too few series | 0.2667 | 1.6952 | 0.9167 (168) | 6.2941 |
| lumpy | 28 | False | ma13 | 0.5062 | too few series | 0.1678 | 1.3476 | 0.9345 (168) | 5.4828 |
| lumpy | 28 | False | rule1 | 0.641 | too few series | 0.2095 | 1.5476 | 0.9464 (168) | 19.9405 |
| lumpy | 28 | False | rule3 | 0.4903 | too few series | 0.2035 | 1.3319 | 0.9345 (168) | 5.4755 |
| lumpy | 28 | False | rule3_ces | 0.4903 | too few series | 0.2035 | 1.3319 | 0.9345 (168) | 5.4755 |
| lumpy | 28 | False | default | 0.4864 | too few series | 0.0727 | 1.2989 | 0.9509 (224) | 14.6948 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| A2 rule3 vs default | 100 | 0.3706 | 0.3741 | -0.00353 | [-0.01765, 0.00865] | 0.142996 | 42 / 58 | 0.497 | 0.4869 | 2.08 |
| A3 rule3 vs rule1 | 100 | 0.3706 | 0.6454 | -0.27478 | [-0.49811, -0.1143] | 0.000447 | 61 / 39 | 0.497 | 0.5688 | -12.63 |
| rule3 vs seasonal naive | 100 | 0.3706 | 0.8927 | -0.52213 | [-0.67398, -0.39065] | 0.0 | 88 / 12 | 0.497 | 0.8244 | -39.71 |
| rule3 vs 13-week average | 100 | 0.3706 | 0.3769 | -0.00628 | [-0.02036, 0.00657] | 0.669851 | 48 / 52 | 0.497 | 0.4901 | 1.42 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 792, 'checked_points': 792, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 1, 'filled_points': 8} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 100 of 100; {'intermittent->intermittent': 71, 'lumpy->lumpy': 28, 'smooth->smooth': 1}.

Point checks: default: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; ma13: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule1: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3_ces: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 800 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0

## Panel `n1000` (final)

1,000 series, 446,230 weekly rows; zero-filled weeks 357,549; negative weeks set to 0: 14 before the holdout, 0 in it; source rows after the last week read: 0. Leak check: True (last week 2026-10-19, holdout from 2026-08-31). Common holdout points: 7,984 (1,000 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 32.16 | 31.09 | 613.7 | 1375.2 | 1.6 | 0.0 | 17.3 | 0.2 | 1.7 | 3.0 | 0.1 | 4.3 | 0.0 |
| rule1 | finished | 20.92 | 47.8 | 446.0 | 1292.7 | 1.6 | — | 16.5 | 0.2 | 0.1 | 0.2 | 0.0 | 0.0 | 0.8 |
| rule3_ces | finished | 135.88 | 7.36 | 581.3 | 1390.7 | 1.6 | 0.0 | 57.5 | 0.2 | 64.6 | 3.4 | 0.1 | 4.3 | 0.0 |
| default | finished | 1566.28 | 0.64 | 922.8 | — | — | — | — | — | — | — | — | — | — |
| rule3_v1 | finished | 31.1 | 32.15 | 627.7 | 1377.9 | 1.6 | 0.0 | 17.4 | 0.2 | 1.8 | 2.0 | 0.1 | 4.3 | 0.0 |


Selected: rule3 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; rule1 seasonal_naive_52; rule3_ces {'smooth': 'r3_fast_ces', 'erratic': 'r3_fast_ces', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; default seasonal_naive_52; rule3_v1 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.8437 | too few series | 0.008 | 1.3734 | 1.285 | 0.9104 | 5,882 | 0.9549 | 5,882 | 10.3227 | 0.3141 | 2.0767 | 1.7459 | 7,984 | 1,000 |
| ma13 | 0.5677 | too few series | -0.0428 | 1.2281 | 1.1839 | 0.9094 | 5,962 | 0.9562 | 5,962 | 8.4395 | 0.2756 | 1.8571 | 1.552 | 7,984 | 1,000 |
| rule1 | 0.8437 | too few series | 0.008 | 1.3734 | 1.285 | 0.9315 | 5,882 | — | 0 | 23.4254 | 1.8067 | 2.0767 | 1.6905 | 7,984 | 1,000 |
| rule3 | 0.5622 | too few series | -0.0397 | 1.2366 | 1.1839 | 0.9075 | 5,992 | 0.9559 | 5,992 | 8.8626 | 0.3072 | 1.8699 | 1.5781 | 7,984 | 1,000 |
| rule3_ces | 0.5622 | too few series | -0.039 | 1.2373 | 1.1874 | 0.9077 | 5,992 | 0.9559 | 5,992 | 8.8705 | 0.3075 | 1.871 | 1.5791 | 7,984 | 1,000 |
| default | 0.8437 | too few series | 0.008 | 1.3734 | 1.285 | 0.8458 | 7,920 | — | 0 | 21.3861 | 1.7073 | 2.0767 | 1.7881 | 7,984 | 1,000 |

### D7: bias with sign, and the share of actuals above the upper / below the lower bound

| scope | method | bias_rel | above_80 | below_80 | coverage_80 | above_90 | below_90 | coverage_90 | coverage_50 | ranged_50 | above_50 | below_50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | snaive | 0.008 | 0.0893 | 0.0003 | 0.9104 | 0.0449 | 0.0002 | 0.9549 | 0.8722 | 5,882 | 0.1263 | 0.0015 |
| overall | ma13 | -0.0428 | 0.0906 | 0.0 | 0.9094 | 0.0438 | 0.0 | 0.9562 | 0.8147 | 5,962 | 0.1853 | 0.0 |
| overall | rule1 | 0.008 | 0.0284 | 0.0401 | 0.9315 | — | — | — | — | 0 | — | — |
| overall | rule3 | -0.0397 | 0.092 | 0.0005 | 0.9075 | 0.0439 | 0.0002 | 0.9559 | 0.7525 | 5,992 | 0.2462 | 0.0013 |
| overall | rule3_ces | -0.039 | 0.092 | 0.0003 | 0.9077 | 0.0439 | 0.0002 | 0.9559 | 0.7527 | 5,992 | 0.246 | 0.0013 |
| overall | default | 0.008 | 0.0703 | 0.0838 | 0.8458 | — | — | — | — | 0 | — | — |
| smooth | snaive | 0.0398 | 0.1667 | 0.0833 | 0.75 | 0.0833 | 0.0417 | 0.875 | 0.375 | 24 | 0.25 | 0.375 |
| smooth | ma13 | -0.05 | — | — | — | — | — | — | — | 0 | — | — |
| smooth | rule1 | 0.0398 | 0.0417 | 0.0833 | 0.875 | — | — | — | — | 0 | — | — |
| smooth | rule3 | -0.0285 | 0.1667 | 0.125 | 0.7083 | 0.0417 | 0.0417 | 0.9167 | 0.375 | 24 | 0.3333 | 0.2917 |
| smooth | rule3_ces | -0.0208 | 0.1667 | 0.0417 | 0.7917 | 0.0417 | 0.0417 | 0.9167 | 0.4167 | 24 | 0.2917 | 0.2917 |
| smooth | default | 0.0398 | 0.125 | 0.2188 | 0.6562 | — | — | — | — | 0 | — | — |
| erratic | snaive | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 1.0 | 6 | 0.0 | 0.0 |
| erratic | ma13 | 0.0989 | — | — | — | — | — | — | — | 0 | — | — |
| erratic | rule1 | 0.0 | 0.0 | 0.0 | 1.0 | — | — | — | — | 0 | — | — |
| erratic | rule3 | -0.1527 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.6667 | 6 | 0.1667 | 0.1667 |
| erratic | rule3_ces | -0.1696 | 0.0 | 0.1667 | 0.8333 | 0.0 | 0.0 | 1.0 | 0.6667 | 6 | 0.1667 | 0.1667 |
| erratic | default | 0.0 | 0.0 | 0.0 | 1.0 | — | — | — | — | 0 | — | — |
| intermittent | snaive | -0.0196 | 0.0903 | 0.0 | 0.9097 | 0.0446 | 0.0 | 0.9554 | 0.8764 | 4,175 | 0.1236 | 0.0 |
| intermittent | ma13 | -0.0607 | 0.0893 | 0.0 | 0.9107 | 0.0447 | 0.0 | 0.9553 | 0.8051 | 4,254 | 0.1949 | 0.0 |
| intermittent | rule1 | -0.0196 | 0.0254 | 0.0359 | 0.9387 | — | — | — | — | 0 | — | — |
| intermittent | rule3 | -0.035 | 0.0912 | 0.0 | 0.9088 | 0.0449 | 0.0 | 0.9551 | 0.7541 | 4,254 | 0.2459 | 0.0 |
| intermittent | rule3_ces | -0.035 | 0.0912 | 0.0 | 0.9088 | 0.0449 | 0.0 | 0.9551 | 0.7541 | 4,254 | 0.2459 | 0.0 |
| intermittent | default | -0.0196 | 0.0819 | 0.0972 | 0.8209 | — | — | — | — | 0 | — | — |
| lumpy | snaive | 0.0642 | 0.0859 | 0.0 | 0.9141 | 0.0453 | 0.0 | 0.9547 | 0.8682 | 1,677 | 0.1318 | 0.0 |
| lumpy | ma13 | -0.0001 | 0.0937 | 0.0 | 0.9063 | 0.0416 | 0.0 | 0.9584 | 0.8384 | 1,708 | 0.1616 | 0.0 |
| lumpy | rule1 | 0.0642 | 0.0358 | 0.0501 | 0.9141 | — | — | — | — | 0 | — | — |
| lumpy | rule3 | -0.0514 | 0.0931 | 0.0 | 0.9069 | 0.0416 | 0.0 | 0.9584 | 0.7541 | 1,708 | 0.2459 | 0.0 |
| lumpy | rule3_ces | -0.0514 | 0.0931 | 0.0 | 0.9069 | 0.0416 | 0.0 | 0.9584 | 0.7541 | 1,708 | 0.2459 | 0.0 |
| lumpy | default | 0.0642 | 0.0411 | 0.049 | 0.9099 | — | — | — | — | 0 | — | — |

### Information only (not part of any claim): rule 3 with calibration v3 (default) vs v1, same points

| scope | calibration | rmsse | bias | coverage 80 | above 80 | below 80 | width 80 | coverage 90 | above 90 | below 90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | v3 (rule3) | 0.5615 | -0.0378 | 0.9077 | 0.0918 | 0.0005 | 8.8596 | 0.956 | 0.0438 | 0.0002 |
| overall | v1 (rule3_v1) | 0.5615 | -0.0378 | 0.904 | 0.0787 | 0.0173 | 9.9023 | 0.9478 | 0.0475 | 0.0047 |
| intermittent | v3 (rule3) | 0.5956 | -0.0322 | 0.9089 | 0.0911 | 0.0 | 8.8992 | 0.9552 | 0.0448 | 0.0 |
| intermittent | v1 (rule3_v1) | 0.5956 | -0.0322 | 0.908 | 0.0779 | 0.0141 | 9.599 | 0.9486 | 0.0477 | 0.0038 |
| lumpy | v3 (rule3) | 0.4764 | -0.0505 | 0.907 | 0.093 | 0.0 | 7.2997 | 0.9585 | 0.0415 | 0.0 |
| lumpy | v1 (rule3_v1) | 0.4764 | -0.0505 | 0.8947 | 0.0801 | 0.0251 | 9.0616 | 0.9474 | 0.0462 | 0.0064 |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 4 | False | snaive | 1.0312 | too few series | 0.0398 | 0.5249 | 0.75 (24) | 160.2634 |
| smooth | 4 | False | ma13 | 0.6571 | too few series | -0.05 | 0.3337 | — (0) | — |
| smooth | 4 | False | rule1 | 1.0312 | too few series | 0.0398 | 0.5249 | 0.875 (24) | 177.0 |
| smooth | 4 | False | rule3 | 0.7051 | too few series | -0.0285 | 0.374 | 0.7083 (24) | 99.4835 |
| smooth | 4 | False | rule3_ces | 0.7083 | too few series | -0.0208 | 0.373 | 0.7917 (24) | 100.739 |
| smooth | 4 | False | default | 1.0312 | too few series | 0.0398 | 0.5249 | 0.6562 (32) | 161.527 |
| erratic | 1 | False | snaive | 0.0559 | too few series | 0.0 | 0.2857 | 1.0 (6) | 70.0 |
| erratic | 1 | False | ma13 | 0.0382 | too few series | 0.0989 | 0.1923 | — (0) | — |
| erratic | 1 | False | rule1 | 0.0559 | too few series | 0.0 | 0.2857 | 1.0 (6) | 72.0 |
| erratic | 1 | False | rule3 | 0.0648 | too few series | -0.1527 | 0.3677 | 1.0 (6) | 62.8347 |
| erratic | 1 | False | rule3_ces | 0.0756 | too few series | -0.1696 | 0.4282 | 0.8333 (6) | 65.6817 |
| erratic | 1 | False | default | 0.0559 | too few series | 0.0 | 0.2857 | 1.0 (8) | 636.9148 |
| intermittent | 710 | True | snaive | 0.8836 | too few series | -0.0196 | 1.5061 | 0.9097 (4,175) | 9.9166 |
| intermittent | 710 | True | ma13 | 0.5973 | too few series | -0.0607 | 1.3477 | 0.9107 (4,254) | 8.8253 |
| intermittent | 710 | True | rule1 | 0.8836 | too few series | -0.0196 | 1.5061 | 0.9387 (4,175) | 23.3907 |
| intermittent | 710 | True | rule3 | 0.5961 | too few series | -0.035 | 1.3713 | 0.9088 (4,254) | 8.9007 |
| intermittent | 710 | True | rule3_ces | 0.5961 | too few series | -0.035 | 1.3713 | 0.9088 (4,254) | 8.9007 |
| intermittent | 710 | True | default | 0.8836 | too few series | -0.0196 | 1.5061 | 0.8209 (5,616) | 18.2769 |
| lumpy | 285 | True | snaive | 0.7443 | too few series | 0.0642 | 1.535 | 0.9141 (1,677) | 8.9745 |
| lumpy | 285 | True | ma13 | 0.4945 | too few series | -0.0001 | 1.4455 | 0.9063 (1,708) | 7.4788 |
| lumpy | 285 | True | rule1 | 0.7443 | too few series | 0.0642 | 1.535 | 0.9141 (1,677) | 21.1401 |
| lumpy | 285 | True | rule3 | 0.4774 | too few series | -0.0514 | 1.3877 | 0.9069 (1,708) | 7.3046 |
| lumpy | 285 | True | rule3_ces | 0.4774 | too few series | -0.0514 | 1.3877 | 0.9069 (1,708) | 7.3046 |
| lumpy | 285 | True | default | 0.7443 | too few series | 0.0642 | 1.535 | 0.9099 (2,264) | 24.9427 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| A2 rule3 vs default | 1000 | 0.6067 | 1.1679 | -0.56123 | [-0.64717, -0.48409] | 0.0 | 812 / 188 | 0.5622 | 0.8437 | -33.36 |
| A3 rule3 vs rule1 | 1000 | 0.6067 | 1.1679 | -0.56123 | [-0.64717, -0.48409] | 0.0 | 812 / 188 | 0.5622 | 0.8437 | -33.36 |
| rule3 vs seasonal naive | 1000 | 0.6067 | 1.1679 | -0.56123 | [-0.64717, -0.48409] | 0.0 | 812 / 188 | 0.5622 | 0.8437 | -33.36 |
| rule3 vs 13-week average | 1000 | 0.6055 | 0.6193 | -0.0138 | [-0.01918, -0.00832] | 4e-05 | 528 / 472 | 0.5615 | 0.5672 | -0.99 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 7960, 'checked_points': 7960, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 5, 'filled_points': 40} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 983 of 1000; {'erratic->erratic': 1, 'intermittent->intermittent': 704, 'intermittent->lumpy': 6, 'lumpy->intermittent': 11, 'lumpy->lumpy': 274, 'smooth->smooth': 4}.

Point checks: default: 7984 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; ma13: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule1: 7984 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3_ces: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3_v1: 8000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 7984 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0

## Panel `n10000` (final)

10,000 series, 4,524,640 weekly rows; zero-filled weeks 3,650,715; negative weeks set to 0: 121 before the holdout, 4 in it; source rows after the last week read: 0. Leak check: True (last week 2026-10-19, holdout from 2026-08-31). Common holdout points: 79,908 (10,000 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 325.8 | 30.69 | 2031.2 | 1985.2 | 17.4 | 0.2 | 199.4 | 1.5 | 20.5 | 22.9 | 0.4 | 37.7 | 0.3 |
| rule1 | finished | 210.92 | 47.41 | 3113.2 | 1771.4 | 17.4 | — | 179.5 | 1.8 | 1.0 | 1.3 | 0.1 | 0.4 | 7.5 |
| rule3_ces | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — |
| default | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — |
| rule3_v1 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — |

- rule3_ces: not run by design
- default: not run by design
- rule3_v1: not run by design

Selected: rule3 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}; rule1 seasonal_naive_52

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.8301 | too few series | 0.061 | 1.4548 | 1.5001 | 0.9109 | 59,036 | 0.9562 | 59,036 | 10.4076 | 0.2802 | 1.9176 | 1.5888 | 79,908 | 10,000 |
| ma13 | 0.5722 | too few series | 0.0666 | 1.3345 | 1.3752 | 0.9119 | 59,624 | 0.9575 | 59,624 | 8.9213 | 0.2432 | 1.759 | 1.3974 | 79,908 | 10,000 |
| rule1 | 0.8301 | too few series | 0.061 | 1.4548 | 1.5001 | 0.9335 | 59,036 | — | 0 | 22.2113 | 1.6523 | 1.9176 | 1.6075 | 79,908 | 10,000 |
| rule3 | 0.568 | too few series | 0.0841 | 1.3469 | 1.3857 | 0.9114 | 59,954 | 0.957 | 59,954 | 9.3172 | 0.2721 | 1.7754 | 1.4258 | 79,908 | 10,000 |

### D7: bias with sign, and the share of actuals above the upper / below the lower bound

| scope | method | bias_rel | above_80 | below_80 | coverage_80 | above_90 | below_90 | coverage_90 | coverage_50 | ranged_50 | above_50 | below_50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | snaive | 0.061 | 0.0884 | 0.0007 | 0.9109 | 0.0435 | 0.0003 | 0.9562 | 0.8681 | 59,036 | 0.1302 | 0.0017 |
| overall | ma13 | 0.0666 | 0.0881 | 0.0 | 0.9119 | 0.0425 | 0.0 | 0.9575 | 0.8301 | 59,624 | 0.1699 | 0.0 |
| overall | rule1 | 0.061 | 0.0292 | 0.0374 | 0.9335 | — | — | — | — | 0 | — | — |
| overall | rule3 | 0.0841 | 0.0879 | 0.0007 | 0.9114 | 0.0426 | 0.0004 | 0.957 | 0.7519 | 59,954 | 0.2464 | 0.0017 |
| smooth | snaive | 0.1429 | 0.098 | 0.1373 | 0.7647 | 0.0549 | 0.0471 | 0.898 | 0.4235 | 255 | 0.251 | 0.3255 |
| smooth | ma13 | 0.0721 | — | — | — | — | — | — | — | 0 | — | — |
| smooth | rule1 | 0.1429 | 0.0275 | 0.0471 | 0.9255 | — | — | — | — | 0 | — | — |
| smooth | rule3 | 0.0884 | 0.1098 | 0.1326 | 0.7576 | 0.0455 | 0.072 | 0.8826 | 0.4129 | 264 | 0.2841 | 0.303 |
| erratic | snaive | 0.3776 | 0.0625 | 0.0833 | 0.8542 | 0.0417 | 0.0625 | 0.8958 | 0.5417 | 48 | 0.2292 | 0.2292 |
| erratic | ma13 | 0.0286 | — | — | — | — | — | — | — | 0 | — | — |
| erratic | rule1 | 0.3776 | 0.0417 | 0.0833 | 0.875 | — | — | — | — | 0 | — | — |
| erratic | rule3 | -0.0191 | 0.125 | 0.125 | 0.75 | 0.0833 | 0.0833 | 0.8333 | 0.5 | 48 | 0.2292 | 0.2708 |
| intermittent | snaive | 0.0684 | 0.0885 | 0.0 | 0.9115 | 0.0439 | 0.0 | 0.9561 | 0.8749 | 41,784 | 0.125 | 0.0001 |
| intermittent | ma13 | 0.0586 | 0.0886 | 0.0 | 0.9114 | 0.0429 | 0.0 | 0.9571 | 0.8263 | 42,540 | 0.1737 | 0.0 |
| intermittent | rule1 | 0.0684 | 0.0255 | 0.0334 | 0.9411 | — | — | — | — | 0 | — | — |
| intermittent | rule3 | 0.09 | 0.0882 | 0.0 | 0.9118 | 0.0429 | 0.0 | 0.9571 | 0.7506 | 42,552 | 0.2493 | 0.0001 |
| lumpy | snaive | 0.017 | 0.0881 | 0.0001 | 0.9117 | 0.0424 | 0.0001 | 0.9575 | 0.8589 | 16,949 | 0.141 | 0.0002 |
| lumpy | ma13 | 0.0802 | 0.0871 | 0.0 | 0.9129 | 0.0416 | 0.0 | 0.9584 | 0.8394 | 17,084 | 0.1606 | 0.0 |
| lumpy | rule1 | 0.017 | 0.0382 | 0.047 | 0.9148 | — | — | — | — | 0 | — | — |
| lumpy | rule3 | 0.0741 | 0.0868 | 0.0001 | 0.9132 | 0.0419 | 0.0 | 0.9581 | 0.7613 | 17,090 | 0.2384 | 0.0004 |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 44 | False | snaive | 0.9784 | too few series | 0.1429 | 0.6137 | 0.7647 (255) | 108.3442 |
| smooth | 44 | False | ma13 | 0.7005 | too few series | 0.0721 | 0.4488 | — (0) | — |
| smooth | 44 | False | rule1 | 0.9784 | too few series | 0.1429 | 0.6137 | 0.9255 (255) | 134.7529 |
| smooth | 44 | False | rule3 | 0.7196 | too few series | 0.0884 | 0.458 | 0.7576 (264) | 81.4087 |
| erratic | 8 | False | snaive | 0.4601 | too few series | 0.3776 | 0.8671 | 0.8542 (48) | 48.6335 |
| erratic | 8 | False | ma13 | 0.3687 | too few series | 0.0286 | 0.6791 | — (0) | — |
| erratic | 8 | False | rule1 | 0.4601 | too few series | 0.3776 | 0.8671 | 0.875 (48) | 76.6667 |
| erratic | 8 | False | rule3 | 0.3668 | too few series | -0.0191 | 0.7277 | 0.75 (48) | 47.7978 |
| intermittent | 7098 | True | snaive | 0.8801 | too few series | 0.0684 | 1.5267 | 0.9115 (41,784) | 9.6393 |
| intermittent | 7098 | True | ma13 | 0.6045 | too few series | 0.0586 | 1.4211 | 0.9114 (42,540) | 8.5995 |
| intermittent | 7098 | True | rule1 | 0.8801 | too few series | 0.0684 | 1.5267 | 0.9411 (41,784) | 20.0841 |
| intermittent | 7098 | True | rule3 | 0.6024 | too few series | 0.09 | 1.442 | 0.9118 (42,552) | 8.7368 |
| lumpy | 2850 | True | snaive | 0.7044 | too few series | 0.017 | 1.5839 | 0.9117 (16,949) | 10.7199 |
| lumpy | 2850 | True | ma13 | 0.4904 | too few series | 0.0802 | 1.4516 | 0.9129 (17,084) | 9.7227 |
| lumpy | 2850 | True | rule1 | 0.7044 | too few series | 0.017 | 1.5839 | 0.9148 (16,949) | 25.608 |
| lumpy | 2850 | True | rule3 | 0.4806 | too few series | 0.0741 | 1.4489 | 0.9132 (17,090) | 9.5407 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| A3 rule3 vs rule1 | 10000 | 0.6746 | 1.1914 | -0.51679 | [-0.53959, -0.49486] | 0.0 | 8024 / 1976 | 0.568 | 0.8301 | -31.58 |
| rule3 vs seasonal naive | 10000 | 0.6746 | 1.1914 | -0.51679 | [-0.53959, -0.49486] | 0.0 | 8024 / 1976 | 0.568 | 0.8301 | -31.58 |
| rule3 vs 13-week average | 10000 | 0.674 | 0.6868 | -0.01278 | [-0.01507, -0.01044] | 0.0 | 5008 / 4992 | 0.568 | 0.5723 | -0.74 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 79560, 'checked_points': 79560, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 55, 'filled_points': 440} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 9852 of 10000; {'erratic->erratic': 8, 'intermittent->intermittent': 7037, 'intermittent->lumpy': 59, 'intermittent->smooth': 2, 'lumpy->intermittent': 86, 'lumpy->lumpy': 2763, 'lumpy->smooth': 1, 'smooth->smooth': 44}.

Point checks: ma13: 80000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule1: 79908 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 80000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 79908 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0

## Panel `n100000` (final)

100,000 series, 45,430,716 weekly rows; zero-filled weeks 36,626,043; negative weeks set to 0: 1190 before the holdout, 36 in it; source rows after the last week read: 0. Leak check: True (last week 2026-10-19, holdout from 2026-08-31). Common holdout points: 799,228 (100,000 series).

### Runs

| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rule3 | finished | 3951.7 | 25.31 | 7673.8 | 3329.5 | 189.4 | 2.0 | 2148.8 | 16.9 | 222.2 | 248.3 | 4.1 | 24.6 | 2.8 |
| rule1 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — |
| rule3_ces | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — |
| default | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — |
| rule3_v1 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — | — |

- rule1: not run by design
- rule3_ces: not run by design
- default: not run by design
- rule3_v1: not run by design

Selected: rule3 {'smooth': 'r3_fast', 'erratic': 'r3_fast', 'intermittent': 'r3_slow', 'lumpy': 'r3_slow'}

### All series, common points

| method | rmsse | mase | bias_rel | wape_bottles | wape_dollars | coverage_80 | ranged_80 | coverage_90 | ranged_90 | width_80 | pinball_10 | pinball_50_point | pinball_90 | points | series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| snaive | 0.8309 | too few series | 0.0624 | 1.4944 | 1.5353 | 0.9112 | 590,172 | 0.9571 | 590,172 | 10.1094 | 0.2693 | 1.9189 | 1.5809 | 799,228 | 100,000 |
| ma13 | 0.5779 | too few series | 0.0515 | 1.3653 | 1.4221 | 0.9129 | 596,434 | 0.9579 | 596,434 | 8.775 | 0.2387 | 1.7531 | 1.402 | 799,228 | 100,000 |
| rule3 | 0.5733 | too few series | 0.0786 | 1.3772 | 1.4276 | 0.9126 | 599,614 | 0.9575 | 599,614 | 9.0888 | 0.2616 | 1.7685 | 1.4274 | 799,228 | 100,000 |

### D7: bias with sign, and the share of actuals above the upper / below the lower bound

| scope | method | bias_rel | above_80 | below_80 | coverage_80 | above_90 | below_90 | coverage_90 | coverage_50 | ranged_50 | above_50 | below_50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | snaive | 0.0624 | 0.0882 | 0.0006 | 0.9112 | 0.0427 | 0.0003 | 0.9571 | 0.8686 | 590,172 | 0.13 | 0.0014 |
| overall | ma13 | 0.0515 | 0.0871 | 0.0 | 0.9129 | 0.0421 | 0.0 | 0.9579 | 0.8162 | 596,434 | 0.1838 | 0.0 |
| overall | rule3 | 0.0786 | 0.0868 | 0.0006 | 0.9126 | 0.0422 | 0.0003 | 0.9575 | 0.7551 | 599,614 | 0.2434 | 0.0015 |
| smooth | snaive | 0.19 | 0.0929 | 0.1024 | 0.8047 | 0.0512 | 0.0497 | 0.8991 | 0.5176 | 2,637 | 0.2256 | 0.2567 |
| smooth | ma13 | 0.0874 | 0.0476 | 0.0 | 0.9524 | 0.0238 | 0.0 | 0.9762 | 0.6905 | 42 | 0.3095 | 0.0 |
| smooth | rule3 | 0.1132 | 0.0977 | 0.1033 | 0.799 | 0.0502 | 0.052 | 0.8978 | 0.4789 | 2,652 | 0.2387 | 0.2824 |
| erratic | snaive | 0.1138 | 0.0794 | 0.0933 | 0.8274 | 0.0298 | 0.0437 | 0.9266 | 0.5337 | 504 | 0.2143 | 0.252 |
| erratic | ma13 | 0.2141 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0.6667 | 18 | 0.3333 | 0.0 |
| erratic | rule3 | 0.123 | 0.0734 | 0.1151 | 0.8115 | 0.0357 | 0.0635 | 0.9008 | 0.5198 | 504 | 0.2242 | 0.256 |
| intermittent | snaive | 0.0709 | 0.0878 | 0.0 | 0.9121 | 0.042 | 0.0 | 0.958 | 0.8741 | 417,447 | 0.1258 | 0.0001 |
| intermittent | ma13 | 0.0813 | 0.0869 | 0.0 | 0.9131 | 0.0413 | 0.0 | 0.9587 | 0.8066 | 425,460 | 0.1934 | 0.0 |
| intermittent | rule3 | 0.1111 | 0.0866 | 0.0 | 0.9134 | 0.0413 | 0.0 | 0.9587 | 0.7553 | 425,526 | 0.2447 | 0.0001 |
| lumpy | snaive | 0.017 | 0.0891 | 0.0 | 0.9109 | 0.0443 | 0.0 | 0.9557 | 0.8614 | 169,584 | 0.1386 | 0.0 |
| lumpy | ma13 | -0.0156 | 0.0874 | 0.0 | 0.9126 | 0.0442 | 0.0 | 0.9558 | 0.84 | 170,914 | 0.16 | 0.0 |
| lumpy | rule3 | 0.0109 | 0.0872 | 0.0 | 0.9128 | 0.0442 | 0.0 | 0.9558 | 0.7596 | 170,932 | 0.2403 | 0.0 |

### Per class (sample class; D5: verdicts only with >= 100 series)

| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |
|---|---:|---|---|---:|---:|---:|---:|---|---:|
| smooth | 442 | True | snaive | 0.8701 | 1.0144 | 0.19 | 0.7163 | 0.8047 (2,637) | 89.29 |
| smooth | 442 | True | ma13 | 0.5928 | 0.7185 | 0.0874 | 0.4858 | 0.9524 (42) | 84.4266 |
| smooth | 442 | True | rule3 | 0.6027 | 0.7361 | 0.1132 | 0.4962 | 0.799 (2,652) | 65.4624 |
| erratic | 84 | False | snaive | 0.5744 | too few series | 0.1138 | 0.7024 | 0.8274 (504) | 67.0626 |
| erratic | 84 | False | ma13 | 0.5062 | too few series | 0.2141 | 0.6633 | 1.0 (18) | 27.1482 |
| erratic | 84 | False | rule3 | 0.4661 | too few series | 0.123 | 0.5726 | 0.8115 (504) | 51.0528 |
| intermittent | 70976 | True | snaive | 0.8833 | too few series | 0.0709 | 1.5348 | 0.9121 (417,447) | 9.5269 |
| intermittent | 70976 | True | ma13 | 0.6094 | too few series | 0.0813 | 1.4185 | 0.9131 (425,460) | 8.6822 |
| intermittent | 70976 | True | rule3 | 0.6073 | too few series | 0.1111 | 1.4373 | 0.9134 (425,526) | 8.7641 |
| lumpy | 28498 | True | snaive | 0.7006 | too few series | 0.017 | 1.6226 | 0.9109 (169,584) | 10.1429 |
| lumpy | 28498 | True | ma13 | 0.4994 | too few series | -0.0156 | 1.4899 | 0.9126 (170,914) | 8.9856 |
| lumpy | 28498 | True | rule3 | 0.4884 | too few series | 0.0109 | 1.4935 | 0.9128 (170,932) | 8.8989 |

### Paired comparisons (per-series squared scaled error, A - B)

| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| rule3 vs seasonal naive | 100000 | 0.8706 | 1.3697 | -0.49913 | [-0.50774, -0.48939] | 0.0 | 80604 / 19396 | 0.5733 | 0.8309 | -31.01 |
| rule3 vs 13-week average | 100000 | 0.8709 | 0.8844 | -0.01352 | [-0.01661, -0.01152] | 0.0 | 49167 / 50833 | 0.5734 | 0.5781 | -0.81 |

13-week average: worker rows for series it classes slow; filled by the harness for the rest: {'worker_points': 795760, 'checked_points': 795760, 'max_abs_diff_vs_worker': 4.62e-07, 'filled_series': 530, 'filled_points': 4240} (filled points carry no range).

Class agreement, sample (I2) vs worker (first backtest origin): 98636 of 100000; {'erratic->erratic': 79, 'erratic->lumpy': 3, 'erratic->smooth': 2, 'intermittent->intermittent': 70485, 'intermittent->lumpy': 480, 'intermittent->smooth': 11, 'lumpy->erratic': 2, 'lumpy->intermittent': 857, 'lumpy->lumpy': 27638, 'lumpy->smooth': 1, 'smooth->erratic': 1, 'smooth->intermittent': 7, 'smooth->smooth': 434}.

Point checks: ma13: 800000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; rule3: 800000 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0; snaive: 799228 points, missing actual 0, max |worker y - panel y| 0.0, duplicates 0
