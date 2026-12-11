# Results: events and SNAP by hierarchy level on M5 (PROTOCOL §18, P13)

Written 2026-11-20, 22:50 CET, by the author. Serves RQ1. Development result; no decision-cost reading (RQ3) is made here.

- Rule: `PROTOCOL.md` §18 (`23cbb44`), corrections §18.5.1 (`5d5dcfa`, `39e58b4`, `a0e024e`). Code `1435755`.
- Full run: `rq1_m5_levels-21cc3786a730`, `verify` passed. 154 series on M5 levels 1–9, 8 origins 28 days apart
  (2015-10-11 to 2016-04-24), 28 days ahead, 34,496 forecasts per method, no dropped series, no fit errors.
  Wall time 8.39 hours (limit 8 hours; see the dated correction in §18.5.1).
- Replication line: `rq1_m5_levels_replication-e9905128a267`, `verify` passed. One origin, 2016-05-22, the published
  M5 window d1942–d1969. Never pooled with the eight origins.
- All level scores below were recomputed by the author from `forecasts.parquet` of each run; the largest difference to
  `metrics.csv` is 5e-10. Intervals and the rule outcome are copied from `comparisons.csv` and `results.json`.

Score: RMSSE (M5 definition), mean over origins and series of a level, unweighted. Change = score with the signal
divided by score without it, minus 1. Interval: 95 % block bootstrap.

## 1. Full run, eight origins

| Level (series) | ARIMA | ARIMAX | change (interval) | SNAP only | event flag only | SNAP shifted 14 d | rule |
|---|---|---|---|---|---|---|---|
| 1 total (1) | 0.733 | 0.638 | −13.0 % (−25.3 to +2.1) | −13.0 % | −0.9 % | −0.8 % | no |
| 2 state (3) | 0.771 | 0.688 | −10.8 % (−21.0 to +0.5) | −11.2 % | −1.5 % | −0.9 % | no |
| 3 store (10) | 0.796 | 0.729 | −8.4 % (−17.0 to +1.0) | −8.6 % | +0.6 % | −0.8 % | no |
| 4 category (3) | 0.745 | 0.696 | −6.7 % (−14.7 to +1.1) | −5.9 % | −0.6 % | −0.2 % | no |
| 5 department (7) | 1.013 | 0.937 | −7.5 % (−16.7 to −1.5) | −6.3 % | −1.2 % | −0.5 % | yes |
| 6 state×category (9) | 0.786 | 0.729 | −7.3 % (−16.0 to +0.9) | −5.8 % | −1.5 % | −0.5 % | no |
| 7 state×department (21) | 1.016 | 0.926 | −8.9 % (−18.0 to −1.7) | −8.3 % | +2.2 % | +0.2 % | yes |
| 8 store×category (30) | 0.853 | 0.813 | −4.6 % (−8.5 to −1.0) | −3.4 % | −1.0 % | +0.2 % | yes |
| 9 store×department (70) | 0.980 | 0.941 | −4.0 % (−7.4 to −1.1) | −3.3 % | −0.7 % | −0.1 % | yes |

"Rule" is the fixed rule of §18: interval below zero and better than every control. The random-event control keeps the
real SNAP days and scores like ARIMAX (−13.4 % to −3.3 %), which is why SNAP-only and event-only were added in §18.5.1.
The event flag alone has an interval that crosses zero at every level.

| Level | LightGBM H | H+E+S | change (interval) | real SNAP, random events | shifted 14 d | rule |
|---|---|---|---|---|---|---|
| 1 | 0.739 | 0.584 | −21.0 % (−34.8 to −9.3) | −1.3 % | −12.2 % | yes |
| 2 | 0.663 | 0.592 | −10.7 % (−16.0 to −4.5) | −2.7 % | +0.3 % | yes |
| 3 | 0.718 | 0.629 | −12.4 % (−21.7 to −0.9) | −3.6 % | −7.8 % | yes |
| 4 | 0.676 | 0.681 | +0.7 % (−16.7 to +23.1) | +3.0 % | +0.4 % | no |
| 5 | 1.035 | 0.940 | −9.2 % (−25.2 to +5.3) | +1.1 % | −0.7 % | no |
| 6 | 0.723 | 0.679 | −6.1 % (−12.1 to +1.0) | +1.9 % | −0.7 % | no |
| 7 | 0.930 | 0.877 | −5.7 % (−14.9 to +3.1) | +5.0 % | +1.2 % | no |
| 8 | 0.756 | 0.711 | −5.9 % (−14.0 to +1.0) | +6.6 % | −2.9 % | no |
| 9 | 0.927 | 0.873 | −5.8 % (−11.4 to −0.3) | +1.9 % | −1.3 % | yes |

Other methods, RMSSE at levels 1 to 9: ETS 0.758, 0.814, 0.822, 0.772, 1.120, 0.817, 1.047, 0.823, 0.974;
seasonal naive 0.895, 0.938, 0.954, 0.930, 1.234, 0.968, 1.178, 1.000, 1.151.

## 2. Replication line, published window (one origin, no interval)

| Level | ARIMA | ARIMAX | change | SNAP only | event flag only | LightGBM H | H+E+S | change |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.526 | 0.323 | −38.6 % | −38.1 % | +2.2 % | 0.329 | 0.475 | +44.1 % |
| 2 | 0.599 | 0.470 | −21.5 % | −21.7 % | +0.2 % | 0.523 | 0.471 | −10.0 % |
| 3 | 0.619 | 0.531 | −14.2 % | −15.7 % | +1.7 % | 0.558 | 0.528 | −5.3 % |
| 4 | 0.547 | 0.447 | −18.4 % | −19.7 % | −0.2 % | 0.446 | 0.369 | −17.2 % |
| 5 | 0.702 | 0.633 | −9.8 % | −9.8 % | +3.3 % | 0.836 | 0.914 | +9.3 % |
| 6 | 0.635 | 0.598 | −5.9 % | −7.6 % | +3.1 % | 0.613 | 0.587 | −4.3 % |
| 7 | 0.840 | 0.721 | −14.1 % | −13.5 % | +3.2 % | 0.864 | 0.828 | −4.2 % |
| 8 | 0.709 | 0.657 | −7.4 % | −7.4 % | −1.5 % | 0.655 | 0.626 | −4.4 % |
| 9 | 0.829 | 0.786 | −5.2 % | −3.5 % | +0.6 % | 0.851 | 0.848 | −0.4 % |

Published level-1 figures as read from the M5 results paper (Makridakis, Spiliotis and Assimakopoulos 2022; to be
checked line by line before any citation): ARIMA 0.615, ARIMAX 0.374, a change of −39 %. Ours on the same window:
0.526 and 0.323, a change of −38.6 %. Our ARIMA search is not the organisers' implementation, so the levels differ.

## 3. Reading

1. With ARIMA, SNAP days and the event flag lower the error at every level in both runs. The change is largest at the
   total and smallest at store×department, the same direction as the published ES and ESX table.
2. In ARIMA the gain comes from the SNAP days. The event flag alone gives no gain at any level in either run.
3. The SNAP calendar shifted by 14 days gives no gain in ARIMA over the eight origins.
4. LightGBM gains at levels 1, 2, 3 and 9 under the fixed rule over the eight origins.
5. Earlier result `RESULTS_T1_DEV.md`: the same two signals at item×store level changed RMSSE by −0.14 %.

## 4. Limits and open points

- Level 1 has one series; with eight origins its interval is wide and crosses zero for ARIMA.
- The two model families disagree on the source. LightGBM with real SNAP and random event dates gains almost nothing
  (−1.3 % at level 1), which points to events; ARIMAX points to SNAP. Not explained. Untested guess: the trees use the
  event type and the single 0/1 event flag in ARIMAX cannot.
- LightGBM at level 1 on the published window is 44 % worse with the signals; this is one series and one origin.
- LightGBM with the SNAP and event calendar shifted 14 days still gains 12.2 % at level 1 and 7.8 % at level 3. Not
  explained.
- SNAP is one public benefit-payment calendar in one retailer's data.
- No decision-cost reading. Hierarchy levels 10–12 are not in this run.


## 5. Supplement by the implementer (copied from the run folders, 2026-11-20)

Added by the implementer who built and ran the kind. Sections 1–4 above are unchanged. Every number below is printed by a
script from `metrics.csv`, `comparisons.csv` and `results.json` of the two run folders.

### 5.1 Interval method (correction of the wording in the line before section 1)
The 95 % interval is a two-way bootstrap, not a block bootstrap: 2,000 draws; in each, the origins are resampled with
replacement and, where a level has more than one series, the series are resampled with replacement as well; the
percentile interval of the resampled change is reported (`rq1_m5_levels.pct_interval`). The origins are 28 days apart
and the windows 28 days long, so they do not overlap. In the replication line there is one origin, so only series are
resampled; at level 1 (one series, one origin) the interval is a single point and means nothing.
DM-HLN is computed on the per-origin mean RMSSE difference (8 values, 0 lags) and Holm-adjusted over the 9 levels of
each comparison; it is not defined for the one-origin replication line.

### 5.2 Full run, all variants, RMSSE unweighted
| Level | n | ARIMA | ARIMAX | ARIMAX2 | ARIMAX_S | ARIMAX_E | H | H+E+S | ARIMAX shift14 | ARIMAX random | H+E+S shift14 | H+E+S random | ETS | seas. naive |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 total | 1 | 0.7331 | 0.6377 | 0.6371 | 0.6379 | 0.7265 | 0.7391 | 0.5839 | 0.7273 | 0.6349 | 0.6491 | 0.7298 | 0.7584 | 0.8953 |
| 2 state | 3 | 0.7710 | 0.6879 | 0.6755 | 0.6850 | 0.7594 | 0.6629 | 0.5918 | 0.7637 | 0.6907 | 0.6647 | 0.6449 | 0.8137 | 0.9377 |
| 3 store | 10 | 0.7957 | 0.7292 | 0.7311 | 0.7273 | 0.8004 | 0.7182 | 0.6295 | 0.7896 | 0.7376 | 0.6621 | 0.6921 | 0.8219 | 0.9538 |
| 4 category | 3 | 0.7453 | 0.6957 | 0.6755 | 0.7013 | 0.7411 | 0.6763 | 0.6812 | 0.7439 | 0.6951 | 0.6793 | 0.6967 | 0.7720 | 0.9303 |
| 5 department | 7 | 1.0125 | 0.9370 | 0.9397 | 0.9483 | 1.0002 | 1.0349 | 0.9399 | 1.0077 | 0.9475 | 1.0281 | 1.0467 | 1.1204 | 1.2345 |
| 6 state × category | 9 | 0.7856 | 0.7286 | 0.7302 | 0.7402 | 0.7735 | 0.7225 | 0.6785 | 0.7818 | 0.7425 | 0.7176 | 0.7363 | 0.8174 | 0.9685 |
| 7 state × department | 21 | 1.0162 | 0.9256 | 0.9474 | 0.9321 | 1.0389 | 0.9298 | 0.8766 | 1.0183 | 0.9332 | 0.9405 | 0.9761 | 1.0473 | 1.1782 |
| 8 store × category | 30 | 0.8525 | 0.8133 | 0.8309 | 0.8233 | 0.8440 | 0.7562 | 0.7113 | 0.8543 | 0.8211 | 0.7343 | 0.8061 | 0.8231 | 1.0001 |
| 9 store × department | 70 | 0.9803 | 0.9408 | 0.9480 | 0.9479 | 0.9738 | 0.9265 | 0.8729 | 0.9795 | 0.9478 | 0.9143 | 0.9437 | 0.9745 | 1.1508 |

### 5.3 Full run, all variants, RMSSE sales-weighted
Weight = the node's dollar sales (units × sell price) over the 28 days up to each origin, normalised within level and
origin; the level figure is the mean of the weighted means over the 8 origins.

| Level | n | ARIMA | ARIMAX | ARIMAX2 | ARIMAX_S | ARIMAX_E | H | H+E+S | ARIMAX shift14 | ARIMAX random | H+E+S shift14 | H+E+S random | ETS | seas. naive |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 total | 1 | 0.7331 | 0.6377 | 0.6371 | 0.6379 | 0.7265 | 0.7391 | 0.5839 | 0.7273 | 0.6349 | 0.6491 | 0.7298 | 0.7584 | 0.8953 |
| 2 state | 3 | 0.7545 | 0.6803 | 0.6638 | 0.6759 | 0.7414 | 0.6507 | 0.5840 | 0.7503 | 0.6808 | 0.6514 | 0.6360 | 0.7872 | 0.9061 |
| 3 store | 10 | 0.7988 | 0.7286 | 0.7347 | 0.7249 | 0.8052 | 0.7123 | 0.6248 | 0.7905 | 0.7399 | 0.6579 | 0.6858 | 0.8197 | 0.9514 |
| 4 category | 3 | 0.7669 | 0.7070 | 0.6831 | 0.6997 | 0.7694 | 0.6594 | 0.6697 | 0.7656 | 0.6926 | 0.6623 | 0.6708 | 0.8031 | 0.9525 |
| 5 department | 7 | 0.8477 | 0.7459 | 0.7555 | 0.7535 | 0.8346 | 0.8503 | 0.7307 | 0.8376 | 0.7569 | 0.8335 | 0.8231 | 0.9333 | 1.0495 |
| 6 state × category | 9 | 0.8000 | 0.7244 | 0.7208 | 0.7310 | 0.7888 | 0.6915 | 0.6455 | 0.7932 | 0.7315 | 0.6832 | 0.7002 | 0.8330 | 0.9696 |
| 7 state × department | 21 | 0.8879 | 0.7871 | 0.8081 | 0.7896 | 0.9222 | 0.7673 | 0.7434 | 0.8857 | 0.7918 | 0.8027 | 0.8207 | 0.9198 | 1.0400 |
| 8 store × category | 30 | 0.8494 | 0.7964 | 0.8012 | 0.8019 | 0.8466 | 0.7391 | 0.6934 | 0.8576 | 0.7992 | 0.7088 | 0.7857 | 0.8534 | 1.0123 |
| 9 store × department | 70 | 0.9005 | 0.8478 | 0.8515 | 0.8559 | 0.8943 | 0.8037 | 0.7671 | 0.8998 | 0.8540 | 0.8010 | 0.8437 | 0.9125 | 1.0697 |

### 5.4 Full run, change with 95 % interval, unweighted (with DM-HLN Holm p)
| Level | ARIMAX vs ARIMA | ARIMAX2 vs ARIMA | H+E+S vs H | DM p Holm (ARIMAX / H+E+S) |
|---|---|---|---|---|
| 1 | −13.0 % [−25.3, +2.1] | −13.1 % [−26.0, +3.0] | −21.0 % [−34.8, −9.3] | 0.213 / 0.616 |
| 2 | −10.8 % [−21.0, +0.5] | −12.4 % [−20.5, −4.1] | −10.7 % [−16.0, −4.5] | 0.087 / 0.070 |
| 3 | −8.4 % [−17.0, +1.0] | −8.1 % [−15.0, −0.4] | −12.4 % [−21.7, −0.9] | 0.209 / 0.704 |
| 4 | −6.7 % [−14.7, +1.1] | −9.4 % [−19.0, −1.2] | +0.7 % [−16.7, +23.1] | 0.213 / 0.971 |
| 5 | −7.5 % [−16.7, −1.5] | −7.2 % [−16.3, +0.2] | −9.2 % [−25.2, +5.3] | 0.054 / 0.971 |
| 6 | −7.3 % [−16.0, +0.8] | −7.1 % [−17.6, +3.3] | −6.1 % [−12.1, +1.0] | 0.074 / 0.750 |
| 7 | −8.9 % [−18.0, −1.7] | −6.8 % [−16.1, +1.6] | −5.7 % [−14.9, +3.1] | 0.017 / 0.971 |
| 8 | −4.6 % [−8.5, −1.0] | −2.5 % [−8.5, +5.2] | −5.9 % [−14.0, +1.0] | 0.074 / 0.971 |
| 9 | −4.0 % [−7.4, −1.1] | −3.3 % [−6.8, +0.5] | −5.8 % [−11.4, −0.3] | 0.074 / 0.750 |

### 5.5 Full run, change with 95 % interval, sales-weighted
| Level | ARIMAX vs ARIMA | ARIMAX2 vs ARIMA | H+E+S vs H |
|---|---|---|---|
| 1 | −13.0 % [−24.9, +0.6] | −13.1 % [−25.8, +2.4] | −21.0 % [−34.4, −9.4] |
| 2 | −9.8 % [−20.6, +1.8] | −12.0 % [−20.1, −4.5] | −10.3 % [−16.2, −4.5] |
| 3 | −8.8 % [−17.8, +2.0] | −8.0 % [−15.5, +1.1] | −12.3 % [−21.0, −1.6] |
| 4 | −7.8 % [−17.4, +2.0] | −10.9 % [−20.9, −0.4] | +1.6 % [−15.5, +20.9] |
| 5 | −12.0 % [−21.5, −1.7] | −10.9 % [−20.5, +0.2] | −14.1 % [−32.0, +7.8] |
| 6 | −9.5 % [−20.7, +3.4] | −9.9 % [−21.7, +4.0] | −6.7 % [−12.4, −0.3] |
| 7 | −11.3 % [−20.9, −2.8] | −9.0 % [−19.4, +2.5] | −3.1 % [−13.9, +8.3] |
| 8 | −6.2 % [−11.4, −0.8] | −5.7 % [−12.6, +2.1] | −6.2 % [−14.9, +2.0] |
| 9 | −5.9 % [−10.7, −1.4] | −5.4 % [−10.1, −0.2] | −4.6 % [−10.1, +1.5] |

### 5.6 SNAP or events (full run)
Unweighted:

| Level | ARIMAX_S vs ARIMA | ARIMAX_E vs ARIMA | ARIMAX vs ARIMAX_S (events added) | ARIMAX vs ARIMAX_E (SNAP added) |
|---|---|---|---|---|
| 1 | −13.0 % [−26.9, +2.3] | −0.9 % [−3.8, +2.4] | −0.0 % [−2.8, +3.8] | −12.2 % [−24.4, +3.0] |
| 2 | −11.2 % [−22.1, −0.9] | −1.5 % [−7.0, +1.7] | +0.4 % [−3.3, +5.1] | −9.4 % [−20.7, +7.1] |
| 3 | −8.6 % [−16.9, −0.3] | +0.6 % [−1.7, +4.3] | +0.3 % [−1.8, +3.1] | −8.9 % [−18.7, +1.4] |
| 4 | −5.9 % [−17.8, +1.5] | −0.6 % [−4.2, +4.0] | −0.8 % [−4.7, +5.5] | −6.1 % [−15.5, +0.1] |
| 5 | −6.3 % [−16.3, −0.3] | −1.2 % [−3.3, +0.8] | −1.2 % [−3.0, +0.9] | −6.3 % [−15.3, −0.3] |
| 6 | −5.8 % [−15.5, +1.3] | −1.5 % [−4.6, +2.1] | −1.6 % [−3.5, +1.1] | −5.8 % [−13.7, +1.3] |
| 7 | −8.3 % [−17.3, −0.9] | +2.2 % [−5.0, +13.0] | −0.7 % [−2.0, +1.1] | −10.9 % [−22.5, −1.2] |
| 8 | −3.4 % [−7.4, −0.2] | −1.0 % [−2.3, +0.7] | −1.2 % [−2.8, +0.6] | −3.6 % [−8.0, +0.0] |
| 9 | −3.3 % [−7.1, −0.4] | −0.7 % [−2.1, +0.6] | −0.7 % [−1.9, +0.5] | −3.4 % [−6.3, −0.8] |

Sales-weighted:

| Level | ARIMAX_S vs ARIMA | ARIMAX_E vs ARIMA |
|---|---|---|
| 1 | −13.0 % [−26.0, +2.5] | −0.9 % [−3.9, +2.7] |
| 2 | −10.4 % [−20.5, −0.5] | −1.7 % [−7.8, +1.8] |
| 3 | −9.3 % [−18.3, −0.8] | +0.8 % [−1.6, +5.2] |
| 4 | −8.8 % [−20.2, +2.3] | +0.3 % [−4.2, +4.8] |
| 5 | −11.1 % [−20.1, −1.2] | −1.5 % [−3.9, +1.2] |
| 6 | −8.6 % [−19.9, +3.4] | −1.4 % [−5.5, +2.8] |
| 7 | −11.1 % [−21.0, −2.0] | +3.9 % [−5.2, +17.6] |
| 8 | −5.6 % [−11.1, +0.1] | −0.3 % [−1.9, +2.2] |
| 9 | −4.9 % [−10.4, −0.2] | −0.7 % [−2.2, +0.7] |

With the published two regressors, adding the event flag to SNAP changes the error by −1.6 % to +0.4 % with every
interval containing zero. Adding SNAP to the event flag changes it by −3.4 % to −12.2 %. Event flag alone: every interval
contains zero.

### 5.7 Controls (full run, unweighted)
| Level | ARIMAX shift14 vs ARIMA | ARIMAX random vs ARIMA | H+E+S shift14 vs H | H+E+S random vs H |
|---|---|---|---|---|
| 1 | −0.8 % [−3.1, +2.0] | −13.4 % [−26.4, +2.5] | −12.2 % [−29.6, −0.7] | −1.3 % [−6.4, +2.3] |
| 2 | −0.9 % [−4.1, +2.8] | −10.4 % [−20.8, −1.1] | +0.3 % [−3.0, +3.3] | −2.7 % [−8.9, +3.5] |
| 3 | −0.8 % [−3.1, +2.8] | −7.3 % [−16.0, +3.0] | −7.8 % [−13.8, −2.1] | −3.6 % [−10.9, +3.0] |
| 4 | −0.2 % [−3.4, +3.5] | −6.7 % [−18.9, +0.6] | +0.4 % [−1.9, +2.5] | +3.0 % [−2.6, +7.8] |
| 5 | −0.5 % [−1.9, +0.7] | −6.4 % [−14.7, −0.7] | −0.7 % [−5.4, +4.0] | +1.1 % [−6.4, +11.9] |
| 6 | −0.5 % [−4.7, +3.6] | −5.5 % [−15.6, +2.6] | −0.7 % [−4.0, +1.9] | +1.9 % [−6.0, +9.2] |
| 7 | +0.2 % [−3.1, +3.4] | −8.2 % [−17.4, −1.4] | +1.2 % [−2.4, +7.3] | +5.0 % [−3.5, +15.2] |
| 8 | +0.2 % [−1.4, +2.5] | −3.7 % [−7.9, −0.5] | −2.9 % [−6.5, +0.4] | +6.6 % [−2.5, +19.4] |
| 9 | −0.1 % [−1.2, +1.4] | −3.3 % [−6.7, −0.4] | −1.3 % [−3.7, +0.9] | +1.9 % [−5.9, +9.9] |

### 5.8 "Gain at a level" (§18.4), full run
A cell reads: outcome (sign of the change, interval, below every control). Controls: the 14-day shift and the one
random-date draw.

| Level | ARIMAX unw | ARIMAX w | H+E+S unw | H+E+S w |
|---|---|---|---|---|
| 1 | no (<0, CI incl. 0, controls not below) | no (<0, CI incl. 0, controls not below) | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) |
| 2 | no (<0, CI incl. 0, controls below) | no (<0, CI incl. 0, controls below) | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) |
| 3 | no (<0, CI incl. 0, controls below) | no (<0, CI incl. 0, controls below) | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) |
| 4 | no (<0, CI incl. 0, controls not below) | no (<0, CI incl. 0, controls not below) | no (≥0, CI incl. 0, controls not below) | no (≥0, CI incl. 0, controls not below) |
| 5 | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) | no (<0, CI incl. 0, controls below) | no (<0, CI incl. 0, controls below) |
| 6 | no (<0, CI incl. 0, controls below) | no (<0, CI incl. 0, controls below) | no (<0, CI incl. 0, controls below) | yes (<0, CI <0, controls below) |
| 7 | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) | no (<0, CI incl. 0, controls below) | no (<0, CI incl. 0, controls below) |
| 8 | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) | no (<0, CI incl. 0, controls below) | no (<0, CI incl. 0, controls below) |
| 9 | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) | yes (<0, CI <0, controls below) | no (<0, CI incl. 0, controls below) |

### 5.9 The ladder beside the published one
Published column: ES (top-down) against ESX, levels 1–9, as given in the brief from the M5 results paper; not checked
here against the PDF. The published figures are for exponential smoothing fitted at level 1 and spread down; ours are
ARIMA fitted directly on every series, so the columns are not like for like.

| Level | published ES td vs ESX | ARIMAX vs ARIMA (ours) | H+E+S vs H (ours) | ARIMAX vs ARIMA, published window (ours) |
|---|---|---|---|---|
| 1 | −25.5 % | −13.0 % | −21.0 % | −38.6 % |
| 2 | −10.1 % | −10.8 % | −10.7 % | −21.5 % |
| 3 | −5.6 % | −8.4 % | −12.4 % | −14.2 % |
| 4 | −17.3 % | −6.7 % | +0.7 % | −18.4 % |
| 5 | −11.3 % | −7.5 % | −9.2 % | −9.8 % |
| 6 | −6.2 % | −7.3 % | −6.1 % | −5.9 % |
| 7 | −4.7 % | −8.9 % | −5.7 % | −14.1 % |
| 8 | −3.4 % | −4.6 % | −5.9 % | −7.4 % |
| 9 | −2.7 % | −4.0 % | −5.8 % | −5.2 % |

Over the 8 origins the ARIMAX change does not fall steadily from level 1 to level 9: it is −13.0 % at level 1, −10.8 %
at level 2, between −6.7 % and −8.9 % at levels 3–7, and −4.6 % and −4.0 % at levels 8 and 9. Level 4 (category) is
−6.7 % against the published −17.3 %.
Earlier result, not this run: at item × store level (level 12), on 1,000 series of a 100-item subset, LightGBM H+E+S
against H changed RMSSE by −0.14 % (`RESULTS_T1_DEV.md`, run `rq1_t1_m5-e647ea176a8d`).

### 5.10 Replication line, all variants and intervals
| Level | n | ARIMA | ARIMAX | ARIMAX2 | ARIMAX_S | ARIMAX_E | H | H+E+S | ARIMAX shift14 | ARIMAX random | H+E+S shift14 | H+E+S random | ETS | seas. naive |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 total | 1 | 0.5265 | 0.3231 | 0.3302 | 0.3261 | 0.5379 | 0.3294 | 0.4747 | 0.4297 | 0.3261 | 0.3380 | 0.3513 | 0.4469 | 0.5600 |
| 2 state | 3 | 0.5986 | 0.4699 | 0.4617 | 0.4688 | 0.5997 | 0.5234 | 0.4710 | 0.5774 | 0.4592 | 0.5111 | 0.4840 | 0.5852 | 0.6972 |
| 3 store | 10 | 0.6188 | 0.5308 | 0.5188 | 0.5218 | 0.6293 | 0.5580 | 0.5283 | 0.6868 | 0.5221 | 0.5583 | 0.5436 | 0.6020 | 0.7174 |
| 4 category | 3 | 0.5473 | 0.4468 | 0.4392 | 0.4395 | 0.5460 | 0.4457 | 0.3690 | 0.5259 | 0.4397 | 0.4233 | 0.4368 | 0.4999 | 0.6691 |
| 5 department | 7 | 0.7019 | 0.6329 | 0.7194 | 0.6330 | 0.7250 | 0.8362 | 0.9141 | 0.7143 | 0.6335 | 0.8855 | 0.8377 | 0.7518 | 0.8923 |
| 6 state × category | 9 | 0.6351 | 0.5979 | 0.5811 | 0.5869 | 0.6545 | 0.6131 | 0.5866 | 0.6360 | 0.5949 | 0.6368 | 0.6025 | 0.6290 | 0.8214 |
| 7 state × department | 21 | 0.8396 | 0.7211 | 0.7273 | 0.7267 | 0.8664 | 0.8643 | 0.8282 | 0.8705 | 0.7244 | 0.8645 | 0.8888 | 0.8256 | 0.9914 |
| 8 store × category | 30 | 0.7092 | 0.6566 | 0.6480 | 0.6567 | 0.6983 | 0.6548 | 0.6263 | 0.6929 | 0.6577 | 0.6475 | 0.6382 | 0.6552 | 0.8419 |
| 9 store × department | 70 | 0.8290 | 0.7860 | 0.8006 | 0.8003 | 0.8336 | 0.8515 | 0.8485 | 0.8200 | 0.7952 | 0.8418 | 0.8394 | 0.8160 | 1.0011 |

| Level | ARIMAX vs ARIMA | ARIMAX2 vs ARIMA | H+E+S vs H | DM p Holm (ARIMAX / H+E+S) |
|---|---|---|---|---|
| 1 | −38.6 % [−38.6, −38.6] | −37.3 % [−37.3, −37.3] | +44.1 % [+44.1, +44.1] | — |
| 2 | −21.5 % [−34.1, −9.4] | −22.9 % [−31.6, −14.1] | −10.0 % [−16.5, −0.7] | — |
| 3 | −14.2 % [−22.2, −4.9] | −16.2 % [−22.3, −9.0] | −5.3 % [−8.9, −1.3] | — |
| 4 | −18.4 % [−42.5, −3.9] | −19.8 % [−48.1, +2.6] | −17.2 % [−20.8, −12.5] | — |
| 5 | −9.8 % [−19.0, −2.9] | +2.5 % [−19.6, +25.4] | +9.3 % [−5.5, +20.6] | — |
| 6 | −5.9 % [−12.3, −0.7] | −8.5 % [−17.9, −0.5] | −4.3 % [−8.9, +0.4] | — |
| 7 | −14.1 % [−26.7, −2.7] | −13.4 % [−27.5, +0.3] | −4.2 % [−9.5, +0.2] | — |
| 8 | −7.4 % [−13.0, −2.7] | −8.6 % [−15.6, −1.9] | −4.4 % [−6.7, −2.2] | — |
| 9 | −5.2 % [−7.8, −2.8] | −3.4 % [−7.8, +2.2] | −0.4 % [−2.5, +1.8] | — |

| Level | ARIMAX_S vs ARIMA | ARIMAX_E vs ARIMA | ARIMAX vs ARIMAX_S (events added) | ARIMAX vs ARIMAX_E (SNAP added) |
|---|---|---|---|---|
| 1 | −38.1 % [−38.1, −38.1] | +2.2 % [+2.2, +2.2] | −0.9 % [−0.9, −0.9] | −39.9 % [−39.9, −39.9] |
| 2 | −21.7 % [−34.2, −10.7] | +0.2 % [−1.2, +2.7] | +0.2 % [−3.2, +5.3] | −21.6 % [−33.3, −11.9] |
| 3 | −15.7 % [−22.5, −7.0] | +1.7 % [−1.0, +4.9] | +1.7 % [−1.3, +5.2] | −15.6 % [−22.5, −7.5] |
| 4 | −19.7 % [−44.0, −2.5] | −0.2 % [−1.8, +1.1] | +1.7 % [−1.4, +4.1] | −18.2 % [−42.4, −2.1] |
| 5 | −9.8 % [−19.9, −2.2] | +3.3 % [−0.1, +7.9] | −0.0 % [−1.1, +1.7] | −12.7 % [−22.7, −3.1] |
| 6 | −7.6 % [−13.8, −2.2] | +3.1 % [+0.2, +6.3] | +1.9 % [−0.0, +4.0] | −8.7 % [−16.9, −1.9] |
| 7 | −13.5 % [−27.5, −0.0] | +3.2 % [+0.7, +5.7] | −0.8 % [−3.9, +2.1] | −16.8 % [−30.0, −4.8] |
| 8 | −7.4 % [−13.2, −2.4] | −1.5 % [−4.5, +1.2] | −0.0 % [−1.7, +1.6] | −6.0 % [−9.7, −2.6] |
| 9 | −3.5 % [−6.0, −1.2] | +0.6 % [−0.6, +1.8] | −1.8 % [−3.6, −0.2] | −5.7 % [−8.5, −3.3] |

### 5.11 Sanity checks
(i) ARIMA and ETS against seasonal naive, full run (ratio of RMSSE; below 1 is better):

| Level | ARIMA / seas. naive | ETS / seas. naive |
|---|---|---|
| 1 | 0.819 | 0.847 |
| 2 | 0.822 | 0.868 |
| 3 | 0.834 | 0.862 |
| 4 | 0.801 | 0.830 |
| 5 | 0.820 | 0.908 |
| 6 | 0.811 | 0.844 |
| 7 | 0.862 | 0.889 |
| 8 | 0.852 | 0.823 |
| 9 | 0.852 | 0.847 |

Both stay between 0.80 and 0.91 at every level in the full run. The ARIMA level-1 score of the replication line (0.526)
is below the published 0.615 (our search is not the organisers' implementation).

(ii) Controls against the no-regressor model: the ARIMA 14-day shift sits within −1.0 % and +0.2 % of ARIMA at every
level. The ARIMA random-date control does not sit near ARIMA (−3.3 % to −13.4 %) because it keeps the real SNAP days;
5.6 separates the two. The LightGBM 14-day shift control is not near H at levels 1 (−12.2 %) and 3 (−7.8 %); not
explained (section 4).

(iii) Gains above 15 % at levels 2–9: none in the full run. In the replication line ARIMAX, ARIMAX2 and ARIMAX_S (at levels
2–8, in one or both weightings) and H+E+S (level 4) exceed 15 %. Re-checked before this report: the regressors of
the 28 target days were rebuilt from the raw `calendar.csv` by a separate code path (0 mismatches; 15 SNAP days,
4 event days: 2016-05-30, 06-02, 06-07, 06-19), and the state/TX forecasts were refitted from a history cut by day
index from `sales_train_evaluation.csv` alone (d_1 to d_1941, which ends at the origin): ARIMA and ARIMAX forecasts equal
the run's to 0.0. The same check on the small check's origin 2016-04-24 also gave 0 mismatches and 0.0. The run's own
assertion (every fit refuses a sales day after its origin) did not fire in 1,232 + 154 statistical fits and 288 + 36
LightGBM tasks. The level-1 change on the published window (−38.6 %) matches the published −39 %.

No fit failed and no series-origin pair was dropped in either run.

### 5.12 Deviations (accepted in §18.5.1 unless marked)
- ARIMA: statsforecast 2.1.1 AutoARIMA, season 7, default stepwise AICc search, the same settings for ARIMA, ARIMAX,
  ARIMAX2, ARIMAX_S, ARIMAX_E and the controls; each runs its own search (pmdarima not installed; nothing installed).
- Training history: full history to the origin for the ARIMA family, ETS and seasonal naive; last 730 days for LightGBM
  (as `rq1_t1_m5`).
- SNAP where a series spans all three states (levels 1, 4, 5): the number of states with SNAP (0–3), for ARIMAX2 and
  for LightGBM S; elsewhere the own state's flag.
- Constant regressor columns in a training window are dropped for that fit. This never happened: 0 of 8,624 ARIMA
  fits in the full run and 0 of 1,078 in the replication line (`arima_orders.jsonl`, `constant_regressors_dropped`).
- "Per horizon band" for LightGBM (implementer's reading, not in §18.5.1): the inner validation chooses the grid point
  separately for bands 1–7, 8–14 and 15–28, and each band's days come from its own refitted model.
- "Below both kinds of control" read as below the 14-day shift and below the one random draw.
- ETS is statsforecast AutoETS with season 7 (the earlier T1 run used a non-seasonal harness ETS).
- Wall time: full run 30,206 s (8.39 h), over the 8-hour limit and within the 12-hour limit of the dated correction;
  replication line 3,565 s.
- Manifest git commit: both manifests name `a0e024e`; the code at start was `1435755`, and the two commits between
  changed only `PROTOCOL.md` (`git diff --stat 1435755 a0e024e`), so the code that ran is `1435755`.
- Ledger: two "final evaluation opened" records for the replication config (`FINAL_EVALUATION_OPENINGS.jsonl`,
  20:47:30 and 20:47:34 UTC). Two copies of the same `--final` run were started within seconds by two sessions; the
  implementer stopped its own copy at once, and the folder was written by the other one (its record `6713b6e1…` is the one
  in the manifest). The window had been opened before (FINAL_LEDGER rows 4, 5, 6, 8).

### 5.13 Not verified
- The published ladder and the level-1 ARIMA/ARIMAX figures were checked on 2026-11-21 against the October 2020 preprint
  of the M5 accuracy paper and match; the published article (Int. J. Forecasting 38(4), 1346–1364) was not read.
- Why LightGBM and ARIMAX point to different sources (events against SNAP) is not tested.
- Weighted figures use M5's dollar-weight rule per origin; the official M5 weights (last 28 days before d1942) were not
  used for the 8 development origins.
- Levels 10–12 were not refitted; the level-12 figure is the earlier run's.
