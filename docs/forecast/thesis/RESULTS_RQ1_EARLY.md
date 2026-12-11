# RQ1 early signals (P10): results

Rule: `PROTOCOL.md` §15 (commit `118d8ed`). Code: `forecast_worker/experiments/rq1_early.py`, `rq1_early_data.py`,
config `configs/rq1_early.json`, tests `tests/test_rq1_early.py` (code commit `2951d84`). Run once on 2026-11-19, no
`--final`.

Run directory: `THESIS_DATA_DIR/runs/rq1_early-a5fc20b6e0c6/` (config sha256 `a5fc20b6e0c6…8c65`, git `2951d84`,
`forecast_worker` clean, 257 s; `python -m forecast_worker.experiments verify <dir>` passes). Every number below is
copied from that directory; the file is named with each table.

This is a later test, written after the §13 and Iowa results were known. It is reported as one.

## 1. Summary

- **A (pump price → gasoline stations) passes at k = 0, 1, 2 and 3.** All three conditions hold at every k.
- **B1 (vehicle unit sales → car dealers) does not pass at any k.**
- **B2 (Google Trends → car dealers) does not pass at any k.**
- **C (truck toll index → German production) does not pass at any k.** M1 has the lower mean error at every k and
  beats every control, but Holm does not reject (smallest Holm p 0.555 at k = 0).

Expected before the run (§15): A passes at k = 0 and 1, perhaps 2, not 3. B units at k = 0 only. Search weak. C at
k = 0 at most. A held further than expected (to k = 3). B1 and C did not reach the expected pass.

## 2. Data

All raw files are under `THESIS_DATA_DIR/early_signals_20261119/` with `manifest.json` (URL without key, time, sha256,
licence). Checksums are in `rq1_early_data.EARLY_SOURCES` (git).

| Signal | Source | Span | Vintages | Release dates |
|---|---|---|---|---|
| A `GASREGW` | ALFRED via `rq1_data.fetch_alfred`, retrieved 2026-11-19 17:07 UTC | weeks 1990-08-20 … 2026-11-16; 1,891 rows, 893 vintage dates from 2009-09-28 | yes | real (realtime_start + 2 days); weeks before 2009-09-28 first appear in the first vintage, so their availability is 2009-09-30 |
| B1 `TOTALNSA` | ALFRED, retrieved 17:07 UTC | months 1976-01 … 2026-10; 1,987 rows, 297 vintage dates from 2013-01-31 | yes | real (realtime_start + 2 days); months before 2013-01 available from 2013-02-02 |
| B2 Google Trends, US, "Trucks & SUVs" (610), "Auto Insurance" (467) | keyless `trends.google.com/trends/api` explore + multiline, no account, retrieved 17:13–17:14 UTC, first attempt each | months 2004-01 … 2026-10 (274 each) | no (one snapshot) | assumed: month end + 3 days |
| C Lkw-Maut-Fahrleistungsindex, X13 JDemetra+ calendar and seasonally adjusted, 2021 = 100 | Destatis GENESIS-Online table 42191-0001, public frontend JSON (`genesis.destatis.de/genesis/api/rest/tables/42191-0001/data`), no login, retrieved 17:12 UTC | months 2005-01 … 2026-10 (262) | no (one snapshot) | **assumed**: month end + 15 days (GENESIS gives no release date per month) |

Google Trends: a 2004–2026 request comes back monthly. Each category is scaled 0–100 by Google to its own maximum over
the range, as integers. One request per category; no stitching and no rescaling by us. The partial month 2026-11 was
dropped. The GENESIS REST web service (`genesisWS/rest/2020`) refused an anonymous request (HTTP 401) and was not used.

Targets were already on disk: `RSGASSN`, `RSMVPDN` (`us_retail_alfred`, vintages from 2013-05-13) and `bbk-production`
(`de_indicators_bbkrt`, vintages from 2000-03-07).

## 3. Timing check

No forecast used a signal value published after its issue date. Over the 37,616 M1 and control rows of
`forecasts_dev.csv`, 0 rows have `signal_available_at` after `issue_date`, 0 have a signal period after the target
month, and 0 have L at or after the target month. T − L is 1 + k months in 2,780 of 2,820 US rows per k and 2 + k in
40 (delayed releases); in Germany it is 1 + k in all 3,300 rows per k.

Three printed forecasts (`summary.json`, `timing_sample`):

| pair | target month | k | issue date | L | last signal period used | signal available |
|---|---|---|---|---|---|---|
| A | 2014-01 | 0 | 2014-02-08 | 2013-12 | 2014-01 (monthly mean of January's weeks) | 2014-01-29 |
| B2 | 2018-01 | 0 | 2018-02-08 | 2017-12 | 2018-01 | 2018-02-03 |
| C | 2025-09 | 3 | 2025-07-15 | 2025-05 | 2025-06 | 2025-07-15 |

The test `test_value_published_after_issue_date_does_not_change_forecast` shows that a signal value or a target vintage
published one second after the issue date leaves M0, M1, seasonal naive and ETS unchanged, and that the same value
published on the issue date does change M1.

## 4. Sanity checks

- Scored months per k (`summary.json`): 141 for A, B2 at every k and B1 at k = 0–2; **140 for B1 at k = 3**; 165 for C.
  The missing B1 month is 2014-01 at k = 3: M1 had too few training rows (the code needs more rows than the 6
  parameters; the next month has 7). M1's training sample for B1 starts in 2013-01, because `TOTALNSA` has no vintage
  before 2013-01-31.
- M0 at k = 0 beats seasonal naive for every pair (A 0.477 vs 1.073, B1/B2 0.829 vs 1.021, C 0.333 vs 0.626).
- The ceiling is at least as good as M1 in 14 of 16 cells. It is worse in A at k = 0 (0.344 vs 0.332) and B2 at
  k = 3 (1.078 vs 1.032). Likely cause: the ceiling trains from 2006-01 on final values, while M1 trains only on rows
  whose signal was published by their own issue date (A from 2009-09), so the two fit different samples. For B2 and C
  at k = 0 the ceiling equals M1, as it must for a snapshot signal that is complete at the issue date.
- Placebos for A and C stay within 0.02–0.03 of M0 at k = 0 and 1. For B1 one placebo beats M0 by 0.095 at k = 3
  (placebo4 0.966 vs 1.061). B1's M1-type models train on 7–152 rows against M0's 94–236, so their errors vary more.
  No timing fault was found (section 3).

## 5. Confirmatory results per pair

Mean scaled error (MAPE in brackets), development months (US 2014-01 … 2025-09, Germany 2012-01 … 2025-09). File:
`metrics_dev.csv` (regime `all`). Second table: M1 vs M0, DM-HLN with k + 1 autocovariances, Holm over all 16 tests,
moving-block bootstrap (block 12, 2,000 draws, seed 0). File: `confirmatory.csv`. Conditions: 1 = Holm rejects in
favour of M1 and the interval excludes 0; 2 = M1 below every placebo and shifted copy; 3 = M1 below M0, seasonal naive
and ETS.

### A: gasoline price (GASREGW) -> gasoline stations (RSGASSN)

| k | months | M0 | M1 | seasonal naive | ETS | best placebo | worst placebo | best shifted copy | ceiling |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 141 | 0.477 (5.55 %) | 0.332 (3.90 %) | 1.073 (12.04 %) | 0.428 (5.02 %) | 0.461 (5.36 %) placebo7 | 0.476 (5.54 %) placebo8 | 0.461 (5.37 %) shift23 | 0.344 (4.06 %) |
| 1 | 141 | 0.648 (7.41 %) | 0.397 (4.58 %) | 1.084 (12.11 %) | 0.557 (6.59 %) | 0.639 (7.35 %) placebo10 | 0.662 (7.58 %) placebo8 | 0.638 (7.34 %) shift23 | 0.379 (4.47 %) |
| 2 | 141 | 0.755 (8.46 %) | 0.553 (6.29 %) | 1.094 (12.18 %) | 0.641 (7.55 %) | 0.764 (8.58 %) placebo7 | 0.807 (9.15 %) placebo8 | 0.773 (8.80 %) shift23 | 0.401 (4.71 %) |
| 3 | 141 | 0.854 (9.43 %) | 0.706 (7.96 %) | 1.104 (12.26 %) | 0.711 (8.33 %) | 0.826 (9.15 %) placebo7 | 0.909 (10.25 %) placebo9 | 0.842 (9.51 %) shift29 | 0.409 (4.81 %) |

| k | M1 - M0 | DM-HLN stat | p | Holm p | bootstrap 95 % | 1 | 2 | 3 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | -0.145 | -4.42 | 0.0000 | 0.0003 | [-0.206, -0.080] | yes | yes | yes | **PASS** |
| 1 | -0.251 | -4.61 | 0.0000 | 0.0001 | [-0.348, -0.156] | yes | yes | yes | **PASS** |
| 2 | -0.202 | -4.53 | 0.0000 | 0.0002 | [-0.278, -0.134] | yes | yes | yes | **PASS** |
| 3 | -0.148 | -3.46 | 0.0007 | 0.0093 | [-0.228, -0.070] | yes | yes | yes | **PASS** |

### B1: vehicle unit sales (TOTALNSA) -> car dealers (RSMVPDN)

| k | months | M0 | M1 | seasonal naive | ETS | best placebo | worst placebo | best shifted copy | ceiling |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 141 | 0.829 (4.47 %) | 0.826 (4.61 %) | 1.021 (5.51 %) | 0.710 (3.96 %) | 0.861 (4.82 %) placebo5 | 0.892 (4.97 %) placebo6 | 0.859 (4.78 %) shift23 | 0.657 (3.57 %) |
| 1 | 141 | 0.943 (5.10 %) | 1.021 (5.67 %) | 1.027 (5.50 %) | 0.777 (4.35 %) | 1.000 (5.49 %) placebo4 | 1.049 (5.73 %) placebo2 | 0.979 (5.33 %) shift29 | 0.758 (4.08 %) |
| 2 | 141 | 0.995 (5.27 %) | 1.063 (5.82 %) | 1.034 (5.51 %) | 0.805 (4.41 %) | 0.975 (5.36 %) placebo4 | 1.115 (6.05 %) placebo7 | 0.993 (5.38 %) shift29 | 0.799 (4.27 %) |
| 3 | 140 | 1.061 (5.61 %) | 1.046 (5.65 %) | 1.035 (5.50 %) | 0.830 (4.53 %) | 0.966 (5.31 %) placebo4 | 1.181 (6.39 %) placebo7 | 1.007 (5.47 %) shift29 | 0.888 (4.72 %) |

| k | M1 - M0 | DM-HLN stat | p | Holm p | bootstrap 95 % | 1 | 2 | 3 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | -0.002 | -0.04 | 0.9689 | 1.0000 | [-0.179, 0.103] | no | yes | no | **NOT PASS** (failed: 1,3) |
| 1 | 0.078 | 0.98 | 0.3272 | 1.0000 | [-0.105, 0.215] | no | no | no | **NOT PASS** (failed: 1,2,3) |
| 2 | 0.068 | 0.66 | 0.5087 | 1.0000 | [-0.135, 0.232] | no | no | no | **NOT PASS** (failed: 1,2,3) |
| 3 | -0.015 | -0.14 | 0.8894 | 1.0000 | [-0.245, 0.180] | no | no | no | **NOT PASS** (failed: 1,2,3) |

### B2: Google Trends -> car dealers (RSMVPDN)

| k | months | M0 | M1 | seasonal naive | ETS | best placebo | worst placebo | best shifted copy | ceiling |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 141 | 0.829 (4.47 %) | 0.851 (4.61 %) | 1.021 (5.51 %) | 0.710 (3.96 %) | 0.823 (4.47 %) placebo3 | 0.866 (4.69 %) placebo10 | 0.833 (4.49 %) shift23 | 0.851 (4.61 %) |
| 1 | 141 | 0.943 (5.10 %) | 0.994 (5.37 %) | 1.027 (5.50 %) | 0.777 (4.35 %) | 0.929 (5.06 %) placebo3 | 1.004 (5.41 %) placebo2 | 0.945 (5.09 %) shift13 | 0.971 (5.26 %) |
| 2 | 141 | 0.995 (5.27 %) | 1.018 (5.38 %) | 1.034 (5.51 %) | 0.805 (4.41 %) | 1.002 (5.33 %) placebo6 | 1.102 (5.91 %) placebo1 | 0.995 (5.30 %) shift23 | 1.016 (5.41 %) |
| 3 | 141 | 1.056 (5.59 %) | 1.032 (5.48 %) | 1.028 (5.46 %) | 0.825 (4.51 %) | 1.090 (5.81 %) placebo3 | 1.188 (6.40 %) placebo1 | 1.075 (5.71 %) shift17 | 1.078 (5.73 %) |

| k | M1 - M0 | DM-HLN stat | p | Holm p | bootstrap 95 % | 1 | 2 | 3 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.022 | 0.82 | 0.4134 | 1.0000 | [-0.040, 0.090] | no | no | no | **NOT PASS** (failed: 1,2,3) |
| 1 | 0.052 | 1.30 | 0.1961 | 1.0000 | [-0.025, 0.155] | no | no | no | **NOT PASS** (failed: 1,2,3) |
| 2 | 0.023 | 0.66 | 0.5130 | 1.0000 | [-0.039, 0.096] | no | no | no | **NOT PASS** (failed: 1,2,3) |
| 3 | -0.024 | -0.85 | 0.3944 | 1.0000 | [-0.068, 0.030] | no | yes | no | **NOT PASS** (failed: 1,3) |

### C: truck toll index -> German production (bbk-production)

| k | months | M0 | M1 | seasonal naive | ETS | best placebo | worst placebo | best shifted copy | ceiling |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 165 | 0.333 (1.79 %) | 0.276 (1.47 %) | 0.626 (3.31 %) | 0.327 (1.77 %) | 0.331 (1.79 %) placebo1 | 0.343 (1.85 %) placebo6 | 0.326 (1.76 %) shift7 | 0.276 (1.47 %) |
| 1 | 165 | 0.415 (2.24 %) | 0.372 (2.02 %) | 0.623 (3.28 %) | 0.393 (2.14 %) | 0.410 (2.23 %) placebo1 | 0.439 (2.39 %) placebo3 | 0.410 (2.23 %) shift7 | 0.299 (1.62 %) |
| 2 | 165 | 0.493 (2.69 %) | 0.447 (2.45 %) | 0.620 (3.27 %) | 0.433 (2.37 %) | 0.486 (2.66 %) placebo1 | 0.540 (2.94 %) placebo3 | 0.497 (2.73 %) shift23 | 0.279 (1.51 %) |
| 3 | 165 | 0.579 (3.15 %) | 0.518 (2.83 %) | 0.619 (3.27 %) | 0.497 (2.69 %) | 0.571 (3.11 %) placebo1 | 0.635 (3.52 %) placebo7 | 0.594 (3.27 %) shift23 | 0.332 (1.79 %) |

| k | M1 - M0 | DM-HLN stat | p | Holm p | bootstrap 95 % | 1 | 2 | 3 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0 | -0.057 | -2.01 | 0.0463 | 0.5553 | [-0.118, -0.006] | no | yes | yes | **NOT PASS** (failed: 1) |
| 1 | -0.043 | -1.14 | 0.2579 | 1.0000 | [-0.122, 0.010] | no | yes | yes | **NOT PASS** (failed: 1) |
| 2 | -0.046 | -1.32 | 0.1879 | 1.0000 | [-0.097, -0.001] | no | yes | no | **NOT PASS** (failed: 1,3) |
| 3 | -0.062 | -1.50 | 0.1350 | 1.0000 | [-0.127, -0.001] | no | yes | no | **NOT PASS** (failed: 1,3) |

## 6. PASS / NOT PASS grid

| k | A | B1 | B2 | C |
|---|---|---|---|---|
| 0 | PASS | NOT PASS (1, 3) | NOT PASS (1, 2, 3) | NOT PASS (1) |
| 1 | PASS | NOT PASS (1, 2, 3) | NOT PASS (1, 2, 3) | NOT PASS (1) |
| 2 | PASS | NOT PASS (1, 2, 3) | NOT PASS (1, 2, 3) | NOT PASS (1, 3) |
| 3 | PASS | NOT PASS (1, 2, 3) | NOT PASS (1, 3) | NOT PASS (1, 3) |

For A, M1 also beats ETS at every k, but at k = 3 only barely (0.706 vs 0.711). The decision leg (§15.6) may now be
written for A; it is not part of this job.

## 7. Exploratory readings (not part of the test)

### 7.1 With and without the shock window (targets 2020-03 … 2021-06)

File: `metrics_dev.csv` (regimes `without_shock`, `shock`) and `exploratory.csv` (BH over the 48 exploratory tests).
Without the shock window (125 US months, 149 German months), mean scaled error M0 → M1:

| k | A | B1 | B2 | C |
|---|---|---|---|---|
| 0 | 0.437 → 0.316 | 0.566 → 0.647 | 0.566 → 0.613 | 0.271 → 0.231 |
| 1 | 0.582 → 0.354 | 0.579 → 0.693 | 0.579 → 0.646 | 0.306 → 0.292 |
| 2 | 0.665 → 0.482 | 0.638 → 0.736 | 0.638 → 0.687 | 0.375 → 0.326 |
| 3 | 0.762 → 0.619 | 0.697 → 0.745 | 0.694 → 0.675 | 0.450 → 0.394 |

Inside the shock window (16 months), at k = 0: A 0.794 → 0.464; B1 2.879 → 2.225; B2 2.879 → 2.710; C 0.907 → 0.693.
Outside the shock window, B1 is worse with the signal at every k and B2 at k = 0–2; their near-equal or lower whole-period
errors at some k come from these 16 months. A and C are better with the signal both inside and outside the window. For C
without the shock window, M1 vs M0 at k = 0 has raw p 0.0024, BH p 0.023, interval [−0.061, −0.010]. With 16 months and
block 12 the shock-window intervals are not reliable.

### 7.2 M1 against ETS (paired, `exploratory.csv`)

A: M1 lower at k = 0 (−0.096, BH p 0.046), k = 1 (−0.160, BH p 0.057), k = 2 (−0.088, BH p 0.315), k = 3 (−0.005,
BH p 0.964). B1 and B2: M1 higher than ETS at every k (+0.12 to +0.26). C: −0.051 at k = 0 (BH p 0.305), and +0.014
and +0.021 at k = 2 and 3. ETS is the best history-only method for B1, B2 and C at k ≥ 2.

### 7.3 Ceiling

See the tables in section 5. For A the ceiling stays near 0.34–0.41 at every k while M1 rises from 0.332 to 0.706:
most of A's loss at larger k is the signal not yet being known. For C the ceiling is 0.276–0.332 against M1's
0.276–0.518.

### 7.4 Second reading, 2025-10 … 2026-09 (12 months)

File: `metrics_second_reading.csv` (regime `all`). Mean scaled error. The US block had been opened once before for
other models (§7).

| pair | k | M0 | M1 | seasonal naive | ETS | ceiling |
|---|---|---|---|---|---|---|
| A | 0 | 0.640 | 0.214 | 1.460 | 0.533 | 0.205 |
| A | 1 | 1.072 | 0.473 | 1.475 | 0.757 | 0.226 |
| A | 2 | 1.385 | 0.913 | 1.477 | 0.858 | 0.202 |
| A | 3 | 1.624 | 1.217 | 1.477 | 0.983 | 0.242 |
| B1 | 0 | 0.562 | 0.660 | 0.484 | 0.372 | 0.646 |
| B1 | 1 | 0.743 | 0.680 | 0.449 | 0.354 | 0.652 |
| B1 | 2 | 0.802 | 0.705 | 0.448 | 0.378 | 0.712 |
| B1 | 3 | 0.751 | 0.697 | 0.447 | 0.362 | 0.539 |
| B2 | 0 | 0.562 | 0.536 | 0.484 | 0.372 | 0.536 |
| B2 | 1 | 0.743 | 0.728 | 0.449 | 0.354 | 0.788 |
| B2 | 2 | 0.802 | 0.822 | 0.448 | 0.378 | 0.827 |
| B2 | 3 | 0.751 | 0.736 | 0.447 | 0.362 | 0.753 |
| C | 0 | 0.184 | 0.250 | 0.209 | 0.171 | 0.250 |
| C | 1 | 0.322 | 0.314 | 0.213 | 0.270 | 0.288 |
| C | 2 | 0.476 | 0.370 | 0.215 | 0.230 | 0.349 |
| C | 3 | 0.502 | 0.461 | 0.226 | 0.200 | 0.278 |

A keeps a large gain (M1 0.214 vs M0 0.640 at k = 0). B1, B2 and C do not: seasonal naive and ETS are better than M1
in every cell for B1 and B2, and for C at every k. Twelve months are too few for a test; none was run.

## 8. Deviations from §15

1. **Target vintage for training rows.** §15.2 says the target history is the vintage known on the issue date "for
   every training row". The US component vintages start 2013-05-13, so a 2006–2013 training issue date has no
   vintage. Read as: every training row of a forecast is built from the target vintage known at that forecast's issue
   date. L(t) of a training row is the latest month first released by the row's own issue date; for US months whose
   first stored row is ALFRED's first vintage, the release is assumed at month end + 16 days.
2. **M1 training rows.** A training row whose signal features are undefined at its own issue date is not used by M1,
   the placebos, the shifted copies or (for undefined final values) the ceiling. M0 keeps every row from 2006-01. So
   M1 for A trains from 2009-09 (46–52 rows at the first scored month) and M1 for B1 from 2013-01 (7–12 rows at the first scored month), the first
   ALFRED vintages of the signals. One B1 month at k = 3 is not scored (section 4).
3. **Units for C.** `bbk-production` is re-based between vintages (the ratio of final to real-time levels over the
   12 months to L runs from 0.910 to 1.055 in the run). Scoring against the latest vintage needs one base. Every C
   forecast and its scale are multiplied by r = mean(final) / mean(real-time vintage) over the 12 months to L
   (`units_ratio` in the forecast files). r is the same for every model at a given forecast. US targets are scored
   as written (no conversion).
4. **B2 has two series.** "Two signal features" was applied per category: four features for B2.
5. **Weekly signal, single week.** When month T is not complete, "the signal twelve months before the period of s*"
   is the latest week on or before the date 12 months earlier (within 7 days).
6. **ETS and scale window.** ETS is statsforecast `AutoETS(season_length=12)` called directly (as in
   `rq1_t1_monthly`), not through `models.stat_quantiles_at`, on the target history 2005-01 … L known at the issue
   date. The seasonal scale uses the same window.
7. **Controls.** Placebos use `rq1.placebo_vintages` (seeds 1–10): a random walk in logs from the first final value,
   each period published on the real signal's first-release date. Shifted copies take the final value of the period
   7, 13, 17, 23 or 29 months earlier and publish it on the later period's first-release date.
8. **Exploratory tests.** M1 vs M0 inside and outside the shock window was also run as a paired test, with M1 vs ETS,
   all under BH (48 tests). This adds no confirmatory test.

## 9. Not verified

- B2 and C are single snapshots with no vintages. Google Trends values come from a sample, are rescaled and rounded,
  and a later request can give different numbers. The C seasonal adjustment is the 2026-11 one, revised every month,
  so past values carry later information.
- C release dates are assumed (month end + 15 days). The index was introduced by Destatis and BAG/BALM in 2018 (WISTA
  6/2018, as cited in the Destatis report), so values before then were not published in real time. When the
  monthly series was first published was not checked.
- A note on US levels: in a one-off check outside the run, the final-to-real-time level ratio over 12 months ranged
  0.956–1.053 for `RSGASSN` and 0.981–1.005 for `RSMVPDN` at seven sampled dates. These revisions enter every model's
  error alike.
- Licences: Google Trends redistribution not verified; the GENESIS licence (dl-de/by-2-0) was not re-read.
- Tests: the new file and the existing files that touch `rq1`/`significance` pass when run one file at a time
  (`test_rq1_early` 7, `test_rq1` 13, `test_rq1_t1` 13, `test_rq1_iowa` 7, `test_rq2` 22, `test_iowa_c1` 23,
  `test_iowa_leading` 6, `test_outside_factors` 13; 104 in all). Run together in one pytest call, collection fails on
  a missing `pydantic` import from `control_plane` in this venv; that was not investigated.

## 10. Decision leg (PROTOCOL §15.7)

> **Stated inputs, not data.** Holding cost 1, shortage cost 2, 5, 10 or 20 per lost unit, order cost 0, lead time
> 1 or 2 months, review every month, pack 1, no minimum, lost sales, and the starting stock are assumptions. Demand is
> the latest vintage of `RSGASSN` (US gasoline stations, $ million per month). This national series stands in for one
> fuel retailer's monthly demand; it is not a retailer's demand. All costs are simulated costs in that unit.
>
> **k = 0 and k = 1 forecasts cannot serve this decision.** The order for month T is placed on day 8 of T − 1 and
> arrives at the start of T. On that day only the k = 2 forecast of T exists. The k = 0 and k = 1 forecasts are issued
> after month T has started.

Rule: `PROTOCOL.md` §15.7 (commit `f4f091b`). Code: `forecast_worker/experiments/rq1_early_cost.py`, config
`configs/rq1_early_cost.json`, tests `tests/test_rq1_early_cost.py` (code commit `2ece37e`). The simulator
`experiments/simulate.py` is unchanged. Run on 2026-11-19, no `--final`.

Run directory: `THESIS_DATA_DIR/runs/rq1_early_cost-cbab464b6907/` (git `2ece37e`, `forecast_worker` clean;
`python -m forecast_worker.experiments verify <dir>` passes). Every number below is copied from that directory; the
file is named with each table.

**Inputs.** The pair-A forecasts were read as issued from `rq1_early-a5fc20b6e0c6/forecasts_dev.csv`, after `verify`
of that directory and a check of the file's sha256 (`8619a930…0955ba3`, pinned in the config). No model was refitted. Every
`actual` in that file equals the latest target vintage (checked in the run).

**Timing.** Simulation period t is month M. The order placed on day 8 of M uses only (a) the forecast issued that day
and (b) the last 24 own errors whose target months were first released by that day. Each error is
log(target as known on that day) − log(forecast). The order arrives at the start of M + L. For L = 2 the path is the
k = 2 forecast of M + 1 and the k = 3 forecast of M + 2, and each error path is the pair of errors from one earlier
issue date. The point policy's trailing spread uses the target vintage known on the issue date. `decision_audit.csv`
lists, per order, the issue date, the latest released month, the targets and the first and last error target.

**Starting stock.** The rule `rq3.py` uses: ceil(mean of the latest-vintage demand of the 28 months ending at the first
simulated month 2016-01, times the window W = L). That is 41,532 for L = 1 and 83,063 for L = 2 (`summary.json`). It
is the same for every source.

### 10.1 Main setting: quantile policy, L = 1, shortage to holding 10

Months 2016-01 … 2025-09 (117). File: `metrics.csv` (policy `quantile`, lead time 1, ratio 10, regime `all`).

| Source | Mean monthly cost | Holding | Shortage | Fill rate |
|---|---|---|---|---|
| seasonal naive | 20,152.3 | 9,824.3 | 10,328.0 | 0.9777 |
| ETS | 10,378.8 | 5,692.6 | 4,686.2 | 0.9899 |
| M0 | 12,451.7 | 7,038.6 | 5,413.1 | 0.9883 |
| M1 | 11,186.9 | 5,079.4 | 6,107.5 | 0.9868 |
| perfect foresight | 90.5 | 90.5 | 0.0 | 1.0000 |

M1's mean monthly cost is **7.79 % higher than ETS** and **10.16 % lower than M0** (`confirmatory.csv`, `pct_diff`).

### 10.2 Confirmatory tests

Monthly total cost, d = cost(M1) − cost(other). DM-HLN with 1 autocovariance; Holm at 0.05 over the two tests;
moving-block bootstrap 95 % interval (block 12, 2,000 draws, seed 0). File: `confirmatory.csv`.

| Pair | Months | Mean difference | DM-HLN stat | p | Holm p | Bootstrap 95 % |
|---|---|---|---|---|---|---|
| M1 − ETS | 117 | +808.1 | 0.42 | 0.676 | 0.794 | [−2,275.9, 3,142.4] |
| M1 − M0 | 117 | −1,264.8 | −0.85 | 0.397 | 0.794 | [−5,400.0, 1,524.9] |

Holm rejects neither test, and both intervals contain 0. **Verdict under the rule: "M1 lowers cost" does not hold**
(`summary.json`: "not shown that M1 lowers cost"). Expected before the run: M1 below M0 clearly, below ETS by a small
margin. M1 is below M0 by 10.16 %, but not significantly; M1 is above ETS.

### 10.3 Why the cost order differs from the forecast-error order

At k = 2, over the 116 months the orders cover, M1 has the lowest point error: mean scaled error 0.599, against ETS
0.676, M0 0.786 and seasonal naive 1.160 (`accuracy.csv`). By cost, ETS is lowest and M1 second. The order quantity
is the 10/11 quantile of forecast times exp(past error), not the point forecast. That quantile was checked against
the demand it had to cover (`quantile_accuracy.csv`, L = 1, ratio 10):

| Source | Share of months with demand ≤ quantile (target 0.909) | Mean pinball loss at 0.909 | Mean quantile − demand |
|---|---|---|---|
| seasonal naive | 0.819 | 1,839.6 | 8,775.5 |
| ETS | 0.793 | 943.4 | 5,177.3 |
| M0 | 0.784 | 1,133.5 | 6,461.5 |
| M1 | 0.716 | 1,017.6 | 4,415.4 |

All four quantiles cover less often than 0.909. M1's covers least often: its last 24 errors are narrower than the
errors that followed. The pinball loss puts the sources in the same order as the cost (ETS, M1, M0, seasonal naive).
Eleven times the pinball loss is close to the mean cost (ETS 10,377.8 vs 10,378.8; M1 11,193.4 vs 11,186.9), as
expected for a one-month window with shortage 10 and holding 1. So the better point forecast did not give the better
quantile, and the quantile sets the cost. No change to the pool or the policy was tried; §15.7 does not allow it.

### 10.4 Exploratory readings (not part of the test)

None of the 94 exploratory comparisons in `exploratory.csv` is rejected under Benjamini-Hochberg (q = 0.05). Mean
monthly cost from `metrics.csv`; percent and p from `exploratory.csv` (unadjusted DM p).

**Point policy** (forecast + 1 × trailing 28-month spread), L = 1, ratio 10:

| seasonal naive | ETS | M0 | M1 | perfect foresight | M1 vs ETS | M1 vs M0 |
|---|---|---|---|---|---|---|
| 21,766.7 | 7,532.8 | 10,563.8 | 7,264.8 | 90.5 | −3.56 % (p 0.811) | −31.23 % (p 0.040, BH 0.375) |

**Other shortage-to-holding ratios**, quantile policy, L = 1:

| Ratio | seasonal naive | ETS | M0 | M1 | M1 vs ETS | M1 vs M0 |
|---|---|---|---|---|---|---|
| 2 | 11,382.1 | 5,745.6 | 6,225.9 | 5,249.9 | −8.63 % (p 0.443) | −15.68 % (p 0.026, BH 0.375) |
| 5 | 15,633.3 | 8,280.6 | 9,068.5 | 8,061.1 | −2.65 % (p 0.847) | −11.11 % (p 0.274) |
| 20 | 27,825.7 | 12,366.5 | 18,810.5 | 14,340.1 | +15.96 % (p 0.619) | −23.77 % (p 0.115) |

Perfect foresight costs 90.5 at every ratio (holding on the starting stock in 2016-01 only).

**L = 2**, quantile policy, ratio 10 (order on day 8 of T − 2):

| seasonal naive | ETS | M0 | M1 | perfect foresight | M1 vs ETS | M1 vs M0 |
|---|---|---|---|---|---|---|
| 32,313.2 | 19,161.9 | 23,298.2 | 18,503.0 | 644.0 | −3.44 % (p 0.787) | −20.58 % (p 0.019, BH 0.375) |

**Shock window**, main setting:

| Months | n | seasonal naive | ETS | M0 | M1 | perfect foresight | M1 vs ETS | M1 vs M0 |
|---|---|---|---|---|---|---|---|---|
| without 2020-03 … 2021-06 | 101 | 16,592.4 | 8,835.5 | 10,173.7 | 10,254.3 | 104.8 | +16.06 % (p 0.309) | +0.79 % (p 0.951) |
| inside 2020-03 … 2021-06 | 16 | 42,624.4 | 20,120.8 | 26,831.5 | 17,074.1 | 0.0 | −15.14 % (p 0.802) | −36.37 % (p 0.139) |

Outside the shock window M1 is no cheaper than M0 and is 16.06 % dearer than ETS. M1's lower cost against M0 in the
main table comes from the 16 shock months.

### 10.5 Sanity checks

- Perfect foresight has the lowest cost in every setting and regime (`metrics.csv`).
- No negative cost, on-hand or order in `monthly.csv` (9,360 rows); stock conservation error 0.0 units.
- Fill rate in the main setting is 0.977–0.990 for the four forecast sources.
- 117 simulated months in every setting. Orders from forecasts: 116 at L = 1, 115 at L = 2 (`summary.json`). The first
  month (and, at L = 2, the second) is served by the starting stock. The last L decisions would arrive after 2025-09
  and order nothing.
- Error pool: 23 errors at the first L = 1 order (2016-01-08; targets 2014-01 … 2015-11), 24 from the second; 22 at
  the first L = 2 order (`decision_audit.csv`).
- The cost order differs from the k = 2 error order for M1 against ETS; section 10.3 gives the cause.

### 10.6 Deviations

1. **Stock position on day 8.** The unchanged simulator decides at the end of period M, after all of month M's sales.
   The forecast, the errors and the history are those of day 8, but the stock subtracted from the order-up-to level
   is the month-end stock. A real day-8 order would not know the rest of month M's sales. The same holds for every
   source.
2. **First months.** As in `rq3.py`, period 0 (2016-01) is served by the starting stock, so forecast orders serve
   2016-02 … 2025-09 at L = 1 and 2016-03 … 2025-09 at L = 2. Those first months cost the same for every source.
3. **Pool below 24 at the start.** Forecasts start at target 2014-01 and the latest released month on day 8 is two
   months back, so the first order has 23 errors (L = 1) or 22 (L = 2).
4. **Starting stock.** The rq3 rule includes the first simulated month in its 28-month mean, on the latest vintage.
5. **Point policy spread.** `PointPolicy` with k = 1 and a 28-period trail, applied to the last 28 released months of
   the vintage known on the issue date. These are not seasonally adjusted levels, so the spread includes the season.
6. **Bootstrap seed.** Both confirmatory pairs use seed 0, as §15.7 says (`rq3._comparisons` would use seed 0 and 1).
   The tests were computed with `significance` directly, not through `_comparisons`.
7. **Two runs.** After the first run, the cost order did not match the error order. A diagnostic file
   (`quantile_accuracy.csv`, the same measure as rq3's `accuracy_window`) was added to the code, the local code commit
   was amended, and the run was repeated into the same directory. The eight files of the first run were byte-identical
   in the second (sha256 checked). No setting, policy or pool was changed.

### 10.7 Not verified

- Whether a fuel retailer's demand moves like the national series. The costs, lead times and starting stock are
  assumptions; other values could change the ranking.
- Whether a wider or longer error pool would have covered M1's quantile better. That would be a new rule and was not run.
- The effect of deviation 1 (month-end stock instead of day-8 stock) was not measured.
- Tests: `test_rq1_early_cost` 6 (timing, the after-issue-date check, log-to-level errors, a hand-computed cost
  case, determinism). With `test_simulate` 21, `test_rq3b` 9, `test_rq1_early` 7, `test_rq2` 22,
  `test_outside_factors` 13 and `test_iowa_ops` 21 + 1 skipped, the joint call gives 99 passed, 1 skipped.

## 11. Follow-up: order level from a calibrated quantile (PROTOCOL §15.8, exploratory)

**Status.** This is a follow-up after the §15.7 result. It is exploratory: it gives sizes and intervals and no pass or
fail verdict. The §15.7 verdict ("not shown that M1 lowers cost") stands unchanged.

> **Stated inputs, not data.** Costs (holding 1, shortage 10, order 0), the lead time (1 month), the starting stock
> (41,532) and lost sales are assumptions. The national series `RSGASSN` (latest vintage, US $ million per month)
> stands in for one fuel retailer's monthly demand.

Run directory: `THESIS_DATA_DIR/runs/rq1_early_cost2-3d9227d4d1a1/` (`harness.verify` returns no problems). Code
`experiments/rq1_early_cost2.py`, config `configs/rq1_early_cost2.json`, tests `tests/test_rq1_early_cost2.py`.
Files: `monthly.csv` (one row per month, source, method and target), `metrics.csv`, `matched_fill.csv`,
`comparison_10_11.csv`, `alpha_updates.csv`, `qr_fits.csv`, `revision_by_year.csv`, `summary.json`, `manifest.json`.

Everything not named here is as in §15.7: the unchanged simulator, L = 1, the order for month M + 1 placed on day 8
of month M with the k = 2 forecast, 117 simulated months 2016-01 … 2025-09, 116 order levels (2016-02 … 2025-09).
"Coverage" is the share of those 116 months with demand at or below the order level. Costs are always at ratio 10,
also at targets other than 10/11.

Three ways to set the order level, each at τ = 0.80, 0.85, 0.90, 10/11, 0.95, 0.975:
- **adaptive**: forecast × exp(q), q = the α-quantile of all of the source's own past log errors known at the order
  date (23 at the first order, 138 at the last). α starts at τ and moves by 0.05 × (τ − c) once a month's figure is
  published; 113 updates per source and target.
- **quantile regression**: the §15.3 M0 and M1 regressions fitted for the τ-quantile (statsmodels `QuantReg`), same
  rows and timing. Refitting by ordinary least squares on the same rows gives the issued M0 and M1 forecasts to a
  relative difference of 2.2e-16 (`qr_fits.csv`). Training rows: M0 119 … 234, M1 73 … 188.
- **§15.7 band**: forecast plus the last 24 own log errors, for reference.

### 11.1 (a) Coverage against the target

Share of the 116 months with demand (latest vintage) at or below the order level:

| Source | Method | τ 0.8 | τ 0.85 | τ 0.9 | τ 10/11 | τ 0.95 | τ 0.975 |
|---|---|---|---|---|---|---|---|
| seasonal naive | adaptive | 0.802 | 0.836 | 0.853 | 0.853 | 0.862 | 0.871 |
| ETS | adaptive | 0.793 | 0.828 | 0.853 | 0.888 | 0.905 | 0.931 |
| M0 | adaptive | 0.698 | 0.724 | 0.767 | 0.776 | 0.810 | 0.871 |
| M1 | adaptive | 0.690 | 0.733 | 0.759 | 0.767 | 0.836 | 0.897 |
| M0 | quantile regression | 0.595 | 0.707 | 0.784 | 0.802 | 0.836 | 0.897 |
| M1 | quantile regression | 0.612 | 0.690 | 0.759 | 0.759 | 0.862 | 0.888 |
| seasonal naive | §15.7 band | 0.750 | 0.784 | 0.819 | 0.819 | 0.836 | 0.862 |
| ETS | §15.7 band | 0.733 | 0.759 | 0.793 | 0.793 | 0.871 | 0.931 |
| M0 | §15.7 band | 0.716 | 0.750 | 0.784 | 0.784 | 0.810 | 0.845 |
| M1 | §15.7 band | 0.638 | 0.664 | 0.716 | 0.716 | 0.793 | 0.897 |

Adaptive calibration did not bring every source close to its target. At 10/11 (0.909) M1 reached 0.767 and M0 0.776.
ETS (0.888) and seasonal naive (0.853) came closer.

**Why.** The update can only use the demand as it is known at the order date, which is mostly the first release. The
simulator scores against the latest vintage. Measured against the demand as first known at an order date
(`coverage_first_known` in `metrics.csv`, 113 months), adaptive coverage at 10/11 is 0.894 for M0, 0.867 for M1,
0.912 for ETS and 0.858 for seasonal naive. The gap comes from revisions. The latest vintage is above the first
known value by 7.7 % on average in 2016 and 5.0 % in 2017, and below it by 3.2 % in 2021 and 5.0 % in 2022
(log differences, `revision_by_year.csv`; 0.6 % over all 113 months). For M1 at 10/11, 12 months count as covered on
the first known value and as not covered on the latest; 10 of them are 2016-03 … 2017-06. M0 and M1 forecast the
level of the vintage known at the time, and their error spread is narrow, so a revision of 5–10 % moves the month
out of cover. Seasonal naive and ETS have wider error quantiles, which absorb more of it. Under the §15.7 band the
same holds: M1's 0.716 at 10/11 is 0.823 on the first known value.

### 11.2 (b) Fill rate and stock

Fill rate / mean stock on hand (US $ million) over the 117 months:

| Source | Method | τ 0.8 | τ 0.85 | τ 0.9 | τ 10/11 | τ 0.95 | τ 0.975 | stock at fill rate 0.99 |
|---|---|---|---|---|---|---|---|---|
| seasonal naive | adaptive | 0.9736 / 8,362 | 0.9795 / 9,459 | 0.9835 / 11,284 | 0.9844 / 11,946 | 0.9869 / 12,311 | 0.9886 / 13,871 | not reached (max 0.9886) |
| ETS | adaptive | 0.9884 / 5,337 | 0.9908 / 6,064 | 0.9939 / 6,690 | 0.9930 / 7,303 | 0.9955 / 9,000 | 0.9969 / 9,903 | 5,816 (0.8 … 0.85) |
| M0 | adaptive | 0.9814 / 6,187 | 0.9837 / 6,669 | 0.9860 / 7,274 | 0.9869 / 7,507 | 0.9908 / 7,621 | 0.9935 / 9,729 | 7,597 (10/11 … 0.95) |
| M1 | adaptive | 0.9841 / 4,674 | 0.9879 / 5,287 | 0.9913 / 5,856 | 0.9912 / 6,029 | 0.9937 / 6,736 | 0.9956 / 7,899 | 5,636 (0.85 … 0.9) |
| M0 | quantile regression | 0.9704 / 2,687 | 0.9770 / 3,212 | 0.9819 / 3,989 | 0.9827 / 4,151 | 0.9847 / 5,359 | 0.9865 / 6,693 | not reached (max 0.9865) |
| M1 | quantile regression | 0.9782 / 2,387 | 0.9830 / 2,733 | 0.9857 / 3,333 | 0.9864 / 3,389 | 0.9882 / 4,454 | 0.9925 / 5,722 | 4,986 (0.95 … 0.975) |
| seasonal naive | §15.7 band | 0.9673 / 8,058 | 0.9727 / 8,819 | 0.9777 / 9,824 | 0.9777 / 9,824 | 0.9821 / 11,246 | 0.9856 / 14,032 | not reached (max 0.9856) |
| ETS | §15.7 band | 0.9849 / 4,780 | 0.9872 / 5,221 | 0.9899 / 5,693 | 0.9899 / 5,693 | 0.9938 / 6,658 | 0.9959 / 9,804 | 5,722 (10/11 … 0.95) |
| M0 | §15.7 band | 0.9824 / 4,992 | 0.9858 / 5,914 | 0.9883 / 7,039 | 0.9883 / 7,039 | 0.9890 / 8,616 | 0.9928 / 10,857 | 9,207 (0.95 … 0.975) |
| M1 | §15.7 band | 0.9807 / 3,591 | 0.9839 / 4,144 | 0.9868 / 5,079 | 0.9868 / 5,079 | 0.9909 / 5,868 | 0.9955 / 8,150 | 5,702 (10/11 … 0.95) |

The last column interpolates stock linearly between the two neighbouring targets named in brackets
(`matched_fill.csv`). At a fill rate of 0.99 the lowest stock is M1 with quantile regression (4,986), then M1
adaptive (5,636), M1 band (5,702), ETS band (5,722) and ETS adaptive (5,816). M0 needs 7,597 (adaptive) and 9,207
(band). Seasonal naive and M0 with quantile regression do not reach 0.99 at any target. The M1–ETS stock difference
at 0.99 is small under the band (5,702 against 5,722) and under adaptive calibration (5,636 against 5,816); no
interval was computed for it.

### 11.3 (c) Cost at the 10/11 target

Mean monthly cost:

| Months | n | seasonal naive adaptive | ETS adaptive | M0 adaptive | M1 adaptive | M0 QR | M1 QR | seasonal naive band | ETS band | M0 band | M1 band | perfect foresight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 117 | 19,185.8 | 10,523.4 | 13,580.6 | 10,124.0 | 12,179.6 | 9,686.7 | 20,152.3 | 10,378.8 | 12,451.7 | 11,186.9 | 90.5 |
| without 2020-03 … 2021-06 | 101 | 16,494.9 | 10,130.3 | 11,452.6 | 9,170.2 | 10,207.0 | 8,325.5 | 16,592.4 | 8,835.5 | 10,173.7 | 10,254.3 | 104.8 |
| inside 2020-03 … 2021-06 | 16 | 36,172.2 | 13,005.0 | 27,013.4 | 16,145.1 | 24,631.9 | 18,279.7 | 42,624.4 | 20,120.8 | 26,831.5 | 17,074.1 | 0.0 |

M1 against the comparator, in percent of the comparator's mean cost, with the moving-block bootstrap 95 % interval
(block 12, 2,000 draws, seed 0) of the mean difference divided by the same mean (`comparison_10_11.csv`):

| Months | M1 adaptive vs ETS adaptive | M1 adaptive vs M0 adaptive | M1 QR vs ETS adaptive | M1 QR vs M0 QR | M1 band vs ETS band | M1 band vs M0 band |
|---|---|---|---|---|---|---|
| all (117) | −3.79 % [−30.60, +26.51] | −25.45 % [−55.93, −7.62] | −7.95 % [−56.54, +44.72] | −20.47 % [−49.71, −4.23] | +7.79 % [−21.93, +30.28] | −10.16 % [−43.37, +12.25] |
| without shock (101) | −9.48 % [−28.89, +3.25] | −19.93 % [−55.37, −0.43] | −17.82 % [−63.43, +27.22] | −18.43 % [−60.12, +9.14] | +16.06 % [+1.23, +26.37] | +0.79 % [−33.02, +27.35] |
| inside shock (16) | +24.15 % [−89.19, +24.15] | −40.23 % [−47.41, −10.25] | +40.56 % [−99.00, +44.13] | −25.79 % [−35.02, −10.70] | −15.14 % [−92.77, −13.15] | −36.37 % [−41.57, −11.03] |

With a calibrated order level, M1 costs less than ETS on the point estimate: −3.79 % (adaptive) and −7.95 %
(quantile regression), against +7.79 % under the band. Both intervals include zero and are wide. Against M0, M1 is
25.45 % (adaptive) and 20.47 % (quantile regression) cheaper, and these intervals exclude zero. Outside the shock
window M1 is below ETS by 9.48 % (adaptive, interval −28.89 … +3.25) and 17.82 % (quantile regression, −63.43 …
+27.22), where the band had M1 16.06 % above ETS. Inside the shock window M1 is above ETS adaptive by 24.15 % and
40.56 %. The shock window has 16 months and a block of 12, so its intervals are unreliable; some do not contain their
own point estimate.

### 11.4 Sanity checks

- With the §15.7 band at 10/11 the costs are those of §15.7 exactly: seasonal naive 20,152.3, ETS 10,378.8, M0
  12,451.7, M1 11,186.9, perfect foresight 90.5 (`summary.json` → `checks.reproduce_15_7`, equal as floats).
- Perfect foresight has the lowest cost (90.5) of all runs. Stock conservation error 0.0 units.
- Higher target, more stock: holds for every source and method (non-decreasing; the band gives the same level at 0.9
  and 10/11, because with 24 errors both pick the 22nd; 0.9 × 24 = 21.6 and 10/11 × 24 = 21.8).
- Higher target, higher fill rate: holds except two adjacent steps under adaptive calibration, ETS 0.9 → 10/11
  (0.9939 → 0.9930) and M1 0.9 → 10/11 (0.9913 → 0.9912). The α path depends on τ, so the order levels of
  neighbouring targets differ month by month.
- Coverage under adaptive calibration is not near its target for M0 and M1. Section 11.1 gives the cause.
- `QuantReg` gave 5 warnings over 1,392 fits (`qr_fits.csv`); the fits were used as returned.

### 11.5 Deviations

1. **Adaptive outcome on the value known at the order date.** c compares the order level with the demand as known at
   the first order date after the month's publication (the target vintage on that date), not with the latest
   vintage. This follows "only values known at the order date". Coverage in table (a) uses the latest vintage, as
   the simulator does.
2. **α starts at τ at the first simulated order (2016-01).** Earlier forecast months (2014-01 … 2015-12) fill the
   error pool only and do not update α.
3. **Quantile regression has no ETS variant.** For "M1 against ETS" under quantile regression, ETS uses adaptive
   calibration.
4. **Percent intervals.** The interval is the bootstrap interval of the mean difference divided by the comparator's
   mean cost, not a bootstrap of the ratio.
5. **Quantile of the errors.** The α-quantile uses the inverted empirical distribution (`method="inverted_cdf"`),
   the same rule as `simulate.window_quantile`.
6. **Matched fill rate.** Interpolation uses the first pair of neighbouring targets (sorted by τ) whose fill rates
   enclose 0.99. For ETS and M1 adaptive the fill rate is not monotone in τ; the first crossing is used.
7. **Diagnostic columns added after the first run.** The first run showed the coverage gap. The columns
   `demand_first_known`, `covered_first_known`, `coverage_first_known` and the file `revision_by_year.csv` were
   added, and the run was repeated into the same directory. The order-level, simulation and comparison code was not
   changed. The first run's files were overwritten and not hashed, so their identity with the second run is not
   proven by checksum.

### 11.6 Not verified

- Whether a fuel retailer's demand moves like the national series, and whether other costs, lead times or starting
  stock would change the ranking.
- What caused the 2016–2017 and 2021–2022 revisions of `RSGASSN` (for example annual benchmark revisions). Only their
  size was measured.
- Whether scoring against the first known value instead of the latest vintage would change the cost comparison. That
  would be a new rule and was not run.
- No interval was computed for the stock difference at a fill rate of 0.99.
- Tests: `test_rq1_early_cost2` 6 passed (the α update and order level by hand, a publication-delay sequence by
  hand, a value published after the order date does not change the adaptive or the quantile-regression order level,
  determinism and the band reproducing §15.7, the level policy). `test_rq1_early_cost` 6, `test_rq1_early` 7,
  `test_simulate` 21 and `test_rq2` 22 (which holds the `significance` tests) passed.
