# Protocol T1: completing research question 1 (fixed 2026-11-15, before any T1 code or run)

Written by the author before any T1 experiment code exists. It closes the gaps between the thesis proposal (12 October
2026, section 6.2 and section 7) and the evidence in `RESULTS_RQ1_DEV.md` / `RESULTS_FINAL.md`. Nothing here changes
an earlier protocol, result or reserved block. **Development periods only; no `--final`; no reserved block is read.**

## 0. Why this run exists (the author's three lines)

- **Thesis sentence it must support or refute:** "External information that is known in advance at the forecast date
  (events, promotion-type days, planned prices) improves product-level forecasts, while late-published, revised
  economic indicators do not, whatever the model family."
- **Expected result, stated before the run:** (a) seasonal ARIMA and ETS will be close to seasonal naive on the monthly
  sets and the dynamic regression with real-time indicators will not beat its own history-only version (same answer as
  LightGBM and ridge); (b) on M5, events and SNAP days will lower the error by a small amount overall (roughly 1 to
  3 %) and by more on event days and in the FOODS category; a realized future price will help items whose price
  changes, the last known price little. Basis: the existing RQ1 results and published M5 competition findings. This is
  an expectation, not a result.
- **Worth the usage:** yes. If (b) holds, question 1 gets its positive side ("when it helps"); if it fails, three
  signal types failing on four datasets is itself the finding. Either outcome is written into chapter 6.

## 1. Part A: the methods the proposal names, on the monthly track

Datasets, origins, horizons, gaps, targets, metric definitions and the indicator sets are **exactly those of the
existing development runs** `rq1_indicators_de` and `rq1_indicators_us` (PROTOCOL.md section 13). No reserved month.

Added methods:
1. **Baselines:** naive, ETS (AutoETS, the harness's existing `ets`), seasonal ARIMA (the harness's existing `arima`,
   AutoARIMA with season 12). Reported next to the seasonal naive already in the tables.
2. **Dynamic regression:** regression with ARIMA errors. For horizon h, the regressors are the real-time indicators as
   known at the information cutoff of the origin (the same `as_of` rule as RQ1), entered at the lag that makes them
   known for the target month (no future regressor value is used). Variants: history only (the seasonal ARIMA above),
   + real-time indicators, + oracle indicators (final vintage, no delay; comparison only). ARIMA orders are chosen
   on history only at each origin and reused across the three variants, so the variants differ only in regressors.
   If the automatic order search fails for a series at an origin, the fallback is the seasonal naive forecast and the
   count of fallbacks is reported.
3. **Selection stability** for the existing LightGBM + real-time indicators variant: at each origin and horizon, rank
   indicator features by total gain; report (i) for each indicator, the share of origins in which it is among the top
   5 indicator features, (ii) the mean pairwise Jaccard overlap of the top-5 sets across origins, (iii) the same two
   figures for the 10 placebo draws, (iv) how often each inner-validation parameter set is chosen. Descriptive.

**Pre-specified test (secondary family, Holm over 4 horizons, per dataset):** dynamic regression + real-time
indicators vs dynamic regression history only, paired scaled absolute error, the harness's dependence-aware test.
Everything else in Part A is descriptive.

## 2. Part B: predictors known in advance, on M5 (the operational track)

- **Data:** M5 development period only, the protocol's laptop subset (100 items, seed 20261112, all 10 stores =
  1,000 item-store series), daily. The reserved block (from 2016-05-23) is not read.
- **Origins and horizon:** 8 origins, 28 days apart, the last one 28 days before the reserved block starts; each
  forecasts 28 days ahead. Error is reported for days 1 to 7, 8 to 14, 15 to 28 and all.
- **Model:** the harness's pooled LightGBM for M5 (`lgbm_tuned` with its inner validation), same parameter sets for
  every variant. Reference: seasonal naive (7), ETS.
- **Variants (same training rows for all):**
  - H: sales lags and rolling means, day of week, day of month, month.
  - H + E: + event days from `calendar.csv` (event name and type 1 and 2), including the event of the target day.
  - H + S: + SNAP days of the store's state for the target day.
  - H + E + S: both. These are known years in advance.
  - H + E + S + P_last: + the item-store price last observed at the origin (truly known at the forecast date).
  - H + E + S + P_real: + the realized price of the target week. A retailer sets its own prices, but the data do not
    say when; this variant is therefore reported as **"planned-price scenario / oracle"** and never as a known-in-advance result.
- **Controls:** events and SNAP columns moved 14 days later; 10 draws of event days placed at random dates with the
  same yearly count (fixed seeds in the config).
- **Confirmatory claim (the only one in T1):** H + E + S has a lower pooled error than H at item-store level, tested
  on the three horizon bands with Holm. Error = the scaled error the protocol already uses for M5 item-store series
  (PROTOCOL.md; RMSSE-style for intermittent series; the implementer states which before running).
- **Pre-specified descriptive splits:** event days vs other days; SNAP days vs other days for FOODS, HOUSEHOLD and
  HOBBIES; items with at least one price change in the forecast window vs none.
- **Selection stability** as in Part A, for the event, SNAP and price features.

## 3. Reporting

`docs/forecast/thesis/RESULTS_T1_DEV.md`: the confirmatory result first, then Part A, then the exploratory tables,
each table labelled "development period". Limits: subset of M5 (100 of 3,049 items); M5 sales are censored by
stock-outs; one retailer; prices' planning date unknown; overlapping origins. Every number from a hashed run folder
that `verify` accepts. Figures for chapter 6 (PNG and the data behind them): error by variant and horizon for each
dataset; event-day vs other-day error on M5; selection-stability bars.

## 4. What may not happen

No change to this file after the first T1 run starts, except a dated "deviation" section stating what was changed and
why before the affected run. No tuning of feature construction after looking at results. No reserved data. No speed
work. No new datasets.

## Deviation 2026-11-15 (written before any T1 run; affects Part A, dynamic regression only)

**Change.** Section 1 item 2 names the history-only variant "the seasonal ARIMA above". As run, `dr:history` is the
seasonal ARIMA with the order (and constant / drift choice) found by the AutoARIMA search on the full history at that
origin, **re-estimated on the same months as the two regression variants**: the months where every real-time and
oracle regressor exists. The full-history AutoARIMA forecast is still reported, as the baseline `arima`. The
pre-specified test compares `dr:realtime` with this `dr:history`.

**Reason.** A regressor entered at lag k does not exist for the first k months of a series (German set: targets and
Bundesbank indicators both start 2000-01, so up to about 14 months are lost for h = 12). Comparing a regression
estimated on fewer months with an ARIMA estimated on all months would mix the effect of the regressors with the
effect of the sample. With the change the three variants share order, sample and estimation method and differ only
in regressors, which is what section 1 states they must do. No other rule changes.

## Deviation 2, 2026-11-15 (written after the first German Part A run, before any re-run; affects Part A, dynamic regression only)

**What happened.** The first German Part A run (`rq1_t1_monthly_de-09349b40dbd3`, commit `70a65fe`) finished and
verified. In it, 14 of 5,568 `dr:history` points (and 34 `dr:realtime`, 15 `dr:oracle`) had scaled errors above 10;
the worst forecasts were 10^5 to 10^6 for index values near 90. Inspection of four such cells showed a diverged
optimiser: the re-estimated fixed-order models had coefficients at their bounds (AR -2.0 / -1.0, MA and drift about
-390), with a non-stationary AR polynomial, while StatsForecast raised no error. The section 1 fallback rule ("if the
automatic order search fails ... seasonal naive") did not catch these failed estimations.

**Change.** A fixed-order fit (any of `dr:history`, `dr:realtime`, `dr:oracle`) now counts as failed, with the
seasonal-naive fallback and a count per variant, when it fails the admissibility test that StatsForecast's own
AutoARIMA search applies to every candidate model (`statsforecast/arima.py`, `myarima`): smallest root modulus of the
expanded AR or MA polynomial below 1.01, or an undefined coefficient variance. The rule is the search's, copied, not
a threshold chosen from the results; it also rejects some fits whose forecasts were not extreme (for example a seasonal
AR root of 1.0056). Nothing else changes: orders, regressors, samples, tests and the LightGBM / ARX rows are as before.

**Record.** The first German run is kept unchanged in `THESIS_DATA_DIR/runs/` and reported in RESULTS_T1_DEV.md as
superseded; the German and US Part A results are from runs of the corrected code. This change was made after seeing
results of the first German run; it is a correction of failure detection, disclosed as such.
