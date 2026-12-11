# T1 development results: completing research question 1

Status: 2026-11-16. The method section at the end was written and committed (`70a65fe`, 2026-11-15 21:39 CET) **before
any T1 run** and is unchanged below. Rules: `PROTOCOL_T1.md` (committed in `e34ad26` before any T1 code) and its two
dated deviations of 2026-11-15 (deviation 2 was written after the first German Part A run, see §2.4). Development
periods only; no `--final`. Every number is copied from a hashed run folder under `THESIS_DATA_DIR/runs/` that
`python -m forecast_worker.experiments verify` accepts (all four folders below: "verified: manifest, outputs and inputs match").

| Run | Commit | Started (UTC) | Wall time | Population |
|---|---|---|---|---|
| `rq1_t1_m5-e647ea176a8d` (Part B) | `0ce00f5` | 2026-11-15 22:17 | 3,821 s | 1,000 series, 8 origins, 223,804 points per method, 19 methods |
| `rq1_t1_monthly_de-09349b40dbd3-dev2` (Part A, German) | `0ce00f5` | 2026-11-15 21:21 | 2,429 s | 24 series × 58 origins × 4 horizons = 5,568 points per method |
| `rq1_t1_monthly_us-02d618992c67` (Part A, US) | `0ce00f5` | 2026-11-15 22:02 | 842 s | 13 × 35 × 4 = 1,820 points per method |
| `rq1_t1_monthly_de-09349b40dbd3` (superseded, §2.4) | `70a65fe` | 2026-11-15 20:39 | 2,340 s | as the German run |

All runs: `dirty_forecast_worker: false`. Commit `0ce00f5` = `70a65fe` + deviation 2 (admissibility rule) only.

**Short answer.** Predictors known in advance (events, SNAP days) lowered the M5 item-store error by a very small
amount (RMSSE −0.14 % overall, mean scaled squared error −0.4 % to −0.7 % per band); every bootstrap interval excludes
0, but after Holm over the three bands the pre-registered claim is **not distinguishable** (Holm p 0.095 / 0.095 /
0.133). Planned prices added nothing measurable. On the monthly track the dynamic regression with real-time indicators
was **worse** than its own history-only version (significant at h = 1 and 3 German, h = 3 US), the same answer as
LightGBM and ridge in RESULTS_RQ1_DEV.md. Seasonal ARIMA and ETS are the strongest German methods.

## 1. Confirmatory result (development period): M5, H+E+S vs H

Loss = mean scaled squared error (s2 = squared first-difference scale of the item-store's history to the origin) over
the band's days per (origin, series); 7,993 (origin, series) pairs, 8 origins, non-overlapping windows (0 lags).
d = loss(H+E+S) − loss(H); negative favours H+E+S.

| Band (days ahead) | MSSE H+E+S | MSSE H | mean d | 95% block-bootstrap interval | DM-HLN p | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| 1–7 | 0.7163 | 0.7192 | −0.0029 | −0.0049 … −0.0010 | 0.0317 | 0.0951 | not distinguishable |
| 8–14 | 0.6705 | 0.6735 | −0.0029 | −0.0051 … −0.0010 | 0.0399 | 0.0951 | not distinguishable |
| 15–28 | 0.7158 | 0.7206 | −0.0048 | −0.0106 … −0.0005 | 0.1327 | 0.1327 | not distinguishable |

The direction favours events + SNAP in every band and the intervals exclude 0, but the pre-registered rule needs Holm
rejection as well; with 8 origins the DM test has little power. Read: a gain of about 0.4 % to 0.7 % in MSSE that this
design cannot confirm. "Not distinguishable" is not evidence of no effect.

### Pooled error by variant (development period, M5 item-store, RMSSE)

| Variant | 1–7 | 8–14 | 15–28 | all | all, vs H |
|---|---|---|---|---|---|
| seasonal naive (7) | 1.0024 | 1.0040 | 1.0189 | 1.0171 | +31.5 % |
| ETS (harness, non-seasonal) | 0.7443 | 0.7406 | 0.7654 | 0.7637 | −1.25 % |
| H | 0.7545 | 0.7518 | 0.7757 | 0.7734 | 0 |
| H+E | 0.7542 | 0.7516 | 0.7746 | 0.7727 | −0.08 % |
| H+S | 0.7540 | 0.7516 | 0.7758 | 0.7732 | −0.02 % |
| **H+E+S** | 0.7535 | 0.7509 | 0.7744 | 0.7723 | −0.14 % |
| H+E+S+P_last | 0.7538 | 0.7508 | 0.7743 | 0.7724 | −0.13 % |
| H+E+S+P_real (planned-price scenario / oracle) | 0.7538 | 0.7508 | 0.7743 | 0.7723 | −0.13 % |
| control: H+E+S~shift14 | 0.7546 | 0.7517 | 0.7755 | 0.7733 | −0.01 % |
| control: H+Erand+S, median of 10 draws | 0.7543 | 0.7520 | 0.7764 | 0.7737 | — |

MSSE (the test loss), all days: H 0.7085, H+E 0.7065, H+S 0.7071, H+E+S 0.7046, P_last 0.7047, P_real 0.7046, shift14
0.7079, ETS 0.7013, seasonal naive 0.7085 → 1.2133. LightGBM H beats seasonal naive in every band (exploratory, BH);
H vs ETS is not distinguishable in any band (ETS has the lower RMSSE). Inner validation chose lag set "weekly", target
log1p in all 128 (origin × variant) fits; parameter set "product" 5 / "shallow" 3 of 8 origins for every real variant.

## 2. Part A: monthly track (development period)

Reused rows (seasonal naive, LightGBM, ARX, scale s_m) come from `rq1_indicators_de-12b76bc3a4e0` and
`rq1_indicators_us-290aca325f13` (verified; hashed inputs of the T1 runs); naive, ETS, seasonal ARIMA and the three
dynamic-regression variants are new. StatsForecast 2.1.1 (`AutoARIMA`, `ARIMA` with `X`).

### 2.1 Baselines (development period, MASE, seasonal scale)

| German manufacturing | h=1 | h=3 | h=6 | h=12 | all | skill vs s.naive (all) |
|---|---|---|---|---|---|---|
| seasonal naive | 1.164 | 1.183 | 1.175 | 1.673 | 1.299 | 0 |
| naive | 1.895 | 1.591 | 1.584 | 1.458 | 1.632 | −0.256 |
| ETS | 0.813 | 0.805 | 0.946 | 1.221 | 0.946 | 0.271 |
| seasonal ARIMA | **0.756** | **0.801** | **0.915** | **1.174** | **0.912** | 0.298 |
| dynamic regression, history | 0.818 | 0.853 | 0.963 | 1.241 | 0.969 | 0.254 |
| dynamic regression, + real-time | 0.886 | 0.937 | 0.983 | 1.299 | 1.026 | 0.210 |
| dynamic regression, + oracle | 0.883 | 0.922 | 0.984 | 1.320 | 1.027 | 0.209 |
| LightGBM history (recorded) | 0.832 | 0.897 | 1.030 | 1.259 | 1.005 | 0.227 |
| LightGBM + real-time (recorded) | 0.975 | 1.054 | 1.162 | 1.446 | 1.159 | 0.107 |
| ARX history (recorded) | 0.914 | 0.925 | 1.029 | 1.318 | 1.046 | 0.194 |
| ARX + real-time (recorded) | 0.901 | 0.965 | 1.063 | 1.346 | 1.069 | 0.177 |

| US retail | h=1 | h=3 | h=6 | h=12 | all | skill vs s.naive (all) |
|---|---|---|---|---|---|---|
| seasonal naive | 2.044 | 2.083 | 2.144 | 3.044 | 2.329 | 0 |
| naive | 2.406 | 3.169 | 3.416 | 3.794 | 3.196 | −0.372 |
| ETS | **1.826** | **2.030** | **2.133** | **2.588** | **2.144** | 0.079 |
| seasonal ARIMA | 2.039 | 2.133 | 2.319 | 2.850 | 2.335 | −0.003 |
| dynamic regression, history | 2.039 | 2.133 | 2.319 | 2.850 | 2.335 | −0.003 |
| dynamic regression, + real-time | 2.199 | 2.248 | 2.420 | 3.022 | 2.472 | −0.061 |
| dynamic regression, + oracle | 2.195 | 2.273 | 2.372 | 3.155 | 2.498 | −0.073 |
| LightGBM history (recorded) | 2.048 | 2.271 | 2.432 | 2.924 | 2.419 | −0.039 |
| LightGBM + real-time (recorded) | 1.987 | 2.266 | 2.648 | 3.240 | 2.535 | −0.089 |
| ARX history (recorded) | 2.301 | 2.493 | 2.613 | 4.603 | 3.002 | −0.289 |
| ARX + real-time (recorded) | 2.854 | 3.002 | 3.686 | 6.603 | 4.036 | −0.733 |

Exploratory (BH): German ETS and seasonal ARIMA beat seasonal naive at all four horizons (ARIMA − s.naive: −0.408,
−0.382, −0.259, −0.499; every interval below 0); naive loses to seasonal naive at h = 1, 3, 6. US: no ETS or ARIMA vs
seasonal-naive difference is distinguishable; naive loses at h = 3 and 6. On the US set no month was lost to regressor
lags, so `dr:history` equals `arima` at every point; on the German set it is estimated on 3 to 14 fewer months (lags
3 / 5 / 8 / 14 for h = 1 / 3 / 6 / 12) and is worse than `arima` at h = 1, 3, 6 (exploratory, BH), partly because of
the fallbacks below.

### 2.2 Pre-specified secondary test: dynamic regression + real-time vs history (Holm over 4 horizons, per dataset)

d = MASE-loss(real-time) − loss(history); positive = real-time worse.

| Dataset | h | mean d | 95% interval | DM p | Holm p | Verdict |
|---|---|---|---|---|---|---|
| German | 1 | +0.069 | +0.030 … +0.107 | 0.0010 | 0.0030 | **history better** |
| German | 3 | +0.084 | +0.054 … +0.113 | <0.0001 | <0.0001 | **history better** |
| German | 6 | +0.020 | −0.025 … +0.062 | 0.4237 | 0.6948 | not distinguishable |
| German | 12 | +0.058 | −0.045 … +0.128 | 0.3474 | 0.6948 | not distinguishable |
| US | 1 | +0.160 | +0.021 … +0.325 | 0.0577 | 0.1730 | not distinguishable |
| US | 3 | +0.115 | +0.037 … +0.198 | 0.0074 | 0.0298 | **history better** |
| US | 6 | +0.100 | −0.002 … +0.228 | 0.0718 | 0.1730 | not distinguishable |
| US | 12 | +0.172 | −0.062 … +0.375 | 0.1072 | 0.1730 | not distinguishable |

Real-time indicators never improved the dynamic regression. The oracle (final values, no delay) did not help either:
German oracle vs history "history better" at h = 1, 3, 12 (BH); US not distinguishable; oracle vs real-time not
distinguishable anywhere. Dynamic regression + real-time beat LightGBM + real-time on the German set at h = 3 and 6
(BH); history versions of the two are not distinguishable.

**Fallbacks (counted, seasonal-naive forecast in the cell).** Order search failed 0 times on both sets. Fixed-order fits
rejected by the admissibility rule (deviation 2) / any fit failure, out of 5,568 German and 1,820 US cells per variant:
German `dr:history` 801 / 838, `dr:realtime` 1,108 / 1,167, `dr:oracle` 1,030 / 1,079; US `dr:history` 0 / 0,
`dr:realtime` 176 / 180, `dr:oracle` 181 / 182. Most German rejections are near-unit seasonal AR roots (e.g. 1.0056)
in models whose full-history fit lay just above 1.01. Because real-time fails more often, a **post-hoc descriptive
check** (not part of the protocol; computed from the run folders' `forecasts.parquet` and `skipped.json`) restricted the
comparison to cells where no dr variant fell back (German 3,933 of 5,568 points, US 1,542 of 1,820): real-time is still
not better at any horizon (German mean d +0.034, +0.051, 0.000, +0.036; US +0.098, +0.063, +0.068, +0.151 for
h = 1, 3, 6, 12). The fallbacks do not create the negative result.

### 2.3 Selection stability of LightGBM + real-time (development period; refit with gain logging)

The gain-logging refit reproduced the recorded forecasts exactly (German 61,248 points, US 20,020 points, max absolute
difference 0.0; chosen parameter sets identical), so the gains belong to the recorded models. Top-5 among the 16
indicator features by total gain per origin × horizon:

| | German real | German placebos (mean of 10; range) | US real | US placebos (mean; range) |
|---|---|---|---|---|
| mean pairwise Jaccard of top-5 sets across origins | 0.596 | 0.541 – 0.717 (mean 0.621) | 0.428 | 0.386 – 0.468 (mean 0.424) |
| indicator share of total gain | 0.184 | 0.163 – 0.180 | 0.082 | 0.070 – 0.084 |

Most frequent top-5 features, German real: orders-industry d12 0.905, orders-foreign d12 0.819, production d1 0.509,
orders-foreign d3 0.487 (placebo means 0.603, 0.684, 0.177, 0.294); US real: INDPRO d12 0.614, UNRATE d12 0.593,
CPIAUCNS d1 0.529, CPIAUCNS d12 0.486 (placebo means 0.599, 0.600, 0.232, 0.562). The age features never enter the top 5.
The real indicators are selected about as consistently as random walks with the same publication pattern; the model
uses the 12-month changes of whatever it is given. Inner-validation parameter sets (origin × horizon cells), German
real-time: deeper 92, shallow 61, product 47, fast 32 (placebos: deeper 728, shallow 683, product 504, fast 405); US
real-time: shallow 46, fast 36, product 31, deeper 27 (placebos: fast 507, shallow 436, product 298, deeper 159).

### 2.4 The superseded first German run

`rq1_t1_monthly_de-09349b40dbd3` (commit `70a65fe`) verified, but 14 `dr:history`, 34 `dr:realtime` and 15 `dr:oracle`
points had scaled errors above 10 (forecasts of 10^5–10^6 for indices near 90; diverged estimates with coefficients at
their bounds), giving mean MASE 390 / 3,856 / 1,564 and a secondary test that was "not distinguishable" only because of
these blow-ups. Deviation 2 (PROTOCOL_T1.md) was written and committed (`0ce00f5`) before the re-run; the baselines,
LightGBM, ARX and selection-stability outputs of the first run are identical to the re-run. The US run used only the
corrected code (an earlier US start on `70a65fe` was stopped before it wrote any output file; it had only created the same hashed run directory, which the corrected run then filled; every file there is dated after the corrected run started).

## 3. Exploratory M5 tables (development period)

### 3.1 Event days vs other days (MSSE; relative to H)

20,984 points on event days, 202,820 on other days (all 1,000 series).

| Variant | event days | vs H | other days | vs H |
|---|---|---|---|---|
| seasonal naive (7) | 1.225 | +78.0 % | 1.212 | +70.6 % |
| ETS | 0.725 | +5.3 % | 0.699 | −1.7 % |
| H | 0.688 | 0 | 0.711 | 0 |
| H+E | 0.684 | −0.6 % | 0.709 | −0.2 % |
| H+S | 0.686 | −0.3 % | 0.709 | −0.2 % |
| H+E+S | 0.683 | −0.7 % | 0.707 | −0.5 % |
| H+E+S+P_last | 0.683 | −0.8 % | 0.707 | −0.5 % |
| H+E+S+P_real (oracle) | 0.683 | −0.8 % | 0.707 | −0.5 % |
| H+E+S~shift14 | 0.689 | +0.1 % | 0.710 | −0.1 % |

### 3.2 SNAP days vs other days by category (MSSE; relative to H)

| Category | SNAP | points | H | H+S | H+E+S | H+E+S vs H |
|---|---|---|---|---|---|---|
| FOODS (460 series) | yes | 32,975 | 1.008 | 0.994 | 0.991 | −1.7 % |
| FOODS | no | 69,869 | 0.687 | 0.689 | 0.685 | −0.3 % |
| HOBBIES (180) | yes | 12,924 | 0.870 | 0.869 | 0.868 | −0.2 % |
| HOBBIES | no | 27,396 | 0.779 | 0.781 | 0.779 | −0.1 % |
| HOUSEHOLD (360) | yes | 25,848 | 0.561 | 0.560 | 0.559 | −0.3 % |
| HOUSEHOLD | no | 54,792 | 0.552 | 0.552 | 0.551 | −0.1 % |

### 3.3 Price change in the forecast window (MSSE; relative to H)

203 item-stores (7,000 points) had at least one weekly price change in at least one window; 216,804 points had none.

| Variant | price change | vs H | no change | vs H |
|---|---|---|---|---|
| H | 0.661 | 0 | 0.710 | 0 |
| H+E+S | 0.661 | −0.0 % | 0.706 | −0.6 % |
| H+E+S+P_last | 0.661 | −0.0 % | 0.706 | −0.6 % |
| H+E+S+P_real (planned-price scenario / oracle) | 0.660 | −0.2 % | 0.706 | −0.6 % |

P_real vs P_last (exploratory, BH): differences of at most 0.0001 in MSSE, not distinguishable in any band. The price
feature took 0.07 % of the total gain.

## 4. Controls (development period)

- **14-day shift** (events and SNAP moved 14 days later): RMSSE 0.7733 vs H 0.7734 (−0.01 %); shift vs H not
  distinguishable in any band; H+E+S vs shift: d = −0.0026 / −0.0027 / −0.0039 (intervals exclude 0, BH not rejected).
  The small H+E+S gain disappears when the same information is put on the wrong dates.
- **Random-date events** (10 draws, SNAP real): H+E+S had a lower MSSE than **all 10 draws in every band** (empirical
  p = 1/11 = 0.091 per band); median draw MSSE 0.7175 / 0.6730 / 0.7205 vs H+E+S 0.7163 / 0.6705 / 0.7158; no single
  H+E+S vs draw comparison is distinguishable (BH). 9 of 10 draws are below H at days 1–7 and 8–14 (5 of 10 at 15–28)
  because they contain the real SNAP flag.
- **Selection stability (E / S / P features, top 5 of the external features per origin).** H+E+S: ev_any, ev_name1,
  ev_type_National, snap in the top 5 at all 8 origins; mean Jaccard 0.762; external features 0.42 % of total gain.
  Random-date draws: ev_any 0.95, ev_name1 1.00, ev_type_National 0.56 (mean of 10), Jaccard 0.663 – 1.000, external
  gain share 0.13 % – 0.25 %. The shift control: 0.01 %. Lags and the 7- and 28-day rolling means take 98 % of the gain.

## 5. The author's expectation (PROTOCOL_T1.md §0) against the results

| Expectation | Result | Right / wrong |
|---|---|---|
| (a) seasonal ARIMA and ETS close to seasonal naive on the monthly sets | German: far better (skill 0.298 / 0.271, all horizons significant); US: close (−0.003 / 0.079, not distinguishable) | wrong for German, right for US |
| (a) dynamic regression + real-time will not beat history-only | never better; worse at German h = 1, 3 and US h = 3 (Holm) | right (stronger than stated: it is worse) |
| (a) same answer as LightGBM and ridge | yes; all three model families lose with real-time indicators | right |
| (b) events + SNAP lower M5 error by about 1–3 % overall | −0.14 % RMSSE, −0.4 to −0.7 % MSSE; confirmatory not distinguishable after Holm | direction right, size wrong (about ten times smaller), not confirmed |
| (b) more on event days | −0.7 % on event days vs −0.5 % on other days (MSSE) | direction right, difference negligible |
| (b) more in FOODS | FOODS SNAP days −1.7 %, the largest cell | right |
| (b) realized future price helps items whose price changes | P_real −0.2 % on those items, indistinguishable from P_last | wrong (no measurable gain) |
| (b) last known price little | −0.0 % on changing items, total −0.13 % equal to H+E+S | right |

For the thesis sentence: on these development data, late-published indicators do not help any model family (supported);
calendar information known in advance helps only marginally and not confirmably at item-store level, and planned
prices not at all (the "it helps" half is not supported at the pre-registered standard).

## 6. Limits

- M5 subset: 100 of 3,049 items (1,000 item-stores); one retailer; sales censored by stock-outs; 8 origins give the
  DM test little power. The prices' planning date is unknown, so P_real is a scenario, not a known-in-advance result.
- Event features are encoded once (section "Method"); lead/lag days around events were not used and were not tried.
- The harness ETS for daily data is non-seasonal (product choice) and still beat LightGBM H in RMSSE; a seasonal ETS
  was not run.
- Monthly origins overlap (3 months apart, horizons up to 12; handled by HAC lags). German dynamic regression has many
  admissibility fallbacks (15–21 % of cells), which make its absolute errors partly seasonal-naive errors; the post-hoc
  check in §2.2 shows the sign of the comparison does not depend on them. Deviation 2 was made after seeing the first
  German run.
- The German reserved months were seen in October 2026 product work (PROTOCOL.md §7); not relevant to these
  development runs, which read no reserved month.

## 7. Figures (development period; `figures/t1/`, PNG + CSV)

Made by `forecast_worker/experiments/t1_figures.py` (CSV step in the worker venv from the verified run folders; PNG step
with Pillow from the CSVs only; matplotlib is not installed and nothing was installed).
1. `fig1_de_mase_by_method_horizon` — German MASE by method and horizon.
2. `fig2_us_mase_by_method_horizon` — US MASE by method and horizon.
3. `fig3_m5_rmsse_by_variant_band` — M5 RMSSE by variant and band.
4. `fig4_m5_event_vs_other_days` — M5 MSSE on event days vs other days.
5. `fig5_{de,us,m5}_selection_top5_share` (+ one CSV) — top-5 shares, real vs placebo / random-date control.

## Method (fixed before running)

### Part A: monthly track (kind `rq1_t1_monthly`, configs `rq1_t1_monthly_de.json`, `rq1_t1_monthly_us.json`)

- Datasets, origins (German 58, US 35, every 3 months), horizons 1/3/6/12, gap (1 / 2), seed, indicator sets and
  rq1 parameters: copied unchanged from `rq1_indicators_de.json` / `rq1_indicators_us.json`.
- Timing: every forecast is issued at the rq1 cutoff C(O) = O + gap + 1 months from the target history as known at
  C(O) (US: ALFRED target vintages; German: the dataset's availability rule), months up to O; horizon h targets
  O + gap + h.
- Baselines: StatsForecast `Naive`, `AutoETS`, `AutoARIMA`, with the harness wrapper's season rule (season 12 when a
  series has at least 24 months at the origin, else 1). StatsForecast 2.1.1 is used for all ARIMA work (it supports
  exogenous regressors and a fixed order reliably in this venv; statsmodels SARIMAX is not used).
- Dynamic regression = regression with ARIMA errors (StatsForecast `ARIMA` with `X`), per series, origin and horizon.
  Order (p, d, q)(P, D, Q)_m and constant / drift come from the history-only AutoARIMA search at that origin and are
  reused by all three variants. Regressors: the 4 indicators of the existing config, each as **log level**,
  **standardised on the training rows of that fit only**.
  - `dr:realtime`: indicator vintage as known at C(O) (`rq1_data.as_of`, months up to O + gap, as rq1). Indicator i is
    entered at lag k_i = L − p*_i, where L is the target month and p*_i the latest month of i published by C(O); the
    target month therefore uses the latest published value and no value published after C(O) enters.
  - `dr:oracle`: final vintage, no delay: p* = O + gap for every indicator (rq1's oracle month), lag k = h.
  - `dr:history`: the reused order without regressors, estimated on the same months as the two regression variants
    (deviation 2026-11-15). The full-history AutoARIMA is reported as `arima`.
  - Fallback: order search fails → seasonal-naive forecast for `arima` and every `dr:*` cell of that series and
    origin; a single regression fit fails → seasonal naive for that cell. Both counts are reported.
- Reused, not recomputed: seasonal naive, every `lgbm:*` and `arx:*` forecast, and the MASE scale s_m, read from the
  recorded runs `rq1_indicators_de-12b76bc3a4e0` and `rq1_indicators_us-290aca325f13` (verified first; their files are
  hashed inputs of the T1 runs). Metric: MASE with the seasonal (m = 12) scale of the history known at C(O),
  like-for-like population.
- Selection stability: the recorded run stores no feature gains, so the LightGBM real-time variant and its 10 placebo
  draws are refitted inside the T1 run with total-gain logging (the rq1 task tuples rebuilt by the same code). The run
  **refuses** to use any gain unless every refitted forecast equals the recorded one value for value. Per origin ×
  horizon the 16 indicator features (4 indicators × d1, d3, d12, age) are ranked by total gain of the final model:
  top-5 share per feature, mean pairwise Jaccard of the top-5 sets across origins (per horizon, then averaged), the
  same for each placebo draw, and the inner-validation parameter-set frequencies.
- Pre-specified test (secondary family): `dr:realtime` vs `dr:history`, paired scaled absolute error, pooled DM-HLN
  and moving-block bootstrap (`significance.py`), Holm over the 4 horizons per dataset; "better" only with Holm
  rejection AND a 95% interval excluding 0. Exploratory (BH): oracle vs history and vs real-time, baselines vs
  seasonal naive, `arima` vs `dr:history`, dynamic regression vs LightGBM.

### Part B: M5, predictors known in advance (kind `rq1_t1_m5`, config `rq1_t1_m5.json`)

- Data: M5 laptop subset (100 items, seed 20261112, all 10 stores = 1,000 item-store series), daily, development
  period only. The harness removes the reserved block (from 2016-05-23) before the kind runs; the kind refuses if any
  reserved day is present, never uses the loader's unfiltered table, and cuts `calendar.csv` (this mirror: row k =
  day d_k, no `d` column) and the daily prices to days before 2016-05-23.
- Origins: harness placement, gap 0, 8 origins 28 days apart; an origin is the last observed day, so the last origin
  is 2016-04-24 and its 28-day window is 2016-04-25 … 2016-05-22, the 28 days before the reserved block. Bands:
  days 1–7, 8–14, 15–28, all. Origins 28 days apart with windows of ≤ 28 days do not overlap (0 autocovariances).
- Model: pooled LightGBM via MLForecast (recursive), the harness's M5 `lgbm_tuned` inner validation: the grid of
  `rq3_inventory_m5.json` (lag sets {1,2,3,7,14} and {1,7,14,21,28} × target none / log1p × parameter sets product /
  shallow = 8 settings), 3 inner windows 7 days apart, h = 28, inner score = mean |y − ŷ| / s_7 inside the training
  window; the setting is chosen per origin × variant from the same grid. Training rows: the last 730 days up to the
  origin (`train_days` of `rq3_inventory_m5`), series with at least 109 days there (60 + 3 × 7 + 28, the
  inner-validation need); the same rows for every variant.
- **Feature encoding (decided once, not changed after results):**
  - H: the grid's sales lags, rolling means of lag 1 over 7 and 28 days, day of week, day of month, month.
  - E (event of the TARGET day = the row's own date): `ev_any` (event_name_1 or _2 present), `ev_type_Cultural`,
    `ev_type_National`, `ev_type_Religious`, `ev_type_Sporting` (event_type_1 or _2 equals the type), `ev_name1`,
    `ev_name2` (integer codes of the sorted development-period event names, 0 = none).
  - S: `snap` = SNAP flag of the store's state (CA / TX / WI) on the target day.
  - P: `price_norm` = the sell price of the target day's week / the item-store's highest weekly price in the training
    window (weeks up to the origin's week). Training rows use their own week's price. Forecast rows: **P_last** = the
    price of the origin's week on every target day (known at the forecast date); **P_real** = the realized price of
    the target day's week, labelled **"planned-price scenario / oracle"**. One fitted model, two forecast inputs.
- Controls: `H+E+S~shift14` (E and S columns of day d = the real values of day d − 14, i.e. moved 14 days later);
  `H+Erand0..9+S`: each calendar year's real event days placed at the same number of uniformly random dates of that
  year (seeds 20261115 … 20261124), names and types kept in date order, SNAP real.
- References: seasonal naive (7) and the harness's `ets` (daily = non-seasonal AutoETS), full history to the origin.
- **Scaled error (PROTOCOL.md §5, M5 RMSSE):** squared scale s2 = mean squared first difference of the item-store's
  whole history up to the origin; point loss sse = (y − ŷ)² / s2; **RMSSE** = per series √(mean sse over its points),
  then the mean over series; MSSE = mean sse. The paired test uses the scaled squared error (PROTOCOL.md §6 for
  RMSSE-type claims): per (origin, series, band) the mean sse over the band's days. MASE (s_7) is shown for reading.
- **Confirmatory claim (the only one in T1):** `lgbm:H+E+S` vs `lgbm:H`, bands 1–7 / 8–14 / 15–28, Holm over the 3;
  verdict needs Holm rejection AND a block-bootstrap 95% interval excluding 0.
- Exploratory (BH): H+E and H+S vs H, P_last and P_real vs H+E+S, P_real vs P_last, H+E+S vs the shift and each random
  draw, the shift vs H, LightGBM vs the references. Pre-specified splits (descriptive): event days vs other days;
  SNAP days vs other days for FOODS / HOUSEHOLD / HOBBIES; items with at least one price change in the window vs none.
  Selection stability: top-5 share and Jaccard across origins of the E / S / P features by total gain.
- Runs refuse the network (socket connect patched in the run process).
