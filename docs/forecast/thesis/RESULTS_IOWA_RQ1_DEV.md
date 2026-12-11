# Iowa RQ1 development results (package C2): external factors under publication delay

Status: 2026-11-15. The method section (§1) was written and committed in `dca2256` (14:01 CET) **before** the full
runs; §2–§7 are filled from the run files afterwards. Development months only (2012-01 … 2025-10); **no `--final`
run**. Every number is copied from `THESIS_DATA_DIR/runs/<run>/` (`metrics.csv`, `comparisons.csv`, `results.json`,
`manifest.json`). **Every table below is development months.**

**Question (RQ1 on Iowa).** Do external factors improve a 12-month monthly forecast of Iowa liquor sales once
publication delay is respected?

## 1. Method (fixed before the full runs)

**What was fixed and when.** Protocol `PROTOCOL_IOWA.md` sections 1–8 and the factor list C1.6 were committed in
`cd62c47` (C1); decisions E1–E3 in `1015309` (2026-11-15 13:44 CET), both before any Iowa monthly model existed. This
code (`forecast_worker/experiments/rq1_iowa.py`, kind `rq1_iowa`), its configs and this method section are committed
before the full runs: `dca2256` (2026-11-15 14:01 CET); the revenue run started from that clean commit at 14:02. Before that commit, two one-origin timing runs (last origin 2024-09, revenue)
were made into a scratch directory to measure run time; the first showed a numerical overflow in the weather placebo
(see "choices" below, item 3) and was discarded; neither run's accuracy figures were used to change any setting.

**Data and levels** (dataset `iowa_monthly`, targets revenue = primary, bottles = secondary):
total (1); category group (9); category = the 44 eligible categories of the current coding, each from its first
positive month, plus one remainder series per group (9) that sums the group's ineligible categories (E1); county =
the exact county totals of `monthly_county.parquet` (99 counties + UNKNOWN, E2, sha256 checked). One pooled model
per level. Remainder series are forecast but are not in the confirmatory figure.

**Timing (rq1's convention).** Outer origin O = last known month; forecast issued at C(O) = O + gap + 1 months;
gap = 1 (a month is published 10 days after it ends; the harness's `check_gap` measures it); horizon h targets
O + 1 + h. 36 monthly origins 2021-10 … 2024-09 (the last one's h = 12 target is 2025-10, the last development
month), horizons 1, 3, 6, 12. A factor row is usable at pseudo-origin t only if `available_at <= C(t)`; vintage
factors use the value as known at C(t) (`rq1_data.as_of`).

**Model (rq1, unchanged).** Direct, pooled, one model per level and horizon; target log(y_L / y_t); history features
= log ratios at lags 1–12, the two seasonal analogues, the target calendar month; LightGBM with the 4 parameter sets
of `rq2_inner_validation`, chosen per origin × horizon × variant × level on the last 12 label months inside the
training rows; ridge ARX reference (alpha 1). References: seasonal naive, AutoETS (product wrapper, harness timing).
Training rows from pseudo-origin 2012-01 (a row needs lags 1–24, so 2014-01 at the earliest; categories that start
2016-08 enter from 2018-08).

**Variants** (every variant of a row set trains on the same rows):
- main row set: H (history only); H+F1; H+F1+F2 … H+F1+F6;
- F7 row set (rows where the GDELT features exist; GDELT starts 2017-01): H@F7, H+F1@F7 (the baselines recomputed
  on those rows), H+F1+F7, H+F1+all. **"all" contains F7, so it can only exist on the F7 rows**; it is compared with
  H+F1@F7.

**Features of the factor groups.** F1 (E3): the 10 calendar columns of the target month and of the origin month
(both known in advance). F2–F5: rq1's indicator features (1-, 3-, 12-month log change at the latest month published
by C(t), and its age). F7: rq1's text features (log volume share minus its 12-month mean; tone; 1-month tone change).

**Controls.** F2–F7: 10 random-walk placebo sets each (same series count, same publication dates; seeds in the
configs, `params.placebo_seeds`) and a copy shifted by 12 months; F1: a copy with the 7 holiday columns shifted by
6 months (weekdays, month of year and lockdown unchanged). Placebo rank = number of the 10 placebos whose pooled MASE
is higher than the real group's.

**Choices rq1 does not define, fixed once here before the full runs and kept.**
1. *F6 weather features.* Temperatures go below 0 °F and precipitation can be 0, so log changes are undefined:
   weather uses the same construction with arithmetic changes, x(p*) − x(p* − k), k = 1, 3, 12, plus the age
   (`diff_features`).
2. *Placebos of series with values ≤ 0 (GDELT tone) and of weather* are Gaussian random walks in levels with the step
   s.d. of the real final monthly differences (`level_walk`), same publication dates; all others use
   `rq1.placebo_vintages` unchanged (random walk in logs).
3. (Found in the first timing run, fixed before the full runs:) an earlier implementation of items 1–2 went through
   exp(value) and overflowed for weather random walks that span 1895–2025; it was replaced by the explicit functions.
4. *Shifted control.* The group's vintages are moved 12 months later (period and `available_at` + 12 months): the
   model sees year-old information with the same publication pattern, never a future value. On the F7 row set the
   shifted F7 copy exists only from 2018-01, so the F7 rows start where it and the real F7 features both exist.
5. *F1 for the origin month too* (the protocol allows it): the target is a ratio to y_t, so the calendar of t is used
   alongside that of the target month.
6. *Scores per row set.* Like-for-like within each row set (all its methods plus seasonal naive and AutoETS on the
   same points); the confirmatory test uses the main row set only.

**Confirmatory claim (the only one).** LightGBM H+F1 has a lower pooled MASE than LightGBM H at the 44 eligible
categories, revenue, horizons 1, 3, 6, 12: paired DM-HLN on the per-origin mean loss difference, moving-block bootstrap
95 % interval, Holm over the 4 horizons; "H+F1 better" only if Holm-adjusted p ≤ 0.05 and the interval lies below 0.
Everything else is exploratory (BH over the run's exploratory family) and labelled so.

**Metrics.** Per point MASE = |y − ŷ| / s_m with s_m the mean absolute 12-month difference of the history known at
C(O); RMSSE per series sqrt(mean (y − ŷ)² / s2), s2 = mean squared first difference, then the mean over series;
scaled bias mean (ŷ − y) / s_m; WAPE Σ|y − ŷ| / Σ|y|; skill = 1 − MASE / MASE(seasonal naive) on the same points.

## 2. Confirmatory result (revenue, 44 eligible categories) — development months

Run `rq1_iowa_revenue-8db052b4b841` (code `dca2256`, clean): 36 origins 2021-10 … 2024-09, gap 1 (measured lag 9 days,
`check_gap`), 6,336 points per method at category level (44 series × 36 origins × 4 horizons, 1,584 per horizon).
d = loss(H+F1) − loss(H), scaled absolute error; negative favours H+F1; Holm over the 4 horizons.

| h | MASE H+F1 | MASE H | mean diff | 95 % block-bootstrap CI | DM-HLN p | Holm p | verdict |
|---:|---:|---:|---:|---|---:|---:|---|
| 1 | 0.945 | 0.997 | −0.0525 | [−0.0892, −0.0197] | 0.00559 | 0.0168 | **H+F1 better** |
| 3 | 1.061 | 1.093 | −0.0319 | [−0.0584, −0.0038] | 0.0382 | 0.0763 | not distinguishable |
| 6 | 1.046 | 1.091 | −0.0443 | [−0.0753, −0.0068] | 0.0693 | 0.0763 | not distinguishable |
| 12 | 1.320 | 1.431 | −0.1110 | [−0.1592, −0.0942] | 0.000443 | 0.00177 | **H+F1 better** |

**Reading.** The claim holds at horizons 1 and 12 and is not established at 3 and 6 (there the interval excludes 0 but
the Holm-adjusted p is 0.076 > 0.05, so by the fixed rule the verdict is "not distinguishable"). The difference is in
the same direction at every horizon. With 36 overlapping monthly origins (1 state, 2021-10 … 2024-09 origins) this is
development evidence, not a thesis result.

## 3. Pooled accuracy by variant — exploratory, development months (revenue)

Cells: MASE / RMSSE / scaled bias (+ = over-forecast) / WAPE / skill vs seasonal naive, identical points per row set.

**Category level, 44 eligible categories, main row set** (6,336 points per method):

| method | h1 | h3 | h6 | h12 | all |
|---|---|---|---|---|---|
| LightGBM H | 0.997 / 0.807 / +0.187 / 0.117 / +0.145 | 1.093 / 0.888 / +0.227 / 0.125 / +0.056 | 1.091 / 0.914 / +0.225 / 0.121 / +0.035 | 1.431 / 1.177 / +0.644 / 0.159 / +0.013 | 1.153 / 0.962 / +0.321 / 0.130 / +0.060 |
| LightGBM H+F1 | 0.945 / 0.782 / +0.086 / 0.111 / +0.190 | 1.061 / 0.872 / +0.131 / 0.121 / +0.084 | 1.046 / 0.890 / +0.091 / 0.117 / +0.074 | 1.320 / 1.104 / +0.400 / 0.148 / +0.089 | 1.093 / 0.924 / +0.177 / 0.124 / +0.109 |
| LightGBM H+F1+F2 prices | 0.962 / 0.793 / +0.060 / 0.113 / +0.176 | 1.079 / 0.889 / +0.109 / 0.124 / +0.068 | 1.093 / 0.920 / +0.080 / 0.123 / +0.032 | 1.348 / 1.131 / +0.510 / 0.153 / +0.070 | 1.120 / 0.948 / +0.190 / 0.128 / +0.086 |
| LightGBM H+F1+F3 household | 0.975 / 0.808 / +0.082 / 0.114 / +0.164 | 1.070 / 0.878 / +0.187 / 0.122 / +0.076 | 1.072 / 0.910 / +0.073 / 0.121 / +0.051 | 1.328 / 1.115 / +0.452 / 0.150 / +0.084 | 1.111 / 0.940 / +0.199 / 0.127 / +0.093 |
| LightGBM H+F1+F4 retail | 0.965 / 0.801 / +0.080 / 0.114 / +0.173 | 1.089 / 0.891 / +0.173 / 0.126 / +0.060 | 1.054 / 0.899 / −0.005 / 0.119 / +0.067 | 1.282 / 1.074 / +0.323 / 0.143 / +0.116 | 1.097 / 0.926 / +0.143 / 0.125 / +0.105 |
| LightGBM H+F1+F5 Iowa economy | 0.966 / 0.798 / +0.025 / 0.114 / +0.172 | 1.070 / 0.885 / +0.104 / 0.122 / +0.076 | 1.083 / 0.918 / +0.057 / 0.120 / +0.041 | 1.333 / 1.122 / +0.238 / 0.151 / +0.080 | 1.113 / 0.943 / +0.106 / 0.127 / +0.092 |
| LightGBM H+F1+F6 weather | 0.952 / 0.780 / +0.116 / 0.111 / +0.184 | 1.049 / 0.861 / +0.149 / 0.119 / +0.094 | 1.040 / 0.885 / +0.083 / 0.115 / +0.079 | 1.329 / 1.124 / +0.389 / 0.151 / +0.083 | 1.093 / 0.927 / +0.184 / 0.124 / +0.109 |
| LightGBM H+F1, holidays shifted 6 m (control) | 0.958 / 0.793 / +0.105 / 0.111 / +0.179 | 1.058 / 0.871 / +0.134 / 0.120 / +0.087 | 1.045 / 0.889 / +0.088 / 0.117 / +0.075 | 1.330 / 1.113 / +0.386 / 0.151 / +0.082 | 1.098 / 0.929 / +0.178 / 0.125 / +0.105 |
| ridge H | 1.027 / 0.828 / +0.071 / 0.123 / +0.120 | 1.091 / 0.896 / +0.124 / 0.128 / +0.057 | 1.099 / 0.910 / +0.183 / 0.125 / +0.027 | 1.384 / 1.131 / +0.464 / 0.160 / +0.045 | 1.150 / 0.952 / +0.211 / 0.134 / +0.062 |
| ridge H+F1 | 0.991 / 0.810 / +0.014 / 0.118 / +0.150 | 1.063 / 0.875 / +0.055 / 0.123 / +0.082 | 1.074 / 0.893 / +0.087 / 0.122 / +0.049 | 1.295 / 1.071 / +0.243 / 0.150 / +0.106 | 1.106 / 0.922 / +0.100 / 0.128 / +0.098 |
| seasonal naive | 1.167 / 1.008 / −0.093 / 0.127 / 0 | 1.158 / 1.006 / −0.088 / 0.124 / 0 | 1.130 / 0.990 / −0.094 / 0.118 / 0 | 1.449 / 1.276 / −0.130 / 0.154 / 0 | 1.226 / 1.081 / −0.101 / 0.131 / 0 |
| AutoETS | 1.017 / 0.865 / +0.212 / 0.118 / +0.128 | 1.075 / 0.913 / +0.236 / 0.123 / +0.071 | 1.114 / 0.945 / +0.242 / 0.124 / +0.014 | 1.327 / 1.126 / +0.425 / 0.143 / +0.084 | 1.133 / 0.972 / +0.279 / 0.127 / +0.076 |

**Category level, F7 row set** (pseudo-origins 2019-01 … 2024-09, 69; same 6,336 test points; the H and H+F1
baselines are recomputed on these rows):

| method | h1 | h3 | h6 | h12 | all |
|---|---|---|---|---|---|
| LightGBM H (F7 rows) | 1.044 / 0.836 / +0.248 / 0.125 / +0.105 | 1.165 / 0.928 / +0.376 / 0.134 / −0.006 | 1.175 / 0.964 / +0.335 / 0.134 / −0.040 | 1.719 / 1.415 / +1.127 / 0.198 / −0.186 | 1.276 / 1.068 / +0.521 / 0.148 / −0.041 |
| LightGBM H+F1 (F7 rows) | 1.000 / 0.812 / +0.124 / 0.121 / +0.143 | 1.113 / 0.901 / +0.197 / 0.131 / +0.038 | 1.089 / 0.918 / +0.101 / 0.124 / +0.036 | 1.486 / 1.266 / +0.748 / 0.173 / −0.025 | 1.172 / 0.997 / +0.293 / 0.137 / +0.044 |
| LightGBM H+F1+F7 news | 1.004 / 0.826 / +0.123 / 0.122 / +0.140 | 1.133 / 0.928 / +0.228 / 0.135 / +0.022 | 1.098 / 0.927 / +0.175 / 0.123 / +0.028 | 1.577 / 1.368 / +0.880 / 0.182 / −0.088 | 1.203 / 1.043 / +0.351 / 0.140 / +0.019 |
| LightGBM H+F1+all | 1.041 / 0.859 / +0.049 / 0.126 / +0.108 | 1.154 / 0.937 / +0.228 / 0.136 / +0.004 | 1.168 / 0.981 / +0.037 / 0.132 / −0.034 | 1.709 / 1.502 / +0.994 / 0.197 / −0.179 | 1.268 / 1.110 / +0.327 / 0.148 / −0.034 |

**Other levels, MASE only** (main row set; F7 rows marked; full cells in `metrics.csv`). Points per method: total 144
(1 series), group 1,296 (9), county 14,208 (99 of 100: the UNKNOWN county is zero in 150 of 166 development months and in all of the last 36, so
the log-ratio model has no row for it). Of the 9 category remainder series only `REMAINDER other` is scored (in its own
scope `category_remainder`, not in any table here); the other 8 are zero at the origins.

| level | method | h1 | h3 | h6 | h12 | all |
|---|---|---:|---:|---:|---:|---:|
| total | LightGBM H | 1.098 | 1.064 | 1.348 | 2.258 | 1.442 |
| total | LightGBM H+F1 | 0.999 | 1.060 | 1.437 | 1.905 | 1.350 |
| total | LightGBM H+F1+F2 | 0.950 | 1.054 | 1.368 | 1.686 | 1.264 |
| total | LightGBM H+F1+F6 | 1.028 | 0.975 | 1.333 | 1.896 | 1.308 |
| total | LightGBM H+F1+F7 (F7 rows) | 1.644 | 1.652 | 1.881 | 2.188 | 1.841 |
| total | LightGBM H+F1+all (F7 rows) | 1.634 | 1.708 | 1.900 | 2.400 | 1.911 |
| total | ridge H+F1 | 0.839 | 0.918 | 1.033 | 1.445 | 1.059 |
| total | seasonal naive | 1.039 | 1.034 | 1.016 | 1.332 | 1.105 |
| total | AutoETS | 1.040 | 1.126 | 1.175 | 1.686 | 1.257 |
| group | LightGBM H | 1.264 | 1.334 | 1.332 | 1.725 | 1.414 |
| group | LightGBM H+F1 | 1.193 | 1.259 | 1.242 | 1.602 | 1.324 |
| group | best of H+F1+F2…F6 (F6) | 1.178 | 1.260 | 1.247 | 1.631 | 1.329 |
| group | seasonal naive | 1.266 | 1.245 | 1.186 | 1.539 | 1.309 |
| group | AutoETS | 1.243 | 1.283 | 1.299 | 1.550 | 1.344 |
| county | LightGBM H | 0.992 | 1.016 | 1.043 | 1.206 | 1.064 |
| county | LightGBM H+F1 | 0.979 | 0.996 | 1.019 | 1.147 | 1.035 |
| county | best of H+F1+F2…F6 (F6) | 0.988 | 0.990 | 1.025 | 1.150 | 1.038 |
| county | seasonal naive | 1.246 | 1.263 | 1.268 | 1.479 | 1.314 |
| county | AutoETS | 1.114 | 1.135 | 1.165 | 1.305 | 1.180 |

Reading. At category and county level every LightGBM variant beats seasonal naive (overall skill +0.060 to +0.109 at
category level, +0.196 to +0.214 at county level) and H+F1 beats AutoETS overall. At **total** level no LightGBM variant beats seasonal naive
(skill −0.14 to −0.31 overall on the main rows): with one series the pooled model has 129 training rows at most and
over-forecasts (scaled bias +0.86 to +1.08); the ridge H+F1 is the only total-level model with positive overall skill
(+0.042). On the F7 rows (pseudo-origins 2019-01 … 2024-09, so by construction 21 to 67 training rows per origin × horizon at total level) the total-level LightGBM
is much worse still (MASE 1.84 to 1.93); that is a sample-size effect, which is why the F7 comparisons use their own
recomputed baselines.

## 4. Factor groups against H+F1 — exploratory, development months (revenue)

d = loss(group) − loss(baseline); baseline H+F1 for F2–F6, H+F1@F7 for F7 and all; mean diff [95 % CI], BH-adjusted p
over the run's 268 exploratory comparisons; "n.d." = not distinguishable.

**Category level (44 eligible):**

| comparison | h1 | h3 | h6 | h12 |
|---|---|---|---|---|
| H+F1+F2 vs H+F1 | +0.017 [−0.010, +0.044] p 0.62 n.d. | +0.018 [−0.002, +0.038] p 0.45 n.d. | +0.047 [+0.014, +0.096] p 0.28 n.d. | +0.028 [−0.019, +0.069] p 0.84 n.d. |
| H+F1+F3 vs H+F1 | +0.031 [+0.003, +0.061] p 0.28 n.d. | +0.009 [−0.008, +0.032] p 0.75 n.d. | +0.026 [−0.008, +0.053] p 0.53 n.d. | +0.008 [−0.054, +0.046] p 1 n.d. |
| H+F1+F4 vs H+F1 | +0.020 [+0.003, +0.039] p 0.26 n.d. | +0.028 [+0.007, +0.041] p 0.14 n.d. | +0.007 [−0.019, +0.055] p 0.96 n.d. | −0.038 [−0.076, −0.029] p 0.36 n.d. |
| H+F1+F5 vs H+F1 | +0.022 [−0.004, +0.047] p 0.42 n.d. | +0.009 [−0.014, +0.034] p 0.84 n.d. | +0.037 [+0.012, +0.067] p 0.26 n.d. | +0.013 [−0.013, +0.040] p 0.88 n.d. |
| H+F1+F6 vs H+F1 | +0.008 [−0.011, +0.025] p 0.77 n.d. | −0.011 [−0.019, −0.003] p 0.031 **F6 better** | −0.006 [−0.022, +0.002] p 0.77 n.d. | +0.009 [−0.044, +0.063] p 0.94 n.d. |
| H+F1+F7 vs H+F1@F7 | +0.004 [−0.025, +0.035] p 0.96 n.d. | +0.019 [−0.027, +0.062] p 0.77 n.d. | +0.009 [−0.015, +0.034] p 0.88 n.d. | +0.091 [+0.002, +0.161] p 0.72 n.d. |
| H+F1+all vs H+F1@F7 | +0.041 [+0.003, +0.082] p 0.28 n.d. | +0.040 [−0.011, +0.090] p 0.48 n.d. | +0.078 [+0.016, +0.136] p 0.30 n.d. | +0.223 [+0.106, +0.292] p 0.18 n.d. |
| H+F1@F7 vs H@F7 | −0.044 [−0.082, −0.006] p 0.23 n.d. | −0.052 [−0.082, −0.016] p 2.3e−05 **F1 better** | −0.085 [−0.114, −0.032] p 0.010 **F1 better** | −0.233 [−0.265, −0.176] p 1.7e−06 **F1 better** |

**Which groups beat H+F1.** At category level only F6 (weather) at h3 (−0.011, BH p 0.031); every other group ×
horizon cell is "not distinguishable" and the point estimates are mostly positive (worse than H+F1). The h3 weather
cell is 1 of 268 exploratory tests and its placebo rank there is 9 of 10 (§5). At the other levels (`comparisons.csv`):
total — no group distinguishable from H+F1; group level — F3 and F4 are **worse** than H+F1 at h12 and h6 (BH p 0.001,
0.014), none better; county — none distinguishable. Calendar again: H+F1 better than H at group level h6, h12 (p 0.0017,
0.039) and county h6 (p 0.00074); ridge H+F1 better than ridge H at total h12 (p 0.0017) and group h3 (p 0.047).

## 5. Controls — exploratory, development months (revenue)

**F1 holiday-shifted control** (holiday columns moved 6 months, weekdays/month/lockdown kept), d = loss(shifted) −
loss(H+F1), category level: h1 +0.014 [+0.001, +0.027] p 0.28; h3 −0.003; h6 −0.002; h12 +0.010 [−0.001, +0.015] p 0.81;
all not distinguishable. Overall MASE 1.098 (shifted) vs 1.093 (real). At total, group and county level the shifted
control is also not distinguishable from H+F1 at any horizon. So the calendar gain of §2 is **not attributable to the
holiday columns on this evidence**: the shifted-holiday copy keeps nearly all of it, which points to the other F1
columns (weekday count, lockdown marker, origin-month columns) or to the extra calendar structure in general (an
interpretation, not tested separately).

**Placebo rank and shifted copy, category level (44)**: pooled MASE; "beaten" = number of the 10 random-walk placebos
with a higher MASE than the real group; "< H+F1" = placebos with a lower MASE than H+F1.

| group | h | real | H+F1 | shifted 12 m | placebos min / median / max | beaten (of 10) | placebos < H+F1 |
|---|---:|---:|---:|---:|---|---:|---:|
| F2 | all | 1.120 | 1.093 | 1.113 | 1.078 / 1.110 / 1.117 | 0 | 3 |
| F3 | all | 1.111 | 1.093 | 1.148 | 1.085 / 1.110 / 1.123 | 3 | 1 |
| F4 | all | 1.097 | 1.093 | 1.092 | 1.074 / 1.103 / 1.120 | 8 | 1 |
| F5 | all | 1.113 | 1.093 | 1.110 | 1.086 / 1.098 / 1.120 | 1 | 2 |
| F6 | all | 1.093 | 1.093 | 1.091 | 1.083 / 1.104 / 1.136 | 9 | 1 |
| F7 | all | 1.203 | 1.172 (F7 rows) | 1.239 | 1.185 / 1.220 / 1.289 | 8 | 0 |
| F2 | 1 / 12 | 0.962 / 1.348 | 0.945 / 1.320 | 0.990 / 1.346 | — | 4 / 2 | 0 / 3 |
| F4 | 1 / 12 | 0.965 / 1.282 | 0.945 / 1.320 | 0.959 / 1.293 | — | 5 / 9 | 0 / 6 |
| F6 | 1 / 12 | 0.952 / 1.329 | 0.945 / 1.320 | 0.942 / 1.329 | — | 7 / 5 | 1 / 4 |
| F7 | 1 / 12 | 1.004 / 1.577 | 1.000 / 1.486 | 1.033 / 1.673 | — | 8 / 4 | 1 / 1 |

No group passes rq1's placebo rule (a paired win over H+F1 **and** a lower MASE than every placebo) at any level in
the "all horizons" pooled figure. Per horizon the full table is in `results.json → placebo_summary` (4 levels × 6
groups × 5 horizon cells). Real vs its 12-month-shifted copy, category level: not distinguishable in all 24 group ×
horizon cells; across all four levels 3 of 96 cells are distinguishable (total level: F2 better than its shifted copy
at h12, F4 better at h12 and worse at h6).

## 6. Month-of-year profile, total level — descriptive, development months (revenue)

Mean scaled absolute error by target calendar month, all four horizons pooled (12 points per cell: 36 origins × 4
horizons spread over 12 months; main row set).

| target month | LightGBM H | LightGBM H+F1 | seasonal naive |
|---:|---:|---:|---:|
| 1 | 1.217 | 1.602 | 1.303 |
| 2 | 1.190 | 0.955 | 1.225 |
| 3 | 1.270 | 1.249 | 1.883 |
| 4 | 1.398 | 1.264 | 0.948 |
| 5 | 1.465 | 1.210 | 1.335 |
| 6 | 1.287 | 1.332 | 1.274 |
| 7 | 1.789 | 1.413 | 0.820 |
| 8 | 2.356 | 1.986 | 1.750 |
| 9 | 1.395 | 1.061 | 0.488 |
| 10 | 1.585 | 1.720 | 0.783 |
| 11 | 0.781 | 0.838 | 0.769 |
| 12 | 1.571 | 1.573 | 0.686 |

The calendar does **not** fix December at total level (1.571 vs 1.573) and is worse in January (1.602 vs 1.217) and
October; it is better in February, May, July, August and September. With 12 points per month these are descriptive
only. Per-horizon profiles: `results.json → month_profile_total`.

## 7. Bottles (secondary target) — exploratory, development months

Run `rq1_iowa_bottles-4dcffdff4d64` (code `dca2256`, clean), same design; no confirmatory family (all 272 comparisons
exploratory, BH). Category level, 44 eligible, MASE (main row set unless marked):

| method | h1 | h3 | h6 | h12 | all |
|---|---:|---:|---:|---:|---:|
| LightGBM H | 0.915 | 0.975 | 0.978 | 1.261 | 1.032 |
| LightGBM H+F1 | 0.876 | 0.944 | 0.943 | 1.192 | 0.989 |
| LightGBM H+F1+F2 | 0.885 | 1.008 | 0.980 | 1.250 | 1.031 |
| LightGBM H+F1+F3 | 0.924 | 0.974 | 0.968 | 1.219 | 1.021 |
| LightGBM H+F1+F4 | 0.894 | 0.990 | 0.951 | 1.187 | 1.005 |
| LightGBM H+F1+F5 | 0.892 | 0.968 | 0.964 | 1.183 | 1.002 |
| LightGBM H+F1+F6 | 0.882 | 0.943 | 0.930 | 1.188 | 0.985 |
| LightGBM H+F1, holidays shifted 6 m | 0.877 | 0.946 | 0.942 | 1.181 | 0.986 |
| LightGBM H+F1 (F7 rows) | 0.909 | 0.984 | 0.976 | 1.287 | 1.039 |
| LightGBM H+F1+F7 (F7 rows) | 0.932 | 1.013 | 0.988 | 1.338 | 1.068 |
| LightGBM H+F1+all (F7 rows) | 0.935 | 1.060 | 1.036 | 1.360 | 1.098 |
| seasonal naive | 1.092 | 1.082 | 1.043 | 1.387 | 1.151 |
| AutoETS | 0.938 | 0.982 | 1.018 | 1.198 | 1.034 |

H+F1 vs H at category level (exploratory here): −0.040 [−0.070, −0.011] BH p 0.12; −0.031 [−0.055, −0.009] p 0.049
**F1 better**; −0.035 [−0.052, −0.010] p 0.12; −0.069 [−0.085, −0.054] p 0.26 — same direction as revenue at every
horizon. No factor group F2–F7 is distinguishable from H+F1 at category level; placebo rank (all horizons, category):
F2 0, F3 1, F4 3, F5 3, F6 9, F7 7 of 10. The distinguishable exploratory cells elsewhere (13 of 272) are: calendar
better than history (group h6; F7 rows category h12; ridge at total h12, group h3, county h3 and h12); a factor group
**worse** than H+F1 (F3 total h12; F7 group h12; all county h12); shifted copy better than the real group (F5 total h12,
F4 county h6); real better than shifted (F7 county h6). Total level, bottles: LightGBM H+F1 overall MASE 1.252 (skill
−0.255), H 1.446 (−0.448), seasonal naive 0.998, AutoETS 1.020, ridge H+F1 0.933 (+0.065). Month profile at total level
(H / H+F1, all horizons, 12 points per month): December 1.230 / 1.169; January 1.007 / 1.153; seasonal naive is lower
than both in every month from July to December (and in May).

## 8. Runs, run time, verification

| Run dir (`THESIS_DATA_DIR/runs/`) | Code | Wall time | Peak RSS | Tasks | verify |
|---|---|---:|---:|---:|---|
| `rq1_iowa_revenue-8db052b4b841` | `dca2256`, clean | 6,786.7 s (fits 6,654.5 s) | 3,721.7 MB | 316 | passed |
| `rq1_iowa_bottles-4dcffdff4d64` | `dca2256`, clean | 6,336.1 s (fits 6,203.3 s) | 3,318.7 MB | 316 | passed |

6 worker processes, LightGBM single-threaded, Apple M4 16 GB. 158 methods (78 variants × LightGBM and ridge, plus
seasonal naive and AutoETS), 3,520,640 scored points per run (both row sets, all levels). The inner-validation grid
was not reduced. One-origin timing run (scratch, not kept): 191 s, projected 36 origins ≈ 1.6 h; actual 1.9 h. Each
manifest lists every factor file and `monthly_county.parquet` with sha256; the run refuses any socket connection
(`_NoNetwork`). No rerun for byte-identity was made in this package (rq1's LightGBM settings are deterministic, but
this was not checked here).

Chosen LightGBM parameter sets, category level (144 origin × horizon cells): H — shallow 95, product 28, fast 19,
deeper 2; H+F1 — shallow 89, product 30, fast 23, deeper 2 (revenue). On the F7 rows at total level the inner
validation needs 50 training rows before its split, so early origins fall back to the first grid entry (`deeper`,
rq1's rule).

## 9. Limits and what is NOT shown

- **Development evidence only**; the reserved block 2025-11 … 2026-10 was not read. The confirmatory result becomes a
  thesis result only through the one `--final` run (package C7).
- **One state, one product family, wholesaler sales** (the state warehouse selling to licensed stores), not retail
  sell-out.
- **Category history from 2017 only** for most of the current coding (E1): 21 of the 44 categories exist from 2012-01,
  the others from 2015-10 to 2016-09; category training rows start 2018-08 for the series that begin 2016-08.
- **Catalogue series without revision history** (alcohol CPI Midwest, gasoline, NOAA, GDELT): the delay is applied but
  revisions are not covered; GDELT is one snapshot.
- **36 overlapping origins** (monthly, so h-step errors overlap; the tests allow for it with h − 1 autocovariances and
  blocks of h origins) in one period 2021-10 … 2024-09; "not distinguishable" is not evidence of equality.
- **Pooled LightGBM only** (plus the ridge reference); one feature design per factor group, fixed in advance; no
  factor selection, no per-factor effects; a different design could find signal these runs did not.
- **The calendar gain is not explained by the holidays** (§5): the holiday-shifted copy keeps nearly all of it.
- **Total level** is a single series with at most 129 training rows; the pooled LightGBM does not beat seasonal naive
  there, so total-level comparisons between variants say little.
- **Placebo design choices** for signed series and weather (§1, choices 1–2) were made before the runs; they are not
  rq1's.
