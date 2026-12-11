# Results: second test of outside factors (PROTOCOL_IOWA_OPS.md addition D11 and note D11.1)

Addition D11 of PROTOCOL_IOWA_OPS.md (commit `16c7b87`) and its implementation note D11.1 (commit `6a06293`). Every
figure in this file is **post hoc, exploratory, second attempt**: D11 was designed after the first test (D9,
RESULTS_IOWA_FACTORS.md) had failed, and D9 is reported first and unchanged. Every number below is copied from a file
in the run folder named with it; each folder is accepted by `python -m forecast_worker.experiments verify`.

## Disclosure (D11.1)

The first start of Part B (13:36 CET, 18 November 2026) was stopped at about 14:13 CET, when free disk fell below the
limit because of system swap; no run folder, table or number existed. While testing before that start, the implementer had
looked at a few single fits and saw that the LASSO kept no indicator in them; no error figure was seen. The author then
fixed the open points in D11.1: Part B runs twice (main run F2 to F6 on the full history, which the pass rule reads;
a descriptive run F2 to F7 on the months where the news series exist); the timing reading below; the price rule, the
left-out year-1 target and the controls of Part A.

A second start of the main run (14:19 CET) was stopped by the implementer after 30 minutes, with 1 of 130 tasks done and no
output written, because the penalty grid made it too slow (an estimated 15 hours). The penalty grid was then changed
(deviation 1 below) and the main run was started again at 14:54 CET; that run is the one reported.

## Part B: monthly planning forecast, leading indicators by LASSO

### B1. Result

**The main run fails the pass rule on both conditions.** Over horizons 1 to 6 on the 36 target months, with the
state total and the 9 category groups pooled (2,160 points), L+I (with indicators) has a pooled MASE of **1.32823**
against **1.32796** for L (the same LASSO without indicators): higher, not lower. At no horizon is the Holm-adjusted p
below 0.05 (smallest Holm p 0.731, horizon 4). L+I is below only 4 of the 10 placebo sets (condition (b) needs 10 of
10). Both LASSO models are less accurate than seasonal naive (1.12359) and AutoETS (1.13397) on the same points.

Run folder `iowa_leading_main-d9d586e5567f` (manifest sha256
`b46531ff548ecef2f8b5681508a989d3248b819840f801d06debdd9b442ae2d2`, code at commit `757fa71`, worker tree clean),
verified. Tables printed by `python -m forecast_worker.experiments.iowa_leading results <run folder>`.

Expected before the run (D11): "the monthly indicator model is at best slightly better than the same model without
indicators at horizons 1 to 6". Not met: it is not better.

### B2. Method as run

- **Targets.** Monthly revenue of the state total and of the 9 category groups (brandy; cocktails and ready-to-drink;
  gin; liqueurs and cordials; other; rum; tequila and mezcal; vodka; whiskey), summed from the checked `iowa_monthly`
  bottom panel. Target of the regression: z(L) = log y(L) - log y(L - 12); forecast y(L - 12) exp(z-hat).
- **Indicators (main run, D11.1 point 1).** The 16 cached series of groups F2 to F6 of the monthly study (F2: CPI all
  items NSA, CPI alcoholic beverages US SA, CPI alcoholic beverages Midwest; F3: consumer sentiment, US unemployment
  rate, average hourly earnings, gasoline price; F4: three advance retail sales series; F5: Iowa unemployment rate,
  Iowa nonfarm employment, corn price, soybean price; F6: Iowa statewide temperature and precipitation). Year-on-year
  log change; weather as the deviation from the mean of the same calendar month in all earlier years of the vintage.
  No download; the factor checksums are in the manifest.
- **Timing (D11.1 point 2).** The 36 months 2022-11 to 2025-10 and the 12 check months 2025-11 to 2026-10 are target
  months; for horizon h the origin is L - h. A forecast from origin t is made when month t's sales are published (month
  end + 10 days); it reads indicator rows with `available_at` not later than that moment. Indicator lead k of target L
  is the indicator's period L - k, for k = h to 12; a period not yet published at the cut carries the latest published
  value. Every origin's latest `available_at` read was checked against its cut in the run (0 violations; the run
  stops otherwise) and a unit test poisons every later row.
- **Model.** One LASSO per target series and horizon (h = 1, 2, 3, 4, 5, 6, 9, 12), refitted at every origin. Inputs:
  11 month dummies of the target month, z at lags 0 to 11 before the origin, and (L+I) every indicator at leads h to 12
  (215 columns at h = 1, 39 at h = 12). Standardised on the training rows of each validation fold and of the fit.
  Penalty: 100 values on a log grid from the largest useful penalty down to 0.01 of it; 5-fold forward-chaining
  validation (scikit-learn `TimeSeriesSplit`); one-standard-error rule (the largest penalty whose mean validation error
  is within one standard error of the minimum); coordinate descent, at most 10,000 iterations per penalty.
- **Rows.** L, L+I and the ten placebo sets of a series and horizon train on the same rows: the months where every
  input of every variant is defined. In the main run the first training origin is 2013-12; training sets have 84 to
  141 months in the main period and 120 to 153 in the check period.
- **Comparisons.** AutoETS (statsforecast, season length 12, fitted on the whole revenue history up to the origin) and
  seasonal naive (y(L - 12)) on the same origins. MASE scale per series and origin: mean |y(q) - y(q - 12)| over the
  months q up to the origin.
- **Controls.** Ten placebo sets (seeds 1 to 10): every indicator replaced by a random walk with the step size and
  the first-release dates of the real series (`rq1_iowa.placebo`), through the same pipeline.
- **Test.** L+I minus L per horizon on the 36 main target months, DM-HLN with h - 1 overlap lags, block bootstrap of
  the origins (block h), Holm over horizons 1 to 6 (`rq2.run_family`). Reading of the pass rule, as D9's: (a) the
  pooled MASE over horizons 1 to 6 of L+I is below L's, and at one or more of the six horizons the Holm p is below 0.05
  with the interval of (L+I - L) entirely below zero; (b) the pooled MASE of L+I is below each of the ten placebo sets.
  The stricter reading (all six horizons) is recorded too; it also fails.
- **Workers and time.** 4 worker processes at `nice 10`; wall time 13,580 s (3 h 46 min), of which 13,537 s fits.

### B3. Tables, main run (post hoc, exploratory, second attempt)

MASE per horizon, the 36 main target months, total and 9 groups pooled (360 points per horizon; file `mase.csv`):

| method | h1 | h2 | h3 | h4 | h5 | h6 | h9 | h12 | h1-6 | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L+I | 1.3108 | 1.3150 | 1.3237 | 1.3255 | 1.3414 | 1.3530 | 1.3713 | 1.3923 | 1.3282 | 1.3416 |
| L | 1.3113 | 1.3144 | 1.3215 | 1.3299 | 1.3389 | 1.3516 | 1.3703 | 1.3923 | 1.3280 | 1.3413 |
| AutoETS | 1.0624 | 1.0788 | 1.1356 | 1.1459 | 1.1670 | 1.2140 | 1.2378 | 1.4091 | 1.1340 | 1.1813 |
| seasonal naive | 1.1194 | 1.1205 | 1.1222 | 1.1241 | 1.1265 | 1.1288 | 1.1349 | 1.1422 | 1.1236 | 1.1273 |

MASE over horizons 1 to 6 by level, main:

| method | total | 9 groups pooled |
|---|---:|---:|
| L+I | 1.3485 | 1.3260 |
| L | 1.3485 | 1.3257 |
| AutoETS | 0.8676 | 1.1636 |
| seasonal naive | 1.0210 | 1.1350 |

Pass rule (a): L+I minus L, main, Holm over horizons 1 to 6 (file `comparisons.csv`):

| horizon | mean L+I - L | 95 % interval | DM-HLN p | Holm p | (a) at this horizon |
|---:|---:|---|---:|---:|---|
| 1 | -0.0006 | -0.0025 to +0.0009 | 0.494 | 1 | no |
| 2 | +0.0006 | -0.0019 to +0.0039 | 0.728 | 1 | no |
| 3 | +0.0022 | -0.0018 to +0.0054 | 0.251 | 1 | no |
| 4 | -0.0044 | -0.0097 to -0.0010 | 0.122 | 0.731 | no (interval below zero, Holm p not below 0.05) |
| 5 | +0.0025 | -0.0007 to +0.0070 | 0.384 | 1 | no |
| 6 | +0.0014 | +0.0003 to +0.0031 | 0.148 | 0.742 | no |

Pass rule (b): pooled MASE over horizons 1 to 6 of the placebo sets (file `placebos.csv`, `verdict.json`): L+I 1.32823;
placebo sets 1.32450 (seed 1), 1.32673 (2), 1.32753 (3), 1.33170 (4), 1.32746 (5), 1.33053 (6), 1.33536 (7),
1.32600 (8), 1.32811 (9), 1.32831 (10). Six placebo sets are below L+I; L+I is below seeds 4, 6, 7 and 10 only.

Placebo sets per horizon, main (pooled MASE; "below L+I" counts placebo sets with a lower MASE than L+I):

| horizon | L+I | L | placebo min | median | max | placebos below L+I |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.3108 | 1.3113 | 1.3111 | 1.3113 | 1.3142 | 0 of 10 |
| 2 | 1.3150 | 1.3144 | 1.3105 | 1.3144 | 1.3197 | 7 of 10 |
| 3 | 1.3237 | 1.3215 | 1.3162 | 1.3215 | 1.3308 | 6 of 10 |
| 4 | 1.3255 | 1.3299 | 1.3253 | 1.3298 | 1.3433 | 1 of 10 |
| 5 | 1.3414 | 1.3389 | 1.3347 | 1.3390 | 1.3567 | 8 of 10 |
| 6 | 1.3530 | 1.3516 | 1.3392 | 1.3516 | 1.3629 | 8 of 10 |
| 9 | 1.3713 | 1.3703 | 1.3696 | 1.3722 | 1.3781 | 4 of 10 |
| 12 | 1.3923 | 1.3923 | 1.3874 | 1.3945 | 1.4039 | 1 of 10 |
| 1-6 | 1.3282 | 1.3280 | 1.3245 | 1.3278 | 1.3354 | 6 of 10 |

Indicators the L+I LASSO kept, main (2,880 fits = 10 series x 8 horizons x 36 target months; "fits kept" = fits in
which at least one lead of the indicator had a non-zero coefficient; leads as lead:number of kept slots; file
`kept_indicators.csv`):

| indicator | group | fits kept | share of fits | most kept leads |
|---|---|---:|---:|---|
| IANA (Iowa nonfarm employment) | F5 | 38 | 0.013 | 9:25; 4:13; 5:5; 1:4 |
| fred.cusr0000saf116 (CPI alcoholic beverages, US) | F2 | 35 | 0.012 | 6:35; 8:16; 5:8 |
| RSAFSNA (retail and food services) | F4 | 26 | 0.009 | 12:21; 9:16; 10:14; 3:10 |
| UNRATE (US unemployment rate) | F3 | 26 | 0.009 | 2:12; 12:6; 3:5; 1:4 |
| fred.cuur0200saf116 (CPI alcoholic beverages, Midwest) | F2 | 25 | 0.009 | 6:23; 5:5; 12:2 |
| RSDBSN (food and beverage stores) | F4 | 23 | 0.008 | 11:17; 4:10; 5:8; 9:1 |
| PSOYBUSDM (soybean price) | F5 | 16 | 0.006 | 10:16 |
| noaa.ia.precip_in (Iowa precipitation) | F6 | 14 | 0.005 | 11:14 |
| RSFSDPN (food services and drinking places) | F4 | 13 | 0.005 | 2:11; 3:7; 1:2; 9:2 |
| fred.ces0500000003 (average hourly earnings) | F3 | 7 | 0.002 | 11:6; 3:1 |
| bls.apu00007471a (gasoline price) | F3 | 4 | 0.001 | 3:4; 4:3; 2:1 |
| IAUR (Iowa unemployment rate) | F5 | 3 | 0.001 | 9:3 |

The other four series (CPI all items, consumer sentiment, corn price, Iowa temperature) were never kept. In 96.8 % of
the L+I fits no indicator was kept (file `lasso_summary.csv`); fits with an indicator per horizon: h1 10, h2 16, h3
21, h4 18, h5 12, h6 5, h9 8, h12 2 (of 360 each; `kept_by_horizon.csv`). L (no indicators) kept on average 0.035
non-zero coefficients per fit: in almost every fit the one-standard-error rule chose a penalty at which the model is
the training mean of z. Its forecast is then seasonal naive times exp(mean past year-on-year change); on the main
months L over-forecast by 8.05 % on average (L+I 8.04 %, AutoETS 5.46 %, seasonal naive 1.38 %; mean of
forecast / actual - 1 over the 2,880 points, computed from `points.csv`).

### B4. The 12 check months, 2025-11 to 2026-10 (seen in total elsewhere; nothing changed)

MASE per horizon, total and 9 groups pooled (120 points per horizon):

| method | h1 | h2 | h3 | h4 | h5 | h6 | h9 | h12 | h1-6 | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L+I | 1.1564 | 1.1591 | 1.1574 | 1.1688 | 1.1868 | 1.1987 | 1.2230 | 1.2576 | 1.1712 | 1.1885 |
| L | 1.1562 | 1.1558 | 1.1597 | 1.1740 | 1.1843 | 1.1967 | 1.2230 | 1.2576 | 1.1711 | 1.1884 |
| AutoETS | 0.7559 | 0.7988 | 0.8098 | 0.8093 | 0.8577 | 0.8248 | 1.0033 | 1.1001 | 0.8094 | 0.8700 |
| seasonal naive | 0.7556 | 0.7554 | 0.7549 | 0.7548 | 0.7544 | 0.7540 | 0.7535 | 0.7544 | 0.7548 | 0.7546 |

By level, horizons 1 to 6: L+I total 1.2844, groups 1.1586; L total 1.2769, groups 1.1594; AutoETS total 0.5541,
groups 0.8378; seasonal naive total 0.6523, groups 0.7662. L+I minus L per horizon (descriptive, BH over the check
family): no Holm p below 0.05 (smallest 0.108, horizon 3). Placebo sets, horizons 1 to 6: L+I 1.1712, placebo median
1.1675 (min 1.1526, max 1.1736), 7 of 10 placebo sets below L+I. Indicators kept in the check fits (960): CPI
alcoholic beverages US in 7 fits (leads 6, 8, 5, 7), US unemployment rate in 5 (leads 1, 2), food and beverage stores
in 4 (leads 1, 10, 2, 3); 98.5 % of the fits kept none. At horizon 12 on 12 check months the DM-HLN with 11 overlap
lags is not defined and the bootstrap interval has width zero (one block); those rows are shown as `nan` in
`comparisons.csv`.

### B5. Run with the news series (F2 to F7, descriptive, D11.1 point 1)

Run folder `iowa_leading_f7-037c3b22f6ff` (manifest sha256
`e4c26442db7f96c853c36f91eae5425fed1ff714d393657f5f960b5a50ff6b49`, code at commit `757fa71`, worker tree clean),
verified; wall time 5,172 s. Same pipeline with the 22 series of F2 to F7 (F7: GDELT volume share and tone of
"consumer spending", "layoffs" and "retail sales"). Rows: every input defined, so training starts at 2018-01
(h = 12) to 2018-12 (h = 1); training sets have 35 to 81 months in the main period and 71 to 93 in the check period.
This run is descriptive (D11.1 point 1); the pass rule reads the main run only. Applied to it for information, the
rule fails on condition (b).

MASE per horizon, the 36 main target months, total and 9 groups pooled (360 points per horizon; AutoETS and seasonal
naive are the same forecasts as in the main run):

| method | h1 | h2 | h3 | h4 | h5 | h6 | h9 | h12 | h1-6 | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L+I | 1.3288 | 1.3293 | 1.3546 | 1.3631 | 1.3888 | 1.3982 | 1.4266 | 1.4681 | 1.3605 | 1.3822 |
| L | 1.3315 | 1.3439 | 1.3564 | 1.3680 | 1.3820 | 1.3964 | 1.4295 | 1.5060 | 1.3630 | 1.3892 |
| AutoETS | 1.0624 | 1.0788 | 1.1356 | 1.1459 | 1.1670 | 1.2140 | 1.2378 | 1.4091 | 1.1340 | 1.1813 |
| seasonal naive | 1.1194 | 1.1205 | 1.1222 | 1.1241 | 1.1265 | 1.1288 | 1.1349 | 1.1422 | 1.1236 | 1.1273 |

By level, horizons 1 to 6: L+I total 1.3495, groups 1.3617; L total 1.3597, groups 1.3634.

L+I minus L, main, Holm over horizons 1 to 6:

| horizon | mean L+I - L | 95 % interval | DM-HLN p | Holm p |
|---:|---:|---|---:|---:|
| 1 | -0.0027 | -0.0119 to +0.0058 | 0.574 | 1 |
| 2 | -0.0147 | -0.0269 to -0.0051 | 0.00767 | 0.046 |
| 3 | -0.0019 | -0.0116 to +0.0035 | 0.661 | 1 |
| 4 | -0.0049 | -0.0131 to +0.0019 | 0.297 | 1 |
| 5 | +0.0069 | -0.0020 to +0.0121 | 0.25 | 1 |
| 6 | +0.0018 | -0.0020 to +0.0047 | 0.327 | 1 |

Condition (a) holds in this run (pooled MASE over horizons 1 to 6 of L+I 1.36046 below L 1.36305; at horizon 2 the
Holm p is 0.046 with the interval below zero). Condition (b) fails: 3 of the 10 placebo sets have a lower pooled MASE
than L+I (seed 8 1.34396, seed 3 1.35353, seed 6 1.35852; the other seven 1.36129 to 1.39588). At horizon 2, where (a)
holds, L+I (1.3293) is below 9 of the 10 placebo sets; the lowest placebo set there is 1.3292.

Indicators kept, main (2,880 fits; 95.1 % of the fits kept none): us_layoffs:tone 118 fits (leads 10:91, 4:35,
7:14, 12:13), us_consumer_spending:vol 100 (10:73, 8:21, 6:15, 7:7), CPI alcoholic beverages US 33 (6:24, 9:13),
Iowa nonfarm employment 32 (4:19, 9:11), us_consumer_spending:tone 24 (11:22), us_retail_sales:tone 21 (7:11, 11:10),
US unemployment rate 20 (2:10, 1:5), us_retail_sales:vol 20 (11:14), soybean price 15, CPI alcoholic beverages Midwest
13, food and beverage stores 12, consumer sentiment 11 (full list in `kept_indicators.csv`).

The 12 check months (seen in total elsewhere): MASE horizons 1 to 6, L+I 1.1552, L 1.1341, AutoETS 0.8094, seasonal
naive 0.7548; L+I is above L at every horizon 1 to 9 (equal at 12); at horizon 4 the difference is +0.0191 (interval
+0.0136 to +0.0353, Holm p 0.00044 within the check family, L better). All ten placebo sets have a lower pooled MASE
over horizons 1 to 6 than L+I on the check months.

### B6. Deviations and limits (Part B)

1. **Penalty grid.** The grid ends at 0.01 of the largest penalty, not 0.001 (scikit-learn's default, used in the
   stopped second start). D11 does not fix the grid; 0.01 is glmnet's default for fits with fewer rows than columns.
   With 0.001 one fit took about 7 times longer; on 16 test fits (one series, every horizon, first and last origin)
   both grids chose the same penalty. The change was made after the implementer had seen penalty choices of single test
   fits and no error figure.
2. The one-standard-error rule with 5 forward-chaining folds chose the empty model in nearly every fit, for L and for
   L+I. The indicator test therefore compares two models that are almost always the training mean of the
   year-on-year change; this is the result of the rule as fixed, not a tuned outcome.
3. Limits stated in D11: 16 indicators in the main run (22 with F7) against 1,082 in Sagaert et al.; one state; one
   model class. Every month of the 36 and the 12 had been seen in total in earlier work.
4. Placebo random walks use `rq1_iowa.placebo`, whose seed per indicator is seed x 100 + its position in the sorted
   list; the main run and the F7 run therefore draw different walks for the same indicator.

## Part A: weekly product forecast, own price and events

### A1. Result of the selection

**Group P (own price) passes the D11 rule; W1 (events) does not.** On reading (i), the tuning year with 26 origins
and horizons 1 and 2 (87,414 item-origin-horizon points common to all 11 variants), H+P has a pooled scaled error of
**1.28280** against **1.28823** for H (difference -0.00543, -0.42 %). The paired difference is below zero at both
horizons with Holm p 0.0021 (horizon 1) and 0.000002 (horizon 2), and H+P is below its three permuted-price controls
(1.28747, 1.28730, 1.28538). H+W1+P against H+W1 passes as well (1.28151 against 1.28711; Holm p 0.0027 and 0.0000018;
controls 1.28725, 1.28627, 1.28492). H+W1 against H fails condition (a) (1.28711 against 1.28823; Holm p 0.35 at both
horizons); its pooled error is 0.00002 below its control (1.28713). By the driver rule recorded before the run (W1
enters when its test passes; P enters through the test of the same baseline), the **driver forecast is H+P**.

Run folder `iowa_factors2_select-96d04201be58` (manifest sha256
`8f9174be5cc54d7ab87fc36620463d9639b156e185a3c1c69c13f06e12d27d85`, tables built at commit `587179a`, worker tree
clean), verified. The selection is recorded in `forecast_worker/experiments/configs/iowa_factors2_selected.json`.
Tables printed by `python -m forecast_worker.experiments.iowa_factors2 results <run folder>`.

Expected before the run (D11): "price does not pass or passes with a very small gain". The gain is small (0.42 % of
the pooled error) and it passes.

### A2. Method as run

- **Model and rows.** The recorded weekly scale path of the case (`iowa_ops_forecasts-c230a810976b`: scale-rule-3,
  calibration v3, horizon 3, gap 0, holdout 8, weekly refit 8, blocks of 8 origins, panel of the 2,238 union items),
  as in D9; a variant adds columns to the global LightGBM only. H reproduced the recorded forecasts in all 7 blocks
  (51,405 to 53,643 rows per block compared, `run_parts.json`, field `equals_recorded`). Own price needs values per
  product, which D9's added-column table (one row per week) could not carry: `scale/globalml.py` now also reads a table
  with a `unique_id` column (opt-in; a table without it is read as before; the D9 and D10 tests pass unchanged).
  Added columns never remove a training row (unit test).
- **P.** Current price at origin t = `value.price_from_revenue` (dollars over bottles of the item's last 8 weeks with
  sales up to t; D11.1 point 3). Six columns per item and target week d, from weeks up to d - 1 only (unit test with
  later weeks changed): log current price; its log change against the current price 4, 13 and 52 weeks earlier; log of
  the current price over the median current price of the item's category (union items with a price); weeks since the
  last change of the weekly unit price (dollars / bottles of a week with sales) above 0.5 %. As-of columns: a forecast
  from origin o uses the row of o + 1 for both horizons.
- **W1.** The D9 calendar table, unchanged (known in advance); control: events moved by 26 weeks.
- **Controls of P.** Each item receives the six price columns of another item of the same category (a fixed random
  permutation within the category, seeds 1, 2 and 3; unit test). Applied wherever P appears (D11.1 point 5): H+P~perm
  for H+P, H+W1+P~perm for H+W1+P.
- **Origins and loss.** 26 origins, every second week from 2023-11-06 to 2024-10-21; horizons 1 and 2; the 1,714
  items eligible for the tuning year; |forecast - demand| / mean |lag-1 difference| of the weeks before the year, as
  D9. The horizon-2 target of origin 2024-10-21 (week of 2024-11-04, year 1) is left out (D11.1 point 4): 18,854
  rows (1,714 items x 11 variants).
- **Test.** As D9: per horizon DM-HLN (overlap lags for origin spacing 2) with a block bootstrap of the origins, Holm
  over the two horizons; (a) at one or more horizons Holm p below 0.05 and the interval below zero; (b) pooled error
  below every control.
- **Running.** One shard (1 process with 4 scale workers), `nice 10`; timing probe first: one block of H+W1+P took
  64 s, 108 MB of scratch, parent peak 1.75 GB; the 77 block runs took 7,503 s in sum (wall 20:09 to 22:15 CET); free
  disk never below 61.8 GB. The tables were built once by `finalize` under a lock file.

### A3. Tables (post hoc, exploratory, second attempt)

Pooled scaled absolute error per variant, file `pooled.csv`:

| variant | (i) all weeks | h1 | h2 | (ii) event weeks | (iii) after a price change |
|---|---:|---:|---:|---:|---:|
| H | 1.28823 | 1.27348 | 1.30358 | 1.30567 | 1.34877 |
| H+P | 1.28280 | 1.27087 | 1.29520 | 1.30017 | 1.34769 |
| H+W1 | 1.28711 | 1.27473 | 1.29998 | 1.30308 | 1.35101 |
| H+W1+P | 1.28151 | 1.27193 | 1.29148 | 1.29783 | 1.34944 |
| H+W1~shift26 | 1.28713 | 1.27655 | 1.29814 | 1.30139 | 1.34675 |
| H+P~perm1 | 1.28747 | 1.27400 | 1.30148 | 1.30470 | 1.34566 |
| H+P~perm2 | 1.28730 | 1.27315 | 1.30201 | 1.30541 | 1.34670 |
| H+P~perm3 | 1.28538 | 1.27211 | 1.29918 | 1.30288 | 1.34606 |
| H+W1+P~perm1 | 1.28725 | 1.27497 | 1.30003 | 1.30416 | 1.34801 |
| H+W1+P~perm2 | 1.28628 | 1.27387 | 1.29918 | 1.30343 | 1.34727 |
| H+W1+P~perm3 | 1.28492 | 1.27295 | 1.29737 | 1.30142 | 1.34685 |

Points: (i) 87,414; (ii) 46,278 (target weeks holding a W1 event or one week before one, under the W1 list,
which includes every federal holiday: 53 % of the points); (iii) 3,367 (item-weeks 1 to 8 weeks after a change of
the weekly unit price above 2 %).

Condition (a), file `tests.csv`:

| test | variant | baseline | horizon | mean difference | 95 % interval | DM-HLN p | Holm p | (a) |
|---|---|---|---:|---:|---|---:|---:|---|
| P | H+P | H | 1 | -0.00260 | -0.00416 to -0.00117 | 0.00206 | 0.00206 | yes |
| P | H+P | H | 2 | -0.00838 | -0.01087 to -0.00604 | 1.0e-06 | 2.0e-06 | yes |
| W1 | H+W1 | H | 1 | +0.00125 | -0.00091 to +0.00383 | 0.345 | 0.35 | no |
| W1 | H+W1 | H | 2 | -0.00360 | -0.00876 to +0.00104 | 0.175 | 0.35 | no |
| W1+P | H+W1+P | H+W1 | 1 | -0.00280 | -0.00443 to -0.00123 | 0.00268 | 0.00268 | yes |
| W1+P | H+W1+P | H+W1 | 2 | -0.00850 | -0.01099 to -0.00603 | 9.0e-07 | 1.8e-06 | yes |

Readings (ii) and (iii) are descriptive. On event weeks H+W1 is 0.00259 below H and above its shifted control
(1.30139). After a price change, H+P is 0.00108 below H, and all three permuted-price controls of H+P are lower than
H+P (1.34566 to 1.34670 against 1.34769).

### A4. Follow-up with the driver forecast H+P (D11 "if a group passes"; post hoc, exploratory, second attempt)

Run folder `iowa_factors2_run-349810bac0d4` (manifest sha256
`da3e76c32012136fc2008071e41503e8c5e72989722439a0491ddc746141bd41`, code at commit `fcc44cd`, worker tree clean),
verified; wall time 4,199 s. The driver forecast H+P was produced for every block of the recorded forecasts (26 blocks
of 8 origins from 2022-11-07, the same refit pattern and panel), then evaluated by D9's `evaluate_driver`
unchanged: settings chosen on the tuning year (fill-0.95 rule of section 4; lowest-cost rule of D3), tuning year,
year 1 and year 2 at those settings next to the recorded system, spreadsheet and fixed rule, paired differences
(section 5 test), accuracy rows (section 6). The recorded rows recomputed inside the run equal the recorded year runs
in all three periods (`recorded_rows_check.json`). Settings chosen on the tuning year: driver τ 0.85 (fill rule) and
0.99 (lowest cost), the same as the recorded system's (`selection.json`).

Forecast accuracy, post hoc, exploratory, second attempt (file `accuracy.csv`; recorded rows copied from the recorded year runs):

| period | method | weeks ahead | points | WAPE | MASE | bias | 80 % coverage (n) |
|---|---|---:|---:|---:|---:|---:|---|
| year1 | driver | 1 | 99,424 | 0.2616 | 1.3085 | +0.0328 | 0.7990 (99,424) |
| year1 | driver | 2 | 99,424 | 0.2723 | 1.3633 | +0.0446 | 0.8014 (72,656) |
| year1 | system (recorded) | 1 | 99,424 | 0.2614 | 1.3097 | +0.0346 | 0.7991 (99,424) |
| year1 | system (recorded) | 2 | 99,424 | 0.2726 | 1.3722 | +0.0469 | 0.8027 (72,656) |
| year2 | driver | 1 | 99,756 | 0.2670 | 1.3368 | +0.0249 | 0.7926 (99,756) |
| year2 | driver | 2 | 99,756 | 0.2763 | 1.3920 | +0.0325 | 0.7914 (78,240) |
| year2 | system (recorded) | 1 | 99,756 | 0.2666 | 1.3371 | +0.0275 | 0.8017 (99,756) |
| year2 | system (recorded) | 2 | 99,756 | 0.2763 | 1.3983 | +0.0357 | 0.7986 (78,240) |

Stock and cost at the fill settings, post hoc, exploratory, second attempt (file `rows.csv`):

| period | method | setting | avg stock USD | lost bottles | lost margin USD | total cost USD | fill rate |
|---|---|---:|---:|---:|---:|---:|---:|
| tuning | driver forecast | 0.85 | 3,445,066 | 976,790 | 5,769,262 | 6,630,529 | 0.9517 |
| tuning | system (recorded) | 0.85 | 3,427,791 | 991,870 | 5,849,023 | 6,705,970 | 0.9510 |
| tuning | recorded | 1.25 | 4,235,216 | 1,035,079 | 5,772,664 | 6,831,468 | 0.9516 |
| tuning | recorded | 2.75 | 4,492,834 | 852,426 | 5,761,006 | 6,884,214 | 0.9517 |
| year1 | driver forecast | 0.85 | 3,865,211 | 1,118,813 | 6,484,127 | 7,450,430 | 0.9459 |
| year1 | system (recorded) | 0.85 | 3,872,641 | 1,109,247 | 6,443,286 | 7,411,446 | 0.9462 |
| year1 | recorded | 1.25 | 4,840,102 | 1,052,849 | 5,639,867 | 6,849,892 | 0.9529 |
| year1 | recorded | 2.75 | 4,791,461 | 954,773 | 6,414,502 | 7,612,368 | 0.9465 |
| year2 | driver forecast | 0.85 | 3,689,085 | 1,234,909 | 7,307,724 | 8,212,259 | 0.9363 |
| year2 | system (recorded) | 0.85 | 3,668,279 | 1,238,089 | 7,349,960 | 8,249,394 | 0.9359 |
| year2 | recorded | 1.25 | 4,667,983 | 1,209,235 | 6,530,319 | 7,674,872 | 0.9431 |
| year2 | recorded | 2.75 | 4,423,171 | 1,113,571 | 7,186,727 | 8,271,254 | 0.9374 |

Paired difference, driver minus the other method (section 5 test: DM-HLN lags 1, block bootstrap block 2, Holm over the three per period); post hoc, exploratory, second attempt (file `comparisons.csv`):

| period | comparison | total A USD | total B USD | A - B USD | % of B | 95 % interval of A - B, USD | DM-HLN p | Holm p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| tuning | driver=0.85 vs system=0.85 | 6,630,529 | 6,705,970 | -75,442 | -1.12 | -154,131 to -232 | 0.0596 | 0.179 |
| tuning | driver=0.85 vs spreadsheet=1.25 | 6,630,529 | 6,831,468 | -200,940 | -2.94 | -684,355 to 240,231 | 0.431 | 0.498 |
| tuning | driver=0.85 vs fixed=2.75 | 6,630,529 | 6,884,214 | -253,685 | -3.69 | -649,687 to 150,368 | 0.249 | 0.498 |
| year1 | driver=0.85 vs system=0.85 | 7,450,430 | 7,411,446 | 38,984 | 0.53 | 3,063 to 70,931 | 0.0164 | 0.0491 |
| year1 | driver=0.85 vs spreadsheet=1.25 | 7,450,430 | 6,849,892 | 600,537 | 8.77 | 165,207 to 1,051,933 | 0.0241 | 0.0491 |
| year1 | driver=0.85 vs fixed=2.75 | 7,450,430 | 7,612,368 | -161,938 | -2.13 | -608,163 to 329,635 | 0.537 | 0.537 |
| year2 | driver=0.85 vs system=0.85 | 8,212,259 | 8,249,394 | -37,135 | -0.45 | -135,777 to 97,225 | 0.614 | 1 |
| year2 | driver=0.85 vs spreadsheet=1.25 | 8,212,259 | 7,674,872 | 537,387 | 7.00 | -46,924 to 1,010,327 | 0.0799 | 0.24 |
| year2 | driver=0.85 vs fixed=2.75 | 8,212,259 | 8,271,254 | -58,995 | -0.71 | -604,192 to 431,786 | 0.841 | 1 |

Stock and cost at the lowest_cost settings, post hoc, exploratory, second attempt (file `rows.csv`):

| period | method | setting | avg stock USD | lost bottles | lost margin USD | total cost USD | fill rate |
|---|---|---:|---:|---:|---:|---:|---:|
| tuning | driver forecast | 0.99 | 9,660,956 | 179,673 | 1,099,689 | 3,514,928 | 0.9908 |
| tuning | system (recorded) | 0.99 | 9,653,687 | 180,892 | 1,103,638 | 3,517,059 | 0.9908 |
| tuning | recorded | 3.0 | 8,498,324 | 233,647 | 1,468,354 | 3,592,935 | 0.9877 |
| tuning | recorded | 4.0 | 10,124,229 | 250,824 | 1,810,877 | 4,341,934 | 0.9848 |
| year1 | driver forecast | 0.99 | 10,739,804 | 225,298 | 1,110,656 | 3,795,608 | 0.9907 |
| year1 | system (recorded) | 0.99 | 10,767,098 | 225,621 | 1,123,800 | 3,815,575 | 0.9906 |
| year1 | recorded | 3.0 | 9,714,767 | 268,288 | 1,638,937 | 4,067,628 | 0.9863 |
| year1 | recorded | 4.0 | 10,526,041 | 314,695 | 2,197,221 | 4,828,731 | 0.9817 |
| year2 | driver forecast | 0.99 | 10,014,845 | 239,837 | 1,409,335 | 3,864,898 | 0.9877 |
| year2 | system (recorded) | 0.99 | 9,991,102 | 241,311 | 1,420,182 | 3,869,924 | 0.9876 |
| year2 | recorded | 3.0 | 9,299,324 | 356,968 | 2,117,371 | 4,397,494 | 0.9815 |
| year2 | recorded | 4.0 | 9,831,300 | 379,100 | 2,652,007 | 5,062,566 | 0.9769 |

Paired difference, driver minus the other method (section 5 test: DM-HLN lags 1, block bootstrap block 2, Holm over the three per period); post hoc, exploratory, second attempt (file `comparisons.csv`):

| period | comparison | total A USD | total B USD | A - B USD | % of B | 95 % interval of A - B, USD | DM-HLN p | Holm p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| tuning | driver=0.99 vs system=0.99 | 3,514,928 | 3,517,059 | -2,131 | -0.06 | -13,245 to 9,737 | 0.64 | 1 |
| tuning | driver=0.99 vs spreadsheet=3.0 | 3,514,928 | 3,592,935 | -78,007 | -2.17 | -309,508 to 201,564 | 0.576 | 1 |
| tuning | driver=0.99 vs fixed=4.0 | 3,514,928 | 4,341,934 | -827,006 | -19.05 | -1,085,574 to -537,132 | 1.86e-05 | 5.59e-05 |
| year1 | driver=0.99 vs system=0.99 | 3,795,608 | 3,815,575 | -19,967 | -0.52 | -49,068 to 2,044 | 0.18 | 0.361 |
| year1 | driver=0.99 vs spreadsheet=3.0 | 3,795,608 | 4,067,628 | -272,021 | -6.69 | -862,120 to 230,978 | 0.413 | 0.413 |
| year1 | driver=0.99 vs fixed=4.0 | 3,795,608 | 4,828,731 | -1,033,123 | -21.40 | -1,713,108 to -344,555 | 0.0239 | 0.0716 |
| year2 | driver=0.99 vs system=0.99 | 3,864,898 | 3,869,924 | -5,026 | -0.13 | -35,672 to 20,043 | 0.725 | 0.725 |
| year2 | driver=0.99 vs spreadsheet=3.0 | 3,864,898 | 4,397,494 | -532,596 | -12.11 | -1,142,751 to -29,799 | 0.171 | 0.342 |
| year2 | driver=0.99 vs fixed=4.0 | 3,864,898 | 5,062,566 | -1,197,668 | -23.66 | -1,786,323 to -539,543 | 0.00428 | 0.0128 |

### A5. Live-test preparation (D11; made before any newer Iowa data are fetched)

- **Second sealed forecast.** Run folder `iowa_factors2_seal2-802f62254670` (manifest sha256
  `37923d0e3808b1b57aabe67a69a371e4b7a65c3b9e5d9fa7e6a95bab9ac050dd`, commit `fcc44cd`), verified, made on
  2026-11-18 between 23:29 and 23:33 CET with data to the week of 2026-10-19: the driver H+P for the 10 weeks
  2026-10-26 to 2026-12-28, 1,958 items (eligible at the data end, as the first seal) and 42 category totals; 20,000
  rows, none missing; `sealed_forecast_driver.parquet` sha256
  `eeecc9f261677b1c21c19e567231c2db156675e28ad073ec16774d1efd5737e6`. Price columns from weeks up to 2026-10-19 only.
  **Category totals have no own price** (D11 defines P per product), so their sealed forecast is the history forecast
  H; this is the implementer's reading and is stated in `seal_summary.json`. The first seal
  (`iowa_ops_seal-b89b64284d5f`, sealed forecast sha256 `2a955950...9336f`) was not read or changed; its checksum
  was re-computed after the second seal and is unchanged.
- **Fourth method of the live ordering test.** `forecast_worker/experiments/configs/iowa_factors_live_chosen.json`
  records the driver's D3 setting, τ = 0.99 (lowest year-2 total cost on the D3 grid, base costs, lead time 1;
  0.99, 0.995 and 0.999 give the same total, the lowest is taken by the existing rule), and the driver run folder.
  With this file present, `iowa_ops.live_test` adds the driver as a fourth method and refuses to run without
  `--factors`; that table is built from the newer weekly file by
  `python -m forecast_worker.experiments.iowa_factors2 live-table <weekly table> <dest>` (written, not run: there is
  no newer data). The D3 settings file `iowa_ops_live_chosen.json` is unchanged.

### A6. Deviations, readings and limits (Part A)

1. **Per-series added columns.** D11 asks for price "in the weekly global model of the scale path, settings
   unchanged"; the D9 mechanism held one row per week for all series. The global model was extended to read a table
   with one row per series and week (opt-in, `unique_id` column). Default behaviour and the D9/D10 tables are unchanged
   (their tests pass).
2. **Driver rule.** D11 says "the groups that pass form the driver forecast"; with P passing in two tests (against H
   and, with W1, against H+W1) and W1 failing, the recorded rule gives H+P.
3. **Event-week reading.** Reading (ii) covers 53 % of the points because the W1 list contains every federal holiday
   and the week before each event counts as well.
4. **Category median.** The category median of the price columns is taken over the panel's items: the 2,238 union
   items in the selection and the follow-up, the 1,958 seal items in the second seal.
5. **Labels.** The run folders' internal labels say "post hoc, exploratory" (the D9 code used by `evaluate_driver`)
   or "post hoc, exploratory, second attempt"; the second seal's summary carries the same label, although its
   forecast weeks are unseen. The only D11 figures on unseen weeks will be those of the live test.
6. **Parallelism.** The selection ran as one shard (5 processes) rather than several, to stay within 6 processes;
   there was therefore no race at the final step, and `finalize` ran once under a lock file.

