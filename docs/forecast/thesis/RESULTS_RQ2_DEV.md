# RQ2 development results (package P1)

Research question 2: how do uncertainty calibration and hierarchical reconciliation affect accuracy, coverage and
consistency? Written 2026-11-12. **Development periods only**: no run used `--final`, no target reaches a reserved
block, and the final-evaluation ledger does not exist. These numbers may still change the methods; they are not the
thesis result. Method details: `PROTOCOL.md` §12. Every number below is copied from the named run directory under
`THESIS_DATA_DIR/runs/` (`metrics.csv`, `comparisons.csv`, `endpoint_demo.csv`, `results.json`); each run passes
`python -m forecast_worker.experiments verify`.

| Run directory | manifest.sha256 | Code | Wall | Peak RSS (manifest) |
|---|---|---|---:|---:|
| `rq2_calibration_m4_monthly-52dbcbeaa9be` | `7c0c4476d974900959ea850e1ff3a8906c6555f9cf15f87405299f4e23958faa` | f3e3210, clean | 1,138.9 s | 780.5 MB |
| `rq2_calibration_de_manufacturing-2b671e0bc73b` | `6cc96d574856b9d0080f2babf82f8b5e0b06b3d5412e481623a0120e629a3f47` | f3e3210, clean | 786.0 s | 422.5 MB |
| `rq2_hierarchy_m5-edc372fbc003` | `a8555b41c75184cd2a29adcac3df622263e3a368c66188a03a72d481b93dee71` | f3e3210, clean | 128.9 s | 1,652.2 MB |
| `rq2_inner_validation-f8ece9543780` | `8a5dd322a78ea803a6b45707e1e2ea129814b6f53cf9d310d98d021c4f6bb267` | f3e3210, clean | 876.4 s | 288.8 MB |
| `rq2_foundation-a822e85b868b` | `e7639efd0e9e0864e18503dde9c999926382258432f4ea1fca5ff9abb318c3b1` | 118a190, clean | 207.8 s | 1,804.4 MB |

The first four runs ran at the same time on the 10-core Mac, so their wall times are inflated; the foundation run ran alone. Peak RSS is the main process only;
StatsForecast worker processes (`n_jobs` 4) are not included. `/usr/bin/time -l` gave a peak memory footprint of
3.24 GB for the M5 run. Determinism: a second run of `rq2_hierarchy_m5` to a scratch directory gave byte-identical
`metrics.csv`, `forecasts.parquet`, `comparisons.csv`, `results.json`, `endpoint_demo.csv`, `resolved_config.json`
and `skipped.json` (`cmp`). The foundation config was run twice (before and after commit 118a190, which only stops
reporting coverage for a missing interval): `forecasts.parquet` and `comparisons.csv` were byte-identical.

**How to read "better".** Every "A better than B" below is a row of `comparisons.csv` where the Benjamini–Hochberg
adjusted pooled DM-HLN p-value is below 0.05 (family = all comparisons in that run) AND the moving-block bootstrap 95%
interval of the mean loss difference excludes 0. Everything else is "not distinguishable". Losses are scale-free:
`is_s_80` = 80% interval score / seasonal scale, `crps_s` = grid CRPS / seasonal scale, `ae_s` = absolute error /
seasonal scale. Lower is better. Coverage and width are reported, not tested.

**Power caveat.** The scored origins are few: M4 12, German 84, M5 12 (7 days apart), inner validation and foundation 6
(3 months apart). With 6 origins and h ≥ 6 the moving block (length ⌈h/3⌉ origins) has at most 4 distinct starting
points, so those bootstrap intervals are coarse; DM-HLN with T = 6 has little power. "Not distinguishable" is not
evidence of equality.

---

## 1. Calibration: native vs split conformal vs ACI vs the product's pooled method

Identical points for all four methods within each model (like-for-like is enforced; `scored` in `forecasts.parquet`).

### 1.1 M4 monthly, 300 series (seeded subset of the dev pool, seed 20261112), 12 scored origins 2016-07 … 2017-06

18 earlier origins (2015-01 … 2016-06) only build residual history. 43,200 scored points per method (300 series ×
12 origins × 4 horizons × 3 models). All horizons pooled, all series:

| model | method | coverage 50 | coverage 80 | coverage 90 | width_s 80 | is_s 80 | crps_s |
|---|---|---:|---:|---:|---:|---:|---:|
| ets | native | 0.578 | 0.821 | 0.893 | 2.375 | 3.465 | 0.420 |
| ets | split | 0.521 | 0.815 | 0.913 | 2.066 | 3.667 | 0.434 |
| ets | aci | 0.500 | 0.842 | 0.940 | 3.202 | 4.275 | 0.469 |
| ets | product | 0.524 | 0.818 | 0.912 | 3.885 | 5.382 | 0.551 |
| naive | native | 0.624 | 0.841 | 0.900 | 4.221 | 5.661 | 0.651 |
| naive | split | 0.512 | 0.805 | 0.903 | 2.712 | 5.433 | 0.628 |
| naive | aci | 0.484 | 0.840 | 0.943 | 4.256 | 5.657 | 0.635 |
| naive | product | 0.515 | 0.817 | 0.910 | 4.907 | 7.245 | 0.750 |
| seasonal naive | native | 0.548 | 0.815 | 0.893 | 3.453 | 5.421 | 0.659 |
| seasonal naive | split | 0.507 | 0.810 | 0.906 | 3.205 | 5.392 | 0.657 |
| seasonal naive | aci | 0.500 | 0.839 | 0.939 | 4.518 | 5.775 | 0.669 |
| seasonal naive | product | 0.515 | 0.822 | 0.917 | 5.912 | 7.894 | 0.828 |

Regime (pre-fixed rule: volatility terciles from training data at the first scored origin), AutoETS, all horizons:

| regime | method | coverage 80 | width_s 80 | is_s 80 | crps_s |
|---|---|---:|---:|---:|---:|
| low volatility | native | 0.787 | 1.681 | 2.581 | 0.311 |
| low volatility | split | 0.902 | 2.066 | 2.542 | 0.310 |
| low volatility | aci | 0.872 | 2.345 | 2.762 | 0.318 |
| low volatility | product | 0.994 | 5.876 | 5.888 | 0.535 |
| high volatility | native | 0.826 | 3.260 | 4.553 | 0.557 |
| high volatility | split | 0.689 | 2.066 | 5.099 | 0.594 |
| high volatility | aci | 0.803 | 4.724 | 6.451 | 0.673 |
| high volatility | product | 0.530 | 1.748 | 5.465 | 0.620 |

What the M4 run shows (development evidence):
- **Native StatsForecast intervals were the best-scoring option for AutoETS and naive.** For AutoETS, native beat
  split conformal on `is_s_80` and `crps_s` at horizons 1, 3 and 6 (e.g. h = 1: is_s_80 2.089 vs 2.357, interval of the
  difference split − native [0.215, 0.327]); h = 12 was not distinguishable. Native beat ACI and the product method at
  every horizon where a difference was found.
- **For seasonal naive, split conformal and ACI helped at short horizons**: ACI beat native at h = 1 (is_s_80 4.394 vs
  5.310, interval [−1.066, −0.704]) and split beat native at h = 3 (5.265 vs 5.298, [−0.047, −0.021]); native beat ACI
  at h = 3 (and within both volatility regimes at h = 6).
- **On the all-series rows, the product's pooled log-ratio method lost every comparison where a difference was found**
  (it beat ACI only inside the high-volatility regime, at h = 3 and 6) (e.g. AutoETS h = 1: 3.416 vs native 2.089). Its pooled 80% coverage is 0.818 (close to
  nominal) but it hides the regime split: 0.994 on low-volatility series and 0.530 on high-volatility series. One
  log-ratio radius per horizon for all series cannot follow series-specific volatility. The same holds for the pooled
  split method (0.902 vs 0.689), less extremely, because its score is scaled by each series' own s_m.
- ACI moved coverage toward nominal per series (high-volatility AutoETS 0.803, low 0.872) but with wider intervals;
  its interval score was worse than split/native on most cells. 6,665 of 264,600 ACI intervals (2.5%) hit α_t ≤ 0
  (the paper's infinite interval) and were capped at the largest pool score (`results.json` counters).
- Verdict counts (216 comparisons, `comparisons.csv`): all-series rows: native better 40, split better 26, ACI better 19,
  product better 0, not distinguishable 59; regime rows on is_s_80: high volatility native 24 / split 10 / ACI 3 /
  product 3 / n.d. 32; low volatility native 15 / split 14 / ACI 13 / n.d. 30.

### 1.2 German manufacturing, 24 divisions, 84 scored origins 2017-07 … 2024-07, gap 1

24 earlier origins (2015-08 … 2017-06) only build residual history. 24,192 scored points per method. Regimes by target
month, fixed in the config: shock 2020-03 … 2021-06 (1,536 points per method), calm 2016-01 … 2019-12 (2,160), other
(4,368). All horizons:

| model | method | cov 80 all | is_s 80 all | cov 80 calm | is_s 80 calm | cov 80 shock | is_s 80 shock | crps_s all |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ets | native | 0.692 | 5.940 | 0.835 | 3.650 | 0.507 | 9.046 | 0.723 |
| ets | split | 0.761 | 5.949 | 0.794 | 3.615 | 0.522 | 9.077 | 0.721 |
| ets | aci | 0.832 | 7.098 | 0.823 | 3.549 | 0.628 | 9.938 | 0.807 |
| ets | product | 0.766 | 5.951 | 0.798 | 3.663 | 0.506 | 9.248 | 0.723 |
| naive | native | 0.924 | 11.681 | 0.949 | 10.856 | 0.887 | 12.607 | 1.334 |
| naive | split | 0.791 | 9.288 | 0.813 | 8.004 | 0.667 | 11.141 | 1.154 |
| naive | aci | 0.820 | 9.721 | 0.833 | 7.906 | 0.674 | 11.303 | 1.182 |
| naive | product | 0.795 | 9.577 | 0.824 | 8.274 | 0.646 | 11.540 | 1.173 |
| seasonal naive | native | 0.697 | 7.899 | 0.868 | 4.638 | 0.600 | 10.003 | 0.965 |
| seasonal naive | split | 0.739 | 7.872 | 0.806 | 4.458 | 0.536 | 10.444 | 0.959 |
| seasonal naive | aci | 0.824 | 9.023 | 0.838 | 4.535 | 0.620 | 10.988 | 1.046 |
| seasonal naive | product | 0.760 | 7.909 | 0.835 | 4.428 | 0.516 | 10.938 | 0.962 |

What the German run shows:
- **Every method under-covers in the shock window** (80% intervals cover 0.506–0.674 for AutoETS and seasonal naive,
  0.646–0.887 for naive). Calibration from past residuals cannot anticipate a break it has not seen; ACI recovers
  coverage fastest (AutoETS 0.628 vs native 0.507) at the cost of width, and its shock interval score is not better.
- **For AutoETS, recalibration raised all-period coverage (native 0.692 → split 0.761, product 0.766, ACI 0.832) without
  a distinguishable change in interval score** for split and product at any horizon (all not distinguishable). ACI was
  worse than native, split and product on crps_s at h = 3, and worse than native (both losses) and split (crps_s) at
  h = 6. In the calm window ACI beat product at h = 1 and ACI and split beat native at h = 12; in the shock window split
  beat ACI at h = 12.
- **For naive, all three recalibrations beat native at h = 3, 6, 12** (native over-covers: 0.924, width 10.85): e.g.
  h = 12 is_s_80 split 10.312 vs native 16.459, interval [−7.051, −4.887]. At h = 1 native beat split and product.
- The product method was never better than split on the full period; split beat product for naive at h = 1, 3 (and
  crps_s at h = 6) and for seasonal naive in the shock window at h = 1, 3, 6.
- 7,164 of 87,696 ACI intervals (8.2%) were capped at α_t ≤ 0; γ = 0.05 is aggressive for these sequences (a
  smaller γ was not tried in P1).
- Verdict counts (288 comparisons): all-period is_s_80: ACI 6, split 6, native 4, product 3, n.d. 53; crps_s: split 9,
  ACI 7, native 5, product 4, n.d. 47; calm: ACI 7, split 4, product 3, native 1, n.d. 57; shock: native 6, split 4,
  ACI 1, n.d. 61.

---

## 2. Hierarchical reconciliation on M5 (100-item subset, 1,554 nodes, 12 levels)

Base model AutoETS(7, "ANA") on every node, 161 consecutive daily base origins, 12 scored origins 2016-02-07 …
2016-04-24 (7 days apart), horizons 1/7/14/28 days. 74,592 scored points per method. MinT shrinkage intensity λ was
0.829–0.903 across the 12 origins (`results.json`). 49,122 node-days before an item's first sale were filled with 0
inside the base window (§12.5 of the protocol). Base-model fitting took 35.2 s; the whole kind 103.1 s.

**Coherence** (sum of children minus parent): base forecasts mean scaled coherence error 0.153 (largest absolute gap
122.2 units); bottom-up, OLS, WLS-struct and MinT: 0.0 (exact to floating point).

MASE by level, all horizons pooled (scale = seasonal-7 scale of each node at the origin):

| level | base | bottom-up | MinT-shrink | OLS | WLS-struct |
|---|---:|---:|---:|---:|---:|
| total | 1.108 | 1.063 | 1.083 | 1.108 | 1.090 |
| state | 0.961 | 0.948 | 0.954 | 0.961 | 0.949 |
| store | 0.960 | 0.967 | 0.971 | 0.981 | 0.972 |
| category | 0.989 | 0.967 | 0.959 | 0.984 | 0.964 |
| department | 1.017 | 1.008 | 0.996 | 1.025 | 1.008 |
| state_category | 0.943 | 0.930 | 0.930 | 0.943 | 0.936 |
| state_department | 0.992 | 0.986 | 0.978 | 0.995 | 0.985 |
| store_category | 0.963 | 0.965 | 0.964 | 0.973 | 0.967 |
| store_department | 1.021 | 1.019 | 1.017 | 1.033 | 1.019 |
| item | 0.920 | 0.914 | 0.906 | 0.929 | 0.915 |
| state_item | 0.950 | 0.942 | 0.944 | 0.966 | 0.949 |
| item_store (bottom) | 0.984 | 0.984 | 0.991 | 1.032 | 1.004 |

Scaled CRPS of the reconciled joint sample paths, all horizons: total base 0.623, bottom-up 0.601, MinT 0.606, OLS
0.621, WLS 0.609; item_store base = bottom-up 0.631, MinT 0.638, OLS 0.658, WLS 0.642 (full table: `metrics.csv`).
80% coverage of the joint-path intervals is below nominal at every level for every method (0.646–0.759).

Significance (480 comparisons: 5 pairs × 12 levels × 4 horizons × 2 losses; 472 with a defined p-value):
- **MinT vs OLS**: MinT better in 18 of 96 rows, mostly h = 1 and the item / state_item / item_store levels (e.g.
  item_store h = 1 ae_s 0.832 vs 0.886, interval of OLS − MinT [0.045, 0.065]); OLS never better. **MinT vs WLS-struct**:
  MinT better in 6 rows (item, state_item, item_store at h = 1 and 7), WLS never better.
- **MinT vs base (independent)**: MinT better in 4 rows (category h = 14 crps_s; store_department h = 1 crps_s;
  state_item h = 1 ae_s and crps_s); base better in 3 rows (item_store h = 14 ae_s and crps_s, h = 28 crps_s — at the
  bottom MinT moves the base forecasts, bottom-up does not). All other levels/horizons: not distinguishable.
- **MinT vs bottom-up**: MinT better 4 (department and state_department at h = 1, ae_s and crps_s); bottom-up better 7
  (total h = 14 crps_s; store_category h = 14 ae_s and crps_s; store_department h = 14 crps_s; item_store h = 14 ae_s and
  crps_s, h = 28 crps_s).
- **Bottom-up vs base**: bottom-up better 2 (total h = 14 crps_s, store_department h = 14 crps_s); base better 0.
- 436 of 480 rows not distinguishable (8 rows have no p-value: bottom-up and base are identical at the bottom level). On this subset and period, reconciliation's clear effect is **coherence**; the
  accuracy differences between bottom-up, MinT and the independent base forecasts are mostly within noise, and OLS is
  the weakest reconciliation.

### 2.1 Why aggregate intervals must come from the joint distribution (`endpoint_demo.csv`)

Bottom-up, same 56 joint error paths. "endpoints added" = the aggregate's interval formed by summing the children's
marginal quantiles; "joint" = quantiles of the summed joint paths. All horizons:

| level | n | method | coverage 80 | coverage 90 | width_s 80 | is_s 80 | crps_s |
|---|---:|---|---:|---:|---:|---:|---:|
| total | 48 | endpoints added | 1.000 | 1.000 | 20.341 | 20.341 | 1.922 |
| total | 48 | joint | 0.646 | 0.792 | 2.594 | 4.702 | 0.601 |
| state | 144 | endpoints added | 1.000 | 1.000 | 15.886 | 15.886 | 1.519 |
| state | 144 | joint | 0.660 | 0.764 | 2.527 | 4.521 | 0.568 |
| store | 480 | endpoints added | 0.998 | 1.000 | 12.010 | 12.016 | 1.188 |
| store | 480 | joint | 0.702 | 0.804 | 2.535 | 4.585 | 0.576 |
| department | 336 | endpoints added | 1.000 | 1.000 | 14.632 | 14.632 | 1.496 |
| department | 336 | joint | 0.699 | 0.804 | 2.808 | 4.772 | 0.602 |
| item | 4,800 | endpoints added | 0.956 | 0.976 | 5.511 | 6.173 | 0.715 |
| item | 4,800 | joint | 0.727 | 0.825 | 2.446 | 4.449 | 0.553 |

Adding endpoints gives an 80% total interval 7.8 times as wide as the joint one (20.341 vs 2.594 scale units) and
covers 100% of the time: the coverage looks "safe" but the interval score is 4.3 times worse. The joint intervals
under-cover (0.646 at the total): the 56-path empirical error pool from the preceding eight weeks understates
uncertainty in this period. Neither is validated; the demonstration is that endpoint-adding is not a calibration of
the aggregate.

---

## 3. Inner validation for LightGBM (M4, 300 series, 6 outer origins 2016-03 … 2017-06, 3 months apart)

36 settings selected per outer origin by three inner rolling origins inside that origin's training window
(`results.json` `chosen`: every inner cutoff and the last validation date are ≤ the outer origin; tested by
`test_no_inner_fold_sees_data_after_the_outer_origin`). Per-origin selection was feasible (872 s for all 6 origins, run
alongside three other jobs). The same setting won at every origin: lags 1–12, first-difference target, "deeper"
parameters (31 leaves, 300 trees, min 20 per leaf).

| method | MASE h1 | h3 | h6 | h12 | all |
|---|---:|---:|---:|---:|---:|
| LightGBM tuned (inner validation) | 0.505 | 0.711 | 0.880 | 1.035 | 0.783 |
| LightGBM product (fixed `LGBM_PARAMS`, product lags, no transform) | 0.689 | 0.923 | 1.090 | 1.254 | 0.989 |
| seasonal naive | 1.049 | 1.039 | 1.066 | 1.113 | 1.067 |

7,200 points per method. Tuned was better than the product setting at all four horizons (e.g. h = 1 difference −0.184,
interval [−0.223, −0.147]; h = 12 −0.220, interval [−0.221, −0.187], coarse: 6 origins) and better than seasonal naive
at all four. The product setting was better than seasonal naive at h = 1 and 3, not distinguishable at h = 6, and
**worse than seasonal naive at h = 12** (1.254 vs 1.113). The product's LightGBM settings were fixed for weekly
business data, not for M4 monthly; this says the fixed setting transfers poorly, not that it is wrong for its own data.
For reference, AutoETS on the same subset and origins scored MASE 0.685 (foundation run, §4), better than tuned LightGBM
(0.783); that pair was not tested.

---

## 4. Foundation models, zero-shot (M4, 300 series, 6 origins 2016-03 … 2017-06)

Chronos-2: `amazon/chronos-2`, revision `29ec3766d36d6f73f0696f85560a422f50e8498c`, Apache-2.0, model.safetensors sha256
`ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42`, chronos-forecasting 2.0.1, CPU float32, 4 torch
threads, context ≤ 512 observations. Chronos-Bolt-Small: the product's copy, sha256
`06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd`. Inference time over the 6 origins (300 series
each, including one model load): Chronos-2 69.0 s, Chronos-Bolt 12.5 s, the three statistical models together 122.7 s. Bolt is trained on
quantiles 0.1–0.9 only, so CRPS/wQL use the common grid 0.1/0.25/0.5/0.75/0.9 (`crps5_s`) and Bolt has no 90% interval.

| method | MASE all | crps5_s all | coverage 80 | width_s 80 | is_s 80 | coverage 90 |
|---|---:|---:|---:|---:|---:|---:|
| Chronos-2 | 0.642 | 0.463 | 0.819 | 2.058 | 3.129 | 0.913 |
| Chronos-Bolt-Small | 0.681 | 0.498 | 0.833 | 2.365 | 3.400 | — |
| AutoETS (native intervals) | 0.685 | 0.510 | 0.817 | 2.370 | 3.537 | 0.889 |
| seasonal naive | 1.067 | 0.791 | 0.813 | 3.452 | 5.481 | 0.893 |

Tests (32 comparisons): Chronos-2 better than AutoETS on crps_s at all four horizons and on ae_s at h = 3 and 6
(h = 1 and 12 ae_s not distinguishable); better than Chronos-Bolt on both losses at h = 1, 3, 6 (h = 12 not
distinguishable); better than seasonal naive everywhere. Chronos-Bolt vs AutoETS: AutoETS better at h = 1, Bolt better
on crps_s at h = 6, otherwise not distinguishable.

**Training-data overlap.** The Chronos-2 model card (read 2026-11-12) lists its training data as "Subset of Chronos
Datasets (excluding test portion of datasets that overlap with GIFT-Eval)" plus a GIFT-Eval Pretrain subset and
synthetic data. The Chronos Datasets collection has `m4_monthly` and `m5` configurations, and GIFT-Eval Pretrain has
`m5`. Which subsets were used is not stated. These M4 scores may therefore include series the model saw in training;
they are not clean zero-shot evidence. The German manufacturing set was not run with Chronos-2 in P1.

---

## 5. What helped, what did not, what is not distinguishable (development evidence only)

- Helped: reconciliation made every M5 forecast coherent (scaled coherence error 0.153 → 0). MinT-shrink beat OLS
  wherever they differed. Per-origin inner validation improved LightGBM over the fixed product setting by 0.21 MASE on
  M4. Recalibration of over-wide naive intervals on the German set (native naive 80% coverage 0.924) lowered the
  interval score at h ≥ 3. Chronos-2 had the lowest MASE and CRPS on the M4 subset (with the overlap caveat).
- Did not help: the product's pooled log-ratio calibration on M4 (worst interval score; 0.994 / 0.530 coverage on
  low / high volatility series). ACI with γ = 0.05 usually widened intervals more than it improved them. No method
  kept 80% coverage in the German 2020-03 … 2021-06 shock window.
- Not distinguishable: most MinT vs bottom-up vs base accuracy comparisons on M5 (436 of 480 rows); split vs native vs
  product for AutoETS on the German set; LightGBM product vs seasonal naive at h = 6.

## 6. Not done, partial, or unverified in P1

- German manufacturing hierarchy: **skipped**. The values are 2021 = 100 indices per division; they are not additive,
  so no sector → division sum exists to reconcile (PROTOCOL §1.3).
- hierarchicalforecast was not used (its qpsolvers dependency is LGPL-3.0); the own implementation is tested against
  hand-computed OLS/WLS/bottom-up results and the Schäfer–Strimmer formula, not against that package's numbers.
- MinT covariance from out-of-sample 1-step errors (56 daily origins), not in-sample residuals; joint paths use 56
  empirical error vectors only. A larger pool or a parametric path model was not tried.
- M5 base model is a thesis wrapper (seasonal ANA ETS, fitted once on 730 days, run forward without refit), not the
  product's daily ETS. Only one base model was run.
- ACI: one pre-fixed γ (0.05). The capped α_t ≤ 0 intervals (2.5% M4, 8.2% German) change ACI's width materially.
- Calibration models: naive, seasonal naive, AutoETS only; LightGBM and Chronos intervals were not recalibrated.
- Regime split for M5 and for the foundation run: not done.
- Holm-adjusted p-values are in `comparisons.csv` but the verdict rule uses BH, as P1 specified; PROTOCOL §6 had
  pre-registered Holm for the confirmatory family. This must be settled before any `--final` run.
- Subsets: M4 300 of the 13,064 dev-pool series (seed 20261112), M5 100 of 3,049 items. Results on the full sets
  are not known.
