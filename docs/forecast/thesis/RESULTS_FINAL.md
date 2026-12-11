# Final evaluation results (P6)

Written 2026-11-13 after the final runs. Plan: `FINAL_PLAN.md` (committed alone in `bfcbc2d`, 2026-11-13T16:07:23Z,
before the first opening at 16:08:03Z). Every opening: `FINAL_LEDGER.md` (one opening per final config, none
repeated, every run `verify`-passed, code `b596f8c` or later ledger-only commits, `forecast_worker` clean). Every number
below names its run directory under `THESIS_DATA_DIR/runs/`; side-by-side tables are in `final_tables/*.csv`
(`final_analysis.py direction|reference|series`). Development numbers are copied from the development result documents
and run directories named in FINAL_PLAN.md §5.2.

**Read first — what the final blocks can and cannot show.** The reserved blocks hold one origin (German, US, M5
hierarchy), two review cycles (M5 inventory), three origins (M4 inner validation, foundation) or seven origins (M4
calibration). The pre-registered tests are tests across origins; with one or two origins they **cannot be computed**
(FINAL_PLAN.md §4). Every "not distinguishable" printed by a final run with T < 3 is mechanical (p = NaN) and is not
evidence of anything. The final blocks therefore serve as an out-of-sample check of the **direction and size** of the
development findings, with the decision rules fixed in FINAL_PLAN.md §6.

## Disclosure D-1 — the German reserved months were not unseen

Added 2026-11-13, after the final runs and after review, before any German number is quoted. It changes no number and no
decision rule; it says how far the German final block can be trusted as an independent check. `FINAL_PLAN.md` §7.6
and `PROTOCOL.md` §1.3 / §7 already said the German set was "not unseen" (October 2026 product work, and the P5c / v9
holdout); this section states the full overlap and maps it onto each German result. The same note is appended to
`FINAL_LEDGER.md` and listed in `PROTOCOL.md` §7.

**What was seen.** The thesis reserved the last 12 months of the German manufacturing set (24 Eurostat divisions, file
sha256 `70f76646…`, the same file the product runs on): targets **2025-09 … 2026-08**, which is the single scored origin
**2025-07** (gap 1) of every German final run. The product pipeline had been run end to end on that file before the final
plan was committed. Its own holdout is 24 months, horizon 12, gap 1: **two forecast origins, 2024-07 and 2025-07, targets
2024-09 … 2026-08** (`RANGE_CALIBRATION_2026-11-13.md` §1). Its second origin and its 12 targets are exactly the thesis's
German final origin and targets, so the product's forecasts for the reserved months were scored against their actuals, and
looked at, before any final run.

| when | what was inspected on those months | where recorded |
|---|---|---|
| October 2026 | product model selection on "24 test months" of the German set: combo MAE 6.28, MASE 0.750 vs seasonal naive MAE 7.22, MASE 0.845; MSTL MAE 6.71 on the same months | `MODELS_2026-10-22.md`; `PROTOCOL.md` §1.3 (last 24 months scored by product evaluations) |
| 13 Nov, before the final runs (P5b, range policy v7) | selected ETS + Theta + CES: holdout MASE 0.7631 vs seasonal naive 0.8379; 80% range coverage 93.9% pooled, 89.6–97.9% by horizon | `DESIGN_2026-11-13.md` "First end-to-end product run"; `RANGE_CALIBRATION_2026-11-13.md` §1 |
| 13 Nov (P5c diagnosis) | holdout volatility (year-over-year log-change sd 0.055 against 0.083–0.106 in the calibration years), holdout errors against range radii (median 0.32), coverage by origin (0.951 and 0.927) and by target month | `RANGE_CALIBRATION_2026-11-13.md` §1 |
| 13 Nov (policy v8) | the one holdout look under v8: 94.3% of 576 points | same, §5 |
| 13 Nov (policy v9) | out-of-sample record 89.0% of 14,088 past targets (60 forecast dates, targets 2021-09 … 2026-08), over-covers on all 12 horizons; issue-time radii refitted on holdout-period errors | same, §10 |

The 13 Nov documents record dates, not clock times of the runs. Their order against the plan is by commit time (git
log, +01:00): design record 07:18, diagnosis 07:34, v8 end-to-end 08:13, v9 default 16:08, frozen final plan 17:07. The
pre-registrations of the thesis methods were committed earlier than the commits that record the 13 Nov product runs (P1
on 12 Nov, RQ1 §13 `d410cea` 03:59, RQ4 §14 05:25 on 13 Nov) and later than the October product work; when the product
runs themselves were executed is not recorded.

**Which methods are affected, and how.**

| method | fitted, tuned or selected on the reserved months? | what the German final result is |
|---|---|---|
| pre-registered thesis methods: AutoETS, naive, seasonal naive; native, split, ACI and product conformal (P1); LightGBM (4 parameter sets), ridge ARX, real-time indicator variants and placebos (RQ1, C1-DE) | **No.** The harness removes reserved rows before any fit; each German final config differs from its development config only in `name` and `origins.count` (flattened JSON of RQ1, calibration, v8 and v9 compared); every data-driven choice (LightGBM set, residual pools, ACI) is re-made inside the training window at the origin | out of sample in the modelling sense; **not blind**: the researchers had seen product-ensemble results on the same months, and the direction of the German range findings (over-coverage on a calm period) was known before the final plan |
| interval policy v8 (`recency_series`) | development comparison used targets only to 2024-08 (config `origins.last` 2023-07, gap 1, h 12), **but** the diagnosis that motivated v8 and shaped its candidates and qualification rule read the holdout's actuals and errors on 2024-09 … 2026-08 | **not a clean out-of-sample test**; exploratory as well |
| interval policy v9 (`latest_recency`) | development selection used targets only to 2024-08 and §8 says no holdout number chose anything in it, **but** v9 was motivated by the v8 product run (calibration ending 24 months before the data) and by the calm holdout, and the product's v9 record uses targets through 2026-08 | **not a clean out-of-sample test**; exploratory as well; its agreement with the product record (89.0%) is the same months seen twice, not a second confirmation |

**Other reserved blocks.**
- **M4 monthly: not clean, for an earlier reason.** `PROTOCOL.md` §1.2 / §7 and `datasets.py` record that the development
  pool's test values (= the reserved block) were read once in October 2026 product work (also the sealed calibration
  cohorts, which the thesis sample excludes). The 13 Nov German product runs did not touch M4. Whether the final 300 and
  1,000 series overlap the 200 series read in October was not checked.
- **M5 (2016-05-23 … 06-19) and US retail (2025-10 … 2026-09): no record of any read.** No document under `docs/forecast`
  reports a product or development run on either reserved period; none of the 45 non-final run directories has
  `reserved.opened` true; the machine ledger holds exactly the 16 final records; the one October US attempt did not run
  (FRED maintenance, Census HTTP 500, `DRIVERS_REAL_DATA_2026-10-22.md`). Absence of a record is not proof: the product
  code was not audited for reads of these two periods.

### What this does and does not weaken

It weakens:
- the German final block as an **independent, blind check**: it may not be called unseen, and "replicated" for a German
  result means "consistent with what had already been seen on those months", not out-of-sample confirmation;
- the German v8 and v9 final rows as evidence for those policies: they are exploratory **and** not clean, and may not be
  cited as validation; the paragraph that said v9's German coverage "agrees with" the product record is the same months
  twice;
- the German range finding (c) in the RQ2 section: that ranges over-cover on this calm period was known beforehand.

It does not weaken:
- the numbers themselves, the 16 once-only openings, the ledger and the `verify` results, or any development result;
- the statement that no thesis method was fitted on the reserved months (harness rule and config comparison above);
- the M5 and US final blocks (no record of any read), RQ3 (M5), or RQ4 (no reserved period);
- the main limit, which is structural and independent of this overlap: one origin per block, so the pre-registered tests
  could not be computed on any reserved block.

The product ensemble (the model behind the homepage's "8.9% lower error", backtest MASE 0.7884 vs 0.8655, backtest origins
2018-07 … 2019-06) is **not** in the German final tables of this document: those score AutoETS, LightGBM and ARX.
No document reports the ensemble on the reserved 12 months alone; its holdout figures cover 24 months and are on the
product's first-difference MASE scale, which is not the thesis's seasonal scale, so 0.8379 (product, 24 months) and
0.784 (thesis, reserved 12 months) are not comparable.

## Summary

German rows of this table: see Disclosure D-1 above.

| RQ | confirmatory (pre-registered) | testable on the final block? | final vs development (rule of FINAL_PLAN.md §6) |
|---|---|---|---|
| RQ1 DE | real-time indicators vs history, Holm over 4 | no (1 origin) | consistent with development (4/4 horizons inside the single-origin range); signs mixed (2/4 as in development); German months not unseen (D-1) |
| RQ1 US | same | no | consistent with development; development was not distinguishable |
| RQ1 US text | text vs indicators | no | consistent with development; not distinguishable in development |
| RQ2 | none pre-registered | (exploratory) | M4 native-best and tuned-LightGBM gain replicate in direction; product method better in 2 naive h = 12 rows; German recalibration toward nominal but from above (German months not unseen, D-1); MinT ≥ OLS replicates, MinT vs WLS does not; Chronos-2 lowest error replicates |
| RQ3 | 15-pair `base_all`, Holm | no (2 cycles) | direction replicated: 14/15 signs and all three headline orderings |
| RQ4 | v1 McNemar template vs AI | (no reserved period) | restated: rejects (template better); ≈ 99% of v1 flags were false alarms |

Openings: 16 configs, 16 openings, 0 re-runs, 0 crashes, total wall ≈ 3,990 s (`FINAL_LEDGER.md`).

## RQ1 — external information under real publication delay

Runs: `rq1_indicators_de_final-668d43b363a0` (24 divisions, origin 2025-07, gap 1, targets 2025-09 … 2026-08, 96
points per method), `rq1_indicators_us_final-a2a2b42e215d` (13 series, origin 2025-07, gap 2, targets 2025-10 …
2026-09, 52 points), `rq1_text_us_final-6ba6a6d7ce73` (same, 52 points).

### Confirmatory table (as pre-registered; the test cannot be computed on one origin)

> **Disclosure D-1 applies to every C1-DE row and to the German rows of every table in this RQ1 section:** the German reserved months had been seen in product work (origin 2025-07 and its 12 targets are the product holdout's second origin); the thesis methods were not fitted on them.

d = mean ae_s(A) − ae_s(B); negative favours A. Development: `RESULTS_RQ1_DEV.md` §3 / §6.

| hypothesis | h | dev mean d [95% CI] | dev Holm p | dev decision | final mean d | final CI / raw p / Holm p | final decision |
|---|---:|---|---:|---|---:|---|---|
| C1-DE real-time vs history | 1 | +0.143 [+0.050, +0.256] | 0.031 | history better | **+0.101** | not computable (T = 1) | not testable |
| | 3 | +0.158 [+0.060, +0.263] | 0.0133 | history better | **−0.094** | not computable | not testable |
| | 6 | +0.132 [+0.047, +0.233] | 0.031 | history better | **−0.151** | not computable | not testable |
| | 12 | +0.187 [+0.056, +0.331] | 0.031 | history better | **+0.155** | not computable | not testable |
| C1-US real-time vs history | 1 | −0.061 [−0.283, +0.152] | 1 | n.d. | −0.005 | not computable | not testable |
| | 3 | −0.006 [−0.111, +0.086] | 1 | n.d. | −0.165 | not computable | not testable |
| | 6 | +0.216 [−0.026, +0.561] | 0.791 | n.d. | −0.008 | not computable | not testable |
| | 12 | +0.316 [−0.028, +0.658] | 0.791 | n.d. | −0.088 | not computable | not testable |
| C1-TXT-US text + indicators vs indicators | 1 | −0.110 [−0.516, +0.219] | 1 | n.d. | −0.243 | not computable | not testable |
| | 3 | +0.380 [−0.176, +1.078] | 1 | n.d. | −0.059 | not computable | not testable |
| | 6 | −0.156 [−0.394, +0.053] | 1 | n.d. | +0.132 | not computable | not testable |
| | 12 | +0.055 [−0.222, +0.593] | 1 | n.d. | +0.052 | not computable | not testable |

### Decision rule of FINAL_PLAN.md §6 (position among development single-origin differences)

`final_tables/rq1_{de,us,text_us}_reference.csv`: percentile of the final d among the development run's single-origin
means (58 DE, 35 US, 19 text origins), and whether it lies inside their 5–95% range.

| set | h1 | h3 | h6 | h12 | classification |
|---|---|---|---|---|---|
| DE | 57th, inside | 22nd, inside | 17th, inside | 57th, inside | **consistent with development** (4 of 4 inside) |
| US | 43rd, inside | 14th, inside | 43rd, inside | 37th, inside | **consistent with development** |
| US text | 21st, inside | 58th, inside | 74th, inside | 58th, inside | **consistent with development** |

Did the development finding replicate? **Not testable, and not contradicted.** The German development finding
(history better at every horizon, Holm-significant) points the same way on the final block at h = 1 and 12 and the
opposite way at h = 3 and 6; all four values sit inside the range that single development origins produced (where
38–43% of single origins already pointed against the pooled result). The sign pattern alone is "mixed" (2 of 4).
Under the pre-stated rule the thesis keeps the development confirmatory result for RQ1 (German: indicators made the
tuned LightGBM worse; US and text: not distinguishable) and states that the final block could not test it.

### MASE on the final block (all horizons and per horizon; exploratory, one origin)

> German rows: Disclosure D-1 (months already seen in product work). The product's own ensemble is not in this table; the homepage's "8.9% lower error" is that ensemble's backtest figure, a different model and evaluation.

| set | method | h1 | h3 | h6 | h12 | all | skill vs snaive (all) |
|---|---|---:|---:|---:|---:|---:|---:|
| DE | LightGBM history | 0.631 | 0.875 | 0.761 | 1.038 | 0.826 | −0.054 |
| DE | LightGBM + real-time | 0.732 | 0.781 | 0.610 | 1.193 | 0.829 | −0.058 |
| DE | LightGBM + oracle | 0.647 | 0.998 | 0.595 | 0.955 | 0.799 | −0.019 |
| DE | ARX history | 0.642 | 1.100 | 0.807 | 1.072 | 0.905 | −0.155 |
| DE | ARX + real-time | 0.640 | 0.768 | 0.722 | 1.035 | 0.792 | −0.010 |
| DE | seasonal naive | 0.907 | 0.812 | 0.576 | 0.841 | 0.784 | 0 |
| US | LightGBM history | 1.120 | 1.654 | 1.321 | 1.316 | 1.353 | −0.031 |
| US | LightGBM + real-time | 1.115 | 1.489 | 1.313 | 1.228 | 1.286 | +0.020 |
| US | LightGBM + oracle | 1.069 | 1.446 | 1.436 | 1.224 | 1.294 | +0.014 |
| US | ARX history | 1.094 | 2.066 | 0.955 | 1.042 | 1.289 | +0.018 |
| US | ARX + real-time | 1.488 | 2.901 | 1.978 | 2.241 | 2.152 | −0.640 |
| US | seasonal naive | 0.940 | 1.214 | 1.009 | 2.086 | 1.312 | 0 |
| US text | LightGBM history | 1.071 | 1.436 | 1.464 | 1.492 | 1.366 | −0.041 |
| US text | LightGBM + indicators | 1.227 | 1.464 | 1.579 | 1.398 | 1.417 | −0.080 |
| US text | LightGBM + indicators + text | 0.984 | 1.405 | 1.711 | 1.450 | 1.388 | −0.058 |

(The text run trains from 2018 only, so its LightGBM rows differ from the indicator run's.) On the German final block
no LightGBM or ARX variant beat seasonal naive over all horizons (seasonal naive 0.784).

### Exploratory
- **Placebo rule (§13.4)** cannot pass: condition (i) needs a confirmatory win. Descriptively (`results.json`
  `placebo_summary`, all horizons): DE LightGBM real-time 0.829 vs 10 placebo draws 0.769 / 0.881 / 1.101 (min / median /
  max), 4 of 10 draws at or below it; US LightGBM real-time 1.286 vs placebos 1.238 / 1.335 / 1.531, 3 of 10 at or below;
  US text 1.388 vs 5 shuffled-text draws 1.301 / 1.328 / 1.531, 4 of 5 at or below.
- **Across-series Wilcoxon** (`final_tables/rq1_*_series.csv`; not a decision input, FINAL_PLAN.md §5.1): no horizon
  rejects after BH on any set (smallest BH p: DE h6 0.211, US h3 0.679, text h1 0.509).
- **Leaky oracle**: DE LightGBM oracle 0.799 vs history 0.826; US 1.294 vs 1.353 — one origin, not tested.

## RQ2 — calibration and reconciliation (no confirmatory family; §12.6 rule, exploratory)

No confirmatory family exists for RQ2 (FINAL_PLAN.md §3); every row below is exploratory, with the pre-stated §12.6
verdict (BH over the run AND a bootstrap interval excluding 0) printed beside it. Development numbers: `RESULTS_RQ2_DEV.md`.

### Calibration, M4 monthly (300 series, 7 scored origins 2018-06 … 2018-12, `rq2_calibration_m4_monthly_final-17dc32c5f7fd`)

All horizons, 8,400 scored points per method (dev: 43,200 over 12 origins, `rq2_calibration_m4_monthly-52dbcbeaa9be`):

| model | method | cov 50 | cov 80 | cov 90 | width_s 80 | is_s 80 | crps_s | dev cov 80 / is_s 80 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| AutoETS | native | 0.561 | 0.814 | 0.891 | 2.370 | **3.388** | **0.414** | 0.821 / 3.465 |
| AutoETS | split | 0.489 | 0.797 | 0.903 | 2.046 | 3.496 | 0.420 | 0.815 / 3.667 |
| AutoETS | ACI | 0.485 | 0.833 | 0.929 | 2.916 | 3.921 | 0.447 | 0.842 / 4.275 |
| AutoETS | product | 0.495 | 0.800 | 0.902 | 3.701 | 5.131 | 0.535 | 0.818 / 5.382 |
| naive | native | 0.625 | 0.835 | 0.897 | 4.240 | 5.539 | 0.636 | 0.841 / 5.661 |
| naive | split | 0.510 | 0.806 | 0.908 | 2.756 | 5.139 | 0.602 | 0.805 / 5.433 |
| naive | product | 0.503 | 0.802 | 0.905 | 4.733 | 6.869 | 0.723 | 0.817 / 7.245 |
| seasonal naive | native | 0.532 | 0.805 | 0.891 | 3.464 | 5.179 | 0.644 | 0.815 / 5.421 |
| seasonal naive | split | 0.497 | 0.800 | 0.913 | 3.257 | 5.087 | 0.637 | 0.810 / 5.392 |
| seasonal naive | product | 0.486 | 0.798 | 0.907 | 5.457 | 7.340 | 0.795 | 0.822 / 7.894 |

AutoETS volatility terciles (80% coverage / is_s 80): product low 0.982 / 5.165, high **0.496** / 5.512 (dev 0.994 / 0.530);
split low 0.885, high 0.675 (dev 0.902 / 0.689); native low 0.795, high 0.814.

Pre-stated findings (FINAL_PLAN.md §6):
- (a) **AutoETS native better than split, ACI and product on is_s_80: replicated in direction** at h = 1, 3, 6
  (native − split +0.275, +0.221, +0.104; §12.6 "native better" at all three, as in development). At h = 12 the sign
  flips (split − native −0.166, ACI − native −0.174) on a degenerate interval (block 12 > 7 origins); development
  h = 12 was not distinguishable. 40 of 48 AutoETS all-series rows keep the development sign.
- (b) **"The product pooled method was never better" is not exactly replicated:** on the all-series rows it is better
  than native for **naive at h = 12** on both losses (is_s_80 −0.649, crps_s −0.061; degenerate h = 12 interval; dev
  not distinguishable); every other all-series comparison involving product (70 rows) has product worse or not
  distinguishable. Its pooled coverage again hides the regime split (0.982 low / 0.496 high volatility).
- Verdict counts (288 rows incl. terciles): native better 70, split 70, ACI 56, product 4, not distinguishable 88; 247
  of 288 rows keep the development sign. With 7 origins and overlapping h > 1 errors the h = 6/12 tests are weak.

### Calibration, German manufacturing (24 divisions, 1 scored origin 2025-07, `rq2_calibration_de_manufacturing_final-dfaf8177c9c0`)

> **Disclosure D-1:** these months were already seen in product work, including product range coverage on them (93.9% pooled, over-covering). The methods here (AutoETS, native, split, ACI, product pooled) were not fitted on them, but the direction of the coverage result was known before the final plan; read (c) as consistency with what had been seen, not as a blind replication.

96 points per method (24 series × 4 horizons), all one forecast path per series; no target falls in the calm or shock
windows (regime "other" only). AutoETS, all horizons:

| method | cov 50 | cov 80 | cov 90 | width_s 80 | is_s 80 | crps_s | dev cov 80 / is_s 80 |
|---|---:|---:|---:|---:|---:|---:|---|
| native | 0.573 | **0.917** | 0.948 | 2.862 | 3.869 | 0.486 | 0.692 / 5.940 |
| split | 0.479 | 0.823 | 0.927 | 2.479 | 3.821 | 0.484 | 0.761 / 5.949 |
| ACI | 0.448 | 0.823 | 0.906 | 2.375 | 3.732 | 0.479 | 0.832 / 7.098 |
| product | 0.479 | 0.812 | 0.938 | 2.529 | 3.716 | 0.477 | 0.766 / 5.951 |

- (c) **Recalibration moved AutoETS 80% coverage toward nominal again, but from the other side:** in development
  native under-covered (0.692) and recalibration raised it; on the final block native **over**-covers (0.917) and split,
  ACI and product bring it down to 0.823 / 0.823 / 0.812. "Toward nominal" replicates; "up" does not. All 144 final
  comparisons are not distinguishable (T = 1: not testable); 79 of 144 keep the development sign.
- On this block AutoETS (MASE 0.819) is less accurate than seasonal naive (0.784); development: 1.162 vs 1.560.
- ACI capped 123 of its intervals at α_t ≤ 0. The residual pool at the scored origin is 12 (h = 12) to 23 (h = 1)
  origins (FINAL_PLAN.md §7.10).

### Reconciliation, M5 (100 items, 1,554 nodes, 1 origin 2016-05-22, targets 05-23 … 06-19, `rq2_hierarchy_m5_final-847219da2684`)

- (d) **Coherence replicated:** scaled coherence error base 0.131 (max gap 47.2 units; dev 0.153), bottom-up, OLS,
  WLS-struct and MinT 0.0. **MinT not worse than OLS: replicated in direction** — OLS has the lower loss in 22 of 96
  level × horizon × loss rows (dev 10 of 96). Not replicated: MinT vs WLS-struct — WLS-struct lower in 66 of 96 rows on
  the final block (dev 34 of 96). All 480 final comparisons are untestable (T = 1); 298 of 480 keep the development sign.
  MinT λ 0.908 (dev 0.829–0.903).
- MASE, all horizons, total / item_store: base 1.434 / 1.028, bottom-up 1.278 / 1.028, MinT 1.253 / 1.041, OLS 1.316 /
  1.079, WLS 1.215 / 1.048 (dev total 1.108 / 1.063 / 1.083 / 1.108 / 1.090).
- Endpoint adding vs joint paths (`endpoint_demo.csv`): at the state level the added endpoints give width_s_80 15.916 vs
  2.472 joint, coverage 1.000 vs 0.500 — the development demonstration holds; joint intervals under-cover (80% coverage
  0.50–0.75 by level).

### Inner validation, LightGBM (M4 300, origins 2018-06/-09/-12, `rq2_inner_validation_final-7ff612ee8eed`)

| method | h1 | h3 | h6 | h12 | all | dev all |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM tuned (inner validation) | 0.507 | 0.680 | 0.907 | 1.030 | **0.781** | 0.783 |
| LightGBM product setting | 0.691 | 0.896 | 1.152 | 1.282 | 1.005 | 0.989 |
| seasonal naive | 1.106 | 1.087 | 1.068 | 1.071 | 1.083 | 1.067 |

- (e) **Tuned lower than the product setting at all four horizons: replicated in direction** (−0.184, −0.216, −0.245,
  −0.252; §12.6 "tuned better" at h = 1 and 3, not distinguishable at h = 6 and 12 with 3 origins). The all-horizon MASE
  falls from 1.005 to 0.781, **22.3% lower** (development: 0.989 → 0.783, 20.8%, the homepage's "21% lower error"). The
  inner procedure chose the same setting at all three origins as in development (lags 1–12, first difference,
  "deeper"). The product setting again loses to seasonal naive at h = 12 (1.282 vs 1.071).

### Foundation models (M4 300, 3 origins, `rq2_foundation_final-984c8046debb`)

All horizons: Chronos-2 MASE **0.655**, crps5_s **0.464**, 80% coverage 0.783; Chronos-Bolt 0.696 / 0.500 / 0.810;
AutoETS 0.693 / 0.506 / 0.802; seasonal naive 1.083 / 0.787 / 0.800 (dev Chronos-2 0.642 / 0.463).
- (f) **Chronos-2 lowest MASE and CRPS: replicated** (lower than AutoETS and Chronos-Bolt at every horizon on both
  losses; §12.6 "better" vs AutoETS at h = 1 crps and h = 3 both losses). 30 of 32 rows keep the development sign.
  Training-data overlap caveat unchanged: M4 is in Chronos' training collections.

### Exploratory: post-hoc interval policies v8 and v9 (designed after P1; nothing is re-selected here)

> **Disclosure D-1: the German rows below (v8 and v9) are NOT a clean out-of-sample test.** Both policies were designed after inspecting product results on a holdout that contains the reserved months (diagnosis of 13 Nov and the v8 and v9 product runs); only their development comparisons were limited to targets up to 2024-08. They are exploratory *and* contaminated, and may not be cited as validation of either policy. The M4 rows are not affected by the German product runs (the M4 reserved block was read once in October 2026, `PROTOCOL.md` §1.2).

AutoETS, all horizons; is_s 80 relative to the reference named (development values in brackets,
`RANGE_CALIBRATION_2026-11-13.md` §4 and §9).

| set | run | candidate | cov 80 | width_s 80 | is_s 80 | relative is_s 80 |
|---|---|---|---:|---:|---:|---|
| M4 | `rq2_calibration_v8_m4_monthly_final-e7f908aabbae` (7 origins) | v8 `recency_series` | 0.819 (0.820) | 2.341 | 3.202 | 1.011 vs v7 (1.007) |
| M4 | same | v7 `v7_split_series` | 0.794 (0.798) | 2.181 | 3.167 | 1 |
| German (D-1) | `rq2_calibration_v8_de_manufacturing_final-55601e343fb1` (1 origin) | v8 `recency_series` | 0.854 (0.783) | 2.772 | 3.895 | 1.006 vs v7 (0.983) |
| German (D-1) | same | v7 `v7_split_series` | 0.854 (0.730) | 2.770 | 3.871 | 1 |
| M4 | `rq2_calibration_v9_m4_monthly_final-4a9406bbca59` (7 origins) | v9 `latest_recency` | 0.811 (0.829) | 2.370 | 3.314 | 0.976 vs v8_issued (0.908) |
| M4 | same | `v8_issued` | 0.800 (0.855) | 2.324 | 3.396 | 1 |
| German (D-1) | `rq2_calibration_v9_de_manufacturing_final-26f86838fd49` (1 origin) | v9 `latest_recency` | **0.885** (0.788) | 3.151 | 4.010 | 0.766 vs v8_issued (0.936) |
| German (D-1) | same | `v8_issued` | **0.979** (0.710) | 4.526 | 5.234 | 1 |

- v8's development gain over v7 (relative is_s 0.995 averaged) is **not seen** on the final blocks (1.011, 1.006).
- v9 (`latest_recency`) again scores better than the 24-period-stale `v8_issued` on both sets (0.976, 0.766), the
  direction of the development selection. Its 80% coverage is inside the pre-stated v9 band [0.77, 0.83] on M4 (0.811)
  but **outside it on the German block (0.885, over-covering)**; `v8_issued` over-covers far more there (0.979). This
  agrees with the product's own out-of-sample record for v9 on the German set (over-covers; "held 89.0% of 14,088 past
  targets", a product run whose targets include these months). That agreement is not independent: it is the same months
  seen twice (D-1), and it is not a new finding about v9.
- Several reference arms beat `latest_recency` on the German block (native 0.739, ACI γ 0.05 0.723 relative is_s);
  with one origin this is not evidence for any of them.

### Robustness: M4 calibration on 1,000 series

`rq2_calibration_m4_monthly_n1000_final-c7b3ebffbab4` (pre-stated in FINAL_PLAN.md; 1,000 series, same seed, 7 scored
origins, 28,000 points per method). AutoETS, all horizons: native cov 80 0.803 / is_s 80 **3.730**, split 0.782 / 3.912,
ACI 0.814 / 4.459, product 0.797 / 5.607; product's tercile split 0.985 (low) / 0.488 (high). Same reading as the
300-series run: native better than split and product at h = 1 and 3 (and product at 6 and 12), the sign turning at
h = 12 for split and ACI vs native; product better in 1 all-series row (naive, h = 12, crps_s). 258 of 288 rows keep the
development sign.

## RQ3 — inventory cost under the same operating assumptions

Run `rq3_inventory_m5_final-70cd6373d700`: decisions 2016-05-23 and 2016-05-30, simulated days 2016-05-23 … 06-05
(14), look-ahead to 06-19, 300 item-stores drawn by the P3a rule at training start 2014-03-10 (855 eligible; **153 of
the 300 are also in P3a's set**), LightGBM chosen by inner validation: lags weekly, log1p, shallow (as in every
development window). Stockout robustness rule flags 12 items (288 kept). Conservation error 0.0.

### Confirmatory family C3 (`base_all`, ratio 10, L 7; total cost A − B over 300 items)

Final intervals are degenerate (2 cycles → one bootstrap block) and DM is not computable; every final verdict is
mechanically "not distinguishable". Development: `rq3_inventory_m5-52a2d124113f`.

| A | B | dev A − B | dev Holm p | dev decision | final A − B | final decision | same sign |
|---|---|---:|---:|---|---:|---|---|
| point·ets | point·snaive | −42,052 | 0.0057 | A lower | −486 | not testable | yes |
| point·lgbm | point·snaive | −86,440 | 0.00018 | A lower | −4,375 | not testable | yes |
| point·lgbm | point·ets | −44,388 | 2.5e-06 | A lower | −3,889 | not testable | yes |
| quantile·ets | quantile·snaive | −67,138 | 0.00037 | A lower | −2,652 | not testable | yes |
| quantile·lgbm | quantile·snaive | −74,465 | 0.00018 | A lower | −3,617 | not testable | yes |
| quantile·lgbm | quantile·ets | −7,327 | 0.00073 | A lower | −965 | not testable | yes |
| quantile·snaive | point·snaive | +111,141 | 7.8e-07 | B lower | +7,054 | not testable | yes |
| quantile·ets | point·ets | +86,055 | 2.3e-05 | B lower | +4,888 | not testable | yes |
| quantile·lgbm | point·lgbm | +123,116 | 3.2e-06 | B lower | +7,812 | not testable | yes |
| point·snaive | fixed rule | −90,940 | 8.9e-07 | A lower | −13,756 | not testable | yes |
| point·ets | fixed rule | −132,992 | 5.0e-05 | A lower | −14,242 | not testable | yes |
| point·lgbm | fixed rule | −177,380 | 8.8e-06 | A lower | −18,131 | not testable | yes |
| quantile·snaive | fixed rule | +20,201 | 0.060 | n.d. | **−6,702** | not testable | **no** |
| quantile·ets | fixed rule | −46,937 | 0.0057 | A lower | −9,354 | not testable | yes |
| quantile·lgbm | fixed rule | −54,264 | 0.003 | A lower | −10,319 | not testable | yes |

(The development run covers 12 cycles, the final 2, so totals differ in scale.) Decision rule (FINAL_PLAN.md §6):
**14 of 15 pairs keep their sign** and all three headline orderings hold on the final block — (i) within each policy
lgbm < ets < snaive (point 44,436 < 48,325 < 48,811; quantile 52,248 < 53,213 < 55,865), (ii) point < quantile for every
source, (iii) every point policy < fixed rule (62,567) — so the development direction is **replicated**; it is **not
tested**. The one sign change is the pair that was already "not distinguishable" in development (quantile·snaive vs
fixed rule). The robustness variant (288 items) gives the same 14 of 15.

Base-setting totals on the final block (ratio 10, L 7, 300 items): fixed rule 62,567; point snaive 48,811 / ets 48,325 /
lgbm 44,436; quantile 55,865 / 53,213 / 52,248; oracle (reference, reads the future) 38,767. Window accuracy at the two
decisions (600 points per source): MASE ets 0.474, lgbm 0.613, snaive 0.662; scaled bias −0.048 / −0.070 / −0.008;
share of outcomes ≤ q_τ 0.818 / 0.842 / 0.883 (τ = 0.909). As in development, the cheapest forecast source is not the
most accurate one (ets has the lowest window MASE, lgbm the cheapest point policy).

### Exploratory (post-hoc and P3b kinds, final block)
- `quantile_cycle` (post-hoc, τ = p/(p+hR)) vs point: snaive −3,408, ets −3,760 (both lower, as in development),
  lgbm −374 (development: +4,667, point lower) — sign reversed for lgbm; vs quantile: lower by 8,186–10,462 for all three
  (as in development).
- Capacity (`rq3_capacity_m5_final-6b8b56408e63`, level 1.5): capacity raises every policy's cost (+350 point·lgbm to
  +2,515 fixed rule), 10 of 10 signs as in development; 14 of 15 base pairs keep their sign at capacity 1.5 (the change:
  quantile·snaive vs fixed, as above).
- All constraints (`rq3_constrained_m5_final-4d0e4b40d9ca`): deployable totals span 42,011–47,138 under "all" (none:
  44,062–62,567), the compression seen in development; constraints-vs-none signs 9 of 10 as in development (change:
  q_cycle·lgbm); base pairs under "all" 9 of 15 signs as in development, where 14 of 15 were already not distinguishable.

## RQ4 — report accuracy and workflow reliability (restated; no reserved period)

Nothing was re-run: RQ4 has no time-series final period (FINAL_PLAN.md §4). From `RESULTS_RQ4_DEV.md`:
- **C4 (confirmatory, v1 checker, exact McNemar):** template 72/72 pass; Sonnet 5.5 9/72, McNemar 63 : 0 discordant,
  p = 2.2e-19 (`rq4_ai_sonnet_replay_v1`); Haiku 5.5 5/72, 67 : 0, p = 1.4e-20 (`rq4_ai_haiku_replay_v1`; this arm was
  added after §14.4, which named one paid arm). Decision: rejects, template better. **But** a hand audit of 267 of the
  694 v1 flags found 264 false alarms (98.9%, Wilson 96.7–99.6%), so the size of this result is an artefact of the
  instrument; it is reported as the pre-registered output, not as "the AI was wrong in 63 of 72 reports".
- Exploratory (rule set v3, post-hoc §14.7): Sonnet 72/72 vs template 72/72 (p = 1.0); Haiku 69/72 (p = 0.25). Not
  evidence of equality; v3 misses error types (≥ 6 of 72 Haiku reports hold a verified real error v3 passes).
- RQ4(b): 4,200 seeded fault trials, 0 unapproved writes, 0 lost writes, duplicates only in the opt-in probe of a target
  without a unique key (`rq4_faults-f7f82e7543c0`; after the P5a fixes `rq4_faults-f7f82e7543c0-p4b-fixture`).
- Human rating: **not collected**. Audit: one rater.

## What the thesis can claim

One page per the plan: what each RQ may claim after the final evaluation, and its limits.

**RQ1 — external information.** Claim (development, pre-registered, Holm): adding Bundesbank real-time indicators to
the tuned LightGBM made German manufacturing forecasts worse at all four horizons; on US retail, indicators and news
text were not distinguishable from history; no indicator set passed the placebo rule. The final 12-month blocks
**could not test** this (one origin each); the final differences lie inside the range of single development origins at
every horizon on all three sets (classified "consistent with development"), and their signs are mixed on the German set
(2 of 4 horizons as in development). The thesis may not say the finding was confirmed out of sample.
Limits: one feature design; German targets have no vintages; GDELT is one snapshot and German text could not run; 24
and 13 series; the German reserved months were seen in earlier product work (Disclosure D-1: the thesis methods were not
fitted on them, but the German final block is not blind).

**RQ2 — calibration and reconciliation.** Claims (exploratory throughout; no confirmatory family was pre-registered):
on M4, AutoETS's own intervals scored best and the product's earlier pooled log-ratio method was worst while hiding a
0.98 / 0.50 coverage split by volatility — replicated in direction on the final block (with one exception at h = 12 for
naive); recalibration moves German AutoETS coverage toward 80% (from below in development, from above on the final
block); reconciliation makes M5 forecasts exactly coherent, MinT is not worse than OLS (replicated) but its edge over
WLS-struct did not replicate; per-origin inner validation lowers LightGBM's MASE by about a fifth (20.8% development,
22.3% final); Chronos-2 had the lowest M4 error (replicated, training-overlap caveat). Limits: 300 of 13,064 M4
series and 100 of 3,049 M5 items; 1–7 final origins; AutoETS stands in for the product ensemble; M4 and German reserved
blocks were seen before (D-1); M4/M5 are in Chronos' training data. The German v8 and v9 final results are exploratory
and **not a clean out-of-sample test** (the policies were designed after inspecting product results on a holdout that
contains the reserved months); the thesis may not cite them as validation of either policy.

**RQ3 — inventory and capacity cost.** Claim (development, pre-registered `base_all`, Holm; replicated across four
development windows): under the stated costs the point policy beats the pre-specified quantile policy and the fixed
rule, and within a policy LightGBM < AutoETS < seasonal naive in cost — an ordering that follows volume-weighted
under-forecasting, not accuracy. The final block (two review cycles, 153 of 300 items shared with P3a) **could not test**
it; 14 of 15 pairs and all three headline orderings point the same way. Limits: simulated costs on **stated inputs**
(holding 1 per unit-day, shortage 10, order 5, lead 7, review 7), censored M5 sales used as demand, one 14-day final
window, item-store level only, constraints and capacity exploratory.

**RQ4 — reports and workflow.** Claims (restated; no reserved period): the pre-registered v1 comparison rejects in the
template's favour, but 98.9% of the audited checker flags were false alarms, so the automatic checker cannot measure
free-prose accuracy; a human rating is needed and was **not collected**; the audit has one rater. In 4,200 seeded fault
trials on the real approval → execution code, no unapproved and no lost write occurred.

**Across all RQs.** One reserved block per dataset, sized to one horizon cycle, so the final evaluation is a direction
check, not a test; the German block was not unseen (Disclosure D-1: the product's own holdout contains it), and M4's was
read once in October 2026; public benchmark data (M4, M5) are in foundation-model training sets; subsets, not full sets; all
costs simulated with stated inputs; AI human rating not collected.
