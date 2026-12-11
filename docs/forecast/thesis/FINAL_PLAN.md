# Thesis P6: frozen final evaluation plan

Written 2026-11-13, **before any run touched a reserved period**. At the time of writing
`THESIS_DATA_DIR/FINAL_EVALUATION_OPENINGS.jsonl` does not exist and no run directory has `reserved.opened = true`.
This file is committed alone; the final runs start only after that commit. Nothing in it is changed after the first
final run; anything learned later goes into `RESULTS_FINAL.md` and the ledger, never back into this plan.

Code state frozen for the final runs: commit `68a0ba4` (it adds the final configs (`forecast_worker/experiments/configs/final_*.json`)
and `docs/forecast/thesis/final_analysis.py`; the rq1 fix is `31f9f71`), directly before this plan's commit. The worker venv is
`<VENV>` (Python 3.12.13; versions are recorded in every manifest).

## 1. What "final" means here

The harness (`harness.run`) refuses any target in a reserved block unless `--final` is passed. With `--final` it first
writes `final_evaluation_opened.json` (UTC time, dataset, reserved rule, config hash, git commit, own sha256) and
appends the same record to `THESIS_DATA_DIR/FINAL_EVALUATION_OPENINGS.jsonl`, keeps the reserved rows, and places the
**last** origin so that its longest horizon ends on the last period of the data (`place_origins`, end = data end).
Earlier origins step back from it by the configured spacing.

Derivation rule (one rule for every config): the final config is the development config with

1. a new `name` (`<dev name>_final`, so no development run directory can be overwritten), and
2. `origins.count` set so that **every scored origin's targets lie inside the reserved block** and no scored target
   lies before it: scored origins = those with origin + gap + 1 ≥ first reserved period and origin + gap + max
   horizon ≤ last period, at the development spacing; warm-up origins (calibration kinds) keep the development
   `warmup_origins` and are placed before them (their residuals are calibration history, never scored);
3. `origins.last` removed where the development config pinned it (v8/v9 German: it was pinned to 2023-07 to keep the
   development targets clear of the product holdout; the final period is defined by the harness rule instead);
4. for the two exploratory P3b kinds, `params.windows.count` 4 → 1 (the reserved block holds one window; earlier
   windows would be development data);
5. for the one pre-stated robustness run, `dataset.subset.n_series` 300 → 1,000;
6. the free-text `_caveat` of the RQ3 configs says "FINAL evaluation" instead of "Development period only".

**Every other parameter is identical to the development config** (models, horizons, gap, spacing, seeds, subsets and
their seeds, warm-up, windows, γ, pools, training windows, parameter grids, inner-validation settings, bootstrap size,
costs, constraint rules). The table lists the changed keys; the counts of identical flattened keys were checked by
script (`json` flatten of both files, see the P6 commit).

Hyper-parameters are **not** carried over from any development output file. Every data-driven choice is re-made by the
pre-registered procedure on data available at that origin, exactly as in development: RQ1's LightGBM parameter set per
origin × horizon × variant on the last 12 label months inside the training rows (§13.3); RQ2 inner validation per outer
origin inside its training window (§12.7); RQ3's LightGBM grid by inner validation at the window's first cutoff
(P3a); the M5 base ETS fitted once on the 730 days before the first base origin; MinT shrinkage from the 56 latest
observed joint errors; every calibration method from residuals published by the origin (R17); v9's `rolling_tuned` /
`aci_tuned` choices by their inner prequential scores.

### 1.1 Final configs

| final config | from (development) | role | changed (everything else identical) | origins | scored origins | scored targets |
|---|---|---|---|---|---|---|
| `final_rq1_indicators_de.json` | `rq1_indicators_de.json` | confirmatory (RQ1 §13.4) | name; origins.count 58 → 1 | 1 (2025-07) | 1 (2025-07) | 2025-09 … 2026-08 |
| `final_rq1_indicators_us.json` | `rq1_indicators_us.json` | confirmatory (RQ1 §13.4) | name; origins.count 35 → 1 | 1 (2025-07) | 1 (2025-07) | 2025-10 … 2026-09 |
| `final_rq1_text_us.json` | `rq1_text_us.json` | confirmatory (RQ1 §13.4, text) | name; origins.count 19 → 1 | 1 (2025-07) | 1 (2025-07) | 2025-10 … 2026-09 |
| `final_rq2_calibration_m4_monthly.json` | `rq2_calibration_m4_monthly.json` | RQ2, §12.6 rule (no confirmatory family) | name; origins.count 30 → 25 | 25 (2016-12 … 2018-12) | 7 (2018-06 … 2018-12) | 2018-07 … 2019-12 |
| `final_rq2_calibration_de_manufacturing.json` | `rq2_calibration_de_manufacturing.json` | RQ2, §12.6 rule | name; origins.count 108 → 25 | 25 (2023-07 … 2025-07) | 1 (2025-07) | 2025-09 … 2026-08 |
| `final_rq2_hierarchy_m5.json` | `rq2_hierarchy_m5.json` | RQ2, §12.6 rule | name; origins.count 12 → 1 | 1 (2016-05-22) | 1 (2016-05-22) | 2016-05-23 … 2016-06-19 |
| `final_rq2_inner_validation.json` | `rq2_inner_validation.json` | RQ2, §12.6 rule | name; origins.count 6 → 3 | 3 (2018-06, -09, -12) | 3 | 2018-07 … 2019-12 |
| `final_rq2_foundation.json` | `rq2_foundation.json` | RQ2, §12.6 rule | name; origins.count 6 → 3 | 3 (2018-06, -09, -12) | 3 | 2018-07 … 2019-12 |
| `final_rq3_inventory_m5.json` | `rq3_inventory_m5.json` | confirmatory (RQ3 base family, Holm) | name; origins.count 12 → 2; `_caveat` | 2 decisions (2016-05-23, 05-30) | 2 review cycles | simulated days 2016-05-23 … 06-05, look-ahead to 06-19 |
| `final_rq3_capacity_m5.json` | `rq3_capacity_m5.json` | exploratory (P3b capacity) | name; origins.count 12 → 2; windows.count 4 → 1; `_caveat` | 2 decisions | 2 cycles | as above |
| `final_rq3_constrained_m5.json` | `rq3_constrained_m5.json` | exploratory (P3b constraints) | name; origins.count 12 → 2; windows.count 4 → 1; `_caveat` | 2 decisions | 2 cycles | as above |
| `final_rq2_calibration_v8_m4_monthly.json` | `rq2_calibration_v8_m4_monthly.json` | exploratory (post-hoc policy v8) | name; origins.count 30 → 25 | 25 | 7 (2018-06 … 2018-12) | 2018-07 … 2019-12 |
| `final_rq2_calibration_v8_de_manufacturing.json` | `rq2_calibration_v8_de_manufacturing.json` | exploratory (post-hoc policy v8) | name; origins.count 96 → 25; origins.last 2023-07 removed | 25 (2023-07 … 2025-07) | 1 (2025-07) | 2025-09 … 2026-08 |
| `final_rq2_calibration_v9_m4_monthly.json` | `rq2_calibration_v9_m4_monthly.json` | exploratory (post-hoc policy v9) | name; origins.count 72 → 67 | 67 (2013-06 … 2018-12) | 7 (2018-06 … 2018-12) | 2018-07 … 2019-12 |
| `final_rq2_calibration_v9_de_manufacturing.json` | `rq2_calibration_v9_de_manufacturing.json` | exploratory (post-hoc policy v9) | name; origins.count 156 → 61; origins.last 2023-07 removed | 61 (2020-07 … 2025-07) | 1 (2025-07) | 2025-09 … 2026-08 |
| `final_rq2_calibration_m4_monthly_n1000.json` | `rq2_calibration_m4_monthly.json` | robustness (pre-stated larger M4 sample) | name; origins.count 30 → 25; subset n_series 300 → 1,000 | 25 | 7 | 2018-07 … 2019-12 |

Parameters (all equal to development except the rows above):

| final config | kind | dataset / subset | horizons | gap | spacing | models | seed | warm-up | other key params |
|---|---|---|---|---|---|---|---|---|---|
| `final_rq1_indicators_de` | rq1_indicators | de_manufacturing, all 24 | 1, 3, 6, 12 | 1 | 3 | LightGBM (4 sets) + ridge ARX | 20261113 | — | BBKRT orders ×3 + production; inner 12 months; 10 placebo, 5 shuffled; n_boot 2,000 |
| `final_rq1_indicators_us` | rq1_indicators | us_retail_alfred, all 13 | 1, 3, 6, 12 | 2 | 3 | as above | 20261113 | — | ALFRED UMCSENT, UNRATE, INDPRO, CPIAUCNS; target vintages; as above |
| `final_rq1_text_us` | rq1_text | us_retail_alfred, all 13 | 1, 3, 6, 12 | 2 | 3 | as above | 20261113 | — | GDELT 3 US themes; 5 text-shuffled draws |
| `final_rq2_calibration_m4_monthly` | calibration | m4_monthly {n_series 300, seed 20261112} | 1, 3, 6, 12 | 0 | 1 | naive, seasonal naive, AutoETS | 20261112 | 18 | window 36; γ 0.05; volatility terciles |
| `final_rq2_calibration_de_manufacturing` | calibration | de_manufacturing, all 24 | 1, 3, 6, 12 | 1 | 1 | as above | 20261112 | 24 | window 36; γ 0.05; target-window regimes |
| `final_rq2_hierarchy_m5` | hierarchy | m5 {n_items 100, seed 20261112} | 1, 7, 14, 28 | 0 | 7 | ETS(ANA, 7) base | 20261112 | — | pool 56; train 730 days |
| `final_rq2_inner_validation` | inner_validation | m4_monthly {300, 20261112} | 1, 3, 6, 12 | 0 | 3 | LightGBM tuned / product / seasonal naive | 20261112 | — | 36 settings; 3 inner windows, step 6 |
| `final_rq2_foundation` | foundation | m4_monthly {300, 20261112} | 1, 3, 6, 12 | 0 | 3 | seasonal naive, AutoETS, Chronos-Bolt-Small, Chronos-2 | 20261112 | — | context 512; Chronos-2 rev 29ec3766, local weights |
| `final_rq3_inventory_m5` | rq3_inventory | m5 {n_items 100, seed 20261112}; 300 item-stores | 20 (window) | 0 | 7 | snaive7, ets_ana7, lgbm_tuned | 20261112 | — | holding 1, shortage ratio 10, order 5, L 7, R 7, lost sales; sensitivity ratio {2,5,10,20} × L {3,7,14}; dm_lags 2 |
| `final_rq3_capacity_m5` | rq3_capacity | as above | 20 | 0 | 7 | as above | 20261112 | — | capacity levels 2.0 / 1.5 / 1.25, overtime 0.5 C at 2 |
| `final_rq3_constrained_m5` | rq3_constrained | as above | 20 | 0 | 7 | as above | 20261112 | — | pack 3 days, MOQ 2 packs, budget/storage medians of the fixed rule, expedite L 2 at 2 |
| `final_rq2_calibration_v8_*` | calibration_v8 | as the RQ2 calibration rows | 1, 3, 6, 12 | 0 / 1 | 1 | as above | 20261112 | 18 / 24 | half-life 12 |
| `final_rq2_calibration_v9_*` | calibration_v9 | as above | 1, 3, 6, 12 | 0 / 1 | 1 | as above | 20261112 | 60 | issued_lag 24; half-life 12; window 36 |
| `final_rq2_calibration_m4_monthly_n1000` | calibration | m4_monthly {n_series 1000, seed 20261112} | 1, 3, 6, 12 | 0 | 1 | as above | 20261112 | 18 | as the 300-series run |

Subsets are the development subsets, drawn by the same seeded rules, so the comparison is like for like: M4 the 300
series of `{"n_series": 300, "seed": 20261112}` from the dev pool; M5 the 100 items of `{"n_items": 100, "seed":
20261112}` (1,000 item-stores, 1,554 nodes); German and US the full sets. RQ3's 300 item-stores are drawn by the P3a
rule (item-stores selling since before the training window, `random.Random(20261112).sample`): the rule is the same,
but because the training window starts later, the eligible list and therefore the drawn set differ from P3a's; the
overlap with the P3a set will be reported. Robustness (pre-stated now, reported as robustness): RQ2 calibration on a
1,000-series M4 sample (`n_series` 1000, same seed; not a superset of the 300). No larger M5 run: the 100-item
hierarchy already peaks at 3.2 GB.

## 2. Code state, and the one code change made for the final runs

**rq1 fix (before any final run, no reserved value seen).** `rq1.run_rq1` removed every target row in the reserved
block unconditionally (`tvint = tvint[tvint.period < reserved]`), so a `--final` run would have had no value to score
any reserved target against: it produces no forecasts (proved on the synthetic data set: the final test run raised a
`KeyError` on an empty result before the change). Fix: features, labels and seasonal naive still use only target rows
before the reserved block; the scoring values of a run whose harness opened the reserved block (it is in `nodes` only
then) come from the unfiltered table; an outer origin inside the reserved block is refused. Test
`test_rq1.py::test_a_final_run_scores_reserved_targets_and_its_features_still_end_before_the_reserved_block` (fails on
the old code, passes on the new; synthetic data, temporary ledger). Development behaviour unchanged: the development
config `rq1_text_us` rerun after the change into a scratch directory gave `forecasts.parquet`, `metrics.csv`,
`comparisons.csv`, `results.json`, `resolved_config.json` and `skipped.json` byte-identical to
`rq1_text_us-a9bfdebfbe4a` (`cmp`). This change is also recorded as the first ledger entry.

**Development-period dry runs (no `--final`).** To prove each final code path runs with its origin count before the
reserved block is opened, the final configs were run **without** `--final` into a scratch directory (not kept): the
harness then places the same number of origins at the end of the development period. Done for the 1-, 2- and 3-origin
configs and the German calibration kinds (all completed, exit 0: rq1 DE 32 s, rq1 US 19 s, rq1 text 9 s, German
calibration 69 s, German v8 59 s, German v9 (see ledger header), M5 hierarchy 22 s, RQ3 inventory 46 s, capacity 44 s,
constrained 37 s; foundation and inner validation are listed in the ledger header with their exit status). These
are development data; their numbers are not results and are used only in §5.1 to show how noisy a one-origin
comparison is.

## 3. Confirmatory hypotheses (exactly as pre-registered; none added)

| id | pre-registration | hypothesis (A vs B, loss) | test | family, error rate |
|---|---|---|---|---|
| C1-DE | PROTOCOL §13.4 | LightGBM + real-time indicators vs LightGBM history, German manufacturing, `ae_s`, h = 1, 3, 6, 12 | pooled DM-HLN across origins (lags ⌈h/spacing⌉ − 1) + moving-block bootstrap 95% interval; verdict needs Holm rejection AND an interval excluding 0 | Holm over the 4 horizons, FWER 0.05 |
| C1-US | §13.4 | the same on US retail (ALFRED) | same | Holm over 4, FWER 0.05 |
| C1-TXT-US | §13.4 (text) | LightGBM real-time indicators + text vs real-time indicators, US retail | same | Holm over 4, FWER 0.05 |
| C3 | P3a design / R28 (`RESULTS_RQ3_DEV.md`), PROTOCOL §6 | the 15 pairs of family `base_all` at ratio 10, L 7, 300 items: point·{ets vs snaive, lgbm vs snaive, lgbm vs ets}; quantile·{same 3}; quantile vs point ×3 sources; point vs fixed rule ×3; quantile vs fixed rule ×3; loss = cost per item per review cycle | DM-HLN (2 lags) on the cross-item mean per cycle + moving-block bootstrap (blocks of 3 cycles, items jointly) | Holm over the 15, FWER 0.05 (BH reported, exploratory) |
| C4 | §14.5 | template vs AI report, pass/fail under checker rule set v1 | exact two-sided McNemar at 0.05 | single test per AI arm; §14.4 named one paid arm (Sonnet 5.5); the Haiku 5.5 arm was added later (owner-approved, 910b0c8): the same test, no correction across the two arms was pre-registered |

RQ2 has **no** pre-registered confirmatory family. P1 applied the §12.6 rule (BH over the run AND interval excluding 0)
to every comparison, and `RESULTS_RQ2_DEV.md` §6 left "Holm vs BH for a confirmatory family" open "before any
`--final` run". It is settled here by **not** creating one now (a confirmatory family chosen after the development
results would not be pre-registered): every RQ2 final comparison is reported with the §12.6 rule as a pre-stated
**exploratory** comparison, with its Holm p beside it.

## 4. Feasibility on the reserved blocks — stated before running

The reserved blocks were sized to cover each horizon once (PROTOCOL §2: "one full seasonal cycle covers horizons 1–12
once each"). That leaves very few scored origins, and the pre-registered tests are tests **across origins**:

| config | scored origins (T) | DM-HLN (needs T ≥ 3) | block bootstrap (needs T ≥ 2) | consequence |
|---|---:|---|---|---|
| RQ1 DE, US, text | 1 | not computable | not computable | **C1-DE, C1-US, C1-TXT-US cannot be tested on the final block.** The kind returns p = NaN, interval NaN, verdict "not distinguishable" mechanically; that verdict is a structural consequence, **not evidence** of anything. |
| RQ3 inventory (and P3b exploratory kinds) | 2 review cycles | not computable | degenerate (one block of 2 → interval = the estimate) | **C3 cannot be tested on the final block.** Same consequence. |
| RQ2 German calibration (+ v8, v9), M5 hierarchy | 1 | no | no | point estimates only |
| RQ2 inner validation, foundation | 3 (3 months apart) | computable, negligible power | 3 origins | descriptive |
| RQ2 M4 calibration (+ v8, v9, n1000) | 7 (monthly, overlapping at h > 1) | computable; at h = 6, 12 the HAC uses 5 / 11 lags on 7 points | coarse | descriptive |

Nearest feasible design, defined now and labelled **exploratory**: the same runs, read as an out-of-sample check of
the **direction and size** of the development findings (§5, §6). A test across series at one origin is not a substitute
(§5.1 shows why). The pre-registered confirmatory evidence for RQ1 and RQ3 therefore remains the development
confirmatory tests (`RESULTS_RQ1_DEV.md` §3, `RESULTS_RQ3_DEV.md`); the thesis must say so, and must say that the
final block could not test them. This is a limit of the reserved-block design fixed in P0, not of the results.

Not evaluated on a final period, and why:
- **RQ4.** Reports and faults have no time-series final period. The report cases come from development run outputs
  (§14.1) and the fault harness is a complete seeded run of the real approval → execution code. "Final" for RQ4 = the
  completed runs restated (`RESULTS_RQ4_DEV.md`), not re-run on new data. C4's numbers are restated, not recomputed.
  The human rating is **not collected**; the checker audit is one rater.
- **German text track** (C1-TXT-DE): not run in development (GDELT coverage too thin, refused); not run now.
- **German hierarchy:** none exists (index values are not additive).
- **RQ3 multi-window (`rq3_windows`):** the reserved block holds one 2-cycle window; a multi-window run would be
  development data. **Chronos-2 as an RQ3 source:** not run (≈ 1,300 s for 82 daily cutoffs; exploratory only, and M5
  is in its training data).
- **Product range record ("held 89.0% of 14,088 past targets"):** a product run, not a thesis config; its record
  already contains the German reserved months (see §7). It is not re-run.

Number of openings: PROTOCOL §7 says a final run is "made once per dataset and research question". This plan opens
each reserved block several times — once per **config** (M4: 7 configs; German: 6; M5: 4; US: 2) — because one RQ
has several pre-registered kinds on one dataset. Each config is opened exactly once; every opening is in the ledger.

## 5. Exploratory analyses fixed now (computed by `docs/forecast/thesis/final_analysis.py` from the run directories)

### 5.1 RQ1: where the final one-origin difference falls among development one-origin differences

For each confirmatory pair and horizon: the final run's mean d = ae_s(A) − ae_s(B) over series (one origin), placed
among the development run's single-origin means (`reference` subcommand; development numbers only, computed before
this plan from the development runs):

| set, pair | h | dev origins | dev pooled mean d | dev single-origin 5% / median / 95% | share of dev origins with d > 0 |
|---|---:|---:|---:|---|---:|
| DE real-time − history | 1 | 58 | +0.143 | −0.257 / +0.078 / +0.622 | 0.62 |
| | 3 | 58 | +0.158 | −0.211 / +0.039 / +1.023 | 0.59 |
| | 6 | 58 | +0.132 | −0.329 / +0.039 / +0.874 | 0.57 |
| | 12 | 58 | +0.187 | −0.502 / +0.101 / +0.897 | 0.62 |
| US real-time − history | 1 | 35 | −0.061 | −1.275 / +0.013 / +0.785 | 0.51 |
| | 3 | 35 | −0.006 | −0.386 / +0.009 / +0.442 | 0.51 |
| | 6 | 35 | +0.216 | −0.326 / +0.025 / +1.322 | 0.57 |
| | 12 | 35 | +0.316 | −0.546 / +0.005 / +2.398 | 0.51 |
| US text − indicators | 1 | 19 | −0.110 | −1.374 / +0.120 / +0.735 | 0.53 |
| | 3 | 19 | +0.380 | −0.749 / −0.079 / +3.014 | 0.42 |
| | 6 | 19 | −0.156 | −0.693 / −0.128 / +0.389 | 0.37 |
| | 12 | 19 | +0.055 | −1.082 / −0.067 / +1.078 | 0.42 |

What this shows before any final number exists: even where the development effect is significant (German, history
better at every horizon), **38–43% of single development origins point the other way**. A one-origin final result can
therefore neither confirm nor refute the development finding. The across-series Wilcoxon test (`series` subcommand) is
computed and reported because it was considered, but it is **not** a decision input: on the development data a single
origin's across-series Wilcoxon gave raw p < 0.05 at 47–52% of German origins, 12–14% of them in the direction
opposite to the pooled result (cross-sectional dependence: all series share the month).

### 5.2 Direction tables (all kinds)

`direction` subcommand: every comparison row of a final run joined to the same row of its development run (same pair,
loss, horizon, level, regime, family, setting): mean differences, intervals, raw / BH / Holm p and verdicts side by
side, and whether the sign of A − B is the same. Development run used for each final run:

| final config | development run |
|---|---|
| RQ1 DE / US / text | `rq1_indicators_de-12b76bc3a4e0` / `rq1_indicators_us-290aca325f13` / `rq1_text_us-a9bfdebfbe4a` |
| RQ2 calibration M4 / DE (and n1000) | `rq2_calibration_m4_monthly-52dbcbeaa9be` / `rq2_calibration_de_manufacturing-2b671e0bc73b` |
| RQ2 hierarchy / inner validation / foundation | `rq2_hierarchy_m5-edc372fbc003` / `rq2_inner_validation-f8ece9543780` / `rq2_foundation-a822e85b868b` |
| RQ3 inventory | `rq3_inventory_m5-52a2d124113f` (P3a, the confirmatory family's origin); P3b pooled `rq3_windows_m5-d4c8661645ad` quoted beside it |
| RQ3 capacity / constrained | `rq3_capacity_m5-71f25c75ea4f` / `rq3_constrained_m5-b83c274dbe7f` |
| v8 M4 / DE; v9 M4 / DE | `rq2_calibration_v8_m4_monthly-747f6e6c7f1e` / `rq2_calibration_v8_de_manufacturing-e5c9cf1e3f59`; `rq2_calibration_v9_m4_monthly-41427668a6e0` / `rq2_calibration_v9_de_manufacturing-374089217c54` |

### 5.3 Post-hoc methods, reported on the final period as exploratory only (clearly separated in RESULTS_FINAL)
- interval policy **v8** (`recency_series`, kind `calibration_v8`) and **v9** (`latest_recency` vs `v8_issued`, kind
  `calibration_v9`), including whether `latest_recency`'s 80% coverage falls in the v9 band [0.77, 0.83] on both sets
  (descriptive; nothing is re-selected);
- RQ3 `quantile_cycle` (τ = p/(p + hR)), family `posthoc_quantile_cycle`, produced by the RQ3 kinds;
- checker rule set **v3** (RQ4): restated from `RESULTS_RQ4_DEV.md`, no new data.

## 6. Decision rules (fixed now, before any final number)

**RQ1, per dataset (C1-DE, C1-US, C1-TXT-US).** The confirmatory test cannot be run (§4). Per horizon the final mean d
is classed by its position among the development single-origin means (§5.1): *below the 5% quantile* (A clearly
better than development experience), *inside 5–95%*, *above the 95% quantile*.
- "consistent with development": inside 5–95% at ≥ 3 of 4 horizons;
- "development finding not replicated" (for DE: history better): below the 5% quantile at ≥ 2 horizons — then the
  thesis reports the German RQ1 answer as **inconclusive**, not "indicators hurt";
- otherwise "mixed / uninformative".
The thesis's RQ1 claim stays the development confirmatory result ("did not help": DE history better, US and text not
distinguishable), stated with "the final block could not test it" and the final classification beside it. The
pre-registered placebo rule (§13.4) cannot pass on the final run because its condition (i) needs a confirmatory win.

**RQ2 (exploratory throughout).** For each development finding listed below, compare the sign of the final mean
difference per horizon: "direction replicated" if the same sign at ≥ 3 of 4 horizons (or levels/cells listed),
"reversed" if opposite at ≥ 3, else "mixed"; §12.6 verdicts reported beside, with their power caveat. Findings checked:
(a) M4 AutoETS: native better than split, ACI and product on `is_s_80`; (b) the product pooled method never better on
M4 all-series rows; (c) German AutoETS: recalibration moves 80% coverage up toward nominal (native 0.692 → split 0.761,
product 0.766, ACI 0.832 in development) — compare coverages; (d) M5: reconciled forecasts coherent (scaled coherence
error 0) and MinT not worse than OLS; (e) **tuned LightGBM lower MASE than the product LightGBM at all four horizons
(MASE 0.783 vs 0.989 in development; the homepage states "21% lower error after automatic tuning")** — if the final
reverses it at ≥ 3 horizons, that is reported to the author as a contradiction of a public number; (f) Chronos-2 lowest
MASE and CRPS on M4 (training-overlap caveat).

**RQ3 (C3).** Not testable (§4). Per pair of the 15: sign of the final total-cost difference vs P3a. "direction
replicated" if ≥ 12 of 15 pairs keep their sign and each of the three headline orderings holds — (i) within a policy
lgbm < ets < snaive, (ii) point < quantile for every source, (iii) every point policy < fixed rule; "contradicted" if ≤ 7
of 15 keep their sign; otherwise "mixed". Two review cycles × 300 items is a very small sample; stated as such. The
thesis's RQ3 claim stays the development confirmatory result (P3a, replicated in P3b), with this check beside it.

**RQ4.** Restated; no rule needed. C4 v1 result stands as reported (rejects, template better) with the audit's finding
that ≈ 99% of the v1 flags behind it are false alarms; v3 results exploratory.

Under every outcome the result is reported plainly; no subgroup is searched for when a direction fails.

## 7. Deviations from the pre-registration carried forward (each will be repeated in RESULTS_FINAL)

1. RQ1: two 2-origin scratch probes ran before §13 was committed (`d410cea`) and changed the US gap (1 → 2, as
   measured) and the history lags (lags 1–12 + two seasonal analogues for every variant). Disclosed in
   `RESULTS_RQ1_DEV.md` §2.
2. RQ1 German text track: pre-registered, refused (GDELT coverage); a tone-only variant was not run.
3. RQ2: no confirmatory family was pre-registered; P1 used BH where §6 had said Holm for confirmatory families (§3).
   ACI γ = 0.05 differs from the paper's 0.005 (fixed in the config before P1).
4. RQ3: `quantile_cycle` was added after the first development run (post-hoc, exploratory). P3b's multi-window,
   capacity and constraint families were added after P3a's results; the P3a `base_all` family is the confirmatory one.
   LightGBM tuned once per window at the first cutoff.
5. RQ4: the checker was developed against scratch runs and two rules changed before §14 was committed; rule set v3 is
   post-hoc (§14.7); the Haiku arm was added after §14.4 named one paid arm; the human rating was never collected; the
   audit has one rater.
6. Reserved blocks already seen: the M4 dev pool's test values (= its reserved block) were read in October 2026
   product work; the German last 24 months (which contain the German reserved block 2025-09 … 2026-08) were scored by
   October 2026 product evaluations and by the P5c/v9 **product** holdout and prequential record (targets to 2026-08).
   The interval policies v8/v9 were designed by people who had seen German product results on those months. M5's
   reserved block has not been scored in this project (not otherwise verified). US: not used in product evaluations
   (not otherwise verified).
7. Foundation models: M4 and M5 are in Chronos' training collections; zero-shot scores are not clean out-of-sample.
8. One code change before the final runs (§2, rq1 scoring), recorded in the ledger.
9. More than one opening per dataset and RQ (§4, last paragraph).
10. German calibration warm-up: the final config keeps `warmup_origins` 24, so at the single scored origin (2025-07)
    the per-horizon residual pool holds 12 (h = 12) to 23 (h = 1) usable origins (`conformal.usable`: origin earlier,
    target published by 2025-09-01), fewer than the 36 most development
    origins had; the v9 German config (warm-up 60) has full windows.

## 8. Run procedure and runtime

Each final config is run **once**, from a clean tree (the dirty flag in the manifest covers `forecast_worker`):

```
env -u TYPESAFE_API_KEY -u ANTHROPIC_API_KEY -u OPENAI_API_KEY -u DEEPSEEK_API_KEY HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  <VENV>/bin/python -m forecast_worker.experiments run \
  forecast_worker/experiments/configs/final_<x>.json --final --out $THESIS_DATA_DIR/runs/<name>-<config hash 12>
<VENV>/bin/python -m forecast_worker.experiments verify <run dir>
```

After each: `verify`, a ledger row in `docs/forecast/thesis/FINAL_LEDGER.md` (append-only: opened UTC, config, config
sha256, git commit, run dir, verify, wall, whether results were looked at) committed immediately. A run that crashes
before writing its outputs may be fixed and re-run once the cause is understood; the ledger then records what failed,
what changed and that no result existed. A run that wrote outputs stands. **No final config is re-run to check
determinism** (that would be a second opening): determinism rests on the development evidence (byte-identical
`-rerun` directories for every kind used here: PROTOCOL §10, RESULTS_RQ1 §7, RQ2 header, RQ3, RQ3B, RQ4) and the
harness has no rerun-without-reopening mode.

Runtime estimate (development manifests scaled by origins): RQ1 ≈ 1 min in all; RQ2 M4 calibration ≈ 16 min, German
≈ 1–2 min, hierarchy ≈ 1 min, inner validation ≈ 7 min, foundation ≈ 2 min; RQ3 ≈ 2.5 min; v8 ≈ 12 min, v9 ≈ 21 min;
M4 1,000-series robustness ≈ 50 min. Total ≈ 2 h of compute, under the 3 h budget. Order: confirmatory configs first
(RQ1, RQ3), then RQ2, then the exploratory and robustness runs.
