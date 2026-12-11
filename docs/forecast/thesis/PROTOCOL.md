# Thesis evaluation protocol (P0)

Status: written 2026-11-12 with package P0. It fixes the ground every later package stands on: datasets, splits,
reserved final periods, origins, horizons, metrics, and how comparisons will be tested. Later packages (MinT,
adaptive conformal, quantiles, inner validation, the sequential simulator) add methods; they do not change the
rules below without a dated entry in the change log at the end.

Code: `forecast_worker/experiments/` (harness, datasets, metrics). Tests: `forecast_worker/tests/test_leak_checks.py`,
`test_experiment_metrics.py`, `test_experiments_harness.py`.

## 1. Datasets and datasheets

Downloaded data lives outside git in `THESIS_DATA_DIR` (default `<THESIS_DATA_DIR>/`).
Git holds only the URLs, the SHA-256 of every file and the loaders (`datasets.py`). A loader refuses to run when a
file's checksum differs.

### 1.1 M5 (Walmart, daily, hierarchical, prices)

| Field | Value |
|---|---|
| Source | `https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip` (the mirror used by `datasetsforecast`'s M5 loader) |
| Download | 2026-11-12, `m5/raw/m5.zip`, 50,219,189 bytes, sha256 `cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774` |
| Contents | calendar, sell_prices, sales_train/test_validation, sales_train/test_evaluation, weights (8 CSVs, 488.5 MB unpacked) |
| Licence | **Not verified.** The mirror repository has no licence file (GitHub API: none). The data come from the Kaggle "M5 Forecasting - Accuracy" competition and fall under its rules. `datasetsforecast` (loader reference only, not installed) is MIT. Confirm the terms before publishing derived data. |
| Unit | daily unit sales per item × store, 2011-01-29 to 2016-06-19 (d_1–d_1969) |
| Hierarchy | 12 levels: total, state, store, category, department, state×category, state×department, store×category, store×department, item, state×item, item×store (bottom, 30,490 series) |
| Prices | weekly `sell_price` per item × store (`m5_prices()`); not used by P0 runs |
| Availability | no publication delay in the source; modelled as available the next day; no revisions |
| Cleaning | leading zeros before an item's first sale in a store are removed (as `datasetsforecast` does) |
| Laptop subset | `{"n_items": 100, "seed": 20261112}`: 100 item_ids drawn with `random.Random(20261112)` from the sorted 3,049, kept in all 10 stores = 1,000 bottom series; every level exists. The full set stays runnable (`subset: {}`). |

### 1.2 M4 monthly

| Field | Value |
|---|---|
| Source | `https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/` (Train/Monthly-train.csv, Test/Monthly-test.csv, M4-info.csv) — the same files `datasetsforecast` reads |
| Download | 2026-11-12. Monthly-train sha256 `63aaa561…f2e9b9` (identical to the Oct 2026 copy), Monthly-test `5e3538bf…f3f48f`, M4-info `26a75cc9…1a14c88` |
| Licence | **Not verified.** No licence file in the M4-methods repository (GitHub API: none). Published by the M4 organisers for research; cite Makridakis, Spiliotis & Assimakopoulos (2020), IJF 36(1). |
| Series | 48,000 monthly series (train + official 18-month test) |
| Dates | M4 starting dates are not reliable, so every series is rebased to a common monthly grid ending 2019-12-01. Dates are labels only. |
| Availability | one month after the period starts (no real publication delay); gap 0 |
| Development sample | `{"n_series": 1000, "seed": 20261112}` drawn from the 13,064-ID dev pool (`m4/dev-pool.json`, sha256 `58a58eaa…88ff0`) which excludes the 512 IDs of the sealed calibration study and 1,551 IDs used earlier (calib-v5, 2026-10-22). |
| Honesty note | the dev pool's test values were read once during October 2026 product development. |

### 1.3 German manufacturing (Eurostat)

| Field | Value |
|---|---|
| Source | Eurostat `sts_intv_m`: Germany, net turnover (NETTUR), not seasonally adjusted, index 2021=100, divisions C10–C33 |
| File | the product's in-repo copy `docs/forecast/example-files/70f76646d8b42447dde9e0683afaa05122291f272fa10a3031f829deacff27f7` (git-tracked; the name is its sha256). Raw Eurostat extract (outside git): `drivers-real/eurostat_turnover.csv`, sha256 `8b8c0e87…9199ed` |
| Licence | Eurostat re-use policy: free re-use with acknowledgement of the source (Commission Decision 2011/833/EU). |
| Series | 24 divisions, Jan 2000 – Aug 2026, 320 months each |
| Availability | `available_at` = two months after the period start (Destatis publishes about 40 days after month end); the harness measures a gap of **1** month after the origin |
| Hierarchy | none: index values are not additive, so a sum over divisions is meaningless |
| Revisions | latest published values only; target vintages are not modelled |
| Honesty note | the last 24 months were scored by product evaluations in October 2026 (MODELS_2026-10-22.md, DRIVERS_REAL_DATA_2026-10-22.md); its reserved block is therefore **not unseen** |

### 1.4 US monthly retail sales with ALFRED vintages (loaded in P2, 2026-11-13)

Dataset id `us_retail_alfred` (`datasets.load_us_retail`, raw files and checksums in `experiments/rq1_sources.py`).

| Field | Value |
|---|---|
| Source | `api.stlouisfed.org/fred/series/observations`, `output_type=1`, `realtime_start=1776-07-04`, `realtime_end=9999-12-31`, `units=lin`; paged with `limit=20000`/`offset` until `count` rows are in hand (`rq1_data.fetch_alfred`). The FRED key file (`keys/fred`) worked; the key is never printed, logged or stored, and every raw page was checked not to contain it. |
| Retrieved | 2026-11-13 02:43 UTC, raw pages under `THESIS_DATA_DIR/us_retail_alfred/raw/` with `manifest.json` (URL without key, time, sha256, licence) |
| Series (confirmed in ALFRED, all "Advance Retail Sales", NSA) | `RSAFSNA` retail trade and food services (325 vintages, 2001-06-13 … 2026-10-15); `RSXFSN` retail trade and 11 kind-of-business components `RSMVPDN` `RSFHFSN` `RSEASN` `RSDBSN` `RSHPCSN` `RSGASSN` `RSCCASN` `RSSGHBMSN` `RSGMSN` `RSNSRN` `RSFSDPN` (170 vintages each, 2013-05-13 … 2026-10-15). `RSBMGESN` (building materials) was requested and failed (no such series id); not used. |
| Span | 1992-01 … 2026-09, 417 months per series; 2,199–3,980 vintage rows per series |
| Licence | Census Bureau data (US government work, public domain) via FRED; St. Louis Fed API terms of use (https://fred.stlouisfed.org/docs/api/terms_of_use.html) |
| Availability | each row's `realtime_start` + 2 days (the `fred.py` rule). Months whose first row is the series' first stored vintage (back-history loaded when ALFRED storage began) carry no `available_at` in the harness panel and are left out of the lag measurement; models read the vintages directly. Measured lag: 46 days (shutdown-delayed releases), so **gap = 2**. |
| Scoring value | the final (latest) vintage; inputs are the vintages as published at each cutoff (§13) |
| Reserved | last 12 reference months **2025-10 … 2026-09**; development ends 2025-09 |
| Loader defects closed | the thesis loader refuses (does not fall back): a clipped real-time window, a row count that does not match `count` (incomplete paging), a value without a recorded release date (1776-07-04), duplicate vintages. `fred.py` itself is unchanged (product code; its `series_rows` still has the unpaged request and the assumed-lag fallback). |

US indicators (`us_indicators_alfred`, same method, retrieved 02:44 UTC): `UMCSENT` (338 vintages from 1998-07-31),
`UNRATE` (801 from 1960-03-15), `INDPRO` (1,224 from 1927-01-26; 38,768 rows, 2 pages — paging exercised),
`CPIAUCNS` (933 from 1949-03-24). UMCSENT is copyright University of Michigan, reproduced by FRED.

German indicators (`de_indicators_bbkrt`, Bundesbank real-time database via `bbkrt.fetch`, no key, retrieved
02:44–02:45 UTC; licence: free use with source citation, https://www.bundesbank.de/en/homepage/terms-of-use):
`bbk-orders-industry`, `bbk-orders-domestic`, `bbk-orders-foreign` (305 vintages each, first release 2001-09-06,
last 2026-11-05) and `bbk-production` (324 vintages, 2000-03-07 … 2026-11-06); periods 2000-01 … 2026-09, about
51,000 vintage rows each; availability = release date + 1 day. Indicator rows for months in a dataset's reserved
block are dropped before any feature is built.

### 1.5 synthetic_monthly

Deterministic generated data (4 series, 2 groups, 2010–2019) for tests only. Never thesis evidence.

## 2. Splits and RESERVED final periods

Each dataset ends with a RESERVED block. The rule is fixed in `datasets.py`; a config cannot change it, and the
loader checks that the rule still gives the recorded first reserved date.

| Dataset | Rule | Reserved | Development ends | Why |
|---|---|---|---|---|
| M4 monthly | the official 18-month M4 test block | 2018-07 … 2019-12 (rebased) | 2018-06 | it is the competition's own holdout, so results can be compared with published M4 numbers; 18 ≥ the longest horizon 12 |
| M5 | the official 28-day evaluation horizon (d_1942–d_1969) | 2016-05-23 … 2016-06-19 | 2016-05-22 | the competition's private test; 28 days = the M5 horizon |
| German manufacturing | last 12 months | 2025-09 … 2026-08 | 2025-08 | one full seasonal cycle covers horizons 1–12 once each |
| US retail (ALFRED) | last 12 reference months | 2025-10 … 2026-09 | 2025-09 | as for the other monthly sets |

Enforcement: before loading data or writing anything, the harness computes the last target date of the planned
origins; if it reaches the reserved block it stops with "refused: … falls in the RESERVED final period". Rows of the
reserved block are removed before any model is fitted. Only `--final` lifts this: it first writes
`final_evaluation_opened.json` (UTC date, dataset, reserved rule, config hash, git commit, own sha256) and appends
the same record to `THESIS_DATA_DIR/FINAL_EVALUATION_OPENINGS.jsonl`. **No P0 run used `--final`** (the ledger
file does not exist). The `--final` path is tested on synthetic data only, with a temporary ledger.

## 3. Origins, horizons, data lag

- Rolling origins: `count` origins `spacing` periods apart. The last origin is placed so that its longest horizon
  ends on the last development period; earlier origins step back from it.
- Horizons: monthly **1, 3, 6, 12**; daily (M5) **1, 7, 14, 28**. Horizon h targets period origin + gap + h.
- Data lag: every row carries `available_at`. A model fitted at origin o sees only rows with
  `available_at ≤ o + (gap + 1) periods` (`baseline.training_at`); unpublished or missing inputs are forward-filled
  from the known past only. A configured gap below the lag measured from the rows themselves is refused
  (`baseline.check_gap`).
- Leak checks (proposal items (a) and (b)): both defects existed in earlier code and were fixed in commit
  `065c6cb` (2026-10-22): (a) `interpolate(limit_direction="both")` at load, introduced in `d12a44c`, became a
  forward fill plus re-masking in `training_at`; (b) issuance trained on every row up to the origin, published
  or not, until `available_by=issued_at` was passed. `test_leak_checks.py` keeps both as invariants (a removed or
  delayed record must not change what the model sees) and proves each test fails on the old behaviour.

## 4. Models in P0

Only the product's own wrappers (`evaluate._forecast_at`): `naive`, `seasonal_naive_<m>` (m = 12 monthly, 7 daily),
`ets` (StatsForecast AutoETS; monthly: seasonal 12 when a series has ≥ 24 observations at the origin, else
non-seasonal; daily and weekly: **non-seasonal only**, a product choice welded into the wrapper). Other product
models (`theta`, `ces`, `arima`, `combo`, `mstl`, `lgbm_lags`) are accepted by the harness but were not run in P0.
Quantiles in P0 are the models' own 80% intervals, stored as q10/q90; they are not calibrated (later package).

## 5. Metrics

For series i at origin o, the training window y_1..y_n is exactly what the model saw at o. m is the seasonal period.

- seasonal scale s_m = (1/(n−m)) Σ_{t=m+1..n} |y_t − y_{t−m}|  (Hyndman & Koehler 2006)
- squared scale s2 = (1/(n−1)) Σ_{t=2..n} (y_t − y_{t−1})²  (M5 RMSSE)
- MASE at a point: |y − ŷ| / s_m; reported as the mean over the scored points of a model × level × horizon cell
- RMSSE: per series, sqrt(mean over its scored points of (y − ŷ)² / s2), then the mean over series
- scaled bias: mean of (ŷ − y) / s_m (positive = over-forecast)
- skill vs seasonal naive: 1 − MASE_model / MASE_seasonal-naive on the same points
- coverage_80: share of points inside the model's own [q10, q90]
- MAE is reported for reading only (not scale-free)

A zero scale or a window of ≤ m observations gives an undefined value; it is counted
(`population.points_undefined_scale` in the manifest), never set to 0. Every metric is computed on the like-for-like
population: points every model forecast and whose scales are defined.

**What the product reports instead (unchanged in P0):** `baseline._scale` divides by the mean absolute *first*
difference, computed **once per series** on the segment before the holdout (`evaluate`: rows up to
`selection_end` available by the decision cutoff; `baseline`: rows up to `cut_end`) and shared across all
origins. This confirms the proposal's description: it is neither seasonal MASE nor refitted per origin. Product
numbers and thesis numbers are therefore not directly comparable.

## 6. Paired comparisons (implemented in P1: `experiments/significance.py`; see §12.6 for the rule as applied)

- Unit of comparison: two methods on the same like-for-like points; the loss is the scaled absolute error (or the
  scaled squared error for RMSSE-type claims).
- Diebold–Mariano test with the Harvey, Leybourne & Newbold (1997) small-sample correction, per series and horizon,
  on the loss differences across origins; the long-run variance uses h − 1 autocovariances because overlapping
  origins make errors MA(h − 1).
- Moving-block bootstrap of the mean paired loss difference across origins (blocks of consecutive origins,
  block length ≥ h, series resampled jointly within a block to keep cross-sectional dependence), giving a
  confidence interval for the pooled difference per horizon.
- Multiple testing: the confirmatory family (the pre-registered method pairs × horizons per research question) is
  controlled with Holm–Bonferroni; per-series DM results are exploratory and reported with Benjamini–Hochberg FDR.
- Too few origins for a per-series DM test (fewer than about 10) means that test is not reported; only the pooled
  bootstrap is.

## 7. Development evidence versus final evidence

- Development evidence: any run whose targets lie before the reserved block. It may be repeated, and models,
  features and settings may be changed in response to it. It is never reported as the thesis result.
- Final evidence: a `--final` run, made once per dataset and research question, after the method, hyper-parameters
  and comparison set are frozen in a dated, hashed config. Its record and ledger line are the proof of when it was
  opened. A second opening must be reported as such.
- The German set's and the M4 dev pool's reserved blocks were already seen in October 2026 product work (§1); final
  results on them are reported with that caveat. M5 has not been scored before in this project (not otherwise
  verified).
- **Disclosure D-1 (added 2026-11-13, after the final runs; see RESULTS_FINAL.md and FINAL_LEDGER.md).** The German
  reserved block (targets 2025-09 … 2026-08) is also the second origin (2025-07) of the product's own 24-month holdout
  (origins 2024-07 and 2025-07), on which product-ensemble accuracy and range coverage were inspected on 2026-11-13
  before the final plan was committed. The pre-registered thesis methods were not fitted, tuned or selected on those
  months, but the German final block is not blind; the post-hoc interval policies v8 and v9 were designed after
  inspecting those product results, so their German final results are exploratory and not a clean out-of-sample test.
  The M4 reserved block was read once in October 2026 (§1.2); no record shows a read of the M5 or US reserved periods.

## 8. Reproducibility

Each run writes `resolved_config.json`, `forecasts.parquet` (dataset, level, series, origin, horizon, ds, model, y,
yhat, q10, q90), `metrics.csv`, `skipped.json`, `manifest.json` (sha256 of every input and output, package
versions, git commit and dirty flag, wall time, peak RSS) and `manifest.sha256`.
`python -m forecast_worker.experiments verify <dir>` re-hashes all of them. Running the same config twice gives
byte-identical `metrics.csv` and `forecasts.parquet` (tested on synthetic data and checked on the M4 and German smoke
runs, §10). Peak RSS is the whole process's maximum (macOS `ru_maxrss`).

## 9. Requirement → implementation → test

| # | Requirement | Implementation | Test / evidence |
|---|---|---|---|
| R1 | Leak (a): gap filling never uses later observations | `baseline._load` (ffill), `baseline.training_at` (fixed `065c6cb`) | `test_leak_checks.py::test_a_*` (3 tests, incl. old-defect detection) |
| R2 | Leak (b): issue never trains on an unpublished historical row | `operate.issue` → `_forecast_at(available_by=issued_at)` (fixed `065c6cb`) | `test_leak_checks.py::test_b_*` (2 tests) |
| R3 | Standard seasonal MASE, RMSSE, scaled bias, skill; scale per origin | `experiments/metrics.py`, `harness.metric_table` | `test_experiment_metrics.py` (7 hand-computed), `test_mase_scale_is_refitted_on_each_origins_own_training_window` |
| R4 | Product metrics unchanged | no edit to `baseline.py`/`evaluate.py` | full worker suite before/after (§10) |
| R5 | One config → one output dir; resolved config, manifest with hashes, versions, commit, time, RSS | `harness.run` | `test_outputs_have_the_contracted_shape` |
| R6 | Long-format forecasts; metrics by model × horizon × level | `forecasts.parquet`, `metrics.csv` | same test (levels total/group/series) |
| R7 | Deterministic | sorted outputs, fixed seeds, no wall-clock in metric files | `test_same_config_twice_gives_byte_identical_metrics_and_forecasts`; smoke reruns (§10) |
| R8 | `verify` re-hashes | `harness.verify`, CLI `verify` | `test_verify_passes_then_catches_a_changed_output`; smoke verify (§10) |
| R9 | Reserved final period refused without `--final`; `--final` writes a dated hashed record | `harness.run`, `_open_final`, `datasets.py` rules | `test_a_forecast_into_the_reserved_period_is_refused_and_nothing_is_written`, `test_the_reserved_period_cannot_be_moved_by_a_config`, `test_final_writes_a_dated_hashed_record_before_forecasting_the_reserved_block` |
| R10 | Data lag respected; gap below measured lag refused | `training_at`, `check_gap` | `test_a_gap_below_the_measured_data_lag_is_refused` |
| R11 | Datasets fixed with checksums; changed data refused | `datasets.py` | `test_a_changed_input_file_is_refused`, `test_m4_panel_joins_train_and_test_on_a_common_grid` |
| R12 | Reuse product model wrappers | `harness.run` calls `evaluate._forecast_at` | smoke runs |
| R13 | ALFRED vintages specified (P0); loaded with full paging in P2 | §1.4, `datasets.load_us_retail`, `rq1_data.fetch_alfred` | see R38 |
| R14 | Quantile grid q05..q95 for every model that gives one; P0 accuracy kind unchanged | `experiments/models.py` (StatsForecast levels 50/80/90), `rq2.py` forecasts schema; P0 hash kept | `test_quantile_wrapper_80pct_bounds_equal_the_product_wrapper`, `test_p0_configs_keep_their_hash` |
| R15 | Pinball, wQL, CRPS from the grid, interval score, coverage, width | `metrics.pinball/weighted_quantile_loss/crps_from_quantiles/interval_score/covered` | `test_pinball_by_hand`, `test_interval_score_and_coverage_by_hand`, `test_crps_and_wql_from_a_quantile_grid_by_hand`, `test_quantile_grid_from_interval_half_widths` |
| R16 | Native / split conformal / ACI / product pooled method on identical points | `experiments/conformal.py`, `rq2.kind_calibration` (like-for-like across the 4 methods) | `test_calibration_kind_is_deterministic_verified_and_scores_identical_points`, `test_split_conformal_quantile_is_the_finite_sample_order_statistic`, `test_aci_widens_after_misses_and_starts_at_the_split_level`, `test_product_method_reuses_calibration_py_log_ratio_quantile` |
| R17 | Only residuals published by the origin calibrate it | `conformal.usable` (origin earlier AND target `available_at` ≤ origin + (gap+1) periods) | `test_usable_admits_only_published_targets_of_earlier_origins`, `test_a_future_residual_cannot_enter_any_calibration_method` |
| R18 | Regimes by a pre-fixed rule | config `params.regime` (DE target window; M4 volatility terciles from training data at the first scored origin) | runs `rq2_calibration_*` (results.json `regime_rule`) |
| R19 | Independent / bottom-up / OLS / WLS-struct / MinT-shrink; coherence error | `experiments/reconcile.py`, `rq2.kind_hierarchy` | `test_ols_wls_and_bottom_up_by_hand`, `test_mint_with_identity_errors_equals_ols_and_is_coherent`, `test_shrinkage_intensity_matches_the_schafer_strimmer_formula[4,70]`, `test_summing_matrix_from_the_harness_hierarchy` |
| R20 | Aggregate uncertainty from the joint distribution, endpoint-adding shown wrong | joint sample paths reconciled with G; `endpoint_demo.csv` | run `rq2_hierarchy_m5` |
| R21 | LightGBM settings chosen inside each outer origin's training window | `rq2.inner_select`, `rq2.kind_inner_validation` | `test_no_inner_fold_sees_data_after_the_outer_origin` |
| R22 | Chronos-2 zero-shot beside Chronos-Bolt; weights outside git with checksum | `rq2.kind_foundation`, `rq2.CHRONOS` | run `rq2_foundation` (results.json `weights`) |
| R23 | DM-HLN, moving-block bootstrap, BH (and Holm) on every "A better than B" | `experiments/significance.py`, `rq2.run_family` → `comparisons.csv` | `test_dm_hln_by_hand`, `test_benjamini_hochberg_and_holm_by_hand`, `test_block_bootstrap_interval_is_seeded_and_brackets_a_constant`, `test_verdict_needs_both_the_interval_and_the_bh_rejection` |
| R24 | RQ3 inventory simulator: deterministic, periodic review, multi-item, stated event order (receive → demand → fill → cost → decide → order), holding/shortage/ordering/expedite costs, lost sales or backlog | `experiments/simulate.py` (`Params`, `State`, `simulate`) | `test_simulate.py::test_five_period_one_item_lost_sales_by_hand`, `test_five_period_one_item_backlog_by_hand`, `test_expedite_costs_and_arrives_early`, `test_conservation_on_a_random_path` |
| R25 | Shared budget/storage by one stated allocation rule; pack and minimum order as the product planner | `simulate.allocate`, `simulate.round_order` (reuses `planning._round_up`) | `test_budget_and_storage_are_enforced_by_the_stated_rule`, `test_rounding_matches_the_product_planner` |
| R26 | Policies behind one `decide(state, info)` interface: fixed rule, point, quantile (window quantile from joint paths, never summed per-period quantiles), perfect-foresight oracle labelled as reference | `simulate.FixedRule/PointPolicy/QuantilePolicy/Oracle`, `simulate.window_quantile` | `test_window_quantile_is_taken_from_summed_paths_not_summed_quantiles` |
| R27 | A policy at t receives no demand value or forecast produced after t (data lag respected) | `simulate.InfoSource`, `rq3.error_pool` | `test_a_policy_at_t_cannot_receive_anything_produced_after_t[fixed,point,quantile]`, `test_a_delayed_record_is_not_seen_and_the_decision_is_unchanged`, `test_error_pool_uses_only_paths_observed_by_the_origin` |
| R28 | `rq3_inventory` kind: forecast × policy matrix, same start state and demand paths, cost split, service, paired block-bootstrap differences with BH (exploratory) and Holm (confirmatory), cost-ratio × lead-time grid, stockout-censoring caveat and robustness variant | `experiments/rq3.py`, config `rq3_inventory_m5.json` | `test_two_runs_are_byte_identical`, `test_stockout_rule_flags_long_zero_runs_after_selling_items_only`; run `rq3_inventory_m5-52a2d124113f` (+ byte-identical `-rerun`), `RESULTS_RQ3_DEV.md` |
| R29 | Several non-overlapping development windows, all before the reserved block, one item set | `rq3b.dev_windows` (last window = harness origins, spacing multiple of R and ≥ simulated periods + Hmax), `rq3b.common_ids` (P3a rule at the earliest window) | `test_rq3b.py::test_windows_do_not_overlap_and_the_last_is_the_harness_origins`, `test_one_item_set_drawn_for_the_earliest_window`; runs `rq3_windows_m5-d4c8661645ad` (+ byte-identical `-rerun`) |
| R30 | No information from after a window: forecasts read no data after the window's last target; a window's simulation reads nothing after its look-ahead and only the labelled oracle reads the look-ahead | `rq3.build_forecasts`, `rq3b.run_window` | `test_build_forecasts_reads_no_data_after_the_window`, `test_window_simulation_is_deterministic_and_reads_nothing_after_its_look_ahead` |
| R31 | Shared receiving capacity with hard-capped overtime and a stated deferral rule; deferred units pay holding (`dock_holding`); overtime enters the per-cycle loss used by paired tests | `simulate.simulate`, `simulate.split_capacity` | `test_capacity_two_items_by_hand`, `test_split_capacity_rule_and_deferred_units_count_in_position`, `test_capacity_hard_cap_is_never_violated_and_units_are_conserved`, `test_overtime_is_part_of_the_per_cycle_cost_used_by_the_paired_comparisons`; run `rq3_capacity_m5-71f25c75ea4f` |
| R32 | Capacity levels by a stated rule from sales visible at the window's first decision | `rq3b.capacity_levels`, config `rq3_capacity_m5.json` (`params.capacity._rule`) | `test_capacity_rule_by_hand` |
| R33 | Pack, minimum order (per item), budget, storage and expediting active with stated, documented values; units added/cut and binding reviews reported per constraint | `simulate.round_order/allocate/_rounded`, `simulate.Expediting`, `rq3b.constraint_values`, config `rq3_constrained_m5.json` (`params.constraints._rule`) | `test_per_item_pack_and_minimum_order_by_hand`, `test_rounding_added_units_binding_reviews_and_review_gross_by_hand`, `test_constraint_rule_by_hand`, `test_expediting_rule_covers_the_shortfall_until_the_regular_order_arrives`, `test_expediting_is_applied_to_every_deployable_policy_but_never_the_oracle`; run `rq3_constrained_m5-b83c274dbe7f` |
| R34 | Pooled paired comparisons over windows (moving-block bootstrap + DM-HLN, BH exploratory, Holm confirmatory) | `rq3b.pooled_comparisons` | `test_pooled_comparison_stacks_windows_and_totals_match` |
| R35 | Decomposition: window MASE, scaled bias, calibration (share ≤ q_τ) beside cost and gap to oracle per source and window; descriptive only | `rq3b.kind_windows` → `decomposition.csv` | runs `rq3_windows_m5-d4c8661645ad` (+ byte-identical `-rerun`) |
| R36 | Optional Chronos-2 rolling source, context only up to each cutoff, training-data overlap labelled | `rq3._cv_chronos` (`params.chronos2`) | `test_chronos_source_gets_only_context_up_to_each_cutoff`; run `rq3_chronos_m5-ff5414736683` |
| R37 | Every P3b run deterministic and verified | same config twice → byte-identical outputs; `verify` | `-rerun` directories compared with `cmp` (RESULTS_RQ3B_DEV.md) |
| R38 | ALFRED loaded with full paging; clipped, incomplete, dateless or duplicate responses refused (no assumed-lag fallback); key never stored | `rq1_data.fetch_alfred`, `rq1_data.alfred_pages_rows` | `test_rq1.py::test_alfred_pages_are_joined_and_incomplete_clipped_or_dateless_responses_refused`; manifests of `us_retail_alfred`, `us_indicators_alfred` (INDPRO 2 pages) |
| R39 | Bundesbank real-time vintages and GDELT cached with manifest (URL, time, sha256, licence); runs read only the cache and record every file's sha256 | `rq1_data.fetch_bbkrt/fetch_gdelt/load_*`, `rq1_sources.SOURCES`, `harness.run` (`_inputs` merged into the manifest) | `verify` on every RQ1 run (RESULTS_RQ1_DEV.md §7) |
| R40 | A feature uses only rows with `available_at` ≤ the cutoff C(t), per training row | `rq1.ext_features`, `rq1_data.as_of`, `rq1.lag_features`, `rq1.text_features` | `test_a_value_published_after_the_cutoff_is_never_used`, `test_a_later_revision_of_an_earlier_month_is_never_used`, `test_shifting_every_availability_date_forward_removes_the_feature`, `test_target_lags_use_the_target_as_published_at_each_cutoff`, `test_text_month_is_usable_only_from_the_second_day_of_the_next_month` |
| R41 | End to end: rows published after the last cutoff never change a history/real-time forecast (the oracle may change); deterministic; verified | `rq1.run_rq1` | `test_end_to_end_is_deterministic_verified_and_blind_to_rows_published_after_the_last_cutoff` |
| R42 | Ablation history / real-time / leaky oracle, tuned LightGBM (inner validation per origin × horizon × variant) + ridge ARX, like-for-like rows; MASE, scaled bias, skill per horizon | `rq1.run_rq1`, `rq1._task`, `rq1._metrics` | runs `rq1_indicators_de-12b76bc3a4e0`, `rq1_indicators_us-290aca325f13` |
| R43 | Confirmatory family fixed before results (Holm within 4 horizons), exploratory BH | `rq1._comparisons` (`family` column, `verdict_holm`) | §13.4; `comparisons.csv` of each run; `test_end_to_end_...` checks the confirmatory pair |
| R44 | Placebo random walks (matched step s.d.) and time-shuffled indicators with the real publication dates; chance-win rate | `rq1.placebo_vintages`, `results.json` `placebo_summary` | `test_controls_keep_the_publication_pattern_and_have_no_revisions[placebo,shuffled]` |
| R45 | Text track from GDELT, availability day 2 of the next month; partial downloads kept part-wise; undefined features refuse the run; no synthetic substitute | `rq1_data.gdelt_rows`, `rq1.text_features`, `rq1.run_rq1` | `test_a_theme_with_only_one_part_downloaded_gives_only_that_part_and_no_nan_column`, `test_a_text_run_whose_text_features_are_never_defined_is_refused`; run `rq1_text_us-a9bfdebfbe4a` |
| R46 | Shock window 2020-03 … 2021-06 reported separately | `rq1._metrics` (`regime`), shock comparisons | RESULTS_RQ1_DEV.md §5 |
| R47 | Every P2 run deterministic and verified | same config twice → byte-identical outputs | `-rerun` directories compared with `cmp` (RESULTS_RQ1_DEV.md §7) |
| R48 | ≥ 60 report cases from real development run outputs, seeded stratified selection incl. hard cases | `rq4_facts.build` (§14.1) | run `rq4_reports-*` `fact_sheets.jsonl`, `results.json` `flags` |
| R49 | Deterministic rule-based template report from the fact sheet (baseline arm, product feature) | `rq4_check.template` | `test_template_reports_pass_their_own_checker`; all template reports of the run pass |
| R50 | Automatic checker with the pre-stated rules of §14.3 | `rq4_check.check` | `test_checker_on_hand_written_good_and_bad_reports` (14 hand-written), `test_number_tolerance_*`, `test_direction_rules_*`, `test_unsupported_*` |
| R51 | Checker's own detection rate on seeded injected errors (6 kinds), with Wilson 95% intervals; false-positive rate on clean templates | `rq4_check.inject`, `rq4.run` → `detection.csv` | `test_every_injected_error_kind_is_detected_in_its_category`; run `detection.csv` |
| R52 | Product guard (`ai.unsupported`) measured on the same reports | `rq4.product_guard` | `checks.csv` `product_guard_numbers`; `test_product_guard_reads_the_day_of_an_iso_date_*` |
| R53 | AI arm with the product's prompt (imported read-only), provider interface, cached replayable store, paid arm refused without owner approval; cost estimate | `rq4_ai.py`, config `rq4_reports_ai_anthropic.json` (not run) | `test_guarded_*`, `test_paid_provider_refuses_*`, `test_prompt_is_the_products_analyst_prompt_*` |
| R54 | Paired template vs AI: exact McNemar on pass/fail, paired bootstrap 95% CI on error counts; guarded variant (one repair, else template) | `rq4._compare`, `rq4_ai.guarded`, `rq4_check.mcnemar_exact/paired_bootstrap` | `test_mcnemar_exact_wilson_and_bootstrap`; runs only when an AI arm ran |
| R55 | Human-rating kit: 20 cases, blind A/B, 5 criteria, key separate; marked not collected | `rq4._rating_kit` | run `rating_kit/` |
| R56 | Fault injection on the REAL approval → execution functions, fakes only for the external system, no network, no product edit | `rq4_faults.py` (§14.6) | `test_rq4_faults.py` (control-plane venv + local test DB) |
| R57 | ≥ 200 seeded trials per fault; per-fault table: correct final state, duplicate, lost, unapproved writes, audit complete, recovered without a person | `rq4_faults.run` → `summary.csv`, `trials.csv` | run `rq4_faults-*` |
| R58 | Product defects reported with file:line and a minimal reproducing test, not fixed | RESULTS_RQ4_DEV.md §B.4 | `test_demo_reject_and_approve_race_*`, `test_demo_crash_after_the_ledger_write_*`, `test_odoo_without_a_unique_key_*` |
| R59 | Every P4 run deterministic and verified | same config twice → byte-identical outputs; `verify` | `-rerun` directories compared with `cmp`; `test_end_to_end_run_is_deterministic_and_verified`, `test_a_small_run_is_byte_identical_and_verifiable` |

## 10. P0 smoke runs (development period only)

Filled from the actual runs; see the run directories under `THESIS_DATA_DIR/runs/`.

Machine: the author's Mac (Apple silicon, macOS 26.3.1), Python 3.12.13, the existing worker venv
`<VENV>` (statsforecast 2.1.1, pandas 2.3.3, numpy 2.5.3, pyarrow 25.0.1),
single-threaded model fits (`n_jobs=1` in the product wrapper). Code at commit `0da5188`. Models: naive, seasonal
naive, AutoETS. Development period only; no `--final`.

| Run | Series | Origins | Points (like-for-like) | Wall time | Peak RSS | verify |
|---|---|---|---|---|---|---|
| `smoke-m4-monthly-9f3cde597327` | 1,000 | 3 (2016-06, 2016-12, 2017-06), gap 0 | 36,000 | 405.8 s | 284.7 MB | passed |
| `smoke-de-manufacturing-64bd8f08b3a0` | 24 | 12 (2021-10 … 2024-07, every 3 months), gap 1 (measured) | 3,456 | 26.3 s | 189.5 MB | passed |

All-horizon results (horizons 1/3/6/12 pooled; development evidence only, not thesis results):

| Run | Model | MASE (seasonal, per origin) | RMSSE | scaled bias | skill vs seasonal naive | 80% coverage |
|---|---|---:|---:|---:|---:|---:|
| M4 1,000 | AutoETS | 0.725 | 1.547 | −0.156 | 0.345 | 0.806 |
| M4 1,000 | naive | 1.040 | 1.963 | −0.193 | 0.060 | 0.830 |
| M4 1,000 | seasonal naive | 1.106 | 2.401 | −0.452 | 0 | 0.809 |
| DE 24 | AutoETS | 1.156 | 0.953 | −0.267 | 0.347 | 0.700 |
| DE 24 | naive | 1.684 | 1.327 | −0.723 | 0.048 | 0.910 |
| DE 24 | seasonal naive | 1.769 | 1.453 | −0.401 | 0 | 0.635 |

Determinism on real data: a second run of each config (to a scratch directory) gave byte-identical `metrics.csv`
and `forecasts.parquet` (`cmp`). The second German run took 68.0 s because it ran alongside another job.

M5 loader check (no forecast run): the 100-item subset loads as 1,000 bottom series in 10 stores,
2011-01-29 … 2016-06-19, 1,606,561 rows; aggregation gives 1,554 nodes over 12 levels; the reserved rule
reproduces 2016-05-23. Load time 10.4 s; peak RSS 2.8 GB (the full wide sales CSV is read before subsetting).
The full 30,490-series set was not loaded in P0; expect several GB more memory.

## 11. Not verified / open

- Licences of the M4 and M5 mirrors (no licence file); Kaggle M5 rules not read in full.
- M5 runs: the loader is checked (§10) but no M5 forecast run was made in P0.
- US retail ALFRED loader: loaded in P2 (§1.4).
- Statistical tests (§6): implemented in P1 (§12.6).
- ETS for daily data is non-seasonal by the product's design; a seasonal daily ETS would need a new wrapper.

## 12. P1 additions (RQ2: calibration and reconciliation), 2026-11-12

Results: `RESULTS_RQ2_DEV.md` (development periods only; no `--final`; the ledger file still does not exist).

### 12.1 Experiment kinds
A config with `"kind"` other than the P0 default runs `experiments/rq2.py` after the same P0 checks (reserved block
removed before loading into any fit, origins placed, data lag checked) and writes `forecasts.parquet` (quantile grid
q05, q10, q25, q50, q75, q90, q95), `metrics.csv`, `comparisons.csv`, `results.json`, `skipped.json`,
`resolved_config.json` and the manifest; `verify` covers them. Timings and peak RSS are only in the manifest, so
every other file is byte-identical on a rerun. The P0 kind and its config hashes are unchanged.

### 12.2 Probabilistic metrics (per point, then averaged per cell)
- pinball ρ_τ(y−q) = max(τ(y−q), (τ−1)(y−q)); CRPS ≈ (1/K) Σ_k 2ρ_{τ_k}(y, q_k) over the K grid levels (a
  grid approximation of the CRPS integral; the grid is not uniform, so it is not the exact CRPS);
  wQL = mean_k [2 Σ_i ρ_{τ_k} / Σ_i |y_i|] (GluonTS/Chronos definition).
- interval score (Winkler) of the 50/80/90% central intervals (q25–q75, q10–q90, q05–q95):
  (hi−lo) + (2/α)(lo−y)_+ + (2/α)(y−hi)_+; coverage and width.
- Scale-free versions divide by the series' seasonal scale s_m at that origin (as MASE): `width_s`, `is_s`, `crps_s`.
- Quantiles that cross are put in order (monotone rearrangement); the count is in `results.json`.

### 12.3 Calibration methods (identical points)
native (StatsForecast's own 50/80/90% intervals, same model specifications as the product wrapper), split
conformal pooled per horizon on |y−ŷ|/s_m from the last 36 usable origins, ACI (Gibbs & Candès 2021) with
γ = 0.05 fixed in the config before the run (the paper's 0.005 suits much longer sequences than 12–84 origins), and the
product's pooled log-ratio method reusing `calibration.quantile`, `calibration._log_scores` and `calibration.bounds`
unchanged (the product issues 80% only; 50/90% use the same code at other levels). A residual calibrates origin o
only if its origin is earlier and its target was published by o + (gap+1) periods. The first `warmup_origins` origins
only build residual history and are never scored. Scored = every one of the four methods has the point.

### 12.4 Regimes (fixed in the configs before any P1 run)
- German manufacturing: by target month, shock = 2020-03 … 2021-06, calm = 2016-01 … 2019-12, other = the rest.
- M4 monthly: per series, the standard deviation of monthly log changes over the last 36 observations available at the
  first scored origin; terciles across the 300-series subset; low = bottom third, high = top third.

### 12.5 Reconciliation (M5, 100-item subset, 1,554 nodes, 12 levels)
Own implementation (`reconcile.py`): hierarchicalforecast 1.5.3 is Apache-2.0 but requires qpsolvers, which PyPI
lists as LGPL-3.0, outside the MIT/BSD/Apache rule for this environment. Base model: AutoETS(season 7, "ANA") fitted
once on the 730 days before the first base origin and run forward without refitting (StatsForecast
`cross_validation(refit=False)`), so its parameters never see later data. This is a thesis wrapper, not the product's
daily ETS (which is non-seasonal). Base forecasts at 161 consecutive daily origins; 12 scored origins 7 days apart
ending 2016-04-24 (targets to 2016-05-22). MinT covariance: shrinkage of the joint 1-step errors from the last 56 daily
origins whose targets were observed by the scored origin (out-of-sample errors, not in-sample residuals). Probabilistic:
the 56 joint h-step error vectors added to the base forecast as sample paths, each reconciled with the method's G. A
bottom series has no row before its first sale (P0 loader); inside the base window those days are filled with 0
(count in `results.json`), which keeps every node's sum unchanged.

### 12.6 Significance as applied
Per family (one run): loss difference d = loss(A) − loss(B) per (origin, series); pooled DM-HLN on the mean over series
per origin with ceil(h/spacing) − 1 autocovariances; moving-block bootstrap 95% interval (2,000 resamples, block =
lags + 1 origins, series resampled together); Benjamini–Hochberg q = 0.05 over all comparisons in the run (Holm
p-values reported too). "A better" only when BH rejects AND the interval excludes 0; otherwise "not distinguishable".
With 6–12 scored origins the tests have little power: "not distinguishable" is not evidence of equality.

### 12.7 Inner validation (LightGBM, M4 300 series)
36 settings (3 lag sets × target transform none/log1p/first difference × 4 LightGBM parameter sets), chosen per outer
origin by `MLForecast.cross_validation` inside that origin's training window (3 inner origins 6 months apart, h = 12),
inner score = mean scaled absolute error. Per-origin selection was fast enough (`rq2_inner_validation` manifest).
Compared with the product's own `evaluate._lgbm` (fixed `LGBM_PARAMS`, product lags) and seasonal naive.

### 12.8 Foundation models
`amazon/chronos-2` revision `29ec3766d36d6f73f0696f85560a422f50e8498c`, Apache-2.0 (model card metadata), weights at
`THESIS_DATA_DIR/models/chronos-2/` (model.safetensors sha256 `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42`,
477,930,472 bytes), run with chronos-forecasting 2.0.1 `Chronos2Pipeline`, CPU float32. Chronos-Bolt-Small is the
product's installed copy. Training-data overlap: the Chronos-2 card lists "Subset of Chronos Datasets" and "Subset of
GIFT-Eval Pretrain"; the Chronos Datasets collection contains `m4_monthly` and `m5`, GIFT-Eval Pretrain contains `m5`.
M4/M5 zero-shot scores are therefore not clean out-of-sample evidence.

## 13. P2 pre-registration (RQ1: external information under real publication delay), 2026-11-13

Written before any RQ1 forecast was run (data were downloaded first, only to confirm series IDs and vintage counts);
committed in `d410cea` after two 2-origin scratch probes, which changed the US gap and the history lags (RESULTS_RQ1_DEV.md §2).
Code: `experiments/rq1.py` (kinds `rq1_indicators`, `rq1_text`), `rq1_data.py` (download + cached loading),
`rq1_sources.py` (file checksums). Development periods only; `--final` is never used.

### 13.1 Information timing
At outer origin O (last target month), the forecast is issued at the cutoff C(O) = O + (gap+1) months, the same
cutoff `baseline.training_at` uses. An external row is usable only if `available_at <= C`. For a training row at
pseudo-origin t the external features are those usable at C(t) (real-time vintages per training row, not the
latest vintage), and the label month t+gap+h must be published by C(O). gap = 1 for the German set; gap = 2 for
the US set, because `check_gap` measured a maximum first-release lag of 46 days (shutdown-delayed releases), which
refuses gap 1.

### 13.2 Indicators (stated before results)
- German manufacturing (24 Eurostat divisions, targets as in §1.3): Bundesbank real-time database, calendar and
  seasonally adjusted: orders received industry (`bbk-orders-industry`), domestic (`bbk-orders-domestic`), foreign
  (`bbk-orders-foreign`), production excl. construction (`bbk-production`). Reason: orders lead turnover by one to
  several months; production is the closest monthly activity measure. Availability = release date + 1 day (BBKRT key).
  ifo-type survey indicators are not in BBKRT and the ifo data are licensed, so none is used.
- US retail (13 Census advance NSA series, §1.4): ALFRED `UMCSENT` (consumer sentiment: demand expectations),
  `UNRATE` (labour market), `INDPRO` (activity), `CPIAUCNS` (prices: nominal sales move with prices).
  Availability = ALFRED realtime_start + 2 days.
- Features per indicator (identical for every variant): log change over 1, 3 and 12 months at the latest month
  available, and that month's age in months.

### 13.3 Variants and models
history only; + indicators real-time; + indicators leaky oracle (final vintage of month t+gap, no delay);
+ placebo (10 draws: Gaussian random walks in logs, step s.d. = s.d. of the real final monthly log changes, each
month published on the real indicator's first-release date); + time-shuffled real indicators (5 draws: the real
final monthly log changes in random order, same publication dates). Models: LightGBM (direct, pooled, one model
per horizon; parameter set chosen per origin × horizon × variant by inner validation on the last 12 label months
inside the training rows, from the 4 parameter sets of `rq2_inner_validation`) and a ridge ARX reference
(standardised features, month dummies, alpha 1.0). All variants train on the same rows. Seasonal naive is the
skill reference and the MASE scale is the seasonal (m=12) scale of the target history known at C(O).

### 13.4 Tests (fixed now; none added after results)
- Confirmatory, per dataset: LightGBM real-time vs LightGBM history, scaled absolute error, horizons 1, 3, 6, 12
  (4 tests). Holm at 0.05 within the 4; the verdict needs Holm rejection AND a block-bootstrap 95% interval
  excluding 0 (§12.6 otherwise).
- Text track, confirmatory per dataset: LightGBM (real-time indicators + text) vs LightGBM real-time indicators,
  horizons 1, 3, 6, 12 (4 tests), same rule.
- Exploratory (BH over the rest of the run): the ARX versions; oracle vs real-time and oracle vs history; real-time
  vs every placebo / shuffled draw; every draw vs history; the shock window (targets 2020-03…2021-06, German set
  and US set alike, same pairs).
- Placebo rule: an indicator set "works" only if (i) the confirmatory test favours real-time AND (ii) real-time
  has a lower MASE than every placebo draw (empirical p = (1 + #draws ≤ real) / 11). The share of draws beating
  history is reported as the chance-win rate.

### 13.5 Text (GDELT DOC 2.0, stated before download)
Themes: German (`sourcelang:german`) "Kurzarbeit", "Auftragseingang", "Lieferengpässe"; US (english) "retail
sales", "consumer spending", "layoffs". Monthly volume share (matches per million monitored articles) and mean daily
tone; available 00:00 UTC on the 2nd day of the next month. Features: log share minus its mean over the previous
12 months; tone; 1-month tone change. GDELT DOC timelines start 2017-01, so the text runs use pseudo-origins from
2018-01 and their own (later) outer origins; the text ablation is history → + indicators → + indicators + text on
that common sample, plus 5 time-shuffled text draws (whole months permuted). Caveat fixed in advance: GDELT counts
are one 2026-11 snapshot, not vintages; whether GDELT's monitored corpus was backfilled is not verifiable.

### 13.6 Origins
German set: outer origins every 3 months 2010-04 … 2024-07 (58), pseudo-origins from 2002-01. US set: every 3
months 2016-01 … 2024-07 (35), pseudo-origins from 2013-06 (component vintages begin 2013-05-13). Text runs:
German 2020-01 … 2024-07, US 2020-01 … 2024-07 (every 3 months). US reserved block: 2025-10 … 2026-09.

## 14. RQ4 (report accuracy and workflow reliability), 2026-11-13

This section of the protocol (report cases, template report, report checker rules, AI arm, comparisons, fault
injection on the approval and execution path, and the post-hoc checker amendment) is not part of this public
repository. Its code, configurations and run records are not included either.

## 15. P10 rule: early signals tied to the target (RQ1), 2026-11-19

**Status.** Written after the §13 results and the Iowa results were known, so this is a later test and is reported
as one. The rule is fixed and committed before any signal file is downloaded and before any forecast is run. It
does not use Iowa data; it is not a further attempt at the Iowa outside factors (PROTOCOL_IOWA_OPS D12.1 stays
closed). Author's choice of the three pairs: 2026-11-19. Sources read first: the project control notes §18.

**Why.** §13 tested general indicators that are published as late as the target or are not tied to it, and found no
gain. Published gains (Choi & Varian 2012; Brave et al., Chicago Fed 2021; Cox et al., Destatis 2018) all use a
signal that is (a) tied to the target and (b) known before the official figure. This rule tests that case and how
far ahead the gain holds.

**Thesis sentence this can support (RQ1).** "A signal improves the forecast when it is tied to the target and is
known before the official figure; the gain holds up to k months before the target month and not beyond."
**Expected before the run:** A passes at k = 0 and 1, perhaps 2, not 3. B units pass at k = 0 only; search weak.
C passes at k = 0 at most.

### 15.1 Pairs

| Pair | Target (on disk) | Signal (new download) | Signal timing |
|---|---|---|---|
| A | `RSGASSN`, US gasoline stations, `us_retail_alfred` | `GASREGW`, weekly US regular gasoline price (EIA via FRED/ALFRED) | available = ALFRED `realtime_start` + 2 days |
| B1 | `RSMVPDN`, US motor vehicle and parts dealers, `us_retail_alfred` | `TOTALNSA`, total vehicle sales in units, not seasonally adjusted (BEA via ALFRED) | available = ALFRED `realtime_start` + 2 days |
| B2 | `RSMVPDN` | Google Trends, United States, categories "Trucks & SUVs" and "Auto Insurance" (the two Choi & Varian use), from 2004 | week end + 3 days; one snapshot, no vintages |
| C | `bbk-production`, German production excluding construction, `de_indicators_bbkrt` (real-time vintages) | truck toll mileage index, monthly, calendar and seasonally adjusted (Destatis / BALM) | the real release date where the source gives it, else month end + 15 days, marked "assumed"; one snapshot, no vintages |

Fallbacks, fixed now: if a series id does not exist or has no vintages, the nearest official series is used and
the change is listed under "Deviations" in the results file. If B2 cannot be obtained without an account, a key
or a paid service, B2 is recorded as "not obtained" and not run. Nothing is replaced silently.

New data go only to `THESIS_DATA_DIR/early_signals_20261119/`, raw files with `manifest.json` (URL without key,
time, sha256, licence), checksums in git. No Iowa data are fetched.

### 15.2 Forecast timing

Target month T, k = 0, 1, 2, 3. Issue date: US pairs **day 8 of month T + 1 − k**; German pair **day 15 of month
T + 1 − k**. A value is usable only if its `available_at` is on or before the issue date. Target history is the
vintage as known on the issue date (`rq1_data.as_of`), for every training row. L is the latest target month
published by then.

- k = 0: the month is over, the official figure is not out yet.
- k = 1: early in the target month.
- k = 2 and 3: one and two months before the target month.

### 15.3 Models

- **M0, history only** (Choi & Varian's seasonal AR, with log y(L−12) added because L is not always T − 1):
  log y(T) = a + b1 log y(L) + b2 log y(T−12) + b3 log y(L−12), OLS, expanding window, training targets from 2006-01.
- **M1 = M0 + two signal features.** s* is the signal's value for month T when all of month T is available at the
  issue date (monthly mean for weekly data), otherwise the latest value available. Features: log s* minus the log
  of the signal's mean in month L; log s* minus the log of the signal twelve months before the period of s*.
- **Other history-only methods, same vintage and issue date:** seasonal naive and ETS (the product's wrapper).
- **Controls, same model as M1:** 10 placebo signals (Gaussian random walks in logs with the real signal's step
  standard deviation and release dates, seeds 1–10) and 5 shifted copies (the real signal moved back 7, 13, 17, 23
  and 29 months).
- **Ceiling (exploratory):** M1 with the signal's true value for month T at every k.

### 15.4 Origins and metric

Target months, every month: US 2014-01 … 2025-09 (141); Germany 2012-01 … 2025-09 (165). The last 12 months
2025-10 … 2026-09 are scored separately as a second reading and are not part of the test; the US block was already
opened once for other models (§7). Scoring value: the latest vintage. Metric: scaled absolute error with the
seasonal (m = 12) scale of the history known at the issue date (§5); the mean absolute percentage error is also
reported, for comparison with the published figures.

### 15.5 Test and pass rule (none added after results)

Confirmatory family: M1 against M0 for each signal (A, B1, B2 if run, C) at k = 0, 1, 2, 3: 16 tests, 12 without
B2. DM-HLN on the loss differences across target months with k + 1 autocovariances, Holm at 0.05 over the whole
family, and the moving-block bootstrap 95 % interval (block 12, 2,000 draws, seed 0).

A signal **passes at k** only if all three hold:
1. Holm rejects in favour of M1 and the bootstrap interval excludes 0;
2. M1's mean error is below every placebo and every shifted copy at that k;
3. M1's mean error is below M0, seasonal naive and ETS at that k.

Otherwise it does not pass at that k, and the results file says which condition failed.

Exploratory, marked as such: results without the shock window (targets 2020-03 … 2021-06) and inside it; the
ceiling; M1 against ETS as a paired test; the second reading on 2025-10 … 2026-09.

### 15.6 Decision leg (RQ3)

Run only for a signal and k that pass §15.5. Its rule is written and committed as §15.7 before it is run.

### 15.7 Decision-leg rule for pair A (RQ3), 2026-11-19, written after the §15.5 result and before any cost run

**Known when this was written:** run `rq1_early-a5fc20b6e0c6`: A passes §15.5 at k = 0..3 against M0; against ETS
the gain is clear at k = 0 and 1, not significant at k = 2, absent at k = 3. No cost number has been computed.

**What is simulated.** The existing simulator (`experiments/simulate.py`, unchanged), one item, periods = months,
demand = the latest vintage of `RSGASSN` (US $ million per month, standing in for a fuel retailer's monthly demand).
Lost sales, review every month (R = 1), pack size 1, no minimum order, order cost 0, holding cost 1. **All costs,
lead times and the starting stock are stated inputs, not data** (as in RESULTS_RQ3_DEV). The starting stock follows
the rule `rq3.py` uses; the implementer records it.

**Timing.** The order for month T is placed on the issue date of month T − 1 (day 8) and arrives at the start of T
(lead time L = 1). It can only use the k = 2 forecast of T. k = 0 and k = 1 forecasts come after the month has
started and cannot serve this decision; that is stated in the results. Sensitivity: L = 2 (order on day 8 of
T − 2, forecast path = k = 2 forecast of T − 1 and k = 3 forecast of T).

**Forecast sources:** seasonal naive, ETS, M0, M1 (the §15 forecasts as issued, no refit, no new model), and the
perfect-foresight reference. **Uncertainty:** forecast plus each of the last 24 own forecast errors (in logs) whose
targets were published by the issue date; for L = 2 joint two-month error paths. **Policies:** `quantile` (order
up to the τ = p/(p + h) quantile of window demand; main) and `point` (k = 1; second). **Shortage to holding
ratio:** 10 (main); 2, 5, 20 (sensitivity), as in `configs/rq3_inventory_m5.json`.

**Months simulated:** 2016-01 … 2025-09 (117); the first 24 forecast months only fill the error pool.

**Test (2 confirmatory, Holm at 0.05):** monthly total cost, quantile policy, L = 1, ratio 10: M1 against ETS, and
M1 against M0. DM-HLN with 1 autocovariance, moving-block bootstrap (block 12, 2,000 draws, seed 0). "M1 lowers
cost" only if Holm rejects and the interval excludes 0, for both pairs. Everything else (point policy, other
ratios, L = 2, shock window in and out, fill rate, split into holding and shortage) is reported as exploratory.

**Expected before the run:** M1 below M0 clearly; M1 below ETS by a small margin that the test may not confirm.

Code: `experiments/rq1_early_cost.py`, config `configs/rq1_early_cost.json`, tests `tests/test_rq1_early_cost.py`
(no forecast or error issued after the order date is used; same seed, same output). Results appended to
`RESULTS_RQ1_EARLY.md` as its own section. No `--final`.

### 15.8 Follow-up to §15.7: order level from a calibrated quantile (exploratory), 2026-11-19

**Status.** Written after the §15.7 result (run `rq1_early_cost-cbab464b6907`: no cost gain; the pump-price model's
order level covered demand in 71.6 % of months against a target of 90.9 %). Everything here is a follow-up and is
reported as exploratory, with sizes and intervals and **no pass or fail verdict**. The §15.7 result stands unchanged.
Why this form: Goltsos et al. (2022) and Huber et al. (2019): the order level should come from a forecast of the
needed quantile, and methods are compared on stock against service at several targets.

**Unchanged from §15.7:** simulator, demand series, L = 1, order on day 8 of the month before with the k = 2
forecast, months 2016-01 … 2025-09, starting stock, sources (seasonal naive, ETS, M0, M1, perfect foresight), costs
as stated inputs.

**Two ways to set the order level, each at the targets τ = 0.80, 0.85, 0.90, 0.95, 0.975 and at 10/11:**
1. **Adaptive calibration, same for every source.** Order level = forecast × exp(q), q = the empirical α-quantile of
   that source's own past log errors known at the order date (all of them, at least 12). α starts at τ and is updated
   after each month whose target is published: α ← α + 0.05 × (τ − c), c = 1 if that month's demand was at or below
   its order level, else 0; α kept inside [0.5, 0.999]. This is the one-sided form of the adaptive method already in
   the thesis (`conformal.calibrate`, gamma 0.05); only values known at the order date are used.
2. **Direct quantile regression, M0 and M1 only.** The M0 and M1 regressions of §15.3 fitted for the τ-quantile
   (linear quantile regression, expanding window, same rows and timing as §15.3) instead of the mean.
For reference, the §15.7 band (last 24 errors) at the same targets.

**Reported, per source, method and target:** share of months with demand at or below the order level (against τ),
fill rate, mean stock on hand, lost units, mean holding and shortage cost at ratio 10. **Main readings:** (a) how
close each method's coverage is to its target; (b) mean stock on hand at a matched fill rate of 0.99, by linear
interpolation over the targets, per source (stated as "not reached" if 0.99 lies outside a source's range);
(c) at the 10/11 target: monthly cost of M1 against ETS and against M0 in percent, with the moving-block bootstrap
95 % interval (block 12, 2,000 draws, seed 0). With and without the shock window 2020-03 … 2021-06.

**Expected before the run:** adaptive calibration brings every source's coverage close to its target; the cost gap
of M1 to ETS shrinks or turns; any gain against ETS is small with an interval that includes zero.

Code: `experiments/rq1_early_cost2.py`, config `configs/rq1_early_cost2.json`, tests `tests/test_rq1_early_cost2.py`
(the α update and every quantile use only values known at the order date; same seed, same output; one hand-computed
case). Results appended to `RESULTS_RQ1_EARLY.md` as its own section.

### 15.6.1 Code and results

`experiments/rq1_early_data.py` (download, cache, load), `experiments/rq1_early.py` (run), config
`configs/rq1_early.json`, tests `tests/test_rq1_early.py` (timing: a value published after the issue date must not
change a forecast; placebo and shift construction; determinism). Results: `RESULTS_RQ1_EARLY.md`, every number
copied from the run directory. No `--final`.

## 16. P11 rule: known-answer check on store data with prices and deals (RQ1, RQ3), 2026-11-19

**Status.** Written after all earlier results, before any Dominick's file is downloaded. Purpose: a check on data
where published work reports a clear answer, to tell whether the small gains found on Iowa and M5 are a property of
those data or a weakness of the method. Reported by size with intervals; one pooled test.

**Published answer this is checked against.** Iyer & Dabbeeru (arXiv 2610.25170v3, 17 Nov 2026), Dominick's Finer
Foods, six categories, 8-week forecasts in six rolling windows Dec 1995 – Nov 1996 after 156 training weeks: removing
the promotion plan makes the item-by-store scaled error of LightGBM worse by +0.075 (analgesics) to +0.195 (soft
drinks); setting the price to the regular price by +0.037 to +0.168 (their Table 20; read through a tool summary,
to be checked against the paper before it is cited). The design below follows theirs where the summary states it.

**Thesis sentence this can support.** "On store data where prices and deals move demand, the same forecasting step
finds a gain of X %; the small gains on the Iowa and M5 data therefore reflect those data."
**Expected before the run:** pooled error falls by 10 to 20 % with the price and deal plan; the gain is largest in
soft drinks, cheese and frozen entrees and smallest in analgesics.

### 16.1 Data
Dominick's Finer Foods, Kilts Center for Marketing, University of Chicago Booth School of Business (academic
research use; acknowledgement required; raw data not redistributed and not put into the public product). Movement
and UPC CSV files of six categories: cheese (`che`), snack crackers (`sna`), soft drinks (`sdr`), bottled juice
(`bjc`), analgesics (`ana`), frozen entrees (`fre`), into `THESIS_DATA_DIR/dominicks_20261119/` with manifest and
checksums. Rows with the manual's validity flag off are dropped. Units = `MOVE`; unit price = `PRICE / QTY`; deal =
the `SALE` code (bonus buy, coupon, price reduction), as one flag and as its three codes. Prices are cleaned as in
the paper (a price more than five times above or below a fifth of the item's median across stores that week, with
at least three stores, counts as not recorded; the store's last good price is used).

**Series.** Per category the 300 item-stores with the most units in the training weeks among those with a valid row
in at least 80 % of the training weeks: 1,800 series. A week without a valid row is a missing value, not zero.
**Weeks.** Training starts in the first week of September 1992. Targets: six 8-week windows, December 1995 to
November 1996 (48 target weeks); each window is forecast from the week before it, horizons 1 to 8.

### 16.2 Forecast variants (direct pooled LightGBM as in `rq1_t1_m5.py`, one model per horizon, per category)
- **H**: history only (the T1 history features on the weekly scale: lags, rolling means, week of year).
- **H+P**: H plus the plan for the target week: price as a share of the regular price (the item's highest price in
  the last 12 weeks), the deal flag and its three codes. The plan is the retailer's own and is taken as known at the
  forecast date, as in the paper and as the M5 prices and events. **This is the firm's own plan, not an outside
  signal; the results say so.**
- **H+P_last**: H plus the same columns at their last known values (no knowledge of the plan).
- **Controls:** H+P with the plan moved by 26 weeks; H+P with the plans exchanged between items of the same
  category and store (seeds 1 to 3).
- **References:** seasonal naive (52 weeks), naive, ETS (non-seasonal, the product wrapper).
Parameter set by inner validation on the last 8 training weeks, from the 4 sets of `rq2_inner_validation`.

### 16.3 Reading (Part A)
Scaled absolute error and RMSSE per item-store (scales from the training weeks), per category and pooled.
**One test:** pooled H+P against H, scaled absolute error, mean over series per target week (48 weeks), DM-HLN with
7 autocovariances, moving-block bootstrap 95 % interval (block 8, 2,000 draws, seed 0). **The method counts as
having found the known answer** if pooled error falls by at least 5 %, the interval lies below zero, H+P is below
every control, and the gain in soft drinks exceeds the gain in analgesics. Everything else is reported by size
with intervals: per category, H+P_last against H, each variant against ETS, weeks with and without a deal.

### 16.4 Decision reading (Part B), run after Part A whatever its result
The existing simulator, all 1,800 items, weekly review, lead time 1 week, lost sales, holding 1 per unit-week,
shortage to holding 10 (2, 5, 20 as sensitivity); costs and starting stock are stated inputs. Order level by the
adaptive calibration of §15.8 (same for every source), targets 0.80 to 0.975 and 10/11. Sources: H, H+P, ETS,
seasonal naive, perfect foresight; the order for week t uses the horizon-2 forecast issued two weeks before.
Reported: coverage against target, fill rate, mean stock; total cost of H+P against H and against ETS in percent
with the block-bootstrap interval over weeks (mean over items per week); stock at a matched fill rate. Limit stated
in advance: the data record sales, not demand, so a sell-out looks like low demand.

### 16.5 Robustness note, 2026-11-20, written after the Part A result and before any further run

**Known when written:** run `rq1_dominicks-958f2a5a1120`: pooled H+P against H −31.7 % (interval −36.8 to −26.0),
all four parts of §16.3 hold. Two doubts, both from the run's own files: (1) the implementer found recorded prices that
look like weekly averages (for example 1.52 between 0.99 and 1.59); a price averaged over the units sold would
carry part of the target week's demand into H+P; (2) the author's split shows a larger gain in weeks without a deal
code (−36.0 %) than in deal weeks (−25.8 %), so most of the gain comes through the price column.
**The Part A result stands as run.** The following variants are robustness readings, labelled as added afterwards:
- **H+D:** H plus the deal flag and its three codes only, no price.
- **H+Pchain:** H plus the deal columns plus the price share computed from the **other stores'** median unit price
  of the same item in the target week (the store's own target-week price is not used at all; the regular price is
  the highest such chain price of the last 12 weeks; at least three other stores, else the last known chain share).
  A store's own demand cannot enter this column.
- **H+Pcut:** H plus the deal columns plus one flag: own price at least 5 % below the regular price.
Same series, weeks, models, parameter choice, scales and bootstrap as §16.2 and §16.3; each against H, pooled and
per category, in deal weeks and other weeks. Reading fixed now: **the known answer counts as robust if H+Pchain
lowers the pooled error by at least 5 % with an interval below zero.** A diagnostic is added: per category, the
share of item-store weeks whose recorded unit price is not one of the two most frequent prices of that item and
store in the surrounding 13 weeks (a rough count of in-between prices), and the H+P gain on those weeks and on the
others.
**Part B (§16.4) then runs with the sources H, H+P, H+Pchain, ETS, seasonal naive and perfect foresight.**

### 16.6 Correction of a fault in §16.4 (author), 2026-11-20, written after the first Part B run and before the second

**What happened.** Run `rq1_dominicks_cost-0b3c2a1d2845` followed §16.4 with the order level of §15.8: forecast
times exp(quantile of past log errors). That band was made for one large monthly series. On item-store weeks with
small and zero sales, log errors are extreme; with the pool taken per category, a few items received very large
orders that never sold down. From the run's `weekly.csv`: H+P's mean stock per item rises from about 200 units to
7,153 between weeks 359 and 373, against weekly sales of about 96 units per item; its median weekly cost is 326.9
against 566.9 for H, while its mean is 1,526.9 against 615.7. **The fault is in the author's rule, not in the data
or the forecasts. That run is kept as the record of the fault and is not read as a result on the signal.**

**Corrected order level (the field's form for item-level data: a direct quantile forecast, as in the M5
uncertainty competition and Huber et al. 2019).** For H, H+P and H+Pchain: the same LightGBM, features, rows and
parameter set as the point model at horizon 2, trained with the quantile (pinball) objective at each target
τ = 0.80, 0.85, 0.90, 10/11, 0.95, 0.975; the order-up-to level for week t is that quantile forecast, not below 0.
For ETS and seasonal naive: point forecast plus the τ-quantile of the item's own additive errors on the training
weeks. No error pool across items, no multiplication. Everything else as §16.4 (simulator, 1,800 items, weekly
review, lead time 1 week, lost sales, holding 1, shortage ratio 10 with 2, 5, 20 as sensitivity, starting stock
rule, weeks simulated as in the first run).

**Reading (sizes with intervals, no pass or fail):** coverage against target per source; fill rate and mean stock
per target; total cost at the 10/11 target of H+P against H, H+Pchain against H, and each against ETS, in percent
with the moving-block bootstrap interval over weeks (block 8, 2,000 draws, seed 0), for the mean over items;
the same per category; the pinball loss of the quantile forecasts per source; stock at matched fill rates of 0.95
and 0.99 where reached. Per-item weekly rows are saved. Check before reading: no source's mean stock per item may
exceed 20 times its mean weekly sales; if one does, the cause is found and stated before any cost is reported.

**Expected before the run:** H+P and H+Pchain cost less than H, by 10 to 30 %; all three far below ETS.

Code: `experiments/dominicks_data.py`, `experiments/rq1_dominicks.py`, `experiments/rq1_dominicks_cost.py`, configs,
tests (no value of a later week enters a forecast except the stated plan columns; controls; determinism). Results:
`RESULTS_DOMINICKS.md`. No `--final`.

### 16.7 Diagnosis: why deal codes do not beat ETS at high cost ratios (2026-11-21, 13:17 CET, author), exploratory

**Status.** Written after the §19.5 result (RESULTS_DOMINICKS.md: `H+D` against ETS −18.1 % and −12.9 % at ratios 2
and 5, no difference at 10 and 20; bottled juice and soft drinks worse than ETS at ratio 10). **No new forecast and
no new simulation:** it reads the saved tables of run `rq1_dominicks_cost3-8c3d0e58a821`. It is a diagnosis; it gives
no pass or fail and changes no earlier result. An outside review suggested that the order level ignores the wider
spread in deal weeks; the LightGBM order level here is already a direct quantile forecast (§16.6), so that
suggestion is checked, not assumed.

**Read, per category and pooled, for `H`, `H+D`, `H+P` and ETS, at ratios 10 and 20 with the cost-optimal target:**
1. coverage against the target, and the pinball loss at that target;
2. the split of mean cost into holding and shortage;
3. each source's cost at every target that was simulated (0.80 to 0.975) at the same ratio, and the lowest of them.
   If `H+D` at its best target beats ETS at its best target, the loss at the cost-optimal target is a calibration
   fault of the upper quantile and not a lack of information. The best target is chosen after the fact, so this is a
   diagnostic and not a result;
4. the share of total cost that comes from the 5 % of item-weeks with the highest demand, per source.

**Expected:** in bottled juice and soft drinks `H+D` covers less than its target at 10/11 and 0.95 and pays more
shortage cost than ETS; at its best target the gap to ETS shrinks or closes.

## 17. P12 rule: leading indicators the published way on German manufacturing (RQ1), 2026-11-20

**Status.** A third run on the German manufacturing divisions, after §13 (4 Bundesbank series in LightGBM: worse)
and T1 (dynamic regression: worse). It is a **corrected method**, stated as such: the earlier runs offered four
general series at their latest value to consumer-like and industrial divisions alike, with no search over
indicators or leads. Written before any new file is downloaded. Author's go: 2026-11-20.

**Published study whose conditions are copied** (Sagaert, Aghezzaf, Kourentzes & Desmet 2018, EJOR 264(2),
method read through a tool summary of the full text, to be checked against the paper before it is cited): a
supplier to the tyre industry; monthly sales; FRED indicators, 67,851 reduced to 1,082 by the customer's markets;
LASSO, one model per series, horizon and origin; indicator lags 1 to 12, only lags at or beyond the horizon
("unconditional"); 11 seasonal dummies; indicators standardised; lambda by 10-fold cross-validation with the
one-standard-error rule; rolling monthly origins, horizons 1 to 12; benchmarks naive, seasonal naive, Holt-Winters,
ETS, ARIMA; gain 18.8 %, largest at short to middle horizons; most-chosen indicator: passenger car registrations
(the customer's market).
**What is matched:** a target whose customers are businesses; indicators from the target's own branch and its
customers' markets; many candidates; the model chooses indicator and lead; only values published at the forecast
date; the same benchmarks. **What differs and why:** 24 series and 25 years instead of 4 series and 5.5 years; the
target is the log change from the last known month (§13 convention), because index levels over 25 years trend and
a level regression would fit the trend; indicators have no vintages (one snapshot, stated as a limit).

**Thesis sentence this can support.** "Indicators chosen from a division's own branch and its customers' markets,
with their leads, improve the forecast of German manufacturing turnover at horizons of h months by X %; four
general series did not."
**Expected before the run:** tied set: 3 to 10 % lower error at horizons 1 to 6, little at 12; larger in the
shock months; the all-candidates set no better than the tied set.

### 17.1 Data
Target: `de_manufacturing` (§1.3), 24 divisions, development months to 2025-08, timing of §13.1 (gap 1).
Indicators, into `THESIS_DATA_DIR/de_leading_20261120/` with manifest and checksums:
1. **EU business and consumer surveys (DG ECFIN), industry survey by NACE division ("subsector data")**, monthly
   balances, Germany and the euro area: every monthly question offered (production trend, order books, export
   order books, stocks, production expectations, selling-price expectations, employment expectations, confidence).
   Not seasonally adjusted where offered, else as published (stated). German data come from the ifo institute.
2. The same survey's totals and main industrial groupings, and the total-sector balances of the services, retail,
   construction and consumer surveys, Germany and euro area.
3. FRED, about 50 series named in the config before the run: commodity and energy prices, exchange rates,
   passenger car registrations (Germany, EU or OECD series), activity and orders of the main trade partners.
4. The four Bundesbank series already held (§13.2).
Availability: a survey month is usable from the first day of the next month (it is published in the last days of
its own month); FRED and Bundesbank as §13. Survey history is revised by the publisher (for example the 2018
revision of German data); no vintages exist. **Limit stated in advance.**

### 17.2 Variants (one LASSO per division, horizon and origin; expanding window from 2002)
Target z = log y(T) − log y(O), T = O + 1 + h, h = 1, 3, 6, 12; O = last known month at the cutoff.
- **L (history only):** the 12 monthly log changes up to O, the two seasonal analogues of §13, 11 month dummies.
- **L+I_tied:** L plus, for the division: its own survey series (Germany and euro area), its main industrial
  grouping and the industry total, each at the 12 most recent published months (balance levels); set 3 and set 4
  as 12-month log changes at the 12 most recent published months.
- **L+I_all:** L plus every candidate of sets 1 to 4 in the same form.
All columns standardised on the training rows. Lambda by 10-fold cross-validation with the one-standard-error
rule, as the paper; seed fixed. No value published after the cutoff enters any column.
- **Controls (for L+I_tied):** 5 placebo sets (random walks with each indicator's step size and release dates,
  seeds 1 to 5) and the tied set moved back by 24 months.
- **References on the same points:** seasonal naive, ETS, seasonal ARIMA (read from run
  `rq1_t1_monthly_de-09349b40dbd3-dev2` with a checksum check where the points match, else refitted and said so).

### 17.3 Origins, small check, reading
Origins as §13.6: every 3 months 2010-04 … 2024-07 (58); 5,568 points per method.
**Small check first (rule: no design change from it, only faults fixed and listed):** 3 divisions (C20 chemicals,
C28 machinery, C10 food), 6 origins, all variants: column counts, timing test, run time, share of non-zero
coefficients. Its error figures are written to the log and are not used to change anything.
**Reading, by size with intervals:** scaled absolute error (§5) per horizon and pooled; L+I_tied and L+I_all
against L in percent with the moving-block bootstrap 95 % interval (§12.6), and against ETS, seasonal ARIMA and
seasonal naive; per division; inside and outside the shock window (targets 2020-03 … 2021-06) and for 2022-01 …
2023-06 (energy prices). **Strict reading beside it:** L+I_tied against L, DM-HLN, Holm over the 4 horizons.
**The corrected method counts as having found a gain** at a horizon if error falls by at least 3 % against L, the
interval lies below zero, L+I_tied is below every control and not above ETS. Which indicators are chosen most,
per division and horizon, is reported (share of origins with a non-zero coefficient, and the chosen lead).

### 17.3.1 Corrections after the small check, 2026-11-20, before the full run (author)

The small check (`logs/rq1_de_leading_small-20261120`, code `7b07c77`) measured about 33 hours for the full design
on this machine; the author had not sized the computation. No error figure of the small check was read. Changes,
all fixed now:
1. **Solver settings (not design):** the penalty path has 30 values instead of the library default of 100;
   convergence tolerance 1e-3; the iteration cap is raised until no fit of the small check stops unconverged.
   Before the full run the implementer reruns the small check with these settings and reports, for L+I_tied, the share
   of cells whose forecast changes by more than 1 % of the scale against the first small check (a number about the
   solver, not about accuracy).
2. **Controls:** 2 placebo sets (seeds 1 and 2) and the 24-month shift, instead of 5 placebo sets. "Below every
   control" is read on these three.
3. **Release lag where a FRED series has no early vintages:** the 90th percentile of the lags seen on its later
   months, not the largest (the largest gave 689 days for the commodity prices, which is a late back-fill and
   would keep those series out of the early years).
4. **Passenger car registrations** (the indicator the published study found most useful) were not obtained from
   FRED. They are taken from the ECB Data Portal (new passenger car registrations, Germany and euro area,
   monthly, keyless) if available; usable from the first day of the second month after the reference month. If
   they cannot be obtained, that is stated and the run goes ahead without them.
The implementer's listed deviations (December surveys usable from 15 January; training rows from 2004; contiguous
cross-validation folds; groupings as published) are accepted as they stand. If the full run still measures above
8 hours after change 1 and 2, the origins become every 6 months (29 origins) and that is stated.

### 17.4 Decision reading
Only if a gain is found at a horizon, on all 24 divisions, with its own rule written first.

Code: `experiments/de_leading_data.py`, `experiments/rq1_de_leading.py`, config, tests (timing; controls;
determinism). Results: `RESULTS_DE_LEADING.md`. No `--final`.

## 18. P13 rule: calendar events and SNAP days read by hierarchy level on M5 (RQ1), 2026-11-20

Written and committed before any code or run. Author's go 2026-11-20 after the prior-work reading (project control
notes §35). Serves RQ1 (do signals improve forecasts); no decision reading (RQ3) in this section.

**Why.** Our M5 test of events and SNAP (RESULTS_T1_DEV.md) was read at item-store level only: RMSSE −0.14 %. The M5
results paper (Makridakis, Spiliotis, Assimakopoulos 2022, "The M5 Accuracy competition: Results, findings and
conclusions", benchmark table and its discussion; text checked by the author from the PDF) reports that the same two
regressors improve exponential smoothing by 5.7 % on average: 25.5 % at level 1, 2.7 % at level 9, about zero or
negative at levels 10–12; and ARIMAX is 13 % better than ARIMA on average (level 1: RMSSE 0.374 against 0.615).
So the published gain sits at the aggregate levels, where we did not look. This section copies those conditions.

**Claim tested.** Events and SNAP days, known in advance, lower the 28-day error at aggregate levels of M5, and the
gain shrinks from the top level down.

### 18.1 Data
M5 files already on disk under `THESIS_DATA_DIR/m5` (no download). All 30,490 item-store series are summed to the M5
levels 1–9: total (1), state (3), store (10), category (3), department (7), state×category (9), state×department (21),
store×category (30), store×department (70) = 154 series. Levels 10–12 are not refitted here; the level-12 reading is
the existing RESULTS_T1_DEV.md result and is quoted beside the new table, marked as an earlier run on 1,000 series.

### 18.2 Variants (each fitted directly on each of the 154 series; forecast 28 days ahead from each origin)
- **A (published form).** Regression with seasonal ARIMA errors (weekly season), order chosen automatically by
  information criterion, same search for both: `ARIMA` (no regressors) and `ARIMAX` with exactly the two published
  regressors: number of states with SNAP on the day (0–3) and a 0/1 flag for a special event on the day.
- **A2 (secondary).** `ARIMAX2`: as ARIMAX, but SNAP is the flag of the series' own state where the series lies in one
  state (levels 2, 3, 6–9), and the event flag is split by the four event types.
- **B (our model).** One pooled LightGBM per level and horizon band with the feature sets of `rq1_t1_m5.py`: `H`
  (history) and `H+E+S` (plus events and SNAP of the target day), unchanged encoding.
- **Controls.** For ARIMAX and H+E+S: both regressors moved 14 days later; and events at random dates of the same year
  (2 draws) with real SNAP.
- **References.** ETS (automatic, weekly season) and seasonal naive (7 days).
Deviation from the paper, stated: the paper fits level 1 and spreads the forecast top-down; here every series is
fitted directly, so each level has its own with/without comparison.

### 18.3 Origins and timing
The same 8 non-overlapping 28-day origins as `rq1_t1_m5.py` (development period). No other window is opened by this
section. If PROTOCOL shows the published M5 evaluation window (d1942–d1969) as already opened, it is added as a
separate replication line beside the published level-1 figures, never pooled with the 8 origins; if it is sealed,
it is not touched and the report says so. Regressor values of a target day are calendar facts fixed years ahead; the
run still asserts that no sales value after the origin enters any fit.

### 18.4 Loss and reading
- Loss: RMSSE per series and origin over the 28 days (M5 definition: scale = mean squared first difference of the
  series' history to the origin). Level figure = unweighted mean over the level's series and the 8 origins; the
  sales-weighted mean is given beside it.
- Size: percent change in level RMSSE, ARIMAX against ARIMA and H+E+S against H, with a 95 % block-bootstrap interval
  (origins resampled; series resampled within level where the level has more than one). Sizes and intervals are the
  primary reading; per-level DM-HLN p with Holm over the 9 levels is given beside them.
- "Gain at a level" = change below zero, interval below zero, and error below both kinds of control.
- Read the ladder: whether the gain falls from level 1 to level 9 as published.
- Sanity checks before any number is reported: (i) ARIMA and ETS are in a plausible range against seasonal naive at
  every level; (ii) control variants sit near the no-regressor model; (iii) a gain above 15 % at levels 2–9 is treated
  as a possible fault and the timing assertion and the regressor alignment are re-checked first (level 1 is published
  at about 25–39 %, so a large level-1 gain is expected, not suspicious by itself).
- Limit named in advance (rule 7): level 1 is one series with 8 windows; its interval will be wide and it cannot
  settle anything alone. Levels 2–9 carry the reading.

### 18.5 Small check before the full run
Levels 1–3 (14 series), 2 origins, all variants: confirm the pipeline, print the RMSSE table, and estimate the full
run's time. If the estimate is above 3 hours the implementer stops and reports. No error figure from the small check is
read as a result.

### 18.5.1 Corrections after the small check, 2026-11-20, before the full run (author)

The small check (run `rq1_m5_levels_small-c2ba08f69c48`, code `4d73985`) estimated the full run at about 5.6 hours and
the implementer stopped as §18.5 says. Its figures are not results. Two things are corrected, both the author's fault in §18:

1. **Time limit.** The 3-hour limit was set without sizing the ARIMA search on daily series (author's fault). The full
   design is kept and the limit is raised to 8 hours; the run is local and costs nothing but time. No history cut.
2. **The controls cannot separate SNAP from events.** The random-date control keeps the real SNAP days, so in the small
   check it moved with the real regressors. Added to variant A, same order search: `ARIMAX_S` (SNAP regressor only) and
   `ARIMAX_E` (event flag only). To hold the time, the random-date control is reduced from 2 draws to 1. The reading
   "gain at a level" for ARIMAX stays as written (below the shift control and the random draw); the split into SNAP
   and event is reported beside it with sizes and intervals, for every level.

The replication line on the published window (already opened, FINAL_LEDGER rows 4, 5, 6, 8) is run after the full
run, separately, and never pooled. Technical choices reported by the implementer (statsforecast AutoARIMA with the same
stepwise search for every variant; full history for ARIMA and ETS, 730 days for LightGBM; SNAP as state count where
a series spans all states; constant regressor columns dropped) are accepted as deviations and listed in the results.

## 19. P14 rule: SNAP on M5 by category, source split in LightGBM, and a capacity-cost reading (RQ1, RQ3), 2026-11-20

**Status.** Draft written 2026-11-20, 23:30 CET, after the §18 result and before any code or run. Released 2026-11-20, 23:34 CET, after
the author saw the summary of this section and said "okay go"; no code existed at release. All origins here are development data;
nothing in this section is a blind final test (the 8 origins of §18 and the window d1942–d1969 have been seen).

**Why.** §18 found that SNAP days lower ARIMA error at levels 1–9. Four things are open: (a) whether the gain sits in
food, the only goods SNAP pays for; (b) why LightGBM and ARIMA name different sources, which could not be read because
LightGBM had no SNAP-only and event-only variant (author's design gap in §18.5.1); (c) the §18 rule let a level with one
series and 8 origins pass while its DM-HLN Holm p was 0.62 (author's fault: the interval rule was not checked against
the test); (d) no decision-cost reading exists for an outside signal on many series.

**Published conditions copied (working rule 1), and what was not read.** Forecast side: M5 results paper (events and
SNAP as regressors by level), as in §18. Decision side: Steinker, Hoberg and Thonemann (2017, Production and
Operations Management 26(10)) use a sales forecast with an outside signal (weather) to plan fulfilment-centre
workforce and report the change in excess cost. **Only the abstract was read (paywalled); the cost function below is
the standard capacity form with regular and overtime cost and is the author's wording, not copied from the paper.** The
full text is needed before the result is cited.

### 19.1 Data and series
Dataset `m5_levels` as in §18.1. Series used: level 3 (10 stores), level 8 (30 store×category), level 9
(70 store×department), plus levels 4, 5 and 6 for the category reading. Level 1 and 2 are not used for any pass rule.

### 19.2 Origins
17 origins 28 days apart, the last window ending 2016-05-22. The first 4 are warm-up only (they supply forecast errors
for §19.4 and are never scored). The 13 scored origins cover 364 days, one full year, including the 8 of §18.

### 19.3 Variants
- ARIMA family (same search as §18.5.1): `arima`, `arimax_s` (SNAP count). Control `arimax_s~perm`: SNAP days
  permuted within each month (same number of days per month, seed fixed in the config). The 14-day shift is dropped as
  a control because it stays correlated with the real calendar (−0.33 to −0.49 per state).
- LightGBM family (grid of §18): `H`, `H+S`, `H+E`, `H+E+S`, each also with a day-of-month feature in every variant
  (`Hd`, `Hd+S`, `Hd+E`, `Hd+E+S`). Control `Hd+S~perm`.
- Benchmarks: `ets`, `seasonal_naive_7`.

### 19.4 Readings and rules
Score and interval as in §18.4 (RMSSE; two-way bootstrap over origins and series, 2,000 draws), plus DM-HLN with
Holm within each family of comparisons. **A gain is stated only if the interval is below zero and Holm p < 0.05 and
the change is below the permuted control.** Size and interval are reported beside every verdict.

- **A. Category reading (RQ1).** `arimax_s` vs `arima` and `Hd+S` vs `Hd`, separately for FOODS, HOBBIES and
  HOUSEHOLD series at levels 4, 5, 6, 8, 9. Expectation fixed now: a gain in FOODS, none in HOBBIES. "Food-specific"
  is stated if FOODS shows a gain under the rule and the interval of (FOODS change − HOBBIES change) is below zero.
  The exploratory split of 2026-11-20 on the §18 run (FOODS −6.1 to −13.2 %, HOBBIES −0.2 to +0.1 %) was seen before
  this rule; it is reported as the reason for the rule, not as its test.
- **B. Source reading in LightGBM (RQ1).** `Hd+S` vs `Hd`, `Hd+E` vs `Hd`, `Hd+E+S` vs `Hd+S`, and the same without
  day-of-month, at levels 3, 8, 9.
- **C. Capacity cost (RQ3).** For each series, origin and day 1–28 a capacity `C` is fixed at the origin:
  `C = point forecast × (1 + q)`, where `q` is the empirical quantile, at the level given by the cost ratio, of the
  model's own relative errors at earlier origins (same series, horizon bands 1–7, 8–14, 15–28; at least 4 earlier
  origins). The same method is used for every model. Daily excess cost against perfect knowledge:
  `c_o · max(C − y, 0) + c_u · max(y − C, 0)`. Ratios `c_u / c_o` fixed now: 0.5 (overtime at 1.5 times regular pay),
  1 (temporary staff at 2 times), 3 (unserved demand). **Primary ratio: 1.** (Author's recommendation of 2026-11-20 as the neutral case; the author answered "okay go" without naming another.)
  Pairs: `arimax_s` vs `arima`, `Hd+S` vs `Hd`, at levels 3, 8, 9, for all series and for FOODS series. Cost change in
  percent with interval and DM-HLN Holm p. Coverage of `C` is reported per model; if two compared models differ by more
  than 5 points in coverage, the pair is reported as not comparable.
- **Doubts named before the run (working rule 5).** (i) Stores are closed on 25 December; every reading is given with
  and without the windows that contain that day. (ii) Units at store and department level are not one product; the
  reading is a capacity (handling, staffing) cost, not an inventory cost, and no stock is carried over. (iii) The
  cost ratios are assumptions, not a retailer's figures.

### 19.5 Dominick's, deal codes only (RQ3)
The cost reading of §16 is repeated with deal codes only (no price), same code and rule, as the open item of §16.5.

### 19.6 Small check, time and progress (working rule 4)
Before the full run: 2 stores with their categories and departments, 6 origins (4 warm-up, 2 scored). Checks:
capacity never negative; cost of `C = y` is zero; coverage between 20 % and 95 %; regressors match the raw calendar;
time per fit measured and the full run sized from it with a margin of 50 %. The full run writes a progress line per
finished task and saves partial results so that it can be resumed. If the sized time is above 10 hours, the implementer
stops and reports.

### 19.7 Dated note on §18
The §18 verdict "gain at level 1" for LightGBM (interval −34.8 to −9.3 %, Holm p 0.62, one series, 8 origins) is not
cited as a gain. The sizes and intervals of §18 stand.

### 19.8 Corrections after the small check, 2026-11-21, 00:12 CET, full run already started 00:11 CET (author)

The implementer's small check (run `rq1_m5_snap_cost_small-f64abd840928`, code `dac30a1`; its figures are not results)
passed the checks of §19.6 and sized the full run at 8.9 hours with the 50 % margin, so the run was started. Recorded
here before any full-run figure is read:

1. **Author's error in §19.3.** The LightGBM of §18 already had day of month as a feature (`rq1_t1_m5.py`, date features
   day of week, day, month). The author wrote the opposite after reading only one file. So `Hd…` is the §18 encoding and
   the plain `H…` variants are the new ones without day of month. The readings of §19.4 are unchanged. It follows that
   a missing day-of-month feature does not explain the gain of the 14-day-shifted calendar in §18; that stays open.
2. **Event pairs have no permuted control** (author's gap in §19.3). For `…+E` against its base the verdict uses the
   interval and Holm p only and is marked "no control".
3. **Accepted as the implementer implemented them:** SNAP count over the three states as the ARIMA regressor for every
   series (as §18); capacity quantile levels 1/3, 1/2, 3/4 for ratios 0.5, 1, 3; error pool from all earlier origins
   that ended before the origin; forecasts at or below zero left out of the pool; cost summed over the 28 days and the
   percent change taken on total cost (large series weigh more); Holm families per pair as listed in the implementer's
   report; "without 25 December" removes that window from scoring only.
4. **Coverage.** In the small check `arima` at store level covered 17.9 % at ratio 0.5 (target 33 %). Coverage is
   reported for every ratio in the full run, and the 5-point comparability rule of §19.4 applies to each ratio.
5. **§19.5 (Dominick's, deal codes only)** starts after this run ends; it needs the source H+D added to the cost code.

### 19.9 Later reading: capacity cost of SNAP in LightGBM without day of month (2026-11-21, 13:07 CET, author), exploratory

**Status.** Written after every §19 result was known (RESULTS_M5_SNAP_COST.md) and after an outside review asked
whether the day-of-month feature hides the SNAP gain in LightGBM. It is a later reading and is reported as
exploratory. **No new forecast is run:** it reads `cost_series_origin.csv` of run `rq1_m5_snap_cost-9b75b4c253ec`,
which already holds the cost of every model. Known when written: the forecast-error result for this pair (reading B:
−6.5, −3.5, −0.2 % at levels 3, 8, 9). Not looked at when written: the cost of `lgbm:H` and `lgbm:H+S`.

**Pairs, capacity cost as §19.4 C** (levels 3, 8, 9; all series and FOODS; ratios 0.5, 1 (primary), 3; both scored
sets; the run's own `cell` function, same bootstrap and DM-HLN, Holm per pair, ratio and set):
1. `lgbm:H+S` against `lgbm:H`: SNAP when the model has no day of month.
2. `lgbm:H+S` against `lgbm:Hd`: SNAP against day of month as two ways to carry the same pattern.
3. `lgbm:Hd` against `lgbm:H`: what day of month alone gives.

**Wording fixed now.** No permuted-calendar model was run for `lgbm:H+S`, so pair 1 has **no control**. It is
reported as size, interval, Holm p and coverage, marked "no control"; "gain (no control)" is stated for a cell only
if the interval is below zero, Holm p < 0.05 and the coverage of the two models differs by at most 5 points.
Pairs 2 and 3 are sizes with intervals only. **Expected:** pair 1 a gain at level 3 and perhaps level 8, none at
level 9; pair 3 a gain of similar size; pair 2 near zero. If pair 2 is near zero and pairs 1 and 3 are alike, this
supports the reading that day of month carries most of the SNAP pattern; it does not prove it.

## 20. P15 rule: pump price as an early signal for state gasoline sales, many states (RQ1, RQ3), 2026-11-21

**Status.** Written by the author on 2026-11-21 after the results of §15 (one national series), §16 and §19 were
known, so this is a later test and is reported as one. Author's order: 2026-11-21 ("okay go"), with the condition
that this rule is shown to him before any run. Written before any code, any forecast and any use of the signal on
these targets. **Nothing in this section is run until the author has approved it.** Development data only; no
`--final`. No Iowa data.

**Why.** §15 found that the weekly pump price improves the forecast of US gasoline-station sales in dollars, on one
series, and the cost reading on that one series showed no gain. One series cannot settle a decision question.
This rule repeats the test on every state and adds a stricter reading in which the price is not part of the target.

**What was already looked at before this rule was written (stated in full).** The two public EIA tables were
downloaded to a scratch folder and their coverage was counted. For the volume table only, the author computed the
standard deviation of the monthly change in log volume (median over states 0.056) and the seasonal-naive mean
absolute log error (median 0.051). No signal was joined to the targets and no forecast model was fitted.

### 20.1 Published basis, and what was not found

- **Coglianese, Davis, Kilian and Stock (2017), J. Applied Econometrics 32(1); read as NBER w20980 (data section,
  model and Table 2).** Same volume data (EIA prime supplier sales by state, monthly), 50 states and DC, 1989-01 to
  2008-03. Model: monthly change in log volume on monthly change in log price, with time effects. OLS coefficient
  on the same-month price change −0.19; on next month's price change +0.14 (buying ahead of a rise); sum of lead,
  same month and lag 0.00. Their preferred estimate with tax changes as instrument is −0.37.
- **Levin, Lewis and Wolak (2017):** read as an abstract only. Monthly and state-level data give smaller price
  effects than daily city data.
- **A conference paper on forecasting monthly US gasoline consumption (IAEE proceedings):** read as a search
  summary only. It reports that ARIMA alone forecast better than a model with the price.
- **Not found: a published study that shows a forecast gain from the pump price on state gasoline volume.** So
  reading B below copies the data and the effect of an elasticity study, not a published forecast gain. This is a
  named gap against working rule 1.
- The history model M0 and the timing follow §15.3 (Choi and Varian 2012).

### 20.2 Data

| Item | Source | Coverage counted on 2026-11-21 |
|---|---|---|
| Volume | EIA, "Prime Supplier Sales Volumes of Motor Gasoline", by state, thousand gallons per day, monthly (public xls, table release 2022-05-19) | 1983-01 to 2022-03; 50 of 51 (states and DC) complete from 1991-01; Hawaii incomplete |
| State price | EIA, "Motor Gasoline Sales Through Retail Outlets Prices", by state, dollars per gallon, monthly (public xls) | state columns end 2011-02; 41 of 51 complete 1991-01 to 2011-02 |
| Signal | `GASREGW`, weekly US regular gasoline price, already on disk (`early_signals_20261119`, §15.1) | 1990-08-20 onward; ALFRED vintages from 2009-09-28 |

The EIA survey behind both tables was suspended in 2023, so the volume series ends in 2022-03. Regional and US
columns are not used as series. New raw files go to `THESIS_DATA_DIR/state_fuel_20261121/` with `manifest.json`
(URL, time, sha256, licence); checksums in git. No account, key or paid service.

**Targets, one series per state:**
- **B (strict reading): volume.** 50 series (all but Hawaii). The price is not part of the target.
- **A (repeat of §15 pair A on many series): dollar sales per day = volume × state price.** 41 series, to 2011-02.
  The price is part of the target; a gain here is partly arithmetic, as in §15.

### 20.3 Timing

- **Volume and state price, month M:** one snapshot, no vintages. Available on **day 25 of month M + 2 (assumed)**.
  Basis: the table released 2022-05-19 ends in 2022-03. Later revisions are inside the snapshot and cannot be removed.
- **Signal, week dated d:** ALFRED `realtime_start` + 2 days where a vintage exists; before 2009-09-28, **d + 2 days
  (assumed)**.
- **Issue date for target month T at k = 0, 1, 2, 3: day 8 of month T + 1 − k** (as §15.2). The latest target month
  known is then L = T − 2 − k. A value is used only if it is available on or before the issue date.

### 20.4 Models (per state, fitted separately; as §15.3)

- **M0, history only:** log y(T) = a + b1 log y(L) + b2 log y(T−12) + b3 log y(L−12), OLS, expanding window,
  training targets from 1992-01.
- **M1 = M0 + the two signal features of §15.3** (log s* minus the log of the signal's mean in month L; log s* minus
  the log of the signal twelve months before the period of s*). s* is the mean of month T when all of month T is
  available at the issue date, otherwise the latest value available.
- **Other history-only methods, same timing:** seasonal naive and ETS (the product's wrapper).
- **Controls, same model as M1:** 10 placebo signals and 5 shifted copies (7, 13, 17, 23, 29 months), as §15.3.

### 20.5 Scored months, metric, size

- **B:** target months 1996-01 to 2022-03 (315). **A:** 1996-01 to 2011-02 (182). B is also reported on A's months
  and A's 41 states, for a like-for-like comparison.
- **Metric:** scaled absolute error with the seasonal (m = 12) scale of the history known at the issue date (§5);
  the mean absolute percentage error is also reported.
- **Size, always reported:** percent change in the mean error over states and months, M1 against M0 and M1 against
  ETS, with the two-way bootstrap 95 % interval (months in blocks of 12, and states; 2,000 draws, seed 0), and the
  share of states with a lower error.

### 20.6 Test and pass rule (none added after results)

Confirmatory family: M1 against M0, targets A and B, k = 0, 1, 2, 3: 8 tests. DM-HLN on the monthly mean (over
states) of the loss difference with k + 2 autocovariances; Holm at 0.05 over the 8.

The signal **passes for a target at k** only if all three hold:
1. Holm rejects in favour of M1 and the bootstrap interval excludes 0;
2. M1's mean error is below every placebo and every shifted copy;
3. M1's mean error is below M0, seasonal naive and ETS.

Otherwise it does not pass, and the results file says which condition failed. Exploratory, marked as such: without
and inside 2020-03 to 2021-06; B before and after 2011-02; per-state sizes; M1 against ETS as a paired test.

### 20.7 Decision reading (RQ3), run for both targets whatever §20.6 gives

**Decision.** A fuel supplier fixes the supply for month T in one state on day 8 of month T − 1. Only the k = 2
forecast can serve it.
**Supply level:** Q = forecast × exp(q), q = the τ-quantile of that source's own earlier k = 2 log errors whose
targets were published by the order date (all of them, at least 24), τ = c_u / (c_u + c_o).
**Cost per state and month:** c_o · max(Q − y, 0) + c_u · max(y − Q, 0), c_o = 1. Nothing is carried to the next
month; this is a simplification and is stated in the results. **Ratios c_u / c_o:** 10 (main); 2, 5, 20 (as §15.7
and §16). Costs are stated inputs, not data.
**Sources:** seasonal naive, ETS, M0, M1, and M1 with each placebo signal.
**Months costed:** from 1999-01 (the months before fill the error pool).
**Reported:** percent change in total cost, M1 against M0 and M1 against ETS, pooled over states, with the two-way
bootstrap interval; coverage (share of state-months with y ≤ Q) against τ for each source; the split into over- and
under-supply cost; per-state sizes.
**Test (4 confirmatory, Holm at 0.05):** ratio 10, targets A and B, M1 against M0 and M1 against ETS. "M1 lowers
cost" for a target only if, for both pairs, Holm rejects, the interval is below zero, M1's cost is below every
placebo's, and the coverage of the two sources differs by at most 5 points. If coverage differs by more, the cell
is marked "not comparable".

### 20.8 Expected before the run

- **B (volume):** small. A price move of about 5 % in a month times an effect of −0.19 is about 1 % of volume,
  against a month-to-month noise of about 5 %. Expected change in error 0 to −3 %; it may not pass at any k.
  Cost: no gain expected.
- **A (dollar sales):** passes against M0 at k = 0, 1, 2, as in §15. Against ETS a gain at k = 0 and 1, unclear at
  k = 2. Cost at k = 2: a gain against M0; against ETS small, and the test may not confirm it.

### 20.9 Doubts named before the run

1. No published forecast gain was found for reading B (§20.1).
2. The volume is what suppliers deliver to distributors, not what drivers buy. Suppliers and stations buy ahead of
   price and tax changes (Coglianese et al.).
3. One revised snapshot; the publication day is assumed. A real-time forecaster had earlier, unrevised figures.
4. Reading A has the price inside the target.
5. The national price is the same for every state, so the states are not independent trials; the bootstrap resamples
   months for this reason. The effective sample is months, not state-months.
6. Reading A ends in 2011-02; reading B ends in 2022-03. Neither reaches today.
7. The cost form has no carry-over of stock and assumed cost ratios.

### 20.10 Order of work

1. Author approves this rule. 2. Code and tests (reuse `rq1_early.py` and `rq1_early_cost2.py`; new kind
`rq1_state_fuel`; timing test: a value available after the issue date must not change a forecast; same seed, same
output; one hand-computed cost case). 3. **Small check on five states fixed now: California, Texas, New York, Iowa,
Wyoming**, all k: forecasts positive, supply levels between 0.5 and 2 times demand, coverage reported. The small
check is read for faults only, not for verdicts; any change after it is a dated correction that names whose fault
it was. 4. Full run. 5. `verify`, the author's own recompute of the main sizes, results in `RESULTS_STATE_FUEL.md`.

### 20.11 Correction before any code or run (2026-11-21, 13:07 CET; author's fault)

The author proposed reading A (dollar sales) and wrote it into this rule as a reading of equal rank. After the
author's objection and an outside review the same day, **reading A is withdrawn and will not be run**: the price is
inside the target, a fuel supplier orders volume and not dollars, and its data end in 2011-02. **Reading B (volume)
is kept only as an optional boundary check**, to be run last and only if time remains before 30 November; if run,
it is reported as a boundary case with the expectation of §20.8 (small, may not pass). §20.6 then has 4 tests and
§20.7 has 2. Nothing in §20 has been run.

## 21. P16 rule: temperature as an outside signal for day-ahead electricity load, 18 zones (RQ1, RQ3), 2026-11-21

**Status.** Written by the author on 2026-11-21, 13:10 CET after the results of §15, §16 and §19 were known, so this is a later test
and is reported as one. Author's order: 2026-11-21 ("okay go" on the author's plan after an outside review). Written
before any download of the data, any code and any forecast. **Nothing is downloaded or run until the author has
approved this rule.** Development data only; no `--final`.

**Why.** In §19 the SNAP signal lowers decision cost for the statistical model, but the stronger model (LightGBM)
without the signal is already cheaper, and §19.9 shows that a calendar feature carries the same pattern. What is
missing is a case where a signal that the calendar cannot carry lowers the decision cost of the stronger model. This
rule tests that case on a data set where a strong effect is published. It is a known-answer check for the stronger
model, not a new finding about electricity.

### 21.1 Published basis

- **Hong, Pinson and Fan (2014), Global Energy Forecasting Competition 2012, Int. J. Forecasting 30(2).** Data paper;
  read as abstract and the author's data page only.
- **Ben Taieb and Hyndman (2014), "A gradient boosting approach to the Kaggle load forecasting competition", Int. J.
  Forecasting 30(2); read as the authors' preprint (data, preprocessing and forecasting sections).** Conditions
  copied: hourly load of 20 zones of one US utility and hourly temperature at 11 stations, 2004-01-01 to 2008-06-30;
  load depends on temperature in a non-linear way (cooling above about 20 °C, heating below about 15 °C); current
  and lagged temperature and lagged load as predictors; calendar terms (hour, day of week, time of year, holidays);
  the place of zones and stations is not known, so the station is chosen per zone on held-out data; zones 3 and 7
  are identical and zone 2 is 92.68 % of zone 3; zone 9 is erratic and not tied to temperature; zone 10 jumps in
  2008; with real temperature the error is much lower than with a forecast temperature (their Figure 9).
- **Not copied:** their model (component-wise boosting with splines, one model per hour, backcasts). Here the
  product's LightGBM is used, because the question is about that model.

### 21.2 Data

GEFCom2012 load track, complete data with solutions: `GEFCom2012.zip`, 11.6 MB, the author's public link on
`blog.drhongtao.com` (no account, no key). Raw files go to `THESIS_DATA_DIR/gefcom2012_load_20261121/`
with `manifest.json` (URL, time, sha256). **Licence: not stated on the pages read**; academic use with citation of
Hong, Pinson and Fan (2014); raw data are not put in git, in the product or in any public place.

**Series:** 18 zones (zones 2 and 7 left out as copies of zone 3). All 18 are the main population; the result is
also reported without zones 9 and 10. Missing or zero hours are recorded in the datasheet and left out of scoring.

### 21.3 Decision and timing

**Decision (RQ3).** At the end of day D − 1 an operator fixes the capacity for each hour of day D in each zone.
**Known at that time:** load and observed temperature up to the last hour of day D − 1, the calendar of day D.
**Not known:** the temperature of day D. A real operator has a weather forecast for day D; this data set has none.

### 21.4 Variants (LightGBM, one model per zone, refitted at the start of each month on all earlier data)

All variants share: hour, day of week, day of year, US federal holiday; load at the same hour 1, 2 and 7 days
before; mean, minimum and maximum load of day D − 1. LightGBM parameters are the product defaults, not tuned.

| Variant | Temperature used | What it stands for |
|---|---|---|
| `H` | none | history and calendar only |
| `H+Tlag` | observed temperature of day D − 1 only (same hour, mean, minimum, maximum) | strict: only what is truly known |
| `H+Tsim` | temperature of day D with a simulated forecast error, plus the `Tlag` features | a day-ahead weather forecast, simulated |
| `H+T` | observed temperature of day D (same hour, the three hours before, mean, minimum, maximum), plus `Tlag` | upper bound, as in the published work |
| `H+T~perm` | as `H+T`, with whole days of temperature permuted within the same calendar month | control |

- **Simulated forecast error (`Tsim`):** observed temperature plus a day-level error and an hour-level error, both
  Gaussian, total standard deviation 4 °F (main), also 2 and 6 °F; seed fixed. **These sizes are assumptions; they
  were not checked against a source.** The model is trained on the same noisy temperature that it is given.
- **Station per zone:** the station whose `H+T` model has the lowest error on the last 8 weeks of 2005, chosen once
  and kept. Second reading: the mean of the 11 stations for every zone.
- **Other methods:** seasonal naive (same hour 7 days before); Hong's published benchmark regression with temperature
  (trend, month, weekday × hour, and temperature polynomials by hour and month), as the published reference.

### 21.5 Scored days, metric, size

Training from 2004-01-01. 2005 is the warm-up year (station choice, error pool). **Scored days: 2006-01-01 to
2008-06-29.** Metric: absolute error scaled by the in-sample error of the 7-day seasonal naive per zone; the mean
absolute percentage error is also reported. Size: percent change in the mean scaled error over zones and days, with
the two-way bootstrap 95 % interval (days in blocks of 14, and zones; 2,000 draws, seed 0), and the share of zones
with a lower error.

### 21.6 Test and pass rule (none added after results)

Confirmatory family, 3 tests, Holm at 0.05: `H+Tlag`, `H+Tsim` (4 °F) and `H+T`, each against `H`. DM-HLN on the
daily mean (over zones and hours) of the loss difference with 7 autocovariances.

A variant **passes** only if all three hold: (1) Holm rejects in its favour and the interval is below zero;
(2) its mean error is below `H+T~perm`; (3) its mean error is below `H` and the seasonal naive.

### 21.7 Capacity cost (RQ3), as §19.4 C

Capacity per zone and hour: C = max(forecast, 0) × (1 + q), q = the τ-quantile of the model's own earlier relative
errors for that zone and block of the day (hours 1–6, 7–12, 13–18, 19–24) on all earlier days (at least 60),
τ = c_u / (c_u + c_o). Cost: c_o · max(C − y, 0) + c_u · max(y − C, 0), c_o = 1, summed over hours. **Ratios
c_u / c_o: 1, 3 (primary), 10; these are assumptions.** Reported: percent change in total cost with the two-way
bootstrap interval, coverage against τ, per-zone sizes, and the total cost of every method relative to `H`.

Confirmatory, 3 tests, Holm at 0.05, ratio 3: the same three variants against `H`. **"Lowers cost"** only if the
interval is below zero, Holm p < 0.05, the cost is below `H+T~perm`, and coverage differs from `H` by at most 5
points (otherwise "not comparable").

### 21.8 Expected before the run

- `H+T` against `H`: error 10 to 30 % lower, cost alike; passes.
- `H+Tsim` (4 °F): a smaller gain, 5 to 20 %; passes.
- `H+Tlag`: a small gain, 0 to 8 %; may not pass.
- `H+T~perm`: no gain. Zone 9: no gain in any variant.

### 21.9 Doubts named before the run

1. Temperature is an outside signal, not a market signal. The thesis must say so.
2. `H+T` uses the temperature that happened; no forecaster has it. `H+Tsim` is a simulation with assumed error sizes.
   Only `H+Tlag` uses what is truly known.
3. The effect is well known. This test shows that the product's stronger model can use such a signal and that the
   gain reaches the decision cost; it is not a discovery.
4. One utility, 2004 to 2008. Zones share the weather, so they are not independent; the bootstrap resamples days
   for this reason.
5. The place of zones and stations is unknown; the station is chosen from the data.
6. Cost ratios are assumptions; the capacity cost is a stylised reading, not a market settlement.
7. The competition data were used by many teams; the scored period here includes weeks that were competition test
   weeks. No competition score is claimed.

### 21.10 Order of work

1. Author approves this rule and the download. 2. Download, datasheet, checksums. 3. Code and tests (new kind
`rq1_load_temp`; reuse the §19 capacity-cost and comparison code; timing test: a value after the end of day D − 1
must not change `H` or `H+Tlag`; same seed, same output; one hand-computed cost case). 4. **Small check on zones 1,
9 and 18 fixed now, scored days 2006-01 to 2006-03**: forecasts positive, capacity between 0.5 and 2 times load,
coverage reported, run time measured. Read for faults only; any change after it is a dated correction that names
whose fault it was. 5. Full run. 6. `verify`, the author's own recompute of the main sizes, `RESULTS_LOAD_TEMP.md`.

### 21.11 Notes and corrections after the small check, before the full run (2026-11-21, 13:31 CET, author)

Small check: run `rq1_load_temp_small-99b62bfaab08` (code `8817fe4`), zones 1, 9, 18, scored 2006-01-01 to
2006-03-31; `verify` passes. Read for faults only. **No rule of §21.3 to §21.7 is changed.**

1. **Checks done by the author.** The feature code reads load only at days D − 1, D − 2 and D − 7, and the capacity
   quantile only from days before D. The author's own recompute from `forecasts.parquet` (separate code) gives the same
   percentage error per zone and the same cost changes at all three ratios (ratio 3: −49.0, −40.0, −7.1 % and −3.7 %
   for the control). Intervals and p-values were not recomputed.
2. **The expectation of §21.8 was too low (author's estimate).** In the small check `H+T` is 38.8 % below `H`, not 10
   to 30 %. Leak checked and not found: the published regression without any load lag (Hong) reaches almost the
   same error (0.527 against 0.513 scaled). §21.8 stays as written and the results file will say that it was wrong.
3. **Permuted control gains about 3 %** in the small check (error −3.1 %, cost −3.7 %). The permuted series can
   carry a later day of the same month, so the control is slightly favoured; this is conservative for the test.
   Condition 2 of §21.6 stays "below the control".
4. **Zone 9** behaves as the published work says (load drops, 37 % error for every method). It stays in the main
   population as fixed in §21.2; the result without zones 9 and 10 is reported beside it.
5. **Choices of the implementer accepted as implemented, each fixed before the full run:** simulated error split equally
   into a day-level and an hour-level part, one noise series per station, seeds 20261121 (permutation) and 20261122
   (simulation); the permuted variant takes its day D − 1 temperature from the permuted series; station chosen by
   mean absolute error on 2005-11-06 to 2005-12-31; Hong's regression without a holiday term, least squares with
   the minimum-norm solution; one error scale per zone from 2004-01-08 to 2005-12-31; forecasts from 2005-01-01 as
   warm-up; missing and zero hours also left out of training targets; cost percent change taken on total cost
   (large zones weigh more); DM-HLN with 7 autocovariances also on the daily cost difference; Holm over the three
   confirmatory variants per measure; quantile by linear interpolation; LightGBM product defaults (200 trees,
   learning rate 0.05, 15 leaves, minimum 10 per leaf).
6. **Not checked:** the size of the simulated forecast error against a source (still an assumption).

## 22. Close of the experiments (2026-11-21, 14:19 CET)

Author's decision, 2026-11-21: the purpose of the thesis is met; no further experiment is run. External factors
(weather, calendar and benefit days, deals, prices) are inside the scope of the thesis.

- **Not run and closed:** §20 (state fuel; reading A withdrawn in §20.11, reading B not run); a repair of the order
  level after the §16.7 diagnosis.
- **Still pending, outside this close:** the live Iowa test (check from 4 December 2026, separate folder).
- **Status of the later tests for the thesis text:** §16, §18, §19, §19.9, §16.7 and §21 were each written before
  their run, but after earlier results were known, on development data. They are reported as later tests, not as
  pre-registered confirmatory results of the original ledger (§7), and none used `--final`.
  **Correction 2026-11-21, 14:44 CET (author's fault, found when the thesis chapter was drafted):** one part did use `--final`: the
  replication line of §18 on the published M5 window (`RESULTS_M5_LEVELS.md` §5.12, two ledger records for the same
  run). That window had been opened before; the line is reported apart and never pooled. No other later test used
  `--final`.

## 23. Corrections after the citation check (2026-11-21, 14:28 CET, author)

Full check: `CITATION_CHECK_2026-11-21.md` (31 attributions in §16, §18, §19, §21 and their results files: 21
verified, 4 partly, 1 contradicted, 4 abstract only, 1 not reachable). The author confirmed the main points in the paper
texts. The earlier sections are left as written; the following corrects them. No rule and no result changes.

1. **§16 (Iyer & Dabbeeru).** Their Table 20 reports the change in WRMSSE item by store when plan inputs of a trained
   model are switched off, not an "item-by-store scaled error" of a model trained without the plan. Sizes are not
   comparable with ours; direction and order are (RESULTS_DOMINICKS.md §6, corrected). The source is a preprint.
   Author's fault: written from a tool summary.
2. **§18 (M5 accuracy paper).** Published title: "M5 accuracy competition: Results, findings, and conclusions", Int.
   J. Forecasting 38(4), 1346–1364. The figures were checked against the October 2020 preprint only. "ARIMAX is 13 %
   better than ARIMA" refers to the top-down ARIMA of the paper ("ARIMA td").
3. **§19.** "Food, the only goods SNAP pays for" is too strong for the source read; the M5 paper says the benefit is
   for food products. That SNAP days are the same days of every month is our count from the M5 calendar file.
4. **§21.1 (Ben Taieb and Hyndman, Figure 9).** Their "forecasted temperature" is the average of the same period in
   earlier years, for one test week; the text does not say "much lower". The sentence is withdrawn as a basis.
5. **§21.4 (Hong's benchmark).** The primary description was not read; a secondary description has no trend term.
   Our regression is called "a benchmark regression of the form attributed to Hong", not "the published benchmark".
6. **Abstract only, not to be cited for a figure:** Hong, Pinson and Fan (2014), Steinker et al. (2017), Huber et al.
   (2019), the M5 uncertainty paper.

## Change log

- 2026-11-21 — §23 added: corrections after the citation check (wording of sources; no rule or result changed).

- 2026-11-21 — §22 added: experiments closed by the author's decision; §20 not run.

- 2026-11-21 — P16: §21.11 added after the small check and before the full run (author's checks, expectation too
  low, implementer's choices accepted). No rule changed.

- 2026-11-21 — P11: §16.7 added (diagnosis of the high-ratio result against ETS from saved tables, no new run),
  before the diagnosis was computed.

- 2026-11-21 — P16: §21 added (temperature as an outside signal for day-ahead electricity load, GEFCom2012, 18
  zones; forecast and capacity-cost readings), before any download, code or run. Not run until the author approves.

- 2026-11-21 — P14: §19.9 added (later, exploratory cost reading for LightGBM without day of month, from the
  existing run, no new forecast), before the numbers were computed. P15: §20.11 added (reading A withdrawn before
  any code; reading B optional boundary check; author's fault).

- 2026-11-21 — P15: §20 added (pump price as an early signal for state gasoline sales, many states; volume and
  dollar sales; decision reading), before any code or run. Not run until the author approves the rule.

- 2026-11-20 — P13: §18.5.1 added after the small check and before the full run (time limit, SNAP-only and
  event-only variants, one random draw).

- 2026-11-20 — P13: §18 added (events and SNAP read by hierarchy level on M5, published conditions of the M5
  results paper), before any code or run.

- 2026-11-20 — P12: §17 added (leading indicators the published way on German manufacturing; corrected method,
  third run on these series), before any download. §16.5 and §16.6 added earlier the same night, each before its run.

- 2026-11-19 — P11: §16 added (known-answer check on Dominick's store data with prices and deals), committed
  before any download. §15.7 and §15.8 (decision leg and its exploratory follow-up for the fuel pair) added earlier
  the same day, each before its run.

- 2026-11-19 — P10: §15 added (early signals tied to the target: pump price → gasoline stations, vehicle units
  and search → car dealers, truck toll index → German production), committed before any signal download or run.
  A later test, stated as such; no earlier rule, config or number changed.

- 2026-11-13 — Disclosure D-1 added to §7 after the final runs (German reserved months overlap the product holdout; v8/v9 German final results not a clean out-of-sample test). No protocol rule, config or number changed.

- 2026-11-13 — P4 audit: §14.7 added (post-hoc, exploratory rule set v3 after a hand audit of the checker's flags on the two cached paid AI runs). §14.3 and v1/v2 unchanged.

- 2026-11-13 — P4 (RQ4): §14 pre-registration and rows R48–R59, committed before the full runs. No `--final` (RQ4
  reads only development run outputs).

- 2026-11-13 — P2 (RQ1): §1.4 updated from "specified" to what was loaded (US retail + US indicators from ALFRED,
  German indicators from BBKRT); §13 pre-registration (text written before any forecast; two 2-origin scratch probes ran before it was
  committed in `d410cea`, and led to US gap 2 as measured and the history features lags 1–12 + seasonal analogues,
  RESULTS_RQ1_DEV.md §2; no full run before the commit); rows R38–R47. Results in RESULTS_RQ1_DEV.md. No `--final`.

- 2026-11-13 — P3b: §9 rows R29–R37 (multi-window, capacity with dock holding, active constraints, pooled tests,
  decomposition, optional Chronos-2, determinism). Simulator fixes: overtime in the per-cycle loss; deferred dock units
  pay holding. Results in RESULTS_RQ3B_DEV.md. No `--final`.

- 2026-11-12 — P1: §6 implemented; §9 rows R14–R23; §12 added (RQ2 kinds, metrics, calibration, regimes,
  reconciliation, significance, inner validation, foundation models); `requirements-forecast-thesis.txt` added.

- 2026-11-12 — P0: protocol written; harness, metrics, datasets, leak-check tests added.

**Correction 2026-11-20, 21:20 CET (author's fault).** The full run (started 13:23 CET, code `5d5dcfa`) reaches the 8-hour
limit of §18.5.1 at 21:23 CET while still computing (8 worker processes at about 80 % load each, statistical stage). The 5.6-hour
estimate from the small check was too low, and the run writes no progress line, so the remaining time cannot be read.
Both are the author's faults: the estimate was accepted without a margin and the brief asked for no progress log. The run
is local and costs only time, so it continues; nothing in the design, data or reading rule changes. New limit: if it has
not finished by 01:25 CET on 21 November (12 hours), it is stopped and repeated with a progress log and saved partial
results. Its figures are read only after `verify` passes.
