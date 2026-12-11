# RQ3 development results: inventory (package P3a)

Research question 3: do better forecasts or uncertainty estimates reduce inventory cost under the same operating
assumptions? This file covers inventory only; capacity is package P3b. **Development period only; no `--final`.**
Every number below is read from the run directory's `metrics.csv`, `comparisons.csv` or `results.json`.

> **Stated simulation inputs, not data.** M5 records no stock, costs, lead times, pack sizes, budgets or storage.
> Every such value here is an assumption set in `forecast_worker/experiments/configs/rq3_inventory_m5.json`.
> Observed M5 sales are censored by stockouts; they are used as demand only under that caveat (a policy can never
> sell more than the historical sales path, and sales lost in history are invisible). All savings are **simulated
> savings** on development data.

## Run

| Run dir (`THESIS_DATA_DIR/runs/`) | manifest.sha256 | code | wall | peak RSS |
|---|---|---|---|---|
| `rq3_inventory_m5-52a2d124113f` | `77742e8f6f78e80c4f1c6c854f25839b4a32c728dd295a2baddf3d475c380ced` | 9610da7, clean | 42.8 s | 2,315.9 MB |
| `rq3_inventory_m5-52a2d124113f-rerun` (same config, `--out`) | byte-identical outputs (`cmp` on all 6 files) | 9610da7, clean | 43.0 s | 2,296.9 MB |

Both pass `python -m forecast_worker.experiments verify`. Timing inside the kind: AutoETS rolling forecasts 2.7 s,
seasonal naive 1.3 s, LightGBM inner validation + rolling forecasts 32.0 s, the 12-setting simulation grid 2.5 s.

## Design (as run)

- Data: M5, the P1 seeded subset (`n_items` 100, seed 20261112, 1,000 item-stores); of the 836 item-stores selling
  since before the training window, **300** drawn with `random.Random(20261112)`. Item-store level only.
- Decisions: 12 weekly review dates 2016-02-15 .. 2016-05-02 (harness origins, spacing 7, gap 0); simulated days
  2016-02-15 .. 2016-05-08 (84 periods). Last forecast target 2016-05-22 = the last development day.
- Information: data lag 1 day (M5 `available_at` = next day). The policy at the end of day t sees sales through t
  and the forecast made at origin t, nothing later (`simulate.InfoSource`; tested).
- Forecast sources, re-forecast at every review date: seasonal naive (7), AutoETS(ANA, 7) (P1's M5 base), LightGBM
  tuned by P1's inner validation (`rq2.inner_select`, 8-cell grid, 3 inner windows 7 days apart, on the training
  window before the first cutoff; chosen: lags `weekly` [1,7,14,21,28], `log1p`, `shallow`). All rolled forward
  with `refit=False` from the first cutoff (2015-12-02), as P1's `rq2_hierarchy_m5`. **Chronos-2 not run** (cost
  of forecasting at all 153 daily cutoffs × 300 series on CPU exceeds the package budget).
- Lead-time (window) demand distribution: forecast path + each of the last 56 joint 20-step error paths whose
  targets were all observed by the origin (cutoff + 20 ≤ origin); the window sum is taken per path, then the
  quantile. Not a sum of per-period quantiles (P1 `rq2_hierarchy_m5-edc372fbc003`: endpoint-adding 7.8× too wide).
- Policies (one interface `decide(state, info) -> orders`): `fixed_rule` (R,s,S) from trailing 28-day mean and
  std, k = 1, no forecast; `point` order-up-to forecast window demand + k·σ₂₈·√W (same k, σ as the fixed rule);
  `quantile` order-up-to the τ = p/(p+h) quantile of window demand; `oracle_perfect_foresight` order-up-to the
  realised window demand (**a reference that reads the future; not deployable, not a proven cost optimum**).
- Post-hoc, exploratory (added after the first dev run, not part of the pre-specified family): `quantile_cycle`,
  τ = p/(p + h·R). Reason: in this simulator shortage is charged once per lost unit while holding accrues every
  period of the review cycle, so p/(p+h) is not the matching ratio.
- Stated inputs, base setting: holding 1 per unit-day, shortage 10 per lost unit (ratio 10), lost sales, order
  cost 5 per order line, lead time 7, review 7 (window W = L + R − 1 = 13), pack 1, minimum order 0, no budget or
  storage limit, no expediting, target cycle service 0.9 (reported, not enforced). Identical starting stock for
  every policy: ⌈28-day mean × W⌉. Sensitivity: ratio {2, 5, 10, 20} × lead time {3, 7, 14}.
- Paired differences: loss = cost per item per review cycle; moving-block bootstrap (blocks of 3 cycles, items
  resampled jointly), DM-HLN on the cross-item mean with 2 lags. "A better" needs the 95% interval to exclude 0
  AND the DM test to be rejected after correction. **BH (q = 0.05) is exploratory on development runs; Holm
  (α = 0.05) is the confirmatory correction (PROTOCOL §6).** Both reported; in the base family they agree on every row.
- Robustness variant `excl_likely_stockouts`, rule fixed before the run: drop an item if any simulated (or
  look-ahead) day lies in a run of ≥ 7 zero-sales days after a 28-day mean ≥ 1 unit/day. 33 items flagged, 267 kept.

## Base setting (ratio 10, lead time 7), all 300 items

| policy | total | holding | shortage | ordering | shortage units | fill rate | cycle service | avg inventory (units, sum of items) | items below 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| fixed_rule | 429,505 | 409,990 | 11,060 | 8,455 | 1,106 | 0.963 | 0.933 | 4,880.8 | 56 |
| point·snaive7 | 338,565 | 304,715 | 24,080 | 9,770 | 2,408 | 0.919 | 0.884 | 3,627.6 | 126 |
| point·ets_ana7 | 296,513 | 260,088 | 23,400 | 13,025 | 2,340 | 0.921 | 0.873 | 3,096.3 | 141 |
| point·lgbm_tuned | 252,125 | 188,445 | 51,430 | 12,250 | 5,143 | 0.827 | 0.784 | 2,243.4 | 180 |
| quantile·snaive7 | 449,706 | 430,316 | 9,080 | 10,310 | 908 | 0.969 | 0.946 | 5,122.8 | 46 |
| quantile·ets_ana7 | 382,568 | 357,193 | 12,050 | 13,325 | 1,205 | 0.959 | 0.914 | 4,252.3 | 89 |
| quantile·lgbm_tuned | 375,241 | 348,616 | 13,550 | 13,075 | 1,355 | 0.954 | 0.917 | 4,150.2 | 80 |
| quantile_cycle·snaive7 (post hoc) | 298,109 | 253,549 | 34,920 | 9,640 | 3,492 | 0.882 | 0.822 | 3,018.4 | 202 |
| quantile_cycle·ets_ana7 (post hoc) | 263,104 | 212,659 | 37,880 | 12,565 | 3,788 | 0.872 | 0.775 | 2,531.7 | 234 |
| quantile_cycle·lgbm_tuned (post hoc) | 256,792 | 205,757 | 38,780 | 12,255 | 3,878 | 0.869 | 0.783 | 2,449.5 | 219 |
| oracle_perfect_foresight (reference) | 139,533 | 123,748 | 1,840 | 13,945 | 184 | 0.994 | 0.993 | 1,473.2 | 0 |

Expedite cost 0 everywhere (expediting off). Constraint violations: 0 storage periods, 0 budget reviews, 0
negative-stock periods (no budget/storage limit was set in this run, so these are trivially 0 here; enforcement is
tested in `test_simulate.py`). Maximum conservation error over all 132 simulations: 0.0 units.

Forecast accuracy on the 13-day window at the 12 decision origins (3,600 points per source; scale = mean absolute
weekly-seasonal difference × 13 from the origin's 730-day training window):

| source | window MASE | window scaled bias | scaled pinball at τ = 0.909 | share of outcomes ≤ q_τ |
|---|---|---|---|---|
| ets_ana7 | 0.433 | −0.048 | 0.1341 | 0.845 |
| lgbm_tuned | 0.545 | −0.161 | 0.1344 | 0.853 |
| snaive7 | 0.566 | −0.017 | 0.1420 | 0.896 |

## Paired comparisons, base family (15 pairs; difference = A − B in total simulated cost over 300 items)

| A | B | A − B | 95% interval | DM p | p (BH, exploratory) | p (Holm, confirmatory) | verdict |
|---|---|---|---|---|---|---|---|
| point·ets_ana7 | point·snaive7 | −42,052 | [−55,925, −31,967] | 0.0019 | 0.0022 | 0.0057 | A lower |
| point·lgbm_tuned | point·snaive7 | −86,440 | [−100,311, −75,467] | 2.5e-05 | 4.2e-05 | 0.00018 | A lower |
| point·lgbm_tuned | point·ets_ana7 | −44,388 | [−52,632, −38,818] | 1.9e-07 | 9.7e-07 | 2.5e-06 | A lower |
| quantile·ets_ana7 | quantile·snaive7 | −67,138 | [−81,189, −58,228] | 6.2e-05 | 9.3e-05 | 0.00037 | A lower |
| quantile·lgbm_tuned | quantile·snaive7 | −74,465 | [−87,252, −64,698] | 2.3e-05 | 4.2e-05 | 0.00018 | A lower |
| quantile·lgbm_tuned | quantile·ets_ana7 | −7,327 | [−10,560, −3,308] | 0.00015 | 0.0002 | 0.00073 | A lower |
| quantile·snaive7 | point·snaive7 | +111,141 | [105,609, 124,404] | 5.2e-08 | 4.8e-07 | 7.8e-07 | B lower |
| quantile·ets_ana7 | point·ets_ana7 | +86,055 | [79,939, 100,416] | 2.3e-06 | 5.7e-06 | 2.3e-05 | B lower |
| quantile·lgbm_tuned | point·lgbm_tuned | +123,116 | [115,445, 139,688] | 2.7e-07 | 1.0e-06 | 3.2e-06 | B lower |
| point·snaive7 | fixed_rule | −90,940 | [−104,078, −82,996] | 6.4e-08 | 4.8e-07 | 8.9e-07 | A lower |
| point·ets_ana7 | fixed_rule | −132,992 | [−154,341, −118,064] | 5.6e-06 | 1.2e-05 | 5.0e-05 | A lower |
| point·lgbm_tuned | fixed_rule | −177,380 | [−200,862, −161,033] | 8.0e-07 | 2.4e-06 | 8.8e-06 | A lower |
| quantile·snaive7 | fixed_rule | +20,201 | [14,311, 36,349] | 0.060 | 0.060 | 0.060 | not distinguishable |
| quantile·ets_ana7 | fixed_rule | −46,937 | [−60,768, −31,906] | 0.0025 | 0.0027 | 0.0057 | A lower |
| quantile·lgbm_tuned | fixed_rule | −54,264 | [−68,880, −40,940] | 0.00074 | 0.00093 | 0.003 | A lower |

Robustness (`excl_likely_stockouts`, 267 items): every verdict in the table is the same; e.g. quantile·snaive7 vs
fixed_rule +13,898 [7,423, 26,482], DM p 0.12, not distinguishable; point·lgbm_tuned vs point·ets_ana7 −36,009
[−43,974, −30,806].

Post-hoc family (6 pairs, exploratory, base setting): quantile_cycle vs point: snaive7 −40,456 [−48,619, −34,165]
and ets_ana7 −33,409 [−40,189, −27,792], quantile_cycle lower (Holm p 0.00028 both); lgbm_tuned +4,667
[2,015, 8,979], point lower (Holm p 0.023). quantile_cycle vs quantile: lower by 118,449 to 151,597 for all three
sources.

## Sensitivity (total simulated cost, all 300 items)

| ratio | L | fixed | point snaive | point ets | point lgbm | quantile snaive | quantile ets | quantile lgbm | q_cycle ets | q_cycle lgbm | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 391,740 | 258,167 | 235,702 | 184,752 | 228,381 | 209,198 | 204,458 | 131,786 | 129,676 | 117,862 |
| 2 | 7 | 420,657 | 319,301 | 277,793 | 210,981 | 299,373 | 259,111 | 251,091 | 165,648 | 160,373 | 138,061 |
| 2 | 14 | 479,412 | 427,383 | 358,182 | 270,380 | 429,914 | 356,547 | 335,192 | 239,716 | 228,228 | 181,575 |
| 5 | 3 | 393,879 | 264,098 | 241,387 | 195,894 | 297,048 | 266,690 | 263,513 | 175,840 | 171,088 | 117,952 |
| 5 | 7 | 423,975 | 326,525 | 284,813 | 226,410 | 385,817 | 332,037 | 322,234 | 214,804 | 208,210 | 138,613 |
| 5 | 14 | 484,095 | 434,868 | 365,622 | 288,308 | 549,110 | 450,734 | 419,990 | 296,040 | 279,437 | 182,724 |
| 10 | 3 | 397,444 | 273,983 | 250,862 | 214,464 | 348,619 | 311,635 | 309,326 | 216,954 | 212,143 | 118,102 |
| 10 | 7 | 429,505 | 338,565 | 296,513 | 252,125 | 449,706 | 382,568 | 375,241 | 263,104 | 256,792 | 139,533 |
| 10 | 14 | 491,900 | 447,343 | 378,022 | 318,188 | 625,766 | 506,109 | 471,599 | 352,459 | 335,946 | 184,639 |
| 20 | 3 | 404,574 | 293,753 | 269,812 | 251,604 | 401,855 | 359,578 | 357,746 | 268,197 | 263,093 | 118,402 |
| 20 | 7 | 440,565 | 362,645 | 319,913 | 303,555 | 517,036 | 442,925 | 425,537 | 325,975 | 317,930 | 141,373 |
| 20 | 14 | 507,510 | 472,293 | 402,822 | 377,948 | 707,172 | 579,308 | 530,917 | 432,875 | 413,298 | 188,469 |

(q_cycle snaive omitted for width; it is in `metrics.csv`.) Quantile vs point per sensitivity cell
(`comparisons.csv`, families `sensitivity_*`, each BH/Holm-controlled within its cell): at ratio 2 with L 3 and 7,
quantile is lower than point for snaive7 and ets_ana7 (e.g. ratio 2, L 3, ets: −26,504 [−28,580, −23,882]); at
ratio 2, L 14 the two are not distinguishable for snaive7 and ets_ana7; in every other cell, and for lgbm_tuned in
every cell, point is lower. quantile_cycle vs point: lower for snaive7 and ets_ana7 in every cell with ratio ≤ 10;
at ratio 20 not distinguishable (L 3 both, L 7 snaive7) or higher (L 7 ets_ana7 +6,062; L 14 all sources).

## Answers on development data (plain words)

1. **More accurate forecast, policy fixed.** Not as a rule. With the quantile policy, costs fall from seasonal
   naive to AutoETS to tuned LightGBM, all three steps distinguishable (Holm). With the point policy, cost falls in
   the same order, but the ordering does **not** follow window accuracy: LightGBM has a worse window MASE than
   AutoETS (0.545 vs 0.433) yet the point policy with it costs 44,388 less, because it under-forecasts (scaled bias
   −0.161), which cuts holding cost (188,445 vs 260,088) more than it adds shortage cost under these stated costs.
   Holding cost dominates every policy except the oracle, so a downward-biased forecast is rewarded; that is a
   property of the stated cost inputs, not evidence that the forecast is better.
2. **Quantile policy, forecast fixed.** As pre-specified (τ = p/(p+h) = 0.909), the quantile policy costs **more**
   than the point policy for every forecast source in the base setting (+86,055 to +123,116, Holm-significant), and
   for seasonal naive it is not distinguishable from the fixed rule (+20,201, DM p 0.060). It is lower than point
   only when shortage is cheap (ratio 2, L 3 and 7, statistical forecasts). The post-hoc τ = p/(p+hR) version is
   lower than point for seasonal naive and AutoETS at ratios 2–10 and not for LightGBM at the base setting; this is
   exploratory and decided after seeing dev data.
3. **Where it does not work.** Long lead time with high shortage cost (ratio 20, L 14): every quantile variant
   costs more than point. LightGBM + quantile never beats LightGBM + point. The fixed rule costs more than every
   point policy in all 12 cells, but the pre-specified quantile policy costs even more than the fixed rule in 5
   cells: (5, 14) snaive7; (10, 7) snaive7; (10, 14) snaive7, ets_ana7; (20, 7) snaive7, ets_ana7; (20, 14) all three.
4. **Gap to the reference.** The perfect-foresight oracle costs 139,533 at the base setting, 55% of the cheapest
   deployable policy (point·lgbm_tuned 252,125); the remaining gap is an information bound, not an achievable saving.

Not verified / limits: one 12-week development window; 300 of 836 eligible item-stores; censored sales as demand;
no budget, storage, pack or minimum-order constraint active in the experiment (only in tests); no expediting in
the experiment; Chronos-2 not run; LightGBM tuned once at the first cutoff, not at every review date; the block
bootstrap has 12 cycles, so intervals are coarse; τ choice for the quantile policy is a single-period
approximation and the post-hoc alternative was chosen after looking at results.
