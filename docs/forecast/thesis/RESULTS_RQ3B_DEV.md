# RQ3 development results, package P3b: several windows, capacity, active constraints

Research question 3: do better forecasts or uncertainty estimates reduce inventory **and capacity** cost under the
same operating assumptions? P3a (`RESULTS_RQ3_DEV.md`) used one 12-week window and no active constraint. P3b repeats
the matrix in four non-overlapping development windows, adds a shared receiving capacity with hard-capped overtime,
and switches on pack size, minimum order, budget, storage and expediting. **Development period only; no `--final`
run; nothing after 2016-05-22 was read** (the M5 reserved block 2016-05-23 … 2016-06-19 is removed by the harness
before any fit). Every number below is read from the named run directory (`metrics.csv`, `comparisons.csv`,
`results.json`, `decomposition.csv`, `spread.csv`).

> **Stated simulation inputs, not data.** M5 records no stock, costs, lead times, pack sizes, budgets, storage or
> receiving capacity. Every such value is an assumption set in the configs below, or derived from sales by the rule
> stated here. M5 sales are censored by stockouts and are used as demand only under that caveat. All savings are
> **simulated savings** on development data.

## Runs

| Run dir (`THESIS_DATA_DIR/runs/`) | manifest.sha256 | code (clean) | wall | peak RSS | inside the kind |
|---|---|---|---|---|---|
| `rq3_windows_m5-d4c8661645ad` | `dc4e3f79ee6d2112f507df1836e0af906f8e1088f118de00b6c58c78a9b39bb3` | b5b7c21 | 152.7 s | 2,567.6 MB | forecasts 36.0 / 35.7 / 36.3 / 36.7 s per window; simulation + tests 5.0 s |
| `rq3_windows_m5-d4c8661645ad-rerun` | `f2e85f442f7394098ee8c1c6c06fa2cdd20cd200c71783f89b69823516555d1d` | b5b7c21 | 172.9 s | 2,251.4 MB | outputs byte-identical (`cmp`, 8 files) |
| `rq3_capacity_m5-71f25c75ea4f` | `6a31c30aedf292e054aba02d6eb56b23bcffd8ecf04cda8962fc181852b149c6` | 6df0f4b | 154.9 s | 2,355.7 MB | forecasts 36.5–39.2 s per window; simulation + tests 1.7 s |
| `rq3_capacity_m5-71f25c75ea4f-rerun` | `f432f036de41caa07fa460cc01f401e06aecb7f5e6c8c8f5c48f403b2e8a45b0` | 6df0f4b | 154.3 s | 2,430.5 MB | outputs byte-identical (`cmp`, 7 files) |
| `rq3_constrained_m5-b83c274dbe7f` | `9696e79b98cf284dd072fd86bc1addb1cc269b7e8bcfdbae853ae9f03dd627eb` | 6df0f4b | 186.9 s | 2,329.2 MB | forecasts 38.1–56.3 s per window (machine shared with the test suite); simulation + tests 3.7 s |
| `rq3_constrained_m5-b83c274dbe7f-rerun` | `1cea977adeb3394c1d602a692a03ae9032bcb8da9fd3e7f12c4453d7264d53da` | 6df0f4b | 230.4 s | 2,231.2 MB | outputs byte-identical (`cmp`, 7 files) |
| `rq3_chronos_m5-ff5414736683` | `97cff4a3b3abc7195c87fe242aef577eabc7b2346f56dbeffd072364ca7faff0` | b5b7c21 | 2,489.4 s | 2,053.0 MB | forecasts 2,482.6 s, almost all Chronos-2 at 153 cutoffs; not rerun |

(6df0f4b → b5b7c21 changes only the order in which the optional Chronos-2 source is computed; it is off in the
capacity and constrained configs.)

Code: `forecast_worker/experiments/rq3b.py` (kinds `rq3_windows`, `rq3_capacity`, `rq3_constrained`),
`rq3.build_forecasts` (shared with P3a), `simulate.py`. Configs: `forecast_worker/experiments/configs/rq3_{windows,
capacity,constrained,chronos}_m5.json`. Every directory passes `python -m forecast_worker.experiments verify`; each of
the three main runs was repeated into `<dir>-rerun` from the same config and **all outputs are byte-identical**
(`cmp` on 8, 7 and 7 files; manifests excluded because they carry timings). Tests: 197 pass
(`forecast_worker/tests`, 12 new for P3b).

Regression guard for the refactor (`build_forecasts` extracted from `kind_inventory`) and for every simulator change
in this package: `rq3_inventory_m5` rerun into `rq3_inventory_m5-52a2d124113f-p3b-refactor` (and twice more into
temporary directories after later commits) gives outputs byte-identical to the P3a run `rq3_inventory_m5-52a2d124113f`
(`cmp` on comparisons.csv, forecasts.parquet, metrics.csv, resolved_config.json, results.json, skipped.json).

## Design (as run)

- **Windows.** Four windows of 12 weekly decisions, 105 days apart (a multiple of 7, so the same weekdays; ≥ 84
  simulated days + 20-day look-ahead, so no simulated day or look-ahead target of one window lies in another). The
  last window is the P3a dates.

  | window | decisions | simulated days | last target read | training start | forecast cutoffs |
  |---|---|---|---|---|---|
  | w1 | 2015-04-06 … 2015-06-22 | 2015-04-06 … 2015-06-28 | 2015-07-12 | 2013-01-21 | 2015-01-21 … 2015-06-22 (153) |
  | w2 | 2015-07-20 … 2015-10-05 | 2015-07-20 … 2015-10-11 | 2015-10-25 | 2013-05-06 | 2015-05-06 … 2015-10-05 (153) |
  | w3 | 2015-11-02 … 2016-01-18 | 2015-11-02 … 2016-01-24 | 2016-02-07 | 2013-08-19 | 2015-08-19 … 2016-01-18 (153) |
  | w4 | 2016-02-15 … 2016-05-02 | 2016-02-15 … 2016-05-08 | 2016-05-22 | 2013-12-02 | 2015-12-02 … 2016-05-02 (153) |

  w3 contains Christmas and New Year; no day was removed or treated specially.
- **Items.** The P3a rule (item-stores selling since before the training window; `random.Random(20261112).sample`
  of 300) applied to the **earliest** window's training start: 777 eligible, 300 drawn, the same 300 in every
  window. This is not P3a's item set (only 275 of P3a's 300 sell since 2013-01-21), so w4 has P3a's dates but
  different items and different totals from P3a; it is a replication, not a rerun.
- **Forecasts and policies** exactly as P3a, per window: seasonal naive 7, AutoETS(ANA, 7), LightGBM tuned by inner
  validation at the window's first cutoff (chosen in all four windows: lags `weekly`, `log1p`, `shallow`); rolling,
  refit=False; joint error pool of 56 paths. Policies: fixed rule, point, quantile (τ = p/(p+h)), post-hoc
  `quantile_cycle` (τ = p/(p+hR), exploratory, chosen after the P3a dev run), perfect-foresight oracle (reference,
  reads the future, not deployable). Base inputs as P3a: holding 1, shortage 10, order cost 5 per line, lead 7,
  review 7, lost sales, identical start stock ⌈28-day mean × W⌉.
- **Pooled tests.** Loss = cost per item per review cycle; the 4 × 12 cycles are stacked window-major; moving-block
  bootstrap (blocks of 3 cycles, items jointly; a block may span a window boundary) and DM-HLN with 2 lags; Holm
  (α 0.05, confirmatory) and BH (q 0.05, exploratory) within each family. With 48 cycles the pooled tests are much
  tighter than P3a's 12; the per-window families keep P3a's 12.
- **Capacity rule** (`rq3_capacity_m5`): D_w = sum over items of the 28-day mean sales visible at the window's first
  decision; regular capacity C = round(level × D_w) units/day for level ∈ {2.0, 1.5, 1.25} (base 1.5); overtime
  O = round(0.5 × C), a hard cap, at 2 per unit. All arrivals land on one shared dock; per day process
  min(waiting, C + O), regular first; split pro rata, remainder in item order; the rest is deferred. Deferred units
  count in the inventory position and **pay holding as `dock_holding`** (see "Earlier code found wrong").
  Every item is reviewed on the same weekday, so a whole week's orders arrive on one day: all three levels bind.
- **Constraint rule** (`rq3_constrained_m5`), per window: pack_i = max(1, round(3 × μ_i)), minimum order_i = 2 packs
  (μ_i the same visible 28-day mean); budget per review (unit cost 1) = median over reviews of the total units the
  unconstrained fixed rule ordered in that window; storage (gross position after ordering) = median of the same
  run's gross position after each review; expediting = `simulate.Expediting` on every deployable policy, lead 2
  days, premium 2 per unit; the oracle is never expedited. **The budget and storage values use the window's own
  demand path through the forecast-free reference run**: they are fixed limits for every policy, not information a
  policy decides with, chosen so the limits bind for a forecast-free policy about half the time. Scenarios: each
  constraint alone, all together, none.

## 1. Several windows, base setting (ratio 10, lead 7), 300 items (`rq3_windows_m5`)

Total simulated cost per window, pooled over the four windows, and the spread across windows:

| policy | w1 | w2 | w3 | w4 | pooled | mean | sd | sd / mean |
|---|---|---|---|---|---|---|---|---|
| fixed_rule | 560,058 | 444,897 | 466,003 | 539,120 | 2,010,078 | 502,520 | 55,690 | 0.111 |
| point·snaive7 | 446,384 | 341,776 | 379,412 | 410,748 | 1,578,320 | 394,580 | 44,585 | 0.113 |
| point·ets_ana7 | 395,963 | 319,818 | 352,205 | 374,235 | 1,442,221 | 360,555 | 32,507 | 0.090 |
| point·lgbm_tuned | 331,500 | 269,700 | 292,549 | 313,649 | 1,207,398 | 301,850 | 26,699 | 0.088 |
| quantile·snaive7 | 562,807 | 463,883 | 512,625 | 561,101 | 2,100,416 | 525,104 | 46,979 | 0.089 |
| quantile·ets_ana7 | 480,422 | 418,701 | 458,252 | 494,391 | 1,851,766 | 462,942 | 33,035 | 0.071 |
| quantile·lgbm_tuned | 456,135 | 399,942 | 448,477 | 468,546 | 1,773,100 | 443,275 | 30,049 | 0.068 |
| q_cycle·snaive7 (post hoc) | 397,393 | 309,835 | 334,940 | 369,186 | 1,411,354 | 352,838 | 38,393 | 0.109 |
| q_cycle·ets_ana7 (post hoc) | 347,828 | 286,134 | 308,308 | 340,296 | 1,282,566 | 320,642 | 28,684 | 0.089 |
| q_cycle·lgbm_tuned (post hoc) | 328,846 | 278,267 | 307,149 | 324,318 | 1,238,580 | 309,645 | 22,911 | 0.074 |
| oracle (reference) | 195,710 | 147,757 | 168,278 | 176,964 | 688,709 | 172,177 | 19,902 | 0.116 |

Pooled cost split: holding is 75.8% (point·lgbm_tuned, 914,813 of 1,207,398) to 95.3% (quantile·snaive7) of total;
fill rate per window 0.772–0.835 for point·lgbm_tuned, 0.877–0.922 for point·snaive7, 0.920–0.971 for the fixed rule.
Maximum stock-conservation error over all 528 simulations: 0.0 units.

**Does the P3a ordering hold in each window?** Yes, for every P3a ordering, in all four windows (`results.json`
`ordering_checks_base`): point lgbm < ets < snaive; quantile lgbm < ets < snaive; point < quantile for every source;
every point policy < fixed rule; quantile·snaive7 > fixed rule. Ranks of the 11 policies are identical in w2, w3, w4;
in w1 only two pairs swap (q_cycle·lgbm 2nd and point·lgbm 3rd; point·ets 5th and q_cycle·snaive 6th). Cheapest
deployable policy: point·lgbm_tuned in w2–w4, q_cycle·lgbm_tuned (post hoc) in w1.

Pooled paired differences (A − B, total over 4 windows × 300 items; family `pooled_base`, 15 pairs):

| A | B | A − B | 95% interval | DM p | Holm p | verdict (Holm = BH) |
|---|---|---|---|---|---|---|
| point·ets_ana7 | point·snaive7 | −136,099 | [−170,689, −103,340] | 3.9e-08 | 2.0e-07 | A lower |
| point·lgbm_tuned | point·snaive7 | −370,922 | [−429,383, −322,766] | 2.6e-16 | 2.6e-15 | A lower |
| point·lgbm_tuned | point·ets_ana7 | −234,823 | [−268,444, −207,742] | 3.1e-21 | 4.7e-20 | A lower |
| quantile·ets_ana7 | quantile·snaive7 | −248,650 | [−292,227, −207,058] | 4.3e-12 | 2.6e-11 | A lower |
| quantile·lgbm_tuned | quantile·snaive7 | −327,316 | [−386,605, −277,614] | 6.5e-13 | 4.6e-12 | A lower |
| quantile·lgbm_tuned | quantile·ets_ana7 | −78,666 | [−105,773, −58,024] | 1.8e-07 | 7.1e-07 | A lower |
| quantile·snaive7 | point·snaive7 | +522,096 | [471,770, 586,949] | 9.7e-20 | 1.4e-18 | B lower |
| quantile·ets_ana7 | point·ets_ana7 | +409,545 | [369,350, 461,167] | 1.1e-18 | 1.2e-17 | B lower |
| quantile·lgbm_tuned | point·lgbm_tuned | +565,702 | [506,816, 634,312] | 1.3e-19 | 1.7e-18 | B lower |
| point·snaive7 | fixed_rule | −431,758 | [−486,277, −368,511] | 8.5e-16 | 7.6e-15 | A lower |
| point·ets_ana7 | fixed_rule | −567,857 | [−643,635, −493,582] | 1.1e-15 | 8.7e-15 | A lower |
| point·lgbm_tuned | fixed_rule | −802,680 | [−900,220, −721,487] | 4.4e-19 | 5.3e-18 | A lower |
| quantile·snaive7 | fixed_rule | +90,338 | [45,732, 152,295] | 0.0091 | 0.0091 | B lower |
| quantile·ets_ana7 | fixed_rule | −158,312 | [−224,451, −84,323] | 0.0016 | 0.0032 | A lower |
| quantile·lgbm_tuned | fixed_rule | −236,978 | [−315,046, −159,333] | 5.2e-05 | 0.00015 | A lower |

Post hoc (family `pooled_posthoc_quantile_cycle`, exploratory): q_cycle vs point: snaive7 −166,966 [−191,521,
−144,600], ets_ana7 −159,655 [−181,505, −141,862], q_cycle lower; lgbm_tuned +31,182 [12,098, 53,416], point lower
(Holm p 0.012). Same direction as P3a for all three.

Per window (families `w1_base` … `w4_base`, 12 cycles each, Holm): the direction never reverses, but fewer pairs are
distinguishable in single windows. Not distinguishable: point·ets vs point·snaive in w3; quantile·lgbm vs
quantile·ets in w2 and w3; quantile·ets vs fixed in w3 and w4; quantile·lgbm vs fixed in w2 and w3; quantile·snaive vs
fixed in all four (pooled it is distinguishable: the fixed rule is lower by 90,338). P3a's single window therefore
over-stated nothing in direction, but its "not distinguishable" for quantile·snaive vs fixed was a power limit.

## 2. Capacity (`rq3_capacity_m5`, base ratio 10, lead 7)

Capacity used (units/day): w1 D = 374.5 → C 749 / 562 / 468, O 374 / 281 / 234 (levels 2.0 / 1.5 / 1.25); w2 D =
364.0 → C 728 / 546 / 455; w3 D = 351.9 → C 704 / 528 / 440; w4 D = 463.3 → C 927 / 695 / 579 (O = round(0.5 C)).
Hard cap never exceeded (0 capacity-violation periods), conservation error 0.0 units, 0 units still deferred at the
end of any run.

Pooled over 4 windows, level 1.5 (the base) against the unconstrained run:

| policy | total (none) | total (C 1.5) | Δ | Δ 95% interval | holding | dock holding | shortage | ordering | overtime | regular units | overtime units | deferred unit-days | shortage from deferral (units) | days at full regular capacity (of 336) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_rule | 2,010,078 | 2,084,112 | +74,034 | [65,680, 82,950] | 1,756,538 | 148,564 | 74,510 | 32,050 | 72,450 | 84,772 | 36,225 | 148,564 | 410 | 132 |
| point·snaive7 | 1,578,320 | 1,644,431 | +66,111 | [59,168, 75,160] | 1,299,039 | 116,620 | 127,460 | 35,860 | 65,452 | 77,533 | 32,726 | 116,620 | 302 | 121 |
| point·ets_ana7 | 1,442,221 | 1,507,767 | +65,546 | [58,222, 75,464] | 1,160,517 | 109,829 | 124,610 | 48,945 | 63,866 | 76,293 | 31,933 | 109,829 | 418 | 116 |
| point·lgbm_tuned | 1,207,398 | 1,260,216 | +52,818 | [46,694, 60,893] | 840,779 | 72,731 | 248,140 | 46,410 | 52,156 | 64,782 | 26,078 | 72,731 | 651 | 98 |
| quantile·snaive7 | 2,100,416 | 2,176,853 | +76,437 | [69,011, 85,650] | 1,847,343 | 154,975 | 62,220 | 38,255 | 74,060 | 86,232 | 37,030 | 154,975 | 272 | 133 |
| quantile·ets_ana7 | 1,851,766 | 1,923,398 | +71,632 | [65,196, 80,147] | 1,591,507 | 137,262 | 75,040 | 49,825 | 69,764 | 83,383 | 34,882 | 137,262 | 356 | 128 |
| quantile·lgbm_tuned | 1,773,100 | 1,842,878 | +69,778 | [63,160, 78,653] | 1,509,516 | 123,013 | 92,800 | 49,205 | 68,344 | 80,400 | 34,172 | 123,013 | 506 | 125 |
| q_cycle·lgbm_tuned (post hoc) | 1,238,580 | 1,295,666 | +57,086 | [49,925, 66,029] | 901,792 | 80,069 | 212,580 | 46,145 | 55,080 | 67,459 | 27,540 | 80,069 | 733 | 100 |
| oracle (reference) | 688,709 | 779,760 | +91,051 | (not tested) | 536,477 | 107,598 | 21,540 | 50,675 | 63,470 | 75,281 | 31,735 | 107,598 | 1,438 | 114 |

(The dock-holding cost equals the deferred unit-days because holding is 1 per unit-day.) All ten capacity-vs-none
differences are distinguishable (Holm p between 2.3e-26 and 1.3e-15; family `pooled_capacity1.5_vs_none`). Within the
capacity run, every pooled P3a pair keeps its verdict and direction (family `pooled_base_pairs_at_capacity1.5`; e.g.
point·lgbm vs point·ets −247,551 [−281,938, −220,792]; quantile·snaive vs fixed +92,741, fixed lower); every P3a
ordering holds in all four windows at all three levels.

Capacity-level sensitivity (pooled, capacity minus unconstrained):

| policy | C 2.0 | C 1.5 | C 1.25 |
|---|---|---|---|
| fixed_rule | +71,023 | +74,034 | +77,066 |
| point·snaive7 | +60,691 | +66,111 | +67,781 |
| point·ets_ana7 | +60,462 | +65,546 | +68,366 |
| point·lgbm_tuned | +49,133 | +52,818 | +56,204 |
| quantile·ets_ana7 | +68,054 | +71,632 | +75,364 |
| quantile·lgbm_tuned | +65,166 | +69,778 | +71,437 |
| q_cycle·lgbm_tuned (post hoc) | +53,276 | +57,086 | +59,960 |
| oracle (reference) | +74,005 | +91,051 | +105,535 |

Reading: capacity adds 3–5% to deployable policies' cost, almost all of it dock holding plus overtime; shortage
caused by deferral is small (272–733 units pooled at level 1.5, against 6,222–24,814 total short units). Leaner
policies (fewer units shipped) pay less capacity cost; the oracle, which carries no buffer, pays the most and its
shortage triples (716 → 2,154 units at 1.5). The effect grows only slowly as C falls from 2.0 to 1.25 because the
weekly lump already saturates the dock at level 2.0 (72–99 of 336 days at full regular capacity) and overtime
absorbs the rest. **Better forecasts do lower capacity cost here, but only through shipping fewer units; no policy
in this package plans against the capacity.** A capacity-aware policy (smoothing orders across weekdays, or
ordering with the dock queue in view) is not built.

## 3. Active constraints (`rq3_constrained_m5`, base ratio 10, lead 7)

Values used (per window): budget per review 2,110 / 2,602 / 2,353 / 3,043 units (0.80 / 1.02 / 0.96 / 0.94 × a
week of D); storage 9,516 / 8,439 / 8,532 / 10,786 units (25.4 / 23.2 / 24.2 / 23.3 days of D); pack size median
2, maximum 110 / 129 / 52 / 84, packs > 1 for 152 / 151 / 165 / 168 of 300 items; minimum order median 4 units;
expediting lead 2, premium 2 per unit. 0 budget, 0 storage and 0 negative-stock violations; conservation error 0.0.

Total cost pooled over 4 windows:

| policy | none | pack + MOQ | budget | storage | expedite | all |
|---|---|---|---|---|---|---|
| fixed_rule | 2,010,078 | 2,099,990 | 1,522,149 | 1,943,373 | 2,008,214 | 1,295,204 |
| point·snaive7 | 1,578,320 | 1,713,419 | 1,415,345 | 1,572,678 | 1,582,422 | 1,285,322 |
| point·ets_ana7 | 1,442,221 | 1,610,753 | 1,332,034 | 1,440,270 | 1,445,446 | 1,227,478 |
| point·lgbm_tuned | 1,207,398 | 1,289,442 | 1,196,500 | 1,207,398 | 1,166,624 | 1,274,007 |
| quantile·snaive7 | 2,100,416 | 2,296,599 | 1,526,905 | 1,944,174 | 2,114,319 | 1,289,698 |
| quantile·ets_ana7 | 1,851,766 | 2,046,588 | 1,480,754 | 1,821,394 | 1,860,104 | 1,302,775 |
| quantile·lgbm_tuned | 1,773,100 | 1,978,095 | 1,494,739 | 1,767,770 | 1,772,059 | 1,288,110 |
| q_cycle·snaive7 (post hoc) | 1,411,354 | 1,520,233 | 1,333,107 | 1,411,354 | 1,413,857 | 1,342,316 |
| q_cycle·ets_ana7 (post hoc) | 1,282,566 | 1,409,155 | 1,231,642 | 1,282,566 | 1,305,049 | 1,329,591 |
| q_cycle·lgbm_tuned (post hoc) | 1,238,580 | 1,380,640 | 1,220,213 | 1,238,580 | 1,218,986 | 1,309,067 |
| oracle (reference) | 688,709 | 902,279 | 739,868 | 688,709 | 688,709 | 947,416 |

Units cut or added per constraint (pooled; binding reviews out of 48):

| policy | pack+MOQ: units added | budget: units cut (binding reviews) | storage: units cut (binding) | expedite: units expedited | all: budget cut / pack+MOQ added / expedited / storage cut |
|---|---|---|---|---|---|
| fixed_rule | 10,987 | 97,137 (45) | 15,130 (24) | 2,774 | 239,393 / 41,717 / 7,357 / 0 |
| point·snaive7 | 21,563 | 27,380 (33) | 1,265 (2) | 20,831 | 125,076 / 43,411 / 7,117 / 0 |
| point·ets_ana7 | 26,842 | 24,257 (28) | 328 (1) | 15,466 | 143,230 / 49,128 / 9,328 / 0 |
| point·lgbm_tuned | 27,138 | 4,882 (9) | 0 (0) | 17,134 | 55,728 / 43,286 / 13,519 / 0 |
| quantile·snaive7 | 22,440 | 84,554 (48) | 24,101 (32) | 10,370 | 230,504 / 44,982 / 11,954 / 0 |
| quantile·ets_ana7 | 25,369 | 65,173 (44) | 7,066 (10) | 8,893 | 212,188 / 47,821 / 10,021 / 0 |
| quantile·lgbm_tuned | 27,117 | 51,083 (43) | 2,419 (4) | 5,913 | 194,289 / 44,043 / 17,007 / 0 |
| q_cycle·lgbm_tuned (post hoc) | 29,060 | 7,259 (13) | 0 (0) | 15,723 | 49,367 / 40,452 / 10,442 / 0 |
| oracle (reference) | 29,432 | 21,103 (28) | 0 (0) | 0 (never expedited) | 94,624 / 25,872 / 0 / 0 |

Reading:
- **Pack + minimum order** raise every policy's cost (+82,044 for point·lgbm to +213,570 for the oracle), by forcing
  extra units into stock that is already holding-dominated.
- **Budget** *lowers* the cost of every over-stocking policy (fixed rule −487,929; quantile·snaive −573,511) because
  under the stated costs (holding 1 per unit-day, shortage 10 per lost unit) holding dominates and the budget simply
  stops them over-ordering. This is a property of the stated costs, not a benefit of budgets. It barely touches the
  lean point·lgbm policy (−10,898, binding at 9 of 48 reviews) and raises the oracle's cost (+51,159).
- **Storage** (set at the fixed rule's median) binds mainly the fixed rule (24 reviews) and quantile·snaive (32).
- **Expediting** reduces shortage units for every policy (e.g. point·ets 12,342 → 5,874) at a premium that roughly
  cancels the saving; only point·lgbm (−40,774) and q_cycle·lgbm (−19,594) gain noticeably.
- **All together** compresses the matrix: totals of the ten deployable policies span 1,227,478 – 1,342,316 (vs
  1,207,398 – 2,100,416 unconstrained). In the pooled `pooled_base_pairs_all_constraints` family **only one of 15
  pairs is distinguishable** (quantile·ets vs point·ets +75,297 [41,794, 115,263], Holm p 0.045, point lower);
  point·lgbm vs point·ets is +46,529 [−26,971, 109,444], not distinguishable. Cheapest deployable under "all":
  point·ets in w1, w3, w4 and point·lgbm in w2; the P3a orderings fail in most windows (`ordering_checks_by_scenario`).
  Constraints relative to none (family `pooled_all_constraints_vs_none`, Holm): lower for fixed, point·snaive,
  point·ets and the three quantile policies; higher for point·lgbm (+66,609 [30,736, 104,817], p 0.019); not
  distinguishable for the three q_cycle policies.

## 4. Stated-input sensitivity (one table)

Pooled total over 4 windows × 300 items. Rows 1–12: `rq3_windows_m5` (shortage:holding × lead time, no capacity);
rows 13–15: `rq3_capacity_m5` (ratio 10, lead 7, capacity level).

| setting | fixed | point snaive | point ets | point lgbm | quantile ets | quantile lgbm | q_cycle lgbm (post hoc) | oracle |
|---|---|---|---|---|---|---|---|---|
| ratio 2, L 3 | 1,802,836 | 1,189,525 | 1,107,394 | 862,312 | 980,945 | 939,859 | 605,927 | 560,886 |
| ratio 2, L 7 | 1,951,430 | 1,476,944 | 1,343,485 | 1,010,374 | 1,244,168 | 1,180,759 | 774,393 | 682,981 |
| ratio 2, L 14 | 2,242,339 | 2,003,289 | 1,782,668 | 1,329,558 | 1,766,587 | 1,623,292 | 1,118,836 | 943,162 |
| ratio 5, L 3 | 1,817,887 | 1,219,729 | 1,136,341 | 916,939 | 1,241,155 | 1,211,638 | 797,517 | 561,312 |
| ratio 5, L 7 | 1,973,423 | 1,514,960 | 1,380,511 | 1,084,258 | 1,591,405 | 1,526,209 | 995,332 | 685,129 |
| ratio 5, L 14 | 2,274,058 | 2,046,666 | 1,827,095 | 1,416,162 | 2,204,254 | 2,011,633 | 1,361,310 | 949,414 |
| ratio 10, L 3 | 1,842,972 | 1,270,069 | 1,184,586 | 1,007,984 | 1,467,461 | 1,450,684 | 996,745 | 562,022 |
| **ratio 10, L 7 (base)** | 2,010,078 | 1,578,320 | 1,442,221 | 1,207,398 | 1,851,766 | 1,773,100 | 1,238,580 | 688,709 |
| ratio 10, L 14 | 2,326,923 | 2,118,961 | 1,901,140 | 1,560,502 | 2,499,931 | 2,277,011 | 1,645,579 | 959,834 |
| ratio 20, L 3 | 1,893,142 | 1,370,749 | 1,281,076 | 1,190,074 | 1,713,804 | 1,695,583 | 1,256,575 | 563,442 |
| ratio 20, L 7 | 2,083,388 | 1,705,040 | 1,565,641 | 1,453,678 | 2,136,301 | 2,030,687 | 1,554,299 | 695,869 |
| ratio 20, L 14 | 2,432,653 | 2,263,551 | 2,049,230 | 1,849,182 | 2,848,435 | 2,569,139 | 2,043,031 | 980,674 |
| ratio 10, L 7, capacity 2.0 | 2,081,101 | 1,639,011 | 1,502,683 | 1,256,531 | 1,919,820 | 1,838,266 | 1,291,856 | 762,714 |
| ratio 10, L 7, capacity 1.5 | 2,084,112 | 1,644,431 | 1,507,767 | 1,260,216 | 1,923,398 | 1,842,878 | 1,295,666 | 779,760 |
| ratio 10, L 7, capacity 1.25 | 2,087,144 | 1,646,101 | 1,510,587 | 1,263,602 | 1,927,130 | 1,844,537 | 1,298,540 | 794,244 |

- Point lgbm < ets < snaive holds in **4/4 windows in all 12 cost cells**; quantile lgbm < ets < snaive in 4/4 except
  ratio 10 L 3 (2/4) and ratio 20 L 3 (3/4). The pooled point·lgbm vs point·ets difference is distinguishable
  (Holm) in every cell, from −91,002 (ratio 20, L 3) to −453,110 (ratio 2, L 14).
- Quantile vs point (pooled, Holm): quantile lower for snaive7 and ets_ana7 at ratio 2 with L 3 and 7, not
  distinguishable at ratio 2 L 14, point lower in every other cell; for lgbm_tuned point is lower in every cell. Same
  pattern as P3a's single window.
- Cheapest deployable: q_cycle·lgbm (post hoc) at ratio 2 (all L), ratio 5 L 3/7/14 and ratio 10 L 3;
  point·lgbm at ratio 10 L 7/14 and ratio 20.

## 5. Decomposition: which forecast property goes with cost (`rq3_windows_m5`, `decomposition.csv`)

13-day window demand at the 12 decision origins, 3,600 points per source per window; MASE and scaled bias are
per-item scaled then averaged (every item counts the same); unit bias, WAPE and q_τ / actual are sums over items
(high-volume items count more, as they do in cost). τ = 10/11 = 0.909.

| window | source | MASE | scaled bias | unit bias | WAPE | share ≤ q_τ | q_τ / actual (units) | point cost | point / oracle | quantile / oracle | q_cycle / oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| w1 | snaive7 | 0.548 | −0.008 | −0.006 | 0.499 | 0.897 | 1.851 | 446,384 | 2.281 | 2.876 | 2.031 |
| w1 | ets_ana7 | 0.475 | 0.054 | 0.033 | 0.439 | 0.861 | 1.705 | 395,963 | 2.023 | 2.455 | 1.777 |
| w1 | lgbm_tuned | 0.553 | −0.006 | −0.261 | 0.483 | 0.868 | 1.690 | 331,500 | 1.694 | 2.331 | 1.680 |
| w2 | snaive7 | 0.593 | −0.063 | −0.001 | 0.401 | 0.887 | 1.667 | 341,776 | 2.313 | 3.139 | 2.097 |
| w2 | ets_ana7 | 0.548 | −0.142 | −0.003 | 0.367 | 0.839 | 1.551 | 319,818 | 2.164 | 2.834 | 1.937 |
| w2 | lgbm_tuned | 0.645 | −0.100 | −0.234 | 0.423 | 0.844 | 1.508 | 269,700 | 1.825 | 2.707 | 1.883 |
| w3 | snaive7 | 0.536 | −0.007 | −0.023 | 0.438 | 0.894 | 1.671 | 379,412 | 2.255 | 3.046 | 1.990 |
| w3 | ets_ana7 | 0.467 | −0.017 | −0.008 | 0.398 | 0.853 | 1.544 | 352,205 | 2.093 | 2.723 | 1.832 |
| w3 | lgbm_tuned | 0.521 | −0.176 | −0.322 | 0.466 | 0.867 | 1.491 | 292,549 | 1.738 | 2.665 | 1.825 |
| w4 | snaive7 | 0.529 | −0.014 | 0.007 | 0.357 | 0.891 | 1.672 | 410,748 | 2.321 | 3.171 | 2.086 |
| w4 | ets_ana7 | 0.405 | −0.043 | −0.003 | 0.303 | 0.847 | 1.544 | 374,235 | 2.115 | 2.794 | 1.923 |
| w4 | lgbm_tuned | 0.549 | −0.132 | −0.249 | 0.374 | 0.845 | 1.509 | 313,649 | 1.772 | 2.648 | 1.833 |
| pooled | snaive7 | 0.552 | −0.023 | −0.005 | 0.417 | 0.893 | 1.708 | 1,578,320 | 2.292 | 3.050 | 2.049 |
| pooled | ets_ana7 | 0.473 | −0.037 | 0.003 | 0.370 | 0.850 | 1.579 | 1,442,221 | 2.094 | 2.689 | 1.862 |
| pooled | lgbm_tuned | 0.567 | −0.104 | −0.266 | 0.431 | 0.856 | 1.542 | 1,207,398 | 1.753 | 2.575 | 1.798 |

Descriptive Spearman rank correlations over the 12 window × source cells (`results.json`), cost/oracle against:

| policy | MASE | scaled bias | unit bias | WAPE | coverage − τ | q_τ / actual |
|---|---|---|---|---|---|---|
| point | −0.06 | 0.15 | 0.72 | −0.34 | 0.46 | 0.43 |
| quantile | 0.00 | −0.05 | 0.50 | −0.36 | 0.44 | 0.20 |
| q_cycle (post hoc) | 0.21 | −0.11 | 0.48 | −0.34 | 0.38 | 0.20 |

What the table shows, and what it does not:
- **Accuracy does not order cost.** AutoETS has the best window MASE in every window (0.405–0.548) and LightGBM the
  worst or second worst (0.521–0.645), yet LightGBM gives the cheapest point and quantile policies in every window.
  Spearman rank correlation over the 12 window × source cells between cost/oracle and MASE: −0.06 (point), 0.00
  (quantile), 0.21 (q_cycle).
- **Per-item scaled bias does not explain it either** (w1: LightGBM −0.006, about the same as seasonal naive −0.008,
  yet 114,884 cheaper with the point policy; rank correlations 0.15 / −0.05 / −0.11).
- **Unit-weighted bias goes with the cheapest source.** LightGBM under-forecasts total window demand by 23.4–32.2%
  in every window (pooled −26.6%); AutoETS and seasonal naive are within ±3.3%. High-volume items, where LightGBM is
  low, carry most of the units and therefore most of the cost; under-forecasting them cuts holding, which is 76–95% of
  every policy's cost under the stated costs. Between the two nearly unbiased sources, the one with the lower WAPE
  (AutoETS, in every window) gives the cheaper point and quantile policy. Rank correlation of point cost/oracle with
  unit bias over the 12 cells: 0.72 (quantile 0.50, q_cycle 0.48). This is an association across 3 sources × 4
  windows; it is not shown that removing the bias would change the cost, and with holding this dominant a forecast
  that is simply too low is rewarded. Chronos-2 (section 6) fits the same pattern in its one window.
- **Calibration:** the τ = 0.909 quantile covers 0.839–0.898 of outcomes (all sources slightly under-cover), but
  summed over items it sits 49–85% above realised demand (q_τ / actual 1.491–1.851), so the quantile policy holds far more than needed; this is
  why quantile > point for every source. Coverage gap and cost: rank correlation 0.46 / 0.44 / 0.38.

## 6. Chronos-2 (one window, `rq3_chronos_m5`)

One window (the P3a dates), so the item rule gives **exactly P3a's 300 items**; Chronos-2 zero-shot
(`amazon/chronos-2`, revision and weight checksum as PROTOCOL §12.8, CPU float32, context 512 days ending at each
cutoff, median as the point path, its own joint error pool like the other sources) at all 153 daily cutoffs.
**M5 is in Chronos-2's training data** (Chronos Datasets and GIFT-Eval Pretrain contain `m5`), so this is not clean
out-of-sample evidence; nothing here may be read as Chronos-2 generalising.

Cross-check: every non-Chronos number in this run equals P3a's run `rq3_inventory_m5-52a2d124113f` (fixed rule
429,505; point·snaive 338,565; point·ets 296,513; point·lgbm 252,125; quantile 449,706 / 382,568 / 375,241; oracle
139,533; the same pair differences, e.g. −42,052, −86,440, −44,388), so the P3b kind reproduces P3a on P3a's items.

| source | MASE | scaled bias | unit bias | WAPE | share ≤ q_τ | q_τ / actual | point cost | quantile cost | q_cycle cost (post hoc) |
|---|---|---|---|---|---|---|---|---|---|
| snaive7 | 0.567 | −0.017 | 0.005 | 0.398 | 0.896 | 1.699 | 338,565 | 449,706 | 298,109 |
| ets_ana7 | 0.433 | −0.048 | −0.012 | 0.322 | 0.845 | 1.540 | 296,513 | 382,568 | 263,104 |
| lgbm_tuned | 0.545 | −0.161 | −0.276 | 0.402 | 0.853 | 1.531 | 252,125 | 375,241 | 256,792 |
| chronos2 | 0.655 | −0.597 | −0.331 | 0.430 | 0.819 | 1.496 | 239,634 | 365,203 | 256,204 |

(oracle 139,533.) Chronos-2 has the **worst** window MASE and the most negative bias of the four sources, and gives
the **cheapest** point (239,634; fill rate 0.815) and quantile (365,203) policy: the same pattern as LightGBM, more
strongly. Tested (Holm, family `pooled_base`): quantile·chronos2 vs point·chronos2 +125,569, point lower;
point·chronos2 vs fixed −189,871 and quantile·chronos2 vs fixed −64,302, both lower than the fixed rule. **Not
tested:** point·chronos2 vs point·lgbm_tuned (the pre-specified pair list has no Chronos-2 source pairs); the
12,491 difference is a single-window total without an interval. Cost: 2,489 s wall for one window, almost all of it
Chronos-2 (each call spawns a data-loader worker); one window only for that reason. A first attempt segfaulted
(exit 139) when torch loaded after LightGBM in the same process; fixed in b5b7c21 by computing Chronos-2 first.

## Answers on development data (plain words)

1. **Multi-window.** P3a's ordering of policies and forecast sources is the same in all four windows; costs vary
   across windows by a coefficient of variation of 0.07–0.12, but the differences between policies are much larger
   than that spread and keep their direction. Pooling 48 review cycles makes all 15 pooled pairs distinguishable
   (P3a: 14 of 15) and turns P3a's "quantile·snaive vs fixed rule, not distinguishable" into "fixed rule lower" (+90,338).
2. **Better forecasts and cost.** Within one policy, a lower-cost forecast source is consistently LightGBM, then
   AutoETS, then seasonal naive, but this follows volume-weighted under-forecasting more than accuracy. The thesis
   should not claim that more accurate forecasts lowered cost here.
3. **Uncertainty (quantile policy).** The pre-specified quantile policy costs more than the point policy for every
   source in the base setting and in 9 or more of 12 sensitivity cells per source; the reason visible in the data is
   that its window quantile, summed over items, sits far above realised demand under holding-dominated costs.
4. **Capacity.** A binding shared dock adds 49,133–79,628 (3–5%) to every deployable policy's pooled cost and does
   not change any ordering. Better (leaner) forecasts reduce capacity cost only by shipping fewer units.
5. **Constraints.** Pack/MOQ raise every cost; budget and storage lower the cost of over-stocking policies (stated
   costs reward holding less). With all constraints active the differences between forecast sources and policies
   become statistically indistinguishable (1 of 15 pairs distinguishable): **under binding operational constraints,
   forecast quality mattered much less in this simulation.**

## Limits / not shown

- Stated inputs throughout; censored sales as demand; development data only; one cost structure family (holding 1 per
  unit-day, linear shortage) in which holding dominates, which drives most conclusions.
- The four windows share items and are seasonally different (spring, summer, autumn incl. Christmas, spring); four
  windows are few for a statement about the spread. Pooled bootstrap blocks may span window boundaries.
- 300 of 777 eligible item-stores, item-store level only; no hierarchy, no prices.
- The budget and storage limits are derived from the same window's fixed-rule run (look-ahead in the *parameter*, not
  in any policy); pack/MOQ/capacity use only visible history.
- No policy plans against capacity or budget; the oracle is not a constrained optimum (under "all" it is 947,416,
  above its unconstrained 688,709, and its shortage rises to 37,824 units through the proportional budget cut).
- Proportional allocation with floor-to-pack can drop large-pack items to 0 under a tight budget; a different
  stated allocation rule could change the "all" results.
- LightGBM is tuned once per window at the first cutoff. The decomposition is descriptive (12 cells).
- The stockout robustness variant of P3a was not repeated in P3b.

## Earlier code found wrong (fixed in this package)

1. `simulate.simulate` (73928c7) summed only holding/shortage/ordering/expedite into `cycle_costs`; overtime was in
   the totals but not in the per-cycle loss that the paired tests use. Fixed in 1596b20; test
   `test_overtime_is_part_of_the_per_cycle_cost_used_by_the_paired_comparisons`. P3a unaffected (no capacity).
2. `simulate.simulate` (73928c7) charged holding only on shelved stock; units deferred on the dock were owned but
   free, so the first capacity run showed capacity *lowering* every policy's cost (e.g. fixed rule −74,530 at level
   1.5, run deleted). Fixed in c6f940a (`dock_holding` cost line); the results above use the fix.

