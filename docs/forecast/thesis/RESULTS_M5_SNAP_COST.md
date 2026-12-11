# Results: SNAP on M5 by category, source split in LightGBM, capacity cost (P14)

Rule: `PROTOCOL.md` §19 (released `e94374c`, corrections §19.8 `3f1a5a7`), written before code and run.
Run: `rq1_m5_snap_cost-9b75b4c253ec` (code `dac30a1`), started 2026-11-21 00:11 CET, ended 06:06 CET (5.9 hours,
3,111 tasks, no fit errors, no series dropped). `verify` passes. Development data only; not a blind final test.
Written 2026-11-21, 06:10 CET, by the author. Serves RQ1 (signal → forecast) and RQ3 (forecast → decision cost).

Population: 129 series (levels 3, 4, 5, 6, 8, 9), 13 scored origins of 28 days (364 days), 4 warm-up origins.
All changes are in percent; brackets are the two-way bootstrap interval (origins and series, 2,000 draws); p is
DM-HLN with Holm. "Control" is the same model with SNAP days permuted within each month.

## 1. Reading A: is the SNAP gain in food? (RQ1)

`arimax_s` against `arima`, forecast error (RMSSE):

| Level | FOODS | HOBBIES | HOUSEHOLD | FOODS − HOBBIES |
|---|---|---|---|---|
| 4 category (1 series each) | −17.2 (−27.0, −6.7), p 0.080 | −0.7 (−2.4, +1.1) | −4.5 (−7.4, −1.6), p 0.080 | −16.4 (−25.3, −4.4) |
| 5 department | −15.0 (−25.4, −2.7), p < 0.001 | −0.1 (−2.2, +1.1) | −3.8 (−7.0, −1.3), p 0.029 | −14.9 (−25.7, −2.4) |
| 6 state × category | −18.6 (−32.6, −2.8), p 0.002 | +0.1 (−1.2, +1.9) | −3.6 (−5.7, −1.6), p 0.003 | −18.7 (−32.0, −2.8) |
| 8 store × category | −11.5 (−19.7, −3.7), p < 0.001 | −0.3 (−0.8, +0.2) | −1.6 (−3.4, 0.0), p 0.143 | −11.2 (−19.5, −3.6) |
| 9 store × department | −7.5 (−13.5, −2.3), p 0.001 | −0.2 (−0.7, +0.4) | −1.7 (−2.9, −0.6), p 0.016 | −7.3 (−13.0, −2.4) |

Control for FOODS: −0.5 to +2.4 (no gain). **Verdict under the rule: gain in FOODS at levels 5, 6, 8, 9; at level 4
the interval is below zero but Holm p is 0.080 (one series), so no gain is stated there. HOBBIES: no gain at any
level, as fixed in advance. The gain is food-specific at levels 5, 6, 8, 9.** HOUSEHOLD shows a smaller gain
(−1.6 to −4.5), passing the rule at levels 5, 6, 9; this was not predicted and is reported as found.
Without the window that contains 25 December the sizes are −7.9 to −20.4 for FOODS; verdicts unchanged.

`Hd+S` against `Hd` (LightGBM with day of month): FOODS −0.3 to −5.5; the rule passes only at level 8
(−4.0 (−8.1, −0.2), p 0.049) and level 9 (−2.1 (−3.5, −0.7), p 0.033). Not food-specific under the rule at any
level on all scored windows.

## 2. Reading B: sources in LightGBM (RQ1)

| Pair | Level 3 store | Level 8 store × category | Level 9 store × department |
|---|---|---|---|
| `H+S` vs `H` (no day of month) | −6.5 (−14.1, −0.2), p 0.014 | −3.5 (−7.0, −1.0), p 0.001 | −0.2 (−2.7, +3.2), p 0.918 |
| `Hd+S` vs `Hd` | −4.2 (−7.9, −0.4), p 0.036; control −2.5 | −1.4 (−3.2, +0.3), p 0.122 | −1.5 (−3.2, −0.1), p 0.122 |
| `Hd+E` vs `Hd` (no control) | −7.3 (−14.4, −0.5), p 0.335 | −3.3 (−8.7, +1.2), p 0.335 | −4.8 (−10.1, −0.1), p 0.335 |
| `H+E` vs `H` (no control) | −4.5 (−10.8, +0.7), p 0.542 | −5.4 (−13.0, +0.1), p 0.542 | −4.6 (−11.8, +0.3), p 0.542 |

**Verdict:** SNAP gives LightGBM a gain when the model has no day of month (levels 3 and 8) and at level 3 with
day of month. Events give no gain under the rule at any level (Holm p 0.34 to 0.84); without the 25 December
window the event sizes fall to −0.8 to −4.4. So the event "gain" of §18 in LightGBM is mostly the Christmas window.
Reading by the author, not a test: in the M5 calendar file the SNAP days are the same ten days of every month in each
state (California 1 to 10; Texas 1, 3, 5, 6, 7, 9, 11, 12, 13, 15; Wisconsin 2, 3, 5, 6, 8, 9, 11, 12, 14, 15; counted
from `calendar.csv`, not taken from the M5 paper), so a day-of-month feature
already carries most of the SNAP pattern. This fits the smaller `Hd+S` gain; it was not tested separately.

## 3. Reading C: capacity cost (RQ3)

Capacity fixed at the origin for 28 days, `C = forecast × (1 + q)`, `q` from the model's own earlier relative
errors; cost `c_o·max(C−y,0) + c_u·max(y−C,0)`. Primary ratio 1. Change in total cost, `arimax_s` against `arima`:

| Series | Ratio 0.5 | Ratio 1 (primary) | Ratio 3 |
|---|---|---|---|
| Level 3, 10 stores | −16.1 (−24.7, −7.0) | **−15.6 (−24.8, −5.7)** | −13.2 (−23.6, −2.1) |
| Level 8, 30 series | −11.7 (−19.5, −4.3) | **−12.6 (−20.4, −4.4)** | −11.3 (−20.5, −1.7) |
| Level 8, FOODS only (10) | −16.8 (−27.1, −7.4) | **−17.8 (−28.1, −7.7)** | −16.0 (−27.5, −2.6) |
| Level 9, 70 series | −9.3 (−14.6, −4.1) | **−9.8 (−15.8, −4.4)** | −8.8 (−15.3, −1.8) |
| Level 9, FOODS only (30) | −12.8 (−20.3, −5.4) | **−13.5 (−21.3, −5.9)** | −11.9 (−20.8, −2.2) |

Holm p ≤ 0.001 at ratios 0.5 and 1, 0.011 at ratio 3. Control −0.7 to +1.6. Coverage of the two models differs by
at most 2.7 points in every cell (for ratio 1: 47 to 52 %, target 50 %), so every pair is comparable.
Without the 25 December window: −9.3 to −19.5, verdicts unchanged. **Verdict: gain in every cell.**

`Hd+S` against `Hd` (LightGBM): −0.9 to −4.8; intervals include zero in every cell; **no gain under the rule**
(one cell, level 9 FOODS at ratio 0.5, has Holm p 0.030 with interval −4.4 to +0.6).

## 4. What limits the cost result (stated by the author)

1. **The best model without SNAP is already cheaper than ARIMA with SNAP.** Total cost at ratio 1 relative to
   `arimax_s`: `lgbm:Hd` −2.6 % (stores), −5.9 % (level 8), −4.7 % (level 9); `lgbm:Hd+S` −6.0, −8.0, −5.7 %;
   `lgbm:Hd+E+S` −8.2, −8.4, −6.5 %; `arima` +18.5, +14.4, +10.9 %; `ets` +27.7, +21.7, +16.4 %;
   `seasonal_naive_7` +48.4, +42.0, +34.8 %. So the full chain signal → forecast → lower cost is shown for the
   statistical model. For the stronger model the cost change from SNAP is −1.1 to −3.5 % at ratio 1 and not
   separated from zero.
2. Cost ratios are assumptions; the reading is a capacity cost, not an inventory cost (§19.4 doubts ii, iii).
3. The decision-side study (Steinker et al. 2017) was read only as an abstract; the cost form is the author's wording.
4. The unexplained gain of the 14-day-shifted calendar in §18 stays unexplained; this run replaced that control
   with the permuted calendar, which for LightGBM gives −0.3 to +2.8 in the FOODS cells, −2.5 at level 3, and +12.1 at one
   single-series cell (HOUSEHOLD, level 4); for ARIMA −0.5 to +2.4 in every cell.

## 5. Author's own recompute

From `forecasts.parquet` with separate code (scratch, not in the repo): RMSSE changes of reading A (all 30 cells)
and total-cost changes and coverage of reading C (all 30 cells for both pairs, with and without the 25 December
window, and the control) agree with the run's `comparisons.csv` to 0.1 points. Intervals and p-values were not
recomputed. One difference in method: the run sets a negative point forecast to zero before computing capacity
(150 day-points, all LightGBM at level 9); my code did not, and the totals still agree to 0.1 points.

## 6. Later reading: capacity cost of SNAP in LightGBM without day of month (PROTOCOL §19.9), exploratory

Rule §19.9 (`e3f9173`) written before these numbers. Computed 2026-11-21, 13:08 CET by the author from `cost_series_origin.csv`
of the same run with the run's own functions (`later_19_9/later_cost.py`, output `later_19_9/later_cost_19_9.csv`);
no new forecast. Check: the same script reproduces the 30 `arimax_s` cells of reading C exactly (largest
difference 6e-11). **Pair 1 has no permuted control** (that model was not run).

Change in total capacity cost, ratio 1, all scored origins:

| Series | 1. `H+S` vs `H` (SNAP, no day of month) | 3. `Hd` vs `H` (day of month alone) | 2. `H+S` vs `Hd` |
|---|---|---|---|
| Level 3, 10 stores | −6.4 (−13.3, +1.9), p 0.012 | −6.8 (−13.1, −0.4) | +0.5 (−4.7, +6.4) |
| Level 8, 30 series | **−7.8 (−12.9, −2.0), p 0.001** | −7.5 (−11.3, −3.4) | −0.4 (−3.6, +2.9) |
| Level 8, FOODS only (10) | **−11.4 (−18.3, −3.4), p 0.001** | −8.9 (−14.3, −3.1) | −2.7 (−7.2, +2.0) |
| Level 9, 70 series | −1.8 (−7.3, +4.7), p 0.582 | −5.7 (−8.8, −2.8) | +4.2 (−1.2, +11.5) |
| Level 9, FOODS only (30) | −3.8 (−11.0, +5.0), p 0.582 | −7.0 (−10.8, −2.6) | +3.4 (−3.0, +12.5) |

Coverage of the two models differs by at most 2.1 points in every cell of every ratio. Ratios 0.5 and 3 give the same
picture for pair 1 (level 8: −7.4 and −8.2; level 8 FOODS: −11.2 and −11.8; level 9 not separated from zero).
Without the 25 December window pair 1 is below zero in 14 of 15 cells (−4.2 to −14.3; the one exception is level 3
at ratio 0.5, −7.3 (−13.5, +0.6)); pair 2 stays inside zero in all 15.

**Wording under §19.9.** "Gain (no control)" for SNAP without day of month: level 8, all series and FOODS, at all
three ratios. Not at level 3 on all scored origins (interval includes zero) and not at level 9. Day of month alone
(pair 3) lowers cost by 5.7 to 8.9 % in every cell at ratio 1 (14 of 15 cells over the three ratios; the exception
is level 3 at ratio 3, −7.5 (−15.7, +0.4)). The two ways are not separated from each other (pair 2: every
interval includes zero).

**Reading by the author.** This supports, and does not prove, that the day-of-month feature carries the same pattern as
the SNAP calendar: each lowers LightGBM's cost by a similar amount at levels 3 and 8, and having SNAP instead of day
of month makes no measurable difference. Limits: no permuted control for pair 1; day of month can also carry other
monthly patterns (pay days), so pair 3 is not a SNAP effect by itself; at level 9 SNAP alone does not show a gain
while day of month does.
