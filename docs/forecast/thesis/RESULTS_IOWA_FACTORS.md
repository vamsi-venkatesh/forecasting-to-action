# Results: outside factors in the weekly Iowa ordering case (PROTOCOL_IOWA_OPS.md addition D9, experiment part)

Addition D9 of PROTOCOL_IOWA_OPS.md (commit `125b7ed`). Every number below is copied from a file in the run folder
`iowa_factors_select-87d207511567`, which `python -m forecast_worker.experiments verify` accepts (manifest sha256
`c57bb5abf9a7d0ebecc279f2029cce05aca599c9464fb406c452ef4477a1866f`). The tables were printed by
`python -m forecast_worker.experiments.iowa_factors results <run folder>`. The selection uses the tuning year only
(origins before 4 November 2024). Year 1 and year 2 were not used, because no group passed.

## 1. Result

No factor group passed the D9 rule. W1 (calendar), W2 (Des Moines weather), W3 (economy and prices) and W4 (news) each
failed condition (a), and each failed condition (b). The driver forecast is therefore H, the recorded system forecast,
and that is the result (file `selected.json`, committed as `forecast_worker/experiments/configs/iowa_factors_selected.json`
in commit `d231e2b`). As D9 requires in this case, stage `factors_run` (forecasts for year 1 and year 2, accuracy,
ordering simulation, paired differences) was not run, and the live-test preparation (second seal, fourth method) was not
done. The code for both exists and refuses to start while the committed selection has no passed group.

Expected before the run (D9): W1 passes with a gain of 0.005 to 0.02 in weighted error; W2, W3 and W4 do not pass.
The first part of this expectation was not met: H+W1 had a pooled error 0.00091 below H (1.30146 against 1.30237),
not significant at either horizon, and above its own control (W1 with every event moved by 26 weeks, 1.30055).

## 2. Method as fixed

- **Model.** The product's weekly scale path as recorded for the case (`iowa_ops_forecasts-c230a810976b`: scale-rule-3,
  calibration v3, horizon 3, gap 0, holdout 8, weekly refit 8, blocks of 8 origins from 2022-11-07, panel = the 2,238
  items of the union of the three years' eligible items). In scale-rule-3 the global LightGBM (lags 1 to 4 and 52,
  rolling mean of 4, week number) is a member of the combinations r3_fast (ETS, Theta, LightGBM) and r3_slow (TSB,
  IMAPA, LightGBM). A variant adds columns to the LightGBM only, through the new opt-in parameter
  `scale_lgbm_exog` (`forecast_worker/scale/globalml.py`, class `Exog`). The statistical members, the guard, the
  calibration and the selection by demand class run unchanged. Every variant trains on the same panel rows.
- **H reproduces the recorded path.** H is the same code path with no added column. In each of the 7 selection
  blocks, H's selected tail forecasts were compared with the recorded `system_forecasts.parquet` for every origin of
  the block (columns item, origin, horizon, point forecast, 80 % range, model): equal in all 7 blocks, 51,405 to
  53,643 rows per block (`run_parts.json`, field `equals_recorded`). A unit test checks the same on a synthetic panel
  and checks that an added column changes only the LightGBM member.
- **Timing.** A forecast made at the end of week t may use a factor row only when its `available_at` is not later than
  the end of the Sunday of week t (Monday of week t+1, 00:00 UTC, the moment that week's sales row is published). Each
  factor table is indexed by target week d; row d is built only from rows available by d 00:00 UTC. A training row of
  week d reads row d. A forecast from origin o reads row o+1 for every target week (the value as of the origin), and
  for W1 the row of the target week itself. The monthly builder records the latest `available_at` it read per row:
  0 rows past the cut for W3 and W4 (`factor_info.json`, `timing_violations`). Tests cover the cut, a row published one
  second late, the weather week and the future rows.
- **W1 calendar (26 columns).** For New Year's Eve, Super Bowl Sunday, St Patrick's Day, Easter, Halloween,
  Thanksgiving, Christmas, and the other US federal holidays (one count column), the number of dates in the target
  week, in the week after it and in the week two weeks after it (24 columns); working days of the warehouse (Monday
  to Friday without federal holidays on their observed weekday); week of the month of the Monday. Control: every
  event column moved 26 weeks later, working days and week of the month kept.
- **W2 weather (8 columns).** NOAA GHCN-Daily, station USW00014933, listed by NOAA as "DES MOINES INTL AP" (checked in
  `ghcnd-stations.txt`, sha256 `437ee87f...d0dc3`). Daily TMAX, TMIN, PRCP, SNOW, 2011-01-01 to 2026-10-25, one
  request to NOAA's access service with a generic client string; raw file
  `$THESIS_DATA_DIR/iowa_noaa_daily/raw/USW00014933_2011-01-01_2026-10-25.csv`, sha256
  `6f8aab229e7d9e548789104e66557500c902eeb3431fc433e4da438bf0062acb` (recorded in `iowa_factors.NOAA_FILES`).
  Weekly (Monday to Sunday) mean TMAX, mean TMIN, sum PRCP, sum SNOW, each also as the deviation from the mean of the
  same ISO week in all earlier years. A week is available when it has ended. 826 weeks; the only missing days are the
  5 days before 2011-01-01 in the first, partial week.
- **W3 economy and prices (70 columns), W4 news (30 columns).** The cached monthly series of the monthly study,
  checksums unchanged, nothing downloaded: W3 = the 14 series of groups F2 to F5, W4 = the 6 GDELT series of F7
  (volume and tone for three phrases). Per series: the latest month published by the cut, its value, its change over
  1, 3 and 12 months (log change; arithmetic change for a series with any value at or below 0) and its age in weeks.
  Revisions are used as published (latest vintage by the cut).
- **Controls.** W2, W3, W4: five placebo sets each (random walks with the step size and the availability dates of the
  real series, seeds 1 to 5; `rq1_iowa.placebo` for the monthly series, the same construction on the weekly weather
  series) and a copy of the group's table moved 52 weeks later.
- **Selection.** 13 origins, every fourth week of the tuning year (2023-11-06 to 2024-10-07), horizons 1 and 2, the
  1,714 products eligible for the tuning year. Loss: absolute error divided by the item's mean absolute lag-1
  difference of the weeks before the tuning year (RESULTS_IOWA_OPS.md section 6). Points common to all 24 variants:
  44,564 (= 1,714 x 13 x 2). Paired test per group against its baseline (H for W1, H+W1 for the others):
  `rq2.run_family` (DM-HLN over origins with the overlap lags of spacing 4, which are 0 at horizons 1 and 2; bootstrap
  interval over origins with block lags + 1 = 1; 2,000 draws, seed 20261117; Holm over the two horizons).

## 3. Selection table (tuning year only)

Pooled scaled absolute error per variant (tuning year, 13 origins, horizons 1 and 2, 44,564 item-origin-horizon points common to every variant; file `pooled.csv`):

| variant | pooled error | horizon 1 | horizon 2 | points of the variant |
|---|---:|---:|---:|---:|
| H | 1.30237 | 1.29447 | 1.31027 | 44,564 |
| H+W1 | 1.30146 | 1.29626 | 1.30665 | 44,564 |
| H+W1+W2 | 1.30318 | 1.29763 | 1.30873 | 44,564 |
| H+W1+W3 | 1.29187 | 1.28888 | 1.29487 | 44,564 |
| H+W1+W4 | 1.30181 | 1.29717 | 1.30645 | 44,564 |
| H+W1~shift26 | 1.30055 | 1.29662 | 1.30447 | 44,564 |
| H+W1+W2~placebo1 | 1.29241 | 1.29227 | 1.29254 | 44,564 |
| H+W1+W2~placebo2 | 1.29433 | 1.29342 | 1.29525 | 44,564 |
| H+W1+W2~placebo3 | 1.29311 | 1.29071 | 1.29551 | 44,564 |
| H+W1+W2~placebo4 | 1.28542 | 1.28837 | 1.28246 | 44,564 |
| H+W1+W2~placebo5 | 1.29622 | 1.29116 | 1.30129 | 44,564 |
| H+W1+W2~shift52 | 1.29773 | 1.29407 | 1.30140 | 44,564 |
| H+W1+W3~placebo1 | 1.29058 | 1.29070 | 1.29046 | 44,564 |
| H+W1+W3~placebo2 | 1.28729 | 1.28725 | 1.28732 | 44,564 |
| H+W1+W3~placebo3 | 1.28273 | 1.28594 | 1.27951 | 44,564 |
| H+W1+W3~placebo4 | 1.29041 | 1.28603 | 1.29480 | 44,564 |
| H+W1+W3~placebo5 | 1.29473 | 1.29286 | 1.29661 | 44,564 |
| H+W1+W3~shift52 | 1.29184 | 1.28900 | 1.29468 | 44,564 |
| H+W1+W4~placebo1 | 1.29606 | 1.29459 | 1.29753 | 44,564 |
| H+W1+W4~placebo2 | 1.28702 | 1.28846 | 1.28558 | 44,564 |
| H+W1+W4~placebo3 | 1.29437 | 1.29051 | 1.29823 | 44,564 |
| H+W1+W4~placebo4 | 1.29141 | 1.28975 | 1.29307 | 44,564 |
| H+W1+W4~placebo5 | 1.29148 | 1.28828 | 1.29468 | 44,564 |
| H+W1+W4~shift52 | 1.30305 | 1.29301 | 1.31309 | 44,564 |

Condition (a), paired difference variant minus baseline per horizon (DM-HLN, lags 0 at origin spacing 4; bootstrap over origins, block 1; Holm over the two horizons; file `tests.csv`):

| group | variant | baseline | horizon | mean difference | 95 % interval | DM-HLN p | Holm p | (a) at this horizon |
|---|---|---|---:|---:|---|---:|---:|---|
| W1 | H+W1 | H | 1 | +0.00179 | -0.00011 to +0.00388 | 0.127 | 0.255 | no |
| W1 | H+W1 | H | 2 | -0.00362 | -0.01200 to +0.00356 | 0.408 | 0.408 | no |
| W2 | H+W1+W2 | H+W1 | 1 | +0.00137 | -0.00110 to +0.00460 | 0.385 | 0.771 | no |
| W2 | H+W1+W2 | H+W1 | 2 | +0.00208 | -0.00405 to +0.00828 | 0.547 | 0.771 | no |
| W3 | H+W1+W3 | H+W1 | 1 | -0.00738 | -0.01452 to +0.00004 | 0.0876 | 0.175 | no |
| W3 | H+W1+W3 | H+W1 | 2 | -0.01178 | -0.02809 to +0.00231 | 0.177 | 0.177 | no |
| W4 | H+W1+W4 | H+W1 | 1 | +0.00091 | -0.00186 to +0.00347 | 0.528 | 1 | no |
| W4 | H+W1+W4 | H+W1 | 2 | -0.00020 | -0.00938 to +0.00781 | 0.966 | 1 | no |

Pass or fail per group (file `selected.json`):

| group | pooled error | baseline pooled error | (a) | lowest control pooled error (which) | (b) | passed |
|---|---:|---:|---|---|---|---|
| W1 | 1.30146 | 1.30237 | no | 1.30055 (H+W1~shift26) | no | no |
| W2 | 1.30318 | 1.30146 | no | 1.28542 (H+W1+W2~placebo4) | no | no |
| W3 | 1.29187 | 1.30146 | no | 1.28273 (H+W1+W3~placebo3) | no | no |
| W4 | 1.30181 | 1.30146 | no | 1.28702 (H+W1+W4~placebo2) | no | no |

Result: no group passed; driver forecast = H.


The real groups were not separated from their controls. Several placebo sets of random walks had a lower pooled error
than the real group (W2: all five placebos; W3: four of five, and its 52-week shifted copy; W4: all five). The pooled error of
the 15 placebo variants ranges from 1.28273 to 1.29622, a spread of 0.01349, larger than any difference between a real
group and its baseline (at most 0.00959, W3).

## 4. Selected groups

None. `selected.json`: `"passed": []`, `"driver": "H"`, `"result": "no group passed; driver forecast = H"`.
Committed before any stage 4 work (commit `d231e2b`).

## 5. Accuracy, stock, service and cost with the driver forecast (stage factors_run)

Not run. With no passed group the driver forecast is H, whose forecasts, accuracy rows and ordering results are the
recorded ones in RESULTS_IOWA_OPS.md sections 3, 4 and 6 (year 1 and year 2, both seen). D9: "If none passes, the
driver forecast is H and that is the result." No year 1 or year 2 table is produced here.

## 6. Live-test preparation

Not done, because no group passed: no second sealed forecast was made, no driver setting was fixed on year 2, and the
live test keeps its three methods. The first seal (`iowa_ops_seal-b89b64284d5f`, sha256 `2a955950...9336f`), the D3
settings file `configs/iowa_ops_live_chosen.json` and every recorded run folder were not changed. The code for the
second seal (`iowa_factors seal2`, factor rows cut at 2026-10-26 00:00 UTC) and for the driver as a fourth live method
(`iowa_ops.live_compare_driver`, `live_test --factors`) is committed and tested on synthetic data only; it runs only if
`configs/iowa_factors_live_chosen.json` exists, which it does not.

## 7. Deviations from D9

1. **W3 holds 14 series, not 22.** D9 calls W3 "the 22 monthly series of the monthly study (groups F2 to F5)". The
   monthly study's list (`iowa_sources.FACTORS`) has 22 series in total: 14 in F2 to F5, 2 in F6 (monthly statewide
   weather) and 6 in F7 (news). W3 uses the 14 of F2 to F5 as the group names say; F7 is W4; F6 is not used because
   W2 is the weekly weather group.
2. **Settings of the global model.** D9 lists "stable scale, inactive rule, plausibility guard" among the model's
   settings and also says H is "as recorded". The recorded forecasts were made with the scale "season" (the default)
   and without the inactive rule or the plausibility guard (those came with D6 and D7 after the recorded run). Since
   the task requires H to reproduce the recorded path, all variants use the recorded settings: scale "season", no
   inactive rule, no guard. An H with the D6 settings would differ from the recorded system forecast.
3. **Issue step not re-estimated in the selection runs.** The selection runs set `scale_issue_refit` to false. The
   issued forecast at the panel's last week is not used by the selection; the tail forecasts that are scored come
   before the issue step. That they are unaffected is shown by H's equality with the recorded forecasts in all 7
   blocks. Stage factors_run would have used the recorded parameters unchanged (issue refit on).
4. **Worker count.** The selection ran in three processes with 3 workers each instead of 6. The scale path's results do
   not depend on the worker count (LightGBM runs with one thread); H's equality with the recorded forecasts confirms it.
5. **Reading of condition (a).** D9: "a Holm-adjusted p below 0.05 over the two horizons with a block-bootstrap interval
   that excludes zero". Read as: at one or more of the two horizons the Holm p is below 0.05 and the interval of
   (variant minus baseline) lies entirely below zero. Both horizons are shown; under the stricter reading (both
   horizons) the result is the same, since no group met it at any horizon.
6. **Block of the bootstrap.** With origins four weeks apart, forecasts at horizons 1 and 2 do not overlap, so the
   harness's overlap rule gives lags 0 and block 1 (a bootstrap over origins). Stated, not changed.
7. **Placebo seeds.** "Seeds 1 to 5" are passed to the existing placebo builder, which seeds series k of a group with
   seed x 100 + k (as in the monthly study).

## 8. Run folder, time, memory

| run folder | manifest sha256 | verify |
|---|---|---|
| `iowa_factors_select-87d207511567` | `c57bb5abf9a7d0ebecc279f2029cce05aca599c9464fb406c452ef4477a1866f` | verified: manifest, outputs and inputs match |

- One block, one variant, measured first (H+W1+W3, 96 added columns, block 7, 6 workers, machine otherwise idle):
  164.25 s for the scale-path evaluation of the block (8 origins; LightGBM 110.7 s in the backtest), 47.1 s to build
  all factor tables, parent peak 1,642 MB.
- The selection: 7 blocks x 24 variants = 168 scale-path evaluations, in three processes from 01:48 UTC; wall time
  13,881 s (3.86 h, `manifest.json`); sum over evaluations 41,280 s; per evaluation 188 to 483 s (median 228 s); largest
  parent peak 2,007 MB (`run_parts.json`).
- The three processes finished within seconds of each other and each started the final step; two stopped with a
  missing-folder error while removing the parts folder, one wrote the manifest. The folder verifies; the outputs are
  deterministic from the parts.
- Code: commits `962f3d5` (added columns), `77ba50b` (factor tables, selection), `deb1327` (stage factors_run, second
  seal, live method, tables), `d231e2b` (selection result). The three processes were started at commit `77ba50b`
  and ran its code; the manifest, written at the end, records the then current commit `deb1327`, which added only
  functions the selection does not call (stage factors_run, second seal, tables, live method).

## 9. Limits and what is not shown

- One selection run on the tuning year, 13 origins. Thirteen origins give the paired tests little power; the controls
  show that differences of the size seen here (under 0.01 in scaled error) arise from uninformative columns.
- The outside factors enter only the LightGBM member of a three-model combination, so their effect on the issued
  forecast is diluted by design; this is the product's model as it is, not a test of a factor model on its own.
- Weather is the observed weather of one station, read from NOAA in November 2026 (values may include quality-control
  revisions made after the week). No weather forecast is used, so no future weather enters.
- The monthly series are used with their recorded publication dates; back-filled months use the recorded delay
  (as in the monthly study).
- Not shown: year 1 and year 2 accuracy, stock, lost margin, total cost and fill rate with a driver forecast; the paired
  differences to the recorded system, the spreadsheet method and the fixed rule; the second seal; the driver's live
  setting. None exists, because no group passed. No causal statement is made.
