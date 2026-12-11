# Scale path (steps 1-2): what it is, how it differs, what it measured

Branch `forecast/workbench`. Spec: `SCALE_RESEARCH_2026-11-14.md` §5 (plan, thesis guard), §5.3 item 1. Code:
`forecast_worker/scale/`. Benchmark: `tools/scale_bench.py`, outputs in `docs/forecast/scale-bench/`. Every figure below is
copied from a file the benchmark wrote; nothing here is estimated unless labelled.

**Status (step 3b).** The scale path's default rule is **`scale-rule-3`** (tier standard, no CES): one fixed combination
per demand class, 2 % guard (§8.2); rules 1 and 2 stay runnable by `params["scale_rule"]`. Chosen by the pre-registered
decision D (§8.3) on fresh panels, **all-series holdout RMSSE: 0.6666 vs rule 1's 0.6704 on fresh synthetic mix 10,000
(-0.6 %), 0.8053 vs 0.8202 on 100 fresh M5 items, 914 series (-1.8 %)**. Time at 10,000 series: 316.0 s at 1 worker, 138.7 s
at 6. The gains are small and the ranges are not validated; read the full results and limits in **§8.4**. Worker-count
identity: **bit-identical for any worker count, now also at 10,000 series** (1 vs 6 workers, every result file, sha256).
The earlier 10,000-series difference was LightGBM's thread count (threads were = workers); the global model now always
trains with one thread, in the parent, while the workers fit (§8.4 Limits). Memory at 10,000 series / 6 workers: peak
parent + workers in use at the same moment 5,646 MB -> 4,678 MB; parent peak 4,320 -> 3,155 MB; every result file
unchanged (§8.5). **100,000 series now run on this 16 GB Mac (§8.6):** blocks of series and per-candidate cubes
instead of long frames, every result file unchanged (sha256: 2,000 and 10,000 series at 1 and 6 workers, 20,000 and
30,000 at 6);
measured at 100,000 series / 6 workers: 1,750.2 s, peak physical footprint 8,636 MB (the global LightGBM's training, in the
parent alone; workers 3,016 MB at most, while LightGBM is not running), swap in use at most 2,926 MB. At 20,000 series the
peak went 10,290 -> 4,622 MB, at 10,000 series 5,963 -> 3,046 MB. LightGBM training is now the limit (10 GB at about
115,000 series by linear extrapolation, not measured).
**Ranges (§9, §10):** the over-wide ranges were caused by the conformal test-point weight on about 12 own scores per series.
The default calibration for rules 2 and 3 is now **scale calibration v3** (§10): pooled per demand class, scaled, signed,
two one-sided split-conformal quantiles for smooth and erratic series (= v2); for intermittent and lumpy series the lower
bound is 0 and the upper bound is v2's. It passed all three pre-registered fresh panels (§10.4); v1 (former default) and v2
stay selectable by `params["scale_calibration"]`, byte-identical; rule 1 keeps v1. What the ranges show: for smooth and
erratic series each tail holds about its nominal share on the fresh panels (80 % range about 10 % above, 10 % below).
What they do not show: for slow movers a range from 0 to the 90 % upper quantile covers about 90 % of values, so central
80 % coverage is NOT expected there (fresh panels 0.892-0.903, Iowa sample 0.913); the share above the upper bound is the
honest measure (fresh 9.7-10.8 %, Iowa sample 8.7 %). On the Iowa census the 80 % ranges still over-cover (0.841).

## 1. What it is

A separate evaluate + issue for many series, run only when a job says `params["engine"] = "scale"`
(`forecast_worker/run.py` `run_evaluate` / `run_issue`). Without that flag the worker runs the default product path exactly as
before (proof in §4). No UI, API route or .NET change in this step; nothing deployed.

Pipeline (`forecast_worker/scale/pipeline.py`):

1. **Load** once into sorted per-series numpy arrays (`scale/panel.py`; same input contract and meaning as `baseline._load`,
   vectorised). A row published after the run's clock is kept but never read (masked and forward-filled, the
   `training_at` rule), instead of being dropped as the default evaluate does.
2. **Backtest**: `B` origins, `s` periods apart, the last one ending where the holdout starts. Every candidate forecasts at
   each origin. Parameters are estimated at origins `0, k, 2k, ...` (`refit = k`) and between them the last fit is rolled
   forward (StatsForecast `forward`: the fitted parameters applied to the longer history, no re-estimation). **No `level`
   is ever passed** (point only, change 1): every range of this path comes from our calibration.
3. **Select and freeze**: the default rule's logic (lowest MASE among candidates that beat the best baseline by >= 5 %,
   like-for-like population) copied under a **new rule id `scale-rule-1`**, written to `selection_frozen.json` with its
   sha256 before anything later is forecast.
4. **Tail**: every later origin whose 1-step target is published (plus the default path's holdout origins), for the selected
   model and the baselines only, rolled forward from the backtest fits: **no new estimation**. Its targets inside the
   holdout are the holdout comparison.
5. **Ranges**: `calibration.prequential_v9`, `record_v9` and `issue_calibration_v9`, **called unchanged**, on the selected
   model's backtest + tail errors (all out of sample). The verdict is the existing prequential record ("passed held-out
   coverage" / "not validated on every horizon") with n per horizon.
6. **Issue**: the selected model re-estimated on all published data at the last period; 50/80/90 % ranges from the
   issue-time radii (`issued_forecast.csv`). The standalone `run_issue` with `engine = "scale"` reads the evaluation's
   hash-checked `scale_issue_calibration.json` and reproduces the same file (tested).

Seams for step 3: a candidate registry (`scale/candidates.py`), and a single place where series are chunked
(`scale/roll.py` `chunks`, one `Roller` per chunk holding that chunk's fitted state). Chunk size and worker count do not
change any result (tested; step 2, §6).

Outputs: `evaluation_report.json`, `selection_frozen.json`, `evaluation_forecasts.csv` (splits `cv`, `tail`),
`uncertainty_report.json`, `prequential_ranges.csv`, `scale_issue_calibration.json`, `issued_forecast.csv` (forecast with
50/80/90 ranges), and `scale_timing.json` (seconds per step and per model, and from step 2 the execution: workers, chunks, memory, thread
caps). Same input gives the same bytes for every file except `scale_timing.json`, for any worker count (tested).

## 2. How it differs from the default / thesis path

| | Default product path (`evaluate.py`, policy v9) | Scale path (`engine = "scale"`) |
|---|---|---|
| Candidates | naive, seasonal naive, ETS, Theta, CES, `combo` (ETS + Theta + CES), tuned LightGBM | naive, seasonal naive, ETS, Theta, `ets_theta` (equal-weight ETS + Theta; **not** the thesis `combo`) |
| AutoCES | yes | no (13-58 series/s even point only, SCALE_RESEARCH §3.1) |
| LightGBM, intermittent models, demand classes | LightGBM yes; others no | from step 3a (scale-rule-2, §7): global LightGBM, CrostonSBA, TSB, ADIDA, IMAPA, moving average, Syntetos-Boylan classes |
| AutoETS search | full (`ZZZ`) | additive error, trend searched (`AZN`; monthly seasonal `AZA`), option `scale_ets_search` |
| Statistical intervals requested | `level=[80]` on every fit | never |
| Selection origins | 12, every one a full refit | `B` (weekly 8), estimated every `k` (weekly 8 = once), rolled forward between |
| Calibration origins | 36 + every later origin, each a full refit of the selected model | the same `B` backtest forecasts + the tail, rolled forward, no extra estimation |
| Holdout | holdout origins, full refit | the same origins, rolled forward from the backtest fit |
| Range scorer | `calibration.py` v9 | the same functions, unchanged |
| Rule id | frozen rule v2 | `scale-rule-1` (same logic, different backtest: never comparable with v2) |
| Scale for MASE | per series, lag-1 naive MAE to the end of selection | per series, lag-1 naive MAE on published data before the holdout |
| Late-published rows | dropped at load | kept, masked until published |
| Slow movers | MASE only | MASE only; share of zeros per series recorded (`series_profile`) for step 3 |

Defaults (`scale/pipeline.py` `DEFAULTS`):

| Calendar | origins B | refit k | spacing | ETS search | context cap | measured? |
|---|---:|---:|---:|---|---|---|
| weekly | 8 | 8 | 1 | restricted | none | yes, §3.2 |
| daily | 8 | 4 | 5 | restricted | none | **no** |
| monthly | 6 | 3 | 1 | restricted | none | **no** |

Consequence for ranges, stated plainly: the v9 per-series construction needs `minimum_series_scores` = 10 errors of a
series and horizon before it gives that series a range. With 8 backtest + about 11 tail origins (weekly), only the last
origins of a run get scored, so n per horizon is far smaller than on the default path, and the verdict will often be "not
validated on every horizon". That is the honest outcome of a smaller origin budget, not a defect to hide.

## 3. Measured on this Mac

Source files: `docs/forecast/scale-bench/results.json` / `results.md` (main runs), `sweep.json` (settings sweep),
`default_path_unchanged.json` (§4). Hardware: Apple M4, 10 cores, 16 GB, macOS; **one process, one core** per run; each run
a fresh subprocess, peak memory = its `ru_maxrss`. Data: seeded synthetic weekly panels (`tools/scale_bench.py synth`):
156-260 weeks, 80 % smooth (level, trend, yearly season, Poisson noise), 20 % intermittent (Poisson rate 0.05-0.8). Main
runs used the committed weekly defaults (8 origins, refit 8, restricted ETS, no context cap). `results.md` says "worker
code uncommitted" because `tools/scale_bench.py` itself was not yet committed when it ran; the worker code was at
`d13735f`.

### 3.1 Time, single core

| path | series | wall s | series/s | peak MB | load | backtest | tail | calibration | selection | issue | write |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scale | 100 | 4.08 | 24.5 | 222.8 | 0.1 | 2.0 | 0.2 | 0.4 | 0.0 | 1.3 | 0.1 |
| scale | 1,000 | 34.26 | 29.2 | 433.0 | 0.8 | 13.6 | 1.9 | 2.9 | 0.1 | 13.8 | 1.1 |
| scale | 10,000 | 353.51 | 28.3 | 2,190.1 | 7.8 | 134.0 | 20.5 | 38.4 | 1.4 | 139.6 | 11.0 |
| default | 100 | 355.27 | 0.3 | 229.8 | | | | | | | |
| default | 1,000 | stopped at the 1,200 s limit, did not finish | | | | | | | | | |

Backtest seconds per model at 10,000 series: Theta 108.1, ETS 23.9, seasonal naive 0.8, naive 0.7. The issue step (139.6 s)
is almost all the re-estimation of ETS + Theta on full history.

**Speed-up on the same panel: 100 series, default 355.27 s vs scale 4.08 s = 87.1x.** At 1,000 series the default path was
stopped after 1,200 s without finishing; the scale path took 34.26 s. 10,000 weekly series, evaluate +
issue with ranges: 353.51 s on one core.

### 3.2 Accuracy next to time (holdout, same points for selected model and seasonal naive)

| path | series | selected | MASE | MASE snaive | ratio | RMSSE | RMSSE snaive | ratio | bias (rel) | 80 % record (n) | holdout 80 % coverage (n) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| scale | 100 | ets_theta | 0.7599 | 1.0631 | 0.7148 | 0.6942 | 1.0056 | 0.6903 | 0.0053 | 86.15 % (2,000) | 0.87 (500) |
| scale | 1,000 | ets_theta | 0.8246 | 1.0519 | 0.7839 | 0.7431 | 1.0100 | 0.7357 | 0.0059 | 85.975 % (20,000) | 0.856 (5,000) |
| scale | 10,000 | ets_theta | 0.8308 | 1.0505 | 0.7909 | 0.7505 | 1.0027 | 0.7485 | 0.0003 | 86.24 % (200,000) | 0.8619 (50,000) |
| default | 100 | combo | 0.7325 | 1.0631 | 0.6890 | 0.6753 | 1.0056 | 0.6715 | 0.0089 | 84.42 % (13,100) | 0.8425 (800) |

80 % record per horizon, 10,000 series (scale): h1 86.393 % n = 80,000; h2 86.217 % n = 60,000; h3 86.072 % n = 40,000;
h4 86.03 % n = 20,000; every horizon "coverage outside policy" (over-covers). Default, 100 series: h1-h4 84.2-84.8 %,
n 2,900-3,600 per horizon, also "coverage outside policy". **Neither path's ranges are validated on this data.**

**The speed is not free.** On the same 100 series the default path's selected `combo` (ETS + Theta + CES, with tuned
LightGBM among the candidates) has holdout MASE 0.7325 vs the scale path's `ets_theta` 0.7599, 3.6 % lower; RMSSE 0.6753
vs 0.6942, 2.7 % lower. Both beat seasonal naive by a wide margin (ratios 0.689 vs 0.715). The scale ranges over-cover a
little more (86.2 % vs 84.4 %). That gap is the cost of dropping CES and LightGBM in step 1; step 3 adds a global LightGBM
back, and the gap must be re-measured then, on real data.

### 3.3 Settings sweep (how the defaults were chosen), 1,000 series, single core

From `sweep.json`, each variant changes one setting from a reference run (restricted ETS, context cap 156, refit 4):

| variant | wall s | backtest s | backtest fits | backtest MASE ets_theta | holdout MASE ratio vs snaive |
|---|---:|---:|---:|---:|---:|
| reference: restricted ETS, cap 156, refit 4 | 39.2 | 21.662 | 8,000 | 0.8379 | 0.7965 |
| ETS full search | 46.37 | 26.507 | 8,000 | 0.8382 | 0.7974 |
| no context cap | 49.66 | 28.639 | 8,000 | 0.8225 | 0.7840 |
| refit 8 (one fit per backtest) | 26.63 | 10.927 | 4,000 | 0.8376 | 0.7967 |
| refit 1 (every origin) | 89.13 | 73.251 | 32,000 | 0.8386 | 0.7990 |

Decisions: restricted ETS (faster, same accuracy); **no context cap** (the cap was faster but worse: 0.7965 vs 0.7840
holdout ratio, about 1.6 % — speed is not bought with accuracy silently); refit 8 (one estimation per backtest: 32 % less
time than refit 4 at equal accuracy; refit every origin was no better). The combination finally used (refit 8 + no cap)
was not itself a sweep row; it is what the main runs in §3.1 used. Synthetic series have stable parameters, which favours
rare refits; refit must be re-checked on real data.

## 4. The default path is unchanged (proof)

`docs/forecast/scale-bench/default_path_unchanged.json`: the product evaluate on the recorded German example (24 monthly
series, `sales_monthly.csv`, params `frequency = monthly`, answers as recorded) was run before the scale path existed
(commit `718c4fe`, `evaluate.evaluate` called directly) and after (through `run.run_evaluate`, no engine flag). Six of
eight output files are byte-identical (`evaluation_forecasts.csv`, `forecast_test_report.html`, `prequential_ranges.csv`,
`selection_frozen.json`, `uncertainty_frozen.json`, `uncertainty_report.json`); `evaluation_report.json` and
`lgbm_settings.json` embed the LightGBM tuning wall-clock seconds and are identical once the `seconds` fields are removed.
Three of the files also equal the sha256 recorded in the 2026-11-13 v9 run's manifest; they are pinned in
`forecast_worker/tests/test_scale_default_unchanged.py` (opt-in, `FORECAST_SLOW_GERMAN=1`, about 5 minutes) next to a fast test
that the default rule, LightGBM settings and range policy constants are untouched.

## 5. Not done in this step

- **Parallel execution** (step 2): everything in §3 is one process, one core. Done in step 2, §6.
- **Intermittent-demand models, demand classes, a slow-mover metric, global LightGBM** (step 3). Selection still uses MASE,
  which favours zero-biased forecasts on intermittent series (SCALE_RESEARCH §3.5).
- **Server timing**: measured on the Mac only; the 6-core VPS was not used (it also hosts live products).
- **Real data at scale**: synthetic panels only; Iowa Liquor Sales comes in step 3 after the plan is committed.
- **Daily and monthly defaults are not measured**; only weekly was swept.
- **What step 2 should target** (from §3.1 at 10,000 series): Theta fits (108 s of the 134 s backtest) and the issue
  re-estimation (140 s) are about 70 % of the run and are independent per series, so a persistent pool over series chunks
  should divide them by the implementer count; the v9 range scorer (38 s, pandas loops per origin and series) and writing (11 s)
  are serial and will dominate after that; peak memory 2.2 GB in one process (fitted models kept per series) needs a
  per-worker budget on a 12 GB box.
- No UI, API route or .NET wiring; `engine = "scale"` is reachable only through a worker job's params.

## 6. Step 2: parallel fits, same numbers

Spec: SCALE_RESEARCH §5.1 changes 3 and 8. Code: `scale/pool.py` (pool), `scale/fastcal.py` (batched range scorer),
`scale/pipeline.py`. Tests: `forecast_worker/tests/test_scale_parallel.py`. Measured files:
`docs/forecast/scale-bench/results.json` / `results.md` (step-1 rows copied in, labelled `step 1`) and `reuse.json`.

### 6.1 What changed

- **One persistent pool per run** (`SeriesPool`, started once in `evaluate`, closed at the end; the standalone scale
  `issue` starts its own). `params["workers"]` (1..6, default **1**). Chunk `c` is owned by worker `c % W` for the whole
  run, so its fitted models stay in that worker through backtest, tail and issue; only point-forecast arrays come back.
  Results are merged by chunk index, never by completion order. `workers = 1` runs the same Rollers in-process (step 1).
- **Chunk size**: `scale_chunk_size` if given; else 1,000 with one worker (step 1) and `ceil(n / (W x 4))` with W workers
  (`scale_chunks_per_worker`, default 4), because ownership is static: with 10 chunks of 1,000 on 6 workers two workers
  would carry double load. 4 per worker is a reasoned default, **not a measured sweep**.
- **Start method**: the platform default (`spawn` on macOS, `fork` on Linux), or `scale_start_method`. Tested with spawn
  here; the fork test runs only on Linux and was skipped on this Mac.
- **No nested parallelism**: `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
  `NUMEXPR_NUM_THREADS`, `NUMBA_NUM_THREADS` = 1 in each worker's environment (set before the process starts, so it holds
  for spawn and fork), then `threadpoolctl.threadpool_limits(1)` and `numba.set_num_threads(1)` inside the worker. Each
  worker reports its env and thread pools into `scale_timing.json`; the test asserts every pool runs 1 thread.
- **Range scorer** (38.4 s at 10,000 series in step 1): `fastcal.prequential_v9` / `issue_calibration_v9` are batched
  copies; every series of one (horizon, origin) goes through the same numpy operations as row of a matrix (series grouped
  by score count: stable mergesort per row, row sum, sequential cumsum). `calibration.py` is unchanged and the default path
  still calls it. Equal bit for bit: random panels in the tests, and the benchmark panels below (equal to step 1, which ran
  the original). **10,000 series: 38.4 s -> 1.5 s.**
- **Execution out of the result files**: step 1 wrote `single_core` and `settings.chunk_size` into
  `evaluation_report.json`; both are gone, execution is in `scale_timing.json`. Every result file is otherwise as step 1.
- **Dates in the CSVs** written vectorised (same text). The write step is still 9.5 s at 10,000 series: pandas `to_csv`
  float formatting, not changed (see 6.5).

### 6.2 Measured, Apple M4 (4 performance + 6 efficiency cores, 16 GB), synthetic weekly panels

From `results.md` (commit `70130fa`). Wall seconds of the whole evaluate + issue; speed-up vs workers = 1 of step 2;
efficiency = speed-up / workers; memory = ru_maxrss of the parent and the sum over workers.

| series | workers | wall s | speed-up | efficiency | parent MB | workers MB (sum) | backtest | tail | calibration | issue | write |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 4.06 | 1.0 | 1.0 | 235.2 | — | 2.2 | 0.2 | 0.1 | 1.3 | 0.1 |
| 100 | 2 | 3.3 | 1.23 | 0.61 | 119.8 | 395.0 | 1.4 | 0.1 | 0.1 | 0.8 | 0.1 |
| 100 | 4 | 2.96 | 1.37 | 0.34 | 108.9 | 767.1 | 1.2 | 0.1 | 0.1 | 0.5 | 0.1 |
| 100 | 6 | 2.81 | 1.44 | 0.24 | 107.8 | 1,143.2 | 1.4 | 0.1 | 0.1 | 0.4 | 0.1 |
| 1,000 | 1 | 31.87 | 1.0 | 1.0 | 382.3 | — | 13.8 | 1.9 | 0.3 | 13.9 | 0.9 |
| 1,000 | 2 | 19.31 | 1.65 | 0.82 | 380.5 | 465.6 | 7.9 | 1.1 | 0.2 | 7.6 | 0.9 |
| 1,000 | 4 | 14.01 | 2.27 | 0.57 | 387.1 | 841.9 | 5.3 | 0.7 | 0.2 | 4.6 | 1.0 |
| 1,000 | 6 | 13.04 | 2.44 | 0.41 | 390.3 | 1,190.3 | 4.7 | 0.6 | 0.2 | 3.9 | 1.0 |
| 10,000 | 1 | 316.09 | 1.0 | 1.0 | 2,167.5 | — | 133.6 | 20.5 | 1.5 | 140.5 | 9.6 |
| 10,000 | 2 | 186.77 | 1.69 | 0.84 | 2,142.5 | 821.8 | 73.9 | 12.3 | 1.4 | 78.9 | 9.5 |
| 10,000 | 4 | 166.59 | 1.90 | 0.47 | 2,333.3 | 962.0 | 68.2 | 10.6 | 1.4 | 64.6 | 9.8 |
| 10,000 | 6 | 132.3 | 2.39 | 0.40 | 2,269.4 | 1,297.9 | 49.0 | 8.4 | 1.4 | 52.5 | 9.5 |

Step 1 at 10,000 series was 353.51 s; step 2 with one worker is 316.09 s (the batched scorer) and with 6 workers
**132.3 s, 2.67x step 1**. Load (8 s), selection (1.4 s) and write (9.5 s) are serial in the parent.

**Outputs identical** (sha256 of every result file except `scale_timing.json`, `results.md` "Outputs identical"): at 100,
1,000 and 10,000 series the hashes of workers 1, 2, 4 and 6 are equal to each other **and to step 1's run of the same
panel at commit `dee3840`** (step-1 `evaluation_report.json` compared with its two execution keys removed). So the
accuracy columns are identical by construction; `results.md` shows them per run (10,000 series: MASE 0.8308, ratio vs
seasonal naive 0.7909, 80 % record 86.24 %, as step 1).

**Why efficiency falls (not fully explained).** The per-model fit seconds summed over workers grow with the worker count:
Theta 107.2 s of CPU at 1 worker, 116.3 at 2, 211.8 at 4, 232.0 at 6 (10,000 series). Each fit got slower, so the time is
not lost in the pool (pool start 0.5-1.4 s; the merge is in the backtest column). Two causes fit this and neither is
excluded: this M4 has only 4 performance cores (workers 5-6, and any worker the OS places there, run on efficiency
cores), and memory pressure (swap 18.3 of 19.5 GB in use right after the runs; other work shares this Mac).
**The 6-core server was not used** (nothing runs on servers in this step), so its scaling is unknown; it must be
measured there before any target is claimed.

**Memory.** The step-1 premise that the 2.2 GB were fitted models is **wrong**: with the models moved into workers the
parent still peaks at 2.1-2.3 GB at 10,000 series (it holds the pandas frames: panel frame, backtest and tail forecasts,
merges, CSV writing), while the workers hold 0.2-0.4 GB each (sum 0.8-1.3 GB). Total memory goes up with workers.

### 6.3 Issue: re-estimate (default) or reuse the backtest fit

Not provably the same fit: the backtest estimates once at the first backtest origin (weekly refit 8) on data to that
origin's cutoff; the issue model sees every published period after it (the 8 backtest origins, the tail, the holdout), so
maximum likelihood on longer data gives other parameters. Reuse = roll the backtest fit forward (`scale_issue_refit =
False`, already a step-1 option, now running in the pool). Measured in `reuse.json` (1,000 series, 6 workers, panel cut 5
weeks before its end, issued forecasts scored on the cut weeks):

| issue | issue s | fits | MASE | RMSSE | bias (rel) | 80 % coverage | points |
|---|---:|---:|---:|---:|---:|---|---:|
| re-estimate (default) | 3.388 | 2,000 | 0.8257 | 0.7209 | 0.0029 | 0.8438 | 4,000 |
| reuse backtest fit | 0.094 | 0 | 0.8300 | 0.7233 | 0.0019 | 0.843 | 4,000 |

Reuse changed **every** issued number (100 % of 4,000 points; mean |difference| 0.93 % of the mean actual) and was 0.5 %
worse on MASE on this one cut. **So it is not a pure speed change: the re-estimate stays the default**; reuse is an
explicit option recorded in the contract's settings (`issue_refit`). One cut of one synthetic panel: indicative only.

### 6.4 Default workers = 1, and why

Results do not depend on workers, so the choice is only about resources: the staging server has 6 cores and also hosts
live products, so a job must not take cores it was not given; and below about 1,000 series the gain is small (100 series:
1.23-1.44x for 2-6 workers). A job asks for `workers` explicitly; the cap is 6.

### 6.5 What limits it now

- **10,000 series, 6 workers, 132 s**: the statistical fits are still 110 s (backtest 49.0 + tail 8.4 + issue 52.5) at
  0.40 efficiency on this Mac; serial parent work is about 20 s (load 8.0, write 9.5, selection 1.3, calibration 1.4).
  Next: measure on the 6-core server; vectorise `to_csv` (9.5 s) with a byte-equality proof; cut parent memory (frames).
- **100,000 series: not run.** The 50,000-series run was **not started**: the parent's memory grew from 382 MB at 1,000
  to 2,168 MB at 10,000 series, swap was already 18.3 of 19.5 GB used, and a run of 5x the 10,000 panel risked other work
  on this Mac. What limits 100,000 is therefore the parent's pandas memory first, then fit time; neither is measured here.

### 6.6 Not done in step 2

- 50,000 / 100,000-series runs (memory, above). Server timing (no server use). A chunk-size sweep (default reasoned).
- `to_csv` vectorisation (write 9.5 s unchanged) and parent memory reduction.
- Fork start method tested only by a Linux-only test (skipped on this Mac).
- LightGBM, intermittent models, demand classes, a new selection metric, real data: step 3, seams untouched.

## 7. Step 3a: demand classes, slow movers, one model across products, scale-rule-2

Spec: SCALE_RESEARCH §3.3, §3.5, §3.6, §5.1 changes 4, 5 and 7. Code: `scale/classify.py`, `scale/candidates.py`
(intermittent models, moving average), `scale/globalml.py` (global LightGBM), `scale/rule2.py` (flow + rule). Rule 1
stays runnable: `params["scale_rule"] = "scale-rule-1"` runs `pipeline._evaluate` unchanged (the step 1-2 pinned hashes
still pass). Step 3a made `scale-rule-2` the default; **step 3b reverted that: rule 2 was measured worse than rule 1 on
every benchmark (7.5), so `scale-rule-1` is the default again** (`pipeline.DEFAULT_RULE`) and rule 2 runs only with
`params["scale_rule"] = "scale-rule-2"`. Rule 2: **measured worse, not default**; its frozen text and results stay below.

### 7.1 The rule, frozen before the benchmark holdouts

This text (and `rule2.RULE2`, which carries it into every `selection_frozen.json`) was committed **before** any
benchmark panel of this step (synthetic mix 1,000 / 10,000, M5 development weeks, the 100-series comparison) was run.
Disclosure: while building, one 200-series smoke panel (`synth(200, intermittent=0.5)`, not a benchmark panel) was run
and its holdout looked at to check the code ran end to end; nothing in the rule was changed after it.

**scale-rule-2** (`id scale-rule-2`, `version scale-2`; measured worse, not default since 3b):

1. **Segments.** Every series gets a Syntetos-Boylan (2005) class from the history a model sees at the **first** backtest
   origin (values published by that origin's issue cutoff, the `training_at` rule): ADI = periods / non-zero periods,
   CV2 = (std / mean)^2 of the non-zero sizes (population std). ADI < 1.32 and CV2 < 0.49 smooth; ADI < 1.32, CV2 >= 0.49
   erratic; ADI >= 1.32, CV2 < 0.49 intermittent; both >= lumpy; no non-zero period: `no_demand`. The class is fixed for
   the run. One choice per segment (class); no value band (no value column in these data).
2. **Candidates.** naive, seasonal naive, ETS, Theta, ETS + Theta, global LightGBM for every class; CrostonSBA, TSB
   (alpha_d = alpha_p = 0.2), ADIDA, IMAPA and the moving average only for the slow classes (intermittent, lumpy,
   no_demand; `scale_intermittent_classes` widens this).
3. **Baseline per segment.** smooth, erratic: seasonal naive. intermittent, lumpy, no_demand: moving average of the last
   13 weeks (daily 28, monthly 12). Why a moving average and not TSB/SBA: the intermittent-demand literature uses simple
   moving averages and naive as the benchmarks that Croston-type methods must beat (Syntetos & Boylan 2005 compare SBA
   against SMA; the M5 benchmark set includes a moving average next to Croston, SBA, TSB, ADIDA, iMAPA), and a baseline
   that is itself one of the tested methods would make "beats the baseline" meaningless for that method. Fallback: if the
   baseline has no valid RMSSE in the segment, naive; if neither, the baseline is kept without comparison.
4. **Metric.** RMSSE (M5): per series sqrt(mean squared error / mean squared lag-1 difference of the series' published
   history before the holdout), averaged over series with a non-zero scale, on the segment's like-for-like backtest
   population (points where every candidate of the segment forecast). RMSSE is minimised by the mean, not the median,
   so the all-zero forecast that minimises MAE / MASE on a slow mover (Kolassa 2016) does not win. RMSSE is used for
   **every** segment (one point metric, comparable across segments).
5. **Choice.** The lowest RMSSE among the segment's non-baseline candidates whose RMSSE is at least 5 % below the
   baseline's; otherwise the baseline stays (scale-rule-1's margin logic, per segment).
6. **Reported, not selected on:** MASE (all segments, for continuity with rule 1), bias = mean error / mean actual,
   holdout 80 % and 90 % coverage per class and the 80 % interval score (Winkler, alpha 0.2) scaled by the series' mean
   |lag-1 difference|. Ranges do not exist on the 8-origin backtest at selection time (the v9 scorer needs 10 errors of
   a series and horizon), so no range score can enter the selection; that is a limit, stated.
7. **Ranges** for every candidate: calibration v9 recency conformal (batched `fastcal`, unchanged arithmetic) on its own
   backtest + tail errors; lower bounds clipped at 0 for series whose history is non-negative (this cannot change the
   coverage of non-negative actuals). The record (`record_v9`) and the issued radii use each series' selected model.
8. **Holdout**: the tail forecasts after the frozen choice, evaluated once. The rule-1 choice is computed in the same run
   by rule 1's own function on rule 1's candidates (`rule1_shadow`), so rule 1 and rule 2 are compared on the same points.

### 7.2 Order of work (for the record)

1. `8ff397d`: rule text (7.1) + rule code committed. 2. Then, and only then, the benchmark panels were run: M5 weekly
(1 worker, looked at), then M5 (1 and 6 workers), gap100, mix 1,000, mix 10,000 — every number below. 3. After the
first M5 run and before the recorded M5 rerun, one **reporting-only** change: `ets_theta` and `lgbm_global` added to the
all-series holdout table (`0871acd`). The rule, the candidates and the selection code were not changed after
`8ff397d`. The m5 and gap100 sections of `results_3a.md` say "worker code uncommitted" because `tools/scale_bench.py` and
that reporting line were committed in `0871acd` right after those runs.

### 7.3 Measured (Apple M4, 16 GB, swap 16.6-18.5 of 17.4-19.5 GB in use during the runs)

Source: `docs/forecast/scale-bench/results_3a.json` / `results_3a.md`. Outputs **identical across worker counts** in every
pair (sha256 of every result file except `scale_timing.json`): mix 1,000 and 10,000, M5 1,000, gap100 — 1 vs 6 workers,
which also means **LightGBM with 1 vs 6 threads** (see 7.4).

**Time, synthetic mix (25 % each generated smooth / erratic / intermittent / lumpy; `synth_mix`), all candidates:**

| series | workers | wall s | backtest | tail | calibration | issue | write | parent MB | workers MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 1 | 29.71 | 17.0 | 3.0 | 1.5 | 5.3 | 1.6 | 782.6 | — |
| 1,000 | 6 | 18.21 | 7.5 | 1.2 | 1.7 | 3.2 | 1.8 | 790.7 | 1,160.8 |
| 10,000 | 1 | 276.54 | 157.6 | 32.4 | 8.7 | 46.8 | 17.5 | 2,430.5 | — |
| 10,000 | 6 | 115.67 | 47.4 | 11.3 | 8.3 | 14.5 | 19.1 | 2,672.2 | 1,660.8 |

10,000 series, 1 worker, backtest seconds per candidate: Theta 105.1, ETS 28.4, lgbm_global 15.5, IMAPA 2.1, ADIDA 1.7,
CrostonSBA 1.0, seasonal naive 0.8, naive 0.7, TSB 0.7, moving average 0.4. (Not comparable with step 2's 316 s: a
different panel, half of it slow series where ETS/Theta fits are cheap.) ADIDA costs 6-7 s summed at 6 workers vs 1-2 s
at 1: consistent with a numba compile in every worker process, not checked further.

**Classes.** Synthetic mix 10,000: smooth 24.9 %, erratic 25.0 %, intermittent 25.2 %, lumpy 24.9 % (generated vs measured
agree for 9,982 of 10,000; 12 generated-smooth series with tiny levels measured intermittent). **M5 development weeks,
1,000 bottom series: smooth 49.4 %, erratic 7.7 %, intermittent 32.8 %, lumpy 10.1 %.** LightGBM objective: Tweedie on
both (non-negative integer counts with zeros).

**M5 (Walmart), development weeks only — exploratory development result on data whose development period the thesis
already used.** 1,000 bottom series (thesis laptop subset, seed 20261112), Monday weeks 2011-01-31 .. 2016-05-16, nothing
after 2016-05-22 read (only `sales_train_evaluation.csv`, d_1..d_1941; asserted). 28.11 s on 1 worker, 15.54 s on 6. Holdout
= the scale path's own last 8 weeks of the development period (not the reserved M5 block). Like for like within each class:

| class (series in holdout) | model | RMSSE | bias | 80 % cov | 90 % cov | n |
|---|---|---:|---:|---:|---:|---:|
| smooth (439) | seasonal naive | 1.0724 | -0.126 | 0.8809 | 0.9359 | 3,464 |
| | rule 1 (ets_theta) | 0.7645 | 0.0206 | 0.8475 | 0.9096 | 3,464 |
| | lgbm_global | 0.7511 | 0.011 | 0.8625 | 0.9157 | 3,464 |
| | **rule 2 (ets)** | 0.7675 | 0.0149 | 0.8471 | 0.9069 | 3,464 |
| erratic (69) | seasonal naive | 0.9436 | -0.0906 | 0.898 | 0.926 | 548 |
| | rule 1 (ets_theta) | 0.5713 | 0.0539 | 0.8835 | 0.9223 | 548 |
| | lgbm_global | 0.6064 | 0.0867 | 0.8568 | 0.9126 | 548 |
| | **rule 2 (ets)** | 0.5752 | 0.0378 | 0.8786 | 0.9175 | 548 |
| intermittent (293) | seasonal naive | 1.4 | -0.5694 | 0.8728 | 0.9276 | 2,320 |
| | rule 1 (ets_theta) | 0.9041 | -0.0399 | 0.8494 | 0.9084 | 2,320 |
| | CrostonSBA / TSB / ADIDA / IMAPA | 0.9882 / 0.8997 / 0.9021 / 0.8921 | -0.3049 / -0.0694 / -0.0689 / -0.0524 | 0.8637 / 0.8482 / 0.8528 / 0.854 | | 2,320 |
| | lgbm_global | 0.8934 | -0.1791 | 0.8545 | 0.9101 | 2,320 |
| | **rule 2 (moving average 13)** | 0.9341 | -0.0937 | 0.8608 | 0.9066 | 2,320 |
| lumpy (97) | seasonal naive | 1.0841 | -0.4646 | 0.854 | 0.9197 | 776 |
| | rule 1 (ets_theta) | 0.7336 | -0.0607 | 0.8505 | 0.9124 | 776 |
| | CrostonSBA / TSB / ADIDA / IMAPA | 0.786 / 0.7212 / 0.7311 / 0.7247 | -0.3185 / -0.1047 / -0.1359 / -0.1067 | 0.854 / 0.866 / 0.8574 / 0.8522 | | 776 |
| | lgbm_global | 0.7345 | -0.1639 | 0.854 | 0.9021 | 776 |
| | **rule 2 (moving average 13)** | 0.7375 | -0.1423 | 0.8746 | 0.9227 | 776 |
| all (898) | rule 1 / **rule 2** / lgbm_global / seasonal naive | 0.7919 / **0.8038** / 0.7846 / 1.1707 | -0.0013 / -0.028 / -0.0541 / -0.2825 | 0.8512 / 0.857 / 0.8585 / 0.8766 | 0.9105 / 0.9093 / 0.9121 / 0.9306 | 7,108 |

MASE, the scaled interval score and the 90 % columns for every candidate are in `results_3a.md`. Range record (v9,
selected rows): "not validated on every horizon" (coverage above the policy band, as in step 2).

**Synthetic mix 10,000, all series (80,000 points):** rule 1 RMSSE 0.6729, rule 2 0.6785, lgbm_global 0.6792, seasonal
naive 0.9357. Per class rule 1 vs rule 2: smooth 0.7698 vs 0.7698 (same choice), erratic rule 2 picked ETS, intermittent
0.6731 vs 0.6859, lumpy 0.5713 vs 0.586 (`results_3a.md`).

**The 3.6 % gap to the default path did not close.** Same 100-series panel as step 1 (`gap100`), accuracy() definition,
800 holdout points: default path `combo` MASE 0.7325 / RMSSE 0.6753; scale rule 1 `ets_theta` 0.7599 / 0.6942; **scale
rule 2 0.7799 / 0.7101** (smooth segment chose lgbm_global, intermittent kept the moving average). lgbm_global alone on
all 100 series: MASE 0.7782 / RMSSE 0.7049. So global LightGBM does not recover what dropping CES and the tuned per-run
LightGBM cost on this panel; rule 2 is 6.5 % worse than the default path on MASE (2.6 % worse than rule 1).

### 7.4 LightGBM reproducibility: decision

`deterministic = True`, `force_row_wise = True`, `random_state = 0` pinned; threads = `params["workers"]`. Measured: a
standalone Tweedie fit on 300,000 random rows gave bitwise-equal predictions at 1, 2 and 6 threads, with and without
the deterministic flags; the full pipeline outputs are byte-identical at 1 vs 6 workers (= threads) on all four benchmark
panels, and a test fits the global model at 1 vs 4 threads and asserts bitwise equality. So the "identical for any worker
count" property is **kept, including LightGBM**, on these data and this LightGBM build (4.7.0, macOS arm64). It is a
measured property, not a guarantee from LightGBM; the tests will catch a change on another build or machine.
**Superseded (step 3b follow-up, §8.4 Limits):** at 4,000+ series the thread count does change the last bits, so the scale
path now always trains the global model with one thread.

### 7.5 What did worse than expected

- **Rule 2 is worse than rule 1 on every benchmark** (M5 all-series RMSSE 0.8038 vs 0.7919; synthetic 10,000 0.6785 vs
  0.6729; gap100 MASE 0.7799 vs 0.7599). The cause is visible in the tables: on the slow segments the moving-average
  baseline was not beaten by 5 % on the 8-origin backtest, so it was kept, but on the holdout several candidates (ETS +
  Theta, TSB, IMAPA, LightGBM) beat it by 1-5 %. The 5 % margin, sized for MASE on smooth series, is too wide for a
  segment whose candidates all sit within a few percent of a strong rate baseline. Changing that needs a new rule
  version (and a fresh panel to test it); scale-rule-2 stays as frozen.
- CrostonSBA is strongly biased low on M5 (bias -0.30 / -0.32 on intermittent / lumpy) and is the worst slow-series model.
- The default 13-week moving average is a stronger slow-series baseline than expected on both data sets.
- The Kolassa effect is real on the data, but small here: on M5 intermittent, MASE ranks ADIDA/IMAPA/TSB about as RMSSE
  does; the zero-forecast failure is shown by the constructed test, not observed as a rule-1 choice on these panels.

### 7.6 Limits and not done

- Selection is on point RMSSE only; ranges exist only from the tail on (v9 needs 10 errors per series and horizon), so the
  interval score is reported on the holdout, not used to select.
- No value band (no price/value column in the panels; M5 prices not loaded). Daily M5 not run (it needs a daily loader and
  the daily defaults are unmeasured). Iowa, cold start, stock-out correction, MinT, UI/API, server timing: not in this step.
- Memory: the parent peaked at 2.4-2.7 GB at 10,000 series (all candidates kept in the tail for ranges); swap on this Mac
  was nearly full, so no larger run was started.
- M5 numbers are exploratory: the development period was already used in thesis work, one subset, one holdout.

## 8. Step 3b: combine instead of select (scale-rule-3)

Code: `scale/rule3.py` (rule text `RULE3`, guard, combination clipping), `scale/rule2.py` (the class flow, now taking an
optional rule spec; scale-rule-2 runs unchanged without it), `scale/candidates.py` (combinations, AutoCES),
`scale/roll.py` (`NO_FORWARD`). Bench: `tools/scale_bench.py diag3b`, `guard3a`, `fresh3b`. Results:
`docs/forecast/scale-bench/results_3b.json` / `results_3b.md`. Tests: `forecast_worker/tests/test_scale_step3b.py`.

First change of the step (commit `2ce8533`, on its own): **`scale-rule-1` is the scale path's default again**
(`pipeline.DEFAULT_RULE`); scale-rule-2 is runnable only by `params["scale_rule"]`, marked "measured worse, not default".

### 8.1 Diagnosis of the 3.6 % gap (ALREADY-SEEN data: diagnosis only, not evidence for the rule)

Panel: step 1's synthetic 100 series (seed 20261214), used in steps 1, 2 and 3a. 800 holdout points (100 series x 2
holdout origins x 4 weeks), the same points for every model, accuracy() definition. `results_3b.json` `diagnosis`.

| model | default path fits: MASE | RMSSE | scale path fits: MASE | RMSSE |
|---|---:|---:|---:|---:|
| seasonal naive | 1.0631 | 1.0056 | 1.0631 | 1.0056 |
| naive | 0.9814 | 0.9248 | 0.9814 | 0.9248 |
| ETS (default `ZZZ` / scale `AZN`) | 0.7974 | 0.7237 | 0.7950 | 0.7218 |
| Theta | 0.7733 | 0.7115 | 0.7721 | 0.7116 |
| CES (point) | 0.7960 | 0.7378 | 0.7960 | 0.7378 |
| LightGBM (default: tuned per run `lgbm_lags`; scale: `lgbm_global`) | 0.8728 | 0.7753 | 0.7782 | 0.7049 |
| ETS + Theta | 0.7623 | 0.6965 | 0.7599 | 0.6942 |
| **ETS + Theta + CES** (default: `combo`, its selected model) | **0.7325** | **0.6753** | **0.7310** | **0.6742** |
| ETS + Theta + LightGBM (`r3_fast`) | | | 0.7486 | 0.6821 |
| ETS + Theta + CES + LightGBM (`r3_fast_ces`) | | | 0.7309 | 0.6697 |

Default-path column: `evaluate._forecast_at` called unchanged at the default run's two holdout origins with its
recorded LightGBM setting; it reproduces the recorded `combo` holdout exactly (800 points, max |difference| 0.0).

Reading, with what was excluded:
- **CES is the gap.** The single models are not: the scale path's rolled-forward ETS and Theta are as accurate as the
  default path's full re-estimation (0.7950 vs 0.7974, 0.7721 vs 0.7733). Adding CES to ETS + Theta takes MASE from
  0.7599 to 0.7310, i.e. to the default path's 0.7325. CES alone is no better than ETS (0.7960): its value is as a third,
  differently-wrong member of the mean.
- Global LightGBM in the combination closes about half the gap without CES (0.7486: 2.2 % above the default path).
- Selection is the other half of the story: rule 2 picked single models (0.7799); every equal-weight combination above
  beats every single model on this panel.
- **AutoCES `forward` is not usable** (StatsForecast 2.1.1, `results_3b.json` `ces_forward_check`, 6 seeded series):
  fitted on 120 weeks and rolled forward 8 weeks, 2 of the 3 level-20 series got first-step forecasts of 8,761.67 and
  1,060.43 (`fit + predict` on the same 128 weeks: 21.01 and 22.53); the other 4 stayed close to the refit. So on the
  scale path CES is re-estimated at every origin (`roll.NO_FORWARD`), which is why its scale and default columns are
  equal. Cost: 6.26 s backtest for 100 series (8 origins), against 0.23 s for ETS.
- Limits: one synthetic panel, 800 points, already seen; it says where to look, it does not prove a rule.

### 8.2 scale-rule-3, frozen before any fresh panel

This text and `rule3.RULE3` (carried into every `selection_frozen.json`) are committed **before** any panel of 8.3 is
generated or run.

**scale-rule-3** (`id scale-rule-3`, `version scale-3`):

1. **Segments** as scale-rule-2 (Syntetos-Boylan class per series from the history at the first backtest origin).
2. **One fixed combination per class, no winner-picking:**
   - smooth, erratic: `r3_fast` = mean(ETS, Theta, global LightGBM);
   - intermittent, lumpy: `r3_slow` = mean(TSB, IMAPA, global LightGBM; Tweedie when the data are counts with zeros);
   - no_demand (no non-zero period at the first origin): no combination, the moving-average baseline;
   - option `params["scale_accuracy_tier"] = "ces"` (default `"standard"`): smooth and erratic use `r3_fast_ces` =
     mean(ETS, Theta, CES, global LightGBM). No value band (no value column in these data); default off because CES
     must be re-estimated at every origin (8.1).
3. **Combine** = equal-weight arithmetic mean of the members' point forecasts at a point, only where every member
   forecast it; no learned weights. The combined point is clipped at 0 for series whose history is non-negative.
   **Mean, not median:** RMSSE is a squared-error metric, minimised by the mean; with three members the median is just
   the middle forecast and throws two away; equal-weight means are what the M4 combination benchmark and the top M5
   entries average. The median's advantage (one member blowing up) is covered by the guard and by the members being
   simple, bounded models.
4. **Excluded:** CrostonSBA (biased about 30 % low on M5 in 3a, 7.5), ADIDA (IMAPA already averages over aggregation
   levels, ADIDA is one of them), ETS + Theta in the slow classes (3a: no better than TSB / IMAPA there), CES by default.
5. **Guard instead of a margin:** per segment, on the segment's like-for-like backtest points of the combination and the
   class baseline (as rule 2: seasonal naive for smooth / erratic, 13-week moving average for the slow classes, naive if
   the baseline has no valid RMSSE), the combination is used **unless its RMSSE is more than 2 % above the baseline's**
   (`rmsse_comb > 1.02 x rmsse_base`), in which case the baseline is kept. A combination without a valid RMSSE: the
   baseline; no valid baseline: the combination, recorded "guard not evaluable".
   **Why 2 % would not have blocked the better models of 3a** (development evidence, 3a's own recorded backtest
   forecasts, already seen; `results_3b.json` `guard_check_3a`, combinations rebuilt from them): the combinations sat at
   -1.84 % to -45.31 % of their baseline on every class of gap100, M5, mix 1,000 and mix 10,000; the best slow-class
   members at -4.38 % to +0.64 % (TSB +0.33 % on mix 10,000 intermittent, LightGBM +0.64 % on gap100 intermittent); so
   none would be blocked, while CrostonSBA at +12.28 % on M5 intermittent would be.
6. **Ranges** unchanged in method: calibration v9 recency conformal on the combination's own out-of-sample backtest +
   tail errors (batched `fastcal`); lower bounds clipped at 0 for non-negative series.
7. **Shadows:** the scale-rule-1 and scale-rule-2 choices are computed in the same run by their own functions on their
   own candidates (same backtest, same holdout points). A rule-3 run therefore also fits every rule-2 candidate.
8. **Holdout:** tail forecasts after the frozen choice, evaluated once.

Known limit kept as is: a series where one member has no forecast (global LightGBM needs `min_ml` weeks) gets no
combination point there (recorded as the member's skip), as for a rule-2 choice of LightGBM.

### 8.3 Evaluation plan, pre-registered (committed with 8.2, before any fresh run)

Fresh panels, none generated before this commit (`tools/scale_bench.py fresh3b --panel ...`, plan in `FRESH_3B`):

| panel | data | runs |
|---|---|---|
| `mix1000` | `synth_mix(1000, seed 20262401)` | rule 3 at 1 and 6 workers, rule 3 tier ces (6 workers), rule 1 (1 worker) |
| `mix10000` | `synth_mix(10000, seed 20271401)` | rule 3 at 1 and 6 workers, rule 3 tier ces (6 workers) |
| `f100` | `synth(100, seed 20261402)` (step 1's generator) | rule 3 at 1 and 6 workers, rule 3 tier ces (1 worker), rule 1, **default path** |
| `m5` | M5 development weeks, 100 items drawn with seed 20261403 from the items NOT in the 3a subset (seed 20261112), all 10 stores (about 1,000 series); `sales_train_evaluation.csv` d_1..d_1941 only, the loader's 2016-05-22 assertion unchanged, `--final` never used | rule 3 at 1 and 6 workers, rule 3 tier ces (6 workers), rule 1 (1 worker) |

M5 honesty label: fresh items, but the same calendar weeks as 3a's holdout: fresh in the cross-section, not in time.

Reported per class and overall (like for like within the class / over every model defined for all series): RMSSE,
MASE (smooth / erratic), bias = mean error / mean actual, holdout 80 % coverage and n, for rule 1, rule 2, rule 3 and
every single candidate (rule 1 and rule 2 as the in-run shadows, rule 1 also as its own run on mix1000 / f100 / m5);
time at 10,000 series for rule 3 at 1 and 6 workers; byte-identity of rule 3's outputs at 1 vs 6 workers on every panel.

**Decision criterion (fixed now):**
- **D (default):** scale-rule-3 (tier standard) becomes the scale path's default **only if** its all-series holdout RMSSE
  (like-for-like, in-run) is **lower than rule 1's on both `mix10000` and `m5`**. Otherwise scale-rule-1 stays default.
  Decided on RMSSE alone; bias and coverage are reported next to it, not part of D.
- **T (target, reported, not gating D):** on `f100`, rule 3's MASE (accuracy() definition, selection vs the same
  holdout points) within 1 % of the default path's selected model: `mase_rule3 <= 1.01 x mase_default`. Reported for
  tier standard and tier ces.
- The tier `ces` stays off by default whatever it measures (cost); its numbers inform a later decision.
- `mix1000` is reported, not part of D.
- **One look per panel.** The result is reported whichever way it falls; no change of the rule, the guard or the
  candidates after a fresh panel has been looked at. A change believed necessary is written as a proposal and not run
  on these panels.

Refactor check (before any fresh run): scale-rule-2 rerun on 3a's M5 panel after `rule2.py` took the optional spec gives
the same sha256 as 3a's recorded 1-worker run for all 8 result files (`results_3b.json` `rule2_unchanged`).

### 8.4 Results and decision

Source of every number here: `docs/forecast/scale-bench/results_3b.json` / `results_3b.md` (commits `c856adf`, `6284088`).
Run on Apple M4, 16 GB. "All series" = like for like over every model defined for all series; rule 1 and rule 2 are the
in-run shadows (same backtest, same holdout points). Bias = mean error / mean actual.

**Diagnosis, already-seen 100-series panel (diagnosis only; 800 holdout points; not evidence for the rule).** MASE:
ETS + Theta 0.7599; ETS + Theta + CES 0.7310; rule 3 standard (`r3_fast`) 0.7486; the default path's selected `combo`
0.7325. The gap to the default path is mostly CES (8.1).

**Fresh panels, one look each, all series like for like:**

| panel | n (points / series) | run | RMSSE | MASE | bias | 80 % cov |
|---|---|---|---:|---:|---:|---:|
| f100 (synthetic 100) | 800 / 100 | rule 1 | 0.7318 | 0.7957 | 0.0005 | 0.876 |
| | | rule 2 | 0.7301 | 0.7927 | 0.0005 | 0.872 |
| | | **rule 3** | 0.7266 | 0.7928 | -0.0062 | 0.894 |
| | | rule 3 + CES | 0.7192 | 0.787 | -0.0017 | 0.898 |
| m5 (100 fresh items) | 7,220 / 914 | rule 1 | 0.8202 | 1.0102 | -0.0413 | 0.8455 |
| | | rule 2 | 0.8117 | 1.0001 | -0.0344 | 0.8466 |
| | | **rule 3** | 0.8053 | 1.0027 | -0.0615 | 0.847 |
| | | rule 3 + CES | 0.8098 | 1.0072 | -0.0722 | 0.8498 |
| mix1000 (synthetic) | 8,000 / 1,000 | rule 1 | 0.6627 | 0.8513 | 0.022 | 0.881 |
| | | rule 2 | 0.6741 | 0.8631 | 0.0206 | 0.8782 |
| | | **rule 3** | 0.6617 | 0.8506 | 0.0189 | 0.8826 |
| | | rule 3 + CES | 0.6586 | 0.847 | 0.0226 | 0.8776 |
| mix10000 (synthetic) | 80,000 / 10,000 | rule 1 | 0.6704 | 0.8563 | 0.0078 | 0.8779 |
| | | rule 2 | 0.6767 | 0.8565 | 0.0013 | 0.8759 |
| | | **rule 3** | 0.6666 | 0.8524 | 0.0096 | 0.8763 |
| | | rule 3 + CES | 0.663 | 0.848 | 0.009 | 0.8745 |

(On m5 rule 3 has the lowest RMSSE but its bias is more negative than rule 1's, -0.0615 vs -0.0413, and rule 2 has the
lowest MASE.)

**Check T** (f100, MASE gap to the default path's selected model, 0.7894; target within 1 %): rule 3 +0.43 %, rule 3 + CES
-0.30 %, rule 1 +0.80 %. All three are within 1 %. T does not gate D.

**Timings at 10,000 series** (`mix10000`, Apple M4): rule 3 316.0 s at 1 worker and 138.7 s at 6 workers; rule 3 + CES
1,061.5 s at 6 workers (CES is re-estimated at every origin, 8.1).

**Decision.** D: scale-rule-3 (tier standard) has the lower all-series RMSSE than rule 1 on both `mix10000` (0.6666 vs
0.6704) and `m5` (0.8053 vs 0.8202), so **it became the scale path's default** (`pipeline.DEFAULT_RULE`). The CES tier stays
off by default, as pre-registered, because of its cost (1,061.5 s vs 138.7 s at 6 workers); its numbers are above.

**Limits.**
- The gains over rule 1 are small: 0.6 % (mix10000) and 1.8 % (m5) in RMSSE.
- Every panel except M5 is synthetic. The M5 fresh items are new items but the same calendar weeks as 3a's holdout
  (fresh in the cross-section, not in time).
- The ranges cover more than 80 % on every panel above (0.8455 to 0.898) and are not validated as calibrated.
- 100,000 series untested; the server was not timed (no server use).
- Disk-full incident: the first `mix10000` attempt filled the Mac's disk; commit `917be42` added a disk guard before each
  `fresh3b` run and optional pruning of large run files after scoring. The recorded `mix10000` runs are the ones after it.
- **Worker-count identity: cause found and fixed (step 3b follow-up).** Recorded at 10,000 series (`results_3b.md`,
  `mix10000`): rule 3 at 1 vs 6 workers differed in `scale_issue_calibration.json` (19 of 40,000 80 % issue radii, max
  relative 1.5e-15) and the three files that carry its sha256 (`issued_forecast.csv`, `evaluation_report.json`,
  `uncertainty_report.json`). **Reproduced** on the same panel (synth_mix 10,000, seed 20271401, default rule): the same
  8 sha256 at 1 and at 6 workers as recorded, 56 of 120,000 radius levels different (50 %: 26, 80 %: 19, 90 %: 11; all four
  demand classes; horizons 1-4), max relative 1.53e-15. `issued_forecast.csv` numbers were equal at its 6 decimals; it
  differed only by the calibration sha256. `evaluation_forecasts.csv` and `prequential_ranges.csv` are written at 6 decimals,
  which is why they looked identical.
  **First diverging array:** the global LightGBM's backtest forecasts (`GlobalLGBM.roll`, first call): 1,005 of 320,000
  values (925 series, max relative 4.0e-16); then its tail (1,337 of 440,000) and issue refit (117 of 40,000). The
  combinations `r3_fast` / `r3_slow` contain it, so their errors moved (674 of 700,000 issue-calibration rows), and with
  them the radii. **Cause:** LightGBM ran with `n_jobs = workers` (in the parent process). `deterministic` and
  `force_row_wise` make it reproducible for a fixed thread count only. Isolated on the same data, same process, only
  `n_jobs` changed: 1 vs 6 threads differ at 4,000 series (2 values), 5,000 (572) and 10,000 (1,005); equal at 500, 1,000,
  2,000 (also 1 vs 2 and 1 vs 4) and 3,000; 1 vs 1 and 6 vs 6 at 10,000 are equal (deterministic per thread count). The
  earlier standalone check (3,000,000 random rows, equal at 1-6 threads) did not use the panel's features, and every
  earlier pipeline check was at 2,000 series or fewer, below the size where it shows.
  **Excluded:** the statistical candidates (after the fix, the pool's raw backtest, tail and issue arrays at 1 vs 6 workers
  are bit-identical; see below), the batched range scorer, chunk size/count and the issue refit of the statistical models
  (all as before; their inputs are now identical, and so are their outputs). The issue refit was not the origin: the
  difference already exists in the backtest LightGBM forecasts, before any issue step.
  **Fix (commit `6882e93`):** `globalml.THREADS = 1` for any worker count. With worker processes the pool's roll request is
  sent first and LightGBM runs in the parent while the workers fit (`rule2._roll`, `SeriesPool.roll_start` /
  `roll_finish`), so the single thread costs no wall time at 6 workers. No rounding.
  **Proof:** 1-worker output unchanged: sha256 of all 8 result files of the 10,000-series 1-worker run after the fix equal
  the recorded 1-worker run (`evaluation_report.json` `15609e21...`, `scale_issue_calibration.json` `50ff1b18...`, ...);
  1 worker had always used one thread. 1 vs 6 workers at 10,000 series after the fix: all 8 files identical, and the raw
  LightGBM arrays and the issue-calibration rows identical. Regression test
  `test_global_lightgbm_trains_with_one_thread_whatever_the_worker_count` (6 s): every LightGBM model of a 2-worker run
  gets `n_jobs = 1` (fails before the fix: `n_jobs = 2`) and the files equal the 1-worker run's. The bits themselves need
  4,000+ series, too slow for the suite, so the test checks the cause. Pinned hashes did not move.
  Wall time at 10,000 series, 6 workers, after both changes: 126.8 s (one run, memory sampler on; 138.7 s recorded before).
  This holds on this LightGBM build (4.7.0, macOS arm64); §7.4's "threads = workers" is superseded.

### 8.5 Memory (step 3b follow-up)

Measured with `psutil` every 0.1 s on the parent and every child (RSS), per pipeline step, plus each process's
`ru_maxrss`; panel `mix10000` (synth_mix 10,000, seed 20271401), default rule, this Mac (Apple M4, 16 GB). "Concurrent"
= the largest parent + workers sum seen at one sample; "sum of peaks" = parent `ru_maxrss` + every worker's `ru_maxrss`
(an upper bound: the peaks are not at the same moment). The 1,683.6 MB of `results_3b.md` is the **sum** of the 6 workers
(about 280 MB each, `worker_peak_rss_mb_sum`); a worker is sent only its own chunks (`Panel.subset`), never the panel.

| 10,000 series, 6 workers | before (`bc95310`) | after |
|---|---:|---:|
| parent peak (`ru_maxrss`) | 4,320.0 MB | 3,155.1 MB |
| workers, sum of peaks (each) | 2,534.6 MB (415-433) | 2,231.3 MB (365-378) |
| concurrent peak, parent + workers | 5,645.6 MB (during selection / tail) | 4,678.3 MB (writing the forecasts CSV) |
| sum of peaks | 6,854.6 MB | 5,386.4 MB |
| wall | 180.3 s | 126.8 s |

Before, the parent peaked at the holdout / issue steps holding at once: the backtest and tail frames, a concatenated
copy of both (`rows_all`), every candidate's scored frame, the range table, and at the write a concatenated, re-selected
and sorted copy of all forecasts. Changes (`rule2.py`, no arithmetic touched): the per-segment backtest copies are freed
after the freeze; each candidate's rows for the range scorer are taken from the backtest and tail frames directly (no
concatenated copy; same rows, same order); each scored frame is reduced to its selected rows as it is made; the 50 %
bounds, used by no later table or file, are not kept in the range table; the holdout frames are freed; the two large
CSVs are written before the issue (so their frames are freed first), `evaluation_forecasts.csv` block by block (cv,
then tail, each sorted by the same stable key sort, written in slices of 250,000 rows) instead of one concatenated sorted
copy; the pool keeps only the selected models' fitted state for the issue. The wall times are one run each and
are not attributed (the after run also has LightGBM overlapping the workers, §8.4). `results_3b.md` recorded parent
2,679.8 MB for the same code and panel; why this before run measured 4,320.0 MB was not investigated, so the table compares
only the two runs made with the same sampler.

**Outputs unchanged:** sha256 of all 8 result files after = the recorded 1-worker run at 10,000 series, at 6 workers
and at 1 worker (also 300-series panels, rules 2 and 3, 1 / 2 / 3 workers, small write slices: identical to the commit
before this change). 1 worker after: parent 3,604.2 MB, 338.5 s (no clean "before" with this sampler was run).

**100,000 series (extrapolation, not measured).** After the change, 6 workers: 2,500 / 5,000 / 10,000 series gave parent
1,284.2 / 2,016.5 / 3,155.1 MB, workers 1,552.3 / 1,863.3 / 2,231.3 MB, concurrent 2,849.3 / 3,382.8 / 4,678.3 MB. Linear
in series from the 5,000-10,000 slope: parent about 0.23 MB per series -> about 23.6 GB, workers about 8.9 GB, concurrent
about 28.0 GB (sum of peaks about 32.5 GB) at 100,000. So 100,000 series do not fit this 16 GB Mac as built; what grows is
the parent's long-format frames (every candidate x origin x horizon row in pandas). That is the next memory step
(narrower dtypes or per-chunk scoring), not done here. *(Superseded by §8.6: done, and 100,000 series measured.)*

### 8.6 Memory: blocks of series, 100,000 series measured (step 3b follow-up 2)

Evidence: `docs/forecast/scale-bench/memory_blocks.json` (every run below: stage times, peaks per step, sha256 of every
result file), profiler `tools/scale_memprof.py`. Default settings (rule 3, calibration v1), 6 workers unless stated, Apple
M4 16 GB, one run each (wall times vary between identical runs on this Mac: HEAD at 10,000 series measured 112.3 s and
157.6 s here, 126.8 s in §8.4).

**How memory is measured now.** RSS understates on macOS under memory pressure (pages are compressed, then swapped): at
20,000 series HEAD's parent RSS peaked at 3,799 MB while its **physical footprint** (`proc_pid_rusage` phys_footprint,
what Activity Monitor shows, compressed pages included) peaked at 7,464 MB and swap in use rose 1,356 -> 2,809 MB. So the
budget is judged on footprint: "concurrent" = the largest parent + workers footprint sum at one sample (every 0.2 s).

**Profile of HEAD 0dd4a79 (what dominated).** Largest objects the parent held at its peak (shallow sizes, pandas frames):

| | 10,000 series (seed 20271401) | 20,000 series (seed 20271402) |
|---|---|---|
| tail rows, every candidate (`tl`) | 4,406,072 rows, 336 MB | 8,807,656 rows, 672 MB |
| backtest rows (`cv`), plus its sorted CSV copy | 3,204,416 rows, 202 + 324 MB | 6,405,568 rows, 403 + 599 MB |
| kept tail rows + range table | 185 + 122 MB | 369 + 244 MB |
| panel frame `fr` and its copy `actual` | 2 x 68 MB | 2 x 135 MB |
| at selection: `normal` + per-segment copies | 226 + 81 + 69 MB | (same shape, x2) |
| load step, parent footprint (every cell read as text first) | 720 MB (sliced read after: 642 MB) | 3,731 MB (load + panel frame, not split in that run) |
| parent peak / concurrent peak (footprint) | **3,846 MB / 5,963 MB** (at the forecasts CSV write) | **7,464 MB / 10,290 MB** (same step) |

Every one of these grows with series x candidates x origins x horizons; temporaries of merges, sorts and groupbys roughly
double them. Then come the load (all text) and the global LightGBM (below).

**Design.** (1) The demand-class flow (`forecast_worker/scale/blocks.py`, used for rules 2 and 3 with calibration v1) keeps,
per candidate, one float64 cube [series, origin, horizon] of point forecasts plus a presence mask, and the actuals once
per cell; the old frames' row order (candidate, series, origin, horizon) is the cubes' C order, so every selection,
holdout and record number is computed by the unchanged functions (`pipeline.metrics`, `rule2.holdout_metrics`,
`calibration.record_v9`) on frames rebuilt with the same values in the same order (no new summation order anywhere).
(2) Series are processed in blocks (default 5,000 series = whole pool chunks): the pool rolls one block at a time (the
next block is sent before this one is processed), the block's frame is built and combined exactly as before, and the two
per-series steps (range scorer, issue calibration) run per block with the only two cross-series values they use (the
calibration window's origins, the latest target) computed from all blocks first; each candidate's tail ranges go to an
`.npy` in the run's work folder and come back for the forecasts CSV, written candidate by candidate in the old order.
(3) Around it: sales files read in 1,000,000-row slices (same parsing, the date format fixed from the column's first value
as pandas infers it), fitted models drop in-sample arrays `forward` never reads, LightGBM origins that only predict build
only their last rows, and from 20,000 series the three LightGBM calls (backtest, tail, issue) run in run order before the
workers start so its training memory never adds to theirs (`scale_lgbm_first`; below 20,000 it overlaps the workers, faster).
`scale_blocks = False` keeps the former in-memory flow (the tests' reference); calibration v2 still uses it.

**Outputs unchanged (sha256 of all 8 result files).** mix 10,000 (seed 20271401): equal to the recorded `results_3b.json`
"rule3 w1" hashes (`evaluation_report.json` 15609e21..., `scale_issue_calibration.json` 50ff1b18..., ...) at 6 workers
(1 block and 2 blocks) and at 1 worker, after each commit. Fresh mix 2,000 (seed 20271401): HEAD 0dd4a79 1 worker =
final 1 worker = final 6 workers. mix 20,000: HEAD = blocks (4 blocks). mix 30,000: identical before and after the
LightGBM changes. 300-series panels, rules 2 and 3, 1 and 2 workers, chunks of 40-50 and blocks of 90-100: = HEAD.
Tests (`test_scale_blocks.py`): several blocks = one block = the in-memory flow, 1 and 2 workers, LightGBM first or not;
sliced load = whole load; trimmed fits forecast the same. Pinned hashes untouched.

**Measured (6 workers).**

| series | code | wall s | parent peak | workers peak (concurrent) | concurrent peak | swap in use (start -> peak) |
|---:|---|---:|---:|---:|---:|---|
| 10,000 | HEAD 0dd4a79 | 157.6 | **3,846** | 2,225 | **5,963** (forecasts CSV write) | no rise (2,846 MB) |
| 10,000 | after, default | 137.0 | **1,435** | 1,613 | **3,046** | no rise (2,894 MB) |
| 10,000 | after, 1 worker | 326.7 | 1,582 | - | 1,582 | no rise |
| 20,000 | HEAD 0dd4a79 | 225.4 | **7,464** | 3,519 | **10,290** | 1,356 -> 2,809 MB |
| 20,000 | blocks (dc8de29) | 249.7 | 2,884 | 1,836 | 4,622 | no rise |
| 30,000 | blocks (dc8de29) | 462.3 | 3,992 | 2,156 | 6,094 (tail LightGBM) | no rise |
| 30,000 | after, default | 503.3 | 2,523 (LightGBM) | 2,062 | **3,892** | no rise (2,441 MB) |
| 100,000 | after, default | **1,750.2** | **8,636** (LightGBM) | 3,016 | **8,636** (parent alone) | 2,433 sampled; 2,926 MB right after the run |

Footprint MB. At 10,000 series in RSS (as §8.5 measured): HEAD parent `ru_maxrss` 3,652 MB, workers 2,536 MB (sum of
`ru_maxrss`), concurrent RSS 5,226 MB; after 1,659 / 1,937 / 3,598 MB (§8.5 recorded 3,155 / 2,231 / 4,678 MB before this
step; an earlier HEAD run here gave 2,810 / 1,789 / 3,359 MB at 112.3 s while swap rose 604 -> 1,380 MB, which is why RSS is
not used for the budget). 100,000 series = new panel synth_mix(100000, seed 20271500), 1,080 MB CSV, 20 blocks:
**finished**, under the 10 GB budget (8,636 MB) with swap in use at most 2,926 MB (2,433 MB before the run; the sampler saw
no rise during it, the reading right after was +493 MB). Seconds per step: load 85.5, LightGBM (all three calls) 330.4,
backtest 606.1, selection 9.5, tail 113.9, ranges 101.3, holdout 3.7, forecasts + ranges CSVs 178.0, issue 313.3, write
3.0. Peaks per step (footprint, concurrent): load 5,917 (parent only), LightGBM 8,636 (parent only), backtest 6,476,
selection 5,639, tail 6,526, ranges 6,901, CSVs 6,480, issue 5,202. Disk: outputs 5,270 MB (`evaluation_forecasts.csv`
5,034 MB), block work folder 805.7 MB at most (removed at the end). Workers: 453-483 MB RSS each (`ru_maxrss`).

**What still limits it.**
- **The global LightGBM** is the peak at 100,000 series: 8,636 MB in the parent alone (its training on every series, as
  before). Isolated at 30,000 series: training frame 5,636,904 rows (129 MB; 1,883,024 rows / 43 MB at 10,000), features
  frame 10 float64 columns 392 MB, then LightGBM's own copies (lifetime footprint 2,333 MB for a process holding only the
  panel and LightGBM). Its step peak was 1,246 / 2,523 / 8,636 MB at 10,000 / 30,000 / 100,000 series; linear from the last
  two, it would pass 10 GB at about 115,000 series (extrapolation, not measured). Options, each a **method change for
  the author to decide, not made**: float32 features (halves the feature frames; changes LightGBM's bins, so its forecasts), a deterministic
  subsample of training rows (e.g. the last N periods per series, or a fixed-seed subset of series), or training on one
  sample of series and predicting all.
- **The load** (5,917 MB at 100,000, parent only, before any worker starts): the slices cut the text, but the period
  grid, the merge and the forward fill are still whole-panel frames. Doing them per block of series would give the same
  panel; not done.
- Workers hold about 0.5 GB each at 100,000 series (sub-panel + kept fits).
- Time: from 20,000 series LightGBM no longer overlaps the workers (30,000: 503.3 s; the same code with LightGBM alongside
  the workers 461.1 s, concurrent peak 4,511 MB at the issue's LightGBM); the parent's
  per-block work also runs between pool rounds. 100,000 series take 29.2 minutes at 6 workers. 1 worker at 100,000 was not
  run; HEAD at 100,000 was not run (about 28 GB by §8.5's extrapolation), so 100,000-series bytes are not compared with
  HEAD: identity there rests on the 2,000 / 10,000 / 20,000 / 30,000 comparisons and the tests.

## 9. Range width: scale calibration v2

Defect (measured before this section): the scale path's ranges are too wide. Fresh 3b panels: 80 % ranges cover 0.8455 to
0.898. Iowa development window, rule 3, author's rerun: 1,000 sample 0.906 (below 1.6 %, above 7.8 %; 90 %: above 4.5 %,
below 0.1 %); smooth + erratic census 0.895 (below 5.3 %, above 5.2 %; 90 %: above 3.0 %, below 2.2 %). Two things are
mixed: for slow movers the lower bound sits on the zero floor (structural, not a fault); and where both sides can be
missed, each tail holds about half its nominal share (the defect).

### 9.1 Diagnosis (ALREADY-SEEN data: diagnosis only, not evidence for the fix)

Tool: `tools/range_diag.py` (`capture` runs the scale path once with `fastcal.prequential_v9` wrapped to keep its inputs
and outputs for the selected models; `analyze` rebuilds every prequential range from those inputs). The rebuild of the
current rule equals the pipeline's own ranges on every row of every panel (max |difference| 0.0, `rebuild_check`).
Variants each change ONE thing. Panels: Iowa development 1,000 sample and smooth + erratic census (rule 3), step 3b's
mix1000 (synth_mix seed 20262401) and step 3b's M5 items (seed 20261403); all already seen. Source:
`docs/forecast/scale-bench/range_diag.json`. Holdout rows (holdout origins, targets from the holdout start), selected model:

| panel (holdout rows) | own scores per row (median) | weight sum W (median) | effective level of the 80 / 90 % radius | current 80 % cov (above / below) | current 90 % cov (above / below) |
|---|---:|---:|---|---|---|
| Iowa 1,000 (6,000) | 12.5 | 9.159 | 0.9276 / 1.0 | 0.9065 (7.78 / 1.57 %) | 0.9533 (4.55 / 0.12 %) |
| Iowa census (5,178) | 12.5 | 9.159 | 0.9277 / 1.0 | 0.8946 (5.20 / 5.35 %) | 0.9479 (3.03 / 2.18 %) |
| mix1000 (5,000) | 12.0 | 8.909 | 0.9315 / 1.0 | 0.8826 (9.40 / 2.34 %) | 0.9298 (6.28 / 0.74 %) |
| M5 3b items (5,976) | 12.5 | 9.159 | 0.9288 / 1.0 | 0.8507 (10.96 / 3.97 %) | 0.9118 (7.40 / 1.42 %) |

"Effective level" = the recency-weighted share of the series' own scores at or below the radius actually used. The 90 %
radius is the series' largest own error on 50-60 % of rows (`capped`).

**Cause.** The radius is `weighted_conformal_q`: the smallest score whose cumulative weight divided by **(W + 1)** reaches
L, i.e. weight 1 is reserved for the test point (the finite-sample conformal guarantee). The scale path scores each series
on its own errors only, and it has 8 backtest + about 8 tail origins: about 12 scores per series and horizon, recency
weights 0.5^(age/12) sum to W = 8.9-9.2. The test point then holds 1 / (W + 1) = about 10 % of the mass, so the radius is
the weighted empirical quantile at level >= L (W + 1) / W = 0.890 for 80 % and 1.001 for 90 % (12 scores; the 90 %
level is unreachable and the maximum is taken), rounded up to the next observed score: measured 0.928 and 1.0. Each tail
of an "80 %" range therefore holds about 5-7 % instead of 10 %.

The numbers that show it, one change at a time (80 % / 90 % holdout coverage):

| variant | Iowa 1,000 | Iowa census | mix1000 | M5 3b |
|---|---|---|---|---|
| current (weighted, + 1, symmetric) | 0.9065 / 0.9533 | 0.8946 / 0.9479 | 0.8826 / 0.9298 | 0.8507 / 0.9118 |
| unweighted, + 1 (rank ceil((n + 1) L)) | 0.8755 / 0.9533 | 0.8691 / 0.9479 | 0.8572 / 0.9298 | 0.8193 / 0.9118 |
| weighted, no + 1 | 0.8355 / 0.9143 | 0.8233 / 0.9029 | 0.8138 / 0.8916 | 0.7676 / 0.8628 |
| unweighted, no + 1 (empirical quantile) | 0.8142 / 0.8940 | 0.8140 / 0.8890 | 0.8022 / 0.8672 | 0.7505 / 0.8387 |
| pooled per class + horizon, scaled, signed, + 1 (v2 below) | 0.8095 / 0.9047 | 0.8393 / 0.9253 | 0.8014 / 0.9000 | 0.7999 / 0.9043 |

Removing the test point's weight takes 7-8 points off the 80 % coverage on every panel; dropping the recency weights
(larger effective n) takes 3 points of it. But a per-series quantile from 12 scores cannot be both unbiased and safe:
without the + 1 it under-covers where errors are exchangeable (M5: 0.7676 / 0.8628, as the order-statistic arithmetic
ceil(nL)/(n + 1) = 10/13 = 0.769 predicts), with it it over-covers. Only more scores remove the finite-sample term.

**Alternatives excluded (code and numbers):**
- *Radius at a higher level than nominal:* the code passes L = 50 / 80 / 90 unchanged; the higher effective level is the
  (W + 1) term above, not the level argument.
- *Pooling across series of different scale:* v9 pools nothing; every radius is per series (`recency_conformal`).
- *Max over horizons or origins:* one radius per (series, horizon, origin); coverage per horizon is flat (Iowa 1,000:
  0.8965 / 0.916 / 0.914 / 0.9; mix1000 0.885 / 0.879 / 0.883 / 0.881).
- *Point clipped at 0 while the radius is kept:* rule 3 clips the combination point BEFORE errors are computed, so the
  errors and the radius describe the same clipped point; yhat is 0 on 0.0-0.04 % of holdout rows.
- *Double counting of backtest / tail errors:* 0 duplicate (series, origin, horizon) rows in any calibration input.
- *Integer actuals vs continuous bounds:* the rows with y on a bound are almost all y = 0 on a lower bound clipped to 0
  (the floor); they do not explain the upper tail holding 5-8 % instead of 10 %.
- *Distribution shift (calibration errors larger than holdout errors):* a real but smaller effect, not a rule fault:
  mean |error| holdout / calibration 3.58 / 4.11 (Iowa 1,000), 20.56 / 23.94 (census), 9.53 / 9.74 (mix1000), 4.07 / 4.20
  (M5). It is why the census stays at 0.839 under v2; it cannot be corrected without seeing the holdout.
- *Asymmetric errors with a symmetric radius:* not the cause of the halving (both tails shrink), but it matters for the
  floored classes: a symmetric radius calibrated to 80 % central coverage would put about 20 % above the upper bound
  where the lower bound sits at 0. Hence v2 uses one-sided quantiles of the signed error. Per-series signed quantiles
  with 12 scores are worse (Iowa 1,000 80 %: 0.7737; their 90 % range is capped to the 80 % one), so signed needs pooling.

**Default path (report only, not changed).** `calibration.py` uses the same `weighted_conformal_q` with weight 1 for the
test point over a 36-origin window: W = 15.59, so its effective level is at least 0.851 (80 %) and 0.958 (90 %). The
same bias is therefore expected there in smaller size (old default path on the Iowa 1,000 sample: 0.8792). Not touched.

### 9.2 Scale calibration v2, frozen before any fresh panel

Selected by `params["scale_calibration"] = "v2"` (rules 2 and 3; rule 1 refuses v2). `"v1"` = the current arithmetic,
byte-identical. Text in `fastcal.V2` (written into the contract and reports of a v2 run).

1. **Score:** the signed error z = (y - yhat) / sigma_i, sigma_i = mean |y_t - y_(t-1)| of series i's published history up
   to the first backtest origin (the history its demand class is taken from; `pipeline.scales`, as the MASE scale).
2. **Pool:** per demand class (the run's frozen class), horizon and origin o: every error of that class's series (its
   selected model's rows) with origin < o and target published by o + gap + 1 periods, over the latest
   `calibration_windows` origins: the same origins v1 uses for each series, pooled across the class. Unweighted.
3. **Bounds:** for L in 50 / 80 / 90 and p = (1 + L/100) / 2, with N pooled scores and k = ceil((N + 1) p) (integer
   arithmetic): d_hi = the k-th smallest z, d_lo = the k-th smallest -z; lo = yhat - sigma_i d_lo, hi = yhat +
   sigma_i d_hi; nested over the levels by running max; lower bounds clipped at 0 for non-negative series (unchanged).
4. **Eligibility unchanged:** a row gets a v2 range exactly when v1 ranges it (>= `minimum_series_scores` own errors).
   **Fallback:** the v1 radius for that row when sigma_i is not finite and > 0 or N < 19 (the 95 % rank needs N >= 19).
5. **Issue:** the same pools at the issue cutoff give per-series `lower_levels` / `upper_levels` (fallback entries keep
   v1's `radius_levels`); `issued_forecast.csv` uses them.
6. **50 % bounds:** a v2 run also writes `lo_50` / `hi_50` into `evaluation_forecasts.csv` (v1 bytes unchanged).

Why this is the correction of the cause and not a tuned factor: it keeps the finite-sample conformal rank (no shrink
constant, no level fitted to a coverage) and removes the cause by giving each rank thousands of scores instead of 12, so
the + 1 term becomes negligible; scaling makes the pooled scores comparable across series (the "pooling across scales"
fault); signed one-sided quantiles put each tail at (1 - L) / 2, which a symmetric radius cannot do on floored data.
Nothing in it was chosen from a coverage number: the class pool, the history scale and the conformal rank are the
standard normalised split-conformal construction.

### 9.3 Acceptance test, pre-registered (committed with 9.1-9.2, before any fresh panel is generated)

Fresh data, never generated or used before this commit (`tools/scale_bench.py cal9 --panel ...`):

| panel | data |
|---|---|
| `mix2000` | `synth_mix(2000, seed 20261911)` |
| `s500` | `synth(500, seed 20261912)` (step 1's generator) |
| `m5c` | M5 development weeks (`sales_train_evaluation.csv` d_1..d_1941, the 2016-05-22 assertion unchanged, never `--final`), 100 items drawn with `random.Random(20261913)` from the sorted items NOT in the 3a subset (`Random(20261112).sample(items, 100)`) and NOT in the 3b subset (`Random(20261403).sample(items minus 3a, 100)`), all 10 stores |

Runs per panel, one look each: rule 3 (tier standard) with `scale_calibration` v1 at 6 workers, v2 at 6 workers, v2 at
1 worker. Same point forecasts: the holdout rows (selected model, holdout origins, targets from the holdout start) of
v1 and v2 must have the same keys and identical yhat (checked; otherwise the test is void and reported so). v2 at 1 and
6 workers must give identical sha256 for every result file except `scale_timing.json`.

Reported per worker demand class and overall, v1 vs v2 on the same rows: 80 % and 90 % central coverage, share above the
upper bound and below the lower bound, mean width, mean interval (Winkler) score at 80 % (alpha 0.2) and 90 % (alpha 0.1),
raw and scaled by the series' mean |lag-1 difference| before the holdout (as `sis_80`), share of lower bounds at 0.

**Pass rule (each panel separately; all must hold):**
1. Judged classes = worker demand classes with at least 100 series in the panel (Iowa D5's per-class threshold); smaller
   classes are reported only.
2. For every judged class and overall: share above the v2 upper bound in [0.07, 0.13] (80 %) and [0.03, 0.07] (90 %).
3. For every judged class whose v2 lower bound is > 0 on at least half of its points (decided per level): share below
   the lower bound in [0.07, 0.13] (80 %) and [0.03, 0.07] (90 %).
4. Overall mean scaled interval score of v2 <= v1's, at 80 % and at 90 %.
Unrounded shares, bounds inclusive. One look per panel; the result is reported as it falls. If any panel fails, no
iteration on these panels: v2 stays selectable, the default stays v1. If all three pass, v2 becomes the scale path's
default calibration (rules 2 and 3), the pinned tests pin v1 explicitly by parameter, no pinned hash value is edited.
After this test is committed, the Iowa development window (1,000 sample, census) is run once with v1 and v2 and reported
as information (development window, not part of the pass rule). The Iowa final window is not touched.

### 9.4 Results (fresh panels, one look each) and decision

Source: `docs/forecast/scale-bench/results_cal.json` (`fresh`, commit `2a6704d`; harness `scale_bench.py cal9`). Rule 3,
tier standard; v1 and v2 at 6 workers on the same holdout rows (keys and yhat identical on every panel); v2 at 1 vs 6
workers: every result file identical (sha256) on every panel. Judged classes marked *. Interval score scaled = `sis`.

| panel | class (series) | calib | 80 % cov | above | below | width | sis 80 | 90 % cov | above | below | sis 90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s500 | overall* (500) | v1 | 0.8620 | 0.0816 | 0.0564 | 14.888 | 3.7243 | 0.9280 | 0.0436 | 0.0284 | 4.4999 |
| | | v2 | 0.8020 | 0.0928 | 0.1052 | 11.906 | 3.5466 | 0.9052 | 0.0432 | 0.0516 | 4.2617 |
| | smooth* (408) | v1 | 0.8534 | 0.0799 | 0.0667 | 17.955 | 3.7554 | 0.9225 | 0.0436 | 0.0338 | 4.4700 |
| | | v2 | 0.8015 | 0.0922 | 0.1064 | 14.283 | 3.5275 | 0.9005 | 0.0461 | 0.0534 | 4.2106 |
| | intermittent (92) | v1 | 0.9000 | 0.0891 | 0.0109 | 1.289 | 3.5864 | 0.9522 | 0.0435 | 0.0043 | 4.6325 |
| | | v2 | 0.8043 | 0.0957 | 0.1000 | 1.367 | 3.6315 | 0.9261 | 0.0304 | 0.0435 | 4.4883 |
| mix2000 | overall* (2,000) | v1 | 0.8656 | 0.1018 | 0.0326 | 30.589 | 4.2651 | 0.9258 | 0.0641 | 0.0101 | 5.7437 |
| | | v2 | 0.7830 | 0.0994 | 0.1176 | 25.945 | 4.0257 | 0.8906 | 0.0488 | 0.0606 | 5.2605 |
| | smooth* (501) | v1 | 0.8531 | 0.0754 | 0.0715 | 17.462 | 3.7352 | 0.9277 | 0.0399 | 0.0323 | 4.5141 |
| | | v2 | 0.7908 | 0.0998 | 0.1094 | 13.732 | 3.5006 | 0.9002 | 0.0447 | 0.0551 | 4.1556 |
| | erratic* (499) | v1 | 0.8669 | 0.1118 | 0.0212 | 82.737 | 3.6179 | 0.9259 | 0.0713 | 0.0028 | 4.6979 |
| | | v2 | 0.8000 | 0.0966 | 0.1034 | 74.690 | 3.3304 | 0.9022 | 0.0457 | 0.0521 | 4.0773 |
| | intermittent* (500) | v1 | 0.8612 | 0.1192 | 0.0196 | 1.363 | 4.3144 | 0.9212 | 0.0772 | 0.0016 | 5.3802 |
| | | v2 | 0.7688 | 0.1012 | 0.1300 | 1.383 | 4.1273 | 0.8820 | 0.0532 | 0.0648 | 5.1583 |
| | lumpy* (500) | v1 | 0.8812 | 0.1008 | 0.0180 | 20.926 | 5.3929 | 0.9284 | 0.0680 | 0.0036 | 8.3831 |
| | | v2 | 0.7724 | 0.1000 | 0.1276 | 14.094 | 5.1443 | 0.8780 | 0.0516 | 0.0704 | 7.6508 |
| m5c | overall* (1,000) | v1 | 0.8446 | 0.1095 | 0.0459 | 12.542 | 4.8458 | 0.9108 | 0.0685 | 0.0207 | 5.9162 |
| | | v2 | 0.7868 | 0.1078 | 0.1054 | 10.401 | **5.2644** | 0.8968 | 0.0526 | 0.0506 | **6.9612** |
| | smooth* (524) | v1 | 0.8484 | 0.0960 | 0.0556 | 15.398 | 4.1043 | 0.9107 | 0.0604 | 0.0289 | 4.9980 |
| | | v2 | 0.7890 | 0.1124 | 0.0986 | 12.988 | 4.0597 | 0.8979 | 0.0552 | 0.0469 | 4.9591 |
| | intermittent* (333) | v1 | 0.8489 | 0.1235 | 0.0276 | 8.577 | 5.7364 | 0.9177 | 0.0758 | 0.0065 | 6.9824 |
| | | v2 | 0.7957 | 0.1019 | 0.1024 | 6.506 | 6.7507 | 0.9011 | 0.0502 | 0.0487 | 9.5343 |
| | lumpy (82) | v1 | 0.8415 | 0.1260 | 0.0325 | 7.905 | 6.5027 | 0.9106 | 0.0813 | 0.0081 | 8.1713 |
| | | v2 | 0.7724 | 0.0935 | 0.1341 | 7.402 | 7.6822 | 0.8780 | 0.0427 | 0.0793 | 10.6201 |
| | erratic (55) | v1 | 0.7879 | 0.1273 | 0.0848 | 16.448 | 3.9971 | 0.8697 | 0.0818 | 0.0485 | 4.7827 |
| | | v2 | 0.7333 | 0.1212 | 0.1455 | 13.975 | 4.0565 | 0.8879 | 0.0576 | 0.0545 | 4.8662 |

**Pass / fail as pre-registered:** `s500` **pass**; `mix2000` **pass**; `m5c` **FAIL**: every tail check passed, but the
overall scaled interval score is worse under v2 (80 %: 5.2644 vs 4.8458; 90 %: 6.9612 vs 5.9162). The raw (unscaled)
80 % score is level (17.032 vs 17.054); the scaled loss comes from the intermittent and lumpy items, where v2 lifts the
lower bound above 0 (intermittent: lower bound > 0 on 52.5 % of points vs 26.8 %) and the many zero weeks below it are
penalised 2/alpha times the gap, divided by small series scales. Read, not acted on: no change was made on these panels.

**Decision:** not every panel passed, so **the scale path's default calibration stays v1** (`fastcal.calibration_of`);
v2 stays selectable by `params["scale_calibration"] = "v2"` (rules 2 and 3). Pinned tests unchanged. The 50 % bounds are
written to `evaluation_forecasts.csv` only by v2 runs (adding them to v1 would change v1's bytes); with v1 they are still
computed and dropped, as before.

**Iowa development window (information only, not part of the pass rule; final window not touched).** Same harness, rule
3 at 6 workers, same rows for v1 and v2 (`results_cal.json` `iowa_development`). The v1 runs reproduce the author's
numbers.

| panel | calib | 80 % cov | above | below | width | sis 80 | 90 % cov | above | below | width 90 | sis 90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 sample (6,000 rows) | v1 | 0.9065 | 0.0778 | 0.0157 | 10.88 | 5.2459 | 0.9533 | 0.0455 | 0.0012 | 16.65 | 7.5428 |
| | v2 | 0.8095 | 0.0868 | 0.1037 | 9.73 | 5.5671 | 0.9047 | 0.0403 | 0.0550 | 17.51 | 8.0845 |
| census 863 (5,178 rows) | v1 | 0.8946 | 0.0520 | 0.0535 | 82.77 | 3.0955 | 0.9479 | 0.0303 | 0.0218 | 105.01 | 3.8004 |
| | v2 | 0.8393 | 0.0848 | 0.0759 | 67.50 | 3.1074 | 0.9253 | 0.0373 | 0.0375 | 89.78 | 3.7998 |

On the census (smooth / erratic) v2 brings each tail toward 10 % and narrows the 80 % range by 18 % at about equal scaled
interval score; it still over-covers (0.839), consistent with the holdout errors being smaller than the calibration
errors (9.1). On the intermittent / lumpy sample v2 hits the nominal shares but, as on `m5c`, a lower bound above 0 on
slow movers costs interval score.

**Diagnosis detail added after the commit of 9.1 (same files):** every holdout row with y on an 80 % bound is y = 0 on
a lower bound clipped to 0 (100 % on all four diagnosis panels); y never equals the upper bound.

**Not done:** no variant of v2 was tried on the fresh panels. A candidate that keeps the lower bound at the v1 radius
for floored classes (or uses a class-specific rule for the lower tail) is a proposal only; it would need its own
pre-registration and fresh panels.

## 10. Range width: scale calibration v3 (second and last attempt)

### 10.1 Why v2 failed (numbers from §9.4)

v2 passed `s500` and `mix2000` and failed `m5c` on the pre-registered interval-score check: overall scaled interval score
80 % 5.2644 (v2) vs 4.8458 (v1), 90 % 6.9612 vs 5.9162. Every tail check passed on all three panels. The loss sits in the
slow movers: v2's lower one-sided quantile lifts the lower bound above 0 (m5c intermittent: lower bound > 0 on 52.5 % of
points vs 26.8 % under v1), and the many zero weeks that fall below it are penalised 2 / alpha times the gap, divided by
small series scales (m5c intermittent sis 80: 6.7507 vs 5.7364; lumpy 7.6822 vs 6.5027). The raw 80 % score was level
(17.032 vs 17.054).

### 10.2 Scale calibration v3, fixed by the author 2026-11-15 00:40 CET, before any v3 code or panel

Source: the author's Iowa benchmark plan of 14 November 2026, section 5d (binding; copied, not altered).
Selected by `params["scale_calibration"] = "v3"` (rules 2 and 3; rule 1 refuses it, as v2). v1 and v2 stay selectable and
byte-identical to HEAD `f34f305` (v1 pinned by `RULE3_BEFORE_V2`; a v2 pin computed from `f34f305` is added before any
code change).

- **Smooth and erratic series:** exactly v2 (§9.2: errors divided by the series' history scale, pooled per demand class,
  horizon and origin; lower and upper bounds from two one-sided split-conformal quantiles of the signed error; floor at 0).
- **Intermittent and lumpy series:** **lower bound = 0 always** (every level 50 / 80 / 90, evaluation ranges and issued
  ranges); upper bound = v2's upper bound (the pooled one-sided quantile at level 1 - alpha/2 of the scaled signed error,
  nested by running max as in v2). Nothing else changes.
- **Same fallbacks as v2** (the v1 per-series radius where sigma is not finite and > 0 or the pool has < 19 scores; for
  intermittent / lumpy fallback rows the upper bound is v1's and the lower bound is 0). Same eligibility as v1 / v2.
- No constant fitted to a coverage target. The 50 % bounds are written as by v2.

Known in advance: for slow movers a range from 0 to the 90 % upper quantile covers about 90 % of values, not 80 %, so
central 80 % coverage is not expected there and claim R1 can still fail by its letter for intermittent and lumpy series
even if v3 passes; the tail shares are the honest measure and are reported next to it.

### 10.3 Acceptance test, pre-registered (committed before any v3 code runs and before the panels are generated)

Three NEW panels, never generated or used before this commit (seeds chosen now):

| panel | data |
|---|---|
| `mix2000v3` | `synth_mix(2000, seed 20261511)` |
| `s500v3` | `synth(500, seed 20261512)` (step 1's generator) |
| `m5d` | M5 development weeks only (`sales_train_evaluation.csv` d_1..d_1941, the 2016-05-22 assertion unchanged, never `--final`), 100 items drawn with `random.Random(20261513)` from the sorted items NOT in any earlier draw: 3a (`Random(20261112).sample(items, 100)`), 3b (`Random(20261403).sample(items minus 3a, 100)`) and m5c (`Random(20261913).sample(items minus 3a minus 3b, 100)`), all 10 stores |

Runs per panel, one look each, harness `tools/scale_bench.py cal10 --panel ...` (scoring = `cal_score`, reused): rule 3
(tier standard, default settings), `scale_calibration` v1 at 6 workers, v3 at 6 workers, v3 at 1 worker, v2 at 6 workers
(v2 for information only). Validity: the holdout rows (selected model, holdout origins, targets from the holdout start)
of v1 and v3 have the same keys and identical yhat, and v3 at 1 and 6 workers gives identical sha256 for every result
file except `scale_timing.json`; otherwise the panel's test is void and reported so.

Reported per worker demand class and overall, for v1, v2 and v3 on the same rows: 80 % and 90 % central coverage, share
above the upper bound and below the lower bound, mean width, mean interval (Winkler) score raw and scaled (as §9.3),
share of lower bounds at 0 and > 0.

**Pass rule (each panel separately; all must hold; unrounded shares, bounds inclusive):**
1. Judged classes = worker demand classes with at least 100 series in the panel; smaller classes are reported only.
2. Overall and every judged class: share above the v3 upper bound in [0.07, 0.13] (80 %) and [0.03, 0.07] (90 %).
3. Every judged class whose v3 lower bound is > 0 on at least half of its points (decided per level): share below the
   lower bound in [0.07, 0.13] (80 %) and [0.03, 0.07] (90 %).
4. Overall mean scaled interval score of v3 <= v1's, at 80 % and at 90 %.

All three panels pass -> v3 becomes the scale path's default calibration (rules 2 and 3), done as the rule-3 switch was:
tests relying on v1 bytes pin `scale_calibration: "v1"` explicitly, no pinned hash value is edited. Any failure -> the
default stays v1, v3 stays selectable, results reported as they fall, **no further attempt**. No change of any kind after
looking at a panel. After the results are committed, the Iowa development window (1,000 sample and census) is run once
with v1 and v3 as information only; the Iowa final window is not touched (no sample, no panel, no run).

### 10.4 Results (fresh panels, one look each) and decision

Source: `docs/forecast/scale-bench/results_cal3.json` (`fresh`, commit `a58f731`; harness `scale_bench.py cal10`, code
`33b3d2d`). Rule 3, tier standard; v1, v2, v3 at 6 workers on the same holdout rows (keys and yhat identical for v1 / v2 /
v3 on every panel); v3 at 1 vs 6 workers: every result file identical (sha256) on every panel. Judged classes marked *.
`sis` = mean interval score scaled by the series' mean |lag-1 difference| before the holdout. Rows not ranged by both v1
and v3 excluded (m5d: 5,969 rows, 995 series).

| panel | class (series) | calib | 80 % cov | above | below | width | sis 80 | 90 % cov | above | below | sis 90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s500v3 | overall* (500) | v1 | 0.8612 | 0.0864 | 0.0524 | 14.232 | 3.8198 | 0.9200 | 0.0560 | 0.0240 | 4.7234 |
| | | v2 | 0.8000 | 0.0992 | 0.1008 | 11.142 | 3.6257 | 0.8952 | 0.0504 | 0.0544 | 4.4231 |
| | | v3 | 0.8184 | 0.0992 | 0.0824 | 11.149 | **3.5969** | 0.9060 | 0.0504 | 0.0436 | **4.3867** |
| | smooth* (397) | v1 | 0.8559 | 0.0821 | 0.0620 | 17.568 | 3.7462 | 0.9189 | 0.0524 | 0.0287 | 4.5342 |
| | | v3 (= v2) | 0.7965 | 0.0997 | 0.1038 | 13.690 | 3.5145 | 0.8952 | 0.0499 | 0.0549 | 4.1834 |
| | intermittent* (103) | v1 | 0.8816 | 0.1029 | 0.0155 | 1.376 | 4.1035 | 0.9243 | 0.0699 | 0.0058 | 5.4524 |
| | | v2 | 0.8136 | 0.0971 | 0.0893 | 1.319 | 4.0546 | 0.8951 | 0.0524 | 0.0524 | 5.3470 |
| | | v3 | 0.9029 | 0.0971 | 0.0000 | 1.352 | 3.9145 | 0.9476 | 0.0524 | 0.0000 | 5.1704 |
| mix2000v3 | overall* (2,000) | v1 | 0.8721 | 0.1002 | 0.0277 | 29.773 | 4.2655 | 0.9262 | 0.0658 | 0.0080 | 5.9422 |
| | | v2 | 0.7973 | 0.1071 | 0.0956 | 24.899 | 4.0497 | 0.8999 | 0.0489 | 0.0512 | 5.3228 |
| | | v3 | 0.8468 | 0.1071 | 0.0461 | 24.990 | **3.9445** | 0.9284 | 0.0489 | 0.0227 | **5.1878** |
| | smooth* (498) | v1 | 0.8554 | 0.0843 | 0.0602 | 17.983 | 3.7264 | 0.9233 | 0.0518 | 0.0249 | 4.4251 |
| | | v3 (= v2) | 0.8008 | 0.1092 | 0.0900 | 14.253 | 3.4301 | 0.9096 | 0.0462 | 0.0442 | 4.0101 |
| | erratic* (499) | v1 | 0.8693 | 0.1126 | 0.0180 | 79.947 | 3.6544 | 0.9214 | 0.0745 | 0.0040 | 4.7165 |
| | | v3 (= v2) | 0.7948 | 0.1102 | 0.0950 | 70.164 | 3.4945 | 0.9026 | 0.0505 | 0.0469 | 4.3492 |
| | intermittent* (505) | v1 | 0.8812 | 0.1061 | 0.0127 | 1.364 | 3.9998 | 0.9307 | 0.0681 | 0.0012 | 5.0472 |
| | | v2 | 0.7952 | 0.1042 | 0.1006 | 1.359 | 3.9354 | 0.9046 | 0.0400 | 0.0554 | 5.0014 |
| | | v3 | 0.8958 | 0.1042 | 0.0000 | 1.379 | 3.7748 | 0.9600 | 0.0400 | 0.0000 | 4.8176 |
| | lumpy* (498) | v1 | 0.8823 | 0.0976 | 0.0201 | 20.095 | 5.6863 | 0.9293 | 0.0687 | 0.0020 | 9.5951 |
| | | v2 | 0.7984 | 0.1048 | 0.0968 | 14.060 | 5.3415 | 0.8827 | 0.0590 | 0.0582 | 7.9370 |
| | | v3 | 0.8952 | 0.1048 | 0.0000 | 14.405 | 5.0818 | 0.9410 | 0.0590 | 0.0000 | 7.5813 |
| m5d | overall* (995) | v1 | 0.8482 | 0.1079 | 0.0439 | 13.339 | 4.5886 | 0.9070 | 0.0737 | 0.0193 | 5.7282 |
| | | v2 | 0.7931 | 0.1074 | 0.0995 | 10.678 | 4.5580 | 0.8986 | 0.0524 | 0.0489 | 5.6971 |
| | | v3 | 0.8377 | 0.1074 | 0.0550 | 11.565 | **4.5225** | 0.9174 | 0.0524 | 0.0302 | **5.5135** |
| | smooth* (514) | v1 | 0.8476 | 0.0947 | 0.0577 | 17.673 | 4.2277 | 0.9053 | 0.0642 | 0.0305 | 5.3056 |
| | | v3 (= v2) | 0.7976 | 0.1041 | 0.0983 | 14.377 | 4.0902 | 0.8972 | 0.0500 | 0.0529 | 4.9863 |
| | intermittent* (306) | v1 | 0.8475 | 0.1242 | 0.0283 | 7.680 | 5.3827 | 0.9101 | 0.0844 | 0.0054 | 6.7947 |
| | | v2 | 0.7865 | 0.1078 | 0.1057 | 5.575 | 5.3815 | 0.9052 | 0.0539 | 0.0408 | 6.9497 |
| | | v3 | 0.8922 | 0.1078 | 0.0000 | 7.870 | 5.3711 | 0.9461 | 0.0539 | 0.0000 | 6.5840 |
| | lumpy* (109) | v1 | 0.8547 | 0.1147 | 0.0306 | 7.776 | 4.4083 | 0.9021 | 0.0872 | 0.0107 | 5.4016 |
| | | v2 | 0.7859 | 0.1040 | 0.1101 | 6.282 | 4.5371 | 0.9006 | 0.0428 | 0.0566 | 5.5678 |
| | | v3 | 0.8960 | 0.1040 | 0.0000 | 7.942 | 4.2422 | 0.9572 | 0.0428 | 0.0000 | 4.9188 |
| | erratic (66) | v1 | 0.8460 | 0.1237 | 0.0303 | 15.024 | 4.0150 | 0.9141 | 0.0758 | 0.0101 | 4.6134 |
| | | v3 (= v2) | 0.8005 | 0.1364 | 0.0631 | 12.794 | 4.4172 | 0.8763 | 0.0808 | 0.0429 | 5.6374 |

"v3 (= v2)": smooth / erratic rows of v3 equal v2's on every metric (the rule; also tested bit for bit).

**Pass / fail as pre-registered:** `s500v3` **pass**; `mix2000v3` **pass**; `m5d` **pass**. Every judged above-share is in
its band; the below-share is judged only for smooth (and mix2000v3 erratic at 80 %), the only judged classes with lower
bound > 0 on at least half the points, and is in band there; overall scaled interval score of v3 is below v1's at 80 % and
90 % on every panel. The m5d margin at 80 % is small (4.5225 vs 4.5886, -1.4 %). Not acted on beyond the pre-registered
decision; nothing changed after the look.

**Decision:** all three panels passed, so **v3 is the scale path's default calibration for rules 2 and 3**
(`fastcal.DEFAULT_CALIBRATION`, commit `56df548`; rule 1 keeps v1, it has no classes). Done as the rule-3 switch: no
pinned hash value edited (v1 still `RULE3_BEFORE_V2`, v2 `RULE3_V2_AT_F34F305`); the one test that asserted the default
generically now checks "no key = the default by name"; the recorded-history harnesses (`scale_bench` step 3a / 3b / diag3b
`R3`, `scale_memprof`) pass `scale_calibration: "v1"` so they reproduce what they recorded; `tools/iowa_bench.py` passes
no calibration, so its `rule3` / `rule3_ces` methods now run v3. Checked on mix2000v3 (2,000 series, 6 workers): the
default run (with and without `scale_rule`) gives the recorded `v3 w6` bytes, explicit v1 the recorded `v1 w6` bytes.
**50 % bounds:** v3 writes `lo_50` / `hi_50` into `evaluation_forecasts.csv` (as v2 did); since v3 is the default, default
runs now carry them; v1's bytes are unchanged (v1 still does not write them).

**Blocked flow (§8.6).** v2 and v3 now run in the blocked flow too: each candidate's pooled quantiles per (class, horizon,
origin) are computed from the cubes of ALL series first (`blocks._Pools`), the issue pools likewise, then each block gets
its bounds. Tests (`test_scale_calibration_v3.py`): v1, v2, v3 with blocks of 7 series (> 2 blocks), 1 and 2 workers,
LightGBM first, and the former in-memory flow all give identical files. v2 at 2,000 series (mix2000 seed 20261911, 1 and 4
blocks) gives the bytes recorded in `results_cal.json` by the in-memory flow (`2a6704d`).

**Iowa development window (information only, not part of the pass rule; final window not touched: no sample, panel or
run).** `iowa_bench panel --window development`, `scale_bench cal10iowa`, rule 3 at 6 workers, same rows for v1 and v3
(`results_cal3.json` `iowa_development`). Classes = the worker's demand classes. v1 reproduces §9.4 and the author's numbers.

| panel | class (series) | calib | 80 % cov | above | below | sis 80 | 90 % cov | above | below | sis 90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 sample (6,000 rows) | overall (1,000) | v1 | 0.9065 | 0.0778 | 0.0157 | 5.2459 | 0.9533 | 0.0455 | 0.0012 | 7.5428 |
| | | v3 | 0.9132 | 0.0868 | 0.0000 | 5.0124 | 0.9597 | 0.0403 | 0.0000 | 7.4078 |
| | intermittent (714) | v1 | 0.9076 | 0.0761 | 0.0163 | 5.0025 | 0.9549 | 0.0441 | 0.0009 | 6.9308 |
| | | v3 | 0.9132 | 0.0868 | 0.0000 | 4.8096 | 0.9620 | 0.0380 | 0.0000 | 6.9234 |
| | lumpy (280) | v1 | 0.9024 | 0.0833 | 0.0143 | 5.9228 | 0.9482 | 0.0500 | 0.0018 | 9.2056 |
| | | v3 | 0.9137 | 0.0863 | 0.0000 | 5.5784 | 0.9542 | 0.0458 | 0.0000 | 8.7376 |
| | smooth (5) | v1 | 0.9667 | 0.0333 | 0.0000 | 2.8420 | 1.0000 | 0.0000 | 0.0000 | 2.9978 |
| | | v3 | 0.8667 | 0.1333 | 0.0000 | 2.9661 | 0.9333 | 0.0667 | 0.0000 | 3.2613 |
| census 863 (5,178 rows) | overall (863) | v1 | 0.8946 | 0.0520 | 0.0535 | 3.0955 | 0.9479 | 0.0303 | 0.0218 | 3.8004 |
| | | v3 | 0.8411 | 0.0848 | 0.0742 | 3.1106 | 0.9258 | 0.0373 | 0.0369 | 3.7997 |
| | smooth (728) | v1 | 0.8963 | 0.0524 | 0.0513 | 3.1587 | 0.9480 | 0.0316 | 0.0204 | 3.8882 |
| | | v3 | 0.8404 | 0.0824 | 0.0772 | 3.1345 | 0.9245 | 0.0375 | 0.0380 | 3.8037 |
| | intermittent (14) | v1 | 0.8452 | 0.0714 | 0.0833 | 3.5408 | 0.9286 | 0.0357 | 0.0357 | 4.5739 |
| | | v3 | 0.8452 | 0.1548 | 0.0000 | 3.9746 | 0.9286 | 0.0714 | 0.0000 | 4.2039 |

(1,000 sample also 1 erratic series, identical under v1 and v3; census also erratic 119 series: v1 0.8894 / 0.0462 /
0.0644 / sis 2.6712, v3 0.8445 / 0.0896 / 0.0658 / sis 2.8601 at 80 %, and 2 lumpy series; full table in the json.)
On the slow-mover sample the upper tail moves to 8.7 % (80 %) and 4.0 % (90 %) with no lower-tail misses by
construction, and the scaled interval score improves at both levels; central 80 % coverage rises to 0.913, as stated in
advance. On the census (smooth / erratic) v3 = v2: each tail moves toward its nominal share and the 80 % width drops
82.77 -> 67.74, at about equal scaled interval score (80 % slightly worse, 90 % level); it still over-covers (0.841).
