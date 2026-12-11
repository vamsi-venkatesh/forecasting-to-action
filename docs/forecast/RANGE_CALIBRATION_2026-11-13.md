# Range calibration P5c (2026-11-13): why v7 over-covers on the German set, and policy v8

Branch `forecast/workbench`, local only. No push, no deploy, no paid API call (every worker/engine command ran with
`TYPESAFE_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `DEEPSEEK_API_KEY` removed from the environment).

## 1. Diagnosis (written and committed before any v8 holdout number existed)

Reproduction: the worker's `evaluate` job run directly on the saved example `sales_monthly.csv`
(sha256 `70f76646…`, 24 Eurostat NACE divisions, index 2021 = 100, data to 2026-08), monthly, h 12, gap 1, holdout 24,
policy v7 — same result as the P5b product run: selected `combo` (ETS + Theta + CES), all 288 series × horizon entries
`split_conformal`, holdout coverage per horizon **89.583–97.917 %** (n = 48 per horizon), status "not validated on every
horizon". 233 s, peak RSS 240.6 MB. Diagnostic scripts: `diag.py`, `diag2.py` (session scratch; numbers below are their
output).

Layout of the evidence: 36 calibration origins 2020-08 … 2023-07 (targets 2020-10 … 2024-07), **two** holdout origins
2024-07 and 2025-07 (targets 2024-09 … 2026-08). Per horizon the holdout is 24 series × 2 origins = 48 points; per series
and horizon it is **2 points**.

| candidate cause | check | result |
|---|---|---|
| residuals from a different model / refit than the issued forecast | re-forecast holdout origin 2024-07 through the calibration code path (`_forecast_at(..., 'point')`) and compare with the holdout rows | max abs difference 5.0e-7 (CSV rounding): **excluded** |
| residuals pooled across horizons | code: `_fit_v7` groups by `(unique_id, horizon)`; median radius rises 9.43 (h 1) → 19.79 (h 12) | **excluded** |
| finite-sample conformal quantile too conservative | n = 35–36 scores per entry, k = ceil(0.8 (n+1)) = 29 → exchangeable coverage 0.806–0.829; in-sample share of calibration scores inside the radius 0.818 | a +0.6 to +2.9 point effect: **excluded as the cause of +9.6 to +17.9 points** |
| overlapping multi-step errors | consecutive monthly origins: an h-step error shares h−1 months with its neighbours, about 35/h independent scores (h 12: ≈ 2.9) | makes each radius **noisy** (no direction): not the cause of a uniform over-coverage, but it means a per-series quantile at h ≥ 6 rests on a handful of independent errors |
| the 2020–22 shock inflates the quantiles | radius from all scores vs radius from scores with targets outside 2020-03 … 2022-12: median ratio **1.008**; in-sample coverage of the shock-era scores 0.793, of 2023+ scores 0.857 | the pandemic/energy window alone is **not** the cause |
| **the holdout regime is calmer than the whole calibration period** | year-over-year log-change sd (median over the 24 series): 2015–19 0.062, 2020-10 … 2022-12 **0.106**, 2023-01 … 2024-07 **0.083**, holdout 2024-09 … 2026-08 **0.055**. Median \|e\| at h 6: calibration 2023+ targets 7.89, holdout 2.88; median holdout \|e\| / radius **0.32** | **the cause of the width**: the calibration block (2020–24) is about 1.5–1.9 × as volatile as the holdout; equal-weight residuals over 36 months carry that into today's ranges |
| the 75–85 % band is too narrow for the sample | exact binomial, a perfectly calibrated 80 % range: P(36 ≤ X ≤ 40 \| n 48) = **0.623** per horizon; all 12 horizons (independent) **0.0034** | **the qualification test is statistically unsound**: it fails a perfect range > 99 % of the time |
| per-series qualification | v7 `issue_ranges` gives a leaf scope `node` only when that node's own horizon test passes; every node × horizon has n = 2 < `minimum_holdout_points` 30 → all 300 statuses "insufficient evidence" | **under v7 no leaf range could ever be qualified on this layout**, whatever the coverage: the 24/24 "Range not qualified" is structural, not only a width problem |

Is the over-coverage real? Pooled 541/576 = 0.939 (binomial tail 2.4e-21 if the points were independent — they are not:
the 576 points are two forecast paths from two origins). Coverage by origin 0.951 and 0.927; by target month min 0.875,
median 0.958. It is consistent across both origins and all 12 horizons, so the ranges were too wide **for this window**;
how often a window this calm recurs cannot be learned from two origins.

## 2. Pre-stated selection rule for policy v8 (fixed before the development runs and before the product holdout)

Development data only: the thesis harness on the German set (dev period, 84 scored origins) and the M4 monthly subset
(300 series), new config `rq2_calibration_v8_*`, model AutoETS (the thesis harness has no ETS+Theta+CES ensemble; it
is the closest single model). Never `--final`.

Candidates (each per horizon, 36 most recent usable origins, finite-sample quantile ceil((n+1)L)/n, levels 50/80/90):

- `v7_split_series` — reference, v7: per-series \|y − ŷ\| quantile (≥ 10 own scores).
- `scaled_pooled` — local-volatility-scaled scores \|y − ŷ\| / σ, pooled across series; range ŷ ± q·σ.
- `scaled_series` — the same scaled scores, per-series quantile (≥ 10 own scores).
- `recency_series` — per-series \|y − ŷ\| weighted quantile, weight 0.5^(age/12 origins).

σ (series, origin) = mean \|y_t − y_{t−m}\| over the last m observations known at the origin (m = season: 12 monthly,
52 weekly, 7 daily; at least m/2 defined differences, σ > 0; otherwise undefined and the v7 rule applies, labelled).
References reported, not selectable: `native`, `split` (thesis pooled s_m), `aci`, `product` (v6).

Rule: a candidate is eligible if its all-horizon 80 % coverage on the scored points is within [0.75, 0.85] on **both**
development sets. Among eligible candidates choose the lowest mean over the two sets of is_s_80 relative to
`v7_split_series` on that set. If no candidate has relative is_s_80 < 1, v8 keeps the v7 range construction and only the
qualification rule below changes. If none is eligible, the lowest relative is_s_80 is chosen and this is stated.

## 3. Pre-stated qualification rule for policy v8

Per horizon, pooled over leaf series: exact two-sided binomial test of H0 coverage = nominal (minimum-likelihood
p-value), on the **effective** sample n_eff = n / deff, k_eff = round(coverage · n_eff), where deff = 1 + (m − 1)·ρ is a
design effect with ρ the intra-class correlation of the coverage indicators within one (origin, horizon) cross-section
of m series, estimated on the calibration block at fit time and frozen (clipped to [0, 1]). Holm correction across the
horizons at family error rate α = 0.05. A horizon "passed held-out coverage" when n ≥ 30 and it is not rejected; a
rejected horizon says "over-covers" or "under-covers". Under independence a perfectly calibrated range passes every
horizon with probability ≥ 0.95 (v7: 0.0034 on this layout). Stated limit: with 48 points (fewer effective) the test has
little power — a range with true coverage 0.90 is still accepted about 87 % of the time at n = 48 — so "passed" means
"consistent with the nominal level on this holdout", never "validated" in general.

Per series: the same exact test on that series' holdout points (all horizons pooled), Holm across series at α = 0.05; a
rejected series is flagged and its ranges are not qualified. A leaf range is issued with scope `pooled leaf` when its
horizon passed and its series is not flagged; otherwise `not validated`.

The product holdout is looked at **once** for the final report; any further look is counted in §6.

Amendment made before any development run (stricter, recorded here): the German development config ends its origins
at 2023-07 so every development target is ≤ 2024-08 and none overlaps the product holdout (2024-09 … 2026-08); the
thesis German dev period otherwise runs to 2025-08.

## 4. Development evidence and the selection (thesis harness, kind `calibration_v8`, never `--final`)

Runs (`THESIS_DATA_DIR/runs`, commit `e5bb27a`, clean tree, both `verify` passed):

| run | manifest | points per method | wall | peak RSS |
|---|---|---:|---:|---:|
| `rq2_calibration_v8_de_manufacturing-e5c9cf1e3f59` | 96 origins 2015-08 … 2023-07, 72 scored, h 1/3/6/12, gap 1 | 6,912 | 375.3 s | 590.9 MB |
| `rq2_calibration_v8_m4_monthly-747f6e6c7f1e` | 300 series, 30 origins, 12 scored, gap 0 | 13,500 | 710.4 s | 1,029.4 MB |

AutoETS, all horizons, scored points (is_s = interval/Winkler score scaled by the seasonal MASE scale; lower is better):

| set | method | cov 50 | cov 80 | cov 90 | width_s 80 | is_s 80 | is_s 80 / v7 |
|---|---|---:|---:|---:|---:|---:|---:|
| German | native | 0.419 | 0.667 | 0.769 | 2.776 | 6.332 | 1.041 |
| German | v7_split_series | 0.445 | 0.730 | 0.854 | 3.263 | 6.084 | 1.000 |
| German | **recency_series** | 0.484 | **0.783** | 0.901 | 3.745 | **5.983** | **0.983** |
| German | scaled_pooled | 0.540 | 0.815 | 0.898 | 4.711 | 6.658 | 1.094 |
| German | scaled_series | — | 0.815 | — | 5.217 | 7.160 | 1.177 |
| German | aci | 0.515 | 0.814 | 0.908 | 5.573 | 7.407 | 1.218 |
| M4 | native | 0.578 | 0.823 | 0.895 | 2.306 | 3.345 | 1.031 |
| M4 | v7_split_series | 0.539 | 0.798 | 0.893 | 2.161 | 3.246 | 1.000 |
| M4 | **recency_series** | 0.558 | **0.820** | 0.911 | 2.302 | 3.267 | **1.007** |
| M4 | scaled_pooled | 0.502 | 0.800 | 0.900 | 2.612 | 3.725 | 1.148 |
| M4 | scaled_series | — | 0.770 | — | 3.209 | 4.427 | 1.364 |
| M4 | aci | 0.497 | 0.841 | 0.941 | 3.206 | 4.210 | 1.297 |

Applying §2: eligible on both sets (80 % coverage in [0.75, 0.85]): `recency_series` (0.783 / 0.820), `scaled_pooled`
(0.815 / 0.800), `scaled_series` (0.815 / 0.770). Mean relative is_s_80: recency **0.995**, scaled_pooled 1.121,
scaled_series 1.270. **Selected: `recency_series`** (< 1, so v8 changes the construction). `v7_split_series` itself is not
eligible on the German set (0.730).

Honest size of the gain: small. Paired block-bootstrap tests (BH across the family) of recency vs v7 on is_s_80: German
not distinguishable at h 1/3/6/12 (mean differences +0.006, −0.016, −0.098, −0.294); M4 v7 better at h 1 (+0.030),
not distinguishable at h 3 and 6, recency better at h 12 (−0.011; that cell's bootstrap interval is degenerate, 12 scored
origins). Recency vs native: better on M4 at h 1/3/6; not distinguishable on the German set. The clear change is
coverage on the German set (0.730 → 0.783) at an equal or lower interval score.

By regime (German, AutoETS, 80 %): calm (2016–19 targets) recency 0.845 / is_s 3.576 vs v7 0.818 / 3.543; **shock
(2020-03 … 2021-06) every method still under-covers**: recency 0.615 / 8.676, v7 0.521 / 9.072, native 0.507 / 9.046,
ACI 0.628 / 9.938. Volatility terciles (German): low 0.757 vs v7 0.691, mid 0.793 vs 0.740, high 0.799 vs 0.759. M4
terciles: low 0.811 vs 0.794, mid 0.814 vs 0.791, high 0.836 vs 0.810. Scaled scores did **not** fix the tercile
problem better than recency weighting and were wider on both sets.

## 5. End-to-end product run under v8 (the one holdout look)

Local stack (engine on a throwaway Postgres database, application API, the built web bundle), keys removed from the
environment. German set through upload → profile → confirmed mapping → evaluate → approve → issue twice → business
analysis (project `fp_34f081b1d003a83a`). Evaluate **229.2 s** (peak RSS 230.6 MB), issue 6.5 s and 6.3 s, business
1.2 s. Same selection as before: `combo` (ETS + Theta + CES), MASE 0.7884 vs seasonal naive 0.8655. v7 numbers are the
worker run of §1 (same code path, same data, same holdout).

| per horizon (n 48) | v7 coverage | v8 coverage | v7 mean width | v8 mean width | v7 interval score | v8 interval score | v8 test (Holm p) |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 93.75 | 93.75 | 23.36 | 24.26 | 28.35 | 28.77 | passed (1.0) |
| 2 | 95.83 | 97.92 | 24.82 | 25.53 | 26.53 | 27.07 | passed (1.0) |
| 3 | 89.58 | 89.58 | 26.86 | 28.77 | 36.56 | 37.69 | passed (1.0) |
| 4 | 93.75 | 95.83 | 28.46 | 29.95 | 32.31 | 32.35 | passed (1.0) |
| 5 | 95.83 | 95.83 | 29.79 | 31.06 | 31.15 | 32.08 | passed (1.0) |
| 6 | 97.92 | 97.92 | 33.09 | 33.75 | 33.16 | 33.82 | passed (1.0) |
| 7 | 89.58 | 89.58 | 32.94 | 33.51 | 40.86 | 42.30 | passed (1.0) |
| 8 | 93.75 | 95.83 | 34.87 | 35.49 | 41.03 | 42.07 | passed (1.0) |
| 9 | 91.67 | 91.67 | 37.55 | 37.27 | 40.74 | 43.09 | passed (1.0) |
| 10 | 93.75 | 91.67 | 37.66 | 36.61 | 46.22 | 45.30 | passed (1.0) |
| 11 | 97.92 | 97.92 | 38.30 | 38.36 | 39.12 | 39.16 | passed (1.0) |
| 12 | 93.75 | 93.75 | 41.20 | 40.75 | 42.95 | 41.99 | passed (1.0) |
| **mean** | **93.92** | **94.27** | **32.41** | **32.94 (+1.6 %)** | **36.58** | **37.14 (+1.5 %)** | |

Nested levels (all 576 points): 50 % → 75.5 %, 80 % → 94.3 %, 90 % → 98.1 %; every issued row satisfies
lo_90 ≤ lo ≤ lo_50 < forecast < hi_50 ≤ hi ≤ hi_90. Design effect frozen from the calibration block: ICC 0.131 across
24-series cross-sections, deff 4.02, so each horizon's 48 points count as n_eff ≈ 12. Per-series test: 0 of 24 flagged
(lowest series coverage 62.5 %, Holm p 0.37). Result under the pre-stated rule: **status "passed held-out coverage" on
all 12 horizons; 24 of 24 series issued with scope `pooled leaf`** (the business analysis carries their ranges).

**What this does and does not show — read before using the ranges.**
- v8 did **not** make the ranges narrower on this holdout. Coverage stayed ≈ 94 % and width/interval score are 1.5–1.6 %
  higher than v7. Recency weighting (half-life 12 origins) emphasises the calibration origins 2022-08 … 2023-07, whose
  errors were still large; the holdout (2024-09 … 2026-08) is calmer than any part of the calibration block (§1).
  No method that learns widths from past errors could know in advance that the next two years would be calmer.
- The ranges now **qualify** because the v8 test is sound, not because they are calibrated here: with 2 holdout origins
  and cross-series correlation, 48 points per horizon carry about 12 independent ones, and at n_eff 12 an observed
  45/48 is not evidence against 80 % (two-sided p 0.48). The v7 test failed them because it fails almost any range on
  this layout (P(pass | perfect) = 0.0034). "Passed" means "not contradicted by this small holdout"; the worklist and
  series view print the observed 94 % next to "qualified".
- A test pooled across horizons would reject (576 points, n_eff ≈ 143 at the cross-section design effect) but would
  ignore the dependence along each origin's 12-step path (truly 2 origins), so it would be anti-conservative. It was not
  pre-stated and is **not** added; it is recorded here as an idea for the author, not a result.

Holdout looks: **1** (this run). Nothing was changed in the range construction or the qualification rule after it. One
display change was made after it: the worklist now prints the observed pooled holdout coverage beside the
qualification word (a number the evidence page already showed), so a reader is not misled by "qualified".

## 6. Tests, runs, limits

- Worker 263 passed / 10 skipped → **270 / 10** (`test_p5c_calibration.py`: v7 and v6 contract hashes, v7 audit hash and
  apply output pinned from `1906e17`; recency default, nested monotone levels; scaled construction with sigma fallback;
  `local_scale` ignores unpublished values; exact binomial vs scipy, Holm, design effect; qualification passes a
  calibrated holdout and flags an over-covering one; `pooled leaf` scope, flagged series not validated, aggregates not
  validated; thesis candidates nested and free of future residuals). Two P5a tests now pass `policy=7` explicitly (they
  test v7) and one asserts the v8 default.
- Engine 177 passed / 1 skipped (unchanged); `npm run build` passes; `dotnet test` 29 passed; `workbench_screens.cjs`
  48 checks, 0 failed, no console errors (on the German v8 project); `workflow.cjs` frozen selection **1d55b8edc896cfd9**
  (was 96164780…; the frozen selection record contains the policy dict) and **1,290** units, reproduced on two runs.
- Thesis runs: none changed verify status (all 29 earlier dirs as before; the three `rq4_faults` and two `rq4_reports`
  dirs that already failed on `control_plane` inputs still do so, for the same files; no run hashes `forecast_worker`
  product files). New: the two v8 dirs above, both verify; German rerun for determinism in §7.
- Limits: AutoETS stands in for the ensemble in the development comparison; the German development set and the
  product calibration block share history up to 2024-08 (but not the product holdout); ACI was not re-tuned (γ 0.05);
  native intervals for the ensemble members were not combined (the evaluation calibrates the ensemble from point
  forecasts, as before); aggregates still issue 80 % only; the 50/90 % levels are reported, not separately qualified.

## 7. Determinism, and the Business planning restyle

- `rq2_calibration_v8_de_manufacturing-e5c9cf1e3f59-rerun` (same config, 216.7 s): all six outputs byte-identical to the
  first run (sha256 of `comparisons.csv`, `forecasts.parquet`, `metrics.csv`, `resolved_config.json`, `results.json`,
  `skipped.json` equal); it verifies.
- The operator app's "Business planning" view (the last screen in the old dark design) now renders inside `.wb` with
  the workbench token set and theme (`workbench/web/src/wb/planning.css`, scoped `.wb .fc`; its chart reads the tokens,
  with the old literal colours as fallbacks). The public website renders `.fc` without `.wb` and is unchanged.
  Screenshots: `docs/forecast/evidence/design-2026-11-13/business-{desktop-light,desktop-dark,phone-light}-p5c.png`
  (no horizontal page overflow at 390 px, no console errors).

## 8. Item 12 (v9): calibrate as late as the data allows — pre-stated design, candidates and rule

Written and committed **before** any v9 development number existed. Development data only, never `--final`, no
product holdout. The product holdout is not used to choose anything in this section.

**Why a new evaluation.** v8 as issued today sizes the range from errors whose targets end at the selection/holdout
boundary (on the German product run: last calibration target 2024-07 for a forecast issued from data to 2026-08, about
24 months stale). Recalibrating on later errors cannot be scored on the holdout it used. The honest test is
**prequential**: at each development origin t, every candidate builds the range for horizon h only from errors whose
targets were published by t's cutoff (the harness availability rule `usable`: past origin < t and
target_available_at ≤ t + gap + 1 periods); the range is scored on the target at t + gap + h; then the origin rolls by
one period. No candidate ever sees the error it is scored on.

**Runs.** Thesis harness, new kind `calibration_v9` (module `experiments/conformal_v9.py`, `rq2_v9.py`), configs
`rq2_calibration_v9_de_manufacturing.json` and `rq2_calibration_v9_m4_monthly.json`; model AutoETS (as v8: the harness
has no ensemble), h 1/3/6/12, levels 50/80/90, nested from one score set (monotone), finite-sample quantile
ceil((n+1)L)/n, minimum 10 own scores per series (otherwise the series' point is undefined for that candidate and the
point is dropped from the like-for-like scored set for every candidate; the count is reported).
German: origins 2010-08 … 2023-07 (156), first 60 are warm-up (so the 24-period lag of `v8_issued` plus a 36-origin
window is available), scored origins 2015-08 … 2023-07 (96); targets ≤ 2024-08, the same development boundary as §3.
M4 monthly: the v8 subset (300 series, seed 20261112), 72 origins, warm-up 60, 12 scored, gap 0.

**Candidates (selectable).** Per (model, horizon, origin, series); "usable" as above; "window" = the most recent W
usable origins.

- `v8_issued` — **baseline**, v8 as the product issues it today: the v8 construction (per-series \|y − ŷ\|, weight
  0.5^(age/12 origins), window 36) but on the pool that was usable **24 periods earlier** (origin t − 24, its cutoff),
  i.e. the calibration ends where the 24-period product holdout begins.
- `latest_split` — per-series split conformal, unweighted, window 36, pool usable at t (latest origin whose h-step
  target is observed).
- `latest_recency` — the v8 construction on the pool usable at t (v8 without the 24-period staleness).
- `rolling_tuned` — per-series split conformal with window W ∈ {12, 24, 36}; W chosen at each origin t (per model and
  horizon) as the window with the lowest mean scaled 80 % interval score over all past ranges of that horizon whose
  targets are published by t's cutoff (inner prequential score; ties → longer window; before any feedback W = 36).
- `aci_tuned` — adaptive conformal inference (Gibbs & Candès 2021) per series and level on the per-series window-36
  score pool: α_{t} = α + γ · Σ(α − err_s) over the series' past intervals whose targets are published by t
  (delayed feedback); α_t ≤ 0 → the largest pool score (counted), α_t ≥ 1 → zero width (counted); γ ∈ {0.005, 0.01,
  0.02, 0.05} chosen at each origin by the same inner prequential 80 % interval score (ties → smaller γ; before any
  feedback γ = 0.005); the chosen γ is applied to all three levels.
- `vol_scaled` — per-series scores \|y − ŷ\| / σ(series, row origin), window 36, pool usable at t; range
  ŷ ± q · σ(series, t). σ is v8's local scale (mean \|y_t − y_{t−12}\| over the last 12 known months); when σ is
  undefined at t or the series has < 10 finite scaled scores, the `latest_split` radius is used (counted).

**References (reported, not selectable):** `native`; the fixed arms `rolling_w12`, `rolling_w24`, `aci_g0.005`,
`aci_g0.01`, `aci_g0.02`, `aci_g0.05`.

**Selection rule (fixed now; the band is not relaxed after seeing results).** Eligible: a selectable candidate whose
prequential 80 % coverage on the scored points (AutoETS, all horizons pooled) lies in **[0.77, 0.83] on BOTH**
development sets. Among eligible candidates choose the lowest mean over the two sets of is_s_80 (scaled interval /
Winkler score) relative to `v8_issued` on that set; ties (equal to 3 decimals) → the lower mean relative width_s_80.
If no candidate is eligible, this is stated and nothing ships as default (v8 stays). If `v8_issued` itself wins, v8
stays. The winner ships as interval policy v9 only if it is not `v8_issued`.

**Reported per candidate (both sets):** coverage at 50/80/90, mean scaled width, scaled interval score; by volatility
tercile; German only, by target window: `shock` 2020-03 … 2021-06, `recovery` 2021-07 … 2022-06 (the 12 months after
the shock ends), `calm` 2023-01 … 2024-08, and 80 % coverage per target month across the recovery window. Paired
block-bootstrap tests of is_s_80 vs `v8_issued` per horizon with the existing significance code (BH and Holm),
**exploratory** (no confirmatory claim).

## 9. Item 12 development evidence and the selection (kind `calibration_v9`, never `--final`)

Runs (`THESIS_DATA_DIR/runs`, code commit `b7e94db`; both `verify` passed):

| run | manifest | points per method (all models) | wall | peak RSS |
|---|---|---:|---:|---:|
| `rq2_calibration_v9_de_manufacturing-374089217c54` | 156 origins 2010-08 … 2023-07, 60 warm-up, 96 scored, h 1/3/6/12, gap 1 | 27,648 | 385.2 s | 1,017.2 MB |
| `rq2_calibration_v9_m4_monthly-41427668a6e0` | 300 series, 72 origins, 60 warm-up, 12 scored, gap 0 | 43,200 | 1,180.6 s | 2,655.8 MB |

No scored point was dropped for lack of a like-for-like range (`points_dropped_not_like_for_like` 0 on both).
AutoETS, all horizons, prequential scored points (9,216 German, 14,400 M4 per method; is_s = scaled interval /
Winkler score, lower is better):

| set | method | cov 50 | cov 80 | cov 90 | width_s 80 | is_s 80 | is_s 80 / v8_issued |
|---|---|---:|---:|---:|---:|---:|---:|
| German | v8_issued | 0.425 | 0.710 | 0.831 | 2.820 | 5.705 | 1.000 |
| German | latest_split | 0.456 | 0.737 | 0.864 | 3.013 | 5.416 | 0.949 |
| German | **latest_recency** | 0.491 | 0.788 | 0.907 | 3.436 | 5.338 | 0.936 |
| German | rolling_tuned | 0.466 | 0.742 | 0.866 | 3.083 | 5.437 | 0.953 |
| German | aci_tuned | 0.464 | 0.750 | 0.862 | 3.235 | 5.497 | 0.964 |
| German | vol_scaled | 0.548 | 0.819 | 0.910 | 4.628 | 6.290 | 1.103 |
| German | native | 0.446 | 0.706 | 0.807 | 2.735 | 5.602 | 0.982 |
| German | rolling_w12 | 0.517 | 0.813 | 0.890 | 3.817 | 5.496 | 0.963 |
| German | rolling_w24 | 0.484 | 0.746 | 0.881 | 3.102 | 5.411 | 0.948 |
| German | aci_g0.005 | 0.459 | 0.747 | 0.861 | 3.142 | 5.434 | 0.953 |
| German | aci_g0.01 | 0.464 | 0.754 | 0.867 | 3.275 | 5.478 | 0.960 |
| German | aci_g0.02 | 0.475 | 0.769 | 0.875 | 3.544 | 5.556 | 0.974 |
| German | aci_g0.05 | 0.502 | 0.790 | 0.881 | 3.931 | 5.720 | 1.003 |
| M4 | v8_issued | 0.599 | 0.855 | 0.938 | 2.699 | 3.651 | 1.000 |
| M4 | latest_split | 0.548 | 0.812 | 0.903 | 2.244 | 3.329 | 0.912 |
| M4 | **latest_recency** | 0.555 | 0.829 | 0.923 | 2.348 | 3.317 | 0.908 |
| M4 | rolling_tuned | 0.549 | 0.792 | 0.883 | 2.226 | 3.351 | 0.918 |
| M4 | aci_tuned | 0.485 | 0.772 | 0.872 | 2.202 | 3.458 | 0.947 |
| M4 | vol_scaled | 0.504 | 0.771 | 0.869 | 3.075 | 4.249 | 1.164 |
| M4 | native | 0.578 | 0.821 | 0.893 | 2.375 | 3.465 | 0.949 |
| M4 | rolling_w12 | 0.556 | 0.808 | 0.880 | 2.350 | 3.397 | 0.930 |
| M4 | rolling_w24 | 0.549 | 0.791 | 0.894 | 2.159 | 3.335 | 0.913 |
| M4 | aci_g0.005 | 0.529 | 0.803 | 0.892 | 2.235 | 3.330 | 0.912 |
| M4 | aci_g0.01 | 0.516 | 0.793 | 0.888 | 2.218 | 3.338 | 0.914 |
| M4 | aci_g0.02 | 0.494 | 0.779 | 0.879 | 2.214 | 3.386 | 0.927 |
| M4 | aci_g0.05 | 0.475 | 0.762 | 0.865 | 2.253 | 3.504 | 0.960 |

| set | regime | n | v8_issued | latest_split | latest_recency | rolling_tuned | aci_tuned | vol_scaled | native |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| German | shock | 1536 | 0.503 / 9.04 | 0.521 / 9.07 | 0.615 / 8.68 | 0.530 / 9.09 | 0.534 / 9.08 | 0.639 / 9.18 | 0.507 / 9.05 |
| German | recovery | 1152 | 0.538 / 8.56 | 0.671 / 7.65 | 0.751 / 7.35 | 0.676 / 7.70 | 0.697 / 7.54 | 0.863 / 8.29 | 0.561 / 8.36 |
| German | calm | 1296 | 0.777 / 6.29 | 0.853 / 5.59 | 0.882 / 5.76 | 0.874 / 5.74 | 0.906 / 6.21 | 0.914 / 8.91 | 0.667 / 5.87 |
| German | other | 5232 | 0.792 / 3.95 | 0.786 / 3.81 | 0.823 / 3.81 | 0.786 / 3.79 | 0.787 / 3.82 | 0.838 / 4.35 | 0.806 / 3.92 |
| German | low_vol | 3072 | 0.701 / 5.55 | 0.728 / 5.35 | 0.781 / 5.29 | 0.731 / 5.38 | 0.743 / 5.43 | 0.821 / 6.38 | 0.686 / 5.55 |
| German | mid_vol | 3072 | 0.669 / 6.18 | 0.708 / 5.70 | 0.769 / 5.53 | 0.718 / 5.74 | 0.721 / 5.82 | 0.818 / 6.58 | 0.677 / 6.06 |
| German | high_vol | 3072 | 0.760 / 5.38 | 0.775 / 5.19 | 0.813 / 5.19 | 0.777 / 5.19 | 0.786 / 5.24 | 0.818 / 5.91 | 0.755 / 5.20 |
| M4 | low_vol | 4800 | 0.848 / 2.62 | 0.807 / 2.24 | 0.822 / 2.25 | 0.780 / 2.31 | 0.755 / 2.37 | 0.741 / 3.48 | 0.787 / 2.58 |
| M4 | mid_vol | 4800 | 0.880 / 3.37 | 0.820 / 3.14 | 0.832 / 3.11 | 0.788 / 3.14 | 0.766 / 3.29 | 0.764 / 3.80 | 0.851 / 3.26 |
| M4 | high_vol | 4800 | 0.836 / 4.96 | 0.808 / 4.61 | 0.833 / 4.59 | 0.809 / 4.61 | 0.794 / 4.71 | 0.809 / 5.47 | 0.826 / 4.55 |

(cells: 80 % coverage / is_s_80; German `calm` = targets 2023-01 … 2024-08, `recovery` = 2021-07 … 2022-06; M4 dates are
rebased, so M4 has terciles only.)

**Applying §8** (`python -m forecast_worker.experiments.select_v9 <German run> <M4 run>`): eligible on both sets
(80 % coverage in [0.77, 0.83]): `latest_recency` (0.788 / 0.829) and `vol_scaled` (0.819 / 0.771). Mean relative
is_s_80: `latest_recency` **0.922**, `vol_scaled` 1.133. **Selected: `latest_recency`**, which is not `v8_issued`,
so it ships as interval policy v9. Not eligible: `v8_issued` (0.710 / 0.855 — under-covers German, over-covers M4),
`latest_split` (0.737), `rolling_tuned` (0.742), `aci_tuned` (0.750). The band was not changed after the results.

**What this shows and does not show.**
- v9 is the v8 construction with **fresher errors**, not a new estimator. Over the development period the 24-period
  staleness of v8-as-issued costs 7.8 % of interval score on average (German 0.936, M4 0.908 of `v8_issued`) and moves
  80 % coverage into the band on both sets. Mean width relative to `v8_issued`: German 1.218 (wider), M4 0.870
  (narrower) — fresher errors make ranges follow the regime **in both directions**; they are not uniformly narrower.
- Shock and recovery: every candidate still under-covers the 2020-03 … 2021-06 shock (v9 0.615 vs v8_issued 0.503).
  In the 12 months after the shock v9 recovers faster (0.751 vs 0.538; 80 % coverage per target month 2021-07 … 2022-06,
  v9 / v8_issued: 0.82/0.60, 0.93/0.70, 0.79/0.56, 0.82/0.68, 0.82/0.53, 0.79/0.57, 0.89/0.71, 0.76/0.51, 0.39/0.26,
  0.81/0.59, 0.50/0.25, 0.69/0.49 — the dips are the 2022 energy shock).
- Calm 2023-01 … 2024-08 targets: v9 **over-covers** (0.882; v8_issued 0.777): a 36-origin window with half-life 12 still
  carries 2022 errors into 2023–24. "Calibrate later" fixes staleness, not the memory of the window itself.
- Paired block-bootstrap tests of is_s_80, v9 vs `v8_issued` (exploratory, BH across the family of 5 candidates × 4
  horizons per set): M4 v9 better at h 1/3/6 (mean differences −0.140, −0.253, −0.416), h 12 not distinguishable
  (degenerate interval, 12 scored origins); German not distinguishable at any horizon after BH (mean differences
  −0.141, −0.183, −0.437, −0.707; the raw bootstrap intervals exclude 0 at h 1/6/12).
- `rolling_tuned` chose W 36 / 24 / 12 in 756 / 678 / 360 German (model, horizon, origin) cells; `aci_tuned` chose
  γ 0.005 most often (1,050 of 1,794). Neither beat plain recency weighting on the fresh pool.
- Limits as §6: AutoETS stands in for the ETS + Theta + CES ensemble; 12 scored M4 origins; the German development set
  shares history with the product calibration block (not the product holdout).

## 10. Interval policy v9 in the product, and the end-to-end German run

**What v9 does** (`forecast_worker/calibration.py`, policy record `POLICY_V9`, default; `evaluate.py`, `operate.py`):
1. The holdout test is unchanged: the radius frozen before the holdout (v8 construction) is checked once on the
   untouched holdout and kept in the report as `holdout_audit`.
2. After that test, the evaluation forecasts every later origin whose 1-step target is published (German run: 35 more
   origins, 2023-08 … 2026-06) and builds the **prequential record**: at each of the calibration and later origins the
   recency-weighted per-series range is made only from errors whose targets were published by that origin, then scored
   on its target (`prequential_ranges.csv`). The per-horizon and per-series exact tests of v8 run on this record, with
   the design effect of its own (origin, horizon) cross-sections; Holm across horizons / series. The report's top-level
   `status`, `by_horizon`, `by_level`, `series_flags` are this record (`record: "prequential"`, `summary.text`
   "held N% of M past targets, nominal 80%"). The status words are the engine's existing ones.
3. **Issue-time radii** (`issue_calibration`, hash-checked against the frozen contract): per series and horizon the v8
   construction on the 36 most recent origins whose targets are published at the end of the data — holdout-period
   errors included. Issued rows carry `range_record`, `record_coverage_pct`, `record_n`; `validation_scope` is
   `pooled leaf` only when the record's horizon is not rejected and the series is not flagged.
4. v8, v7 and v6 contracts replay byte-identically (`test_item12_policy_v9.py` pins the v8 contract and audit hashes
   computed with the pre-v9 code; the v7/v6 pins are unchanged).

**End-to-end run** (local throwaway engine and database, keys removed, the public sample path: profile → mapping →
evaluate → approve → issue twice → business; project `fp_a761576d053f7fdb`, evaluate `fj_21f3c5f70ea406b1` 312.2 s,
issues `fj_9511bab421406a87` / `fj_be575a71896856fc` byte-identical, business `fj_a949432cf3bbfaf6`). Same selection as
before (`combo`, ETS + Theta + CES). A first full run (`fj_7c5c7ab51782e58a`) produced the byte-identical
`uncertainty_report.json` (sha256 `cc48038e…`); its business job failed on an `operate.py` variable clash, fixed in
`f6ad2b2` before this run.

| | v8 (recording of P5c) | v9 (this run) |
|---|---:|---:|
| issued mean width, 288 leaf rows, 80 % | 32.944 | **24.776 (−24.8 %)** |
| issued mean width, 50 % / 90 % | 18.536 / 44.076 | 11.661 / 36.011 |
| verdict shown | holdout test: 94.3 % of 576, "not rejected (weak test)" | out-of-sample record: held 89.0 % of 14,088 past targets, nominal 80 % |
| scope of the 288 leaf rows | 288 `pooled leaf` | 288 `not validated` |

The out-of-sample record (60 forecast dates, targets 2021-09 … 2026-08, n_eff 5,095.7 at design effect 2.76): 80 %
coverage by horizon 87.6, 87.0, 86.1, 86.1, 87.3, 89.7, 89.2, 89.5, 90.9, 91.9, 92.9, 93.9 % — **over-covers, rejected
on all 12 horizons** (Holm p ≤ 0.0013); 50 % → 62.9 %, 90 % → 95.7 %; 16 of 24 series flagged. The holdout audit of the
pre-holdout radius is unchanged (94.271 % of 576).

**Reading.** v9 makes the issued German ranges about a quarter narrower, because they now learn from the calm
2024–26 errors. But its own out-of-sample record says the procedure has still been too wide here: held 89.0 % of 14,088
past targets against a nominal 80 %. The record is a much stronger test than the 2-origin holdout (thousands of points
instead of about 12 effective per horizon), so the product now says **not validated (over-covers)** where v8 said "not
rejected (weak test)". Caveat on that strength: the design effect counts the correlation within each cross-section, not
the serial correlation between consecutive forecast dates, so the p-values are optimistic; the direction (over-coverage on
every horizon over five years) is not in doubt. The narrower issued ranges are not themselves validated: their record
starts only when the next actuals arrive.
