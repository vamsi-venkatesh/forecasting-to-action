# RQ1 development results (package P2): external information under real publication delay

Status: 2026-11-13. Development periods only; **no `--final` run** (the ledger `FINAL_EVALUATION_OPENINGS.jsonl` still
does not exist). Rules: PROTOCOL.md §1.4 (data loaded), §13 (pre-registration, written before any forecast, committed in `d410cea`
before any full RQ1 run; two 2-origin scratch probes preceded the commit, §2). Every number below is copied from the named run directory under
`THESIS_DATA_DIR/runs/` (`metrics.csv`, `comparisons.csv`, `results.json`, `manifest.json`).

**Research question 1.** Does external information (economic indicators, news text) improve forecasts over history
alone when only what was published at the forecast cutoff is used?

**Short answer on the development data.** No. On the German manufacturing set, adding the Bundesbank real-time
indicators to the tuned LightGBM made it **worse at every horizon, significantly** (confirmatory, Holm). On the US
retail set the difference was not distinguishable at any horizon. No indicator set passes the pre-registered placebo rule
on either set (LightGBM real-time is worse than most of its own placebos on both). The leaky oracle (final revised values, no delay) did not beat history either, so there is
no "apparent gain that disappears under real timing" to report here: there was no gain to begin with.
Text (GDELT news volume and tone) did not help on the US set (confirmatory, not distinguishable at any horizon); on
the German set the text track **could not be run**: GDELT's German-language coverage of the pre-stated phrases is
too thin (zero matching articles in about half of the months) and three of the six German downloads gave no data (§6).

## 1. Data actually obtained

| Source | Series | Vintages | Span | Licence | Cached at (`THESIS_DATA_DIR/`) |
|---|---|---|---|---|---|
| ALFRED (FRED key worked) | 13 US advance retail NSA targets: RSAFSNA, RSXFSN, RSMVPDN, RSFHFSN, RSEASN, RSDBSN, RSHPCSN, RSGASSN, RSCCASN, RSSGHBMSN, RSGMSN, RSNSRN, RSFSDPN | RSAFSNA 325 (2001-06-13 … 2026-10-15); others 170 (2013-05-13 … 2026-10-15) | 1992-01 … 2026-09 | Census (US public domain) via FRED; St. Louis Fed API terms | `us_retail_alfred/` |
| ALFRED | UMCSENT, UNRATE, INDPRO, CPIAUCNS | 338 / 801 / 1,224 / 933 | from 1952 / 1948 / 1919 / 1913 to 2026-09/10 | FRED terms; UMCSENT © University of Michigan | `us_indicators_alfred/` |
| Bundesbank real-time database | orders industry, domestic, foreign; production excl. construction | 305 / 305 / 305 / 324 | 2000-01 … 2026-09 | Bundesbank: free use with source citation | `de_indicators_bbkrt/` |
| GDELT DOC 2.0 (no key) | US: "retail sales", "consumer spending", "layoffs" (volume + tone each); DE: "Auftragseingang" (volume + tone), "Kurzarbeit" (tone only); "Lieferengpässe": none | one snapshot (no vintages) | 2017-01 … 2026-10 (118 months) | GDELT Project: free use with citation | `gdelt_themes/` |

Each folder holds the raw responses and a `manifest.json` (URL without key, retrieval time, sha256, licence); the
checksums are also in git (`experiments/rq1_sources.py`) and every run re-hashes the files (`verify`). Runs read only
the cache. Full paging was exercised (INDPRO came in 2 pages). `RSBMGESN` (building materials) was requested and the
request failed (the id was not accepted; the cause was not investigated further); it was dropped. No ifo-type survey was used (not in BBKRT; ifo data are licensed).

## 2. Design as run (PROTOCOL §13)

Direct pooled models, one per horizon, target z = log(y_{t+gap+h} / y_t). History features: log ratios to y_t at lags
1–12, the target month's two seasonal analogues (one and two years before the target month that are already known),
the target month. External features per indicator: 1-, 3- and 12-month log change at the latest month published by
the cutoff, and its age. Every variant is trained on the same rows; LightGBM's parameter set is chosen per origin ×
horizon × variant on the last 12 label months inside the training rows; ARX = ridge (alpha 1). MASE uses the
seasonal (m = 12) scale of the target history known at the cutoff; skill is against seasonal naive on the same points.

Two changes after the pre-registration text was written and before it was committed and any full run started,
both from 2-origin scratch probes (not kept), disclosed here: (1) the US probe was refused by `check_gap` (a measured
first-release lag of 46 days), so the US gap became 2 and its origins moved one month earlier; (2) the US probe showed
the models far behind seasonal naive; the cause was in the feature set: with lags 1, 2, 3, 6, 11, 12 the month one
year before the target (lag 10 for h = 1, gap 1) was not a feature. The lags became 1–12 plus the two seasonal
analogues for every variant alike. External features, variants, tests and the German origins were not changed.

## 3. Indicator ablation

Cells: MASE / scaled bias (+ = over-forecast) / skill vs seasonal naive, on identical points.

**German manufacturing** — run `rq1_indicators_de-12b76bc3a4e0`: 24 divisions, 58 origins 2010-04 … 2024-07 every
3 months, gap 1, 5,568 points per method (1,392 per horizon), pseudo-origins 2002-01 … 2024-07 (271).

| method | h1 | h3 | h6 | h12 | all |
|---|---:|---:|---:|---:|---:|
| LightGBM history | 0.832 / −0.102 / +0.285 | 0.897 / −0.014 / +0.242 | 1.030 / −0.027 / +0.123 | 1.259 / −0.087 / +0.247 | 1.005 / −0.057 / +0.227 |
| LightGBM + indicators real-time | 0.975 / −0.303 / +0.163 | 1.054 / −0.315 / +0.109 | 1.162 / −0.349 / +0.011 | 1.446 / −0.409 / +0.136 | 1.159 / −0.344 / +0.107 |
| LightGBM + indicators leaky oracle | 0.900 / −0.282 / +0.227 | 0.934 / −0.181 / +0.211 | 1.049 / −0.218 / +0.107 | 1.311 / −0.399 / +0.217 | 1.048 / −0.270 / +0.193 |
| ARX history | 0.914 / −0.067 / +0.214 | 0.925 / −0.143 / +0.219 | 1.029 / −0.147 / +0.124 | 1.318 / −0.273 / +0.213 | 1.046 / −0.158 / +0.194 |
| ARX + real-time | 0.901 / −0.115 / +0.226 | 0.965 / −0.181 / +0.184 | 1.063 / −0.202 / +0.095 | 1.346 / −0.346 / +0.196 | 1.069 / −0.211 / +0.177 |
| ARX + oracle | 0.937 / −0.136 / +0.195 | 0.950 / −0.181 / +0.197 | 1.108 / −0.139 / +0.057 | 1.375 / −0.265 / +0.178 | 1.092 / −0.180 / +0.159 |
| seasonal naive | 1.164 / −0.284 / 0 | 1.183 / −0.318 / 0 | 1.175 / −0.292 / 0 | 1.673 / −0.578 / 0 | 1.299 / −0.368 / 0 |

Confirmatory (PROTOCOL §13.4; d = loss(real-time) − loss(history), negative favours real-time; Holm over 4):

| h | mean diff | 95% block-bootstrap CI | DM-HLN p | Holm p | verdict |
|---:|---:|---|---:|---:|---|
| 1 | +0.143 | [+0.050, +0.256] | 0.0103 | 0.031 | **history better** |
| 3 | +0.158 | [+0.060, +0.263] | 0.00331 | 0.0133 | **history better** |
| 6 | +0.132 | [+0.047, +0.233] | 0.0112 | 0.031 | **history better** |
| 12 | +0.187 | [+0.056, +0.331] | 0.0275 | 0.031 | **history better** |

Exploratory (BH over the run's 276 exploratory comparisons): ARX real-time vs ARX history: not distinguishable at any
horizon (diff −0.013, +0.041, +0.034, +0.028). LightGBM oracle vs LightGBM real-time: oracle lower at every horizon
(−0.075, −0.120, −0.113, −0.135; intervals exclude 0 at h 3, 6, 12) but BH-adjusted p 0.08–0.52, so not
distinguishable. LightGBM oracle vs history: not distinguishable (+0.068, +0.037, +0.018, +0.052). ARX oracle vs ARX
history: not distinguishable.

Reading: the indicators carry no usable signal for these 24 turnover series beyond their own history, even with the
leak (oracle). The real-time LightGBM is the worst of the three LightGBM variants and also loses to its placebos
(§4) in 8 of 10 placebo draws overall, so the most plausible reading is overfitting to 16 extra noisy features
rather than harmful information (an interpretation, not tested here). The ridge ARX, which shrinks, is not hurt.

**US retail** — run `rq1_indicators_us-290aca325f13`: 13 series, 35 origins 2016-01 … 2024-07 every 3 months, gap 2,
1,820 points per method (455 per horizon), pseudo-origins 2013-06 … 2024-07 (134).

| method | h1 | h3 | h6 | h12 | all |
|---|---:|---:|---:|---:|---:|
| LightGBM history | 2.048 / +0.452 / −0.002 | 2.271 / +0.391 / −0.090 | 2.432 / +0.497 / −0.134 | 2.924 / +0.151 / +0.040 | 2.419 / +0.373 / −0.039 |
| LightGBM + real-time | 1.987 / +0.566 / +0.028 | 2.266 / +0.292 / −0.088 | 2.648 / +0.175 / −0.235 | 3.240 / +0.372 / −0.064 | 2.535 / +0.351 / −0.089 |
| LightGBM + oracle | 1.963 / +0.754 / +0.040 | 2.228 / +0.371 / −0.070 | 2.539 / +0.593 / −0.184 | 3.351 / −0.245 / −0.101 | 2.520 / +0.368 / −0.082 |
| ARX history | 2.301 / +0.182 / −0.126 | 2.493 / +0.502 / −0.197 | 2.613 / +0.526 / −0.219 | 4.603 / +2.011 / −0.512 | 3.002 / +0.805 / −0.289 |
| ARX + real-time | 2.854 / +0.420 / −0.396 | 3.002 / +0.832 / −0.441 | 3.686 / −0.382 / −0.719 | 6.603 / +2.251 / −1.169 | 4.036 / +0.780 / −0.733 |
| ARX + oracle | 2.393 / +0.640 / −0.171 | 2.907 / +0.945 / −0.396 | 3.358 / +0.572 / −0.566 | 5.932 / +2.307 / −0.949 | 3.647 / +1.116 / −0.566 |
| seasonal naive | 2.044 / −0.283 / 0 | 2.083 / −0.094 / 0 | 2.144 / −0.070 / 0 | 3.044 / −1.299 / 0 | 2.329 / −0.436 / 0 |

Confirmatory (Holm over 4): h1 diff −0.061 [−0.283, +0.152], DM p 0.586, Holm 1; h3 −0.006 [−0.111, +0.086], p 0.91,
Holm 1; h6 +0.216 [−0.026, +0.561], p 0.261, Holm 0.791; h12 +0.316 [−0.028, +0.658], p 0.198, Holm 0.791 — **not
distinguishable at any horizon**. Exploratory: every oracle comparison and every ARX comparison not distinguishable
after BH (ARX real-time is numerically much worse than ARX history: +0.553 … +2.001).

Reading: on US retail no model in this design beats seasonal naive overall (LightGBM history skill −0.039, the best
is h12 +0.040). MASE values near 2 are partly a scale effect: the seasonal scale is the mean absolute yearly change
over the whole history since 1992, when levels were much lower, so out-of-sample absolute errors in 2016–2025 are
large relative to it; comparisons on identical points are unaffected. The period includes the 2020–2022 swings.

## 4. Negative controls (placebo and shuffled indicators)

Placebo = Gaussian random walk in logs with the real indicator's monthly step s.d., 10 draws; shuffled = the real
final monthly log changes in random order, 5 draws; both published on the real first-release dates (PROTOCOL §13.3).
"#draws ≤ real" counts draws whose MASE is at or below the real-time variant's; empirical p = (1 + that count)/(draws + 1).

| set | model | control | h | MASE real-time | MASE history | draws min / median / max | #draws < history | #draws ≤ real | emp. p |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| DE | LightGBM | placebo | all | 1.159 | 1.005 | 1.080 / 1.119 / 1.235 | 0 / 10 | 8 | 0.818 |
| DE | LightGBM | shuffled | all | 1.159 | 1.005 | 1.091 / 1.123 / 1.195 | 0 / 5 | 3 | 0.667 |
| DE | ARX | placebo | all | 1.069 | 1.046 | 1.061 / 1.117 / 1.212 | 0 / 10 | 1 | 0.182 |
| DE | ARX | shuffled | all | 1.069 | 1.046 | 1.068 / 1.142 / 1.176 | 0 / 5 | 1 | 0.333 |
| US | LightGBM | placebo | all | 2.535 | 2.419 | 2.290 / 2.390 / 2.451 | 9 / 10 | 10 | 1.000 |
| US | LightGBM | shuffled | all | 2.535 | 2.419 | 2.328 / 2.348 / 2.498 | 3 / 5 | 5 | 1.000 |
| US | ARX | placebo | all | 4.036 | 3.002 | 3.149 / 3.258 / 3.485 | 0 / 10 | 10 | 1.000 |
| US | ARX | shuffled | all | 4.036 | 3.002 | 3.176 / 3.181 / 3.786 | 0 / 5 | 5 | 1.000 |

Per horizon (in `results.json` → `placebo_summary`): on the German set LightGBM real-time beats at most 4 of 10 placebos
at any horizon (h12: 6 of 10 placebos at or below it); ARX real-time beats all 10 placebos at h1 and h6 (emp. p
0.091) but is not better than ARX history there (§3). On the US set LightGBM real-time beats 5 of 10 placebos at h1
and 6 at h3, none at h6 and h12.

**Placebo rule (§13.4): no indicator set "works"** — condition (i), a confirmatory win over history, fails on both sets.

Chance-win rate. Paired tests of each control draw against history (exploratory, BH): German set, LightGBM 0 of 60
draw × horizon tests favour a control and 15 favour history; ARX 0 of 60 favour a control, 2 favour history. US set,
LightGBM 1 of 60 favours a control (`lgbm:placebo1`), ARX 0 of 60. Real-time vs each draw: 0 of 60 tests distinguish
them in any of the four model × set cells. Numerically (no test), US LightGBM placebos had a lower pooled MASE than
history in 9 of 10 draws — so a "gain" of the size an indicator would need to show here is produced by random walks
most of the time, which is exactly why the protocol requires the placebo comparison.

## 5. Shock window 2020-03 … 2021-06 (targets in the window)

Same runs, points whose target month lies in the window (DE 504 points per method, 126 per horizon; US 299). All
exploratory (BH within each run).

| set | method | h1 | h3 | h6 | h12 | all |
|---|---|---:|---:|---:|---:|---:|
| DE | LightGBM history | 1.295 | 1.760 | 1.904 | 1.944 | 1.705 |
| DE | LightGBM real-time | 1.966 | 1.959 | 2.112 | 1.948 | 1.995 |
| DE | LightGBM oracle | 1.316 | 2.038 | 2.050 | 1.951 | 1.814 |
| DE | ARX history | 1.369 | 1.738 | 1.838 | 1.985 | 1.715 |
| DE | ARX real-time | 1.246 | 1.647 | 1.999 | 2.046 | 1.711 |
| DE | ARX oracle | 1.590 | 1.897 | 2.723 | 2.431 | 2.133 |
| DE | seasonal naive | 1.534 | 2.043 | 2.050 | 2.019 | 1.894 |
| US | LightGBM history | 5.096 | 5.300 | 5.364 | 5.450 | 5.312 |
| US | LightGBM real-time | 4.864 | 5.291 | 6.459 | 5.366 | 5.522 |
| US | LightGBM oracle | 4.934 | 5.007 | 5.277 | 5.368 | 5.156 |
| US | ARX history | 6.198 | 4.982 | 5.025 | 5.403 | 5.367 |
| US | ARX real-time | 8.202 | 7.375 | 8.117 | 5.450 | 7.246 |
| US | seasonal naive | 5.802 | 4.466 | 4.563 | 4.790 | 4.866 |

Every shock-window comparison (real-time vs history and oracle vs history, both models, 4 horizons, both sets) is
**not distinguishable** after BH. Largest numerical gains for real-time: German ARX h1 (−0.123, interval
[−0.236, −0.002], BH p 0.326) and US LightGBM h1 (−0.233 [−0.612, +0.180]). German LightGBM real-time h1 is worse
(+0.671 [+0.131, +1.424], BH p 0.351). The window holds 16 target months, so these intervals are wide; the shock is
where external information is most plausible, and it does not show a reliable gain here either.

## 6. Text / news track (GDELT)

**What was obtained.** GDELT throttled heavily: 4 download passes on 2026-11-13 02:46–03:45 UTC with the module's own
rate limit plus 20–60 s pauses (23 logged retry attempts: HTTP 429 three times in a row, socket timeouts, read
timeouts). Final: all three US themes (volume and tone, 118 months each); "Auftragseingang" volume and tone;
"Kurzarbeit" tone only (its volume request was rate-limited or timed out on all 4 passes); "Lieferengpässe" returned an
empty timeline for both volume and tone (GDELT has no match for that phrase with `sourcelang:german`; the spelling
was not changed after the fact). Nothing synthetic was substituted.

**German set: not run.** In the development months (before 2025-09, 104 months) "Auftragseingang" volume is 0 in 54
months (median 0.0 matches per million) and its tone is 0 — i.e. no article — in 54; "Kurzarbeit" tone is 0 in 61. The
pre-registered volume feature needs 13 consecutive non-zero months, so it is undefined at every pseudo-origin, and
the run `rq1_text_de` refuses: "no pseudo-origin has every variant's features" (the refusal is tested). A tone-only
German variant was not run because a tone of 0 for a month without articles is not a measurement, and the change
would be decided after seeing the data.

**US set** — run `rq1_text_us-a9bfdebfbe4a`: 13 series, 19 origins 2020-01 … 2024-07 every 3 months, gap 2, 988 points
per method (247 per horizon), pseudo-origins 2018-01 … 2024-07 (79; GDELT starts 2017-01 and the volume feature needs
12 prior months). The sample is short and contains the 2020–2022 swings, so every model here is behind seasonal naive.

| method | h1 | h3 | h6 | h12 | all |
|---|---:|---:|---:|---:|---:|
| LightGBM history | 3.141 / +0.555 / −0.082 | 3.081 / −0.172 / −0.212 | 3.226 / −0.401 / −0.300 | 3.949 / −0.746 / −0.185 | 3.349 / −0.191 / −0.190 |
| LightGBM + indicators | 2.986 / +0.305 / −0.028 | 3.237 / −0.888 / −0.273 | 3.787 / −1.546 / −0.526 | 4.599 / −1.162 / −0.379 | 3.652 / −0.823 / −0.297 |
| LightGBM + indicators + text | 2.877 / +0.981 / +0.010 | 3.617 / −0.688 / −0.423 | 3.631 / −1.303 / −0.463 | 4.654 / −1.585 / −0.396 | 3.695 / −0.649 / −0.312 |
| ARX history | 3.619 / −0.015 / −0.246 | 3.764 / −0.229 / −0.481 | 3.965 / −0.394 / −0.597 | 21.372 / +16.985 / −5.411 | 8.180 / +4.087 / −1.905 |
| ARX + indicators | 5.415 / −0.740 / −0.864 | 28.382 / +23.382 / −10.165 | 12.189 / +1.975 / −3.911 | 27.512 / +21.147 / −7.252 | 18.374 / +11.441 / −5.526 |
| ARX + indicators + text | 5.536 / +0.701 / −0.906 | 8.200 / +1.962 / −2.226 | 7.709 / +0.058 / −2.106 | 20.247 / +10.215 / −5.073 | 10.423 / +3.234 / −2.702 |
| seasonal naive | 2.904 / −0.384 / 0 | 2.542 / −0.461 / 0 | 2.482 / −0.457 / 0 | 3.334 / −2.042 / 0 | 2.816 / −0.836 / 0 |

Confirmatory (LightGBM + indicators + text vs LightGBM + indicators, Holm over 4): h1 −0.110 [−0.516, +0.219], DM p
0.569; h3 +0.380 [−0.176, +1.078], p 0.297; h6 −0.156 [−0.394, +0.053], p 0.26; h12 +0.055 [−0.222, +0.593], p 0.874;
Holm p 1 for all — **not distinguishable**. Exploratory (BH over 64): every comparison not distinguishable, including
LightGBM + indicators vs history on this shorter sample (−0.155, +0.156, +0.561, +0.650). Text vs its 5 time-shuffled
draws (LightGBM, all horizons): real text MASE 3.695, shuffled 3.551 / 3.634 / 3.660 (min / median / max) — all 5
shuffled draws are at or below the real text (empirical p 1.0); 0 of 40 control comparisons are distinguishable.

The ARX rows on this sample are unstable (training from 2018 only, the 2020 collapse inside the training rows, a
weakly penalised linear extrapolation at h12; scaled bias up to +23). They are reported, not interpreted.

**Synthetic context fixture.** `forecast_worker/context/fixture.py` (synthetic, fictional messages) was **not run** in
P2; nothing in this file is a synthetic-text result.

## 7. Runs, runtimes, determinism

All runs: development periods only, no `--final`, models single-threaded inside 6 worker processes
(`params.workers`), machine as PROTOCOL §10. "Rerun" = the same config into `<dir>-rerun`; files compared with `cmp`.

| Run dir | Code | Wall time | Peak RSS | verify | Rerun |
|---|---|---:|---:|---|---|
| `rq1_indicators_de-12b76bc3a4e0` | `8792901`, clean | 1,089.5 s | 2,254.0 MB | passed | `-rerun` 1,127.7 s; forecasts, metrics, comparisons, results, resolved config, skipped byte-identical; verify passed (its manifest says `dirty_forecast_worker: true` because `rq1_data.py`/`rq1.py` were edited for the GDELT fix while it ran; the running process had already loaded `8792901`) |
| `rq1_indicators_us-290aca325f13` | `8792901`, clean | 301.8 s | 1,922.6 MB | passed | `-rerun` 297.1 s; byte-identical; verify passed |
| `rq1_text_us-a9bfdebfbe4a` | `11e347f`, clean | 63.9 s | 598.8 MB | passed | `-rerun` 57.8 s (code `90ebd76`, which only adds the refusal); byte-identical; verify passed |
| `rq1_text_de` | `90ebd76` | — | — | — | refused before writing results (features undefined), §6 |

Each manifest lists every cached external file it read with its sha256 (`inputs`), so `verify` re-hashes the ALFRED,
BBKRT and GDELT raw files too. No run touches the network.

## 8. Limits and what is NOT shown

- **Development evidence only.** Models, features and settings may still change; none of this is a thesis result
  until a frozen `--final` run (PROTOCOL §7). The German reserved block was already seen in October 2026 (§1.3).
- **Power.** 58 (DE) and 35 (US) origins 3 months apart; the shock window has 16 target months; the text run 19
  origins. "Not distinguishable" is not evidence of equality.
- **One feature design.** Indicator features are log changes at the latest published month and its age; no
  indicator selection, no lag search, no factor model, no mixed-frequency (weekly/daily) data, no series id in the
  pooled model. A different design could extract signal these runs did not; it would need its own pre-registration.
- **German targets have no vintages** (Eurostat latest values, §1.3): only the indicators are real-time there; on
  the US set targets and indicators are both real-time and scored against the final vintage.
- **Vintage coverage.** ALFRED stores the components only from 2013-05-13, so US pseudo-origins start 2013-06 and
  earlier history enters as the 2013 vintage. BBKRT vintages start 2001-09 (orders) / 2000-03 (production).
- **ALFRED dates** are US calendar dates; +2 days is the conservative `fred.py` rule, not an exact release time.
- **GDELT is one snapshot**, not vintages; whether its monitored corpus or counts changed after the fact cannot be
  checked. German coverage of the chosen phrases is too sparse to use.
- **Controls** have no revisions (the real indicators do); placebo step s.d. is matched to the final values'.
- **Seasonal-analogue change** after a 2-origin probe (§2), disclosed; the probe results were not kept.
- **Not shown:** per-indicator effects, per-series DM tests, probabilistic (quantile) forecasts with external data,
  the synthetic context fixture, M4/M5 (no external data), any final-period number.
- **Earlier code found wanting (not changed, product code):** `fred.py::series_rows` — one request with
  `limit=10000` and no paging, and a silent fallback to `vintage: "assumed_lag"` when fewer than 96 vintage periods
  come back; `gdelt._get_once` does not catch socket timeouts (`URLError`), so a timeout ends a caller's loop
  with a traceback. The thesis loader routes around both.
