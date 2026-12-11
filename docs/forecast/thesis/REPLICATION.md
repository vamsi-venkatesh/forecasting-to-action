# Replication package

How to rebuild the environment, obtain the data, run every development and final experiment, and check a result
against the committed numbers. Written 2026-11-13 (P6). Entry point: `tools/thesis_replicate.sh` (`list`, `run`,
`run-final`, `verify`, `verify-all`, `test`). What may go into the public repository is in `PUBLIC_REPO_MANIFEST.md`.

## 1. Environment

- Python **3.12.13**; every run's `manifest.json` records the Python and package versions it actually used
  (`environment`).
- `requirements.txt` pins the direct dependencies (numpy 2.5.3, pandas 2.3.3, scipy 1.18.1, pyarrow
  25.0.1, statsforecast 2.1.1, mlforecast 1.1.0, utilsforecast 0.2.17, lightgbm 4.7.0, scikit-learn 1.9.1,
  chronos-forecasting 2.0.1, torch 2.14.1, transformers 4.57.6, huggingface-hub 0.36.2, pytest 9.1.1) and, since P6,
  the rest of the worker venv the final runs used (69 distributions in all; checked against
  `importlib.metadata` of that venv on 2026-11-13: every pin equals the installed version).
  ```
  python3.12 -m venv .venv-thesis && .venv-thesis/bin/pip install -r requirements.txt
  export THESIS_PYTHON=$PWD/.venv-thesis/bin/python THESIS_DATA_DIR=<a data directory>
  ```
- Hardware of every committed run: Apple M4 (10 cores), 16 GB RAM, macOS 26.3.1, CPU only. Models are fitted
  single-threaded inside each worker process (`n_jobs`/`workers` in the configs).

## 2. Data (outside git; checksums in git)

Every loader re-hashes every file it reads and **refuses** a changed file (R11); every run manifest lists the sha256 of
every input, so `verify` also re-checks the data. Put the files under `THESIS_DATA_DIR` at the paths below.

| dataset | where it comes from | files and sha256 (in git) | licence (as far as verified) |
|---|---|---|---|
| M4 monthly | `https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/` `Train/Monthly-train.csv`, `Test/Monthly-test.csv`, `M4-info.csv` → `m4/raw/` | `datasets.M4_FILES` | **not verified**: no licence file in the repository; published by the M4 organisers for research (cite Makridakis, Spiliotis & Assimakopoulos 2020, IJF 36(1)) |
| M4 dev pool | `m4/dev-pool.json`: the 13,064 monthly IDs left after excluding the sealed calibration study (512) and earlier-used IDs (1,551). **Not downloadable**: it is a project file; it must be shipped with the package (IDs only) | `datasets.M4_FILES` | derived ID list |
| M5 | `https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip` → `m5/raw/m5.zip` (extracted on first use to `m5/extracted/`) | `datasets.M5_FILES` | **not verified**: no licence file in the mirror; Kaggle "M5 Forecasting – Accuracy" competition rules apply and were not read in full |
| German manufacturing | Eurostat `sts_intv_m` (DE, NETTUR, NSA, I21, C10–C33); the product's in-repo copy `docs/forecast/example-files/70f76646…` (its name is its sha256) | in git | Eurostat re-use policy: free re-use with acknowledgement (Commission Decision 2011/833/EU) |
| US retail (ALFRED vintages) | `api.stlouisfed.org/fred/series/observations`, `output_type=1`, full real-time window, paged; 13 series (`rq1_sources.US_TARGETS`) → `us_retail_alfred/raw/` | `rq1_sources.SOURCES` | Census Bureau data (US public domain) via FRED; St. Louis Fed API terms of use. **Needs a free FRED API key the reader supplies** (`forecast_worker.fred.key()` reads it; it is never printed or stored) |
| US indicators | ALFRED `UMCSENT`, `UNRATE`, `INDPRO`, `CPIAUCNS` → `us_indicators_alfred/raw/` | `rq1_sources.SOURCES` | FRED terms; **UMCSENT is © University of Michigan** (reproduced by FRED; redistribution not verified) |
| German indicators | Bundesbank real-time database (no key) via `forecast_worker.bbkrt` → `de_indicators_bbkrt/` | `rq1_sources.SOURCES` | Bundesbank: free use with source citation (https://www.bundesbank.de/en/homepage/terms-of-use) |
| GDELT text | GDELT DOC 2.0 timelines (no key) via `forecast_worker.gdelt` → `gdelt_themes/` | `rq1_sources.SOURCES` | GDELT Project: free unrestricted use with citation (as stated in `gdelt.LICENSE`; the GDELT page itself not re-read in P6) |
| Chronos-2 weights | `amazon/chronos-2` revision `29ec3766d36d6f73f0696f85560a422f50e8498c` → `models/chronos-2/` | `model.safetensors` sha256 `ddcda3c7…ba4f42` (`rq2.CHRONOS`) | Apache-2.0 (model card metadata) |
| Chronos-Bolt-Small | the product's installed copy `<venv>/share/models/chronos-bolt-small` | sha256 `06a6a19b…a21dd` | Apache-2.0 |

Re-downloading the external sources (network, once): `rq1_data.fetch_alfred(series, name, purpose)`,
`rq1_data.fetch_bbkrt(identifiers, name, purpose)`, `rq1_data.fetch_gdelt(themes, name, purpose)`, each writing a
`manifest.json` (URL without key, time, sha256, licence). **Caution:** ALFRED gains vintages and GDELT is a live index,
so a later download has different bytes; the loaders will then refuse the files (checksum) by design. Exact
replication of the RQ1 numbers needs the cached files of 2026-11-13; a fresh download is a new data set (change the
checksums in `rq1_sources.py` and say so). M4, M5 and the German file are static.

## 3. One command per experiment

`tools/thesis_replicate.sh list` prints every config. Development runs never open a reserved period (the harness
refuses any target in it); final runs open it once.

| RQ | development | final (opens the reserved block; see FINAL_PLAN.md) |
|---|---|---|
| P0 smoke | `run smoke_m4_monthly`, `run smoke_de_manufacturing` | — |
| RQ1 | `run rq1_indicators_de`, `run rq1_indicators_us`, `run rq1_text_us` (`run rq1_text_de` is refused by design: German text features undefined) | `run-final final_rq1_indicators_de --allow-final`, `… final_rq1_indicators_us …`, `… final_rq1_text_us …` |
| RQ2 | `run rq2_calibration_m4_monthly`, `rq2_calibration_de_manufacturing`, `rq2_hierarchy_m5`, `rq2_inner_validation`, `rq2_foundation`; post-hoc `rq2_calibration_v8_*`, `rq2_calibration_v9_*` (selection: `python -m forecast_worker.experiments.select_v9 <German run> <M4 run>`) | `final_rq2_calibration_m4_monthly`, `final_rq2_calibration_de_manufacturing`, `final_rq2_hierarchy_m5`, `final_rq2_inner_validation`, `final_rq2_foundation`; exploratory `final_rq2_calibration_v8_*`, `final_rq2_calibration_v9_*`; robustness `final_rq2_calibration_m4_monthly_n1000` |
| RQ3 | `run rq3_inventory_m5`, `rq3_windows_m5`, `rq3_capacity_m5`, `rq3_constrained_m5`, `rq3_chronos_m5` (≈ 41 min) | `final_rq3_inventory_m5`; exploratory `final_rq3_capacity_m5`, `final_rq3_constrained_m5` |
| P6 analysis | `python docs/forecast/thesis/final_analysis.py direction|series|reference …` (reads run directories only) | |

`run-final` refuses without `--allow-final`, and refuses when `FINAL_EVALUATION_OPENINGS.jsonl` already records an
opening of that experiment unless `--second-opening` is given (a second opening must be reported as such). In this
project every final config has been opened exactly once (`FINAL_LEDGER.md`); a replicator with their own data
directory starts with an empty ledger.

Tests: `tools/thesis_replicate.sh test` (worker suite: 319 passed, 11 skipped on 2026-11-13 after P6; most tests use
synthetic data only).

## 4. How `verify` works, and expected hashes

Each run directory holds `resolved_config.json`, the outputs (`forecasts.parquet`, `metrics.csv`, kind-specific
`comparisons.csv`, `results.json`, …), `manifest.json` (sha256 of every output and every input file, package versions,
git commit and whether `forecast_worker` was dirty, start time, wall time, peak RSS; for a final run also
`final_evaluation_opened.json` and its sha256) and `manifest.sha256`. `python -m forecast_worker.experiments verify
<dir>` re-hashes the manifest against `manifest.sha256`, every output against the manifest and every input file
against the manifest; any difference is printed and the exit code is 1.

Expected output hashes for every run cited in the result documents: `expected_outputs.json` (run directory →
config sha256, output file → sha256, excluding `manifest.json`, whose timings differ on every run). A rerun of the
same config on the same package versions should reproduce those file hashes exactly (see §5). Across other platforms
or package versions, `metrics.csv` and `comparisons.csv` values are the thing to compare; parquet bytes may differ.

## 5. Determinism and known non-determinism

Expected: none. Evidence: every development kind used in the thesis was run twice from the same config into
`<dir>-rerun` and all outputs were byte-identical (`cmp`): P0 smoke (PROTOCOL §10), RQ2 hierarchy and foundation
(RESULTS_RQ2 header), RQ3 inventory, windows, capacity, constrained (RESULTS_RQ3/3B), RQ1 indicators DE/US and text US
(RESULTS_RQ1 §7), RQ4 reports, faults and the four AI replays (RESULTS_RQ4), German v8 (RANGE_CALIBRATION §7). P6:
`rq1_text_us` rerun after the rq1 fix, byte-identical to the original. The calibration kinds for M4 and the inner
validation were not rerun as a whole; their code paths share the seeded bootstrap and the deterministic StatsForecast /
LightGBM fits of the rerun kinds. Final runs were **not** rerun (a rerun would be a second opening of the reserved
period); their determinism rests on the development evidence above. Timings and peak RSS are only in the manifest.

## 6. Runtimes (this machine, from the manifests)

Development: RQ1 DE 1,090 s, US 302 s, text 64 s; RQ2 M4 calibration 1,139 s, German 786 s, M5 hierarchy 129 s, inner
validation 876 s, foundation 208 s (the first four ran concurrently); RQ3 inventory 43 s, windows 153 s, capacity 155 s,
constrained 187 s, Chronos-2 2,489 s; RQ4 reports 6 s, faults 329 s; v8 375 / 710 s; v9 385 / 1,181 s. Final: see the
`wall s` column of `FINAL_LEDGER.md`. Peak memory: M5 kinds 2.0–2.6 GB (main process; the M5 hierarchy's footprint
with workers 3.2 GB).
