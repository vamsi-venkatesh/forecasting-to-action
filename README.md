# Forecasting-to-Action

Code, tests, protocols and result records of the M.Sc. thesis *From Market Signals to Business Decisions: An
AI-Enabled Forecasting and Decision-Support System* (Vamsi Venkatesh, University of Europe for Applied Sciences,
Potsdam, 2026).

The system forecasts business series (monthly, weekly, daily), tests whether an outside or planned signal makes those
forecasts better, puts a calibrated range around each forecast, and turns forecasts into orders or capacity whose cost
is simulated. Every experiment is one configuration file that produces one output folder with a hashed manifest, so a
result can be traced to its code, its inputs and its settings.

## What is original here

- **Timing rules for signals.** Every input row carries the time it became known (`available_at`). Training data and
  signal values are cut at the forecast date, and a configured gap shorter than the measured data lag is refused
  (`forecast_worker/baseline.py`: `check_gap`, `training_at`).
- **Backtest harness.** Rolling origins, a reserved final period per dataset that a development run cannot reach, a
  ledger of final openings, and `verify`, which re-hashes a run's outputs and inputs
  (`forecast_worker/experiments/harness.py`, `datasets.py`).
- **Signal tests.** Each signal is compared with the same model without it and with placebo controls (the signal shifted
  in time, exchanged between series or permuted within the month), using Diebold-Mariano (HLN) tests, block-bootstrap
  intervals and Holm or Benjamini-Hochberg correction (`forecast_worker/experiments/significance.py` and the `rq1_*`
  modules).
- **Interval logic.** Pooled scaled ranges, conformal variants and their calibration policies
  (`forecast_worker/intervals.py`, `calibration.py`, `experiments/conformal*.py`, `scale/fastcal.py`).
- **Ordering logic.** Weekly order-up-to ordering in whole cases with lead time, holding and lost-margin cost, and a
  quantile planning level chosen from cost (`forecast_worker/value.py`, `experiments/simulate.py`, `experiments/rq3*.py`).

## Headline results

Every number below is read from files in this repository.

| Test | Result | Source |
|---|---|---|
| Known-answer check on Dominick's store data: the retailer's price and deal plan added to LightGBM | Pooled scaled error 0.7854 → 0.5361, **−31.7 %** (95 % interval −36.8 % to −26.0 %), 1,797 series, 48 weeks; the placebo controls stay within 0.5 % of the model without the plan | `results/runs/rq1_dominicks-958f2a5a1120/comparisons.csv`, first data row; `metrics.csv`, rows `pooled,all` |
| Ordering cost with the same plan on Dominick's: simulated weekly ordering for 1,800 item-stores over 45 weeks, order level at the 10/11 quantile, shortage cost 10 times holding cost (the pre-stated main reading; costs, lead time and starting stock are stated inputs) | LightGBM with the price and deal plan (H+P) costs **−49.8 %** (95 % interval −64.8 % to −38.9 %) against the same model with history only and **−42.7 %** (−56.4 % to −34.2 %) against ETS; at cost ratios 2, 5 and 20 both intervals also lie below zero. With deal codes only (no price) the cost is −13.5 % (−17.6 % to −10.2 %) against history only but not distinguishable from ETS at this ratio (−1.2 %, −8.9 % to +4.6 %) | `results/runs/rq1_dominicks_cost2-320953a34de7/comparisons.csv`, rows `10,10/11,pooled,H+P,H` and `10,10/11,pooled,H+P,ets`; deal codes only: `results/runs/rq1_dominicks_cost3-8c3d0e58a821/comparisons.csv`, rows `10,10/11,pooled,H+D,H` and `…,H+D,ets` |
| Temperature for day-ahead electricity load (GEFCom2012, 18 zones, 911 days), temperature with a simulated 4 °F forecast error | Scaled error 0.7045 → 0.5178, **−26.5 %** (−32.3 % to −19.8 %), Holm p < 0.001; permuted-temperature control +0.3 % | `results/runs/rq1_load_temp-155df5d10ad8/comparisons.csv`, rows `lgbm:H+Tsim4` and `lgbm:H+T~perm` |
| Real-time US indicators (consumer sentiment, unemployment, industrial production, prices) for 13 US retail series, development period, 35 origins | The signal test rejected a signal that did not help: in the confirmatory test no horizon (1, 3, 6, 12 months) is distinguishable from history alone; at horizon 1 the scaled error is 1.987 with indicators against 2.048 without (p = 0.586, Holm p = 1) | `docs/forecast/thesis/final_tables/rq1_us_direction.csv`, first data row (`horizon` 1, confirmatory) |

The protocols (`docs/forecast/thesis/PROTOCOL*.md`) were written before the runs they govern; the result documents
(`docs/forecast/thesis/RESULTS_*.md`) state for each number whether it is confirmatory, exploratory or a later test.

## Install

Python 3.12 (the runs used 3.12.13):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins the full environment the runs used, including PyTorch for the Chronos models.

## Run a small example

The synthetic configuration needs no download:

```bash
.venv/bin/python -m forecast_worker.experiments run forecast_worker/experiments/configs/synthetic_test.json --out output/synthetic
.venv/bin/python -m forecast_worker.experiments verify output/synthetic
```

It writes `resolved_config.json`, `forecasts.parquet`, `metrics.csv`, `skipped.json` and `manifest.json` for naive,
seasonal naive and ETS on four generated monthly series.

Thesis runs on public data: download the data with the loaders named in `docs/forecast/thesis/REPLICATION.md`, set
`THESIS_DATA_DIR`, then use `tools/thesis_replicate.sh list` and `tools/thesis_replicate.sh run <config id>`.
The loaders refuse a file whose SHA-256 differs from the recorded one.

## Tests

```bash
.venv/bin/python -m pytest forecast_worker/tests -q
```

Recorded result (10 December 2026, full experiment test set): **545 passed, 14 skipped, 10 failed**. All ten failures
were in five test files that need modules outside this repository; those five files are not included here. The suite
was not re-run for this repository, so no count is recorded for it.

## Repository layout

| Folder | Content |
|---|---|
| `forecast_worker/` | Forecasting engine: profiling, models, evaluation, intervals, ordering, the fast path in `scale/` |
| `forecast_worker/experiments/` | Experiment code, the harness and the experiment configurations in `configs/` |
| `forecast_worker/tests/` | Tests |
| `tools/` | Replication entry point and the Iowa ingest, profile and benchmark tools |
| `docs/forecast/thesis/` | Protocols, result documents, final plan and ledger, final tables, figures, `expected_outputs.json` |
| `docs/forecast/` | Range calibration note, Iowa benchmark report, fast-path description, the German Eurostat extract |
| `results/runs/` | Small output files of 85 run directories: configuration, metrics, comparisons, manifests |
| `results/ORIGINAL_SHA256.json` | SHA-256 of each included result file as it was produced |

## Not included

- Raw data (M4, M5, Dominick's, GEFCom2012, Iowa, ALFRED, Bundesbank, GDELT, NOAA). The loaders and fetch functions
  download them and check their checksums.
- `forecasts.parquet` of every run, model weights, result files over 5 MB, and result files that hold values of
  the M5 or GEFCom2012 series; the hashes of these result files are in `results/NOT_DISTRIBUTED.json`, and the run
  manifests still list them. Local paths in manifests read
  `<THESIS_DATA_DIR>`, `<IOWA_DATA_DIR>`, `<REPO>`, `<HOME>` or `<VENV>`; such files therefore differ from their
  hashes in `manifest.sha256`, and `results/ORIGINAL_SHA256.json` keeps the original hashes.
- The report-accuracy and workflow-reliability part of the thesis (research question 4) and the product application.

Built on open Python libraries; versions are in requirements.txt.

## Data sources

- Eurostat, short-term business statistics `sts_intv_m` — https://ec.europa.eu/eurostat — "Eurostat reuse with attribution". The German extract in `docs/forecast/example-files/` (24 manufacturing divisions, 2000–2026) comes from this source.
- European Central Bank Data Portal — https://data.ecb.europa.eu — "ECB statistical data reuse with attribution".
- European Commission, DG ECFIN Business and Consumer Surveys — https://economy-finance.ec.europa.eu — "Re-use authorised with acknowledgement".
- Deutsche Bundesbank real-time database — https://www.bundesbank.de — "free use with source citation".
- FRED / ALFRED, Federal Reserve Bank of St. Louis — https://fred.stlouisfed.org — "source-specific rights and API terms apply".
- U.S. Bureau of Labor Statistics — https://www.bls.gov — "public domain".
- OECD — https://www.oecd.org — "CC BY 4.0".
- IMF — https://www.imf.org — "free reuse with attribution (CC BY 4.0)".
- BIS statistics — https://www.bis.org — "free reuse with attribution".
- World Bank Commodity Price Data (Pink Sheet) — https://www.worldbank.org/en/research/commodity-markets — "CC BY 4.0".
- DBnomics (series of the named provider) — https://db.nomics.world — "attribution to the provider".
- Statistisches Bundesamt (Destatis), GENESIS-Online table 42191-0001 — https://genesis.destatis.de — "Datenlizenz Deutschland – Namensnennung – Version 2.0".
- Google Trends — https://trends.google.com — "use with attribution"; not verified for redistribution.
- GDELT Project — https://www.gdeltproject.org — "free for unrestricted use with citation".
- NOAA NCEI (GHCN-Daily, nClimDiv) — https://www.ncei.noaa.gov — "US government work, public domain".
- Iowa Liquor Sales, Iowa Department of Revenue, Alcohol Operations Bureau — https://data.iowa.gov — "CC BY 4.0 (attribution required)".
- M4 competition — https://github.com/Mcompetitions/M4-methods — cite Makridakis et al. (2020), International Journal of Forecasting 36(1).
- M5 competition (Kaggle "M5 Forecasting – Accuracy", via the Nixtla mirror) — https://github.com/Nixtla/m5-forecasts — competition rules apply.
- GEFCom2012 load track — https://blog.drhongtao.com/2016/07/gefcom2012-load-forecasting-data.html — cite Hong, Pinson, Fan (2014), International Journal of Forecasting 30(2).
- Dominick's Finer Foods data, Kilts Center for Marketing, University of Chicago Booth School of Business — https://www.chicagobooth.edu/research/kilts/research-data/dominicks — academic use, not redistributed.

## Licence

Apache License 2.0; see `LICENSE` and `NOTICE`. Copyright 2026 Vamsi Venkatesh.
