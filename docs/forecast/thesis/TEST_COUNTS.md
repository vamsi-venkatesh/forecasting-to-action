# Test-suite counts (for the thesis, chapter 5)

Run by the author on 16 November 2026, 01:04 CET at commit `1735d3c` (branch forecast/workbench), on the Apple M4 laptop used for all experiments.

| Suite | Command (keys unset) | Result |
|---|---|---|
| Numerical worker and experiments | `python -m pytest forecast_worker/tests -q` (worker virtual environment) | 451 passed, 13 skipped in 239.17s (0:03:59) |
| Engine: forecast routes, ledgers, public claims | `python -m pytest tests/test_forecast_*.py tests/test_demo_ledger_durability.py tests/test_planning_ledger.py tests/test_public_claims.py -q` (engine virtual environment, local Postgres test database) | 291 passed, 1 skipped in 102.96s (0:01:42) |

The skipped worker tests need Postgres, which the worker environment does not have. Earlier counts in other documents (for example 319 and 183 on 13 November 2026) are from earlier commits.

## Note on the two 100,000-series timings

`SCALE_PATH.md` section 8.6 records 1,750.2 s and 8,636 MB for 100,000 series; `iowa-bench/results_final.md` records 3,951.7 s and 15,879 MB. They are different panels: the first is a synthetic weekly mix (`synth_mix(100000, seed 20271500)`), the second is the Iowa store x item sample, whose series are longer (the I2 profile gives a median of about 400 weeks and up to 765). Neither file measures the cause of the difference; series length is the stated difference between the panels, not a tested explanation.
