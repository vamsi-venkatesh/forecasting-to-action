# Protocol T2: a case where the outside information is known in advance (fixed 2026-11-17, before the data were downloaded)

Written by the author before the Rossmann files were on this machine and before any T2 code exists. Nothing here changes
an earlier protocol, result or reserved block. Author decision 2026-11-17: one added dataset, capped at one week.

## 0. Why this run exists

- **Thesis sentence it must support or refute:** "Information that is known in advance at the forecast date (promotion
  days, public and school holidays) improves store-level sales forecasts substantially, while late-published economic
  indicators did not improve the monthly forecasts."
- **Expected result, stated before the run:** the variant with promotions and holidays has a pooled error at least
  10 % below the history-only variant, and the gain is larger on promotion days than on other days. Basis: public
  descriptions of this dataset report clearly higher sales on promotion days. This is an expectation, not a result.
- **Worth the usage:** yes. RQ1 so far has its negative side on four datasets and a small positive side (Iowa
  calendar, M5 events). If T2 holds, the thesis can state when outside information pays. If it fails, it is reported
  as it is and the conclusion of chapter 8 stays.
- **Not repeated here:** the shock-window analysis (targets 2020-03 to 2021-06) was pre-registered in PROTOCOL.md
  section 12.4 and is reported in RESULTS_RQ1_DEV.md section 5; no comparison in it was distinguishable. A second
  "turning point" analysis would be the same test again and is not run.

## 1. Data

- **Source:** Kaggle competition "Rossmann Store Sales" (2015), files `train.csv` and `store.csv`, downloaded by the
  owner after accepting the competition rules. `test.csv` has no sales and is not used. Licence: subject to the
  competition rules; the files are not redistributed, their SHA-256 is recorded in the loader.
- **Content (from the competition's data description):** daily sales of 1,115 stores in Germany, 2013-01-01 to
  2015-07-31; per day `Open`, `Promo`, `StateHoliday`, `SchoolHoliday`, `Customers`; per store type, assortment,
  competitor distance and opening date, and the `Promo2` scheme. The loader states the actual row counts and date
  range; if they differ from this description the difference is reported before any run.
- **Known in advance:** `Promo`, `StateHoliday`, `SchoolHoliday` and the `Promo2` schedule (the competition's own
  test file gives them for the forecast period). **Never used:** `Customers` (not known in advance). `Open` is not a
  feature in any variant; closed days and days with zero sales are not scored, as in the competition's metric.
- **Reserved block:** targets 2015-06-20 to 2015-07-31 (the last 42 days). Not read in development. Opened once.

## 2. Design

- **Series:** all stores, daily.
- **Origins and horizon (development):** 8 origins, 42 days apart, the last one 42 days before the reserved block;
  each forecasts 42 days ahead (the competition's horizon). Error is reported for days 1 to 14, 15 to 28, 29 to 42
  and all.
- **Reference methods:** seasonal naive (7), ETS.
- **Model:** the harness's pooled LightGBM with its inner validation (`lgbm_tuned`), the same parameter sets for every
  variant, as in T1 Part B.
- **Variants (same training rows for all):**
  - H: sales lags and rolling means, day of week, day of month, month, static store attributes.
  - H + C: + state holiday and school holiday of the target day.
  - H + P: + `Promo` of the target day and whether `Promo2` is active.
  - H + P + C: both.
- **Control:** 10 draws in which the promotion and holiday columns are replaced by random days with the same count
  per store and year (fixed seeds in the config). A shifted control is not used: promotions may follow a fixed
  weekly cycle, and a shift by a multiple of that cycle would reproduce the real column.
- **Confirmatory claim (the only one):** H + P + C has a lower pooled scaled absolute error than H at store level,
  tested on the three horizon bands with Holm, with the harness's dependence-aware test. Scale: in-sample seasonal
  (7) absolute error on open days.
- **Descriptive:** WAPE and the competition's RMSPE per variant; promotion days against other days; holiday days
  against other days; by store type; selection stability of the promotion and holiday features as in T1.
- **Final:** the same comparison on the reserved block, one forecast path per store, reported as a directional check.

## 3. Reporting and limits

`RESULTS_T2_DEV.md`, confirmatory result first, every table labelled "development period", every number from a hashed
run folder that `verify` accepts. Limits to state: one retailer; 2.6 years of history; the dates on which promotions
were planned are not in the data, so "known in advance" rests on the competition's test file providing them;
overlapping forecast windows; closed days excluded.

## 4. What may not happen

No change to this file after the first T2 run starts, except a dated deviation section written before the affected
run. No tuning of features after looking at results. No second dataset. Work stops one week after the data arrive,
whatever the result.

## Withdrawn 2026-11-17

The author decided on 17 November 2026 to prove the eight buying reasons on one dataset (Iowa) instead. This protocol was never run and no Rossmann file was downloaded. It is kept as a record.
