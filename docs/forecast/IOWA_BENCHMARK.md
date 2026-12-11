# Iowa Liquor Sales benchmark: plan and I2 profile

> **Plan fixed 2026-11-14, before any forecast was run. No forecast has been run.** Everything under "I2 profile (measured)"
> comes from counting the data (`tools/iowa_ingest.py`, `tools/iowa_profile.py`); no model was fitted and no accuracy figure exists.
> The plan text below is copied unchanged from the author's planning note of the same name (wikilinks turned into plain text).
> The raw tables and every derived file live outside the repository, in `<IOWA_DATA_DIR>/`.

# Forecast Iowa Benchmark Plan (2026-11-14)

Written as a plan before the build. Nothing here is run yet.

> **Status 2026-11-14 (21:20 CET):** step I1 done: all 15 yearly tables downloaded and checked (author go given in chat). No ingest, no forecast yet.

## 1. Why this benchmark

Everything measured so far on the scale path is synthetic, except 914 M5 series that share calendar weeks with an earlier test.
Iowa is real, public, large and current. It answers three thesis questions the synthetic panels cannot:
does the fast path keep its accuracy on real demand, does it stay fast at 10,000 and 100,000 series, and are its ranges honest.

## 2. The data (checked 2026-11-14 on data.iowa.gov)

| Fact | Value | Source |
|---|---|---|
| Dataset | Iowa Liquor Sales, January 2012 - Current (table `liquor_sales_combined`) | data.iowa.gov/catalog/dataset/1051 |
| Rows | **35,287,731** | same page |
| Dates | 2012-01-03 to **2026-10-30** | same page |
| Last update | 2026-11-05 | same page |
| Licence | CC BY 4.0 | same page |
| Publisher | Iowa Department of Revenue, Alcohol Operations Bureau | same page |
| Yearly tables | one per year, e.g. `liquor_sales_2026` = 2,029,764 rows | data.iowa.gov/catalog/dataset/1263 |
| Columns | 23; used here: `invoice_id`, `ordered_on`, `store_no`, `item_no`, `category_code`, `vendor_number`, `pack`, `bottle_volume_ml`, `state_bottle_retail`, `sales_bottles`, `sales_dollars`, `sales_liters` | Columns tab, dataset 1263 |

> **What the data is, honestly.** These are **orders placed by licensed stores with the state** (sell-in), not sales to shoppers.
> A week with no order line is a week with no order, so it is a true zero. Demand is therefore lumpy by construction
> (stores order in cases, not every week). Every claim from this benchmark is about store ordering, not consumer demand.

Not yet known (measured in step I2, before any forecast): download file format and size; count of store × item pairs;
negative lines (returns); item numbers that change; stores that close.
The old Socrata address (`/resource/m3tr-qhgy.json`) returns 404 since the site moved; the worker must use the new site's download.

## 3. Fixed design (decided now, before any data is seen)

**Series.** One series = one `store_no` × `item_no`. Value = sum of `sales_bottles` per ISO week (Monday start). Missing week = 0.
Negative weekly totals are set to 0 and counted in the report.

**Two windows, so the final test is fresh in time.**

| Window | Last week used (Sunday) | Holdout (8 weeks, untouched) | Purpose |
|---|---|---|---|
| Development | 2025-10-26 | 2025-09-01 to 2025-10-26 | get the pipeline working; may be looked at freely |
| Final | 2026-10-25 | 2026-08-31 to 2026-10-25 | **one look**, reported as is |

The week of 2026-10-26 is incomplete (data ends on the 30th) and is dropped. No row dated after a window's last week is read in that window.

**Eligible series** (decided per window from data before the holdout only): first order at least 104 weeks before the holdout starts;
at least 4 weeks with an order in the last 52; at least one order in the last 26. Everything else is reported as "not forecast" with its count and share of bottles.

**Samples.** 100 ⊂ 1,000 ⊂ 10,000 ⊂ 100,000 series, drawn once with seed **20261114**, stratified by demand class
(smooth, erratic, intermittent, lumpy) × volume band (thirds of mean weekly bottles). If fewer than 100,000 series are eligible, the largest step is "all eligible" and says so.
The same series are used in both windows where eligible.

**What runs.**

| Method | 100 | 1,000 | 10,000 | 100,000 |
|---|---|---|---|---|
| Seasonal naive, 13-week average (baselines) | yes | yes | yes | yes |
| Old default path | yes | yes | no (time recorded as not run) | no |
| Scale path, rule 3 (the default) | yes | yes | yes | yes |
| Scale path, rule 1 | yes | yes | yes | no |
| Scale path, rule 3 + CES | yes | yes | no | no |

**No tuning on Iowa.** Rule 3 is frozen (commit `09529b5`). The development window is for making the pipeline correct (mapping, eligibility, memory), never for changing a rule, a model list or a threshold. Any change to the method after the development run restarts the plan and is written here first.

## 4. Claims fixed in advance (final window only)

| # | Claim | Passes when | If it fails |
|---|---|---|---|
| A1 | The scale path beats the simple baselines | rule 3 overall RMSSE lower than both baselines at 10,000 series | reported as "no better than a baseline on real data" |
| A2 | The scale path keeps the old path's accuracy | rule 3 RMSSE within **1 %** of the old path at 1,000 series, with a paired test across series | reported as a regression with the size |
| A3 | Rule 3 is the right default | rule 3 RMSSE lower than rule 1 at 10,000 series | rule 1 is reported as better on real data; default reviewed |
| S1 | It is fast enough for a nightly run | 10,000 series finish in under **15 min** on the Mac at 6 workers | time reported, claim dropped |
| S2 | It reaches 100,000 series | run finishes, time and peak memory recorded | reported as "stopped at N series after T seconds" |
| R1 | The ranges are honest | 80 % ranges cover **75 to 85 %** of holdout values, per class | reported as "ranges not validated on real data" |
| B1 | It does not under-forecast badly | overall bias no lower than **-5 %** of mean actual | reported as under-forecasting, with the class it comes from |

Reported next to every result, never instead of it: MASE (smooth and erratic only), bias, WAPE on total bottles and on dollars
(`state_bottle_retail` × bottles), coverage at 50 / 80 / 90 % with n, mean range width, seconds per stage, peak memory, series per second, commit, library versions.

## 5. Steps and gates

| Step | What | Who | Gate before it starts |
|---|---|---|---|
| I0 | Fix the two open defects (worker-count difference, memory at 10,000 series) | author | running 2026-11-14 |
| I1 | Download the 15 yearly tables to `<IOWA_DATA_DIR>/raw/` (outside the repository); record file names, sizes, sha256, download date | author | **author go on the download**; 2026 file measured first to size the rest; disk free over 25 GB |
| I2 | Ingest to one weekly table (parquet), profile only: series counts, eligibility counts per window, class mix, returns, zeros. **No forecasting.** | author | I1 done |
| I3 | Copy this plan with I2's counts into the repo (`docs/forecast/IOWA_BENCHMARK.md`) and commit it | author | I2 read |
| I4 | Development window runs at 100 and 1,000; fix pipeline faults only | author | I3 committed |
| I5 | Final window runs, all steps of §3, one look | author | I4 clean; memory under budget; development results read first |
| I6 | Results file, write-up, thesis evidence table | author | I5 done |

Budgets: one run at a time; stop under 8 GB free disk or above 8 GB swap; the 100,000 step only if 10,000 peaks under 6 GB.
Local only: no push, no deploy, no server run, no paid API calls.

## 6. Open risks

- **Download size unknown.** 35.3 M rows × 23 columns is likely several GB as CSV; only 12 columns are needed. Measured at I1.
- **Lumpy ordering.** Case-size ordering may make most series intermittent or lumpy; the smooth classes may be small. Reported, not hidden.
- **Ranges.** They over-cover on every synthetic panel (84.6 to 89.8 % at 80 % nominal). R1 is likely to fail as things stand; a calibration fix is a separate piece of work, to be developed on the synthetic and M5 panels and frozen **before** I5.
- **Rule 3 bias.** On M5 it under-forecasts more than rule 1 (-0.0615 vs -0.0413). B1 watches this.
- **Shocks in the history.** 2020 lockdowns and item renumbering sit inside the training history; no special handling in this step.
- **One state, one product family.** Results generalise to store ordering of spirits in Iowa, not to retail in general.

## Change log
### 2026-11-14 (21:20 CET) — I1 download done, one design rule added
- 15 zips, 8.1 GB, in `<IOWA_DATA_DIR>/raw/` with `SHA256SUMS` and `MANIFEST.md`. Every zip passed its integrity test. 37,208,509 rows in total.
- **2016 is JSON, not CSV:** the CSV address returned an empty file three times; the JSON address worked (2,279,893 rows). Some fields are missing on some 2016 lines; to be profiled at I2.
- **Whole-row duplicates in the yearly tables:** 1,920,780 exact duplicate rows across the 14 CSV years, almost all in 2020 (533,380), 2021 (475,994), 2022 (394,404) and 2025 (516,986). Distinct rows = 35,287,729 if 2016 has none; the site's combined view says 35,287,731 (2 apart). 2016 not yet checked for duplicates.
- **Rule added before any ingest:** exact duplicate rows are dropped once at ingest, and the count per year is reported. Reason: the publisher's own combined view does not carry them. This is decided before any series or forecast exists.
- `invoice_id` is not unique per line in recent years, so it cannot be used to de-duplicate.
- The 2026 table matched the site's row count exactly (2,029,764). The year-to-table-number guess (1249 to 1263) was right for all 15, by the file names the server returned.
### 2026-11-14 — plan written
- Dataset facts read from data.iowa.gov the same day (rows 35,287,731; 2012-01-03 to 2026-10-30; CC BY 4.0; 23 columns). Nothing downloaded, nothing run.

## Related

## I2 profile (measured)

Generated 2026-11-14T21:29:51Z (ingest) and 2026-11-14T21:30:10Z (profile) at repository HEAD 79c6c7a, with the two tools as later committed in 0af6d55.
Library versions: python 3.12.13, pandas 2.3.3, numpy 2.5.3, pyarrow 25.0.1. Ingest 209.1 s; process peak resident memory
3,384 MB measured inside the process (macOS `time -l` for the last run reported 3,610 MB maximum resident and a 4,789 MB
"peak memory footprint" counter). Profile run: 7 s, 3,987 MB maximum resident.

### Ingest: rows, duplicates, drops, reconciliation with the raw manifest

| Year | Format | Manifest rows | Rows read | Manifest duplicates | Duplicates dropped | Rows kept | Negative-bottle lines (kept) | Zero-bottle lines (kept) | First date | Last date |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2012 | csv | 2,082,059 | 2,082,059 | 0 | 0 | 2,082,059 | 0 | 0 | 2012-01-03 | 2012-12-31 |
| 2013 | csv | 2,063,763 | 2,063,763 | 0 | 0 | 2,063,763 | 0 | 0 | 2013-01-02 | 2013-12-31 |
| 2014 | csv | 2,097,796 | 2,097,796 | 0 | 0 | 2,097,796 | 0 | 0 | 2014-01-02 | 2014-12-31 |
| 2015 | csv | 2,184,483 | 2,184,483 | 0 | 0 | 2,184,483 | 0 | 0 | 2015-01-05 | 2015-12-31 |
| 2016 | json_lines | 2,279,893 | 2,279,893 | not checked | 0 | 2,279,893 | 0 | 6 | 2016-01-04 | 2016-12-30 |
| 2017 | csv | 2,291,276 | 2,291,276 | 0 | 0 | 2,291,276 | 0 | 2 | 2017-01-03 | 2017-12-29 |
| 2018 | csv | 2,355,558 | 2,355,558 | 0 | 0 | 2,355,558 | 0 | 1 | 2018-01-02 | 2018-12-31 |
| 2019 | csv | 2,380,345 | 2,380,345 | 0 | 0 | 2,380,345 | 0 | 0 | 2019-01-02 | 2019-12-31 |
| 2020 | csv | 3,147,745 | 3,147,745 | 533,380 | 533,380 | 2,614,365 | 0 | 0 | 2020-01-02 | 2020-12-31 |
| 2021 | csv | 3,098,706 | 3,098,706 | 475,994 | 475,994 | 2,622,712 | 0 | 0 | 2021-01-04 | 2021-12-31 |
| 2022 | csv | 2,958,969 | 2,958,969 | 394,404 | 394,404 | 2,564,565 | 1,083 | 0 | 2022-01-02 | 2022-12-30 |
| 2023 | csv | 2,639,578 | 2,639,557 | 2 | 0 | 2,639,557 | 3,678 | 0 | 2023-01-02 | 2023-12-30 |
| 2024 | csv | 2,590,975 | 2,590,975 | 0 | 0 | 2,590,975 | 2,983 | 0 | 2024-01-01 | 2024-12-31 |
| 2025 | csv | 3,007,599 | 3,007,599 | 516,986 | 516,986 | 2,490,613 | 2,400 | 0 | 2025-01-01 | 2025-12-31 |
| 2026 | csv | 2,029,764 | 2,029,764 | 14 | 14 | 2,029,750 | 1,619 | 0 | 2026-01-01 | 2026-10-30 |

- Rows read 37,208,488; exact duplicates dropped 1,920,778; rows kept (distinct) **35,287,710**.
  **No row was dropped for an unparseable date, a missing store, a missing item or a missing `sales_bottles` in any year (all four counts are 0).**
- **One reconciliation difference, explained: 2023.** The manifest counted physical lines (2,639,578). The 2023 file has 21 records whose
  `store_address` is a quoted field containing a line break (for example store 010270; 42 physical lines in all); a CSV parser reads them as 21 records, so 2,639,557 records
  are read and the manifest's "2 duplicates" were identical continuation fragments of 3 distinct records, not duplicate rows (checked by listing them).
  Every other year equals the manifest exactly (rows read, duplicates, first and last date). Total rows read 37,208,488 against the manifest's 37,208,509 (difference 21); duplicates 1,920,778 against 1,920,780 (difference 2).
- **Against the site's 35,287,731:** distinct records here 35,287,710, 21 fewer. The difference is the same 21 as the multi-line 2023 records; this fits the site counting those as separate lines,
  but how the site counts was not checked, so this is a coincidence of numbers, not a verified cause.
- Independent re-check with the stdlib `csv` module (no pandas, no hashing) for 2012, 2020, 2023, 2024, 2025 and 2026: rows read, duplicates, rows kept, sum of bottles and the number of week x store x item cells equal the ingest's, in all six.
- Sum of bottles: the weekly table 389,773,828 plus the dropped incomplete week 608,513 equals the kept rows' 390,382,341
  (difference 0.0); per year the weekly sums equal the kept sums in all 15 years; lines 35,239,565 + 48,145 = 35,287,710.
- Raw zips: the sha256 of all 15 files matched `SHA256SUMS`. The weekly parquet is byte-identical across three runs (deterministic).

### 2016 (JSON lines)

- 2,279,893 lines read, no unparseable line, **0 duplicates** (identical parsed record), also 0 if JSON types are ignored (`"4"` and `4` treated as equal). All 2,279,893 lines kept.
- Fields absent on some lines: store_address 29,858, store_city 29,858, store_zip_code 29,903, county_fips_code 98,229, county_name 98,229, category_code 6,388, category_name 12,138, vendor_number 2, state_bottle_cost 2,279,893, state_bottle_retail 2,279,893. State bottle cost and retail price are absent on every 2016 line.
  `store_no`, `item_no`, `ordered_on` and `sales_bottles` are present on every line.
- Numbers as strings: `sales_bottles` and `pack` are strings on every line; `sales_dollars` and `sales_liters` are a mix of integer and float. Six lines have zero bottles, none negative.
- Dates 2016-01-04 to 2016-12-30, none outside the year.

### Weekly table

- `weekly_store_item.parquet`: **34,679,786 rows** (week x store_no x item_no, only weeks with at least one line), 3,520 stores, 16,178 items,
  first week 2012-01-02, last week 2026-10-19; columns week, store_no, item_no, bottles, dollars, liters, lines; sorted by store_no, item_no, week; ids are strings (leading zeros kept).
- The incomplete week 2026-10-26 was dropped: 47,386 weekly rows, 48,145 lines, 608,513 bottles.
- Files (sha256 in `derived/SHA256SUMS`): `weekly_store_item.parquet` 127,002,948 bytes, sha256 `17b6718d70c234b2e7d2ffe5b6955c56ad61f9876230b46408ec2aa5d37af5a3`; `item_attributes.parquet` 167,942 bytes (latest line per item: category, vendor, pack, volume, retail price).
- **`state_bottle_retail` is empty in every row of 2012 to 2024, in 1,213,529 of the 2,490,613 kept rows of 2025 and in none of 2026.** The plan's "dollars = `state_bottle_retail` x bottles" therefore cannot be computed for most history and for part of the 2025 development holdout; the table carries `sales_dollars` (complete in all years except 10 rows of 2012) instead. Not changed here; for the author to decide before I4.

### Windows

#### Development window

- Dates: last week used Monday 2025-10-20 (Sunday 2025-10-26, plan 2025-10-26); holdout 8 weeks from Monday 2025-09-01 (plan 2025-09-01); everything lines up with the plan (True).
- Store x item pairs ever (to the last week): **2,084,002**; with an order before the holdout: **2,050,876**; first seen inside the holdout: 33,126.
- **Eligible series: 156,670** (7.64 % of pairs with pre-holdout orders); not forecast: 1,894,206.
- Why the rest fail (conditions overlap): first order less than 104 weeks before the holdout 368,293; fewer than 4 order weeks in the last 52 1,855,425; no order in the last 26 1,605,330.
  Failing only one: too recent 32,381, fewer than 4 in 52 128,431, none in 26 4,646.
- Share of pre-holdout bottles (last 52 weeks, negatives set to 0) carried by eligible series: **71.75 %**; not forecast 28.25 %.
- **100,000 eligible series exist: True** (156,670).
- Definition used for "a week with an order": a week with at least one line in the table. If it meant "positive weekly total" the eligible count would be 156,613 (sensitivity only, not used).
- Class rule check: the vectorised ADI / CV2 rule agreed with `forecast_worker.scale.classify.of_values` on 3,000 series, 0 mismatches.

| Class | Series | Share of series | Share of eligible bottles (last 52 weeks) |
|---|---:|---:|---:|
| smooth | 742 | 0.47 % | 8.98 % |
| erratic | 121 | 0.08 % | 0.97 % |
| intermittent | 111,513 | 71.18 % | 60.39 % |
| lumpy | 44,294 | 28.27 % | 29.65 % |
| no_demand | 0 | 0.00 % | 0.00 % |

Volume bands (thirds of mean weekly bottles over each series' history, zeros filled): low up to 0.6419, mid up to 1.725, high above.

| Class | low | mid | high |
|---|---:|---:|---:|
| smooth | 0 | 6 | 736 |
| erratic | 0 | 1 | 120 |
| intermittent | 36,462 | 39,107 | 35,944 |
| lumpy | 15,762 | 13,109 | 15,423 |

- Series length in weeks (eligible): minimum 104, median 401, 90th percentile 711, maximum 713.
- Zero weeks: 80.39 % of all weeks of eligible series; per-series median 85.53 %, 90th percentile 93.89 %.
- Negative weekly totals before the holdout (set to 0 later): 3,542 weekly rows in 3,485 pairs, 1,676 of them in eligible series; zero weekly totals 2,277.
- Stores with an order before the holdout 3,296, of which 1,146 placed no order in the last 26 weeks before the holdout. Items 14,972; 10,926 without an order in the last 26 weeks. Eligible series cover 1,822 stores and 2,264 items.
- Items first seen per year: 2012 3,194, 2013 891, 2014 935, 2015 761, 2016 827, 2017 889, 2018 750, 2019 746, 2020 912, 2021 986, 2022 1,120, 2023 1,209, 2024 1,099, 2025 653.
- Items last seen per year (before the holdout): 2012 505, 2013 614, 2014 691, 2015 710, 2016 642, 2017 660, 2018 695, 2019 739, 2020 742, 2021 802, 2022 867, 2023 1,248, 2024 1,605, 2025 4,452.

#### Final window

- Dates: last week used Monday 2026-10-19 (Sunday 2026-10-25, plan 2026-10-25); holdout 8 weeks from Monday 2026-08-31 (plan 2026-08-31); everything lines up with the plan (True).
- Store x item pairs ever (to the last week): **2,278,813**; with an order before the holdout: **2,240,089**; first seen inside the holdout: 38,724.
- **Eligible series: 151,604** (6.77 % of pairs with pre-holdout orders); not forecast: 2,088,485.
- Why the rest fail (conditions overlap): first order less than 104 weeks before the holdout 370,278; fewer than 4 order weeks in the last 52 2,048,708; no order in the last 26 1,789,289.
  Failing only one: too recent 33,064, fewer than 4 in 52 132,426, none in 26 4,904.
- Share of pre-holdout bottles (last 52 weeks, negatives set to 0) carried by eligible series: **70.45 %**; not forecast 29.55 %.
- **100,000 eligible series exist: True** (151,604).
- Definition used for "a week with an order": a week with at least one line in the table. If it meant "positive weekly total" the eligible count would be 151,556 (sensitivity only, not used).
- Class rule check: the vectorised ADI / CV2 rule agreed with `forecast_worker.scale.classify.of_values` on 3,000 series, 0 mismatches.

| Class | Series | Share of series | Share of eligible bottles (last 52 weeks) |
|---|---:|---:|---:|
| smooth | 671 | 0.44 % | 7.97 % |
| erratic | 127 | 0.08 % | 1.22 % |
| intermittent | 107,602 | 70.98 % | 61.12 % |
| lumpy | 43,204 | 28.50 % | 29.69 % |
| no_demand | 0 | 0.00 % | 0.00 % |

Volume bands (thirds of mean weekly bottles over each series' history, zeros filled): low up to 0.6245, mid up to 1.736, high above.

| Class | low | mid | high |
|---|---:|---:|---:|
| smooth | 0 | 5 | 666 |
| erratic | 0 | 2 | 125 |
| intermittent | 35,109 | 37,751 | 34,742 |
| lumpy | 15,426 | 12,777 | 15,001 |

- Series length in weeks (eligible): minimum 104, median 406, 90th percentile 762, maximum 765.
- Zero weeks: 80.61 % of all weeks of eligible series; per-series median 85.83 %, 90th percentile 94.12 %.
- Negative weekly totals before the holdout (set to 0 later): 4,194 weekly rows in 4,122 pairs, 1,834 of them in eligible series; zero weekly totals 2,676.
- Stores with an order before the holdout 3,489, of which 1,312 placed no order in the last 26 weeks before the holdout. Items 15,945; 11,942 without an order in the last 26 weeks. Eligible series cover 1,808 stores and 2,315 items.
- Items first seen per year: 2012 3,194, 2013 891, 2014 935, 2015 761, 2016 827, 2017 889, 2018 750, 2019 746, 2020 912, 2021 986, 2022 1,120, 2023 1,209, 2024 1,099, 2025 1,013, 2026 613.
- Items last seen per year (before the holdout): 2012 504, 2013 610, 2014 690, 2015 705, 2016 640, 2017 658, 2018 689, 2019 727, 2020 737, 2021 789, 2022 851, 2023 1,196, 2024 1,335, 2025 1,409, 2026 4,405.

Eligible in both windows: **106,492** series.

Eligibility counts of both windows were re-computed with a second implementation (pyarrow group-by on the parquet, no shared code): pairs with pre-holdout orders and eligible series are equal to the profile's in both windows.

### What the numbers mean for the plan (reported, nothing adjusted)

- Real store ordering is intermittent: about 71 % of eligible series are intermittent and about 28 % lumpy in both windows; smooth plus erratic are well under 1 % of series
  (they carry about 9 to 10 % of eligible bottles). The plan's MASE is defined for smooth and erratic only, so it rests on a few hundred series.
- The plan's stratification by class x volume band has empty cells: no smooth or erratic series falls in the low volume band, and only a handful in the mid band. A stratified draw at 100 or 1,000 series cannot fill those cells; this needs a decision before the sample is drawn.
- 100,000 series is reachable (156,670 and 151,604 eligible), and 106,492 are eligible in both windows. Only about 7 % of pairs are eligible and they carry about 70 to 72 % of last-year bottles.
- The 2023 raw file contains records with a line break inside a quoted field; a line-based reader would miscount them. The ingest reads records, not lines.

### Raw download manifest (as recorded at step I1)

| Year | Dataset id | Format | Rows | Exact duplicate rows | Distinct rows | First date | Last date |
|---|---|---|---:|---:|---:|---|---|
| 2012 | 1249 | CSV | 2,082,059 | 0 | 2,082,059 | 2012-01-03 | 2012-12-31 |
| 2013 | 1250 | CSV | 2,063,763 | 0 | 2,063,763 | 2013-01-02 | 2013-12-31 |
| 2014 | 1251 | CSV | 2,097,796 | 0 | 2,097,796 | 2014-01-02 | 2014-12-31 |
| 2015 | 1252 | CSV | 2,184,483 | 0 | 2,184,483 | 2015-01-05 | 2015-12-31 |
| 2016 | 1253 | JSON lines | 2,279,893 | not checked | not checked | not checked | not checked |
| 2017 | 1254 | CSV | 2,291,276 | 0 | 2,291,276 | 2017-01-03 | 2017-12-29 |
| 2018 | 1255 | CSV | 2,355,558 | 0 | 2,355,558 | 2018-01-02 | 2018-12-31 |
| 2019 | 1256 | CSV | 2,380,345 | 0 | 2,380,345 | 2019-01-02 | 2019-12-31 |
| 2020 | 1257 | CSV | 3,147,745 | 533,380 | 2,614,365 | 2020-01-02 | 2020-12-31 |
| 2021 | 1258 | CSV | 3,098,706 | 475,994 | 2,622,712 | 2021-01-04 | 2021-12-31 |
| 2022 | 1259 | CSV | 2,958,969 | 394,404 | 2,564,565 | 2022-01-02 | 2022-12-30 |
| 2023 | 1260 | CSV | 2,639,578 | 2 | 2,639,576 | 2023-01-02 | 2023-12-30 |
| 2024 | 1261 | CSV | 2,590,975 | 0 | 2,590,975 | 2024-01-01 | 2024-12-31 |
| 2025 | 1262 | CSV | 3,007,599 | 516,986 | 2,490,613 | 2025-01-01 | 2025-12-31 |
| 2026 | 1263 | CSV | 2,029,764 | 14 | 2,029,750 | 2026-01-01 | 2026-10-30 |

Note on the 2023 row: the manifest's 2,639,578 rows and 2 duplicates were physical-line counts; see the reconciliation above (2,639,557 records, 0 duplicates).

## Decisions after the I2 profile (2026-11-14, before any sample or forecast)

Decided by the author on 2026-11-14 after reading the I2 profile, **before any series is sampled and before any forecast is run**. Each one settles a point the profile showed the plan had left open; none uses a forecast or a holdout value.

- **D1. Sampling is proportional, not equal-cell.** Smooth and erratic series are 0.52 % of the eligible series in the final window (798 of 151,604), with empty cells in the low volume band. Each sample (100, 1,000, 10,000, 100,000) is drawn in proportion to the eligible population by class x volume band (largest-remainder rounding, seed 20261114, nested as planned). The headline numbers therefore describe the real mix: about 71 % intermittent, 28 % lumpy.
- **D2. A separate smooth-and-erratic census.** All eligible smooth and erratic series of a window (798 in the final window, 863 in development) are also run as their own panel with rule 3, rule 1 and the baselines, and reported in a side table. MASE is reported only there and in classes with at least 100 series; elsewhere it is marked "too few series". The census is never mixed into the headline.
- **D3. Dollars come from `sales_dollars`.** `state_bottle_retail` is empty from 2012 to 2024, so the plan's "retail x bottles" cannot be computed. Dollar WAPE weights each series by its own average price = sum of `sales_dollars` / sum of bottles over the 52 weeks before the holdout (series with no positive bottles in that span are left out of the dollar figure and counted).
- **D4. "A week with an order"** means a week with at least one order line (as the profile counted: 151,604 eligible in the final window; the alternative reading gives 151,556).
- **D5. Claims per class.** R1 (range coverage) and every per-class figure are judged only for classes with at least 100 series in the sample; smaller classes are shown with their n and no verdict.
- **D6. Record counts.** The 2023 file has 21 records with a line break inside a quoted address; the manifest's line counts for 2023 (2,639,578 rows, 2 duplicates) are superseded by the ingest's record counts (2,639,557 records, 0 duplicates). Total distinct records 35,287,710, which is 21 below the site's stated 35,287,731; how the site counts was not verified.
- **Unchanged:** the windows, the eligibility rule, the 8-week holdout, the seven claims and their thresholds, and rule 3.
- **Known limit carried forward:** 100,000 series is extrapolated to need about 28 GB on the scale path as built (not measured); claim S2 will be reported as not reached unless that is fixed first.

## I4 development window (may be looked at; not the test)

> **Every number in this section is development window** (last week 2025-10-20, holdout 2025-09-01 to 2025-10-26). It is for making the pipeline
> correct, not evidence for claims A1-B1, which are judged on the final window only. Nothing of the final window was sampled, built or run.
> Source of every figure: `docs/forecast/iowa-bench/results_development.json` / `.md`, written by `tools/iowa_bench.py score` from the run records.
> No rule, model list, threshold, eligibility rule, window, claim or decision D1-D6 was changed.

**Harness.** `tools/iowa_bench.py` (`sample`, `panel`, `run`, `score`); eligibility, class and band from `tools/iowa_profile.profile_window` (which gained an
optional `detail` output; its report is unchanged). Runs through `tools/scale_bench.spawn` (one fresh subprocess per run, one run at a time), scale path
at 6 workers. Panel format = scale_bench's (`sales_weekly.csv`: series_id = store_no|item_no, week_start, qty, available_at = week_start + 7 days as in
`scale_bench.m5_weekly`). Each series runs from its first order week to 2025-10-20, missing weeks 0, negative weekly totals set to 0 and counted. The
file stops at the window's last week; the worker takes the last 8 weeks as its holdout (`holdout_from` 2025-09-01 in every run's report, checked by
the harness). Leak check on every panel: no row after 2025-10-20, every series ends on 2025-10-20, 8 holdout weeks from 2025-09-01; 0 source rows
after the last week were read. The worker's holdout actuals equal the panel's (max difference 0.0 on every method).

**Samples (D1, seed 20261114).** 156,670 eligible (equal to the I2 profile, per class x band cell). Nested 100 ⊂ 1,000 ⊂ 10,000 ⊂ 100,000 drawn once:
one random order per cell, a sample = the first quota(n) of each cell; largest-remainder quotas never fell from one size to the next, so **nesting and
proportionality both hold exactly** (checked). Lists in `<IOWA_DATA_DIR>/derived/samples_development.parquet` / `.json` (sha256 of each sorted id list there).

| list | smooth | erratic | intermittent | lumpy |
|---|---:|---:|---:|---:|
| 100 | 1 | 0 | 71 | 28 |
| 1,000 | 5 | 1 | 712 | 282 |
| census (D2) | 742 | 121 | 0 | 0 |

**Plan point found unworkable, said plainly:** "the same series in both windows where eligible" cannot be combined with proportional nested draws
per window (D1): the windows' eligible sets and class mixes differ, so one shared list cannot be proportional in both. The windows are sampled
independently (as instructed for I4); the final list has not been drawn.

### Runs (development window)

| panel | method | wall s | series/s | parent peak MB | workers peak MB (sum) |
|---|---|---:|---:|---:|---:|
| 100 | rule 3 | 6.43 | 15.55 | 267.0 | 1,243.9 |
| 100 | rule 1 | 3.99 | 25.06 | 142.5 | 1,232.0 |
| 100 | rule 3 + CES | 14.56 | 6.87 | 273.4 | 1,249.5 |
| 100 | old default path | 157.71 | 0.63 | 292.1 | — |
| 1,000 | rule 3 | 29.26 | 34.18 | 790.1 | 1,359.7 |
| 1,000 | rule 1 | 19.56 | 51.12 | 437.9 | 1,335.9 |
| 1,000 | rule 3 + CES | 117.07 | 8.54 | 770.1 | 1,308.3 |
| 1,000 | old default path | 1,631.9 | 0.61 | 941.9 | — |
| census 863 | rule 3 | 46.26 | 18.66 | 537.3 | 1,320.9 |
| census 863 | rule 1 | 46.15 | 18.70 | 409.3 | 1,347.7 |

The default path finished inside its 3-hour limit at both sizes. Per-stage seconds and sha256 of every result file are in the results file.
Choices: rule 1 kept **seasonal naive** at 100 and 1,000 (no candidate beat it by 5 % on backtest MASE) and chose ETS + Theta on the census;
the default path chose `lgbm_lags` at 100 and 1,000.

### Accuracy, all series, common holdout points (development window)

| panel (points / series) | method | RMSSE | bias | WAPE bottles | WAPE dollars | 80 % coverage (n) | 90 % coverage | 80 % width |
|---|---|---:|---:|---:|---:|---|---:|---:|
| 100 (796 / 100) | seasonal naive | 0.906 | 1.8121 | 3.298 | 2.7715 | 0.9319 (573) | 0.9756 | 25.51 |
| | 13-week average | 0.5535 | 2.5952 | 3.9673 | 3.495 | 0.9392 (592) | 0.9679 | 20.64 |
| | rule 1 | 0.906 | 1.8121 | 3.298 | 2.7715 | 0.9319 (573) | — | 44.28 |
| | **rule 3** | 0.5448 | 2.1646 | 3.5023 | 3.114 | 0.9047 (598) | 0.9565 | 19.85 |
| | rule 3 + CES | 0.5447 | 2.1666 | 3.5018 | 3.1136 | 0.9047 (598) | 0.9582 | 19.85 |
| | old default path | 0.5677 | -0.6866 | 1.1828 | 1.1914 | 0.8342 (796) | — | 29.40 |
| 1,000 (7,988 / 1,000) | seasonal naive | 0.8286 | 0.2223 | 1.4609 | 1.5124 | 0.9275 (5,864) | 0.9673 | 14.48 |
| | 13-week average | 0.5743 | 0.2896 | 1.4665 | 1.5376 | 0.9221 (5,958) | 0.9604 | 9.96 |
| | rule 1 | 0.8286 | 0.2223 | 1.4609 | 1.5124 | 0.9275 (5,864) | — | 24.16 |
| | **rule 3** | 0.5632 | 0.2601 | 1.4201 | 1.4953 | 0.9064 (5,994) | 0.9533 | 10.89 |
| | rule 3 + CES | 0.5632 | 0.2593 | 1.419 | 1.4946 | 0.9064 (5,994) | 0.9533 | 10.90 |
| | old default path | 0.5627 | -0.671 | 0.9743 | 1.0647 | 0.8792 (7,988) | — | 14.36 |

Per class at 1,000 (D5: only intermittent, 712 series, and lumpy, 282, have >= 100): rule 3 RMSSE 0.5828 / 0.5145, bias 0.1444 / 0.4998, 80 % coverage
0.9076 / 0.9019; default path RMSSE 0.5838 / 0.5052, bias -0.6913 / -0.7701, coverage 0.8848 / 0.8666. Smooth (5) and erratic (1) are shown with n only.
MASE: "too few series" at 100 and 1,000 (D2). Coverage at 50 %: not available (the scale path drops its 50 % bounds before any file; rule 1 and the
default path write one 80 % range). Pinball 10 / 50 / 90 are in the results file, with the 80 % bounds used as the 10 % / 90 % quantiles and the point
forecast (a mean) at 50 %.

### Paired comparisons (development window; per-series squared scaled error, A minus B)

| panel | comparison | series | mean diff | bootstrap 95 % CI | Wilcoxon p | RMSSE A / B |
|---|---|---:|---:|---|---:|---|
| 100 | A2 rule 3 vs default path | 100 | -0.04341 | [-0.10291, 0.02361] | 0.018682 | 0.5444 / 0.568 |
| 1,000 | A2 rule 3 vs default path | 1,000 | -0.0419 | [-0.05479, -0.02986] | 0.000097 | 0.5631 / 0.5625 (+0.1 %) |
| 100 | A3 rule 3 vs rule 1 | 100 | -0.67221 | [-0.87664, -0.49906] | 0.0 (6 decimals) | 0.5448 / 0.906 |
| 1,000 | A3 rule 3 vs rule 1 | 1,000 | -0.46676 | [-0.51912, -0.41423] | 0.0 (6 decimals) | 0.5632 / 0.8286 |
| census | A3 rule 3 vs rule 1 | 863 | 0.00096 | [-0.0015, 0.00339] | 0.971358 | 0.5447 / 0.5422 |

At 1,000 the two A2 readings point different ways in size: RMSSE (mean of per-series root) is 0.1 % higher for rule 3, the mean squared scaled error
is lower for rule 3 with a bootstrap interval that excludes 0. Both are reported; neither is a verdict (development window).

### Smooth + erratic census, 863 series (D2, development window)

| method | RMSSE | MASE | bias | WAPE bottles | 80 % coverage (n) |
|---|---:|---:|---:|---:|---|
| seasonal naive | 0.8041 | 0.9427 | 0.1146 | 0.6568 | 0.9184 (5,134) |
| 13-week average | 0.5444 | 0.6808 | 0.0601 | 0.4609 | 0.883 (94) |
| rule 1 (ETS + Theta) | 0.5427 | 0.6769 | 0.0696 | 0.46 | 0.8938 (5,170) |
| rule 3 | 0.5452 | 0.6812 | 0.0941 | 0.4641 | 0.8944 (5,170) |

Per class: smooth (742) rule 3 RMSSE 0.5734, MASE 0.6972, rule 1 0.5698 / 0.6914; erratic (121) rule 3 0.3719 / 0.5831, rule 1 0.3766 / 0.5877.
6,888 common points. The worker put 14 of the 742 sample-smooth series into intermittent (it classifies at its first backtest origin).

### Faults found and fixed (harness only; no engine file touched)

1. **13-week average missing for smooth and erratic series.** The scale path fits `moving_average_13` only for series it classes intermittent or lumpy,
   so a "common points over all methods" table silently dropped every smooth / erratic series (census: 16 of 863 series left, n = 1,000: 994 of 1,000).
   Fix in the harness: worker rows kept as they are; the other series get the same 13-week average at the same holdout origins, computed by the harness
   and first checked equal to the worker's on every point where both exist (max difference 4.6e-7, the worker's 6-decimal rounding). Filled points carry
   no range (so its 80 % coverage n on the census is 94).
2. **Baselines overwritten by the CES run** (caught before scoring): the rule 3 + CES run also writes baseline rows; the harness now takes the
   baselines from the rule-3 run only.
No leakage, mapping, crash or memory fault was found: holdout start, actuals and series lists matched in every run.

### What the development run shows and does not show

Shows (development window only):
- The pipeline runs end to end on real Iowa data at 100, 1,000 and the 863-series census; no crash; peak memory under 1 GB per process at 1,000.
- Time at 1,000 series: rule 3 29.26 s, rule 1 19.56 s, rule 3 + CES 117.07 s, old default path 1,631.9 s.
- Rule 3 is well ahead of seasonal naive (RMSSE 0.5632 vs 0.8286 at 1,000) and only slightly ahead of the 13-week average (0.5632 vs 0.5743; paired
  interval excludes 0). On the intermittent / lumpy mix that is 99 % of the series, the 13-week average is the real competitor.
- Rule 1 kept seasonal naive at 100 and 1,000, so A3 there is rule 3 vs seasonal naive. On the census rule 1 (ETS + Theta) and rule 3 are level
  (RMSSE 0.5427 vs 0.5452; p 0.97).
- Ranges over-cover: rule 3's 80 % ranges cover 0.9047 / 0.9064 at 100 / 1,000 and 0.8944 on the census, above the 75-85 % band of R1. The default
  path's 0.8792 at 1,000 is also above 85 %.
- Bias is large and of opposite sign: rule 3 +0.2601 of mean actual at 1,000, the default path -0.671. At 100 one series that ordered 11,160 bottles
  in 2025 before the holdout and none in it accounts for most of rule 3's +2.16. B1 (no lower than -5 %) would pass for rule 3 and fail for the default path here.
- CES adds nothing at 100 / 1,000 (it only touches the 6 smooth / erratic series) and costs 4x the time.
Does not show:
- Anything about the final window, the claims' verdicts, or 10,000 / 100,000 series (not run).
- MASE at 100 / 1,000 (too few smooth / erratic series, D2); 50 % coverage (not written by the engine).
- Whether the method is good on this data in absolute terms: WAPE on bottles is 1.42 for rule 3 at 1,000 (errors larger than the volume), typical of
  case-size store ordering where most weeks are zero.

## Decision D7 after the development run

- **D7 (2026-11-14, after the development run, before the final window is sampled). Reporting added, no claim changed.** Besides central coverage, every results table also reports the share of actual values **above the upper bound** and **below the lower bound** of the 80 % and 90 % ranges, and bias is reported with its sign in both directions. Reason, measured on the development window by the author's own rerun of rule 3: on the 1,000-series sample the lower bound is 0 on 97.4 % of points and the actual value is 0 on 84.2 %, so the range can hardly be missed from below (1.6 % below, 7.8 % above, coverage 0.906); central coverage therefore overstates how wide the ranges are for slow movers. On the smooth + erratic census the ranges are too wide on both sides (5.3 % below, 5.2 % above, where 10 % each is nominal; coverage 0.895). R1's pass rule (75 to 85 % central coverage per class) is **not** changed; B1's pass rule is not changed. The development run also showed rule 3 over-forecasting (+26 % of mean actual at 1,000 series), which B1 does not test: it will be reported as a limit, not hidden.

## I5 final window (the test, one look)

> **Final window** (last week 2026-10-19, holdout 2026-08-31 to 2026-10-25). Every figure is copied from `docs/forecast/iowa-bench/results_final.json` / `.md`, written by `tools/iowa_bench.py score` (2026-11-15T04:15:53Z). One machine: Apple M4, 10 cores, 16.0 GB (an Apple M4 laptop, not a server); python 3.12.13, pandas 2.3.3, numpy 2.5.3, pyarrow 25.0.1, scipy 1.18.1, statsforecast 2.1.1, mlforecast 1.1.0, lightgbm 4.7.0; harness commit `f080312`, worker commit `f080312`. Each (size, method) was run once and is reported as it came out. No file under `forecast_worker/` was changed in this step.

### Claims (computed by `claims()` from the results file; the rules are the code's, committed before the final sample)

| claim | pass rule | measured | verdict | note |
|---|---|---|---|---|
| A1 | rule 3 overall RMSSE lower than both baselines (seasonal naive, 13-week average) at 10,000 series | rule 3 0.568; seasonal naive 0.8301; 13-week average 0.5722 | **PASS** |  |
| A2 | at 1,000 series rule 3 RMSSE not more than 1 % above the old default path's (reading 1), and the paired test (per-series squared scaled error, rule 3 minus default; bootstrap 95 % interval) does not show rule 3 worse, i.e. lower end of the interval not above 0 (reading 2). Both shown; both must pass; if they differ the verdict says so | RMSSE rule 3 0.5622 vs default 0.8437 (gap -33.36 %, literal |gap| <= 1 %: False); paired mean diff -0.56123, bootstrap 95 % [-0.64717, -0.48409], Wilcoxon p 0.0, rule 3 better on 812 series / default better on 188 | **PASS** | reading 1 passes, reading 2 passes |
| A3 | rule 3 overall RMSSE lower than rule 1 at 10,000 series | rule 3 0.568; rule 1 0.8301 | **PASS** |  |
| S1 | 10,000 series finish in under 15 min (900 s) on the Mac at 6 workers (rule 3, the default) | rule 3 325.8 s (5.43 min); rule 1 210.92 s | **PASS** |  |
| S2 | 100,000 series: the run finishes; time and peak memory recorded | finished in 3951.7 s; peak footprint (parent + workers) 15879.1 MB, parent 15879.1 MB; swap used max 4.94 GB | **PASS** |  |
| R1 | rule 3's 80 % ranges cover 75 to 85 % of holdout values per class, judged for classes with >= 100 series (D5): intermittent and lumpy on the 10,000 panel, smooth and erratic on the census | 10,000 smooth (n=44): no verdict (< 100 series); 10,000 erratic (n=8): no verdict (< 100 series); 10,000 intermittent (n=7098): 80 % coverage 0.9118 -> outside band; 10,000 lumpy (n=2850): 80 % coverage 0.9132 -> outside band; census smooth (n=671): 80 % coverage 0.8048 -> in band; census erratic (n=127): 80 % coverage 0.8058 -> in band | **FAIL** | ranges not validated on real data: 10,000 intermittent, 10,000 lumpy |
| B1 | overall bias (mean forecast minus mean actual, over mean actual) of rule 3 at 10,000 series no lower than -0.05 | overall +0.0841; per class smooth +0.0884, erratic -0.0191, intermittent +0.0900, lumpy +0.0741 | **PASS** |  |

### Samples (final window)

| list | series | smooth | erratic | intermittent | lumpy | sha256 of sorted ids |
|---|---:|---:|---:|---:|---:|---|
| in_100 | 100 | 1 | 0 | 71 | 28 | `535377829d310f729e19c0641e57e3122f74f14ad7e83d5c6e325fa3af64cf89` |
| in_1000 | 1,000 | 4 | 1 | 710 | 285 | `6eef909486693cbe8dbe1a5caf5975dd57d3dc8aa43ef0060211f01d646c0a48` |
| in_10000 | 10,000 | 44 | 8 | 7,098 | 2,850 | `b30635137f7241a7ea3fa3743399090b3d1984373ae51f4136cb5a6f8edd58cc` |
| in_100000 | 100,000 | 442 | 84 | 70,976 | 28,498 | `9afd7afa81fecfb7a39e15cedae2ff8e3c3eead22ccf16594502d51f66939e42` |
| census | 798 | 671 | 127 | 0 | 0 | `c2de42530f128c1e2b113df7a7c1a5463a3ecf89cd025e400a1d4a16e5a24739` |

### Headline per size (all series, points common to all methods of the panel)

| panel | method | RMSSE | bias (signed) | WAPE bottles | WAPE dollars | 80 % coverage (n) | above upper 80 | below lower 80 | 90 % coverage | above 90 | below 90 | 50 % coverage | 80 % width |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| n100 (800 pts / 100 series) | snaive | 0.8244 | 0.1489 | 1.4539 | 1.5797 | 0.9133 (600) | 0.0867 | 0 | 0.965 | 0.035 | 0 | 0.8783 | 8.7449 |
| n100 (800 pts / 100 series) | ma13 | 0.4901 | 0.0698 | 1.2439 | 1.4039 | 0.9175 (594) | 0.0825 | 0 | 0.9697 | 0.0303 | 0 | 0.8333 | 7.9172 |
| n100 (800 pts / 100 series) | rule1 | 0.5688 | 0.1166 | 1.1581 | 1.5076 | 0.97 (600) | 0.0167 | 0.0133 | — | — | — | — | 20.14 |
| n100 (800 pts / 100 series) | rule3 | 0.497 | 0.1743 | 1.2768 | 1.4408 | 0.92 (600) | 0.08 | 0 | 0.965 | 0.035 | 0 | 0.775 | 8.0864 |
| n100 (800 pts / 100 series) | rule3_ces | 0.4974 | 0.1744 | 1.2779 | 1.4421 | 0.9183 (600) | 0.0817 | 0 | 0.9633 | 0.0367 | 0 | 0.7783 | 8.0906 |
| n100 (800 pts / 100 series) | default | 0.4869 | 0.049 | 1.261 | 1.3977 | 0.9213 (800) | 0.0712 | 0.0075 | — | — | — | — | 12.9375 |
| n1000 (7,984 pts / 1,000 series) | snaive | 0.8437 | 0.008 | 1.3734 | 1.285 | 0.9104 (5,882) | 0.0893 | 0.0003 | 0.9549 | 0.0449 | 0.0002 | 0.8722 | 10.3227 |
| n1000 (7,984 pts / 1,000 series) | ma13 | 0.5677 | -0.0428 | 1.2281 | 1.1839 | 0.9094 (5,962) | 0.0906 | 0 | 0.9562 | 0.0438 | 0 | 0.8147 | 8.4395 |
| n1000 (7,984 pts / 1,000 series) | rule1 | 0.8437 | 0.008 | 1.3734 | 1.285 | 0.9315 (5,882) | 0.0284 | 0.0401 | — | — | — | — | 23.4254 |
| n1000 (7,984 pts / 1,000 series) | rule3 | 0.5622 | -0.0397 | 1.2366 | 1.1839 | 0.9075 (5,992) | 0.092 | 0.0005 | 0.9559 | 0.0439 | 0.0002 | 0.7525 | 8.8626 |
| n1000 (7,984 pts / 1,000 series) | rule3_ces | 0.5622 | -0.039 | 1.2373 | 1.1874 | 0.9077 (5,992) | 0.092 | 0.0003 | 0.9559 | 0.0439 | 0.0002 | 0.7527 | 8.8705 |
| n1000 (7,984 pts / 1,000 series) | default | 0.8437 | 0.008 | 1.3734 | 1.285 | 0.8458 (7,920) | 0.0703 | 0.0838 | — | — | — | — | 21.3861 |
| n10000 (79,908 pts / 10,000 series) | snaive | 0.8301 | 0.061 | 1.4548 | 1.5001 | 0.9109 (59,036) | 0.0884 | 0.0007 | 0.9562 | 0.0435 | 0.0003 | 0.8681 | 10.4076 |
| n10000 (79,908 pts / 10,000 series) | ma13 | 0.5722 | 0.0666 | 1.3345 | 1.3752 | 0.9119 (59,624) | 0.0881 | 0 | 0.9575 | 0.0425 | 0 | 0.8301 | 8.9213 |
| n10000 (79,908 pts / 10,000 series) | rule1 | 0.8301 | 0.061 | 1.4548 | 1.5001 | 0.9335 (59,036) | 0.0292 | 0.0374 | — | — | — | — | 22.2113 |
| n10000 (79,908 pts / 10,000 series) | rule3 | 0.568 | 0.0841 | 1.3469 | 1.3857 | 0.9114 (59,954) | 0.0879 | 0.0007 | 0.957 | 0.0426 | 0.0004 | 0.7519 | 9.3172 |
| n10000 | rule3_ces | — | — | — | — | — | — | — | — | — | — | — | — | *not run by design* |
| n10000 | default | — | — | — | — | — | — | — | — | — | — | — | — | *not run by design* |
| n10000 | rule3_v1 | — | — | — | — | — | — | — | — | — | — | — | — | *not run by design* |
| n100000 (799,228 pts / 100,000 series) | snaive | 0.8309 | 0.0624 | 1.4944 | 1.5353 | 0.9112 (590,172) | 0.0882 | 0.0006 | 0.9571 | 0.0427 | 0.0003 | 0.8686 | 10.1094 |
| n100000 (799,228 pts / 100,000 series) | ma13 | 0.5779 | 0.0515 | 1.3653 | 1.4221 | 0.9129 (596,434) | 0.0871 | 0 | 0.9579 | 0.0421 | 0 | 0.8162 | 8.775 |
| n100000 (799,228 pts / 100,000 series) | rule3 | 0.5733 | 0.0786 | 1.3772 | 1.4276 | 0.9126 (599,614) | 0.0868 | 0.0006 | 0.9575 | 0.0422 | 0.0003 | 0.7551 | 9.0888 |
| n100000 | rule1 | — | — | — | — | — | — | — | — | — | — | — | — | *not run by design* |
| n100000 | rule3_ces | — | — | — | — | — | — | — | — | — | — | — | — | *not run by design* |
| n100000 | default | — | — | — | — | — | — | — | — | — | — | — | — | *not run by design* |
| n100000 | rule3_v1 | — | — | — | — | — | — | — | — | — | — | — | — | *not run by design* |
| census (6,384 pts / 798 series) | snaive | 0.8217 | 0.1627 | 0.7019 | 0.6464 | 0.8103 (4,766) | 0.0919 | 0.0978 | 0.9068 | 0.047 | 0.0462 | 0.5143 | 81.5317 |
| census (6,384 pts / 798 series) | ma13 | 0.5757 | 0.1131 | 0.5091 | 0.5014 | 0.9167 (108) | 0.0833 | 0 | 0.963 | 0.037 | 0 | 0.75 | 39.8682 |
| census (6,384 pts / 798 series) | rule1 | 0.5909 | 0.1198 | 0.5081 | 0.4866 | 0.8626 (4,788) | 0.0702 | 0.0673 | — | — | — | — | 76.5995 |
| census (6,384 pts / 798 series) | rule3 | 0.5811 | 0.1209 | 0.5026 | 0.4775 | 0.8049 (4,788) | 0.1011 | 0.094 | 0.9006 | 0.052 | 0.0474 | 0.4891 | 61.3731 |

### Per class (D5: verdicts only for classes with at least 100 series; others show n)

| panel | class (series) | method | RMSSE | MASE | bias | WAPE bottles | 80 % coverage | above 80 | below 80 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n1000 | smooth (4, no verdict) | snaive | 1.0312 | too few | 0.0398 | 0.5249 | 0.75 | 0.1667 | 0.0833 |
| n1000 | smooth (4, no verdict) | ma13 | 0.6571 | too few | -0.05 | 0.3337 | — | — | — |
| n1000 | smooth (4, no verdict) | rule1 | 1.0312 | too few | 0.0398 | 0.5249 | 0.875 | 0.0417 | 0.0833 |
| n1000 | smooth (4, no verdict) | rule3 | 0.7051 | too few | -0.0285 | 0.374 | 0.7083 | 0.1667 | 0.125 |
| n1000 | smooth (4, no verdict) | rule3_ces | 0.7083 | too few | -0.0208 | 0.373 | 0.7917 | 0.1667 | 0.0417 |
| n1000 | smooth (4, no verdict) | default | 1.0312 | too few | 0.0398 | 0.5249 | 0.6562 | 0.125 | 0.2188 |
| n1000 | erratic (1, no verdict) | snaive | 0.0559 | too few | 0 | 0.2857 | 1 | 0 | 0 |
| n1000 | erratic (1, no verdict) | ma13 | 0.0382 | too few | 0.0989 | 0.1923 | — | — | — |
| n1000 | erratic (1, no verdict) | rule1 | 0.0559 | too few | 0 | 0.2857 | 1 | 0 | 0 |
| n1000 | erratic (1, no verdict) | rule3 | 0.0648 | too few | -0.1527 | 0.3677 | 1 | 0 | 0 |
| n1000 | erratic (1, no verdict) | rule3_ces | 0.0756 | too few | -0.1696 | 0.4282 | 0.8333 | 0 | 0.1667 |
| n1000 | erratic (1, no verdict) | default | 0.0559 | too few | 0 | 0.2857 | 1 | 0 | 0 |
| n1000 | intermittent (710) | snaive | 0.8836 | too few | -0.0196 | 1.5061 | 0.9097 | 0.0903 | 0 |
| n1000 | intermittent (710) | ma13 | 0.5973 | too few | -0.0607 | 1.3477 | 0.9107 | 0.0893 | 0 |
| n1000 | intermittent (710) | rule1 | 0.8836 | too few | -0.0196 | 1.5061 | 0.9387 | 0.0254 | 0.0359 |
| n1000 | intermittent (710) | rule3 | 0.5961 | too few | -0.035 | 1.3713 | 0.9088 | 0.0912 | 0 |
| n1000 | intermittent (710) | rule3_ces | 0.5961 | too few | -0.035 | 1.3713 | 0.9088 | 0.0912 | 0 |
| n1000 | intermittent (710) | default | 0.8836 | too few | -0.0196 | 1.5061 | 0.8209 | 0.0819 | 0.0972 |
| n1000 | lumpy (285) | snaive | 0.7443 | too few | 0.0642 | 1.535 | 0.9141 | 0.0859 | 0 |
| n1000 | lumpy (285) | ma13 | 0.4945 | too few | -0.0001 | 1.4455 | 0.9063 | 0.0937 | 0 |
| n1000 | lumpy (285) | rule1 | 0.7443 | too few | 0.0642 | 1.535 | 0.9141 | 0.0358 | 0.0501 |
| n1000 | lumpy (285) | rule3 | 0.4774 | too few | -0.0514 | 1.3877 | 0.9069 | 0.0931 | 0 |
| n1000 | lumpy (285) | rule3_ces | 0.4774 | too few | -0.0514 | 1.3877 | 0.9069 | 0.0931 | 0 |
| n1000 | lumpy (285) | default | 0.7443 | too few | 0.0642 | 1.535 | 0.9099 | 0.0411 | 0.049 |
| n10000 | smooth (44, no verdict) | snaive | 0.9784 | too few | 0.1429 | 0.6137 | 0.7647 | 0.098 | 0.1373 |
| n10000 | smooth (44, no verdict) | ma13 | 0.7005 | too few | 0.0721 | 0.4488 | — | — | — |
| n10000 | smooth (44, no verdict) | rule1 | 0.9784 | too few | 0.1429 | 0.6137 | 0.9255 | 0.0275 | 0.0471 |
| n10000 | smooth (44, no verdict) | rule3 | 0.7196 | too few | 0.0884 | 0.458 | 0.7576 | 0.1098 | 0.1326 |
| n10000 | erratic (8, no verdict) | snaive | 0.4601 | too few | 0.3776 | 0.8671 | 0.8542 | 0.0625 | 0.0833 |
| n10000 | erratic (8, no verdict) | ma13 | 0.3687 | too few | 0.0286 | 0.6791 | — | — | — |
| n10000 | erratic (8, no verdict) | rule1 | 0.4601 | too few | 0.3776 | 0.8671 | 0.875 | 0.0417 | 0.0833 |
| n10000 | erratic (8, no verdict) | rule3 | 0.3668 | too few | -0.0191 | 0.7277 | 0.75 | 0.125 | 0.125 |
| n10000 | intermittent (7098) | snaive | 0.8801 | too few | 0.0684 | 1.5267 | 0.9115 | 0.0885 | 0 |
| n10000 | intermittent (7098) | ma13 | 0.6045 | too few | 0.0586 | 1.4211 | 0.9114 | 0.0886 | 0 |
| n10000 | intermittent (7098) | rule1 | 0.8801 | too few | 0.0684 | 1.5267 | 0.9411 | 0.0255 | 0.0334 |
| n10000 | intermittent (7098) | rule3 | 0.6024 | too few | 0.09 | 1.442 | 0.9118 | 0.0882 | 0 |
| n10000 | lumpy (2850) | snaive | 0.7044 | too few | 0.017 | 1.5839 | 0.9117 | 0.0881 | 0.0001 |
| n10000 | lumpy (2850) | ma13 | 0.4904 | too few | 0.0802 | 1.4516 | 0.9129 | 0.0871 | 0 |
| n10000 | lumpy (2850) | rule1 | 0.7044 | too few | 0.017 | 1.5839 | 0.9148 | 0.0382 | 0.047 |
| n10000 | lumpy (2850) | rule3 | 0.4806 | too few | 0.0741 | 1.4489 | 0.9132 | 0.0868 | 0.0001 |
| n100000 | smooth (442) | snaive | 0.8701 | 1.0144 | 0.19 | 0.7163 | 0.8047 | 0.0929 | 0.1024 |
| n100000 | smooth (442) | ma13 | 0.5928 | 0.7185 | 0.0874 | 0.4858 | 0.9524 | 0.0476 | 0 |
| n100000 | smooth (442) | rule3 | 0.6027 | 0.7361 | 0.1132 | 0.4962 | 0.799 | 0.0977 | 0.1033 |
| n100000 | erratic (84, no verdict) | snaive | 0.5744 | too few | 0.1138 | 0.7024 | 0.8274 | 0.0794 | 0.0933 |
| n100000 | erratic (84, no verdict) | ma13 | 0.5062 | too few | 0.2141 | 0.6633 | 1 | 0 | 0 |
| n100000 | erratic (84, no verdict) | rule3 | 0.4661 | too few | 0.123 | 0.5726 | 0.8115 | 0.0734 | 0.1151 |
| n100000 | intermittent (70976) | snaive | 0.8833 | too few | 0.0709 | 1.5348 | 0.9121 | 0.0878 | 0 |
| n100000 | intermittent (70976) | ma13 | 0.6094 | too few | 0.0813 | 1.4185 | 0.9131 | 0.0869 | 0 |
| n100000 | intermittent (70976) | rule3 | 0.6073 | too few | 0.1111 | 1.4373 | 0.9134 | 0.0866 | 0 |
| n100000 | lumpy (28498) | snaive | 0.7006 | too few | 0.017 | 1.6226 | 0.9109 | 0.0891 | 0 |
| n100000 | lumpy (28498) | ma13 | 0.4994 | too few | -0.0156 | 1.4899 | 0.9126 | 0.0874 | 0 |
| n100000 | lumpy (28498) | rule3 | 0.4884 | too few | 0.0109 | 1.4935 | 0.9128 | 0.0872 | 0 |
| census | smooth (671) | snaive | 0.8678 | 1.0115 | 0.1548 | 0.683 | 0.8074 | 0.0949 | 0.0977 |
| census | smooth (671) | ma13 | 0.5883 | 0.7099 | 0.0764 | 0.4622 | 0.9222 | 0.0778 | 0 |
| census | smooth (671) | rule1 | 0.6118 | 0.7485 | 0.094 | 0.4766 | 0.8582 | 0.073 | 0.0688 |
| census | smooth (671) | rule3 | 0.6034 | 0.7355 | 0.1045 | 0.475 | 0.8048 | 0.1048 | 0.0904 |
| census | erratic (127) | snaive | 0.578 | 0.8664 | 0.2209 | 0.8407 | 0.8255 | 0.0761 | 0.0984 |
| census | erratic (127) | ma13 | 0.5092 | 0.862 | 0.3829 | 0.8544 | 0.8889 | 0.1111 | 0 |
| census | erratic (127) | rule1 | 0.4805 | 0.7867 | 0.3094 | 0.7401 | 0.8858 | 0.0551 | 0.0591 |
| census | erratic (127) | rule3 | 0.4633 | 0.753 | 0.2409 | 0.7053 | 0.8058 | 0.0814 | 0.1129 |

### Paired comparisons (per-series squared scaled error, A minus B)

| panel | comparison | series | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A / B | gap % |
|---|---|---:|---:|---|---:|---|---|---:|
| census | A3 rule3 vs rule1 | 798 | -0.02066 | [-0.03038, -0.01191] | 0.6256 | 370 / 428 | 0.5811 / 0.5909 | -1.66 |
| census | rule3 vs seasonal naive | 798 | -0.39747 | [-0.43862, -0.35847] | 0 | 700 / 98 | 0.5811 / 0.8217 | -29.29 |
| census | rule3 vs 13-week average | 798 | -0.00405 | [-0.02157, 0.01082] | 0.0054 | 366 / 429 | 0.5811 / 0.5757 | 0.93 |
| n100 | A2 rule3 vs default | 100 | -0.00353 | [-0.01765, 0.00865] | 0.143 | 42 / 58 | 0.497 / 0.4869 | 2.08 |
| n100 | A3 rule3 vs rule1 | 100 | -0.27478 | [-0.49811, -0.1143] | 0.0004 | 61 / 39 | 0.497 / 0.5688 | -12.63 |
| n100 | rule3 vs seasonal naive | 100 | -0.52213 | [-0.67398, -0.39065] | 0 | 88 / 12 | 0.497 / 0.8244 | -39.71 |
| n100 | rule3 vs 13-week average | 100 | -0.00628 | [-0.02036, 0.00657] | 0.6699 | 48 / 52 | 0.497 / 0.4901 | 1.42 |
| n1000 | A2 rule3 vs default | 1000 | -0.56123 | [-0.64717, -0.48409] | 0 | 812 / 188 | 0.5622 / 0.8437 | -33.36 |
| n1000 | A3 rule3 vs rule1 | 1000 | -0.56123 | [-0.64717, -0.48409] | 0 | 812 / 188 | 0.5622 / 0.8437 | -33.36 |
| n1000 | rule3 vs seasonal naive | 1000 | -0.56123 | [-0.64717, -0.48409] | 0 | 812 / 188 | 0.5622 / 0.8437 | -33.36 |
| n1000 | rule3 vs 13-week average | 1000 | -0.0138 | [-0.01918, -0.00832] | 0 | 528 / 472 | 0.5615 / 0.5672 | -0.99 |
| n10000 | A3 rule3 vs rule1 | 10000 | -0.51679 | [-0.53959, -0.49486] | 0 | 8024 / 1976 | 0.568 / 0.8301 | -31.58 |
| n10000 | rule3 vs seasonal naive | 10000 | -0.51679 | [-0.53959, -0.49486] | 0 | 8024 / 1976 | 0.568 / 0.8301 | -31.58 |
| n10000 | rule3 vs 13-week average | 10000 | -0.01278 | [-0.01507, -0.01044] | 0 | 5008 / 4992 | 0.568 / 0.5723 | -0.74 |
| n100000 | rule3 vs seasonal naive | 100000 | -0.49913 | [-0.50774, -0.48939] | 0 | 80604 / 19396 | 0.5733 / 0.8309 | -31.01 |
| n100000 | rule3 vs 13-week average | 100000 | -0.01352 | [-0.01661, -0.01152] | 0 | 49167 / 50833 | 0.5734 / 0.5781 | -0.81 |

### Information only (not part of any claim): rule 3 with calibration v3 (default) vs v1, same points

| panel | scope | calibration | RMSSE | bias | 80 % coverage | above 80 | below 80 | width 80 | 90 % coverage | above 90 | below 90 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| census | overall | v3 | 0.5811 | 0.1209 | 0.8049 | 0.1011 | 0.094 | 61.3731 | 0.9006 | 0.052 | 0.0474 |
| census | overall | v1 | 0.5811 | 0.1209 | 0.8574 | 0.0664 | 0.0762 | 72.468 | 0.9267 | 0.0405 | 0.0328 |
| census | smooth | v3 | 0.6034 | 0.1045 | 0.8048 | 0.1048 | 0.0904 | 63.3326 | 0.9014 | 0.0551 | 0.0435 |
| census | smooth | v1 | 0.6034 | 0.1045 | 0.852 | 0.0676 | 0.0805 | 71.9548 | 0.9232 | 0.0417 | 0.035 |
| census | erratic | v3 | 0.4633 | 0.2409 | 0.8058 | 0.0814 | 0.1129 | 51.0205 | 0.8963 | 0.0354 | 0.0682 |
| census | erratic | v1 | 0.4633 | 0.2409 | 0.8858 | 0.0604 | 0.0538 | 75.1792 | 0.9449 | 0.0341 | 0.021 |
| n1000 | overall | v3 | 0.5615 | -0.0378 | 0.9077 | 0.0918 | 0.0005 | 8.8596 | 0.956 | 0.0438 | 0.0002 |
| n1000 | overall | v1 | 0.5615 | -0.0378 | 0.904 | 0.0787 | 0.0173 | 9.9023 | 0.9478 | 0.0475 | 0.0047 |
| n1000 | intermittent | v3 | 0.5956 | -0.0322 | 0.9089 | 0.0911 | 0 | 8.8992 | 0.9552 | 0.0448 | 0 |
| n1000 | intermittent | v1 | 0.5956 | -0.0322 | 0.908 | 0.0779 | 0.0141 | 9.599 | 0.9486 | 0.0477 | 0.0038 |
| n1000 | lumpy | v3 | 0.4764 | -0.0505 | 0.907 | 0.093 | 0 | 7.2997 | 0.9585 | 0.0415 | 0 |
| n1000 | lumpy | v1 | 0.4764 | -0.0505 | 0.8947 | 0.0801 | 0.0251 | 9.0616 | 0.9474 | 0.0462 | 0.0064 |

### Timing and memory

| panel | method | series | status | wall s | series/s | load | backtest | tail | calibration | issue | peak footprint MB (parent + workers) | parent footprint MB | parent RSS MB | workers RSS MB (sum) | swap max GB |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| census | rule3 | 798 | finished | 47.8 | 16.7 | 1.5 | 19.5 | 1.2 | 2 | 20.4 | 1435.7 | 445.9 | 500.8 | 1301.7 | 2.62 |
| census | rule1 | 798 | finished | 26.5 | 30.14 | 1.6 | 20.1 | 0.1 | 0.2 | 2 | 1337.2 | 369.7 | 436.1 | 1279.2 | 2.62 |
| census | rule3_v1 | 798 | finished | 51 | 15.64 | 1.5 | 21.4 | 1.4 | 1.6 | 22.2 | 1447.5 | 457.2 | 512.2 | 1302.3 | 2.62 |
| n100 | rule3 | 100 | finished | 6.8 | 14.75 | 0.2 | 2.6 | 0.3 | 1.2 | 0.7 | 1119.7 | 184.9 | 242.8 | 1246.4 | 2.74 |
| n100 | rule1 | 100 | finished | 4 | 24.81 | 0.2 | 2.2 | 0 | 0.1 | 0 | 1028.3 | 104.1 | 143.8 | 1235.7 | 2.74 |
| n100 | rule3_ces | 100 | finished | 15.2 | 6.58 | 0.2 | 5.8 | 5.3 | 1.4 | 0.7 | 1137.6 | 199.4 | 254.5 | 1249.9 | 2.74 |
| n100 | default | 100 | finished | 183.9 | 0.54 | — | — | — | — | — | 216.9 | 207.5 | 290.7 | — | 2.74 |
| n1000 | rule3 | 1,000 | finished | 32.2 | 31.09 | 1.6 | 17.3 | 1.7 | 3 | 4.3 | 1621.3 | 557.7 | 613.7 | 1375.2 | 2.74 |
| n1000 | rule1 | 1,000 | finished | 20.9 | 47.8 | 1.6 | 16.5 | 0.1 | 0.2 | 0 | 1382.4 | 401.2 | 446 | 1292.7 | 2.74 |
| n1000 | rule3_ces | 1,000 | finished | 135.9 | 7.36 | 1.6 | 57.5 | 64.6 | 3.4 | 4.3 | 1537.4 | 469.6 | 581.3 | 1390.7 | 2.74 |
| n1000 | default | 1,000 | finished | 1566.3 | 0.64 | — | — | — | — | — | 777.2 | 768 | 922.8 | — | 2.74 |
| n1000 | rule3_v1 | 1,000 | finished | 31.1 | 32.15 | 1.6 | 17.4 | 1.8 | 2 | 4.3 | 1637.9 | 571.7 | 627.7 | 1377.9 | 2.62 |
| n10000 | rule3 | 10,000 | finished | 325.8 | 30.69 | 17.4 | 199.4 | 20.5 | 22.9 | 37.7 | 3835.2 | 1993.4 | 2031.2 | 1985.2 | 2.62 |
| n10000 | rule1 | 10,000 | finished | 210.9 | 47.41 | 17.4 | 179.5 | 1 | 1.3 | 0.4 | 4680 | 3198.3 | 3113.2 | 1771.4 | 2.62 |
| n10000 | rule3_ces | 10,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — |
| n10000 | default | 10,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — |
| n10000 | rule3_v1 | 10,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | rule3 | 100,000 | finished | 3951.7 | 25.31 | 189.4 | 2148.8 | 222.2 | 248.3 | 24.6 | 15879.1 | 15879.1 | 7673.8 | 3329.5 | 4.94 |
| n100000 | rule1 | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | rule3_ces | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | default | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — |
| n100000 | rule3_v1 | 100,000 | not run by design | — | — | — | — | — | — | — | — | — | — | — | — |

Log-log fit of wall seconds on series (panels 100 to 100,000 that finished; fitted by least squares on the logs): rule3: slope 0.93 (sizes [100, 1000, 10000, 100000], seconds [6.78, 32.16, 325.8, 3951.7]); rule1: slope 0.859 (sizes [100, 1000, 10000], seconds [4.03, 20.92, 210.92]).


### Run record, deviations and disclosures

- **Order and times (2026-11-15).** Harness commit `f080312` at 03:20:41 CET, before the sample; final sample drawn 03:20:51 CET (02:20:51 UTC); runs 02:21 to 04:15 UTC (03:21 to 05:15 CET); results commit `b9e5877` at 05:16:48 CET. Every (size, method) ran **once**; **no run was repeated, killed or stopped**. Every run's holdout start, actuals and series list matched the panel (leak check true on all five panels, 0 source rows after the last week read, max |worker y - panel y| 0.0).
- **Harness changes in this step (no file under `forecast_worker/` touched):** `--final-ok` guard; per-size method table; a resource watchdog (kills the tree if swap used passes 7 GB or free disk falls under 6 GB; never triggered); peak memory as physical footprint (`proc_pid_rusage`, compressed pages included) of parent plus workers; panel, holdout extraction and scoring in slices so 100,000 series fit (panel bytes proved equal to the old route: the development 1,000-series panel rebuilt with the new code has the same sha256 as `results_development.json`; unit tests show chunked = one pass and lean scoring = CSV scoring); D7 tail shares; 50 % coverage; claims and timing computed by code. Old score functions only gained extra output keys (tested); the development results were not re-scored.
- **Claim rules fixed in code before the sample (my reading of the plan's wording, stated so it can be challenged).** A2: rule 3 RMSSE not more than 1 % above the default path's (reading 1), and the paired bootstrap interval of rule 3 minus default not entirely above 0 (reading 2); both must pass. R1: per class with at least 100 series (D5): intermittent and lumpy on the 10,000 panel, smooth and erratic on the census (the panels where they reach 100). B1 and A1 to A3 and S1 at 10,000 series on rule 3 as the plan wrote. S1 is judged on rule 3 (rule 1 is shown).
- **The 100,000 memory estimate was wrong.** Rule fixed before the 10,000 run: estimate = the 10,000 run's peak footprint times 2.835 (the 100,000 / 10,000 ratio of SCALE_PATH §8.6, 8,636 / 3,046 MB on synthetic panels); 3,835.2 MB x 2.835 = about 10,873 MB, under the 11,000 MB line, so the run was started. **Measured peak footprint 15,879.1 MB** (parent alone, at its peak; RSS peak 7,673.8 MB understates it), swap used at most 4.94 GB, free disk at least 10.99 GB. The run finished on this 16 GB machine by using swap; it is above the 10 GB budget of SCALE_PATH §8.6, which was measured on 21 million rows (this panel has 45,430,716 weekly rows: Iowa series are about twice as long).
- **The old default path chose seasonal naive at 1,000 series** (`seasonal_naive_52`; at 100 it chose `ets`; in the development window it chose `lgbm_lags`). So A2 here compares rule 3 with an old path that fell back to a baseline: the default's RMSSE 0.8437, bias 0.008 and WAPE 1.3734 are exactly seasonal naive's. The same happened to rule 1 at 1,000 and 10,000 series (seasonal naive), so A3 at 10,000 is rule 3 against seasonal naive. The paired lines "A2", "A3" and "rule3 vs seasonal naive" at those sizes are therefore the same numbers.
- **Not run by design (plan §3):** old default path, rule 3 + CES, and the v1 information run at 10,000 and 100,000 series; rule 1 at 100,000. Not measured: the default path's time at 10,000 series.
- Wilcoxon p "0" means below 0.000001. MASE exists only where a class has 100 series (census; 100,000 panel smooth).

### What this shows and what it does not show

Shows (final window, store orders in one state, one machine):
- **Rule 3 against the 13-week average.** At 10,000 series rule 3 RMSSE is 0.568 and the 13-week average's 0.5722 (rule 3 lower by 0.74 %; paired interval [-0.01507, -0.01044] on the mean squared scaled error, but rule 3 is better on 5,008 series and worse on 4,992). At 100,000 series 0.5733 against 0.5779 (-0.81 %); at 1,000 0.5615 against 0.5672 on their common points (-0.99 %); on the census 0.5811 against 0.5757 (+0.93 %, the 13-week average lower, with the paired mean difference still negative, -0.00405). **On WAPE the 13-week average is the lower: 1.3345 against rule 3's 1.3469 at 10,000 series, 1.3653 against 1.3772 at 100,000.** Against seasonal naive rule 3 is far ahead (0.568 against 0.8301 at 10,000). The gain over a 13-week average is small; the claim A1 passes by the plan's rule, by a margin of 0.0042 RMSSE.
- **WAPE is above 1 for every method on the headline panels** (rule 3: 1.3469 bottles, 1.3857 dollars at 10,000): the absolute errors are larger than the volume ordered, as is expected when 80.61 % of the weeks of eligible series are zero (I2 profile, final window). RMSSE is scaled by each series' own history; WAPE is not, and the two rankings differ.
- **Bias in both directions, and it changes sign with the sample.** Rule 3's bias is +0.1743 at 100 series, -0.0397 at 1,000, +0.0841 at 10,000, +0.0786 at 100,000 (census +0.1209). At 10,000: smooth +0.0884, erratic -0.0191 (8 series, no verdict), intermittent +0.09, lumpy +0.0741. B1 (not below -5 %) passes at 10,000; at 1,000 series the overall bias -0.0397 is above the floor too, and the 13-week average there is -0.0428. The over-forecast (+8 to +9 % of mean actual at 10,000 and 100,000) is not tested by B1 and is reported here as a limit.
- **Ranges (R1 fails by the plan's rule).** Rule 3's 80 % ranges cover 0.9118 (intermittent, 7,098 series) and 0.9132 (lumpy, 2,850) at 10,000 series, above the 75 to 85 % band; overall 0.9114 with 0.0879 of actuals above the upper bound and 0.0007 below the lower bound (the lower bound is 0 for slow movers, so the lower tail cannot be missed). 90 % coverage 0.957 (nominal 0.9). The 50 % range covers 0.7519 (nominal 0.5), so it is far too wide. **For smooth and erratic series the 80 % range is in the band: 0.8048 (671 series) and 0.8058 (127 series) on the census**, with shares above / below of 0.1048 / 0.0904 (smooth) and 0.0814 / 0.1129 (erratic). Calibration v3 against v1 (information only): at 1,000 series 0.9077 against 0.904 (above 0.0918 / 0.0787, below 0.0005 / 0.0173); on the census 0.8049 against 0.8574 and mean width 61.3731 against 72.468. Rule 1 chose seasonal naive at 10,000 and its 80 % range covered 0.9335 with 0.0292 above and 0.0374 below.
- **Speed (S1 passes).** 10,000 series in 325.8 s (5.43 min) at 6 workers for rule 3, 210.92 s for rule 1. **100,000 series finished (S2 passes):** 3,951.7 s (65.9 min), 25.31 series/s, peak footprint 15,879.1 MB. Fitted log-log slope of seconds on series: 0.93 for rule 3 over 100 to 100,000 series, 0.859 for rule 1 over 100 to 10,000: close to linear. Series per second fell from 31.09 (1,000) and 30.69 (10,000) to 25.31 (100,000).
- The scale path against the old default path at 1,000 series: 32.16 s against 1,566.28 s.

Does not show:
- Nothing about consumer demand, other states, other products, or any machine other than this Apple M4 laptop (not a server; 6 workers on 10 cores; one run per cell, wall times on this Mac vary between identical runs).
- Whether rule 3 beats an old default path that had picked a real model: at 1,000 series the old path fell back to seasonal naive (see above), so A2 says "no worse than seasonal naive", and the development window (where the default chose `lgbm_lags`) had the two level.
- Per-class verdicts for smooth (44 at 10,000) and erratic (8) on the headline panels (D5); at 10,000 series MASE is not reported.
- That 100,000 series is comfortable: the run needed swap and a footprint of 15,879.1 MB on a 16 GB machine.
- Any claim that the ranges are honest for slow movers: central coverage of 0.91 there comes from the lower bound being 0, not from a calibrated two-sided interval.
