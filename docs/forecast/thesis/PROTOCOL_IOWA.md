# Forecast Iowa Case Study Protocol (repo copy, PROTOCOL_IOWA)

**Fixed 2026-11-15 before any monthly or warehouse-level model was fitted.**

This is the protocol of the Iowa case study, copied unchanged from the control repository's page "Forecast Iowa Case Study Protocol 2026-11-15"
(wikilinks replaced by plain text; the status table at its end is that page's and is not maintained here). Sections 1 to 8 are the binding rules;
no rule below was changed in package C1. Section "C1 measured" at the end records what the data build found and fixes the factor list.
It sits next to the thesis protocol `PROTOCOL.md`; datasets, reserved blocks, availability dates and the `--final` ledger work as described there.
Code: `forecast_worker/experiments/iowa_monthly.py` (tables, groups, eligibility, items, profile), `iowa_sources.py` (factors),
`datasets.py` (`iowa_monthly` loader), `tools/iowa_ingest.py --monthly` (monthly table from the raw zips). Tests: `forecast_worker/tests/test_iowa_c1.py`.
The category-group mapping is `docs/forecast/thesis/iowa/category_groups.csv` (names only).

---

# Forecast Iowa Case Study Protocol (2026-11-15)

Author 2026-11-15: "yes go. write the plan and do properly without drifting this time." Written by the author **before any monthly or warehouse-level model has been run on this data**.

> **Trace (rule 1 of the control page).** This case study closes two things and nothing else: (a) the company standard, by running every Predictivio capability on one company-like dataset; (b) the thesis's missing end-to-end example, by taking one dataset through RQ1 to RQ4. Any task that does not serve (a) or (b) is not started.

## 1. What the data is here

Iowa's state warehouse sells spirits to licensed stores. Each invoice line is a sale by the wholesaler: date, store (customer), county (region), category and item (product), vendor (supplier), bottles, dollars. 35,287,710 distinct records, 2012-01-03 to 2026-10-30, CC BY 4.0. Already ingested (`derived/weekly_store_item.parquet`, commit `0af6d55`).

**Disclosures that go into the thesis as stated facts:**
1. Iowa was chosen on 14 November 2026, after the first four datasets had been evaluated.
2. Weekly store × item forecasts for 31 August to 25 October 2026 were scored on 15 November (the scale benchmark). No monthly, category-level or warehouse-level model existed then. The reserved block below overlaps those two months; it is therefore "not tuned on, but not unseen at store level".
3. These are sales by a wholesaler to stores, in one US state, for one product family.

## 2. Series and levels (monthly track)

- **Targets:** revenue = sum of `sales_dollars`; volume = sum of `sales_bottles`. Calendar months, 2012-01 to 2026-10 (178 months; October 2026 is complete to the 30th and is kept).
- **Planning levels:** total → category group → category; total → county. Bottom level for reconciliation: category × county.
- **Category group:** a fixed mapping from `category_name` keywords to at most 10 groups (whiskey, vodka, rum, tequila and mezcal, gin, brandy, liqueurs and cordials, cocktails and ready-to-drink, other). The mapping table is written and committed in C1 from names only, before any forecast.
- **Eligible bottom series:** at least 60 months of history before the reserved block and a positive value in at least 90 % of the last 36 development months. The rest are summed into one "other" series per parent so that every level still adds up. Counts are reported in C1; these thresholds are not changed afterwards.
- **Publication rule:** a month's sales are known 10 days after the month ends (the state updates monthly; the harness measures the gap).

## 3. Split

| Block | Months | Use |
|---|---|---|
| Development | 2012-01 to 2025-10 | everything except the final run |
| Reserved | **2025-11 to 2026-10** (12 months) | opened once, by the harness's `--final` path, recorded in the ledger |

Development origins: rolling monthly origins over the last 36 development months, horizons 1, 3, 6, 12, as in the existing protocol (`docs/forecast/thesis/PROTOCOL.md`). Same harness, same metrics (MASE, RMSSE, bias, WAPE, pinball, interval score, coverage), same paired tests with Holm correction.

## 4. External factors (RQ1): fixed groups, fixed before any model run

| Group | Factors | Source | Known at forecast time |
|---|---|---|---|
| F1 Calendar | US public holidays per month, number of Mondays to Fridays, month of year, a 2020-03 to 2021-05 lockdown marker | computed | always |
| F2 Prices | consumer price index (all items), alcohol consumer prices (US and Midwest) | ALFRED (CPIAUCNS, with revision history); BLS series from the catalogue | publication date; catalogue series by their recorded delay |
| F3 Household money | consumer sentiment, unemployment rate, average hourly earnings, gasoline price | ALFRED (UMCSENT, UNRATE); catalogue (earnings, gasoline) | as above |
| F4 Spending elsewhere | US retail sales: total, food and beverage stores, food services and drinking places | ALFRED (RSAFSNA, RSDBSN, RSFSDPN, with revision history) | publication date |
| F5 Iowa economy | Iowa unemployment rate, Iowa non-farm employment, corn and soybean prices | FRED / ALFRED (to download, free) | publication date |
| F6 Weather | Iowa statewide monthly mean temperature, precipitation, snowfall where available | NOAA public climate data (to download, free, public domain) | month end + 10 days |
| F7 News | GDELT US themes already on disk (volume and tone) | on disk | daily, lagged one day |

Rules:
- At most **25 factor series in total**; the exact series list is written into the repo protocol in C1 **before any model is fitted**, with source, id, first and last month, and publication delay.
- A factor value may be used only if it was published by the forecast date. Where the revision history exists, the value as first known is used; where it does not (catalogue series), the recorded delay is applied and the thesis states that revisions are not covered.
- Comparison inside one model family (LightGBM with the harness's inner validation): history only → + F1 → + F1 and each of F2 to F7 separately → all. Reference models: seasonal naive, AutoETS.
- **Controls:** 10 random-walk placebos per group and a shifted-by-12-months copy, as in RQ1.
- **Confirmatory claim (one):** "history + F1 calendar has lower pooled MASE than history only at category level", tested at horizons 1, 3, 6, 12 with Holm. Everything about F2 to F7 is exploratory and is labelled so.
- A negative result is reported as it comes.

## 5. The other questions on the same data

- **RQ2 (ranges and levels):** independent vs bottom-up vs MinT across total / group / category / county; 80 % and 90 % ranges from the harness's conformal methods; coverage and interval score by horizon and level. Exploratory, as in the existing RQ2.
- **RQ3 (decisions):** the warehouse's stock of each **item** (demand = bottles ordered by all stores, weekly). Items: the 300 with the highest development-period bottles. Policies: fixed rule, point forecast, quantile forecast, exactly as defined in the existing RQ3. Costs are **stated inputs** (holding 1 per unit-week, shortage 10, order 5, lead time 1 week, review 1 week); a sensitivity table varies shortage cost and lead time. The pre-registered comparison is the existing `base_all` family with Holm.
- **RQ4 (report):** fact sheets from the Iowa analysis (at least 24), deterministic template report vs the Analyst (Claude Sonnet 5.5 through the Claude API, author-approved; cap **$3.00** for this package; cost recorded). Automatic checker plus the audit of its flags, since 98.9 % of its flags were false alarms last time. The human rating kit is produced for the author.

## 6. The product run (company standard)

One Iowa monthly file (date, category group, category, county, revenue, bottles) is taken through the **running product**, locally, by its own API, not through the experiment harness: upload → profile and column mapping → confirmed specification (monthly, horizon 12, target revenue) → baselines → model selection → ranges → model approval → issue → outside indicators and driver screen → business analysis (plan vs actual against a simple budget file, scenarios) → decision paper → proposals → approval → write to the demo ledger. Each stage is recorded as worked / worked with a defect / missing, against the Predictivio capability table. Defects found are listed, not silently fixed; fixes are a separate, sized package.

## 7. Packages, in order, one at a time

| # | Package | Closes | Output | Forecasting? |
|---|---|---|---|---|
| C1 | Data build: monthly level tables, category-group mapping, factor downloads and the fixed factor list, harness loader, profile; this protocol copied into the repo and committed | all | tables, counts, factor list | **none** |
| C2 | RQ1 factors on development data | RQ1, external-factor standard | results file, placebo table | development only |
| C3 | Product run against the Predictivio table | company standard | stage-by-stage record, defect list | product pipeline |
| C4 | RQ2 levels and ranges on development data | RQ2 | results file | development only |
| C5 | RQ3 warehouse stock simulation on development data | RQ3 | cost tables | development only |
| C6 | RQ4 report comparison | RQ4 | results, rating kit | none |
| C7 | Final run on the reserved block, once, for C2, C4, C5; evidence tables per question | all | final results, ledger entry | reserved, one look |

Gates: the author reads each package's result and re-runs its tests before the next starts. Before C7 the author confirms that no rule above changed.

## 8. Not in this case study

No new speed work, no store-level forecasting, no new product features beyond defect fixes approved by the author, no deployment, no push.

## Status table (the single place progress is reported from)

| Package | State | Evidence |
|---|---|---|
| C1 | running (started 13:12 CET 15 Nov) | |
| C2 | not started | |
| C3 | not started | |
| C4 | not started | |
| C5 | not started | |
| C6 | not started | |
| C7 | not started | |

## Change log
### 2026-11-15 — protocol written, author go
- Written before any monthly or warehouse-level model exists. Downloads approved in chat: Iowa state series (FRED) and NOAA weather.

## Related


---

## C1 measured (package C1, 2026-11-15; no forecasting, no model fitting)

All figures below come from files written by the C1 tools in `derived/monthly/` (outside git) and are computed from **development months (2012-01 to 2025-10)** unless a line says otherwise. The 12 reserved months (2025-11 to 2026-10) exist in the data files; their values are not printed, plotted or summarised in this package.

### C1.1 Records, bottles and dollars: reconciliation

The monthly table is built straight from the 15 raw zips by `tools/iowa_ingest.py --monthly` (calendar month of `ordered_on`; whole-row duplicates dropped once per year exactly as the weekly ingest does; records, not physical lines). It is compared with `ingest_report.json` (weekly ingest, commit `0af6d55`) and with `weekly_store_item.parquet`.

| Year | Records kept | Duplicates dropped | Equal to ingest report (records, duplicates, bottles exact) | Bottles | Dollars |
|---|---:|---:|---|---:|---:|
| 2012 | 2,082,059 | 0 | yes | 19,917,404 | 255,203,313.57 |
| 2013 | 2,063,763 | 0 | yes | 19,934,692 | 258,103,792.82 |
| 2014 | 2,097,796 | 0 | yes | 20,666,259 | 270,587,738.09 |
| 2015 | 2,184,483 | 0 | yes | 21,572,443 | 284,328,572.11 |
| 2016 | 2,279,893 | 0 | yes | 22,670,318 | 299,447,564.85 |
| 2017 | 2,291,276 | 0 | yes | 23,990,017 | 314,530,044.81 |
| 2018 | 2,355,558 | 0 | yes | 25,435,040 | 334,216,843.07 |
| 2019 | 2,380,345 | 0 | yes | 26,844,339 | 349,220,341.63 |
| 2020 | 2,614,365 | 533,380 | yes | 29,841,264 | 396,663,131.66 |
| 2021 | 2,622,712 | 475,994 | yes | 31,203,537 | 428,123,535.40 |
| 2022 | 2,564,565 | 394,404 | yes | 30,432,023 | 428,780,003.49 |
| 2023 | 2,639,557 | 0 | yes | 31,263,866 | 446,070,662.52 |
| 2024 | 2,590,975 | 0 | yes | 31,390,251 | 447,235,413.62 |
| 2025 | 2,490,613 | 516,986 | yes | withheld (year holds reserved months) | withheld |
| 2026 | 2,029,750 | 14 | yes | withheld (year holds reserved months) | withheld |

Total records kept **35,287,710** (= the weekly ingest's 35,287,710), duplicates dropped 1,920,778; every year equal: **True**. No record was dropped for a bad date, store, item or bottles field (as in the weekly ingest).

Dollars: the ingest report holds no dollar sums, so dollars are reconciled week by week against the weekly parquet: 773 ISO weeks compared, maximum absolute difference in bottles **0.0**, in lines **0**, in dollars **9.31e-10** (floating-point rounding); the only week not in the weekly table is 2026-10-26 (the incomplete week the weekly ingest drops; it is inside the calendar month 2026-10 and is kept here, as the protocol says). Dollar totals of 2025 and 2026 are not written anywhere because those years contain reserved months. *Disclosure:* the first run of the monthly ingest on 2026-11-15 wrote per-year dollar totals for 2025 and 2026 into its own report and the implementer displayed them once while checking the reconciliation (annual aggregates, not months); the tool was changed to withhold them and re-run. No per-month reserved value was displayed.

**Text fields.** `county_name` and `category_name` are upper-cased, trimmed and whitespace-collapsed. A scan of all 15 raw files found 101 distinct raw county strings and 108 distinct raw category strings; each is also 101 / 108 after normalisation, so **no variants were merged** (no spelling variants exist in this data beyond what the cleaning rules below handle). One line (2018, `EL PASO`, not an Iowa county) is treated as a missing county.

**Missing fields** (lines, of 35,287,710): county missing 164,451, of which 162,322 filled from the store's county (store has exactly one county in the data) and 2,129 left as county UNKNOWN; 5 stores appear in more than one county. Category: no code and no name 17,000 lines (2012: 284, 2013: 298, 2014: 480, 2015: 773, **2016 JSON: 6,388**, 2017: 3,130, 2018: 2,021, 2019: 2,918, 2020: 682, 2026: 26), all put in category NO CATEGORY / group other; name missing but code present 8,066 lines, of which 5,749 were given the name that the same code carries in the same calendar year when that year-code pair has exactly one name, the rest (2,317) go to NO CATEGORY too. Total lines in NO CATEGORY: 19,317. Codes are not stable across the 2016 taxonomy change (the same code means different names before and after), so a name is never inferred from a code across years.

### C1.2 Level counts and eligibility (protocol section 2)

Rule as written: a bottom series (category x county) is eligible with at least 60 months of history before 2025-11 (months from its first positive month to 2025-10) and revenue > 0 in at least 90 % of the last 36 development months (2022-11 to 2025-10), i.e. at least 33 of 36. Computed from development months only. Ineligible bottom series are summed into one remainder series per category, `(category, OTHER)`, so total, group and category are exact sums of the panel's bottom series. The thresholds are not changed.

| Level | Series (2012-01..2026-10 grid, zero-filled) | Pass the same test | Fail |
|---|---:|---:|---:|
| total | 1 | 1 | 0 |
| category group | 9 | 9 | 0 |
| category | 102 | 44 | 58 |
| county (99 counties + UNKNOWN) | 100 | 99 | 1 |
| category x county (all cells) | 9019 | 3210 | 5809 |

Share of **development revenue** carried by the 3210 eligible category x county series: **89.08 %** (bottles 86.42 %); the other 5809 cells (10.92 % of revenue) form the remainder series. The loader panel (`iowa_monthly`) has **3312 bottom series** = 3210 eligible cells + 102 remainder series (one per category); 58 of the 102 categories have no eligible cell, so their only bottom series is the remainder. Levels in the panel: total 1, group 9, category 102, county 100 (99 counties + UNKNOWN; **plus OTHER = the sum of all remainder series**, which the harness builds as a 101st county node), category x county 3312.

**What the rule does to this data (reported, not adjusted).**
1. **The state re-coded its product categories in 2016.** 49 old-taxonomy categories have their last sale before 2017 (most common last month 2016-08: 43 categories) and 26 categories start in 2016 (most common first month 2016-08: 15); only 69 categories exist from 2012-01. Names and codes both changed; the group level is unaffected. Of 102 categories only 44 pass the rule; 58 fail it, 58 of them have no positive month in the last 36 development months (together 10.59 % of development revenue). They stay in the panel as remainder series so the category level is still the exact category total; whether the confirmatory claim ("at category level") should use all 102 series or only the 44 that pass is not decided here. The author decides before C2.
2. **The panel's county series are not the true county totals.** A county's panel series is the sum of its eligible cells only (the ineligible cells of every county sit in the OTHER node), so it carries 89.08 % of true development county revenue overall, but 58.4-59.8 % in 2012-2015 and 99.3-99.6 % in 2017-2025 (2016: 73.8 %), because the old-taxonomy cells are ineligible: a taxonomy-induced level break around 2016 in every county series. The exact county totals are in `monthly_county.parquet` (all categories, UNKNOWN county kept). The category, group and total series of the panel are exact. An alternative that keeps the rule's wording (one remainder per parent) for the county branch would give two bottom sets (a remainder per category for the category branch, a remainder per county for the county branch); that is a design change and is left to the author.
3. The 2025-10-27 week and months: development ends with the month 2025-10; the item table below uses the protocol's "weeks before 2025-11-01" by the week's Monday label.

### C1.3 Category groups (protocol section 2)

`docs/forecast/thesis/iowa/category_groups.csv` lists every distinct `category_name` in the data (108 names including the empty name) with its canonical category, group, first and last year (names and years only, no sales). Decided from the names alone by the first matching keyword rule in `iowa_monthly.GROUP_RULES`; the CSV is what the code reads (an unknown name maps to **other**), and a test keeps CSV and rule identical. Pure renames (same words, spelling or order) share one canonical category: AMERICAN/IMPORTED CORDIALS & LIQUEUR -> LIQUEURS, AMERICAN/IMPORTED DISTILLED SPIRIT SPECIALTY -> SPIRITS, AMARETTO - IMPORTED -> IMPORTED AMARETTO, SCHNAPPS - IMPORTED -> IMPORTED SCHNAPPS. Other old/new pairs (e.g. VODKA 80 PROOF vs AMERICAN VODKAS) are different names and stay different categories; they are joined only at group level.

| Group | Names in the CSV | Canonical categories | Share of development revenue |
|---|---:|---:|---:|
| whiskey | 15 | 15 | 31.62 % |
| vodka | 11 | 11 | 22.78 % |
| rum | 8 | 8 | 10.61 % |
| tequila and mezcal | 4 | 4 | 7.46 % |
| gin | 6 | 6 | 2.41 % |
| brandy | 9 | 9 | 4.20 % |
| liqueurs and cordials | 36 | 32 | 15.38 % |
| cocktails and ready-to-drink | 2 | 2 | 1.85 % |
| other | 17 | 15 | 3.69 % |

Ambiguous decisions (made from the name, flagged): all SCHNAPPS, CREME DE ..., TRIPLE SEC, AMARETTO, ANISETTE and ROCK & RYE are **liqueurs and cordials**; WHISKEY LIQUEUR is a liqueur, not a whiskey; flavoured brandies (APRICOT, BLACKBERRY, CHERRY, PEACH BRANDIES) are **brandy**; AMERICAN SLOE GINS are **gin**; NEUTRAL GRAIN SPIRITS (plain and flavoured), AMERICAN ALCOHOL, IOWA DISTILLERIES, the DISTILLED SPIRITS SPECIALTY pairs, special-order, delisted, decanter and package categories and HIGH PROOF BEER are **other**; PUERTO RICO & VIRGIN ISLANDS RUM is rum (word-boundary match, VIRGIN is not a gin).

### C1.4 The 300-item list for RQ3 (protocol section 5)

`weekly_item_bottles.parquet`: bottles per item per ISO week (Monday label) summed over all stores, from the weekly table (sha256 `17b6718d70c234b2...`). Development = weeks labelled before 2025-11-01: 722 weeks (2012-01-02 to 2025-10-27; that last week spans into November and counts as development by its label), 15,183 items with a development sale. `top300_items.csv` ranks the 300 items with the most development bottles (ties by item number): they carry **69.8 %** of all development bottles (237,580 to 17,465,616 bottles each). Zero-week share per item = weeks without a positive net sale between the item's first positive development week and 2025-10-27 (an absent week counts as zero): min 0.000, p25 0.0015, median 0.0069, p75 0.0237, max 0.831; 6 of the 300 have a share above 50 % and 1 first sold after 2022-01-01. The list and its table stay outside git (they carry volumes).

### C1.5 Development profile (descriptive only)

166 development months; 12 reserved months exist and are not profiled.

| Year | Revenue (USD) | Bottles | USD per bottle |
|---|---:|---:|---:|
| 2012 | 255,203,314 | 19,917,404 | 12.81 |
| 2013 | 258,103,793 | 19,934,692 | 12.95 |
| 2014 | 270,587,738 | 20,666,259 | 13.09 |
| 2015 | 284,328,572 | 21,572,443 | 13.18 |
| 2016 | 299,447,565 | 22,670,318 | 13.21 |
| 2017 | 314,530,045 | 23,990,017 | 13.11 |
| 2018 | 334,216,843 | 25,435,040 | 13.14 |
| 2019 | 349,220,342 | 26,844,339 | 13.01 |
| 2020 | 396,663,132 | 29,841,264 | 13.29 |
| 2021 | 428,123,535 | 31,203,537 | 13.72 |
| 2022 | 428,780,003 | 30,432,023 | 14.09 |
| 2023 | 446,070,663 | 31,263,866 | 14.27 |
| 2024 | 447,235,414 | 31,390,251 | 14.25 |
| 2025 (Jan-Oct) | 348,472,535 | 25,164,569 | 13.85 |

Full-year revenue growth 2012 to 2024: 75.2 %. Share of annual revenue by calendar month (2012-2024, %): 1: 6.7, 2: 7.1, 3: 7.7, 4: 7.9, 5: 8.5, 6: 8.8, 7: 8.2, 8: 8.5, 9: 8.1, 10: 9.8, 11: 8.4, 12: 10.1.
 Top 5 / top 10 counties carry 49.8 % / 65.2 % of development revenue; top 5 / top 10 categories 41.3 % / 59.6 %. Of 9019 category x county cells the median has 66.3 % zero development months; 60.8 % of cells have more than half of their months at zero.

### C1.6 Final external factor list (protocol section 4) - FIXED 2026-11-15

Fixed before any model was fitted. **22 series** (at most 25); the F1 calendar columns do not count. No factor was changed, added or dropped after seeing any relation to a target (none was examined). `first`/`last` are the first and last month the cached file holds (all cover 2012-01 onward except the GDELT phrases, which start 2017-01); `delay` = days after the month ends used when the file has no release date for a month (measured median over genuine releases for vintage series: months that ALFRED stored only when its storage began are back-filled with this delay, basis `backfill_delay`; the weather rule is the protocol's 10 days; GDELT 1 day as in rq1; gasoline the catalogue's recorded 20 days).

| Id | Group | Title | First | Last | Delay (days) | Revision history | Source | Availability basis |
|---|---|---|---|---|---:|---|---|---|
| CPIAUCNS | F2 | CPI all items, all urban consumers, US city average | 1913-01 | 2026-10 | 24 | yes (ALFRED vintages) | ALFRED (cached by rq1, reused) | backfill_delay,vintage |
| fred.cusr0000saf116 | F2 | CPI alcoholic beverages, US city average (catalogue; the NSA US index is not in the catalogue) | 2000-01 | 2026-10 | 15 | yes (ALFRED vintages) | catalogue, FRED/ALFRED or BLS (fetched 2026-11-15) | backfill_delay,vintage |
| fred.cuur0200saf116 | F2 | CPI alcoholic beverages, Midwest region | 2000-01 | 2026-10 | 15 | no (revisions not covered) | catalogue, FRED/ALFRED or BLS (fetched 2026-11-15) | backfill_delay,vintage |
| UMCSENT | F3 | University of Michigan consumer sentiment | 1952-11 | 2026-09 | 0 | yes (ALFRED vintages) | ALFRED (cached by rq1, reused) | backfill_delay,vintage |
| UNRATE | F3 | US civilian unemployment rate | 1948-01 | 2026-10 | 7 | yes (ALFRED vintages) | ALFRED (cached by rq1, reused) | backfill_delay,vintage |
| fred.ces0500000003 | F3 | Average hourly earnings, all employees, total private | 2006-03 | 2026-10 | 7 | yes (ALFRED vintages) | catalogue, FRED/ALFRED or BLS (fetched 2026-11-15) | backfill_delay,vintage |
| bls.apu00007471a | F3 | Gasoline, all types, per gallon, US city average | 2007-01 | 2026-10 | 20 | no (revisions not covered) | catalogue, FRED/ALFRED or BLS (fetched 2026-11-15) | delay |
| RSAFSNA | F4 | Advance retail sales: retail trade and food services | 1992-01 | 2026-09 | 17 | yes (ALFRED vintages) | ALFRED (cached by rq1, reused) | backfill_delay,vintage |
| RSDBSN | F4 | Advance retail sales: food and beverage stores | 1992-01 | 2026-09 | 45 | yes (ALFRED vintages) | ALFRED (cached by rq1, reused) | backfill_delay,vintage |
| RSFSDPN | F4 | Advance retail sales: food services and drinking places | 1992-01 | 2026-09 | 45 | yes (ALFRED vintages) | ALFRED (cached by rq1, reused) | backfill_delay,vintage |
| IAUR | F5 | Unemployment rate in Iowa | 1976-01 | 2026-09 | 20 | yes (ALFRED vintages) | ALFRED (downloaded 2026-11-15) | backfill_delay,vintage |
| IANA | F5 | All employees, total nonfarm, Iowa | 1990-01 | 2026-09 | 20 | yes (ALFRED vintages) | ALFRED (downloaded 2026-11-15) | backfill_delay,vintage |
| PMAIZMTUSDM | F5 | Global price of corn (US dollars per metric ton) | 1980-01 | 2026-09 | 40 | yes (ALFRED vintages) | ALFRED (downloaded 2026-11-15) | backfill_delay,vintage |
| PSOYBUSDM | F5 | Global price of soybeans (US dollars per metric ton) | 1980-01 | 2026-09 | 40 | yes (ALFRED vintages) | ALFRED (downloaded 2026-11-15) | backfill_delay,vintage |
| noaa.ia.tmean_f | F6 | Iowa statewide mean temperature (deg F), nClimDiv | 1895-01 | 2026-10 | 10 | no (revisions not covered) | NOAA NCEI nClimDiv (downloaded 2026-11-15) | delay |
| noaa.ia.precip_in | F6 | Iowa statewide precipitation (inches), nClimDiv | 1895-01 | 2026-10 | 10 | no (revisions not covered) | NOAA NCEI nClimDiv (downloaded 2026-11-15) | delay |
| us_consumer_spending:vol | F7 | GDELT English-language news: volume share of the phrase "consumer spending" (monthly) | 2017-01 | 2026-10 | 1 | no (revisions not covered) | GDELT (cached by rq1, reused) | delay |
| us_consumer_spending:tone | F7 | GDELT English-language news: average tone of the phrase "consumer spending" (monthly) | 2017-01 | 2026-10 | 1 | no (revisions not covered) | GDELT (cached by rq1, reused) | delay |
| us_layoffs:vol | F7 | GDELT English-language news: volume share of the phrase "layoffs" (monthly) | 2017-01 | 2026-10 | 1 | no (revisions not covered) | GDELT (cached by rq1, reused) | delay |
| us_layoffs:tone | F7 | GDELT English-language news: average tone of the phrase "layoffs" (monthly) | 2017-01 | 2026-10 | 1 | no (revisions not covered) | GDELT (cached by rq1, reused) | delay |
| us_retail_sales:vol | F7 | GDELT English-language news: volume share of the phrase "retail sales" (monthly) | 2017-01 | 2026-10 | 1 | no (revisions not covered) | GDELT (cached by rq1, reused) | delay |
| us_retail_sales:tone | F7 | GDELT English-language news: average tone of the phrase "retail sales" (monthly) | 2017-01 | 2026-10 | 1 | no (revisions not covered) | GDELT (cached by rq1, reused) | delay |

**F1 calendar** (computed, always known; its 10 columns do not count toward the 25): `holidays` (US federal holidays falling in the month, on their legal date, Juneteenth from 2021), 0/1 columns `thanksgiving` (4th Thursday of November), `christmas`, `new_year`, `independence_day`, `labor_day` (1st Monday of September), `memorial_day` (last Monday of May), `weekdays` (Monday to Friday days), `month_of_year`, `lockdown` (2020-03 to 2021-05).

Notes. (1) Alcohol CPI: the catalogue has the SA US city average (`fred.cusr0000saf116`, 2000-01 on in the fetched file) and the Midwest region NSA (`fred.cuur0200saf116`); the NSA US city average exists in the catalogue only as `bls.cuur0000saf116` from 2017-01 (too short for 2012-start development months), so the SA series is used and named as such. Midwest here is the BLS Midwest region (not the size-class series). (2) Iowa unemployment and employment use the seasonally adjusted series (IAUR, IANA); corn and soybeans are the IMF monthly world prices on FRED (PMAIZMTUSDM, PSOYBUSDM), not Iowa prices. (3) **Snowfall: not available** - nClimDiv and Climate-at-a-Glance publish no statewide monthly snowfall series; nothing was substituted. (4) The GDELT series are English-language phrase counts ("consumer spending", "layoffs", "retail sales"), not GKG theme codes, from 2017-01. (5) Catalogue series other than the two CPI/earnings ones that have vintages (gasoline) and the NOAA files carry no revision history: the thesis states that revisions are not covered for them. (6) UMCSENT's last cached month is 2026-09 (cache retrieved 2026-11-13).

### C1.7 What was downloaded (2026-11-15; generic client name `thesis-research-client/1.0`, no personal data in any request, no key in any file)

| Cache (under THESIS_DATA_DIR, outside git) | Host | File | Bytes | sha256 |
|---|---|---|---:|---|
| iowa_f5_alfred | api.stlouisfed.org (ALFRED, full vintages) | IANA.p00.json | 319,212 | `c30a0d0fa245d9af55a8fdb07af6920206cc710e248686e92156ed27d496ab20` |
| iowa_f5_alfred | api.stlouisfed.org (ALFRED, full vintages) | IAUR.p00.json | 210,066 | `a9d39d19af9a2c673bf698a937fec6b01d413d205ed19c2eac32d8730411f86a` |
| iowa_f5_alfred | api.stlouisfed.org (ALFRED, full vintages) | PMAIZMTUSDM.p00.json | 187,370 | `51707fd4bdc6611ea6928e4dc1867e3570d721557ac7953251ee2dc596659e4e` |
| iowa_f5_alfred | api.stlouisfed.org (ALFRED, full vintages) | PSOYBUSDM.p00.json | 155,225 | `f00db64d930c41390e80975ae6738d23bf8f5d47846f6942f7d6d4a523e60caf` |
| iowa_catalogue | api.stlouisfed.org / api.bls.gov (rows as returned by `signal_catalog.fetch`) | bls.apu00007471a.json | 74,150 | `72d561e704d4d639ac2866387e22c4ee79285ed2d372d0abcb33e01ed9cf90ea` |
| iowa_catalogue | api.stlouisfed.org / api.bls.gov (rows as returned by `signal_catalog.fetch`) | fred.ces0500000003.json | 458,426 | `ff70150a426c66182ab382eea954ba5944095985d7b6d45c621f318ae1c7709e` |
| iowa_catalogue | api.stlouisfed.org / api.bls.gov (rows as returned by `signal_catalog.fetch`) | fred.cusr0000saf116.json | 346,441 | `ef97123992c8cb63ffdfb5dcca6d8c1d3c1e8d3fe6bb856d726524e42391c0cf` |
| iowa_catalogue | api.stlouisfed.org / api.bls.gov (rows as returned by `signal_catalog.fetch`) | fred.cuur0200saf116.json | 96,253 | `cc0e3a027f15c03646aa32d5fd3a30c1018b6ac35a48587f6ce8e7dcf3a1a39b` |
| iowa_noaa | www.ncei.noaa.gov (URL `https://www.ncei.noaa.gov/pub/data/cirs/climdiv/<file>`, redirected inside the same host) | climdiv-pcpnst-v1.0.0-20261105 | 1,255,380 | `8564f830b67f7ebae9791d824fda5fa8f6f952ae8ff8b68d2b3829f596499af6` |
| iowa_noaa | www.ncei.noaa.gov (URL `https://www.ncei.noaa.gov/pub/data/cirs/climdiv/<file>`, redirected inside the same host) | climdiv-tmpcst-v1.0.0-20261105 | 1,255,380 | `9a5c6adaccbf2e66e6255658e065775b22c2205902b3b392a6df643b1fa7b065` |
| iowa_noaa | www.ncei.noaa.gov (URL `https://www.ncei.noaa.gov/pub/data/cirs/climdiv/<file>`, redirected inside the same host) | state-readme.txt | 18,069 | `b77187cdddfa6ef87c5a5c8eeee2321cbda85e03c0aa6318e547c05236428416` |

Retrieval times are in each cache's `manifest.json` and in `iowa_sources.SOURCES` (F5 2026-11-15 12:19:19 UTC, catalogue 12:19:39, NOAA 12:19:41 to 12:19:48). Licences: FRED/ALFRED series carry the original source's rights and the St. Louis Fed API terms; BLS data are US public domain; NOAA nClimDiv is US government public domain (state code 013 = Iowa). Iowa liquor data: CC BY 4.0. Reused without downloading: the rq1 ALFRED files (CPIAUCNS, UMCSENT, UNRATE, RSAFSNA, RSDBSN, RSFSDPN) and the six GDELT files `us_consumer_spending`, `us_layoffs`, `us_retail_sales` (vol and tone), all with the checksums in `rq1_sources.py`. A run re-reads the cached files, refuses a changed checksum and never touches the network (`iowa_sources.load`).

### C1.8 Files written (outside git, `<IOWA_DATA_DIR>/derived/monthly/`, checksums in `SHA256SUMS`)

`monthly_fine.parquet` (month x county x category x store x item, 25,540,630 rows), `monthly_total / group / category / county / category_county .parquet` (revenue and bottles, 178 months, missing = 0), `eligibility_category_county.parquet`, `panel_bottom.parquet` (the loader's input), `weekly_item_bottles.parquet`, `top300_items.csv`, `build_report.json`, `monthly_ingest_report.json`. In git: this file, `iowa/category_groups.csv`, the code and the checksums.

## Decisions E1 to E3 after C1 (2026-11-15 13:44 CET, before any model)

Decided by the author on 2026-11-15 after reading the C1 profile and **before any model is fitted**. Neither uses a forecast, a factor-target relation or a reserved value.

- **E1. Category level = the 44 categories of the current coding.** The state recoded its categories in 2016; 58 of the 102 category codes are retired and fail the eligibility rule as written. The rule is kept: the category level consists of the 44 eligible categories, each from its first positive month under the current coding, plus one remainder series per category group. Old and new codes are **not** stitched together by judgement. The confirmatory claim of section 4 (calendar) is tested on the pooled 44 eligible categories; remainder series are forecast but not part of that claim. The category-group level (9 groups, mapped by name) and the total keep the full history from 2012-01.
- **E2. County level = exact county totals, as its own level.** The county series built from eligible category x county cells are not true county totals before 2017 (they cover about 59 % of county revenue in 2012 to 2015). The county level therefore uses the exact totals in `monthly_county.parquet` (99 counties plus UNKNOWN). Reconciliation (RQ2) is run on two simple hierarchies that add up exactly: product side total -> category group -> category (+ remainder), and region side total -> county. The crossed category x county cells (3,210 eligible) are not a reconciliation level; they may be reported as an exploratory planning level only.
- **E3. Factor timing.** Calendar columns of the month being forecast are known in advance and may be used for that month. Every other factor enters only through values published by the forecast origin (lagged); no future weather, price or indicator value is used.
- **Unchanged:** targets, the reserved block 2025-11 to 2026-10, origins and horizons, the 22-series factor list, the controls, the one confirmatory claim, the packages and gates.

## Release of the Iowa monthly reserved block (decision of the author, 16 November 2026, 04:10 CET)

The reserved block of the Iowa monthly study (November 2025 to October 2026) was **never opened for a test**: package C7
(the final run for the monthly study) was not run, and the thesis reports the Iowa monthly results on development
months only. On the date above the author decided to use all Iowa data, including these twelve months, for a separate
business report and dashboard (descriptive analysis and a forward forecast from November 2026). From this point the
block is **not unseen and can no longer serve as a test** of any Iowa monthly claim. No claim, rule, factor list or
result of the monthly study is changed by this. The thesis states the release among its disclosures. The weekly
store-level final window of the scale benchmark (31 August to 25 October 2026) had already been opened once on
15 November 2026, as recorded above.

