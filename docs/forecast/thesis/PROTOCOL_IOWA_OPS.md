# Protocol Iowa operations case: one company, eight buying reasons (fixed 2026-11-17, before any code or run)

Written by the author before any code of this case exists. Author decision 2026-11-17: one dataset, all eight reasons,
and the eight become permanent functions of the product with a report and a dashboard in the web application.
Nothing here changes an earlier protocol, result or reserved block.

## 0. Why this case exists

A company pays a forecast provider for eight things: (1) less money tied up in stock, (2) fewer lost sales, (3) a
replacement for spreadsheets, (4) no data team of its own, (5) a connection to its systems, (6) a decision and not
only a number, (7) accountability, (8) a service that keeps running. The thesis shows parts of these on different
datasets. This case shows all eight on one company with one dataset.

- **Thesis sentence it must support or refute:** "For a wholesaler with 16,000 products, ordering from the system's
  forecasts and ranges holds less stock in dollars at the same service than a spreadsheet method and a fixed rule,
  and the path from raw file to an approved purchase order in the business system runs without hand-written code."
- **Expected result, stated before the run:** at equal service (fill rate 0.95) the system's total cost (holding plus
  lost margin) is 5 to 15 % below the spreadsheet method and more than 15 % below the fixed rule. Basis: the M5
  result of RQ3 (quantile policy 12.6 % below the fixed rule at a similar fill rate). This is an expectation, not a
  result.
- **Worth the usage:** yes. It is the result a buyer reads first and the thesis has it only in simulated units on
  2016 data.

## 1. Data and company

- **Data:** Iowa liquor sales, the weekly store by item table `derived/weekly_store_item.parquet` (34,679,786 rows,
  weeks 2012-01-02 to 2026-10-19) and `derived/item_attributes.parquet`. The state's bottle cost is added to the
  item table from the raw files by the existing ingest tool; no new download.
- **No new Iowa data may be downloaded** by anyone until the sealed forecast of section 6 is committed and its hash
  is recorded in this file.
- **Company:** the state warehouse. Demand of an item in a week = bottles of that item ordered by all stores in that
  week (sum over stores).
- **Eligible items for a year:** demand above zero in at least 80 % of the 104 weeks before the year starts, and
  demand above zero in at least one of the last 8 of those weeks. The rest are excluded; the number of items and the
  share of dollars covered are reported.

## 2. Periods

| Name | Weeks (week start) | Role |
|---|---|---|
| Tuning year | 2023-11-06 to 2024-10-28 | the one setting of each method is chosen here |
| Year 1 | 2024-11-04 to 2025-10-27 | confirmatory claim |
| Year 2 | 2025-11-03 to 2026-10-19 | second year, reported and labelled "seen in a descriptive report on 16 November 2026" |
| Live | from 2026-10-26 | sealed forecast, section 6; the only period no one has seen |

Every forecast for week t uses only data of weeks before t.

## 3. Operating assumptions (stated inputs, the same for every method)

Weekly review, lead time 1 week, so an order placed after week t arrives for week t + 2 and each order covers two
weeks of demand. Orders in whole cases (`pack`), order-up-to rule. Unfilled demand is lost. Starting stock of each
year = the order-up-to level of the method's first week. Costs in US dollars: unit cost c = the state's bottle cost
last recorded before the decision; price p = the state's retail price to stores; holding cost per bottle and week =
0.25 c / 52; cost of a lost bottle = p − c; no fixed cost per order. Items without a recorded cost or price are
excluded and counted. Sensitivity runs, exploratory: lead time 2 weeks; holding rate 0.15 and 0.35.

## 4. Methods (each has exactly one setting, chosen on the tuning year)

- **Fixed rule:** order up to k times the mean weekly demand of the last 52 weeks. Setting: k from 2.0 to 6.0 in
  steps of 0.25.
- **Spreadsheet method:** forecast of the next two weeks = mean of the last 8 weeks times a seasonal index (the same
  two calendar weeks one year earlier divided by the mean of the 8 weeks before them one year earlier; index limited
  to 0.5 to 2.0, and 1.0 where it cannot be computed). Order up to forecast + z times the standard deviation of the
  last 26 weekly demands times the square root of 2. Setting: z from 0.0 to 3.0 in steps of 0.25.
- **System:** the product's own forecast with ranges (the scale path as it is at the start of this case: default rule
  and default calibration; the commit is recorded), refitted on the schedule the product uses. Order up to the
  quantile τ of two-week demand. Setting: τ from 0.50 to 0.99 (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95,
  0.975, 0.99).
- **Choice of the setting:** for each method the smallest setting whose fill rate over all eligible items in the
  tuning year (bottles filled divided by bottles demanded, weighted by price) is at least 0.95. That setting is then
  used unchanged in year 1 and year 2.
- **Reference, not a method:** perfect foresight.

## 5. Claims and reporting

- **Confirmatory (the only ones), year 1:** total cost of the system minus total cost of (a) the spreadsheet method,
  (b) the fixed rule, at the chosen settings, paired by item, with the harness's dependence-aware test over weeks;
  Holm over the two.
- **Descriptive:** for every method and both years: average stock in dollars, holding cost, lost margin, fill rate,
  share of weeks without a stock-out; the cost-against-fill-rate curve over all settings; forecast accuracy (WAPE,
  MASE, bias) of the system and the spreadsheet forecast at one and two weeks ahead; coverage of the system's ranges;
  wall time and peak memory to forecast all eligible items.
- **Weekly cycle log (reason 8):** the year is run as weekly cycles. Each cycle records: weeks of data read, monitor
  checks (missing week, level shift, coverage outside its band) and alerts raised, items re-forecast, proposals made.
- `RESULTS_IOWA_OPS.md`: confirmatory result first; every table says which year; every number from a hashed run
  folder that `verify` accepts. Limits to state: stated costs, not the warehouse's books; lead time and review are
  assumptions; store orders stand for demand, so demand that was never ordered is not seen; year 2 was seen in a
  descriptive report; one company.

## 6. Sealed live forecast (run first, before anything else)

With data to the week of 2026-10-19: forecasts with ranges for the weeks 2026-10-26 to 2026-12-28 for every eligible
item and for the category totals, from the system and from the spreadsheet method. The file, its SHA-256 and the
commit are recorded below and in the project notes before any newer Iowa file is fetched. Scoring, fixed now: WAPE and
coverage of the 80 % range on every week the state has published by 15 December 2026; the same for the spreadsheet
forecast. Reported whatever it shows.

Sealed file: `$THESIS_DATA_DIR/runs/iowa_ops_seal-b89b64284d5f/sealed_forecast.parquet` (1,958 items + 42 category totals, weeks 2026-10-26 to 2026-12-28, system and spreadsheet; run folder passes `verify`) · SHA-256: `2a955950c7deac87b88a7407891c815a783c509e83561c4b018d11714199336f` · commit: `6c3453ed3b24c1d40d5f1a67aef8107e9abc9987`

## 7. The business system and accountability (reasons 5 and 7)

A real Odoo Community server from its public source, on this machine only (127.0.0.1), with its own local database;
never a production system. The eligible items are loaded as products. A week's approved proposals are written as
purchase orders through the product's existing Odoo path and read back. Reported: orders and lines written, lines
whose read-back equals the approved payload, lines written without approval (must be 0). The fault scenarios of
RQ4(b) that apply to Odoo are repeated against this server and reported next to the earlier run on the stand-in.

## 8. Product (reasons 3, 4, 6 and the author's standing requirement)

The eight are functions of the product for any dataset that has dates, items, quantities and, where present, cost and
price: not an Iowa script. The web application gets a report and a dashboard that show, for the user's data: stock
in money and service against the spreadsheet method; lost sales; the order proposals with quantity, reason and risk;
the approvals and the writes to the business system; the weekly cycle log and alerts. The raw state file is taken
through the product's own interface, timed per stage, with the defects listed.

## 9. What may not happen

No change to this file after the first run of this case starts, except a dated deviation section written before the
affected run. No tuning after looking at year 1 or year 2. No second dataset. No download of newer Iowa data before
the seal. No deploy and no push without the owner's word.

## Deviation D1 (2026-11-17, written before the sealed run of section 6; implementation details, no claim, method or period changed)

Section 6 asks for weekly forecasts with ranges from the spreadsheet method, which section 4 defines only as a two-week
order quantity without a range. For the sealed file only:

- **Spreadsheet weekly forecast**, week t + h (h = 1 .. 10, t = the week of 2026-10-19): mean of the last 8 weeks times
  the seasonal index of that one week (the same calendar week one year earlier divided by the mean of the 8 weeks
  before the first forecast week one year earlier, weeks t − 59 .. t − 52; limited to 0.5 .. 2.0; 1.0 where it cannot be
  computed). For h = 1, 2 this is section 4's index applied week by week.
- **Spreadsheet 80 % range** = forecast ± 1.2816 × the standard deviation of the last 26 weekly demands (section 4's
  spread, at the normal 80 % central factor); the lower bound is clipped at 0.
- **Category totals** = the sum of the eligible items of each `category_code` (item attributes table); both methods
  forecast the totals as their own series.
- **System job parameters** (not model settings): weekly, horizon 10, gap 0 (a week's row is published the Monday after
  it ends, so the first target is the week after the last data week), holdout 10 (the scale path requires holdout ≥
  horizon), 6 workers. Rule and calibration are the scale path's defaults (scale-rule-3, calibration v3).

## Deviation D2, 2026-11-17 (decided by the author after the sealed forecast and before any simulation run)

Known when this was written: the sealed forecast, the eligible counts, and two facts found by the implementer and checked
by the author. No tuning-year, year 1 or year 2 simulation had been run or looked at.

**1. Cost and price.** The state recorded no bottle cost and no retail price before the week of 2025-06-30 (checked
in `derived/item_cost_history.parquet`: first week with a cost is 2025-06-30). Section 3's rule would exclude every
item of the tuning year. Changed rule, for every year: price p = dollars divided by bottles of the item over its last
8 weeks with sales before the decision; cost c = p / 1.5. Reason: the state adds a fixed mark-up of 50 % to its cost.
Evidence in the weeks where both are recorded: dollars per bottle is within 1 % of the recorded retail price in
86.4 % of item-weeks (median ratio 1.000), and retail divided by cost is within 1 % of 1.5 in 89 % of 185,326
item-weeks. Exploratory check: year 2 is also computed with the recorded cost and price where they exist, and the two
versions are shown side by side. Rejected: carrying the first recorded cost back in time (uses a value recorded after
the decision); dropping the tuning year and year 1 (changes the periods).

**2. The system's order-up-to level.** The product issues weekly quantiles from 0.05 to 0.95 only, and weekly
quantiles cannot be added to give a two-week quantile. Changed rule: the two-week quantile τ is the system's point
forecast for the two weeks plus the τ-quantile of its own past out-of-sample two-week errors for that item
(`simulate.window_quantile`, the method of RQ3), from a pool of the last 52 weeks; warm-up from 2022-11-07. The τ grid
of section 4 is unchanged. The system is refitted every 8 weeks and its fit is rolled forward in the weeks between,
which is the scale path's schedule.

**3. Monitor checks for the weekly cycle log.** Missing week: a week with no rows for the eligible items. Level shift:
the product's own `monitoring.drift_signal` with its default thresholds, on the category totals. Coverage: the share
of outcomes inside the 80 % range over the last 13 weeks outside 0.65 to 0.92.

Nothing else changes: periods, methods, grids, the choice-of-setting rule, the two confirmatory claims and Holm.

## Addition D3, 2026-11-17 (written by the author after the year 1 and year 2 results, before any newer Iowa data is fetched)

**What the results showed.** The confirmatory claim of section 5 was not supported (RESULTS_IOWA_OPS.md): at the
settings chosen for a fill rate of 0.95 the system's total cost in year 1 was 8.2 % above the spreadsheet method and
2.6 % below the fixed rule, neither distinguishable. That result stands and is reported first. The author's design
choice of a 0.95 fill-rate target was poor for the stated costs: a lost bottle costs about 100 times one week of
holding, so every method was cheapest near a fill rate of 0.99, and at 0.95 the comparison of total cost turned on
differences of under one point in fill rate.

**Exploratory, from the existing curves (no new run, labelled post hoc wherever shown).** (a) Stock needed at the
same fill rate of 0.95, read from the pre-specified curve by linear interpolation. (b) Each method at the setting
with the lowest total cost in the tuning year, applied unchanged to year 1 and year 2.

**Live ordering test (the only part of this addition that can confirm anything).** Period: the weeks from 2026-10-26
that the state has published by 15 December 2026. Rule for the setting, fixed now: for each method the setting with
the lowest total cost in year 2, on grids extended so that the minimum is not at an edge (τ adds 0.995 and 0.999;
z up to 5.0; k up to 8.0, same steps). This selection is run and its result committed before any newer Iowa file is
fetched. Operating assumptions, costs and methods as in sections 3 and 4 with D2. Claim: the system's total cost is
below the spreadsheet method's and below the fixed rule's; paired by item; Holm over the two. Expected: 5 to 12 %
below the spreadsheet method. The period will hold about seven weeks, so the test has little power; it is reported
with its interval whatever it shows.

**Product consequence.** The product sets the service level of an item from its cost of a lost unit and its holding
cost, not from one fixed target. This is built as a product function (section 8).

## Deviation D4, 2026-11-17 (written by the author before any Odoo work; affects section 7 only)

Section 7 says the approved proposals are "written as purchase orders through the product's existing Odoo path". The
existing path (`control_plane/forecast/odoo.py`) targets Odoo 19 and writes planning records of the product's own
addon model `forecast.plan`; by design it never writes stock, sales, purchase or accounting records. Section 7
is therefore run in two parts, in this order:

1. **Existing path, unchanged:** one week's approved proposals are written as planning records to a real Odoo 19
   Community server on this machine and read back. Counts as in section 7.
2. **New, opt-in function:** after approval, the same proposals can also be written as **draft** purchase orders
   (requests for quotation in state draft, one per vendor, one line per item). The function is off by default, never
   confirms, sends or receives an order, uses the same approval record and payload hash, and is refused for any
   server that is not bound as a sandbox by the existing rule. Counts: orders and lines written, lines whose
   read-back equals the approved payload, lines without approval (must be 0), duplicate lines after a repeated
   submit (must be 0).

The fault scenarios are repeated against the real server for both parts where they apply. The earlier run on the
stand-in is not changed.

## Addition D5, 2026-11-17 (written by the author after the product run of RESULTS_PRODUCT_RUN.md, before any P5 code; product functions only)

No claim, method, period, cost or setting of sections 3 to 6 and D2 to D4 changes. The sealed forecast and every
recorded run stay as they are. Year 1 and year 2 have been seen; everything measured under D5 is descriptive.

**1. Weeks without a row.** When the person who maps the columns has answered "missing weeks = zero", the scale path
treats a filled week as an observed zero that is known at the same delay as a recorded week, so the item is forecast
and can get a proposal. Without that answer the behaviour stays as it is. The case's own runs wrote explicit zero
rows and are not affected. Check: the product run's 206 items without a row in the week of 2025-10-27 receive a
forecast; the count of item-decisions without a forecast in year 1 is reported before and after.

**2. Level-shift alert.** The check of D2.3 (the product's `monitoring.drift_signal`, default thresholds, category
totals) flagged a category in 52 of 52 weeks in both years. That record stands. The product gets a calibrated check:
the threshold of each group is set on that group's own history before the evaluation window (the selection window and
earlier), so that the check would have fired in at most 1 of 26 weeks there, and an alert needs the signal in two
consecutive weeks. Nothing from the evaluation window enters the threshold. Reported: alerts per year in year 1 and
year 2 with the old and the new check, and a detection test on a copy of the data with a known shift put in (one
group's level changed by +30 % and by -30 % from a stated week, five groups, fixed seed): share detected within four
weeks and the median delay. The detection test is synthetic and is labelled so.

**3. File size.** The product run refused the full state file (68 MB, 1,615,522 rows). The upload limit and the row
limit become settings of the installation; the engine reads a large file in parts. Check: the full file is uploaded
and profiled through the product, with times and peak memory. An evaluation of every item is attempted once with a
limit of 30 minutes; if it does not finish, that is the result.

**4. Weekly cycle as a product function.** A cycle is one job: read the new week, run the checks, issue the forecast,
make the proposals, write one cycle record. The cycle records are stored and shown on the Value dashboard next to the
replayed history. Check: eight cycles run through the product on the weeks 2025-11-03 to 2025-12-22, fed one week at
a time. These weeks belong to year 2, already seen; no week after 2026-10-19 is read.

**5. Smaller product corrections** from RESULTS_PRODUCT_RUN.md section 3: a project on real or public data can use
the local test business system without being labelled fictional (the label says what the data is and that the
target is a test system); the local start script takes the business-system binding; the purchase add-on checks
`quantity_kind`; the facade repeats a status request once when the connection to the engine was reset.

## Addition D6, 2026-11-17 (written by the author after reading the eight stored cycles of P5b, before any P5c code; product functions only)

**What was found.** In the cycle for the data week 2025-12-08 the product proposed 1,312,574 bottles (USD 13,911,545)
against about 450,000 to 600,000 bottles in the other seven cycles, while the recorded demand of that week was
535,881 bottles. One item (48105) accounts for 465,672 bottles and USD 5,352,124. That item has no recorded row after
the week of 2024-09-09. Its two-week forecast was 9,181 bottles in the cycle before and 487,599 in this one. Other
items that stopped selling in 2024 show the same jump (65254, 984191, 5133, 11366). Two faults follow: the product
forecasts demand far above zero for items that have sold nothing for a year, and one issued forecast rose by a
factor of about 50 in one week with no new sales. The eight cycle records stay as they are.

No claim, method, period, cost or setting of sections 3 to 6 and D2 to D5 changes. Recorded runs stay as they are.

**1. Cause first.** The cause of both faults is found and stated from the code and the stored forecasts before any
change. It is also checked, read-only, whether the case's own recorded runs (`iowa_ops_*`) and the sealed forecast
contain the same pattern: for each, the count of item-weeks where the forecast is above three times the item's
largest recorded week, and the count of forecasts above zero for items with no sales in the 26 weeks before the
origin. The counts are reported whatever they are. If the sealed forecast is affected, it is not changed; the fact
is recorded and goes into the limits of the live test.

**2. Inactive items.** An item with no sales in the last 26 weeks before the origin is inactive: no forecast above
zero is issued for it, it gets no proposal, and the report lists it as inactive with its last week of sales. The
26 weeks are a setting. A sale reactivates it.

**3. Plausibility check on every issued forecast.** A forecast above three times the item's largest recorded value
at that horizon length is not issued as it is: the item is flagged, its forecast is replaced by the seasonal-naive
value, and the proposal says so. The count of flagged items is on the dashboard and in each cycle record. The
factor is a setting. This is a guard beside the fix of the cause, not instead of it.

**4. Check.** The eight cycles are run again in a new project. Reported per cycle: proposals, bottles, value,
inactive items, flagged forecasts. The year-1 value report is run again; the spreadsheet and fixed-rule rows must
stay equal to RESULTS_IOWA_OPS.md; the system row is reported before and after. Descriptive: both years were seen.

## Addition D7, 2026-11-17 (written by the author after the D6.1 counts, before any D7 run; post hoc, exploratory)

**Why.** D6.1 counted, in the case's recorded forecasts (`iowa_ops_forecasts-c230a810976b`), 6,873 year-1 forecasts
above zero for 153 items that had sold nothing in the 26 weeks before the origin (tuning year 1,283, year 2 10,115).
The spreadsheet method and the fixed rule work from recent sales and go to zero for such items by themselves; the
system did not. The recorded results of section 5 stand and remain the confirmatory answer. This addition measures
how much of the system's result came from that fault. Everything under D7 is post hoc: the years have been seen and
the rule was written after the results. It can support no claim; it is reported as a labelled sensitivity reading.

**Rule.** The recorded forecasts are read, not recomputed. For the system only, a forecast is set to zero when the
item has no sales in the 26 weeks up to the origin (the D6.2 rule, same 26 weeks, no other value tried). The error
pool is built from the errors of the changed forecasts. Spreadsheet method and fixed rule are not touched. The
system's setting is chosen again on the tuning year by the section 4 rule (fill at least 0.95) and, separately, by
lowest cost; the baselines keep their recorded settings. Then year 1 and year 2 are run at those settings.

**Reported.** For tuning year, year 1 and year 2: the system's row (setting, average stock, lost bottles, total
cost, fill rate) recorded and with the rule, next to the recorded baseline rows; the paired difference to each
baseline with the same test as section 5, labelled "post hoc, not a test of a pre-specified claim"; the forecast
accuracy rows with the rule. One run folder, hashed and verified, name `iowa_ops_posthoc_inactive`. No other
variant is run, whatever this one shows.

## Addition D8, 2026-11-17 (written by the author before any P6 code or paid call; the decision paper, reason 6)

**Question.** Does a written decision paper produced by the product for an order decision state the facts of that
decision correctly, and do people who would act on it rate it as useful? This serves reason 6 (a decision, not only
a number). It supports no claim about forecast accuracy or cost.

**Cases (30, fixed by seed 20261117 before any paper is written).** From the eight stored cycles of the corrected
product run (RESULTS_PRODUCT_RUN.md section P5c): 24 item decisions, three per cycle (one drawn from the ten largest
orders by value, one item with no order, one inactive item or, if the cycle has none left to draw, one item whose
chance of a shortfall is above the cycle's median), and 6 cycle summaries (the first six cycles). Each case has a
fact sheet built by code from the stored report and cycle record only: forecast and its 80 % range, stock position
and its source, order quantity and cases, order value, chance and expected cost of a shortfall, money held, service
level, the alerts of the cycle, the stated assumptions. The fact sheet is the only input a paper may use.

**Three papers per case.** (T) the product's template text, no AI; (A) the product's own paper prompt and paper
model, one request; (G) the same with the product's report guard (v3) and at most one repair request. Prompt, model
and guard are the product's as committed; nothing is tuned after a paper has been read.

**Measured.**
1. Every number in every paper is compared by code with the fact sheet (value and what it refers to). Because the
   earlier checker flagged mostly correct sentences (RESULTS_RQ4_DEV.md, hand audit: 264 of 267 flags false), every
   flag is read by the author and labelled true error, false alarm or unclear; the count of true errors per arm is the
   result, with the flags and labels in a table. In addition the author reads ten papers per AI arm in full (seeded)
   for errors the code cannot see, and reports what was found.
2. Blind rating by people: each case as a pair (T against G, order by seed), the five criteria of the existing kit
   (faithful to facts, complete, uncertainty clear, plain language, useful for decision; 1 to 5) and a preference.
   Raters: the author and one second person. No AI rates. The kit is built now; the ratings are collected by the
   author. Until they exist the thesis says "not collected".

**Expected, stated before any call.** The guarded arm has no true numeric error; the unguarded arm has a few; raters
prefer the guarded AI paper for plain language and usefulness and see no difference in faithfulness. An expectation.

**Spend.** Owner's cap for this step: USD 10 (17 November 2026). The harness prints its estimate before the first
call and refuses to start above USD 3; it stops at USD 5 spent. Every response is cached by hash, so a repeat costs
nothing. The key is read from the environment and is never written to a file, a log or a report.

**What may not happen.** No change of cases, prompt, model or guard after the first paid call. No second paid run
with other settings. Fact sheets hold product and public state data only, no personal data.

## Addition D9, 2026-11-18 (written by the author on the author's order, before any D9 code, download or run; outside factors in the weekly case)

**Why.** The first research question of the proposal is outside information. The monthly Iowa study tested 22 outside
series in six groups plus the calendar (RESULTS_IOWA_RQ1_DEV.md): the calendar helped at two of four horizons and no
other group passed its placebo rule. The weekly ordering case of this protocol then ran its forecast on sales history
and the week number only, so the case never tested or used outside factors at the frequency of the decision. That was
an omission in the author's plan of 17 November. D9 closes it: the weekly case tests outside factors, uses those that
pass, and the product shows the test as a permanent function.

**Question.** Do outside factors lower the error of the weekly item forecast once only values available at the
forecast date are used, and does a forecast with the factors that pass change stock, lost sales and cost?

**Factor groups (fixed here; nothing is added after a result has been seen).**
- W1 calendar, known in advance, computed by code: US federal holidays, New Year's Eve, Super Bowl Sunday,
  St Patrick's Day, Easter, Halloween, Thanksgiving and Christmas. Features of each target week: a holiday in the
  week, in the week after it and in the week two weeks after it (stores order before an event), the number of
  working days of the warehouse in the week (Monday to Friday without federal holidays), and the week of the month.
- W2 weather, Iowa: daily temperature, precipitation and snowfall of one station in Des Moines from NOAA GHCN-Daily
  (public domain; station checked by name before download), as weekly means and sums and their deviation from the
  mean of the same calendar week in earlier years. A week's weather is available when the week has ended. Weather
  forecasts are not archived, so no future weather is used.
- W3 economy and prices: the 22 monthly series of the monthly study (groups F2 to F5, cached files and checksums
  unchanged, nothing downloaded again), each as the latest value published by the forecast date, its change over 1,
  3 and 12 months and its age.
- W4 news: the cached GDELT phrase counts of the monthly study (F7), same construction as W3.
Shelf prices and promotions of the state are not a group: the data hold no price list known in advance.

**Timing.** A forecast made at the end of week t for weeks t+1 and t+2 may use a factor value only when its
`available_at` is not later than the Sunday of week t. W1 is known for the target weeks. A test asserts that no
variant reads a later row.

**Model.** The product's weekly global model of the scale path, with its settings unchanged (lags 1 to 4 and 52,
rolling mean, week number, stable scale, inactive rule, plausibility guard). Variants differ only in added columns:
H (as recorded), H+W1, H+W1+W2, H+W1+W3, H+W1+W4. Every variant trains on the same rows.

**Selection (tuning year only, weeks before 4 November 2024).** 13 origins, every fourth week of the tuning year,
the 1,714 eligible products, horizons 1 and 2. Loss: absolute error scaled as in section 6 of the results. Controls:
for W1 a copy with every event moved by 26 weeks (working days kept); for W2, W3 and W4 five placebo sets each
(random walks with the step size and the availability dates of the real series, seeds 1 to 5) and a copy moved by 52
weeks. A group passes when (a) its paired difference to its baseline (H for W1, H+W1 for the others) has a Holm-adjusted
p below 0.05 over the two horizons with a block-bootstrap interval that excludes zero, and (b) its pooled error is
below that of every control. The groups that pass form the driver forecast. If none passes, the driver forecast is H
and that is the result.

**Then, with the selected groups only (no further choice).** Forecasts for every week of year 1 and year 2;
accuracy rows as in section 6; the ordering simulation of sections 3 to 5 for the driver forecast at two settings
chosen on the tuning year (the fill-0.95 rule of section 4 and the lowest-cost rule of D3); the paired difference to
the recorded system, the spreadsheet method and the fixed rule. Year 1 and year 2 have been seen, so every figure is
labelled "post hoc, exploratory" and supports no claim.

**Live test.** Before any newer Iowa data are fetched: a second sealed forecast for the weeks from 26 October 2026
with the driver forecast, using only factor rows available by 25 October 2026, checksum recorded; and the driver
forecast added as a fourth method to the D3 ordering test with its setting fixed on year 2. The first seal and the
D3 settings are not touched.

**Product function (permanent, after the experiment).** The weekly product path gets an outside-factors step: it
tests the groups for which data are present (the calendar always), stores which were tested, which passed and the
control result, and uses only the groups that passed. The value report and the dashboard show this beside the eight
reasons. A group that did not pass is shown as tested and not used. No causal statement is made.

**Expected, stated before any run.** W1 passes, mainly through the working days and the weeks before Thanksgiving
and Christmas, with a small gain (weighted error lower by 0.005 to 0.02). W2, W3 and W4 do not pass. The effect on
total cost is not distinguishable. An expectation, not a result.

**What may not happen.** No newer Iowa sales data. No group, feature or setting added after a result. No second
selection run. No change to the recorded runs, the first seal or the D3 settings. Requests to NOAA carry no personal
data. Outputs keep only the rows the tables need (the laptop has about 8 GB free).

## Addition D10, 2026-11-18 (written by the author after the D9 selection result and before any D10 code; the outside-factors step of the product)

**D9 result, recorded here before the product work.** Run `iowa_factors_select-87d207511567` (verified by the author):
no group passed. Pooled scaled error H 1.30237, H+W1 1.30146, H+W1+W2 1.30318, H+W1+W3 1.29187, H+W1+W4 1.30181; no
paired difference had a Holm p below 0.05; random-walk placebos had a lower error than the real group in 14 of 15
cases. The driver forecast is H, so stage 4 and the live-test preparation of D9 were not run. Correction of D9's
wording by the author: group W3 has 14 series (F2 to F5); the 22 of the monthly study include weather and news.
A limit of the author's design: 13 origins four weeks apart put few target weeks on a holiday, so the test of W1 has
little power for holiday effects. No second selection run is made.

**What the product gets (permanent, for every weekly project on the scale path).** A step "outside factors" inside
the evaluation job:
1. Groups: the calendar (computed; US holidays and events of D9 and warehouse working days; the country is a
   project setting with the value "US" only for now, and the screen says so) and every outside table present for
   the project in the installation's factor folder (weekly or monthly series with `available_at`, source and
   licence; the D9 tables W2, W3 and W4 are the first ones). A group without data is listed as "no data", not tested.
2. Test, bounded: the evaluation's own held-out origins (at most 8), horizons as issued. Per group: the variant, a
   shifted copy and two placebo sets (the calendar: the shifted copy only). Pass rule as D9: (a) paired difference
   with Holm p below 0.05 at one horizon or more and an interval below zero, (b) error below every control. A time
   limit per project is a setting (default 30 minutes); a group not reached is listed as "not tested: time limit".
3. Use: the issued forecast uses the groups that passed and no other. With none passed it is the history forecast,
   bit for bit as before.
4. Record: per group, tested or not, error with and without, the controls, the verdict in words ("used", "tested,
   not used", "no data", "not tested: time limit"), the number of origins and points. Stored with the evaluation and
   copied into each weekly cycle record.
5. Shown: a section "Outside factors" in the value report (web and PDF) and a panel on the dashboard beside the
   eight tiles, with the sentence that a test on few origins has little power and that no causal statement is made.
   The decision paper's fact sheet gets one line with the verdicts.
The step can be switched off per project; the default is on. Installations without factor tables still test the
calendar.

**Run on Iowa through the product.** One evaluation of the corrected 1,912-product project with the step on and the
D9 tables in the factor folder; one weekly cycle after it. Reported: the stored record, the time the step added, the
screens (desktop and phone), and that the issued forecast equals the history forecast when no group passes. This is a
product run on seen weeks: descriptive, no claim.

**Expected, stated before the run.** The product shows all four groups as "tested, not used" for Iowa, in line with
the D9 selection. With 8 origins instead of 13 a group could pass by chance; if one does, the record shows it and the
results file says that the D9 selection, which has more origins, did not find it.

**What may not happen.** No newer Iowa data. No change to the recorded runs, the first seal or the D3 settings. No
network call from the step (factor tables are files). No write to the business system. Disk: keep only the rows the
record needs.

## Addition D11, 2026-11-18 13:26 CET (written by the author after the D9 and D10 results and a reading of published practice, before any D11 code or run; a second test of outside factors)

**Why a second test, and what it breaks.** D9 forbade a second selection run and any group added after a result.
This addition breaks both rules openly, on the owner's order of 18 November 2026. Reason: the D9 design came from
the author's own assumptions and was not checked against published practice first. A reading afterwards showed three
gaps. (1) Own price was left out, although the M5 competition reports price, promotion and special-day inputs as the
ones that matter at product level (Makridakis et al., M5 accuracy, finding 7: the same exponential smoothing with
these inputs was 6 % more accurate, ARIMA 13 %). (2) Economy series were tested at product level one and two weeks
ahead, where Sagaert et al. (2018) and Kourentzes and Sagaert (2018) report no value; they use them on aggregate
monthly sales, up to 12 months ahead, with one LASSO regression per horizon that chooses the indicators and their
leads. (3) The calendar test had 13 origins, too few for the weeks around holidays, where a study of US alcohol
sales (Hirche, Haensch and Lockshin 2021) places the effect. Consequence for every D11 figure: **post hoc,
exploratory, second attempt**; the thesis reports D9 first and unchanged, then D11, and says that D11 was designed
after D9 failed. The only D11 figures on weeks nobody has seen are those of the live test below.

**What published practice says to expect (stated before any run).** Sagaert et al. found a small gain on aggregate
series (MAPE 15.3 % for exponential smoothing against 15.1 % with indicators), concentrated at horizons up to 6
months, and none at product level. Badorf and Hoberg (2020) found weather useful only up to 7 days ahead, with a
weather forecast. Iowa's shelf prices are set by the state: in the recorded prices from July 2025 a product changes
price about 0.8 times a year, with a median change of 3 %, most of them in the price lists of November and February.
Expected here: price does not pass or passes with a very small gain; the calendar gain stays small because the model
already has the same week of last year; the monthly indicator model is at best slightly better than the same model
without indicators at horizons 1 to 6. An expectation, not a result. A negative result is reported as it comes.

### Part A: weekly product forecast, own price and events (M5 practice)

- **Price group P (new).** Unit price of a product in a week = dollars / bottles of that week (the stores pay the
  state's shelf price; available for every year, unlike the recorded price column). Current price at origin t = median
  unit price of the product's last 8 weeks with sales up to t (the product's own rule `value.price_from_revenue`).
  Features, all from weeks up to t only, the same value for both horizons: log current price; its change against the
  current price 4, 13 and 52 weeks earlier; the current price relative to the median current price of the product's
  category; weeks since the last change above 0.5 %. No future price is used, also where a price list was announced.
- **Event group W1.** As in D9, unchanged.
- **Variants.** H, H+P, H+W1, H+W1+P in the weekly global model of the scale path, settings unchanged, the same
  training rows for every variant.
- **Origins.** 26 origins, every second week of the tuning year (weeks before 4 November 2024), the 1,714 eligible
  products, horizons 1 and 2. Loss as in D9.
- **Controls.** For P: three copies in which the price features of each product are replaced by those of another
  product of the same category (fixed permutation, seeds 1 to 3). For W1: the 26-week shift of D9.
- **Readings.** (i) all target weeks; (ii) event weeks only: target weeks that hold an event of the W1 list or lie
  one week before one; (iii) for P: product-weeks within 8 weeks after a price change above 2 %. Readings (ii) and
  (iii) are descriptive.
- **Pass rule, on reading (i).** As in D9: paired difference to the baseline (H for P and for W1; H+W1 for
  H+W1+P) with a Holm-adjusted p below 0.05 over the two horizons and a block-bootstrap interval that excludes zero,
  and a pooled error below every control. The groups that pass form the driver forecast.
- **If a group passes.** The D9 follow-up steps with the D11 driver forecast: year 1 and year 2 forecasts, accuracy
  and the ordering simulation (post hoc); a second sealed forecast for the weeks from 26 October 2026, made before
  any newer Iowa data are fetched; the driver forecast as a fourth method of the live ordering test. If none passes,
  none of these run.

### Part B: monthly planning forecast, leading indicators by LASSO (Sagaert et al. 2018)

- **Targets.** Monthly revenue of the state total and of each category group of the monthly study (the exact
  series of `iowa_monthly`), development months 2012-01 to 2025-10.
- **Indicators.** The cached series of the monthly study only (groups F2 to F7; no download). Each as known at the
  forecast date under the publication rules of the monthly study, as year-on-year change (weather: deviation from
  the same month's mean of earlier years).
- **Model.** One LASSO regression per target and horizon h in 1, 2, 3, 4, 5, 6, 9, 12, on the year-on-year log
  change of revenue. Inputs, all standardised on the training months: 11 month dummies, 12 lags of the target
  available at the origin, and each indicator at leads h to 12 months (the value known at the origin, and its lags
  up to 12 months before the target month). Penalty by 5-fold forward-chaining validation inside the training
  months, with the one-standard-error rule. Refitted at every origin.
- **Comparisons.** L+I (with indicators) against L (the same LASSO without indicators): this is the value of the
  indicators. Both against AutoETS and seasonal naive on the same origins, as in Sagaert et al.
- **Controls.** Ten placebo sets: every indicator replaced by a random walk with the step size and the
  availability dates of the real series (seeds 1 to 10), same pipeline.
- **Origins.** The last 36 development months (2022-11 to 2025-10), every month. Then, as a check that is labelled
  "seen in total elsewhere", the 12 months 2025-11 to 2026-10 with nothing changed.
- **Pass rule.** L+I has a lower pooled MASE than L over horizons 1 to 6 on the 36 origins, state total and
  category groups pooled, with a Holm-adjusted p below 0.05 over the six horizons (DM-HLN, block bootstrap interval
  excluding zero), and L+I is below every placebo set. Reported beside it: MASE per horizon and level, the
  indicators and leads the LASSO kept and how often, and the same figures on the 12 check months.
- **Limit, stated now.** About 20 indicators against 1,082 in Sagaert et al.; one state; one model class.

### Product function (after the results, a separate package)

The outside-factors step of D10 gets (a) the price group, built from the uploaded file itself when it has a revenue
and a quantity column, and (b) for monthly planning a leading-indicator test by the Part B method, with the kept
indicators and their leads shown in the report and on the dashboard. Both run whether or not they pass on Iowa; a
group that does not pass is shown as "tested, not used". Built only after Parts A and B are read by the author.

**What may not happen.** No newer Iowa sales data. No feature, group, origin count or rule changed after a D11
result; no third attempt. No change to the D9 record, the recorded runs, the first seal or the D3 settings. No
download. Disk: keep only the rows the tables need.

### D11.1, 2026-11-18 14:17 CET (lead; implementation points fixed before any complete D11 run exists)

The first start of Part B was stopped at about 14:13 CET because the laptop ran out of disk (system swap, not the
run). No run folder, table or number exists. Disclosure: while testing, the implementer looked at a few single fits and
saw that the LASSO kept no indicator in them; no error figure was seen. The points below were open in D11 and are
fixed now.

1. **Part B, news series.** The news series (F7) start in 2017. Requiring them would cut every training set to
   about 46 months. As in the monthly study, which reported its news comparison on its own rows, Part B is run
   twice: the main run with the indicators of F2 to F6 on the full history (this is the run the pass rule reads),
   and a separate run on the months from which F7 exists, with F2 to F7, reported beside it as descriptive.
2. **Part B, timing.** As the implementer implemented it: the 36 and the 12 months are target months; a forecast is made
   on the day the sales of month t are published; an indicator period not yet published carries its latest
   published value; L and L+I train on the same rows.
3. **Part A, price.** The current price is the product's rule `value.price_from_revenue` (dollars over bottles of
   the last 8 weeks with sales). The word "median" in D11 was the author's error.
4. **Part A, last origin.** The horizon-2 target of the origin 2024-10-21 is the first week of year 1. That one
   target week is left out, so the selection reads tuning-year weeks only.
5. **Part A, controls.** The permuted-price copies are applied wherever price appears (H+P and H+W1+P), 11 variants.
6. **Disk.** Part B writes about 10 MB and may run while 300 MB are free. Part A starts only when 3 GB are free.

## Addition D12, 2026-11-18 23:45 CET (written by the author after reading and verifying the D11 results, before any D12 code; the product function of D11)

**D11 result, recorded here before the product work.** Verified by the author: own price passed on the weekly
forecast (pooled error 1.28823 to 1.28280, Holm p 0.0021 and 0.000002, below three permuted controls); events did
not pass; the monthly leading indicators did not pass (pooled MASE 1.32823 against 1.32796, six of ten placebo sets
better). The follow-up showed no gain in ordering cost. A second forecast with own price was sealed before any newer
data.

**What is built (permanent, for every customer file; nothing Iowa-specific in the code).**
1. **Price group in the outside-factors step of D10.** When the mapped file has a revenue column and a quantity
   column, the step builds the price group of D11 Part A from the file itself (unit price by
   `value.price_from_revenue`, the six features, nothing after the origin week) and tests it like any other group
   of D10: at most 8 held-out origins, the permuted-price control (seeds 1 and 2, within the product's group when
   the file has one, else over all products), the D10 pass rule and time limit. Verdict words as in D10. When the
   verdict is "used", the issued weekly forecast uses the price columns; otherwise it is the history forecast,
   byte-equal to the forecast without the step. Without both columns the verdict is "no data".
2. **Monthly leading-indicator test (report only).** When the installation holds monthly factor tables, the step
   sums the file to months (whole file, and each top-level group when the file has one) and, with at least 60
   months, runs the D11 Part B method bounded: horizons 1, 3 and 6, the last 12 target months, the same LASSO with
   and without indicators, 3 placebo sets, inside the time limit of the step. It changes no forecast. The record
   holds, per series, the error with and without indicators, the placebo result, the verdict ("used" is not a
   possible word here: "leading indicators found" or "tested, none found", "no data", "not tested: time limit")
   and, when found, the indicators and their leads.
3. **Report, PDF, dashboard, cycle record.** Both appear in the outside-factors panel of D10 beside the eight
   reasons: the price group as one more row, the monthly test as its own short block with its plain sentence. No
   causal wording.
4. **Run on Iowa through the product.** One evaluation of the corrected 1,912-product project and one weekly cycle
   with the step on, as in D10: the stored record, the time the step added, screens (desktop and phone), and the
   equality of the issued forecast when price is not used, or the difference when it is. Descriptive, seen weeks,
   no claim. With 8 origins the price group may or may not pass; the record is reported as it comes and set beside
   the D11 selection.

**What may not happen.** No newer Iowa data. No change to the recorded runs, both seals, the D3 settings or the D9
and D11 records. No network call from the step. No write to the business system. Default behaviour of a project
without the step stays byte-equal.

### D12.1, 2026-11-19 12:48 CET (lead; a fault in the rule, found when reading the first D12 record)

The first D12 record on Iowa (evaluation `fj_6f226e5a691632f9`) marks own price as "used": error 0.74793 against
0.75529. The 0.75529 is the forecast with the calendar (H+W1), which D10 fixed as the baseline of every other group.
But the calendar itself was "tested, not used" (0.75529 against 0.74291 for H), so the forecast in force is H, and
the forecast with price that was compared (0.74793) is worse than H (0.74291). The rule let a group pass against a
baseline that the product does not issue. This is the author's fault in D10 and D12, not the code's.

**Corrected rule (replaces the baseline of D10 for every group other than the calendar, in the product step).** The
calendar is tested first against H. Every other group is then tested against the forecast in force: H+W1 when the
calendar passed, H when it did not, and the variant, its controls and the issued forecast use the same base. This is
the driver rule that D11 Part A already used in the experiment. Nothing else changes: origins, controls, conditions
(a) and (b), verdict words, time limit.

**What is done.** The step is corrected with a test for exactly this case; the Iowa evaluation and one cycle are run
again in a new project; the first record is kept and reported as superseded, with both tables side by side. The D9,
D10 (P8b) and D11 records are not changed; the P8b record is noted as made under the old baseline (there no group
was used, so its issued forecast was H either way). The thesis reports the corrected record and names the fault.
