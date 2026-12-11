# Known-answer check on Dominick's store data (P11, Part A): results

Data from Dominick's Finer Foods, provided by the Kilts Center for Marketing, University of Chicago Booth School of
Business. Academic research use only; the raw data are not redistributed and are not put into the public product.

The price and deal plan used here is the retailer's own plan. It is taken as known at the forecast date. It is not an
outside signal.

Rule: `PROTOCOL.md` §16.1 to §16.3 (commit `112ce9b`). Part B (§16.4) was not built or run. Code:
`forecast_worker/experiments/dominicks_data.py`, `rq1_dominicks.py`, config `configs/rq1_dominicks.json`, tests
`tests/test_rq1_dominicks.py` (code commit `0b6423e`). Run once on 2026-11-19/20, no `--final`.

Run directory: `THESIS_DATA_DIR/runs/rq1_dominicks-958f2a5a1120/` (git `0b6423e`, `forecast_worker` clean,
1,715 s wall time; `python -m forecast_worker.experiments verify <dir>` passes). Every number below is copied from
that directory (`metrics.csv`, `comparisons.csv`, `results.json`, `data_summary.json`).

## 1. Summary

- **The method finds the known answer: all four parts of the §16.3 check hold.**
- Pooled scaled absolute error falls from 0.7854 (H) to 0.5361 (H+P): **−31.7 %**, bootstrap 95 % interval
  −36.8 % to −26.0 %. DM-HLN statistic −10.89, p < 0.001 (48 target weeks, 1,797 series).
- In percent the gain is largest in bottled juice (−47.6 %), cheese (−39.9 %) and soft drinks (−38.8 %) and
  smallest in analgesics (−10.7 %). By absolute difference soft drinks is largest.
- The last known plan (H+P_last) and every control are within 0.5 % of H pooled.
- Expected before the run (§16): a fall of 10 to 20 %, largest in soft drinks, cheese and frozen entrees, smallest
  in analgesics. The fall is larger than expected. In percent, bottled juice has the largest gain and frozen entrees
  is fourth (−33.2 %); analgesics is smallest, as expected.
- One data caution limits how far the size can be trusted: see §6, "Not verified", point 1.

## 2. Data

Files (under `THESIS_DATA_DIR/dominicks_20261119/raw/`, `manifest.json` beside them with URL, UTC time, size, sha256
and licence text; checksums in `dominicks_data.FILES`): the data manual PDF, six movement CSV zips (`wana_csv.zip`,
`wbjc.zip`, `wche.zip`, `wfre.zip`, `wsdr.zip`, `wsna.zip` from `movement_csv-files/`, stored as `w<cat>_csv.zip`) and
six UPC CSVs. Downloaded 2026-11-19 22:20–22:32 UTC, one file at a time with a 5 s pause. 346 MB in total. The zips
are read in place; nothing was unzipped to disk.

From the manual: `MOVE` is the number of items sold (not bundles); `PRICE` is the price of a bundle of `QTY` items,
so unit price = `PRICE / QTY`; `PROFIT` is the gross margin in percent (not used); `SALE` is B (bonus buy), C
(coupon) or S (simple price reduction), and the manual says it is not set consistently (a blank does not prove there
was no promotion); `OK` is 1 for valid data and 0 for trash. Week w starts on 1989-09-14 + 7 (w − 1) days; all 400
weeks of the decode table follow this (checked against the table text).

Weeks: training from week 156 (starts 1992-09-03, the first week that starts in September 1992). Targets: weeks 326
(starts 1995-12-07) to 373 (starts 1996-10-31), 48 weeks in six windows of 8, forecast from weeks 325, 333, 341,
349, 357 and 365.

| Category | Raw rows | Rows with OK = 1 | Item-stores in file | Series kept | Deal share | B / C / S share | Price-change share | Missing series-weeks | Missing target points | Mean units, deal weeks | Mean units, other weeks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cheese `che` | 9,427,395 | 9,250,866 | 47,249 | 300 | 0.312 | 0.192 / 0.000 / 0.119 | 0.569 | 2,292 | 152 | 270.0 | 132.4 |
| snack crackers `sna` | 5,427,491 | 5,326,861 | 30,603 | 300 | 0.194 | 0.108 / 0.000 / 0.085 | 0.337 | 4,522 | 600 | 73.6 | 35.4 |
| soft drinks `sdr` | 17,730,501 | 17,476,933 | 112,017 | 300 | 0.390 | 0.130 / 0.001 / 0.260 | 0.667 | 2,807 | 84 | 390.2 | 166.6 |
| bottled juice `bjc` | 6,222,806 | 6,124,009 | 36,656 | 300 | 0.204 | 0.138 / 0.000 / 0.065 | 0.364 | 2,123 | 4 | 127.1 | 46.8 |
| analgesics `ana` | 7,339,217 | 7,241,655 | 40,775 | 300 | 0.075 | 0.053 / 0.000 / 0.022 | 0.164 | 2,169 | 4 | 13.7 | 6.7 |
| frozen entrees `fre` | 11,663,663 | 11,439,570 | 67,383 | 300 | 0.175 | 0.092 / 0.000 / 0.082 | 0.313 | 2,443 | 1,261 | 120.2 | 33.0 |

Shares are over valid item-store-weeks of the kept series, weeks 156–373 (65,400 series-weeks per category). Price
change = unit price differs from the previous week's by more than half a cent. Prices flagged by the cleaning rule
(more than 5 times above or below the item's median across at least three stores that week): 54, 18, 495, 7, 4 and 65
rows. Rows with a price of 0 (these are the rows with `MOVE` = 0): 2,498,538 (che) to 6,735,190 (sdr); they are
valid rows with 0 units and take the store's last good price.

Sanity checks done before reading any error:
- Sales jump in deal weeks in every category: mean units in deal weeks are 2.0 to 3.6 times those of other weeks
  (table above). The deal code is read the right way round.
- Units and prices of named products looked right (three per category were read; the item-store rows themselves are
  not reproduced here because the Kilts Center data are not redistributed).
- 1,800 series were kept (300 per category). 1,797 enter the scored points: three series have no point where every
  method has a forecast and the scales are defined. 48 target weeks are scored. 84,295 points per method.

## 3. Pooled and per category (scaled absolute error / RMSSE; `metrics.csv`, deal_week = all)

| Method | Pooled | che | sna | sdr | bjc | ana | fre |
|---|---|---|---|---|---|---|---|
| H | 0.7854 / 0.7786 | 0.8396 / 0.7991 | 0.7675 / 0.8837 | 0.9777 / 0.8348 | 0.6176 / 0.6961 | 0.6906 / 0.8010 | 0.8237 / 0.6573 |
| H+P | 0.5361 / 0.5756 | 0.5047 / 0.5002 | 0.6284 / 0.7017 | 0.5981 / 0.6080 | 0.3236 / 0.4140 | 0.6169 / 0.6943 | 0.5500 / 0.5345 |
| H+P_last | 0.7856 / 0.7754 | 0.7976 / 0.7346 | 0.7560 / 0.8746 | 1.0285 / 0.8805 | 0.6236 / 0.7057 | 0.6953 / 0.8075 | 0.8156 / 0.6494 |
| H+P~shift26 | 0.7894 / 0.7809 | 0.8517 / 0.7980 | 0.7700 / 0.8802 | 0.9611 / 0.8280 | 0.6269 / 0.6901 | 0.6954 / 0.8083 | 0.8359 / 0.6809 |
| H+P~exch1 | 0.7815 / 0.7721 | 0.8337 / 0.7747 | 0.7742 / 0.8865 | 0.9390 / 0.8106 | 0.6097 / 0.6877 | 0.6955 / 0.8060 | 0.8433 / 0.6672 |
| H+P~exch2 | 0.7858 / 0.7753 | 0.8509 / 0.8043 | 0.7686 / 0.8806 | 0.9535 / 0.8184 | 0.6116 / 0.6851 | 0.6908 / 0.8006 | 0.8457 / 0.6632 |
| H+P~exch3 | 0.7842 / 0.7792 | 0.8404 / 0.8007 | 0.7699 / 0.8832 | 0.9411 / 0.8167 | 0.6318 / 0.7071 | 0.6974 / 0.8083 | 0.8294 / 0.6594 |
| seasonal naive (52) | 0.9540 / 1.0190 | 0.8096 / 0.7819 | 1.0956 / 1.4287 | 1.1363 / 1.1026 | 0.8556 / 0.9793 | 0.9673 / 1.1146 | 0.8565 / 0.7044 |
| naive | 1.0383 / 0.9440 | 1.3870 / 1.1158 | 0.9781 / 1.0585 | 1.3123 / 1.0814 | 0.7366 / 0.7937 | 0.7892 / 0.8940 | 1.0281 / 0.7225 |
| ETS | 0.8524 / 0.7580 | 1.0174 / 0.7694 | 0.9931 / 0.9939 | 1.0013 / 0.8147 | 0.5888 / 0.5973 | 0.6836 / 0.7875 | 0.8371 / 0.5856 |

Change of H+P against H, scaled absolute error, with the moving-block bootstrap 95 % interval (`comparisons.csv`;
the interval of the mean difference divided by H's mean):

| | Pooled | che | sna | sdr | bjc | ana | fre |
|---|---|---|---|---|---|---|---|
| H+P vs H | **−31.7 %** [−36.8, −26.0] | −39.9 % [−46.9, −30.5] | −18.1 % [−23.4, −12.6] | −38.8 % [−48.2, −28.6] | −47.6 % [−63.3, −37.0] | −10.7 % [−13.1, −7.6] | −33.2 % [−47.2, −15.8] |
| H+P_last vs H | +0.0 % [−0.6, +1.5] | −5.0 % [−7.9, +0.9] | −1.5 % [−3.9, −0.1] | +5.2 % [+0.5, +9.8] | +1.0 % [−2.3, +4.9] | +0.7 % [−0.0, +1.9] | −1.0 % [−3.2, +1.5] |

## 4. The one test and the known-answer check

One test (§16.3): pooled H+P against H, scaled absolute error, mean over series per target week (48 weeks), DM-HLN
with 7 autocovariances, moving-block bootstrap with block 8, 2,000 draws, seed 0. Mean difference −0.2493
(H+P 0.5361, H 0.7854), interval −0.2893 to −0.2042. DM-HLN statistic −10.89, p = 1.9 × 10⁻¹⁴ (HAC variance).

| Part of the check | Result | Yes / no |
|---|---|---|
| 1. Pooled error falls by at least 5 % | −31.7 % | yes |
| 2. Interval lies below zero | −36.8 % to −26.0 % | yes |
| 3. H+P is below every control | H+P 0.5361; shift26 0.7894; exch1 0.7815; exch2 0.7858; exch3 0.7842 | yes |
| 4. Gain in soft drinks exceeds gain in analgesics | −38.8 % against −10.7 % | yes |

**Known answer found: yes** (`results.json`, `known_answer.found`).

Exploratory, Benjamini-Hochberg over the exploratory family (`comparisons.csv`): H+P beats every control (−31.4 % to
−32.1 %, every interval below zero). No control differs from H (−0.5 % to +0.5 %, every interval covers zero). H+P_last
does not differ from H pooled (BH p 0.99); per category it is worse than H in soft drinks (+5.2 %, BH p 0.0001) and
inside the noise elsewhere.

## 5. Weeks with and without a deal (target week's deal flag; `metrics.csv`)

| Points | H | H+P | Change | Interval |
|---|---|---|---|---|
| Deal weeks (18,121 points) | 1.5399 / 1.3143 | 1.1419 / 1.1286 | −25.8 % | [−33.6, −15.3] |
| Other weeks (66,174 points) | 0.5788 / 0.5328 | 0.3702 / 0.3569 | −36.0 % | [−44.1, −29.7] |

The gain is larger, in percent, in weeks without a deal. Knowing that a week has no deal keeps the forecast from
expecting one. One cell moves the other way: frozen entrees in deal weeks, where H+P has a lower scaled absolute
error (1.3372 against 1.4784) but a higher RMSSE (1.4998 against 0.8766), so a few very large errors grow.

H against the references: H is better than ETS pooled (−7.9 %, interval −11.8 to −4.1, BH p 0.004) and has a lower
error than seasonal naive (−17.7 %, interval −32.3 to −5.8; BH p 0.09, not rejected). ETS has a lower error than H in
bottled juice (0.5888 against 0.6176) and analgesics (0.6836 against 0.6906); seasonal naive is lower than H in
cheese (0.8096 against 0.8396).

## 6. Comparison with the published figures

**Corrected 2026-11-21, 14:28 CET after the citation check (`CITATION_CHECK_2026-11-21.md`); the earlier wording was the author's
fault: it was written from a tool summary and called the two measures "the same units".**

Iyer & Dabbeeru (arXiv 2610.25170v3, a preprint, not peer reviewed; their Table 20, read in the PDF) report the change
in WRMSSE item by store (a dollar-weighted squared error, mean over windows) of a trained LightGBM when every plan
input is set to "nothing planned" at prediction time: analgesics +0.075, bottled juice +0.098, snacks +0.116, cheese
+0.161, frozen entrees +0.162, soft drinks +0.195. With only the price set to the regular price: +0.037, +0.072,
+0.089, +0.136, +0.129, +0.168.

Our differences H − H+P are in scaled absolute error, and H is a model trained without the plan, not a trained model
with its inputs switched off: analgesics +0.074, snack crackers +0.139, frozen entrees +0.274, bottled juice +0.294,
cheese +0.335, soft drinks +0.380. **The measures and the designs differ, so the sizes cannot be compared.** What can
be compared is the direction and the order: in both, the plan helps in all six categories, analgesics has the
smallest gain and soft drinks the largest. The order of the four categories in between is not the same (theirs:
bottled juice, snacks, cheese, frozen entrees; ours: snack crackers, frozen entrees, bottled juice, cheese).

## 7. Deviations

1. **Target weeks.** "December 1995 to November 1996 (48 target weeks)" was read as the 48 weeks from the first week
   that starts in December 1995 (326, 1995-12-07) to week 373 (starts 1996-10-31). The protocol's two statements
   (12 months and 48 weeks) cannot both hold; the 48 weeks were kept.
2. **Deal codes.** The files hold more codes than the manual's B, C and S: also G, L, N and M (che 132,367 L rows;
   sdr 71,885 G rows). Only B, C and S count as a deal, as §16.1 says; the others count as no deal.
3. **Rows with 0 units and price 0.** They have OK = 1, so they are valid rows with 0 units. Their price is taken as
   "not recorded" and replaced by the store's last good price.
4. **Price rule wording.** "more than five times above or below a fifth of the item's median" was read as above
   5 × or below 1/5 × the item's median unit price across stores that week, with at least three stores.
5. **Regular price** is the item-store's own highest unit price over the 12 weeks up to that week (the item's price
   differs by store price zone).
6. **H+P_last** is its own model, trained on rows whose plan columns are those of the origin week, rather than the
   H+P model fed last values (as in `rq1_t1_m5.py`).
7. **Model encoding.** §16.2 names the T1 history features without fixing the weekly lags; the encoding in the
   `rq1_dominicks.py` docstring was fixed before the run (units at t, t−1, t−2, t−3, t−7, t−12; means over 4, 13 and
   52 weeks; units at w − 52; week of year), units divided by the item-store's training mean. The model is a direct
   pooled LightGBM written for this data (no MLForecast), because missing weeks must stay missing.
8. **References.** Seasonal naive, naive and ETS need a series without gaps, so missing weeks in their history were
   filled with the last valid week. ETS is `statsforecast` AutoETS with season 1 through the product wrapper
   `models._sf`.
9. **Scales.** s_m = mean |y_t − y_(t−52)| and s2 = mean (y_t − y_(t−1))² over pairs of valid training weeks
   (156 to the window's origin), the harness's weekly convention. The paper's scale is not known.
10. **Inner validation** chose one of the four parameter sets per category × window × variant × horizon (a set per
    model). Chosen counts are in `selection_params.csv`.
11. In the exchanged-plan controls, a series keeps its own plan only when it is the only kept series of its store.
    Such series per seed: che 10, sna 14, sdr 9, bjc 11, ana 9, fre 25.

## 8. Not verified

1. **The recorded price may partly reflect realized sales.** In weeks around a promotion some recorded prices lie between the
   regular and the deal price of the same item. They look like averages over a week in which the price changed. If a recorded price is an average weighted by units sold, it carries part of the
   week's demand, and H+P would then use more than the plan. Share of valid prices (weeks 156–373) whose cents end in
   9: ana 0.915, sdr 0.802, sna 0.778, che 0.679, bjc 0.550, fre 0.561. Bottled juice and frozen entrees, with the
   lowest shares, have large gains. This was not tested; the size of the gain should be read with it in mind. The
   direction of the gain is supported by the deal flags and by the controls.
2. The published figures (§6) were checked against the preprint's PDF on 2026-11-21; the source is a preprint.
3. The manual says the deal code is not set consistently. How many promotions have no code is not known.
4. The leak checks are the unit tests on synthetic data (26 tests pass: no unit value after the origin enters any
   feature; no plan value after the origin enters H or H+P_last; only the target week's plan enters H+P; controls;
   determinism; the inner fit never sees a target after the origin). On the real run, H+P_last and all four controls
   stay within 0.5 % of H pooled, which is what a leak-free set-up should give. A second run for determinism on the
   real data was not done.
5. Part B (§16.4) was not built or run.

## 9. Robustness (PROTOCOL §16.5)

Rule: `PROTOCOL.md` §16.5 (commit `f140f0e`), written after the Part A result and before this run. These are
robustness readings added afterwards; the Part A result (§1 to §8) stands as run. Code commit `3410321`
(`dominicks_data.py`, `rq1_dominicks.py`, config `configs/rq1_dominicks_robust.json`, tests). Run once,
2026-11-20: `THESIS_DATA_DIR/runs/rq1_dominicks_robust-4fd8b43a7c43/` (manifest git `a39392f`, which holds the same
Part A and robustness code plus the Part B files; `forecast_worker` clean; 1,202 s; `verify` passes). Every number
below is from `results.json`, `metrics.csv`, `comparisons.csv` and `data_summary.json` in that directory.

**What was run.** Same 1,800 series, 48 target weeks, LightGBM set-up, inner parameter choice, scales and bootstrap
as Part A. H and H+P were refitted in this run. New variants, each its own model:
- **H+D:** H plus the deal flag and its three codes. No price column.
- **H+Pchain:** H plus the deal columns plus a chain price share. The chain price is the median recorded unit price
  (`PRICE / QTY` of valid rows) of the same item at the other stores in the target week, at least three of them.
  The regular chain price is the highest such price in the last 12 weeks. With fewer than three other stores, the
  last known chain share is used. The own store's price and units are not read.
- **H+Pcut:** H plus the deal columns plus one flag: own price at least 5 % below the regular price.

**H reproduces.** Pooled scaled error of H is 0.785423094 in both runs, and H+P is 0.5361 in both (−31.74 %). The
H+P interval differs a little (−37.0 % to −26.0 % here, −36.8 % to −26.0 % in Part A) because this run gives that
row bootstrap seed 1; the Part A test used seed 0.

**Each variant against H, scaled absolute error, mean over series per target week; 95 % moving-block bootstrap
interval (block 8, 2,000 draws).** Deal week = the target week's own deal flag.

| variant | pooled | deal weeks | other weeks |
|---|---|---|---|
| H+P | −31.7 % (−37.0 to −26.0) | −25.8 % (−33.4 to −15.8) | −36.0 % (−43.6 to −29.9) |
| H+D | −12.6 % (−15.3 to −8.4) | −4.1 % (−11.8 to +5.4) | −18.7 % (−23.2 to −15.0) |
| H+Pchain | **−33.2 % (−39.0 to −27.3)** | −26.8 % (−33.6 to −17.3) | −37.8 % (−46.8 to −30.8) |
| H+Pcut | −20.3 % (−24.1 to −14.1) | −9.2 % (−17.3 to +4.1) | −28.4 % (−35.0 to −22.6) |

The H+Pchain pooled row is the robustness reading (seed 0). In the "other weeks" column the deal code is not set,
which the manual says does not prove there was no promotion (§2).

Per category, all weeks (pooled points per category as in Part A):

| category | H+P | H+D | H+Pchain | H+Pcut |
|---|---|---|---|---|
| cheese | −39.9 % (−47.2 to −30.4) | −15.0 % (−17.4 to −8.7) | −43.4 % (−51.7 to −34.6) | −29.0 % (−32.0 to −19.8) |
| snack crackers | −18.1 % (−23.3 to −12.6) | −9.7 % (−16.6 to +2.6) | −18.3 % (−23.9 to −11.5) | −14.4 % (−22.9 to −0.9) |
| soft drinks | −38.8 % (−48.9 to −28.9) | −9.4 % (−11.7 to −5.9) | −40.5 % (−50.7 to −29.9) | −19.1 % (−24.8 to −9.6) |
| bottled juice | −47.6 % (−63.1 to −37.4) | −18.1 % (−25.0 to −9.7) | −51.7 % (−70.2 to −38.7) | −28.6 % (−42.6 to −17.4) |
| analgesics | −10.7 % (−13.2 to −7.6) | −8.9 % (−10.7 to −6.7) | −9.7 % (−11.7 to −7.0) | −9.5 % (−11.0 to −7.2) |
| frozen entrees | −33.2 % (−47.6 to −16.9) | −15.5 % (−28.5 to −4.9) | −33.1 % (−46.3 to −16.4) | −21.3 % (−32.6 to −10.0) |

The deal-week and other-week split per category is in `comparisons.csv` (family "variant").
Pooled RMSSE against H: H+P −26.1 %, H+D −9.8 %, H+Pchain −28.7 %, H+Pcut −14.8 % (`metrics.csv`).

**Verdict in the rule's words.** The known answer counts as robust if H+Pchain lowers the pooled error by at least
5 % with an interval below zero. **H+Pchain lowers it by 33.2 % (interval −39.0 % to −27.3 %), so the known answer
counts as robust.**

**Check of the chain price, because its gain is as large as H+P's.** (1) A unit test changes the own store's price
and units in the target week and every later week; no H+Pchain feature and no forecast moves; changing another
store's price does move the column. (2) On the real soft-drink file, for 20 random series and all 218 weeks, an
independent recomputation from the raw CSV (median of `PRICE / QTY` over the other stores, OK = 1, at least three)
matched the panel's chain price in all 4,125 filled cells (largest difference 0). In 234 of those cells the median
with the own store included is different, so the own store is really left out. (3) In the target weeks the own price
share and the chain share have correlation 0.974 and are equal in 54.4 % of the item-store weeks. The manual says
promoted prices are "the same, chainwide" (p. 19). This explains why removing the own price changes little.
Check (2) and (3) were run once after the run, from the same code; their numbers are not in the run directory.

**Diagnostic: in-between prices.** Share of scored item-store weeks whose recorded unit price (to the cent) is not one
of the two most frequent prices of that item-store in weeks w−6 to w+6, and the H+P gain on those weeks and the
others (`results.json` → `known_answer.diagnostic_shares`, `comparisons.csv` family "diagnostic").

| category | in-between share | no price recorded | H+P gain, in-between weeks | H+P gain, other weeks |
|---|---|---|---|---|
| pooled | 0.204 | 0.080 | −32.6 % (−39.3 to −23.0) | −31.2 % (−36.0 to −26.4) |
| cheese | 0.329 | 0.026 | −38.2 % (−53.8 to −20.5) | −43.5 % (−48.9 to −34.3) |
| snack crackers | 0.164 | 0.012 | −11.1 % (−22.6 to +4.1) | −21.1 % (−26.8 to −16.1) |
| soft drinks | 0.404 | 0.126 | −35.7 % (−49.9 to −23.6) | −43.4 % (−56.9 to −30.1) |
| bottled juice | 0.116 | 0.240 | −35.7 % (−57.6 to −17.5) | −50.6 % (−65.6 to −39.4) |
| analgesics | 0.045 | 0.047 | −27.2 % (−46.0 to −17.7) | −8.5 % (−10.4 to −5.7) |
| frozen entrees | 0.166 | 0.020 | −32.1 % (−54.0 to −5.9) | −35.0 % (−56.9 to −12.1) |

About one scored week in five has an in-between price. The H+P gain is about the same on those weeks as on the
others pooled, and in five of six categories it is not larger on them.

**Reading.** The price column carries most of the gain: the deal codes alone give −12.6 %, the price share computed
from other stores gives −33.2 %, about the same as the own price (−31.7 %). The Part A size is therefore not
explained by the own store's averaged price. It may still contain a chain-wide effect: the other stores' recorded
prices could also be averages over the week, weighted by their own units, and chain-wide demand moves with the
store's demand (see "Not verified").

**What the manual says about PRICE.** The movement-file codebook lists `price` as "Retail Price" (manual p. 10,
printed page number). The remarks on p. 9 say only that for bundles "the price will reflect the total price of the
bundle". The manual does not say whether PRICE is the shelf price at one point in the week, a weekly average, or
revenue divided by units. It says the deal code "is not set by DFF on consistent basis" (p. 9).

### Deviations (robustness)
1. The chain price uses the recorded unit prices of other stores before the Part A outlier rule and before the
   last-good-price fill, because the outlier rule reads every store's price in the week, the own store included.
   The median over at least three stores is used instead of that rule.
2. "The two most frequent prices" with ties: the higher price first. Window w−6 to w+6, cut at the panel's ends
   (weeks 156 and 373). Weeks with no recorded price are their own group (share in the table).
3. H+Pcut: "at least 5 % below" is read as own price share ≤ 0.95.
4. The H+P pooled row of this run uses bootstrap seed 1 (the robustness reading H+Pchain uses seed 0); only the
   interval differs from Part A.
5. The run also wrote `forecasts_h2_weekly.parquet` for Part B (the horizon-2 models issuing at weekly origins);
   this does not change any Part A or robustness number.

### Not verified (robustness)
1. Whether the other stores' recorded prices are averages over the week. If they are, the chain share can carry
   chain-wide demand of the target week. This run cannot tell; the manual does not say (above).
2. The diagnostic is a rough count; it does not prove or rule out averaged prices.
3. Checks (2) and (3) of the chain price were run on soft drinks only.
4. A second run for determinism on the real data was not done; H reproducing Part A to all printed digits is the
   only cross-run check.

## 10. Decision reading (PROTOCOL §16.4)

Rule: `PROTOCOL.md` §16.4, with the sources of §16.5 (H, H+P, H+Pchain, ETS, seasonal naive, perfect foresight),
order level by the adaptive calibration of §15.8. Code `forecast_worker/experiments/rq1_dominicks_cost.py`, config
`configs/rq1_dominicks_cost.json`, tests `tests/test_rq1_dominicks_cost.py` (code commit `a39392f`, config commit
`00780be`). Run once, 2026-11-20: `THESIS_DATA_DIR/runs/rq1_dominicks_cost-0b3c2a1d2845/` (git `00780be`,
`forecast_worker` clean, 320 s; `verify` passes). Numbers from `metrics.csv`, `comparisons.csv`, `matched_fill.csv`
and `summary.json` there.

**Costs, lead time and the starting stock are assumptions, not data.** Holding 1 per unit-week, shortage 10 per lost
unit (2, 5 and 20 as sensitivity), order cost 0, lead time 1 week, weekly review, lost sales. **The data record
sales, not demand**: a sell-out looks like low demand, and a week without a valid row is counted as 0 sales.

**Timing and weeks.** The order for week t is placed at the end of week t−1 and uses only what is known at the end
of week t−2: the horizon-2 forecast issued at t−2 and sales up to t−2. For LightGBM the forecast comes from the
model of the latest window origin at or before t−2 (trained only on targets up to that origin), with features at
week t−2. The Part A windows have only one origin each, so these weekly issues were written by the robustness run
from the same horizon-2 models (at each window origin they equal the Part A-style horizon-2 forecast exactly; check
in `summary.json`). This gives a horizon-2 forecast for every target week 327 to 373. Week 326 would need an issue
at week 324, before the first origin (325), and has none. ETS is refitted at every issue week; seasonal naive uses
week t−52. The first two forecast weeks (327, 328) only feed the error pools. **Simulated weeks: 328 to 373.** Week
328 is served from the starting stock alone and is the same for every source. **All readings cover weeks 329 to 373
(45 weeks) and all 1,800 item-stores.** Starting stock: the mean sales of the 28 weeks ending at week 328, rounded
up (174,317 units in all). In the reading weeks 2,000 item-weeks have no valid row and 6,378 have 0 sales.

**Order level.** Forecast × exp(q), q the α-quantile of the source's own past log errors over the 300 item-stores of
the same category, all targets up to t−2 (270 to 13,500 errors). α starts at the target and is updated per item by
that item's outcome two weeks earlier (step 0.05, kept in 0.5 to 0.999).

**At the 10/11 target, ratio 10 (`metrics.csv`).** Cost = mean per item-week; total = over 1,800 items × 45 weeks.

| source | coverage (target 0.909) | fill rate | mean stock | holding | shortage | cost per item-week | total cost |
|---|---|---|---|---|---|---|---|
| H | 0.916 | 0.899 | 518.2 | 518.2 | 97.6 | 615.7 | 49,875,574 |
| H+P | 0.915 | 0.935 | 1,464.3 | 1,464.3 | 62.6 | 1,526.9 | 123,677,540 |
| H+Pchain | 0.915 | 0.943 | 940.9 | 940.9 | 54.6 | 995.5 | 80,635,874 |
| ETS | 0.920 | 0.884 | 4,881.3 | 4,881.3 | 111.4 | 4,992.7 | 404,409,417 |
| seasonal naive | 0.925 | 0.959 | 8,452.6 | 8,452.6 | 39.8 | 8,492.4 | 687,880,906 |
| perfect foresight | – | 1.000 | 2.5 | 2.5 | 0.0 | 2.5 | 204,842 |

Coverage at the other targets (H / H+P / H+Pchain / ETS / seasonal naive): 0.80 → 0.817 / 0.814 / 0.816 / 0.823 /
0.829; 0.85 → 0.862 / 0.861 / 0.862 / 0.866 / 0.874; 0.90 → 0.908 / 0.907 / 0.907 / 0.911 / 0.917; 0.95 → 0.954 /
0.951 / 0.950 / 0.957 / 0.959; 0.975 → 0.974 / 0.971 / 0.970 / 0.976 / 0.977. The calibration keeps every source
within 0.017 of its target.

**Cost differences at 10/11, ratio 10 (`comparisons.csv`; weekly mean cost over items, 45 weeks, moving-block
bootstrap block 8, 2,000 draws, seed 0):**

| comparison | difference | 95 % interval |
|---|---|---|
| H+P against H | **+148.0 %** | −49.0 % to +325.6 % |
| H+Pchain against H | **+61.7 %** | −37.2 % to +145.1 % |
| H+P against ETS | −69.4 % | −86.4 % to −61.9 % |
| H+Pchain against ETS | −80.1 % | −89.6 % to −74.1 % |

Against H the intervals include zero in both directions. Against ETS both plan models cost much less.

**Stock at a matched fill rate of 0.99** (as §15.8): not reached by H (fill 0.752 to 0.975 over the targets), H+P
(0.880 to 0.969), H+Pchain (0.890 to 0.978) or ETS (0.746 to 0.975). Seasonal naive reaches it at 21,749 units of
mean stock (between 0.95 and 0.975) (`matched_fill.csv`).

**Sensitivity (target = ratio / (ratio + 1); cost per item-week; difference with 95 % interval):**

| ratio | H | H+P | H+Pchain | ETS | H+P vs H | H+Pchain vs H | H+P vs ETS | H+Pchain vs ETS |
|---|---|---|---|---|---|---|---|---|
| 2 | 138.8 | 110.0 | 83.2 | 284.1 | −20.7 % (−43.1 to −2.5) | −40.0 % (−47.6 to −34.0) | −61.3 % (−79.6 to −35.9) | −70.7 % (−98.7 to −34.5) |
| 5 | 293.3 | 467.1 | 332.6 | 970.7 | +59.3 % (−48.3 to +134.5) | +13.4 % (−31.6 to +52.4) | −51.9 % (−81.1 to −40.1) | −65.7 % (−77.8 to −53.1) |
| 10 | 615.7 | 1,526.9 | 995.5 | 4,992.7 | +148.0 % (−49.0 to +325.6) | +61.7 % (−37.2 to +145.1) | −69.4 % (−86.4 to −61.9) | −80.1 % (−89.6 to −74.1) |
| 20 | 9,019.1 | 2,970.5 | 1,571.9 | 10,410.7 | −67.1 % (−99.4 to −45.4) | −82.6 % (−97.4 to −76.2) | −71.5 % (−77.3 to −66.6) | −84.9 % (−98.2 to −71.3) |

**What drives the cost numbers.** The mean stock levels are far above weekly sales (perfect foresight holds 2.5 units
per item-week). A check run once after the run, with the same code and inputs, re-computed H, H+P and H+Pchain at
10/11 and reproduced the run's mean costs exactly (615.75, 1,526.88, 995.50). It shows that the means are set by a
few items: for H+P, 79 % of all stock sits in the top 1 % of items (18 of 1,800), and soft drinks alone have a mean
cost of 8,562 per item-week; in the other five categories H+P costs less than H (cheese 230 against 721, snack
crackers 52 against 96, bottled juice 187 against 503, analgesics 8.5 against 13.3, frozen entrees 122 against 472).
The median item cost is 91.7 for H+P, 85.1 for H+Pchain and 272.8 for H. The cause is in the calibration as set up
here: the error pool mixes items of one category, and an item whose α climbs towards 0.999 takes an extreme quantile
of that pool (largest level 1,040 × the H+P forecast). This check is saved, with its script, in
`THESIS_DATA_DIR/runs/rq1_dominicks_cost-0b3c2a1d2845_check/` (no manifest). It is a reading of where the cost
sits, not a variant; no setting was changed after the run.

**Plain reading.** The calibration meets its coverage targets for every source, and the plan models reach higher fill
rates than H at every target except 0.975, where H+P is lower (0.969 against 0.975). On total cost the comparison with H is not settled: the means are dominated by a few
soft-drink items with extreme order levels, and the intervals against H include zero at ratios 5 and 10. Both plan
models cost far less than ETS at every ratio.

### Sanity checks (`summary.json` → `checks`)
- Perfect foresight has the lowest cost at every ratio: yes.
- Higher target gives more mean stock, for every source: yes (and fill rate never falls).
- Every cost is non-negative: yes. Unit balance (start + received − sold − end) holds exactly (largest error 0).
- Items 1,800 (300 per category); simulated weeks 328 to 373 (46); reading weeks 329 to 373 (45).
- Weekly LightGBM and ETS issues at the window origins equal the robustness run's horizon-2 forecasts on all 10,622
  scored points (largest difference 0).
- Forecasts below 0.1 units were raised to 0.1: H 2,734, H+P 467, H+Pchain 692, ETS 1,624, seasonal naive 1,293
  of 84,600 forecast cells; no forecast was missing.
- H+Pchain against H+P: the chain gain is close to H+P's in Part A terms (−33.2 % against −31.7 %), so the chain price
  was checked again (§9, "Check of the chain price"): it excludes the own store.

### Deviations (decision reading)
1. **Horizon-2 forecasts at weekly issue dates.** §16.4 asks for the horizon-2 forecast issued two weeks before each
   week; Part A issued forecasts only at the six window origins. The horizon-2 models of each window were used at
   the weekly issue dates of their window (features at the issue week, no refit), which gives a forecast for every
   target week from 327. Week 326 has none and is not simulated.
2. **Information at the order.** The order for t is placed at the end of t−1 but uses only information up to t−2 (the
   forecast's issue week), errors and α updates included. The rule does not state the order date; this keeps every
   source on the same information.
3. **Error pool.** §15.8 is written for one series. Here the pool is the source's own past log errors over the 300
   item-stores of the same category (the unit one LightGBM model is fitted on), and α is per item. A per-item pool
   would have needed 12 weeks of errors before the first order. This choice was made before the run; the cost
   readings above show it lets a few items take extreme levels.
4. **Zero sales and floors.** Forecasts are floored at 0.1 units so the log error exists; a week with 0 sales gives
   log error −inf, which stays in the pool. Item-weeks without a valid row count as 0 sales in the stock flow and
   are left out of coverage, pools and α updates.
5. **ETS** is refitted at every issue week (Part A fitted it at the window origins only), on the history filled by
   the last valid week, as in Part A.
6. **Starting stock** follows rq3.py's rule (28 periods ending at the first simulated week, × window 1, rounded up);
   it includes week 328's sales, as that rule does.
7. Readings exclude week 328 (the same for every source). Bootstrap block 8 weeks (as §16.3; §16.4 does not name a
   block); DM-HLN p-values (7 lags) are in `comparisons.csv` but not used.
8. The matched fill rate is 0.99 as in §15.8; §16.4 does not name one.

### Not verified (decision reading)
1. Costs and starting stock are assumptions; the data are sales, not demand. Sell-outs are not detected.
2. Whether the result changes with a per-item error pool or with α capped lower was not tested (not in the rule).
3. The concentration check (79 % of H+P stock in 18 items) was run once after the run and is outside the run
   directory's manifest.
4. A second run for determinism on the real data was not done; the unit tests check same input, same output.

## 11. Decision reading, corrected order level (PROTOCOL §16.6)

The decision section above (§10) used an order-level rule of the author that was faulty for item-level data. §10 is
kept unchanged as the record of that fault and is not read as a result on the signal.

Rule: `PROTOCOL.md` §16.6 (commit `b00fad8`). Code `forecast_worker/experiments/rq1_dominicks_cost2.py`, config
`configs/rq1_dominicks_cost2.json`, tests `tests/test_rq1_dominicks_cost2.py` (commit `6d3a752`). Run once,
2026-11-20: `THESIS_DATA_DIR/runs/rq1_dominicks_cost2-320953a34de7/` (git `6d3a752`, `forecast_worker` clean,
489 s). Numbers from `stock_check.csv`, `metrics.csv`, `pinball.csv`, `comparisons.csv`, `matched_fill.csv` and
`summary.json` there. Per-item weekly rows are in `item_weekly.parquet`; the LightGBM quantile issues in
`lgbm_h2_quantiles_weekly.parquet`.

**Costs, lead time and the starting stock are assumptions, not data.** Holding 1 per unit-week, shortage 10 per lost
unit (2, 5 and 20 as sensitivity), order cost 0, lead time 1 week, weekly review, lost sales. **The data record
sales, not demand**: a sell-out looks like low demand, and a week without a valid row counts as 0 sales.

**Order level.** H, H+P, H+Pchain: the horizon-2 LightGBM with the same features, rows and chosen parameter set as
the point model, trained with the quantile objective at each target; the level for week t is the forecast issued at
t−2, not below 0. The refitted point model reproduces the robustness run's weekly forecasts exactly (84,600 points
per source, largest difference 0). ETS and seasonal naive: the point forecast plus the target quantile of the item's
own additive errors on the training weeks 156 to 325 (ETS 141 to 163 errors per item, median 163; seasonal naive 90
to 111, median 111), not below 0. Everything else as §10: 1,800 item-stores, simulated weeks 328 to 373, readings
over weeks 329 to 373 (45 weeks), starting stock 174,317 units.

**Stock check (§16.6), applied before any other reading.** Mean weekly sales are 96.35 units per item. The largest
mean stock of any source, target and ratio is 490.5 units (seasonal naive at 0.975), 5.09 times weekly sales. No
row exceeds 20 times. The check passes.

**Coverage against target (`pinball.csv`, 79,000 item-weeks with a valid row).**

| target | H | H+P | H+Pchain | ETS | seasonal naive |
|---|---|---|---|---|---|
| 0.80 | 0.799 | 0.824 | 0.827 | 0.792 | 0.823 |
| 0.85 | 0.831 | 0.863 | 0.866 | 0.834 | 0.861 |
| 0.90 | 0.868 | 0.901 | 0.905 | 0.887 | 0.901 |
| 10/11 (0.909) | 0.876 | 0.910 | 0.911 | 0.899 | 0.910 |
| 0.95 | 0.913 | 0.947 | 0.946 | 0.946 | 0.952 |
| 0.975 | 0.945 | 0.970 | 0.970 | 0.970 | 0.976 |

H+P, H+Pchain and seasonal naive are within 0.03 of every target. H is below target from 0.85 upward (0.876 at
10/11). ETS is close to target from 0.95.

**Pinball loss (units, same rows).**

| target | H | H+P | H+Pchain | ETS | seasonal naive |
|---|---|---|---|---|---|
| 0.80 | 38.31 | 17.90 | 17.49 | 39.57 | 41.34 |
| 0.85 | 37.13 | 16.19 | 15.80 | 36.38 | 38.39 |
| 0.90 | 33.90 | 13.86 | 13.16 | 30.83 | 32.86 |
| 10/11 | 33.06 | 13.32 | 12.63 | 29.55 | 31.38 |
| 0.95 | 26.18 | 10.04 | 9.69 | 23.36 | 24.29 |
| 0.975 | 18.60 | 7.19 | 7.05 | 16.10 | 16.36 |

At 10/11 the plan models' pinball loss is about 60 % lower than H's. H is above ETS at every target from 0.85.

**Fill rate and mean stock per target, ratio 10 (`metrics.csv`).**

| target | H fill / stock | H+P | H+Pchain | ETS | seasonal naive |
|---|---|---|---|---|---|
| 0.80 | 0.655 / 67.5 | 0.886 / 73.3 | 0.890 / 77.8 | 0.648 / 63.5 | 0.720 / 150.6 |
| 0.85 | 0.693 / 89.8 | 0.902 / 86.1 | 0.906 / 91.3 | 0.715 / 87.3 | 0.754 / 169.7 |
| 0.90 | 0.744 / 129.4 | 0.919 / 105.3 | 0.923 / 107.5 | 0.794 / 128.2 | 0.811 / 211.1 |
| 10/11 | 0.759 / 137.2 | 0.922 / 110.1 | 0.925 / 108.5 | 0.810 / 140.4 | 0.825 / 223.2 |
| 0.95 | 0.822 / 204.4 | 0.940 / 138.0 | 0.942 / 136.4 | 0.872 / 229.3 | 0.895 / 335.2 |
| 0.975 | 0.878 / 275.3 | 0.957 / 192.3 | 0.958 / 190.3 | 0.922 / 343.2 | 0.948 / 490.5 |

Perfect foresight: fill 1.000, mean stock 2.53. At every target the plan models reach a higher fill rate than H with
less or similar stock.

**Total cost at 10/11, ratio 10.** Cost per item-week; mean and median over the 45 weekly means; total over
1,800 items × 45 weeks.

| source | mean | median | holding | shortage | total |
|---|---|---|---|---|---|
| H | 369.7 | 268.1 | 137.2 | 232.5 | 29,943,596 |
| H+P | 185.4 | 143.8 | 110.1 | 75.4 | 15,019,835 |
| H+Pchain | 180.3 | 144.1 | 108.5 | 71.8 | 14,604,085 |
| ETS | 323.7 | 227.0 | 140.4 | 183.2 | 26,216,612 |
| seasonal naive | 391.7 | 316.4 | 223.2 | 168.5 | 31,725,300 |
| perfect foresight | 2.5 | 3.5 | 2.5 | 0.0 | 204,842 |

**Cost differences at 10/11, ratio 10 (`comparisons.csv`; weekly mean cost over items, 45 weeks, moving-block
bootstrap block 8, 2,000 draws, seed 0).**

| comparison | pooled | che | sna | sdr | bjc | ana | fre |
|---|---|---|---|---|---|---|---|
| H+P vs H | **−49.8 %** (−64.8 to −38.9) | −58.2 % (−83.9 to −41.2) | −36.7 % (−57.9 to −24.3) | −40.9 % (−65.7 to −24.6) | −68.6 % (−83.6 to −50.4) | −24.3 % (−27.1 to −15.8) | −50.8 % (−73.7 to −28.1) |
| H+Pchain vs H | **−51.2 %** (−65.1 to −40.0) | −63.0 % (−91.0 to −45.8) | −38.9 % (−59.9 to −27.3) | −45.5 % (−67.4 to −27.2) | −59.0 % (−76.5 to −39.6) | −23.5 % (−26.3 to −15.3) | −44.5 % (−69.6 to −19.3) |
| H+P vs ETS | **−42.7 %** (−56.4 to −34.2) | −60.9 % (−86.7 to −39.7) | −39.3 % (−55.5 to −31.5) | −30.4 % (−48.5 to −25.1) | −50.4 % (−77.6 to −15.0) | −26.1 % (−28.3 to −15.6) | −42.3 % (−72.9 to −13.1) |
| H+Pchain vs ETS | **−44.3 %** (−56.6 to −35.3) | −65.4 % (−92.7 to −44.0) | −41.5 % (−58.6 to −32.9) | −35.8 % (−50.4 to −29.3) | −35.2 % (−67.0 to +5.2) | −25.3 % (−27.3 to −15.0) | −34.9 % (−68.1 to −3.7) |

Every pooled interval lies below zero. Per category, every interval lies below zero except H+Pchain against ETS in
bottled juice. Expected before the run: −10 to −30 % against H; the result is larger.

**Sensitivity (target = ratio / (ratio + 1); pooled; difference with 95 % interval).**

| ratio | H | H+P | H+Pchain | ETS | H+P vs H | H+Pchain vs H | H+P vs ETS | H+Pchain vs ETS |
|---|---|---|---|---|---|---|---|---|
| 2 | 117.9 | 78.8 | 82.7 | 124.9 | −33.1 % (−43.1 to −26.3) | −29.9 % (−40.3 to −21.6) | −36.9 % (−45.9 to −28.8) | −33.9 % (−43.1 to −24.9) |
| 5 | 241.2 | 133.9 | 130.7 | 225.9 | −44.5 % (−57.5 to −35.2) | −45.8 % (−58.6 to −36.5) | −40.8 % (−52.3 to −31.5) | −42.1 % (−53.6 to −32.9) |
| 10 | 369.7 | 185.4 | 180.3 | 323.7 | −49.8 % (−64.8 to −38.9) | −51.2 % (−65.1 to −40.0) | −42.7 % (−56.4 to −34.2) | −44.3 % (−56.6 to −35.3) |
| 20 | 544.1 | 254.8 | 250.3 | 478.6 | −53.2 % (−69.4 to −40.0) | −54.0 % (−69.7 to −39.5) | −46.8 % (−61.2 to −37.4) | −47.7 % (−61.4 to −36.4) |

**Stock at matched fill rates (`matched_fill.csv`, ratio 10, interpolated between neighbouring targets).** Fill 0.95:
H+P 169.4 units, H+Pchain 163.2 units (both between targets 0.95 and 0.975); H (highest fill 0.878), ETS (0.922)
and seasonal naive (0.948) do not reach it. Fill 0.99: no source reaches it.

**Plain reading.** With the corrected order level the stock stays near weekly sales and the check passes. The plan
models are closer to their coverage targets than H, have about 60 % lower pinball loss, and cost about half as much
as H at the 10/11 target. H+Pchain, which does not use the store's own price, gives the same size of gain as H+P.
Both cost 43 to 44 % less than ETS. H itself costs more than ETS at 10/11 (369.7 against 323.7), and its quantiles
cover less than the target.

### Sanity checks (`summary.json` → `checks`)
- Perfect foresight has the lowest cost at every ratio: yes.
- Higher target gives more mean stock and a fill rate that never falls, for every source: yes.
- Every cost is non-negative: yes. Unit balance holds exactly (largest error 0).
- Items 1,800 (300 per category); simulated weeks 328 to 373 (46); reading weeks 329 to 373 (45). In the reading
  weeks 2,000 item-weeks have no valid row and 6,378 have 0 sales.
- **Quantile ordering fails the 99 % bar.** Over the six targets of §16.6, the share of item-weeks where every higher
  target gives a level at least as high is 0.501 for H, 0.476 for H+P and 0.501 for H+Pchain (79,000 rows); the
  lowest share for one adjacent pair is 0.703, 0.683 and 0.691. ETS and seasonal naive are ordered in every row by
  construction. The crossings were not repaired; each target's level comes from its own model. A description made
  after the run, from `lgbm_h2_quantiles_weekly.parquet` (81,000 item-weeks, 329 to 373, valid or not): with a
  tolerance of 1 unit the ordered share is 0.596 (H), 0.644 (H+P), 0.659 (H+Pchain); the median crossing is 5.9, 2.7
  and 2.5 units against a mean 10/11 level of 165, 153 and 150 units.

### Deviations (corrected decision reading)
1. **Sensitivity targets.** §16.6 lists six targets. To keep §10's rule that each sensitivity ratio r uses the target
   r / (r + 1), quantile models were also trained at 2/3, 5/6 and 20/21.
2. **ETS training errors.** §16.6 says "additive errors on the training weeks". Read as the one-step in-sample
   residuals of AutoETS fitted once on weeks 156 to 325 (filled series), at weeks with a valid row. The order uses
   the horizon-2 forecast of ETS refitted at each issue week, so the errors are one step shorter than the forecast.
   Seasonal naive errors are y_m − y_(m−52) for m = 208 to 325, which equal its horizon-2 errors.
3. **Training weeks fixed.** The additive errors use weeks 156 to 325 only; they do not grow with the issue week.
4. **Scaling.** As in Part A, the LightGBM target is divided by the item's training mean and the forecast multiplied
   back; a quantile keeps its meaning under this scaling. The level is floored at 0 after scaling back.
5. **Parameter set.** The quantile models use the parameter set chosen for the point model at horizon 2 per category,
   variant and window (robustness run `results.json`); no separate choice by pinball loss.
6. Coverage and pinball loss are read over item-weeks 329 to 373 with a valid row (79,000). Matched fill rates 0.95
   and 0.99 are interpolated across the six targets at ratio 10.
7. Deviations 1, 2, 5, 6 and 7 of §10 apply unchanged (weekly issues, information at t−2, ETS refit, starting stock,
   week 328 left out, block 8; DM-HLN p-values in `comparisons.csv` but not used).

### Not verified (corrected decision reading)
1. Costs and starting stock are assumptions; the data are sales, not demand. Sell-outs are not detected.
2. Whether the cost result changes with quantile crossings repaired (for example by sorting) was not tested; the
   rule does not ask for it.
3. The crossing-size description above was computed once after the run and is outside the run's manifest.
4. A second run for determinism on the real data was not done; the unit tests check same seed, same output.
5. Whether ETS levels change with horizon-2 training errors in place of one-step residuals was not tested.

## Cost reading with deal codes only (PROTOCOL §19.5), 2026-11-21, 06:24 CET (author)

Run `rq1_dominicks_cost3-8c3d0e58a821` (code `1eabf58`, same module and rule as the second cost run; only the
source H+D and its two pairs added). `verify` passes. The rows of H, H+P, H+Pchain, ETS and seasonal naive are
identical to `rq1_dominicks_cost2-320953a34de7`. Serves RQ3. H+D = history plus deal codes, no price.

Mean cost per item-week, pooled over six categories, 45 weeks; interval = moving-block bootstrap (block 8, 2,000
draws); p = DM-HLN.

| Cost ratio (target) | H+D vs H | H+P vs H (reference) | H+D vs ETS |
|---|---|---|---|
| 2 (2/3) | −13.2 % (−16.3, −11.4) | −33.1 % (−43.1, −26.3) | −18.1 % (−21.3, −14.5) |
| 5 (5/6) | −18.5 % (−23.3, −14.4) | −44.5 % (−57.5, −35.2) | −12.9 % (−17.8, −8.5), p 0.0002 |
| 10 (10/11) | **−13.5 % (−17.6, −10.2)**, p < 0.001 | −49.8 % (−64.8, −38.9) | −1.2 % (−8.9, +4.6), p 0.80 |
| 20 (20/21) | −10.9 % (−14.4, −5.8), p 0.001 | −53.2 % (−69.4, −40.0) | +1.3 % (−4.5, +9.1), p 0.68 |

Per category at ratio 10, H+D vs H: cheese −15.9, snack crackers −31.9, soft drinks −7.5, bottled juice −15.2,
analgesics −17.9, frozen entrees −28.7 %; every interval below zero. H+D vs ETS is mixed: bottled juice +33.9 %
(+26.1, +51.7), soft drinks +9.1 % (−6.8, +21.6), the other four −16.3 to −34.7 %.

Comparability at ratio 10 (target coverage 0.909): coverage H 0.876, H+D 0.901, H+P 0.910, ETS 0.899; fill rate
0.759, 0.799, 0.922, 0.810; mean stock 137.2, 126.5, 110.1, 140.4. H is below target, as in the second cost run, so
part of the H+D gain against H may come from H's under-coverage; this is why ETS is shown beside it.

**Reading (author).** Deal codes alone, known in advance and with no price, lower the stock cost against the same
model without them at every ratio. Against ETS the gain is clear at low and middle ratios (2 and 5) and absent at
high ratios (10 and 20). About a quarter of the price-and-deal cost gain remains with deal codes alone (13.5 of
49.8 points at ratio 10). Limits unchanged: costs and starting stock are stated inputs; the data record sales, not
demand; quantile crossings are not repaired (0.508 of item-weeks fully ordered for H+D).

**Author's recompute.** From `weekly.csv`: pooled changes at all four ratios and the per-category changes at ratio
10 agree with `comparisons.csv` to 0.01 points. Intervals and p-values not recomputed.

## Diagnosis: why deal codes do not beat ETS at high cost ratios (PROTOCOL §16.7), exploratory

Rule §16.7 (`07fed10`) written before these numbers. Computed 2026-11-21, 13:18 CET by the author from the saved tables of run
`rq1_dominicks_cost3-8c3d0e58a821` (`later_16_7/diag.py`, full output `later_16_7/diag_out.txt`). No new
forecast, no new simulation, no intervals: a diagnosis, not a result.

Ratio 10, cost-optimal target 0.909, mean cost per item-week:

| Category | Coverage `H+D` / ETS | Holding `H+D` / ETS | Shortage `H+D` / ETS | `H+D` vs ETS at 0.909 | `H+D` vs ETS, each at its best target |
|---|---|---|---|---|---|
| Cheese | 0.890 / 0.911 | 148.6 / 262.3 | 290.3 / 295.4 | −21.3 % | −22.1 % |
| Snack crackers | 0.902 / 0.893 | 28.9 / 38.7 | 22.1 / 39.4 | −34.7 % | −34.7 % |
| Soft drinks | **0.834** / 0.880 | 295.0 / 424.4 | **697.3** / 485.5 | +9.1 % | +3.4 % |
| Bottled juice | **0.939** / 0.923 | **189.3** / 61.2 | 92.5 / 149.2 | +33.9 % | **−24.6 %** |
| Analgesics | 0.924 / 0.920 | 5.8 / 6.2 | 3.0 / 4.8 | −19.9 % | −21.5 % |
| Frozen entrees | 0.918 / 0.863 | 91.2 / 49.8 | 55.0 / 125.0 | −16.3 % | −26.6 % |
| Pooled | 0.901 / 0.899 | 126.5 / 140.4 | 193.4 / 183.2 | −1.2 % | −2.8 % (one target for all) |

- **Bottled juice:** the deal-code model orders too much. It covers 0.939 against a target of 0.909 and carries three
  times the stock of ETS (holding 189.3 against 61.2), while its shortage cost is lower (92.5 against 149.2). At the
  0.80 target it costs 158.6 against 210.5 for ETS at its best target. The loss at 0.909 is a calibration fault of
  the upper quantile, not a lack of information.
- **Soft drinks:** the deal-code model orders too little. It covers 0.834 against 0.909 and pays more shortage cost
  (697.3 against 485.5). Even at its best target it stays 3.4 % above ETS. With the price added (`H+P`) coverage is
  0.902 and cost 633.7 against 909.9 for ETS. Here the deal code alone does not carry enough information.
- **Pinball loss at 0.909:** `H+D` is below ETS in five categories (pooled 26.9 against 29.5); soft drinks is the
  exception (90.6 against 82.5). So the quantile forecast with deal codes is the better forecast in five categories,
  and the simulated cost differs from it because unsold stock is carried to later weeks.
- **With each category at its own best target** (chosen after the fact, so a diagnostic only) the mean cost is 284.4
  for `H+D` and 321.1 for ETS, −11.4 %.
- **Ratio 20** (one target simulated, 0.952): the same picture; soft drinks 0.875 covered against 0.924 for ETS.
- **The outside reviewer's guess** (a constant error spread that ignores deal weeks) does not apply: the order level
  is already a direct quantile forecast (§16.6).

**Reading by the author.** The high-ratio result against ETS is mostly a calibration problem by category (too much
stock in bottled juice, too little in soft drinks) and in one category a real limit of the signal (soft drinks need
the price). A repair exists inside the thesis: calibrate the order level per category on earlier weeks only, with the
adaptive method of RQ2. That would be a new run under a new rule; it has not been done.
