# Citation check: PROTOCOL §16, §18, §19, §21 and the four results files

Checked 2026-11-21. Read-only. No file in any repository was changed.
Files checked: `docs/forecast/thesis/PROTOCOL.md` (§16, §18, §19, §21 only), `RESULTS_DOMINICKS.md`,
`RESULTS_M5_LEVELS.md`, `RESULTS_M5_SNAP_COST.md`, `RESULTS_LOAD_TEMP.md`.
Downloaded papers and pages: `<SCRATCH>`.
Tools used: curl, pdftotext, WebSearch, WebFetch (one IDEAS page), Crossref public metadata API. No Firecrawl, no login.
Quotes are at most 15 words, copied from the text I extracted myself.

## 1. Table

| # | Our file and section | Our claim (short) | Paper | Status | What the paper says (quote, place) | Note |
|---|---|---|---|---|---|---|
| 1 | PROTOCOL §16; RESULTS_DOMINICKS §6 | Removing the plan worsens LightGBM item-by-store error by +0.075 (analgesics) to +0.195 (soft drinks), Table 20 | Iyer & Dabbeeru, arXiv 2610.25170v3 | verified (numbers) | Table 20, LightGBM "Plan off": Analgesics "+0.075", Soft drinks "+0.195"; caption: "Change in WRMSSE item by store, mean over windows" | The measure is WRMSSE item by store (dollar-weighted RMSSE), not a scaled absolute error. "Plan off" = every plan input set to "nothing planned" on the trained model, not a model trained without the plan. See corrections. |
| 2 | PROTOCOL §16 | Price set to regular price: +0.037 to +0.168 | Iyer & Dabbeeru | verified | Table 20, LightGBM "Price off": Analgesics "+0.037", Soft drinks "+0.168" | Min and max of the six categories are these two. |
| 3 | PROTOCOL §16 | Six 8-week windows Dec 1995 – Nov 1996 after 156 training weeks | Iyer & Dabbeeru | verified | Table 2: "156 weeks, from Sep 1992" and "6 of 8 weeks, Dec 1995 to Nov 1996" | |
| 4 | PROTOCOL §16.1 | Price cleaning "as in the paper" (5× / one fifth of median across ≥3 stores; last good price) | Iyer & Dabbeeru | verified | §4: "price more than five times above, or below a fifth of, the same item's median price" | Continues "(at least three) is treated as not recorded, and the store's last good price is used". |
| 5 | PROTOCOL §16.2 | Regular price = highest price in last 12 weeks; plan known at forecast date, as in the paper | Iyer & Dabbeeru | verified | §5: "regular price (its highest price in the last 12 periods)"; Table 3: "Plan: sees the plan for the forecast periods" | |
| 6 | RESULTS_DOMINICKS §6 | "Our differences H − H+P, in the same units, are +0.074 (analgesics) and +0.380 (soft drinks)"; "The summary gives only the two ends" | Iyer & Dabbeeru | contradicted | Table 20 caption: "Change in WRMSSE item by store"; §4 Measure: "weighted root mean squared scaled error (WRMSSE)" | Our figures are scaled absolute error; the paper's are dollar-weighted RMSSE. Not the same units. Table 20 gives all six categories (not only two ends): ana 0.075, bjc 0.098, che 0.161, fre 0.162, sdr 0.195, sna 0.116. |
| 7 | PROTOCOL §16.6 | Direct quantile forecast is the field's form for item-level data, as in Huber et al. 2019 | Huber, Müller, Fleischmann, Stuckenschmidt 2019 | abstract only | Abstract: "data-driven solution methods based on Machine Learning and Quantile Regression" | Abstract also: methods "do not require the assumption of a specific demand distribution"; bakery POS data. Supports the direction; "the field's form" is our wording. Full text behind a bot check / paywall. |
| 8 | PROTOCOL §16.6 | ... as in the M5 uncertainty competition | Makridakis et al. 2022, M5 uncertainty | abstract only | Abstract: "required the prediction of nine different quantiles" | Supports quantile forecasts; does not by itself say which methods were direct quantile models. |
| 9 | PROTOCOL §18 | Events and SNAP improve exponential smoothing by 5.7 % on average | Makridakis, Spiliotis, Assimakopoulos, M5 accuracy (preprint Oct 2020) | verified (preprint) | §5.1: "the average improvement of ESX over ES td is 5.7%"; Table 4 row "ES td vs. ESX" Average 5.7% | Published IJF version not read (not open access). |
| 10 | PROTOCOL §18 | 25.5 % at level 1, 2.7 % at level 9, about zero or negative at 10–12 | M5 accuracy (preprint) | verified (preprint) | Table 4 "ES td vs. ESX": 25.5% ... 2.7% (level 9), 0.2%, -0.1%, -0.2% (levels 10–12) | Level 10 is +0.2 % (a tiny gain), so "about zero or negative" holds. |
| 11 | PROTOCOL §18 | ARIMAX is 13 % better than ARIMA on average | M5 accuracy (preprint) | verified (preprint) | §4: "ARIMAX was found to be 13% more accurate than ARIMA td." | The comparison is against ARIMA td (top-down). |
| 12 | PROTOCOL §18; RESULTS_M5_LEVELS §2, §5.11 | Level 1: 0.374 (ARIMAX) against 0.615 (ARIMA) | M5 accuracy (preprint) | verified (preprint) | Table B: "ARIMA td 0.615" and "ARIMAX 0.374" (level 1, WRMSSE) | At level 1 (one series) WRMSSE equals RMSSE, so "RMSSE" is acceptable there. |
| 13 | PROTOCOL §18.2 | The two published regressors: number of states with SNAP (0–3) and a 0/1 special-event flag | M5 accuracy (preprint) | verified (preprint) | Appendix, benchmark 13: "takes values 0, 1, 2 or 3, based on the number of States" | Second variable: "binary and indicates whether or not the examined date includes a special event". |
| 14 | PROTOCOL §18.2 | The paper fits level 1 and spreads the forecast top-down | M5 accuracy (preprint) | verified (preprint) | Benchmark 16 (ARIMAX): "The top-down method is used for reconciliation." | ESX is "Similar to ES td". The preprint's text for ARIMA td has an apparent typo ("predicted using the bottom-up method"). |
| 15 | PROTOCOL §18.4 | Level 1 published at about 25–39 % | M5 accuracy (preprint) | verified (preprint) | Table 4: 25.5% (ES); Table B 0.374 vs 0.615 gives −39.2 % (my arithmetic) | |
| 16 | RESULTS_M5_LEVELS §5.9 | Published ladder, levels 1–9: −25.5, −10.1, −5.6, −17.3, −11.3, −6.2, −4.7, −3.4, −2.7 % | M5 accuracy (preprint) | verified (preprint) | Table 4 "ES td vs. ESX": 25.5% 10.1% 5.6% 17.3% 11.3% 6.2% 4.7% 3.4% 2.7% | All nine match. The file still says "not checked here against the PDF". |
| 17 | RESULTS_M5_LEVELS §2, §5.11 | Published level-1 change −39 % | M5 accuracy (preprint) | verified (preprint) | Table B values as row 12; 0.374 / 0.615 − 1 = −39.2 % | Computed, not stated in the paper as a percent. |
| 18 | PROTOCOL §18 | Title "The M5 Accuracy competition: Results, findings and conclusions" | M5 accuracy | partly | Preprint title: "The M5 Accuracy competition: Results, findings and conclusions"; published (Crossref, RePEc): "M5 accuracy competition: Results, findings, and conclusions" | Our title is the preprint's. Cite the published title. |
| 19 | PROTOCOL §19 "Why" (a) | Food is "the only goods SNAP pays for" | M5 accuracy (preprint), footnote 8 | partly | Footnote 8: "Electronic Benefits Transfer debit card to purchase food products" | Supports "food"; "only" is not stated. USDA page returned Access Denied. |
| 20 | RESULTS_M5_SNAP_COST §1 | "SNAP days fall on fixed days of the month in each state" | M5 accuracy (preprint), footnote 8 | partly | Footnote 8: "benefits are dispersed to people across 10 days of the month" | The paper says "In many states", 10 days; it does not say the days are fixed. Our sentence is a reading of the M5 calendar file and must be attributed to the data, not to the paper. |
| 21 | PROTOCOL §19; RESULTS_M5_SNAP_COST §4.3 | Steinker et al. use a sales forecast with weather to plan fulfilment-centre workforce and report the change in excess cost | Steinker, Hoberg, Thonemann 2017 | abstract only | Abstract: "weather forecasts in the planning process for the order fulfillment center workforce" | Abstract also: "excess costs can be reduced by 11.6%" (perfect information scenario). Our files already say abstract only; the cost form is ours. |
| 22 | PROTOCOL §21.1 | Hong, Pinson, Fan 2014: data paper, read as abstract and data page | Hong, Pinson, Fan 2014 | abstract only | Abstract: "The complete data set, including the solution data, is published along with this paper" | Our file states the limit correctly. |
| 23 | PROTOCOL §21.2 | Data from the author's public link on blog.drhongtao.com; cite Hong et al. 2014; licence not stated | Hong blog post "GEFCom2012 Load Forecasting Data" (2016-07) | verified | Blog: "you should cite this paper to acknowledge the source" | The blog links a Dropbox file `GEFCom2012.zip`; no licence on the page. File size 11.6 MB not checked. |
| 24 | PROTOCOL §21.1 | 20 zones, 11 stations, 2004-01-01 to 2008-06-30 | Ben Taieb & Hyndman 2014 (authors' preprint) | verified | §1: "from the first hour of 1 January 2004 to the sixth hour of 30 June 2008" | Also: "hourly temperatures from 11 weather stations". |
| 25 | PROTOCOL §21.1 | Non-linear: cooling above about 20 °C, heating below about 15 °C | Ben Taieb & Hyndman | verified | §2: "For temperatures above 20◦ C, air conditioning usage drives demand" | Shown for Zone 18 against station 9 only. |
| 26 | PROTOCOL §21.1 | Current and lagged temperature and lagged load as predictors; calendar terms incl. holidays | Ben Taieb & Hyndman | verified | Abstract: "main predictors being current and past temperatures as well as past demand" | §4.1: US federal holidays; time-of-year, day-of-week, time-of-day. |
| 27 | PROTOCOL §21.1 | Station chosen per zone on held-out data | Ben Taieb & Hyndman | verified | §3: "for each zone, the site which minimises the error over the testing week" | Testing week = last week of the available data. |
| 28 | PROTOCOL §21.1 | Zones 3 and 7 identical; zone 2 is 92.68 % of zone 3 | Ben Taieb & Hyndman | verified | §2: "Zone 2 contains values that are exactly 92.68% of the demand values" | |
| 29 | PROTOCOL §21.1; RESULTS_LOAD_TEMP §2 | Zone 9 erratic and not tied to temperature; zone 10 jumps in 2008 | Ben Taieb & Hyndman | verified | §2: "Zone 9 contained very erratic demand patterns which did not seem to relate" | Also: "Zone 10 has a big jump in demand in year 2008." |
| 30 | PROTOCOL §21.1 | "with real temperature the error is much lower than with a forecast temperature (their Figure 9)" | Ben Taieb & Hyndman | partly | Fig. 9 caption: "RMSE over the testing week using real temperature (in blue) and forecasted temperature" | Their "forecasted temperature" is "the average temperature at the same period across the years" (§3), not a weather forecast. The text does not say "much lower"; I could not read the bar values from the text. One testing week only. |
| 31 | PROTOCOL §21.4; RESULTS_LOAD_TEMP §1, §2 | Hong's published benchmark regression: trend, month, weekday × hour, temperature polynomials by hour and month | Hong, Pinson, Fan 2014 (primary); Ziel & Liu, arXiv 1603.01376 (secondary) | not reachable (primary) | Secondary, Ziel & Liu §4.1: "Tao's Vanilla Benchmark model used in GEFCom2012 (Hong et al., 2014a)" | Ziel & Liu eq. (10)–(11): month, weekday, hour, weekday×hour, T, T², T³, each times month and hour; no trend term in their version. The trend term is not confirmed from any text I read. |

Counts over the 31 rows: **verified 21** (rows 1–5, 9–17, 23–29; rows 9–17 against the October 2020 preprint only),
**partly 4** (18, 19, 20, 30), **contradicted 1** (6), **abstract only 4** (7, 8, 21, 22), **not reachable 1** (31).

## 2. Must be corrected in our text

1. **RESULTS_DOMINICKS §6, "in the same units".** Wrong. Iyer & Dabbeeru Table 20 reports the change in **WRMSSE item
   by store** (dollar-weighted RMSSE, mean over windows); our H − H+P is a difference in scaled absolute error. Remove
   "in the same units" and the size comparison ("analgesics ... at nearly the same size"; "+0.074 to +0.380 is wider
   than +0.075 to +0.195"). Only the direction and the order of categories can be compared.
2. **RESULTS_DOMINICKS §6, "The summary gives only the two ends".** Out of date. Table 20 gives all six LightGBM
   "plan off" values: analgesics +0.075, bottled juice +0.098, cheese +0.161, frozen entrees +0.162, soft drinks
   +0.195, snacks +0.116 ("price off": +0.037, +0.072, +0.136, +0.129, +0.168, +0.089). The one-by-one ordering can now
   be compared (order only, not size).
3. **PROTOCOL §16 and RESULTS_DOMINICKS §6, "removing the promotion plan"**, "item-by-store scaled error".
   The paper's "plan off" sets every plan input to "nothing planned" (regular price, no lever) at prediction time on
   the trained model; it is not a model trained without the plan, as our H is. Write "WRMSSE item by store" and
   describe it as an input ablation. The status lines "read through a tool summary ... not yet checked"
   (PROTOCOL §16, RESULTS_DOMINICKS §6 and §8.2) can be updated: numbers now checked against the v3 PDF.
4. **PROTOCOL §18, title of the M5 paper.** The title used is the 2020 preprint's. Published (IJF 38(4)):
   "M5 accuracy competition: Results, findings, and conclusions".
5. **PROTOCOL §18 vs RESULTS_M5_LEVELS §2, §5.9, §5.13.** PROTOCOL says the text was "checked by the author from the
   PDF"; the results file says it was not. All numbers do match the October 2020 preprint, but the **published
   version was not read** (paywalled). Either read the published article before citing page or table numbers, or cite
   with the note that the figures were checked against the preprint.
6. **PROTOCOL §18, "ARIMAX is 13 % better than ARIMA".** The paper compares against **ARIMA td** (top-down). Say so.
7. **RESULTS_M5_SNAP_COST §1, "SNAP days fall on fixed days of the month in each state".** Not from the paper. The M5
   paper says benefits are dispersed across 10 days of the month in many states. Attribute the fixed-days statement to
   the M5 `calendar.csv` (our own reading of the data), not to the paper.
8. **PROTOCOL §19, "food, the only goods SNAP pays for".** The M5 footnote supports "food products"; "only" needs a
   USDA source (not reachable from here) or should be softened to "SNAP benefits are for food".
9. **PROTOCOL §21.1, Figure 9 sentence.** Their "forecasted temperature" is a climatological average (same period
   across years), and the result is one testing week. Rephrase: "with the real temperature the error on their test
   week is lower than with an average-temperature forecast (their Figure 9)", and do not say "much lower" unless the
   figure values are read.
10. **PROTOCOL §21.4 / RESULTS_LOAD_TEMP, Hong's benchmark regression.** The primary description (Hong, Pinson, Fan
    2014) was not read. The secondary description (Ziel & Liu) has no trend term. Before citing the benchmark's form
    as "published", read the primary source; RESULTS_LOAD_TEMP already says our version has no holiday term.

Caution, not an error: Iyer & Dabbeeru is an arXiv preprint (v3, 17 Nov 2026), not a peer-reviewed article.

## 3. Safe to cite (bibliographic data as read)

1. **Iyer, K. & Dabbeeru, M.** "Forecasting Retail Sales at Every Grain: Trees, Foundation Models, Transformers and
   World Models Compared on Four Public Data Sets." arXiv:2610.25170v3 [cs.LG], 17 Nov 2026 (first version dated
   2026-10-18 on the abs page). Venue: arXiv preprint; no journal, volume, issue, pages or DOI read.
   Read from: https://arxiv.org/abs/2610.25170v3 and https://arxiv.org/pdf/2610.25170v3. Safe for rows 1–5 with the
   corrections above (metric = WRMSSE item by store; ablation design).
2. **Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2022).** "M5 accuracy competition: Results, findings, and
   conclusions." International Journal of Forecasting 38(4), 1346–1364. DOI 10.1016/j.ijforecast.2021.11.013.
   Bibliographic data from https://econpapers.repec.org/RePEc:eee:intfor:v:38:y:2022:i:4:p:1346-1364 and the
   Crossref API. Text read: preprint, Oct 2020, https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf
   (Table 4, Table B, §4, §5.1, Appendix benchmarks 11–16, footnote 8). Safe for rows 9–17 with the note that the
   published text was not read.
3. **Ben Taieb, S. & Hyndman, R. J. (2014).** "A gradient boosting approach to the Kaggle load forecasting
   competition." International Journal of Forecasting 30(2), 382–394. DOI 10.1016/j.ijforecast.2013.07.005.
   Bibliographic data from https://ideas.repec.org/a/eee/intfor/v30y2014i2p382-394.html and Crossref. Text read:
   authors' preprint https://robjhyndman.com/papers/kaggle-competition.pdf (§1–§4, Figure 9 caption). Safe for rows
   24–29; row 30 needs the rewording.
4. **Hong, T., Pinson, P. & Fan, S. (2014).** "Global Energy Forecasting Competition 2012." International Journal of
   Forecasting 30(2), 357–363. DOI 10.1016/j.ijforecast.2013.07.001. From
   https://ideas.repec.org/a/eee/intfor/v30y2014i2p357-363.html and Crossref; data page
   https://blog.drhongtao.com/2016/07/gefcom2012-load-forecasting-data.html. Safe as the data source citation only
   (abstract only); not for the benchmark's exact form.
5. **Steinker, S., Hoberg, K. & Thonemann, U. W. (2017).** "The Value of Weather Information for E-Commerce
   Operations." Production and Operations Management 26(10), 1854–1874. DOI 10.1111/poms.12721.
   From https://ideas.repec.org/a/bla/popmgt/v26y2017i10p1854-1874.html (no abstract there) and Crossref; abstract
   read at https://academicnewsletter.sufe.edu.cn/info/379561 (an indexing page that reproduces the abstract).
   Safe only for what the abstract says (weather forecasts in workforce planning; excess cost change).
6. **Huber, J., Müller, S., Fleischmann, M. & Stuckenschmidt, H. (2019).** "A data-driven newsvendor problem: From
   data to decision." European Journal of Operational Research 278(3), 904–915. DOI 10.1016/j.ejor.2019.04.043.
   From https://ideas.repec.org/a/eee/ejores/v278y2019i3p904-915.html (abstract and citation). Safe only for the
   abstract's statement (ML and quantile regression without a distribution assumption).
7. **Makridakis, S., Spiliotis, E., Assimakopoulos, V., Chen, Z., Gaba, A., Tsetlin, I. & Winkler, R. L. (2022).**
   "The M5 uncertainty competition: Results, findings and conclusions." International Journal of Forecasting 38(4),
   1365–1385. DOI 10.1016/j.ijforecast.2021.10.009 (DOI from Crossref; the IDEAS page text was cut at "10.00").
   From https://ideas.repec.org/a/eee/intfor/v38y2022i4p1365-1385.html. Abstract only: nine quantiles were forecast.
8. Secondary, for the benchmark form only: **Ziel, F. & Liu, B.** "Lasso Estimation for GEFCom2014 Probabilistic
   Electric Load Forecasting." arXiv:1603.01376 (version, venue, year of journal version not read).
   https://arxiv.org/pdf/1603.01376. Not a substitute for the primary source.

## 4. Not checked or not reachable

- **Hong, Pinson, Fan (2014) full text** — paywalled; the benchmark ("Vanilla") regression form, its trend term and
  Table 3 were not read. Hong's 2010 NCSU dissertation (likely primary description of the benchmark) not opened.
- **Published IJF text of the M5 accuracy paper** — not open access; only the October 2020 preprint was read.
- **Huber et al. 2019 full text** — Mannheim repository (madoc) serves a bot check; not bypassed. Abstract only.
- **Steinker et al. 2017 full text** — paywalled; Cologne repository serves a bot check. Abstract only.
- **M5 uncertainty paper full text** — not opened; abstract only.
- **USDA SNAP eligible-foods page** — "Access Denied" to curl; the "only food" statement is unverified.
- **GEFCom2012.zip size (11.6 MB)** — not checked (no download made).
- **Dominick's data manual** (Kilts Center; SALE codes B, C, S; PRICE/QTY; validity flag) — a data manual, not a
  paper; not checked here.
- **Papers named in the brief but not attributed in the in-scope sections:** Sagaert et al. 2018 (only §17,
  RESULTS_DE_LEADING, RESULTS_IOWA_FACTORS_D11), Goltsos et al. 2022 (only §15, line 666), Ma et al. and Huang et al.
  (not found in PROTOCOL.md or any RESULTS_*.md). Not checked.
