# Results: leading indicators the published way, German manufacturing (PROTOCOL §17, P12)

Research question served: RQ1 (do outside signals improve forecasts).
Run folder: `THESIS_DATA_DIR/runs/rq1_de_leading-861fda9a527a` (passes `verify`; started 2026-11-20 03:04 CET,
finished 10:42 CET; the computer slept 06:11–09:34, computing time 15,316 s by the run's own clock).
Rule: PROTOCOL §17 (`31379a3`) with corrections §17.3.1 (`d57b69f`, `252489c`), both before the run.
Every number below is copied from `metrics.csv`, `comparisons.csv` and `results.json` of that folder and was
recomputed by the author from `forecasts.parquet`.

## 1 Design as run
24 divisions (C10–C33) of German manufacturing net turnover (Eurostat NETTUR, index), monthly; 58 forecast origins 2010-04 to 2024-07;
horizons 1, 3, 6, 12 months; 5,568 forecasts per method. Error: absolute error scaled by the in-sample seasonal
naive error (below 1 is better than seasonal naive in sample).
- L: LASSO on the division's own past (25 columns).
- L+I_tied: L plus the indicators tied to the division, with leads (1,069–1,273 columns).
- L+I_all: L plus every indicator (5,869 columns).
- Controls: two sets of random placebo indicators and the tied set shifted by 24 months.
- References: ETS, seasonal ARIMA, seasonal naive.
No fit failed to converge (0 warnings in 33,408 fits).

## 2 Scaled error
| Method | h=1 | h=3 | h=6 | h=12 | all |
|---|---|---|---|---|---|
| Seasonal ARIMA | 0.756 | 0.801 | 0.915 | 1.174 | 0.912 |
| ETS | 0.813 | 0.805 | 0.946 | 1.221 | 0.946 |
| L (own past) | 0.800 | 0.881 | 1.079 | 1.333 | 1.023 |
| L+I_all | 0.837 | 0.913 | 1.013 | 1.357 | 1.030 |
| L+I_tied | 0.818 | 0.923 | 1.063 | 1.453 | 1.064 |
| Placebo 1 | 0.936 | 1.012 | 1.150 | 1.494 | 1.148 |
| Placebo 2 | 0.961 | 1.014 | 1.202 | 1.553 | 1.182 |
| Shifted 24 months | 0.931 | 1.028 | 1.174 | 1.550 | 1.171 |
| Seasonal naive | 1.164 | 1.183 | 1.175 | 1.673 | 1.299 |

## 3 Sizes with intervals (percent change in error; negative is better; 95 % block-bootstrap interval)
| Comparison | h=1 | h=3 | h=6 | h=12 | all |
|---|---|---|---|---|---|
| L+I_tied vs L | +2.2 (−2.4 to +7.0) | +4.8 (−0.3 to +9.6) | −1.5 (−6.9 to +4.3) | +9.0 (−0.2 to +18.0) | +4.0 (+0.2 to +8.3) |
| L+I_all vs L | +4.7 (−0.3 to +9.5) | +3.7 (−1.9 to +9.1) | −6.1 (−11.9 to +0.5) | +1.8 (−3.8 to +11.4) | +0.7 (−2.6 to +5.9) |
| L+I_tied vs ETS | +0.6 (−6.4 to +7.5) | +14.5 (+6.9 to +21.7) | +12.4 (+4.0 to +20.5) | +19.0 (+5.2 to +30.9) | +12.4 (+5.9 to +18.8) |
| L+I_tied vs placebo 1 | −12.6 (−17.8 to −7.2) | −8.8 (−14.6 to −2.6) | −7.6 (−14.6 to +0.2) | −2.7 (−12.0 to +3.9) | −7.3 (−14.1 to −1.5) |
| L+I_tied vs placebo 2 | −14.9 (−20.7 to −9.3) | −9.0 (−14.3 to −4.4) | −11.5 (−18.3 to −5.2) | −6.5 (−15.4 to +3.2) | −10.0 (−14.5 to −4.2) |
| L+I_tied vs shifted | −12.2 (−18.1 to −6.2) | −10.3 (−15.1 to −5.0) | −9.4 (−17.0 to −2.4) | −6.3 (−15.3 to +0.7) | −9.1 (−14.2 to −4.7) |

## 4 Reading by the rule (§17)
- **Gain found: no, at every horizon** (`gain_check`): the tied set is below every control, but it is not
  below L by the required size, its interval does not lie below zero, and it is above ETS.
- Strict reading (Holm over four horizons, L+I_tied vs L): not distinguishable at any horizon.
- By division: L+I_tied is better than L in 6 of 24 and better than ETS in 4 of 24. The best method per division
  is seasonal ARIMA in 14, ETS in 6, L in 3, L+I_all in 1.
- Shock months: L 1.750, L+I_tied 1.777, L+I_all 1.783, ETS 1.597. 2022–2023: L 1.640, L+I_tied 1.712, ETS 1.630.
- §17.4 (decision reading) is not run, because no gain was found.

## 5 What the result says and what it does not
- The real indicators beat random and shifted ones by 7–10 % overall and 12–15 % at one month. They carry
  information; it is information the division's own past already holds.
- Adding about 1,200 columns costs 12–16 % (placebo vs L). The real indicators win most of that back and no more.
- The closest thing to a gain is L+I_all at six months: −6.1 % (−11.9 to +0.5) against L, still 7.1 % above ETS.
- Limits: the target is an official turnover index per division, not a company's sales as in Sagaert et al.
  (2018); the base model L is itself weaker than ETS and seasonal ARIMA; car registrations entered from the ECB
  series only; divisions C12 and C21 have no complete survey series of their own (C30 and C33 none for Germany).

Correction 2026-11-20 (author's wording fault, found by the implementer): the first version of this file said "production" and named only C12; the target is net turnover and C12 and C21 lack own survey series (`results.json`). No number changed.
