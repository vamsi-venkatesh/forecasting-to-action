# Results: temperature as an outside signal for day-ahead electricity load, 18 zones (P16)

Rule: `PROTOCOL.md` §21 (`aa4cb0e`), notes before the full run §21.11 (`1247cb8`), written before download, code and run.
Run: `rq1_load_temp-155df5d10ad8` (code `8817fe4`), 2026-11-21 13:32 to 13:54 CET (22 minutes, 774 tasks, no errors).
`verify` passes. Development data only; not a blind final test. Written 2026-11-21, 13:57 CET by the author.
Serves RQ1 (signal → forecast) and RQ3 (forecast → decision cost). A known-answer check for the stronger model
(LightGBM), not a new finding about electricity.

Data: GEFCom2012 load track, one US utility, 18 zones (zones 2 and 7 left out as copies of zone 3), hourly.
Scored days 2006-01-01 to 2008-06-29 (911 days, 393,550 scored hours per method). Decision: capacity for each hour of
day D fixed at the end of day D − 1. All changes in percent against `H` (LightGBM with calendar and past load, no
temperature); brackets are the two-way bootstrap interval (days in blocks of 14, and zones; 2,000 draws); p is
DM-HLN with Holm over the three confirmatory variants. "Control" is the same model with whole days of temperature
permuted within the month.

## 1. Forecast error (RQ1)

| Variant | Temperature used | Error change | Holm p | Zones with lower error | Without zones 9 and 10 |
|---|---|---|---|---|---|
| `H+Tlag` | observed, day D − 1 only | −3.0 (−4.8, −0.4) | < 0.001 | 17 of 18 | −4.2 (−5.3, −3.1) |
| `H+Tsim` 4 °F | day D with simulated forecast error | **−26.5 (−32.3, −19.8)** | < 0.001 | 18 of 18 | −30.7 (−34.0, −27.4) |
| `H+T` | observed, day D (upper bound) | −35.4 (−42.6, −27.1) | < 0.001 | 18 of 18 | −40.9 (−44.8, −36.8) |
| `H+Tsim` 2 °F / 6 °F | (not in the test family) | −32.3 / −21.0 | | 18 of 18 | −37.5 / −24.4 |
| Control | permuted days | +0.3 (−0.6, +1.3) | | 5 of 18 | +0.1 (−0.8, +0.9) |

Mean scaled error (mean percentage error): `H` 0.704 (13.2 %), `H+Tlag` 0.683 (12.7 %), `H+Tsim` 4 °F 0.518
(10.2 %), `H+T` 0.455 (9.5 %), control 0.707, a benchmark regression with observed temperature of the form attributed to Hong (trend, month, weekday by hour,
temperature polynomials by month and hour; the primary description was not read, see `CITATION_CHECK_2026-11-21.md`)
0.633 (12.7 %), seasonal naive 1.184 (21.1 %). The pooled percentage errors are raised by zone 9 (about 60 % for
every method); per zone `H+T` has 3.9 to 8.1 % in 16 zones, 17.1 % in zone 4 and 59.6 % in zone 9.

**Verdict under §21.6: all three variants pass** (Holm rejects, interval below zero, below the control, below `H`
and the seasonal naive).

## 2. Capacity cost (RQ3)

Change in total cost against `H`:

| Variant | Ratio 1 | Ratio 3 (primary) | Ratio 10 | Ratio 3, without zones 9 and 10 |
|---|---|---|---|---|
| `H+Tlag` | −3.5 (−4.9, −1.9) | **−3.6 (−5.3, −1.2)** | −3.0 (−5.8, +1.8) | −4.5 (−5.8, −3.1) |
| `H+Tsim` 4 °F | −29.6 (−35.4, −21.6) | **−30.7 (−36.8, −22.4)** | −30.4 (−38.1, −19.2) | −35.0 (−38.5, −31.1) |
| `H+T` | −40.9 (−48.4, −30.2) | **−42.4 (−50.0, −31.3)** | −41.8 (−51.3, −27.4) | −48.0 (−51.8, −43.5) |
| Control | +0.3 (−0.6, +1.2) | +0.1 (−0.9, +1.1) | +0.2 (−1.1, +1.7) | −0.1 (−1.1, +0.8) |

Holm p < 0.001 for the three variants at ratio 3. Coverage at ratio 3 (target 75 %): `H` 75.6, `H+Tlag` 75.0,
`H+Tsim` 4 °F 74.6, `H+T` 74.0 %; the largest difference to `H` at any ratio is 1.7 points, so every pair is
comparable. **Verdict under §21.7: all three variants lower cost at the primary ratio.** At ratio 10 the interval of
`H+Tlag` includes zero.

Total cost at ratio 3 relative to `H`: `H+T` 0.576, `H+Tsim` 2 °F 0.619, 4 °F 0.693, 6 °F 0.758, benchmark regression (observed temperature) 0.792, `H+Tlag` 0.964, control 1.001, seasonal naive 1.796.
So here the stronger model with the signal is cheaper than the stronger model without it and cheaper than the
benchmark regression with the same signal.

Second reading, mean of the 11 stations instead of a chosen station: error −3.8, −23.4, −31.5 %; cost at ratio 3
−4.5 (−6.4, −2.1), −27.6 (−33.0, −20.3), −37.8 (−44.8, −28.2) %. Same verdicts.

Per zone at ratio 3: `H+Tsim` 4 °F lowers cost in 17 of 18 zones (−17.8 to −40.8 % in 16 zones, −2.4 % in zone 9,
+2.5 % in zone 10). Zone 9 is the erratic zone of the published work; zone 10 has a jump in load in 2008.

## 3. What limits the result (stated by the author)

1. Temperature is an external factor (weather). External factors are inside the scope of the thesis (author,
   2026-11-21); this is a description of the signal, not a weakness of the result.
2. **Only `H+Tlag` uses what is truly known the evening before**, and its gain is small (3 to 4 %). `H+T` uses the
   temperature that happened. `H+Tsim` is a simulation; the error sizes (2, 4, 6 °F, split equally into a day part
   and an hour part) are assumptions and were not checked against a source. The gain falls as the assumed error
   grows: −32.3, −26.5, −21.0 % in error.
3. **The expectation in §21.8 was too low** (10 to 30 % for `H+T`, 0 to 8 % for `H+Tlag`, 5 to 20 % for `H+Tsim`);
   the `H+T` and `H+Tsim` results are above it. A leak was looked for and not found: features read load only at days
   D − 1, D − 2 and D − 7, and the benchmark regression, which uses no past load, also gains.
4. One utility, 2004 to 2008; the place of zones and stations is unknown and the station is chosen from 2005 data.
   Zones share the weather, so the effective sample is days, not zone-days.
5. The effect of temperature on load is well known. The result shows that the product's model uses such a signal
   and that the gain reaches the decision cost; it is not a discovery.
6. Cost ratios are assumptions; the capacity cost is a stylised reading, not a market settlement. The percent change
   is taken on total cost, so large zones weigh more.
7. LightGBM uses product defaults without tuning; the base model `H` has only three load lags and day statistics.
   A richer history-only model would make the temperature gain smaller.

## 4. Author's own recompute

From `forecasts.parquet` with separate code (`later_21/author_recheck.py`): mean percentage error per zone and method,
total-cost change and coverage for `H+Tlag`, `H+Tsim` 4 °F, `H+T` and the control at all three ratios agree with
the run (cost changes to 0.1 points: ratio 3 −3.6, −30.7, −42.4, +0.1). Intervals, p-values and the scaled error
were not recomputed. The feature and cost code were read by the author.
