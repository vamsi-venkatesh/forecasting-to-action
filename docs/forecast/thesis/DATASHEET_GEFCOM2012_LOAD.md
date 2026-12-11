# Datasheet: GEFCom2012 load track (P16, PROTOCOL.md §21)

Written 2026-11-21 by the implementer. Every figure below is printed by
`python -m forecast_worker.experiments.load_temp_data` (function `checks` in
`forecast_worker/experiments/load_temp_data.py`) on the files listed here. No figure was typed by hand.

## Source and licence

- Source: `GEFCom2012.zip` (11,630,887 bytes), the author's public link on blog.drhongtao.com
  (`https://www.dropbox.com/s/epj9b57eivn79j7/GEFCom2012.zip`), retrieved 2026-11-21 12:16:18 UTC by the author.
- Stored outside git at `THESIS_DATA_DIR/gefcom2012_load_20261121/` with `manifest.json` (sha256 of the zip and of
  every extracted file). Only the Load folder was extracted.
- Licence line from `manifest.json`: "Not stated on the pages read. Academic use with citation: Hong, Pinson, Fan
  (2014), Global Energy Forecasting Competition 2012, Int. J. Forecasting 30(2), 357-363. Raw data not redistributed,
  not in git, not in the product."

## Files read (sha256 checked on every read)

| File | sha256 (first 16) | Content |
|---|---|---|
| `Load_history.csv` | a9bfbc68d49f2cfe | zone_id, year, month, day, h1..h24; thousands commas in quotes; 8 weeks empty; empty after 2008-06-30 hour 6 |
| `Load_solution.csv` | 7b47ca0c05cea60e | id, zone_id, date, h1..h24, weight; the 8 empty weeks and 2008-07-01..07; zone 21 (total) not used |
| `temperature_history.csv` | 19f4d0c315114cd6 | station_id, date, h1..h24 (degrees F); ends 2008-06-30 hour 6 |
| `temperature_solution.csv` | 3e3976ad742767eb | one row per station and hour, 2008-06-30 hour 7 .. 2008-07-07 hour 24 |
| `Holiday_List.csv` | ba3eea0f9483cee6 | US federal holidays 2004-2008 as text dates (observed dates as listed) |

`Load_benchmark.csv` is in the folder but is not read.

## Period and counts

- Days in the merged table: 1,650 (2004-01-01 .. 2008-07-07).
- Development days: 1,642 (2004-01-01 .. 2008-06-29), the last day with a complete load and temperature history.
  2008-06-30 (load only to hour 6 in the history, no solution) .. 2008-07-07 is the reserved block of dataset
  `gefcom2012_load` and is never used by P16.
- Zones: 20 in the files; 18 used (zones 2 and 7 left out, see below). Stations: 11.
- Load hours per zone in the development days: 39,408 (1,642 x 24); 38,070 from the history file and 1,512 hours
  (63 days) added from the solution file, of which the 8 weeks (56 days) fall in the development days.
- Conflicts where both history and solution hold a value: load 0, temperature 0.
- Holidays: 45 dates listed (2004-01-01 .. 2008-07-04), 44 in the development days. 2008 lists only New Year to
  Independence Day. Observed dates are used as listed, e.g. 2004-12-31 for New Year 2005, 2005-12-26 for Christmas
  2005 (25 December 2005 itself is not flagged).

## Duplicate check (zones 2 and 7 against zone 3; development days, 39,408 hours)

| Zone | Share of hours equal to zone 3 | Ratio to zone 3: mean | min | max | sd |
|---|---|---|---|---|---|
| 7 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 |
| 2 | 0.000000 | 0.926782 | 0.926773 | 0.926792 | 0.000003 |

Zone 7 is identical to zone 3 in every hour; zone 2 is 92.68 % of zone 3 in every hour (rounding only). This matches
Ben Taieb and Hyndman (2014). Both are left out (§21.2).

## Missing and zero hours (development days)

No load hour and no temperature hour is missing after the merge. Zero load hours: zone 4, 1 hour on 2004-11-25;
zone 9, 2 hours on 2007-10-04. They are left out of training targets and of every score (§21.2).

| Zone | Used | Hours | Missing | Zero | Mean load | Min | Max |
|---|---|---|---|---|---|---|---|
| 1 | yes | 39,408 | 0 | 0 | 18,684.3 | 7,319 | 45,547 |
| 2 | no (copy of 3) | 39,408 | 0 | 0 | 173,941.9 | 82,672 | 321,509 |
| 3 | yes | 39,408 | 0 | 0 | 187,683.7 | 89,204 | 346,909 |
| 4 | yes | 39,408 | 0 | 1 (2004-11-25) | 500.2 | 0 | 1,104 |
| 5 | yes | 39,408 | 0 | 0 | 7,802.7 | 1,525 | 18,713 |
| 6 | yes | 39,408 | 0 | 0 | 181,743.8 | 86,652 | 339,927 |
| 7 | no (copy of 3) | 39,408 | 0 | 0 | 187,683.7 | 89,204 | 346,909 |
| 8 | yes | 39,408 | 0 | 0 | 3,781.7 | 1,720 | 7,817 |
| 9 | yes | 39,408 | 0 | 2 (2007-10-04) | 67,627.9 | 0 | 100,128 |
| 10 | yes | 39,408 | 0 | 0 | 32,353.3 | 7,193 | 145,023 |
| 11 | yes | 39,408 | 0 | 0 | 108,047.4 | 49,085 | 250,134 |
| 12 | yes | 39,408 | 0 | 0 | 133,375.5 | 56,255 | 343,526 |
| 13 | yes | 39,408 | 0 | 0 | 19,709.9 | 8,516 | 45,880 |
| 14 | yes | 39,408 | 0 | 0 | 20,926.9 | 6,404 | 51,385 |
| 15 | yes | 39,408 | 0 | 0 | 62,410.6 | 27,819 | 131,843 |
| 16 | yes | 39,408 | 0 | 0 | 29,332.5 | 7,184 | 82,114 |
| 17 | yes | 39,408 | 0 | 0 | 32,931.7 | 16,177 | 70,247 |
| 18 | yes | 39,408 | 0 | 0 | 214,178.1 | 90,621 | 540,393 |
| 19 | yes | 39,408 | 0 | 0 | 78,493.6 | 25,536 | 200,744 |
| 20 | yes | 39,408 | 0 | 0 | 88,773.7 | 46,291 | 176,705 |

Units are as in the files (not stated there). Zone sizes differ by a factor of about 400 (zone 4 against zone 18), so
any total-cost figure is dominated by the large zones.

## Temperature (development days, degrees F)

| Station | Missing hours | Min F | Max F | Mean F |
|---|---|---|---|---|
| 1 | 0 | 12 | 103 | 59.43 |
| 2 | 0 | 0 | 95 | 54.48 |
| 3 | 0 | 8 | 98 | 55.78 |
| 4 | 0 | 11 | 103 | 59.95 |
| 5 | 0 | 6 | 99 | 56.41 |
| 6 | 0 | 7 | 103 | 58.48 |
| 7 | 0 | 8 | 104 | 58.62 |
| 8 | 0 | 6 | 103 | 58.97 |
| 9 | 0 | 5 | 100 | 56.38 |
| 10 | 0 | 5 | 102 | 58.56 |
| 11 | 0 | 0 | 98 | 54.66 |

## Not checked

- The place of zones and stations (not published). Whether the 8 solution weeks were filled by the organisers from
  the same meters as the history (assumed). Load units. Outages other than exact zeros (low but non-zero hours, e.g.
  in zone 9 or the 2008 jump in zone 10, are not flagged here).
