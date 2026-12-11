# Results: Iowa operations case (PROTOCOL_IOWA_OPS.md sections 2-6, deviations D1, D2)

Written by `python -m forecast_worker.experiments.iowa_ops report` from the run folders listed at the end; every number is read from a file in a folder that `verify` accepts. Costs are stated simulation inputs (D2: price = dollars per bottle of the item's last 8 sales weeks, cost = price / 1.5), not the warehouse's books.

## 1. Confirmatory result (year 1, 2024-11-04 to 2025-10-27)

Total cost (holding + lost margin) of the system minus the other method at the settings chosen on the tuning year, paired by item; pooled DM-HLN over weeks on the mean over items (lags 1), moving-block bootstrap (block 2), Holm over the two.

| comparison | total A USD | total B USD | A - B USD | % of B | 95 % block-bootstrap interval of A - B, USD | DM-HLN p | Holm p | verdict |
|---|---:|---:|---:|---:|---|---:|---:|---|
| system=0.85 vs spreadsheet=1.25 | 7,411,446 | 6,849,892 | 561,554 | 8.20 | 88,248 to 1,069,345 | 0.0366 | 0.0733 | not distinguishable |
| system=0.85 vs fixed=2.75 | 7,411,446 | 7,612,368 | -200,922 | -2.64 | -633,590 to 289,622 | 0.453 | 0.453 | not distinguishable |

Expected before the run (section 0): system 5 to 15 % below the spreadsheet method and more than 15 % below the fixed rule.

## 2. Settings chosen on the tuning year (2023-11-06 to 2024-10-28)

| method | setting | tuning-year fill rate |
|---|---:|---:|
| fixed rule k | 2.75 | 0.9517 |
| spreadsheet z | 1.25 | 0.9516 |
| system τ | 0.85 | 0.9510 |

## 3. Stock and cost, year 1, 2024-11-04 to 2025-10-27 (confirmatory)

Items simulated 1,912 of 1,912 eligible (dropped: no price 0, no pack 0); share of the year's dollars 0.8403; 52 weeks.

| method | setting | avg stock USD | holding USD | lost margin USD | total cost USD | fill rate | weeks without stock-out |
|---|---:|---:|---:|---:|---:|---:|---:|
| system | 0.85 | 3,872,641 | 968,160 | 6,443,286 | 7,411,446 | 0.9462 | 0.9033 |
| spreadsheet | 1.25 | 4,840,102 | 1,210,026 | 5,639,867 | 6,849,892 | 0.9529 | 0.9033 |
| fixed | 2.75 | 4,791,461 | 1,197,865 | 6,414,502 | 7,612,368 | 0.9465 | 0.9188 |
| perfect foresight (reference) | - | 191,856 | 47,964 | 0 | 47,964 | 1.0000 | 1.0000 |

## 4. Stock and cost, year 2, 2025-11-03 to 2026-10-19 (seen in a descriptive report on 16 November 2026)

Items simulated 1,956 of 1,956 eligible (dropped: no price 0, no pack 0); share of the year's dollars 0.8423; 51 weeks.

| method | setting | avg stock USD | holding USD | lost margin USD | total cost USD | fill rate | weeks without stock-out |
|---|---:|---:|---:|---:|---:|---:|---:|
| system | 0.85 | 3,668,279 | 899,434 | 7,349,960 | 8,249,394 | 0.9359 | 0.8997 |
| spreadsheet | 1.25 | 4,667,983 | 1,144,554 | 6,530,319 | 7,674,872 | 0.9431 | 0.9001 |
| fixed | 2.75 | 4,423,171 | 1,084,527 | 7,186,727 | 8,271,254 | 0.9374 | 0.9127 |
| perfect foresight (reference) | - | 183,531 | 45,000 | 0 | 45,000 | 1.0000 | 1.0000 |

Year 2 comparisons (descriptive, same test):

| comparison | total A USD | total B USD | A - B USD | % of B | 95 % block-bootstrap interval of A - B, USD | DM-HLN p | Holm p | verdict |
|---|---:|---:|---:|---:|---|---:|---:|---|
| system=0.85 vs spreadsheet=1.25 | 8,249,394 | 7,674,872 | 574,522 | 7.49 | -7,173 to 1,039,925 | 0.0476 | 0.0952 | not distinguishable |
| system=0.85 vs fixed=2.75 | 8,249,394 | 8,271,254 | -21,860 | -0.26 | -612,474 to 515,202 | 0.945 | 0.945 | not distinguishable |

Exploratory (D2.1): the same year 2 runs costed with the recorded state cost and price vs D2's dollars per bottle / 1.5 (1,956 items with a full record).

| method | setting | cost source | avg stock USD | total cost USD | fill rate |
|---|---:|---|---:|---:|---:|
| fixed | 2.75 | dollars_per_bottle / 1.5 (D2) | 4,423,171 | 8,271,254 | 0.9374 |
| fixed | 2.75 | recorded | 4,370,413 | 8,254,392 | 0.9372 |
| oracle | 0.0 | dollars_per_bottle / 1.5 (D2) | 183,531 | 45,000 | 1.0000 |
| oracle | 0.0 | recorded | 180,641 | 44,292 | 1.0000 |
| spreadsheet | 1.25 | dollars_per_bottle / 1.5 (D2) | 4,667,983 | 7,674,872 | 0.9431 |
| spreadsheet | 1.25 | recorded | 4,618,068 | 7,657,424 | 0.9430 |
| system | 0.85 | dollars_per_bottle / 1.5 (D2) | 3,668,279 | 8,249,394 | 0.9359 |
| system | 0.85 | recorded | 3,627,988 | 8,237,392 | 0.9358 |

## 5. Cost against fill rate, every setting

tuning year 2023-11-06 to 2024-10-28:

| method | setting | fill rate | total cost USD | avg stock USD |
|---|---:|---:|---:|---:|
| fixed | 2.0 | 0.8729 | 15,591,267 | 1,649,831 |
| fixed | 2.25 | 0.9124 | 11,072,813 | 2,477,098 |
| fixed | 2.5 | 0.9361 | 8,495,748 | 3,448,465 |
| fixed | 2.75 | 0.9517 | 6,884,214 | 4,492,834 |
| fixed | 3.0 | 0.9626 | 5,857,243 | 5,579,518 |
| fixed | 3.25 | 0.9708 | 5,158,208 | 6,691,932 |
| fixed | 3.5 | 0.9769 | 4,713,589 | 7,823,785 |
| fixed | 3.75 | 0.9814 | 4,458,598 | 8,968,732 |
| fixed | 4.0 | 0.9848 | 4,341,934 | 10,124,229 |
| fixed | 4.25 | 0.9872 | 4,348,160 | 11,290,057 |
| fixed | 4.5 | 0.9892 | 4,399,955 | 12,459,686 |
| fixed | 4.75 | 0.9910 | 4,486,762 | 13,630,313 |
| fixed | 5.0 | 0.9922 | 4,639,006 | 14,807,409 |
| fixed | 5.25 | 0.9931 | 4,824,794 | 15,986,250 |
| fixed | 5.5 | 0.9939 | 5,023,547 | 17,168,444 |
| fixed | 5.75 | 0.9945 | 5,239,687 | 18,351,283 |
| fixed | 6.0 | 0.9951 | 5,470,443 | 19,537,601 |
| spreadsheet | 0.0 | 0.8558 | 17,680,882 | 1,853,510 |
| spreadsheet | 0.25 | 0.8849 | 14,300,681 | 2,238,174 |
| spreadsheet | 0.5 | 0.9076 | 11,696,519 | 2,681,132 |
| spreadsheet | 0.75 | 0.9257 | 9,665,677 | 3,168,276 |
| spreadsheet | 1.0 | 0.9402 | 8,065,396 | 3,686,847 |
| spreadsheet | 1.25 | 0.9516 | 6,831,468 | 4,235,216 |
| spreadsheet | 1.5 | 0.9607 | 5,887,558 | 4,804,882 |
| spreadsheet | 1.75 | 0.9680 | 5,171,473 | 5,393,061 |
| spreadsheet | 2.0 | 0.9739 | 4,619,630 | 5,994,176 |
| spreadsheet | 2.25 | 0.9786 | 4,204,986 | 6,607,129 |
| spreadsheet | 2.5 | 0.9824 | 3,907,249 | 7,229,723 |
| spreadsheet | 2.75 | 0.9854 | 3,709,719 | 7,860,628 |
| spreadsheet | 3.0 | 0.9877 | 3,592,935 | 8,498,324 |
| system | 0.5 | 0.8462 | 18,648,510 | 1,164,025 |
| system | 0.6 | 0.8802 | 14,685,565 | 1,553,080 |
| system | 0.7 | 0.9069 | 11,621,301 | 2,007,080 |
| system | 0.8 | 0.9352 | 8,423,516 | 2,767,343 |
| system | 0.85 | 0.9510 | 6,705,970 | 3,427,791 |
| system | 0.9 | 0.9622 | 5,546,636 | 4,129,688 |
| system | 0.925 | 0.9739 | 4,418,513 | 5,211,644 |
| system | 0.95 | 0.9794 | 3,937,487 | 5,915,554 |
| system | 0.975 | 0.9859 | 3,624,857 | 7,775,345 |
| system | 0.99 | 0.9908 | 3,517,059 | 9,653,687 |

year 1, 2024-11-04 to 2025-10-27 (confirmatory):

| method | setting | fill rate | total cost USD | avg stock USD |
|---|---:|---:|---:|---:|
| fixed | 2.0 | 0.8663 | 16,493,345 | 1,888,966 |
| fixed | 2.25 | 0.9057 | 11,982,145 | 2,740,896 |
| fixed | 2.5 | 0.9303 | 9,287,137 | 3,729,073 |
| fixed | 2.75 | 0.9465 | 7,612,368 | 4,791,461 |
| fixed | 3.0 | 0.9580 | 6,511,098 | 5,898,200 |
| fixed | 3.25 | 0.9665 | 5,765,980 | 7,030,084 |
| fixed | 3.5 | 0.9731 | 5,269,785 | 8,182,204 |
| fixed | 3.75 | 0.9780 | 4,973,934 | 9,348,507 |
| fixed | 4.0 | 0.9817 | 4,828,731 | 10,526,041 |
| fixed | 4.25 | 0.9846 | 4,776,559 | 11,710,587 |
| fixed | 4.5 | 0.9867 | 4,816,545 | 12,904,279 |
| fixed | 4.75 | 0.9885 | 4,906,119 | 14,098,350 |
| fixed | 5.0 | 0.9899 | 5,029,047 | 15,296,011 |
| fixed | 5.25 | 0.9912 | 5,175,749 | 16,496,531 |
| fixed | 5.5 | 0.9922 | 5,360,987 | 17,699,044 |
| fixed | 5.75 | 0.9930 | 5,560,895 | 18,902,725 |
| fixed | 6.0 | 0.9937 | 5,778,381 | 20,107,265 |
| spreadsheet | 0.0 | 0.8544 | 17,964,013 | 2,082,842 |
| spreadsheet | 0.25 | 0.8845 | 14,476,881 | 2,536,669 |
| spreadsheet | 0.5 | 0.9081 | 11,775,136 | 3,050,623 |
| spreadsheet | 0.75 | 0.9268 | 9,677,604 | 3,610,813 |
| spreadsheet | 1.0 | 0.9414 | 8,068,759 | 4,209,501 |
| spreadsheet | 1.25 | 0.9529 | 6,849,892 | 4,840,102 |
| spreadsheet | 1.5 | 0.9618 | 5,954,976 | 5,494,844 |
| spreadsheet | 1.75 | 0.9686 | 5,303,565 | 6,170,226 |
| spreadsheet | 2.0 | 0.9741 | 4,821,726 | 6,858,148 |
| spreadsheet | 2.25 | 0.9784 | 4,471,989 | 7,557,383 |
| spreadsheet | 2.5 | 0.9817 | 4,257,408 | 8,270,468 |
| spreadsheet | 2.75 | 0.9843 | 4,131,115 | 8,989,866 |
| spreadsheet | 3.0 | 0.9863 | 4,067,628 | 9,714,767 |
| system | 0.5 | 0.8390 | 19,657,975 | 1,460,597 |
| system | 0.6 | 0.8731 | 15,675,550 | 1,879,786 |
| system | 0.7 | 0.9003 | 12,540,435 | 2,372,894 |
| system | 0.8 | 0.9284 | 9,362,980 | 3,143,077 |
| system | 0.85 | 0.9462 | 7,411,446 | 3,872,641 |
| system | 0.9 | 0.9579 | 6,186,484 | 4,586,216 |
| system | 0.925 | 0.9704 | 4,992,788 | 5,772,127 |
| system | 0.95 | 0.9761 | 4,535,206 | 6,709,531 |
| system | 0.975 | 0.9846 | 3,989,235 | 8,586,373 |
| system | 0.99 | 0.9906 | 3,815,575 | 10,767,098 |
| oracle | 0.0 | 1.0000 | 47,964 | 191,856 |

year 2, 2025-11-03 to 2026-10-19 (seen in a descriptive report on 16 November 2026):

| method | setting | fill rate | total cost USD | avg stock USD |
|---|---:|---:|---:|---:|
| fixed | 2.0 | 0.8551 | 17,047,856 | 1,701,165 |
| fixed | 2.25 | 0.8947 | 12,699,669 | 2,500,663 |
| fixed | 2.5 | 0.9200 | 10,017,010 | 3,426,570 |
| fixed | 2.75 | 0.9374 | 8,271,254 | 4,423,171 |
| fixed | 3.0 | 0.9499 | 7,084,484 | 5,462,594 |
| fixed | 3.25 | 0.9595 | 6,243,872 | 6,528,801 |
| fixed | 3.5 | 0.9667 | 5,694,274 | 7,618,422 |
| fixed | 3.75 | 0.9723 | 5,318,087 | 8,720,330 |
| fixed | 4.0 | 0.9769 | 5,062,566 | 9,831,300 |
| fixed | 4.25 | 0.9803 | 4,945,780 | 10,953,853 |
| fixed | 4.5 | 0.9831 | 4,900,359 | 12,079,678 |
| fixed | 4.75 | 0.9854 | 4,917,464 | 13,212,451 |
| fixed | 5.0 | 0.9873 | 4,975,863 | 14,346,738 |
| fixed | 5.25 | 0.9889 | 5,074,647 | 15,483,863 |
| fixed | 5.5 | 0.9901 | 5,207,908 | 16,624,549 |
| fixed | 5.75 | 0.9912 | 5,363,975 | 17,767,161 |
| fixed | 6.0 | 0.9922 | 5,536,119 | 18,908,975 |
| spreadsheet | 0.0 | 0.8401 | 18,856,795 | 2,063,780 |
| spreadsheet | 0.25 | 0.8705 | 15,465,408 | 2,493,706 |
| spreadsheet | 0.5 | 0.8948 | 12,801,430 | 2,980,194 |
| spreadsheet | 0.75 | 0.9144 | 10,678,250 | 3,509,074 |
| spreadsheet | 1.0 | 0.9303 | 8,992,051 | 4,073,820 |
| spreadsheet | 1.25 | 0.9431 | 7,674,872 | 4,667,983 |
| spreadsheet | 1.5 | 0.9528 | 6,718,373 | 5,288,916 |
| spreadsheet | 1.75 | 0.9604 | 5,997,899 | 5,929,645 |
| spreadsheet | 2.0 | 0.9668 | 5,425,711 | 6,583,000 |
| spreadsheet | 2.25 | 0.9718 | 5,007,494 | 7,248,172 |
| spreadsheet | 2.5 | 0.9758 | 4,719,878 | 7,925,436 |
| spreadsheet | 2.75 | 0.9789 | 4,526,279 | 8,608,662 |
| spreadsheet | 3.0 | 0.9815 | 4,397,494 | 9,299,324 |
| system | 0.5 | 0.8277 | 20,099,440 | 1,359,338 |
| system | 0.6 | 0.8625 | 16,212,339 | 1,774,261 |
| system | 0.7 | 0.8911 | 13,055,769 | 2,272,501 |
| system | 0.8 | 0.9194 | 9,984,875 | 3,018,784 |
| system | 0.85 | 0.9359 | 8,249,394 | 3,668,279 |
| system | 0.9 | 0.9491 | 6,907,191 | 4,370,847 |
| system | 0.925 | 0.9646 | 5,422,491 | 5,539,072 |
| system | 0.95 | 0.9727 | 4,714,310 | 6,437,832 |
| system | 0.975 | 0.9811 | 4,135,298 | 8,009,920 |
| system | 0.99 | 0.9876 | 3,869,924 | 9,991,102 |
| oracle | 0.0 | 1.0000 | 45,000 | 183,531 |

## 6. Forecast accuracy (targets in the year; WAPE and bias relative to the actual total)

year 1, 2024-11-04 to 2025-10-27 (confirmatory):

| method | weeks ahead | points | WAPE | MASE | bias | 80 % coverage (n) | above / below the range |
|---|---:|---:|---:|---:|---:|---|---|
| system | 1 | 99,424 | 0.2614 | 1.3097 | +0.0346 | 0.7991 (99,424) | 0.1038 / 0.0971 |
| spreadsheet | 1 | 99,424 | 0.3099 | 1.5902 | +0.0085 | 0.7124 (99,424) | 0.1374 / 0.1502 |
| system | 2 | 99,424 | 0.2726 | 1.3722 | +0.0469 | 0.8027 (72,656) | 0.1023 / 0.0951 |
| spreadsheet | 2 | 99,424 | 0.3104 | 1.5940 | +0.0098 | 0.7126 (99,424) | 0.1360 / 0.1514 |

year 2, 2025-11-03 to 2026-10-19 (seen in a descriptive report on 16 November 2026):

| method | weeks ahead | points | WAPE | MASE | bias | 80 % coverage (n) | above / below the range |
|---|---:|---:|---:|---:|---:|---|---|
| system | 1 | 99,756 | 0.2666 | 1.3371 | +0.0275 | 0.8017 (99,756) | 0.1105 / 0.0878 |
| spreadsheet | 1 | 99,756 | 0.3231 | 1.6202 | +0.0008 | 0.7132 (99,756) | 0.1389 / 0.1479 |
| system | 2 | 99,756 | 0.2763 | 1.3983 | +0.0357 | 0.7986 (78,240) | 0.1098 / 0.0916 |
| spreadsheet | 2 | 99,756 | 0.3243 | 1.6288 | +0.0005 | 0.7127 (99,756) | 0.1392 / 0.1481 |

## 7. Weekly cycle log (reason 8; D2.3 checks)

| year | cycles | missing-week alerts | cycles with a level-shift flag (median categories flagged of those checked) | cycles with coverage outside 0.65-0.92 | cycles with models re-estimated | median items re-forecast | proposals per cycle (mean) | proposal value per cycle USD (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tuning | 52 | 0 | 52 (11 of 44) | 0 | 6 | 1,714 | 1,488.2 | 4,364,121 |
| year1 | 52 | 0 | 52 (12 of 44) | 0 | 7 | 1,912 | 1,595.1 | 4,348,524 |
| year2 | 51 | 0 | 51 (12 of 43) | 0 | 6 | 1,956 | 1,596.7 | 4,125,516 |

Per-cycle rows: `cycle_log.csv` in each year's run folder.

## 8. Sensitivity (exploratory; settings as chosen at lead time 1 and holding rate 0.25)

| year | method | setting | lead time | holding rate | total cost USD | avg stock USD | fill rate |
|---|---|---:|---:|---:|---:|---:|---:|
| year1 | fixed | 2.75 | 1 | 0.15 | 7,133,222 | 4,791,461 | 0.9465 |
| year1 | oracle | 0.0 | 1 | 0.15 | 28,778 | 191,856 | 1.0000 |
| year1 | spreadsheet | 1.25 | 1 | 0.15 | 6,365,882 | 4,840,102 | 0.9529 |
| year1 | system | 0.85 | 1 | 0.15 | 7,024,182 | 3,872,641 | 0.9462 |
| year1 | fixed | 2.75 | 1 | 0.25 | 7,612,368 | 4,791,461 | 0.9465 |
| year1 | oracle | 0.0 | 1 | 0.25 | 47,964 | 191,856 | 1.0000 |
| year1 | spreadsheet | 1.25 | 1 | 0.25 | 6,849,892 | 4,840,102 | 0.9529 |
| year1 | system | 0.85 | 1 | 0.25 | 7,411,446 | 3,872,641 | 0.9462 |
| year1 | fixed | 2.75 | 1 | 0.35 | 8,091,514 | 4,791,461 | 0.9465 |
| year1 | oracle | 0.0 | 1 | 0.35 | 67,149 | 191,856 | 1.0000 |
| year1 | spreadsheet | 1.25 | 1 | 0.35 | 7,333,903 | 4,840,102 | 0.9529 |
| year1 | system | 0.85 | 1 | 0.35 | 7,798,710 | 3,872,641 | 0.9462 |
| year1 | fixed | 2.75 | 2 | 0.25 | 19,896,481 | 2,073,276 | 0.8383 |
| year1 | oracle | 0.0 | 2 | 0.25 | 100,382 | 401,528 | 1.0000 |
| year1 | spreadsheet | 1.25 | 2 | 0.25 | 7,086,822 | 6,428,272 | 0.9543 |
| year1 | system | 0.85 | 2 | 0.25 | 7,176,060 | 5,295,703 | 0.9512 |
| year2 | fixed | 2.75 | 1 | 0.15 | 7,837,443 | 4,423,171 | 0.9374 |
| year2 | oracle | 0.0 | 1 | 0.15 | 27,000 | 183,531 | 1.0000 |
| year2 | spreadsheet | 1.25 | 1 | 0.15 | 7,217,051 | 4,667,983 | 0.9431 |
| year2 | system | 0.85 | 1 | 0.15 | 7,889,621 | 3,668,279 | 0.9359 |
| year2 | fixed | 2.75 | 1 | 0.25 | 8,271,254 | 4,423,171 | 0.9374 |
| year2 | oracle | 0.0 | 1 | 0.25 | 45,000 | 183,531 | 1.0000 |
| year2 | spreadsheet | 1.25 | 1 | 0.25 | 7,674,872 | 4,667,983 | 0.9431 |
| year2 | system | 0.85 | 1 | 0.25 | 8,249,394 | 3,668,279 | 0.9359 |
| year2 | fixed | 2.75 | 1 | 0.35 | 8,705,065 | 4,423,171 | 0.9374 |
| year2 | oracle | 0.0 | 1 | 0.35 | 63,001 | 183,531 | 1.0000 |
| year2 | spreadsheet | 1.25 | 1 | 0.35 | 8,132,694 | 4,667,983 | 0.9431 |
| year2 | system | 0.85 | 1 | 0.35 | 8,609,167 | 3,668,279 | 0.9359 |
| year2 | fixed | 2.75 | 2 | 0.25 | 20,424,297 | 1,851,882 | 0.8260 |
| year2 | oracle | 0.0 | 2 | 0.25 | 93,648 | 381,936 | 1.0000 |
| year2 | spreadsheet | 1.25 | 2 | 0.25 | 8,295,073 | 6,291,317 | 0.9412 |
| year2 | system | 0.85 | 2 | 0.25 | 8,055,755 | 5,198,253 | 0.9409 |

## 9. Time and memory

System forecasts for every simulated week: 2,238 items (union of the three years' eligible items), 26 scale-path evaluations of 8 weeks each, 206 weekly origins; scale-path time 3,360.2 s in total, 129.2 s per evaluation (6 workers); largest parent peak 979.4 MB, largest worker peak sum 1,198.1 MB (ru_maxrss). Whole forecast run 3,389.75 s wall.

| run folder | wall s | peak RSS MB (parent) | verify |
|---|---:|---:|---|
| `iowa_ops_forecasts-c230a810976b` | 3,389.75 | 1,308.4 | ok |
| `iowa_ops_tuning-6c62b7f214c1` | 3.53 | 1,036.7 | ok |
| `iowa_ops_year1-7a649569aca2` | 4.19 | 1,221.0 | ok |
| `iowa_ops_year2-882a69fe11a7` | 4.36 | 1,470.5 | ok |
| `iowa_ops_sensitivity-4c6366f2ddd1` | 1.66 | 1,578.9 | ok |
| `iowa_ops_live_select-e6c24dcd1651` | 1.63 | 1,207.3 | ok |

## 10. Run record

- tuning: system decisions without a forecast 0 (no order placed for those); error pool per item 50 to 52 two-week errors.
- year1: system decisions without a forecast 0 (no order placed for those); error pool per item 52 to 52 two-week errors.
- year2: system decisions without a forecast 1,956 (no order placed for those); error pool per item 52 to 52 two-week errors.
- Year 2's 1,956 decisions without a forecast are its last week's (origin 2026-10-19, the last data week: the scale path's tail needs the next week published). An order placed at the end of the last week arrives after the year, so no cost or fill number depends on it.
- Settings recorded in `forecast_worker/experiments/configs/iowa_ops_chosen.json` before year 1 ran; config `configs/iowa_ops.json`. Commits: code and runs at 46dcefd, 891c809, a760ba2.
- No bug was found or fixed after the tuning year; no setting was changed after year 1 or year 2 were run.

## 11. Live ordering test: settings fixed (addition D3; a selection, not a result)

Rule fixed in D3 before any newer Iowa data: per method the setting with the lowest total cost in year 2 (base costs, lead time 1) on the extended grids (k 2.0-8.0, z 0.0-5.0, τ adds 0.995 and 0.999). Year 2 has been seen; these numbers only document the choice. The live weeks from 2026-10-26 are the test.

| method | setting | year 2 total cost USD | year 2 avg stock USD | year 2 fill rate | at grid edge |
|---|---:|---:|---:|---:|---|
| system | 0.99 | 3,869,924 | 9,991,102 | 0.9876 | tied with 0.995, 0.999 (see Edge) |
| spreadsheet | 3.5 | 4,287,345 | 10,692,253 | 0.9855 | no |
| fixed | 4.5 | 4,900,359 | 12,079,678 | 0.9831 | no |

Edge: system: tau 0.99, 0.995 and 0.999 give the same order level and the same year-2 cost (with a pool of 52 errors, the inverted-cdf quantile at any tau > 51/52 = 0.9808 is the largest error), so the minimum sits on the highest level the pool can express; the grid's top value 0.999 is among the tied settings, i.e. the minimum is effectively at the edge. Not extended further (D3 instruction). fixed 4.5 and spreadsheet 3.5 are interior.

Run folder `iowa_ops_live_select-e6c24dcd1651`; recorded in `forecast_worker/experiments/configs/iowa_ops_live_chosen.json`.

## 12. Exploratory, post hoc (addition D3; read from the pre-specified curves, chosen after seeing year 1 and year 2)

(a) Average stock in USD at a fill rate of 0.95, linear interpolation between the two neighbouring settings of each curve:

| year | system | spreadsheet | fixed rule | system vs spreadsheet | system vs fixed rule |
|---|---:|---:|---:|---:|---:|
| tuning | 3,385,630 | 4,156,605 | 4,376,720 | -18.5 % | -22.6 % |
| year1 | 4,102,712 | 4,679,328 | 5,131,756 | -12.3 % | -20.1 % |
| year2 | 4,435,688 | 5,112,161 | 5,470,246 | -13.2 % | -18.9 % |

(b) Each method at the setting with the lowest total cost in the tuning year, applied unchanged:

| method | tuning-year lowest-cost setting | at grid edge | tuning total USD | year 1 total USD | year 1 fill rate | year 2 total USD | year 2 fill rate |
|---|---:|---|---:|---:|---:|---:|---:|
| system | 0.99 | yes (top) | 3,517,059 | 3,815,575 | 0.9906 | 3,869,924 | 0.9876 |
| spreadsheet | 3.0 | yes (top) | 3,592,935 | 4,067,628 | 0.9863 | 4,397,494 | 0.9815 |
| fixed | 4.0 | no | 4,341,934 | 4,828,731 | 0.9817 | 5,062,566 | 0.9769 |

## 13. Limits (section 5)

- Costs are stated inputs (D2.1), not the warehouse's books; lead time (1 week) and weekly review are assumptions.
- Store orders stand for demand: demand that was never ordered is not seen, and lost sales are simulated, not observed.
- Year 2 was seen in a descriptive report on 16 November 2026. One company, one dataset.
- The system's order level uses its own past two-week errors (D2.2); the product's issued ranges are reported for coverage only.


## Post hoc sensitivity D7 (inactive-item rule)

Addition D7 of PROTOCOL_IOWA_OPS.md (commit `2d38611`). Post hoc and exploratory: all three years had been seen and the
rule was written after the results. Nothing here changes sections 1 to 13; the confirmatory answer is section 1.

What was run. The recorded system forecasts (`iowa_ops_forecasts-c230a810976b`) were read, not recomputed. For the
system only, every forecast (horizons 1 to 3) at an origin where the item had no week with demand above zero in the
26 weeks up to and including the origin was set to 0; forecasts that were missing stayed missing. The error pool was
built from the changed forecasts. The spreadsheet method and the fixed rule were not touched and keep their recorded
settings. The system's τ was chosen again on the tuning year by the section 4 rule and by lowest cost (section 4
grid), and the three periods were run at those settings. One run, one rule, no other value tried.

Choices made on points D7 leaves open (written into `configs/iowa_ops_posthoc_inactive.json` before the run):

- The order level of an inactive item follows the recorded code path unchanged: point forecast 0 plus the τ-quantile
  of the item's past two-week errors, floored at 0. The product's extra step "no order at an inactive decision" was not
  applied. How many inactive decisions still had an order level above 0 is in the counts table.
- Changed forecasts have no 80 % range (as in `forecast_worker.guards`), so their points leave the coverage count.
- Baselines at the lowest tuning-year cost: spreadsheet 3.0 and fixed rule 4.0 (section 12b).

Check that the rule is the only change: the same run computed every period again with the rule off. The rule-off
curves equal the recorded `curve.csv` of the tuning year, year 1 and year 2 byte for byte, and the rule-off
comparisons and accuracy tables of year 1 and year 2 equal the recorded ones (`rule_off_checks.json`). The D6.1
counts (1,283, 6,873 and 10,115 forecasts above 0) are reproduced exactly in the D6.1 frame below.

Tuning-year choice of τ, post hoc, exploratory; not a test of a pre-specified claim:

| selection | τ recorded | τ with the rule |
|---|---:|---:|
| fill | 0.85 | 0.85 |
| lowest_cost | 0.99 | 0.99 |

Forecasts set to zero by the rule, post hoc, exploratory; not a test of a pre-specified claim:

| period | simulated items: forecasts set to 0 (h 1-3, the period's decisions) | of them above 0 | items | bottles removed | inactive item-decisions | of them with an order level above 0 (fill τ / lowest-cost τ) | D6.1 frame (all 2,238 items, h 1-2): forecasts above 0 set to 0 | items | bottles removed |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| tuning | 2,148 | 1,913 | 48 | 19,138 | 716 | 243 / 702 | 1,283 | 50 | 13,657 |
| year1 | 5,127 | 2,641 | 65 | 85,430 | 1,709 | 566 / 1,549 | 6,873 | 153 | 101,504 |
| year2 | 2,709 | 2,172 | 66 | 21,177 | 967 | 412 / 858 | 10,115 | 193 | 679,344 |

Stock and cost, settings by the section 4 rule (fill rate at least 0.95 in the tuning year); post hoc, exploratory; not a test of a pre-specified claim:

| period | method | setting | version | avg stock USD | lost bottles | total cost USD | fill rate |
|---|---|---:|---|---:|---:|---:|---:|
| tuning | system | 0.85 | recorded | 3,427,791 | 991,870 | 6,705,970 | 0.9510 |
| tuning | system | 0.85 | with rule | 3,427,791 | 991,870 | 6,705,970 | 0.9510 |
| tuning | spreadsheet | 1.25 | recorded | 4,235,216 | 1,035,079 | 6,831,468 | 0.9516 |
| tuning | fixed | 2.75 | recorded | 4,492,834 | 852,426 | 6,884,214 | 0.9517 |
| year1 | system | 0.85 | recorded | 3,872,641 | 1,109,247 | 7,411,446 | 0.9462 |
| year1 | system | 0.85 | with rule | 3,872,642 | 1,109,247 | 7,411,446 | 0.9462 |
| year1 | spreadsheet | 1.25 | recorded | 4,840,102 | 1,052,849 | 6,849,892 | 0.9529 |
| year1 | fixed | 2.75 | recorded | 4,791,461 | 954,773 | 7,612,368 | 0.9465 |
| year2 | system | 0.85 | recorded | 3,668,279 | 1,238,089 | 8,249,394 | 0.9359 |
| year2 | system | 0.85 | with rule | 3,668,229 | 1,238,089 | 8,249,382 | 0.9359 |
| year2 | spreadsheet | 1.25 | recorded | 4,667,983 | 1,209,235 | 7,674,872 | 0.9431 |
| year2 | fixed | 2.75 | recorded | 4,423,171 | 1,113,571 | 8,271,254 | 0.9374 |

Paired difference, system with the rule minus the baseline, same test as section 5 (DM-HLN lags 1, block bootstrap block 2, Holm over the two per period); post hoc, exploratory; not a test of a pre-specified claim:

| period | comparison | total A USD | total B USD | A - B USD | % of B | 95 % block-bootstrap interval of A - B, USD | DM-HLN p | Holm p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| tuning | system with rule=0.85 vs spreadsheet=1.25 | 6,705,970 | 6,831,468 | -125,498 | -1.84 | -623,364 to 323,857 | 0.633 | 0.807 |
| tuning | system with rule=0.85 vs fixed=2.75 | 6,705,970 | 6,884,214 | -178,244 | -2.59 | -562,307 to 217,200 | 0.403 | 0.807 |
| year1 | system with rule=0.85 vs spreadsheet=1.25 | 7,411,446 | 6,849,892 | 561,554 | 8.20 | 88,249 to 1,069,345 | 0.0366 | 0.0733 |
| year1 | system with rule=0.85 vs fixed=2.75 | 7,411,446 | 7,612,368 | -200,921 | -2.64 | -633,590 to 289,622 | 0.453 | 0.453 |
| year2 | system with rule=0.85 vs spreadsheet=1.25 | 8,249,382 | 7,674,872 | 574,509 | 7.49 | -7,179 to 1,039,919 | 0.0476 | 0.0952 |
| year2 | system with rule=0.85 vs fixed=2.75 | 8,249,382 | 8,271,254 | -21,872 | -0.26 | -612,483 to 515,191 | 0.945 | 0.945 |

Stock and cost, settings with the lowest tuning-year total cost; post hoc, exploratory; not a test of a pre-specified claim:

| period | method | setting | version | avg stock USD | lost bottles | total cost USD | fill rate |
|---|---|---:|---|---:|---:|---:|---:|
| tuning | system | 0.99 | recorded | 9,653,687 | 180,892 | 3,517,059 | 0.9908 |
| tuning | system | 0.99 | with rule | 9,653,687 | 180,892 | 3,517,059 | 0.9908 |
| tuning | spreadsheet | 3.0 | recorded | 8,498,324 | 233,647 | 3,592,935 | 0.9877 |
| tuning | fixed | 4.0 | recorded | 10,124,229 | 250,824 | 4,341,934 | 0.9848 |
| year1 | system | 0.99 | recorded | 10,767,098 | 225,621 | 3,815,575 | 0.9906 |
| year1 | system | 0.99 | with rule | 10,767,179 | 225,621 | 3,815,595 | 0.9906 |
| year1 | spreadsheet | 3.0 | recorded | 9,714,767 | 268,288 | 4,067,628 | 0.9863 |
| year1 | fixed | 4.0 | recorded | 10,526,041 | 314,695 | 4,828,731 | 0.9817 |
| year2 | system | 0.99 | recorded | 9,991,102 | 241,311 | 3,869,924 | 0.9876 |
| year2 | system | 0.99 | with rule | 9,991,277 | 241,311 | 3,869,967 | 0.9876 |
| year2 | spreadsheet | 3.0 | recorded | 9,299,324 | 356,968 | 4,397,494 | 0.9815 |
| year2 | fixed | 4.0 | recorded | 9,831,300 | 379,100 | 5,062,566 | 0.9769 |

Paired difference, system with the rule minus the baseline, same test as section 5 (DM-HLN lags 1, block bootstrap block 2, Holm over the two per period); post hoc, exploratory; not a test of a pre-specified claim:

| period | comparison | total A USD | total B USD | A - B USD | % of B | 95 % block-bootstrap interval of A - B, USD | DM-HLN p | Holm p |
|---|---|---:|---:|---:|---:|---|---:|---:|
| tuning | system with rule=0.99 vs spreadsheet=3.0 | 3,517,059 | 3,592,935 | -75,876 | -2.11 | -307,308 to 177,523 | 0.584 | 0.584 |
| tuning | system with rule=0.99 vs fixed=4.0 | 3,517,059 | 4,341,934 | -824,875 | -19.00 | -1,093,432 to -543,453 | 2.25e-05 | 4.51e-05 |
| year1 | system with rule=0.99 vs spreadsheet=3.0 | 3,815,595 | 4,067,628 | -252,033 | -6.20 | -813,004 to 239,480 | 0.443 | 0.443 |
| year1 | system with rule=0.99 vs fixed=4.0 | 3,815,595 | 4,828,731 | -1,013,136 | -20.98 | -1,708,548 to -334,676 | 0.0248 | 0.0497 |
| year2 | system with rule=0.99 vs spreadsheet=3.0 | 3,869,967 | 4,397,494 | -527,527 | -12.00 | -1,140,466 to -31,323 | 0.173 | 0.173 |
| year2 | system with rule=0.99 vs fixed=4.0 | 3,869,967 | 5,062,566 | -1,192,599 | -23.56 | -1,821,222 to -513,575 | 0.00456 | 0.00911 |

Forecast accuracy with the rule (system rows changed, spreadsheet rows as recorded; changed forecasts have no range, so coverage n is smaller); post hoc, exploratory; not a test of a pre-specified claim:

| period | method | weeks ahead | points | WAPE | MASE | bias | 80 % coverage (n) | above / below the range |
|---|---|---:|---:|---:|---:|---:|---|---|
| tuning | system | 1 | 89,128 | 0.2347 | 1.2603 | +0.0218 | 0.8059 (88,461) | 0.0983 / 0.0957 |
| tuning | spreadsheet | 1 | 89,128 | 0.2860 | 1.5577 | -0.0003 | 0.7007 (89,128) | 0.1468 / 0.1526 |
| tuning | system | 2 | 89,128 | 0.2410 | 1.3095 | +0.0278 | 0.8056 (68,061) | 0.0959 / 0.0985 |
| tuning | spreadsheet | 2 | 89,128 | 0.2850 | 1.5626 | +0.0001 | 0.7010 (89,128) | 0.1469 / 0.1522 |
| year1 | system | 1 | 99,424 | 0.2610 | 1.3078 | +0.0342 | 0.7959 (97,806) | 0.1055 / 0.0987 |
| year1 | spreadsheet | 1 | 99,424 | 0.3099 | 1.5902 | +0.0085 | 0.7124 (99,424) | 0.1374 / 0.1502 |
| year1 | system | 2 | 99,424 | 0.2709 | 1.3647 | +0.0452 | 0.8003 (71,560) | 0.1038 / 0.0959 |
| year1 | spreadsheet | 2 | 99,424 | 0.3104 | 1.5940 | +0.0098 | 0.7126 (99,424) | 0.1360 / 0.1514 |
| year2 | system | 1 | 99,756 | 0.2665 | 1.3341 | +0.0273 | 0.7999 (98,853) | 0.1115 / 0.0885 |
| year2 | spreadsheet | 1 | 99,756 | 0.3231 | 1.6202 | +0.0008 | 0.7132 (99,756) | 0.1389 / 0.1479 |
| year2 | system | 2 | 99,756 | 0.2759 | 1.3906 | +0.0353 | 0.7972 (77,531) | 0.1107 / 0.0921 |
| year2 | spreadsheet | 2 | 99,756 | 0.3243 | 1.6288 | +0.0005 | 0.7127 (99,756) | 0.1392 / 0.1481 |

What it shows. With the rule, the tuning year chooses the same τ as recorded by both rules (0.85 and 0.99). The
system's totals move by less than 44 USD in any period and setting (year 1 at τ 0.85: 7,411,446 recorded, 7,411,446 with
the rule; year 2: 8,249,394 and 8,249,382), lost bottles and fill rates are unchanged at the four decimals shown, and
in year 1 and year 2 every paired difference and p-value at the fill-rule settings is the same as recorded (section 1
and section 4) to three significant figures.
Most of the forecasts counted in D6.1 belong to items that are not simulated in that year (they are not eligible); of
the simulated items the rule changed the forecasts of 48, 65 and 66 items. In year 1 and year 2 the system's WAPE moves by
less than 0.002. On this evidence the fault counted in D6.1 did not drive the system's recorded cost result.

At the lowest-cost settings the system with the rule is below the fixed rule in all three periods (Holm p 0.0497 in
year 1, 0.0091 in year 2) and below the spreadsheet method without a distinguishable difference. These settings were
chosen after the results were seen (D3), and the same comparison for the recorded system without the rule was not part
of this run.

What it cannot show. It is not a test of a pre-specified claim and cannot support one. It measures one rule with one
value (26 weeks) on forecasts already recorded; it does not show what a system refitted with the rule, or the product's
"no order for an inactive item", would have cost. The run does not separate why the totals barely move.

Run folder `iowa_ops_posthoc_inactive-e795554834fd` (`python -m forecast_worker.experiments.iowa_ops posthoc_inactive`,
code at commit `a71b20b`; wall 7.15 s, peak RSS 2,433.4 MB; `verify`: manifest, outputs and inputs match). Tables
printed by `python -m forecast_worker.experiments.iowa_ops posthoc_tables <run folder>`.


## Live test, 2026-12-10: the five weeks 2026-10-26 to 2026-11-23 (section 6, addition D3, D11 second seal)

The only weeks of this case that nobody had seen when the forecasts and settings were fixed. Run on 10 December 2026.
Every number below is from a run folder that `verify` accepts.

### L1. Data

- Source: Iowa Data Hub, dataset 1263 "Iowa Liquor Sales, 2026", the same dataset id and download address as the
  file of 14 November 2026 (`https://data.iowa.gov/api/dataset-download?path=datasets%2F1263%2Frows.csv`; the old
  address of the combined view, id `m3tr-qhgy`, returns 404). No login. The page states: update frequency monthly,
  coverage to 2026-11-30, data last updated 2026-12-06 01:24, 2,243,625 rows.
- Fetched 2026-12-10 17:27:11 to 17:27:52 UTC. Zip sha256 `6e7ff565b40d61650c6aeacf3096b5b7cc568bbec3d9abe8a365e21d25302eb5`,
  2,243,625 rows (equal to the page), dates 2026-01-01 to 2026-11-30, the same 23 columns as before. Folder
  `$THESIS_DATA_DIR/iowa_live_20261210/` (`MANIFEST.md`); no earlier data folder was changed.
- Weekly table rebuilt by `tools/iowa_ingest.py` `build()` from the 2012-2025 zips (unchanged, checksums match) and
  the new 2026 zip, with the incomplete week set to 2026-11-30 (only its Monday is in the file; 10,251 lines dropped).
  Result: 34,928,026 rows, weeks 2012-01-02 to 2026-11-23, sha256 `4ab8db5e6ac4f6195611cc69a3d493ac837d03e0261dfe98c1d8c19cb38db843`.
- Revisions: none. Every week up to 2026-10-19 has the same bottles, dollars and lines as the table the seals used
  (0 of 773 weeks differ; 0 of 115,454 item-weeks of 2026 differ).
- Complete weeks after the seals' data end: 5 (2026-10-26, 11-02, 11-09, 11-16, 11-23). D3 expected about seven.
  The state publishes monthly, so the weeks of 2026-11-30 and 2026-12-07 were not published on 10 December.

Small check before scoring: all 1,958 sealed items have rows in the new table; 33 of them sold nothing in the five
weeks (their demand is 0 and they are scored as 0); the items of the ordering test (eligible at 2026-10-26 with a pack
size, rebuilt from the new table) are exactly the 1,958 sealed items; demand is in bottles, as in the seals. The sealed
items hold 88.5 % to 91.2 % of all bottles in each live week. Both seal folders pass `verify` and their sealed files
have the recorded sha256 (`2a955950…9336f`, `eeecc9f2…737e6`).

### L2. Sealed forecasts, section 6 scoring (WAPE and coverage of the 80 % range)

Pooled over the five weeks (horizons 1 to 5 from origin 2026-10-19). Run folder `iowa_ops_live_score-76a359812009`.

| level | forecast | points | bottles | WAPE | bias | coverage of the 80 % range | above / below the range |
|---|---|---:|---:|---:|---:|---:|---|
| item | system (seal 1) | 9,790 | 2,733,144 | 0.2748 | −0.0027 | 0.7935 | 0.1108 / 0.0957 |
| item | spreadsheet (seal 1) | 9,790 | 2,733,144 | 0.3188 | −0.0153 | 0.6804 | 0.1576 / 0.1620 |
| item | driver H+P (seal 2) | 9,790 | 2,733,144 | 0.2739 | −0.0028 | 0.7915 | 0.1100 / 0.0985 |
| category | system (seal 1) | 210 | 2,733,144 | 0.0924 | −0.0118 | 0.8381 | 0.0857 / 0.0762 |
| category | spreadsheet (seal 1) | 210 | 2,733,144 | 0.0931 | −0.0029 | 0.7667 | 0.1000 / 0.1333 |
| category | driver (seal 2) | 210 | 2,733,144 | 0.0924 | −0.0118 | 0.8381 | 0.0857 / 0.0762 |

Item level, by horizon (WAPE; coverage):

| horizon (week) | system | spreadsheet | driver H+P |
|---|---|---|---|
| 1 (2026-10-26) | 0.2710; 0.8023 | 0.3193; 0.6813 | 0.2699; 0.8013 |
| 2 (2026-11-02) | 0.2859; 0.7646 | 0.3183; 0.6547 | 0.2837; 0.7656 |
| 3 (2026-11-09) | 0.2526; 0.8095 | 0.3117; 0.6961 | 0.2527; 0.8085 |
| 4 (2026-11-16) | 0.2581; 0.7901 | 0.3123; 0.6639 | 0.2589; 0.7886 |
| 5 (2026-11-23) | 0.3095; 0.8008 | 0.3342; 0.7058 | 0.3077; 0.7937 |

What it shows. On items, the system's WAPE is 4.4 points below the spreadsheet method's, and its 80 % range covered
79.4 % of outcomes against 68.0 %. The driver with own price is within 0.1 point of the system on WAPE and within 0.2
point on coverage. Seal 2's category rows equal seal 1's system rows to the last digit: the category totals of seal 2
are the history forecast H (no own price for a category), the same forecast as seal 1. Section 6 fixes no interval
and no test for this scoring, so none is given. For comparison only, year 2 (seen) had item WAPE 0.2665 (system) and
0.3231 (spreadsheet) at horizon 1.

### L3. Live ordering test (addition D3, with the D11 driver as a fourth method)

Settings fixed on year 2 before any newer data: system τ 0.99, spreadsheet z 3.5, fixed rule k 4.5
(`iowa_ops_live_chosen.json`), driver H+P τ 0.99 (`iowa_factors_live_chosen.json`); D2 costs, lead time 1, weekly
review, 1,958 items, 5 weeks. The system and driver forecasts at the origins 2026-10-19 to 2026-11-16 are made by the
scale path from the data up to each origin (as in years 1 and 2); the sealed files are not used here.
Run folder `iowa_ops_live_test-dcf0b918c37a`.

| method | setting | average stock USD | holding USD | lost margin USD | total cost USD | fill rate | bottles lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| system | τ 0.99 | 10,866,962 | 261,225 | 114,697 | 375,922 | 0.9906 | 22,224 |
| spreadsheet | z 3.5 | 11,623,819 | 279,419 | 112,108 | 391,526 | 0.9908 | 17,121 |
| fixed rule | k 4.5 | 12,381,569 | 297,634 | 258,168 | 555,801 | 0.9788 | 36,366 |
| driver H+P | τ 0.99 | 10,887,139 | 261,710 | 111,159 | 372,870 | 0.9909 | 21,931 |
| perfect foresight (reference) | | 1,149,202 | 27,625 | 0 | 27,625 | 1.0000 | 0 |

The D3 claim (system below each other method; paired by item, DM-HLN over weeks with 1 lag, block bootstrap,
Holm over the two):

| comparison | difference USD | difference % | 95 % interval USD (%) | DM-HLN p | Holm p | verdict |
|---|---:|---:|---|---:|---:|---|
| system − spreadsheet | −15,604 | −4.0 | −115,055 to 59,251 (−29.4 to +15.1) | 0.447 | 0.447 | not distinguishable |
| system − fixed rule | −179,879 | −32.4 | −334,015 to −9,292 (−60.1 to −1.7) | 0.0234 | 0.0469 | system lower |

The driver as fourth method (D9 code path, Holm over its three comparisons):

| comparison | difference USD | difference % | 95 % interval USD (%) | DM-HLN p | Holm p | verdict |
|---|---:|---:|---|---:|---:|---|
| driver − system | −3,053 | −0.8 | −6,155 to −1,151 (−1.6 to −0.3) | 0.105 | 0.209 | not distinguishable |
| driver − spreadsheet | −18,657 | −4.8 | −119,748 to 56,639 (−30.6 to +14.5) | 0.453 | 0.453 | not distinguishable |
| driver − fixed rule | −182,932 | −32.9 | −338,709 to −12,198 (−60.9 to −2.2) | 0.0231 | 0.0693 | not distinguishable |

What it shows. The D3 claim holds against the fixed rule (32.4 % lower, Holm p 0.047) and is not shown against the
spreadsheet method: the system was 4.0 % lower, below the expected 5 to 12 %, with an interval from 29.4 % lower to
15.1 % higher. The spreadsheet method lost fewer bottles (17,121 against 22,224) and held 7.0 % more stock. The driver
was 0.8 % below the system; its bootstrap interval is below zero but the DM-HLN test does not reject, so by the rule
it is not distinguishable. Against the fixed rule the driver's Holm p is 0.069 (three comparisons), above 0.05.
Five weeks give little power, as D3 said.

### L4. Deviations, open points, limits

1. **Scoring code for section 6 written after the download.** Section 6 fixed the scoring but no code existed. The
   function `live_score` (and a test with hand-computed values) was written and committed (`2c6cd64`) after the new
   file was fetched and the small check was run, and before any score was computed. Item demand is built as for the
   simulation (sum over stores, a negative weekly total set to 0; 261 item-weeks, 1,859 bottles over all items and
   years); category totals are the sum of the sealed items per category, the seal's own definition (D1).
2. **Second seal scored by the section 6 rule.** D11 asked for the second seal and the fourth ordering method but
   named no accuracy scoring; the most literal reading was taken: the same WAPE and coverage as section 6. Open point.
3. **Run date before 15 December.** The protocol scores every week published by 15 December 2026. The run was on
   10 December. The state updates monthly (2026-11-05 and 2026-12-06 were the last two updates), so no further week is
   expected by 15 December, but this was not observed. Open point: if the state publishes before 15 December, the
   weeks 2026-11-30 and 2026-12-07 belong to the period and are missing here. The code's assumption that a week is
   published the Monday after it ends is not what the state does.
4. **Partial week.** The week of 2026-11-30 (one day in the file) was dropped by the ingest, as the week of
   2026-10-26 was on 14 November. No partial week is scored.
5. **Weekly table built through `build()`.** The ingest's command line has no option for the incomplete week, so
   `build()` was called with `incomplete_week="2026-11-30"`; `raw/` holds symlinks to the unchanged 2012-2025 zips.
6. **Ordering-test manifest.** The `live_test` manifest records the weekly table, item table, D3 settings file and the
   recorded system forecasts, but not the driver's inputs. Recorded here: `--factors` table
   `iowa_live_20261210/derived/live_factor_table_HP.parquet` (sha256 `26694b81f2d630b985dee806fd91e45f6f42d9bf786238cc455352de16f42b75`,
   built by `iowa_factors2 live-table`; equal to seal 2's factor table on all 1,513,534 shared rows), driver history
   from `iowa_factors2_run-349810bac0d4`, setting from `iowa_factors_live_chosen.json` (unchanged in git). The run
   folder also keeps an unhashed `warehouse_live.parquet` that `live_test` writes and does not delete.
7. **Code version.** Both runs at commit `2c6cd64`. The scale path in that commit has D6's guards and scale option,
   but they apply only when asked (`scale_lgbm_scale` defaults to `season`; the guards act in the issue and value
   jobs; the outside-factors step only with `factors`), so the live forecasts use the recorded method.
8. **Limits.** Five weeks, one company. Costs are stated inputs (D2.1). The settings were chosen on year 2, which had
   been seen. The live weeks include Thanksgiving (2026-11-26). D6.1 found no implausible or inactive-item forecast in
   seal 1 (counts 0 and 0); 33 sealed items sold nothing in the five weeks.

Runs: `iowa_ops_live_score-76a359812009` (wall 5.6 s, peak RSS 3,510.9 MB, manifest sha256 `bc1e1a38…ac49f`);
`iowa_ops_live_test-dcf0b918c37a` (wall 265.7 s, peak RSS 3,839.8 MB, manifest sha256 `cbdb5b8d…b55a7`). Commands:
`python -m forecast_worker.experiments.iowa_ops live_score --weekly <table>`;
`python -m forecast_worker.experiments.iowa_factors2 live-table <table> <dest>`;
`python -m forecast_worker.experiments.iowa_ops live_test --weekly <table> --factors <dest> --workers 6`.
