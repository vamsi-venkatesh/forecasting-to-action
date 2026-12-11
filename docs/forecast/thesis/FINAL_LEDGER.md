# Final evaluation ledger (append-only)

Plan: `FINAL_PLAN.md`, committed alone in `bfcbc2d` at 2026-11-13T16:07:23Z, before any final run. The machine ledger
the harness writes is `THESIS_DATA_DIR/FINAL_EVALUATION_OPENINGS.jsonl`; it did not exist before the first row below.
Rows are added after each run and committed immediately; earlier rows are never edited. "Results looked at" says what
had been read when the row was written: `manifest + verify only` means no metric, comparison or forecast file of that
run had been opened.

## Before the first opening

- 2026-11-13 — `31f9f71` rq1 scoring fix, made before any final run (no reserved value had been read): `run_rq1`
  dropped every reserved-block target row unconditionally, so a `--final` run had nothing to score. Details and test:
  FINAL_PLAN.md §2. Development outputs byte-identical after the change (`rq1_text_us` rerun, `cmp`).
- 2026-11-13 — development-period dry runs of the final configs (no `--final`, scratch directories, not kept), all exit
  0: rq1 DE 32.4 s, rq1 US 19.5 s, rq1 text 8.8 s, German calibration 69.4 s, German v8 59.2 s, German v9 124.2 s, M5
  hierarchy 22.0 s, RQ3 inventory 46.0 s, capacity 44.4 s, constrained 37.4 s. Foundation and inner validation dry
  runs were still running when the first final run started; their status is appended below when known.

## Openings

| # | opened (UTC, from the record) | config | config sha256 (harness) | git commit (forecast_worker dirty?) | run dir (`THESIS_DATA_DIR/runs/`) | verify | wall s | results looked at |
|---:|---|---|---|---|---|---|---:|---|
| 1 | 2026-11-13T16:08:03+00:00 | `final_rq1_indicators_de.json` | `668d43b363a0aa52064f533b18129a2230be2dd5f9cdc37767c18238b284c2a8` | `b596f8c` (clean) | `rq1_indicators_de_final-668d43b363a0` (manifest.sha256 `6812990a8f9bb7b0…`) | passed | 32.55 | manifest + verify only |
| 2 | 2026-11-13T16:08:36+00:00 | `final_rq1_indicators_us.json` | `a2a2b42e215d755de5bd21531ed770ec0fc15d9512131fa9f5529e14f693e2be` | `81d2e83` (clean) | `rq1_indicators_us_final-a2a2b42e215d` (manifest.sha256 `e84487ca40860d30…`) | passed | 19.81 | manifest + verify only |
| 3 | 2026-11-13T16:08:57+00:00 | `final_rq1_text_us.json` | `6ba6a6d7ce7325f855da64bc265607db73c4ed9bae4587cfd1d2d34ef69172ca` | `55d313e` (clean) | `rq1_text_us_final-6ba6a6d7ce73` (manifest.sha256 `6798748b45d30534…`) | passed | 8.8 | manifest + verify only |
| 4 | 2026-11-13T16:09:06+00:00 | `final_rq3_inventory_m5.json` | `70cd6373d7004d6551a3f6869f3b402a66f0cdbb11210125b919c1d36624edf8` | `256e652` (clean) | `rq3_inventory_m5_final-70cd6373d700` (manifest.sha256 `0060e5dcd7003100…`) | passed | 40.61 | manifest + verify only |
| 5 | 2026-11-13T16:09:48+00:00 | `final_rq3_capacity_m5.json` | `6b8b56408e63d8de17380adc761f248ce164c75db77e294c82e4c81146e95825` | `b08e0bf` (clean) | `rq3_capacity_m5_final-6b8b56408e63` (manifest.sha256 `cf58d7c904855041…`) | passed | 36.52 | manifest + verify only |
| 6 | 2026-11-13T16:10:25+00:00 | `final_rq3_constrained_m5.json` | `4d0e4b40d9ca4df5fe8905f1226b9047408df89c335b772c84eefc79b8d71ca7` | `0150da4` (clean) | `rq3_constrained_m5_final-4d0e4b40d9ca` (manifest.sha256 `eacd83e1d53f8169…`) | passed | 34.03 | manifest + verify only |
| 7 | 2026-11-13T16:11:00+00:00 | `final_rq2_calibration_de_manufacturing.json` | `dfaf8177c9c07735ac6b1839ce59dd54f0edd38afead208605d74ac98f15b250` | `9b00875` (clean) | `rq2_calibration_de_manufacturing_final-dfaf8177c9c0` (manifest.sha256 `2ca99d8ac0cfcf16…`) | passed | 51.83 | manifest + verify only |
| 8 | 2026-11-13T16:11:52+00:00 | `final_rq2_hierarchy_m5.json` | `847219da26844191fcef05954721bedc515ada105451feb6d69a8abf03d8cfb5` | `504be42` (clean) | `rq2_hierarchy_m5_final-847219da2684` (manifest.sha256 `d8d3fa13228e4865…`) | passed | 18.39 | manifest + verify only |
| 9 | 2026-11-13T16:12:11+00:00 | `final_rq2_calibration_m4_monthly.json` | `17dc32c5f7fda7f8a82b4c7e8162f87c598a4642ae90dea04e89654572ea4ba1` | `6cfbd3d` (clean) | `rq2_calibration_m4_monthly_final-17dc32c5f7fd` (manifest.sha256 `53012b1dfa0c17aa…`) | passed | 411.68 | manifest + verify only |
| 10 | 2026-11-13T16:19:04+00:00 | `final_rq2_inner_validation.json` | `7ff612ee8eed659a137699f56281d295ed31bcf9130d067619bcb5ca113af26e` | `b9fb59b` (clean) | `rq2_inner_validation_final-7ff612ee8eed` (manifest.sha256 `32cb77dee9c9e87c…`) | passed | 118.5 | manifest + verify only |
| 11 | 2026-11-13T16:21:03+00:00 | `final_rq2_foundation.json` | `984c8046debb54f8ab660ceb00cdb121582ad8acf382765e1fcfcbebfefe2515` | `bf1df2e` (clean) | `rq2_foundation_final-984c8046debb` (manifest.sha256 `b9fc841a0b983ba7…`) | passed | 75.54 | manifest + verify only |
| 12 | 2026-11-13T16:22:20+00:00 | `final_rq2_calibration_v8_de_manufacturing.json` | `55601e343fb1e2d726a732534e69ca878cf705167ecf00add443ef8ff86a705b` | `043d0d7` (clean) | `rq2_calibration_v8_de_manufacturing_final-55601e343fb1` (manifest.sha256 `c20468aa2136d8b0…`) | passed | 53.84 | manifest + verify only |
| 13 | 2026-11-13T16:23:14+00:00 | `final_rq2_calibration_v9_de_manufacturing.json` | `26f86838fd49d6a28f746e9181a9b33b61418a2e0fb8073526096a67a875dbc9` | `9e6b9f1` (clean) | `rq2_calibration_v9_de_manufacturing_final-26f86838fd49` (manifest.sha256 `5f02ef2e2b771777…`) | passed | 121.3 | manifest + verify only |
| 14 | 2026-11-13T16:25:16+00:00 | `final_rq2_calibration_v8_m4_monthly.json` | `e7f908aabbae6780cda4b3409c981a9dac63250b6d061a1f4113da4f42be9c71` | `2691aa0` (clean) | `rq2_calibration_v8_m4_monthly_final-e7f908aabbae` (manifest.sha256 `2f788945941a6d8c…`) | passed | 427.17 | manifest + verify only |
| 15 | 2026-11-13T16:32:24+00:00 | `final_rq2_calibration_v9_m4_monthly.json` | `4a9406bbca59320f5774f75be32083cf660da4ea815f88ccad9e79ae7c175b82` | `97ee40f` (clean) | `rq2_calibration_v9_m4_monthly_final-4a9406bbca59` (manifest.sha256 `60c0b2a76e2d159d…`) | passed | 1166.23 | manifest + verify only |
| 16 | 2026-11-13T16:51:51+00:00 | `final_rq2_calibration_m4_monthly_n1000.json` | `c7b3ebffbab497c73f9a44d1a94e652ab130e5520423237e06314dc887ed9762` | `a100585` (clean) | `rq2_calibration_m4_monthly_n1000_final-c7b3ebffbab4` (manifest.sha256 `c16c06e6b1a7f1cc…`) | passed | 1374.09 | manifest + verify only |

## After the openings (appended 2026-11-13)

- All 16 final configs of FINAL_PLAN.md §1.1 were opened exactly once (rows 1–16); no run crashed, none was re-run,
  no code changed between the plan commit `bfcbc2d` and the last opening (commits in between touch only this ledger).
  `FINAL_EVALUATION_OPENINGS.jsonl` holds 16 records, one per row.
- The two remaining development dry runs finished exit 0: foundation 76.7 s, inner validation 139.1 s.
- `tools/thesis_replicate.sh run-final final_rq1_indicators_de --allow-final` was invoked once after row 1 to test the
  replication script's guard: it **refused** before running anything ("already records an opening"), so no second
  opening occurred (the machine ledger still holds one record for that config).
- Results were first read after the runs that produced them; nothing in the plan, configs or code changed afterwards.

## Disclosure appended 2026-11-13 after review (earlier rows and notes are unchanged)

**D-1: the German reserved months (targets 2025-09 … 2026-08, origin 2025-07) were not unseen.** Full text and the
per-result mapping: `RESULTS_FINAL.md` "Disclosure D-1". What it adds to this ledger:

- The product's own holdout on the same file (sha256 `70f76646…`) is 24 months, horizon 12, gap 1, forecast origins
  2024-07 and 2025-07, targets 2024-09 … 2026-08 (`RANGE_CALIBRATION_2026-11-13.md` §1). Its second origin and targets are
  the single scored origin and targets of every German final run in rows 1, 7, 12 and 13 above. Product-ensemble
  results on that holdout (holdout MASE 0.7631 vs seasonal naive 0.8379, product scale; 80% range coverage 93.9% under
  policy v7, 94.3% under v8; the v9 record 89.0% of 14,088 past targets with targets through 2026-08) were inspected on
  13 Nov before the frozen plan was committed (`bfcbc2d`); the October 2026 product model selection had scored the same
  months (`PROTOCOL.md` §1.3).
- **Rows 1, 7 (pre-registered methods: RQ1 LightGBM/ARX/indicators, AutoETS and P1 conformal variants):** no model was
  fitted, tuned or selected on the reserved months (harness rule; each final config equals its development config except
  `name` and `origins.count`, checked again by flattening the JSON of the German RQ1, calibration, v8 and v9 pairs). The
  results are out of sample in the modelling sense but the researchers had seen related product results on the same
  months: **not blind**.
- **Rows 12 and 13 (policies v8 and v9, German):** the policies were designed after inspecting product results on a
  holdout that contains the reserved months; only their development comparisons were limited to targets up to 2024-08.
  Their German final results are exploratory **and not a clean out-of-sample test**.
- **Not affected by the German product runs:** rows 9, 10, 11, 14, 15, 16 (M4; but the M4 reserved block was read once in
  October 2026, `PROTOCOL.md` §1.2), rows 2, 3 (US) and rows 4, 5, 6, 8 (M5): no document, run manifest or ledger record
  shows a read of the M5 or US reserved periods before their opening (none of the 45 non-final run directories has
  `reserved.opened` true; the machine ledger holds exactly 16 records). Absence of a record is not proof.
- Unchanged by D-1: the 16 once-only openings, the `verify` results, every number, the decision rules and the finding that
  the pre-registered tests could not be computed on any reserved block.
