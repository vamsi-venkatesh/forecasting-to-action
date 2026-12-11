"""Iowa benchmark step I2 (tools/iowa_ingest.py, tools/iowa_profile.py) on a tiny synthetic raw folder: no real data.

Covers: whole-row duplicate dropping, CSV and JSON giving the same weekly table, ISO-week Monday labels across a year
boundary (a week split over two yearly files is one row), ids kept as strings with leading zeros, the incomplete last
week dropped, and eligibility / class statistics that never read a holdout value.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from tools import iowa_ingest as ING  # noqa: E402
from tools import iowa_profile as PRO  # noqa: E402


def _row(day, store, item, bottles, dollars="10.5", liters="1.5", retail="9.99", **kw):
    r = {c: "" for c in ING.COLUMNS}
    r.update(invoice_id="INV-1", ordered_on=day, store_no=store, store_name="STORE", item_no=item, im_desc="X",
             category_code="1012100", vendor_number="115", pack="12", bottle_volume_ml="750", state_bottle_retail=retail,
             sales_bottles=str(bottles), sales_dollars=dollars, sales_liters=liters)
    r.update(kw)
    return r


def _csv_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=ING.COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _json_text(rows):
    out = []
    for r in rows:
        rec = {k: v for k, v in r.items() if v != ""}                        # absent when empty
        for k in ("sales_bottles", "pack", "store_no", "item_no"):
            if k in rec:
                rec[k] = str(rec[k])                                           # numbers as strings
        for k in ("sales_dollars", "sales_liters"):
            if k in rec:
                rec[k] = float(rec[k])                                         # numbers as numbers
        rec["bottle_volume_ml"] = 750
        out.append(json.dumps(rec))
    return "\n".join(out) + "\n"


# rows of "2020": a Thursday, a Friday of the same ISO week, an exact duplicate, a Monday, bad rows
ROWS_2020 = [
    _row("2020-12-31", "0042", "00123", 6),
    _row("2020-12-31", "0042", "00123", 6),                                   # exact duplicate (same part)
    _row("2020-12-30", "7", "9", 12),
    _row("2020-12-28", "0042", "00123", 3, sales_dollars="5", sales_liters="0.75"),
    _row("2020-12-29", "7", "9", -2),                                         # return: kept, counted
    _row("2020-12-29", "7", "10", 0),                                         # zero line: kept, counted
    _row("not-a-date", "7", "9", 5),                                          # dropped
    _row("2020-12-29", "", "9", 5),                                           # missing store, dropped
    _row("2020-12-29", "7", "", 5),                                           # missing item, dropped
    _row("2020-12-29", "7", "9", ""),                                         # missing bottles, dropped
]
ROWS_2021 = [
    _row("2021-01-01", "0042", "00123", 12),                                  # Friday: same ISO week as 2020-12-31
    _row("2021-01-03", "0042", "00123", 1),                                   # Sunday: still that week
    _row("2021-01-04", "0042", "00123", 24),                                  # Monday: next week
]
ROWS_2026 = [
    _row("2026-10-19", "0042", "00123", 5),
    _row("2026-10-27", "0042", "00123", 100),                                 # incomplete week of 2026-10-26: dropped
]


def _write_zip(path: Path, parts: dict[str, str]):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, text in parts.items():
            zf.writestr(name, text)


def _raw_csv(tmp: Path) -> Path:
    d = tmp / "rawcsv"
    d.mkdir()
    # 2020 split over two parts, each with its own header; one duplicate repeated across the two parts
    _write_zip(d / "iowa_liquor_sales_2020_1_rows.zip", {"p1.csv": _csv_text(ROWS_2020[:5] + [ROWS_2020[3]]),
                                                         "p2.csv": _csv_text(ROWS_2020[5:])})
    _write_zip(d / "iowa_liquor_sales_2021_2_rows.zip", {"p1.csv": _csv_text(ROWS_2021)})
    _write_zip(d / "iowa_liquor_sales_2026_3_rows.zip", {"p1.csv": _csv_text(ROWS_2026)})
    return d


def _raw_json(tmp: Path) -> Path:
    d = tmp / "rawjson"
    d.mkdir()
    # the JSON twin carries the same 2020 records (the duplicate line twice) as JSON lines, numbers as strings
    _write_zip(d / "iowa_liquor_sales_2020_1_rows_json.zip", {"p1.json": _json_text(ROWS_2020[:5] + [ROWS_2020[3]]),
                                                              "p2.json": _json_text(ROWS_2020[5:])})
    _write_zip(d / "iowa_liquor_sales_2021_2_rows.zip", {"p1.csv": _csv_text(ROWS_2021)})
    _write_zip(d / "iowa_liquor_sales_2026_3_rows.zip", {"p1.csv": _csv_text(ROWS_2026)})
    return d


def _weekly(out: Path) -> pd.DataFrame:
    return pq.read_table(out / ING.WEEKLY_NAME).to_pandas()


def test_monday_labels_across_year_boundary():
    days = np.array([ING.date_to_days(d) for d in ("2020-12-28", "2020-12-31", "2021-01-01", "2021-01-03", "2021-01-04")])
    got = [ING.days_to_date(int(x)) for x in ING.monday_days(days)]
    assert got == ["2020-12-28"] * 4 + ["2021-01-04"]
    assert ING.week_num(ING.monday_days(days))[0] == ING.week_num(ING.monday_days(days))[3]


def test_csv_ingest_counts_ids_weeks_and_incomplete_week(tmp_path):
    out = tmp_path / "out"
    rep = ING.build(_raw_csv(tmp_path), out, verify_raw_sha=False, log=lambda *_: None)
    y20, y21, y26 = rep["years"]["2020"], rep["years"]["2021"], rep["years"]["2026"]
    assert y20["rows_read"] == 11 and y20["duplicates_dropped"] == 2          # the same-part and the cross-part duplicate
    assert (y20["dropped_unparseable_date"], y20["dropped_missing_store"], y20["dropped_missing_item"],
            y20["dropped_missing_bottles"]) == (1, 1, 1, 1)
    assert y20["rows_kept"] == 5 and y20["negative_bottle_lines_kept"] == 1 and y20["zero_bottle_lines_kept"] == 1
    assert (y20["min_date"], y20["max_date"]) == ("2020-12-28", "2020-12-31")
    t = _weekly(out)
    assert list(t.columns) == ["week", "store_no", "item_no", "bottles", "dollars", "liters", "lines"]
    assert set(t.store_no) == {"0042", "7"} and set(t.item_no) == {"00123", "9", "10"}   # leading zeros survive
    a = t[(t.store_no == "0042") & (t.item_no == "00123")]
    a = a.set_index(a.week.astype(str))
    # ISO week of 2020-12-28 spans the 2020 and 2021 files: 3 + 6 (the duplicate once) + 12 + 1, one row, four lines
    assert a.loc["2020-12-28", "bottles"] == 22 and a.loc["2020-12-28", "lines"] == 4
    assert a.loc["2020-12-28", "dollars"] == pytest.approx(5 + 10.5 + 10.5 + 10.5)
    assert a.loc["2021-01-04", "bottles"] == 24
    assert pd.to_datetime(t.week).dt.weekday.eq(0).all()                       # every label is a Monday
    neg = t[(t.store_no == "7") & (t.item_no == "9")]
    assert list(neg.bottles) == [10.0] and list(neg.lines) == [2]               # 12 + (-2) in one week
    # the incomplete week (2026-10-26) is dropped, the complete one before it stays
    assert "2026-10-26" not in set(t.week.astype(str)) and "2026-10-19" in set(t.week.astype(str))
    assert rep["totals"]["dropped_incomplete_week"]["bottles"] == 100
    # reconciliation: weekly bottles + dropped week = kept bottles; lines likewise
    assert rep["totals"]["weekly_table_plus_dropped_week_equals_kept_sum"] and rep["totals"]["lines_check_equal_kept_rows"]
    assert all(s["weekly_bottles_equal_kept_sum"] for s in rep["years"].values())
    assert (out / "SHA256SUMS").exists() and rep["outputs"][ING.WEEKLY_NAME]["sha256"]


def test_json_and_csv_give_the_same_weekly_table(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ra = ING.build(_raw_csv(tmp_path), a, verify_raw_sha=False, log=lambda *_: None)
    rb = ING.build(_raw_json(tmp_path), b, verify_raw_sha=False, log=lambda *_: None)
    pd.testing.assert_frame_equal(_weekly(a), _weekly(b))
    j = rb["years"]["2020"]
    assert j["format"] == "json_lines" and j["duplicates_dropped"] == 2
    assert j["field_audit"]["absent_by_column"]["county_name"] == 11               # fields absent on every line
    assert j["rows_kept"] == ra["years"]["2020"]["rows_kept"] == 5
    assert ra["totals"]["kept_bottles_sum"] == rb["totals"]["kept_bottles_sum"]


def test_json_duplicate_is_the_parsed_record(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    r = _row("2016-03-07", "1", "2", 4)
    same = _json_text([r, r])
    typed = _json_text([r]) + _json_text([r]).replace('"4"', "4")                    # same values, other JSON type
    _write_zip(d / "iowa_liquor_sales_2016_9_rows_json.zip", {"a.json": same, "b.json": typed})
    rep = ING.build(d, tmp_path / "o", verify_raw_sha=False, incomplete_week=None, log=lambda *_: None)
    y = rep["years"]["2016"]
    assert y["rows_read"] == 4
    assert y["duplicates_dropped"] == 2                                            # "4" repeated; 4 (number) is another record
    assert y["duplicates_if_types_normalised"] == 3


# ------------------------------------------------------------------------------------------------------- profile
def _table(series: dict[tuple[str, str], dict[str, float]]):
    rows = []
    for (s, i), weeks in sorted(series.items()):
        for wk, v in sorted(weeks.items()):
            rows.append((np.datetime64(wk, "D"), s, i, float(v)))
    df = pd.DataFrame(rows, columns=["week", "store_no", "item_no", "bottles"])
    df["dollars"] = df.bottles * 2.0
    df["liters"] = df.bottles * 0.75
    df["lines"] = 1
    return pa.Table.from_pandas(df, preserve_index=False).cast(pa.schema(
        [("week", pa.date32()), ("store_no", pa.string()), ("item_no", pa.string()), ("bottles", pa.float64()),
         ("dollars", pa.float64()), ("liters", pa.float64()), ("lines", pa.int64())]))


def _mondays(start: str, end: str, every: int = 1):
    d0, d1 = np.datetime64(start, "D"), np.datetime64(end, "D")
    return [str(d) for d in np.arange(d0, d1 + 1, 7 * every)]


WIN = PRO.WINDOWS[0]                                    # development: holdout 2025-09-01 .. 2025-10-20, last week 2025-10-20


def _series(holdout_value=3.0, extra_after=False):
    s = {
        ("A", "0001"): {w: 12 for w in _mondays("2022-01-03", "2025-08-25", 4)},          # eligible, ADI 4, CV2 0: intermittent
        ("B", "0002"): {w: 10 + 2 * (k % 2) for k, w in enumerate(_mondays("2022-01-03", "2025-08-25"))},   # eligible, smooth
        ("C", "0003"): {w: 5 for w in _mondays("2024-06-03", "2025-08-25", 2)},          # first order too recent
        ("D", "0004"): {w: 5 for w in _mondays("2022-01-03", "2025-01-06", 4)},          # nothing in the last 26 weeks
        ("E", "0005"): {"2022-01-03": 4, "2025-08-04": 4, "2025-08-11": 4},              # only 3 order weeks in the last 52
        ("F", "0006"): {"2022-01-03": 7, "2024-09-02": 7, "2024-12-02": 9, "2025-03-03": 8, "2025-06-02": 7,
                        "2025-08-04": 100},                                              # eligible, lumpy-ish (size varies)
        ("G", "0007"): {w: 1 for w in _mondays("2025-09-08", "2025-10-13", 1)},          # exists only in the holdout
    }
    for w in _mondays("2025-09-01", "2025-10-20"):                                       # holdout rows of A and C
        s[("A", "0001")][w] = holdout_value
        s[("C", "0003")][w] = holdout_value
    s[("D", "0004")]["2025-09-15"] = holdout_value                                       # D wakes up inside the holdout
    if extra_after:
        s[("H", "0008")] = {"2025-10-27": 9, "2025-11-03": 9}                            # after the window's last week
        s[("A", "0001")]["2025-10-27"] = 1e6
    return s


def _profile(series):
    P = PRO.prepare(_table(series))
    rep, keys = PRO.profile_window(P, WIN)
    return rep, keys, P


def _names(keys, P):
    ni = len(P.item_names) + 1
    return {(P.store_names[int(k) // ni], P.item_names[int(k) % ni]) for k in keys}


def test_window_dates_line_up_with_the_plan():
    for w in PRO.WINDOWS:
        c = PRO.check_window(w)
        assert c["lines_up"] and c["holdout_weeks"] == 8, c


def test_eligibility_classes_and_check_against_repo_classifier():
    rep, keys, P = _profile(_series())
    e = rep["eligibility"]
    assert rep["pairs"]["pairs_with_any_order_before_holdout"] == 6                         # G only exists in the holdout
    assert rep["pairs"]["distinct_pairs_ever_up_to_window_last_week"] == 7
    assert e["eligible"] == 3                                                               # A, B, F
    assert e["fail_counts_each_condition_independent"] == {
        "first_order_less_than_104_weeks_before_holdout": 1, "fewer_than_4_order_weeks_in_last_52": 1,
        "no_order_in_last_26": 1}
    assert _names(keys, P) == {("A", "0001"), ("B", "0002"), ("F", "0006")}
    d = rep["demand_class_of_eligible"]["count"]
    assert d["intermittent"] >= 1 and d["smooth"] == 1 and sum(d.values()) == 3
    assert rep["classifier_check"]["checked"] == 3 and rep["classifier_check"]["mismatches"] == 0


def test_no_holdout_or_later_value_enters_any_statistic():
    base, keys0, P0 = _profile(_series(holdout_value=3.0))
    wild, keys1, P1 = _profile(_series(holdout_value=1e9, extra_after=True))
    for k in ("demand_class_of_eligible", "volume_bands", "shape", "stores_items"):
        assert json.dumps(base[k], sort_keys=True) == json.dumps(wild[k], sort_keys=True), k
    drop = "eligible_pairs_that_exist_in_holdout_count_only"
    be, we = dict(base["eligibility"]), dict(wild["eligibility"])
    assert be.pop(drop) == we.pop(drop)                                                     # existence is the only holdout input
    assert be == we
    assert base["pairs"] == wild["pairs"]                                                   # rows after the last week are not read
    assert _names(keys0, P0) == _names(keys1, P1)
