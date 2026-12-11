"""Iowa case study C1 (monthly tables, category groups, eligibility, calendar, factors, loader) on tiny synthetic data.

No real data, no network, no model fitted on anything but the deterministic synthetic fixture the harness tests already
use the same way. Covers: month aggregation across a year boundary and duplicate dropping (CSV and JSON), the group
mapping (unknown name -> other, committed CSV consistent with the rule), eligibility thresholds and the "other"
remainder adding up exactly, the calendar table, the factor list and its checksum/network refusals, the loader's
reserved-block rules and the harness removing reserved rows unless --final.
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

from forecast_worker.experiments import datasets as D  # noqa: E402
from forecast_worker.experiments import harness as H  # noqa: E402
from forecast_worker.experiments import iowa_monthly as IM  # noqa: E402
from forecast_worker.experiments import iowa_sources as IS  # noqa: E402
from tools import iowa_ingest as ING  # noqa: E402


# ------------------------------------------------------------------------------------------ monthly ingest
def _row(day, store, item, bottles, dollars="10", county="Polk ", cat_code="1031100", cat_name="american vodkas", **kw):
    r = {c: "" for c in ING.COLUMNS}
    r.update(invoice_id="INV-1", ordered_on=day, store_no=store, item_no=item, county_name=county, category_code=cat_code,
             category_name=cat_name, vendor_number="1", pack="12", bottle_volume_ml="750", sales_bottles=str(bottles),
             sales_dollars=dollars, sales_liters="1.5")
    r.update(kw)
    return r


def _csv_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=ING.COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def _zip(path: Path, parts: dict[str, str]):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, text in parts.items():
            zf.writestr(name, text)


ROWS_2019 = [_row("2019-12-31", "1", "5", 6, "10"), _row("2019-12-31", "1", "5", 6, "10"),     # exact duplicate
             _row("2019-12-30", "1", "5", 2, "4"), _row("2019-12-02", "2", "9", 1, "3", county="LINN")]
ROWS_2020 = [_row("2020-01-01", "1", "5", 4, "8"), _row("2020-01-31", "2", "9", 3, "9", county=" linn"),
             _row("2020-02-01", "1", "5", 1, "2.5", county="", cat_code="", cat_name="")]


def test_monthly_table_splits_months_across_the_year_boundary_and_drops_duplicates(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _zip(raw / "iowa_liquor_sales_2019_1_rows.zip", {"p.csv": _csv_text(ROWS_2019)})
    _zip(raw / "iowa_liquor_sales_2020_2_rows.zip", {"p.csv": _csv_text(ROWS_2020)})
    out = tmp_path / "derived" / "monthly"
    rep = ING.build_monthly(raw, out, log=lambda *_: None)
    df = pd.read_parquet(out / ING.MONTHLY_NAME)
    by = df.groupby("month")[["sales_bottles", "sales_dollars", "lines"]].sum()
    assert by.loc["2019-12-01"].tolist() == [9.0, 17.0, 3]                       # 6 + 2 + 1 bottles; the duplicate is gone
    assert by.loc["2020-01-01"].tolist() == [7.0, 17.0, 2]
    assert by.loc["2020-02-01"].tolist() == [1.0, 2.5, 1]
    assert rep["years"]["2019"]["duplicates_dropped"] == 1 and rep["rows"] == len(df)
    assert set(df["county_name"]) == {"POLK", "LINN", ""}                           # upper-cased, trimmed; missing stays ''
    assert (df.loc[df["month"] == "2020-02-01", "category_code"] == "").all()
    assert rep["totals"]["lines"] == 6


def test_monthly_json_lines_give_the_same_table_as_csv(tmp_path):
    def js(rows):
        out = []
        for r in rows:
            rec = {k: v for k, v in r.items() if v != ""}
            rec["bottle_volume_ml"] = 750
            out.append(json.dumps(rec))
        return "\n".join(out) + "\n"
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
    _zip(a / "iowa_liquor_sales_2019_1_rows.zip", {"p.csv": _csv_text(ROWS_2019)})
    _zip(b / "iowa_liquor_sales_2019_1_rows_json.zip", {"p.json": js(ROWS_2019)})
    ING.build_monthly(a, tmp_path / "oa", log=lambda *_: None)
    ING.build_monthly(b, tmp_path / "ob", log=lambda *_: None)
    ta = pd.read_parquet(tmp_path / "oa" / ING.MONTHLY_NAME).sort_values(ING.MONTH_KEYS, ignore_index=True)
    tb = pd.read_parquet(tmp_path / "ob" / ING.MONTHLY_NAME).sort_values(ING.MONTH_KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(ta, tb)


def test_a_missing_county_is_filled_from_the_store_only_when_the_store_has_one_county():
    two = pd.DataFrame({"month": pd.to_datetime(["2020-01-01"] * 3), "county_name": ["POLK", "LINN", ""], "category_code": ["1"] * 3,
                        "category_name": ["AMERICAN VODKAS"] * 3, "store_no": ["m", "m", "m"],      # a store with two counties
                        "sales_dollars": [1.0] * 3, "sales_bottles": [1.0] * 3, "lines": [1] * 3})
    o2, s2 = IM.clean_fine(two, {"AMERICAN VODKAS": ("AMERICAN VODKAS", "vodka")})
    assert o2.groupby("county")["lines"].sum().to_dict() == {"POLK": 1, "LINN": 1, "UNKNOWN": 1} and s2["stores_with_more_than_one_county"] == 1
    g = pd.DataFrame({"month": pd.to_datetime(["2020-01-01"] * 5), "county_name": ["POLK", "", "", "LINN", ""],
                      "category_code": ["1"] * 5, "category_name": ["AMERICAN VODKAS"] * 5, "store_no": ["a", "a", "b", "b", "c"],
                      "sales_dollars": [1.0] * 5, "sales_bottles": [1.0] * 5, "lines": [1] * 5})
    out, st = IM.clean_fine(g, {"AMERICAN VODKAS": ("AMERICAN VODKAS", "vodka")})
    got = out.groupby("county")["lines"].sum().to_dict()
    assert got == {"POLK": 2, "LINN": 2, "UNKNOWN": 1}                              # stores a and b each have one county; c has none
    assert st["lines_missing_county"] == 3 and st["lines_county_filled_from_store"] == 2 and st["lines_county_unknown"] == 1


def test_a_missing_category_name_is_filled_from_the_code_only_within_one_year_and_one_name():
    g = pd.DataFrame({"month": pd.to_datetime(["2012-03-01", "2012-04-01", "2013-04-01", "2012-05-01"]),
                      "county_name": ["POLK"] * 4, "category_code": ["77", "77", "77", ""],
                      "category_name": ["TEQUILA", "", "", ""], "store_no": ["a"] * 4,
                      "sales_dollars": [1.0] * 4, "sales_bottles": [1.0] * 4, "lines": [1] * 4})
    out, st = IM.clean_fine(g, IM.load_group_map())
    cats = out.groupby("category")["lines"].sum().to_dict()
    assert cats == {"TEQUILA": 2, IM.NO_CATEGORY: 2}                                # 2012 filled; 2013 and code-less rows are not
    assert st["lines_category_name_filled_from_code"] == 1 and st["lines_no_category"] == 2


# ---------------------------------------------------------------------------------------------- group mapping
def test_group_lookup_known_renamed_and_unknown_names():
    m = IM.load_group_map()
    assert IM.lookup_group("AMERICAN VODKAS", m) == ("AMERICAN VODKAS", "vodka")
    assert IM.lookup_group("american cordials & liqueur", m) == ("AMERICAN CORDIALS & LIQUEURS", "liqueurs and cordials")
    assert IM.lookup_group("WHISKEY LIQUEUR", m)[1] == "liqueurs and cordials"       # a liqueur, not a whiskey
    assert IM.lookup_group("PUERTO RICO & VIRGIN ISLANDS RUM", m)[1] == "rum"          # VIRGIN is not a gin
    assert IM.lookup_group("A NEW CATEGORY NOBODY MAPPED", m) == ("A NEW CATEGORY NOBODY MAPPED", "other")
    assert IM.lookup_group("", m) == (IM.NO_CATEGORY, "other")
    assert IM.lookup_group(None, m) == (IM.NO_CATEGORY, "other")


def test_committed_group_csv_is_names_only_has_at_most_ten_groups_and_matches_the_rule():
    path = IM.GROUPS_CSV
    rows = list(csv.DictReader(path.open()))
    assert list(rows[0]) == ["category_name", "canonical_category", "group", "first_year", "last_year"]    # no sales figures
    assert {r["group"] for r in rows} <= set(IM.GROUPS) and len(IM.GROUPS) <= 10
    for r in rows:
        assert r["canonical_category"] == IM.canonical_category(r["category_name"])
        expect = IM.assign_group(r["canonical_category"]) if r["category_name"] else "other"
        assert r["group"] == expect, r
        assert 2012 <= int(r["first_year"]) <= int(r["last_year"]) <= 2026
    names = [r["category_name"] for r in rows]
    assert len(names) == len(set(names))


# ------------------------------------------------------------------------------------ eligibility and remainder
def _cells(spec: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    rows = []
    for (cat, county), vals in spec.items():
        rows.append(pd.DataFrame({"month": IM.MONTHS, "group": "vodka" if cat.startswith("V") else "rum", "category": cat,
                                  "county": county, "revenue": vals, "bottles": vals / 10}))
    return pd.concat(rows, ignore_index=True)


def _synthetic_cells() -> pd.DataFrame:
    n = len(IM.MONTHS)
    full = np.full(n, 100.0)
    late = full.copy()
    late[:n - 12 - 59] = 0                                  # first positive month leaves 59 development months
    just60 = full.copy()
    just60[:n - 12 - 60] = 0                                # exactly 60 development months of history
    sparse = full.copy()
    dev_last36 = np.arange(len(IM.MONTHS))[(IM.MONTHS >= IM.LAST36[0]) & (IM.MONTHS <= IM.LAST36[-1])]
    sparse[dev_last36[:4]] = 0                              # 32 of 36 positive: not eligible
    ok33 = full.copy()
    ok33[dev_last36[:3]] = 0                                # 33 of 36: eligible (0.9 * 36 = 32.4)
    return _cells({("V1", "A"): full, ("V1", "B"): late, ("V1", "C"): just60, ("V1", "D"): sparse, ("V1", "E"): ok33,
                   ("R1", "A"): full * 2, ("R1", "B"): sparse * 3})


def test_eligibility_thresholds_are_exactly_60_months_and_33_of_36():
    cells = _synthetic_cells()
    el = IM.eligibility(IM.level_tables(cells)["category_county"], ["category", "county"]).set_index(["category", "county"])
    assert el.loc[("V1", "A"), "eligible"] and el.loc[("V1", "C"), "eligible"] and el.loc[("V1", "E"), "eligible"]
    assert not el.loc[("V1", "B"), "eligible"] and el.loc[("V1", "B"), "history_months"] == 59
    assert el.loc[("V1", "C"), "history_months"] == 60
    assert not el.loc[("V1", "D"), "eligible"] and el.loc[("V1", "D"), "positive_last36"] == 32
    assert el.loc[("V1", "E"), "positive_last36"] == 33
    assert not el.loc[("R1", "B"), "eligible"] and el.loc[("R1", "A"), "eligible"]


def test_eligibility_reads_development_months_only():
    cells = _synthetic_cells()
    reserved = cells["month"] > IM.DEV_END
    a = IM.eligibility(IM.level_tables(cells)["category_county"], ["category", "county"])
    cells.loc[reserved, ["revenue", "bottles"]] = 12345.0                          # change every reserved value
    b = IM.eligibility(IM.level_tables(cells)["category_county"], ["category", "county"])
    pd.testing.assert_frame_equal(a, b)


def test_ineligible_cells_become_one_remainder_per_category_and_every_level_adds_up_exactly():
    cells = _synthetic_cells()
    tabs = IM.level_tables(cells)
    el = IM.eligibility(tabs["category_county"], ["category", "county"])
    cat_group = {"V1": "vodka", "R1": "rum"}
    panel = IM.bottom_panel(tabs["category_county"], el, cat_group)
    assert sorted(panel["unique_id"].unique()) == sorted(["V1/A", "V1/C", "V1/E", "V1/OTHER", "R1/A", "R1/OTHER"])
    rest = panel[panel["unique_id"] == "V1/OTHER"].set_index("month")["revenue"]
    expect = cells[(cells["category"] == "V1") & cells["county"].isin(["B", "D"])].groupby("month")["revenue"].sum()
    assert np.array_equal(rest.to_numpy(), expect.to_numpy())                      # B + D, exactly
    # the panel's bottom series sum to the total, to each category and to each group, month by month
    tot = panel.groupby("month")["revenue"].sum()
    assert np.array_equal(tot.to_numpy(), tabs["total"]["revenue"].to_numpy())
    for cat, grp in panel.groupby("category"):
        want = tabs["category"].query("category == @cat").set_index("month")["revenue"]
        assert np.array_equal(grp.groupby("month")["revenue"].sum().to_numpy(), want.to_numpy())
    assert (panel.groupby(["group", "month"])["revenue"].sum().groupby("group").sum()
            .reindex(["rum", "vodka"]).tolist() == tabs["group"].groupby("group")["revenue"].sum().reindex(["rum", "vodka"]).tolist())
    assert panel["bottles"].sum() == pytest.approx(tabs["total"]["bottles"].sum())


def test_level_tables_are_zero_filled_on_every_month():
    t = IM.level_tables(_synthetic_cells())
    assert len(t["total"]) == 178 and t["total"]["month"].min() == pd.Timestamp("2012-01-01") and t["total"]["month"].max() == pd.Timestamp("2026-10-01")
    for name in ("group", "category", "county", "category_county"):
        n = t[name].drop(columns=["month", "revenue", "bottles"]).drop_duplicates().shape[0]
        assert len(t[name]) == 178 * n and not t[name][["revenue", "bottles"]].isna().any().any()


def test_top_items_ranks_development_bottles_and_counts_zero_weeks():
    wk = pd.date_range("2025-09-01", "2025-11-24", freq="W-MON")                       # 13 weeks (12 used); weeks from 2025-11-03 are not development
    rows = []
    for item, bottles in {"a": [5] * 12, "b": [0, 0, 3, 0, 9, 0, 0, 0, 0, 0, 0, 0], "c": [1] * 12}.items():
        rows += [{"item_no": item, "week": w, "bottles": b} for w, b in zip(wk, bottles) if b != 0]
    items = pd.DataFrame(rows)
    top = IM.top_items(items, n=2)
    assert top["item_no"].tolist() == ["a", "b"] and top["dev_bottles"].tolist() == [45.0, 12.0]     # 9 development weeks; c has 9
    assert top["zero_week_share"].iloc[0] == 0.0 and top["zero_week_share"].iloc[1] == pytest.approx(5 / 7)
    t3 = IM.top_items(items, n=3).set_index("item_no")
    assert t3.loc["b", "positive_weeks"] == 2 and t3.loc["b", "weeks_in_span"] == 7 and t3.loc["c", "dev_bottles"] == 9.0


# ------------------------------------------------------------------------------------------------- calendar
def test_calendar_holidays_weekdays_and_lockdown():
    assert IS.federal_holidays(2024)["thanksgiving"] == pd.Timestamp("2024-11-28")         # 4th Thursday
    assert IS.federal_holidays(2025)["thanksgiving"] == pd.Timestamp("2025-11-27")
    assert IS.federal_holidays(2023)["thanksgiving"] == pd.Timestamp("2023-11-23")
    assert IS.federal_holidays(2024)["labor_day"] == pd.Timestamp("2024-09-02")           # 1st Monday of September
    assert IS.federal_holidays(2025)["labor_day"] == pd.Timestamp("2025-09-01")
    assert IS.federal_holidays(2024)["memorial_day"] == pd.Timestamp("2024-05-27")        # last Monday of May
    assert IS.federal_holidays(2025)["memorial_day"] == pd.Timestamp("2025-05-26")
    assert IS.federal_holidays(2024)["mlk_day"] == pd.Timestamp("2024-01-15")
    assert "juneteenth" not in IS.federal_holidays(2020) and "juneteenth" in IS.federal_holidays(2021)
    cal = IS.calendar_table("2012-01-01", "2026-10-01").set_index("ds")
    assert len(cal) == 178
    assert cal.loc["2024-11-01", "holidays"] == 2 and cal.loc["2024-11-01", "thanksgiving"] == 1     # Veterans Day + Thanksgiving
    assert cal.loc["2024-01-01", "holidays"] == 2 and cal.loc["2024-01-01", "new_year"] == 1
    assert cal.loc["2021-06-01", "holidays"] == 1 and cal.loc["2020-06-01", "holidays"] == 0
    assert cal.loc["2024-12-01", "christmas"] == 1 and cal.loc["2024-07-01", "independence_day"] == 1
    assert cal.loc["2024-09-01", "labor_day"] == 1 and cal.loc["2025-05-01", "memorial_day"] == 1
    assert cal.loc["2024-12-01", "thanksgiving"] == 0
    assert cal.loc["2024-02-01", "weekdays"] == 21 and cal.loc["2025-01-01", "weekdays"] == 23
    assert cal.loc["2019-12-01", "month_of_year"] == 12
    assert cal.loc["2020-02-01", "lockdown"] == 0 and cal.loc["2020-03-01", "lockdown"] == 1
    assert cal.loc["2021-05-01", "lockdown"] == 1 and cal.loc["2021-06-01", "lockdown"] == 0


# -------------------------------------------------------------------------------------------------- factors
def test_factor_list_is_fixed_small_and_every_source_has_recorded_checksums():
    ids = IS.factor_ids()
    assert len(ids) == len(set(ids)) <= IS.MAX_FACTORS == 25
    assert {f["group"] for f in IS.FACTORS} == {"F2", "F3", "F4", "F5", "F6", "F7"}          # F1 columns are not counted
    for name in ("iowa_f5_alfred", "iowa_catalogue", "iowa_noaa"):
        files = IS.SOURCES[name]["files"]
        assert files and all(len(v) == 64 for v in files.values())
    from forecast_worker.experiments.rq1_sources import SOURCES as RQ1
    for f in IS.FACTORS:                                                                      # reused caches really exist in rq1
        if f["src"] in ("us_indicators_alfred", "us_retail_alfred"):
            assert any(Path(r).name.split(".p")[0] == f["id"] for r in RQ1[f["src"]]["files"])
    assert IS.SNOWFALL.startswith("not available")


def test_factor_loader_refuses_missing_or_changed_files_and_never_uses_the_network(tmp_path, monkeypatch):
    import urllib.request

    def no_network(*a, **k):
        raise AssertionError("the factor loader must not touch the network")
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setenv("THESIS_DATA_DIR", str(tmp_path / "empty"))
    with pytest.raises(SystemExit, match="missing input"):
        IS.load({"name": "iowa_factors"})
    d = tmp_path / "t" / "iowa_noaa" / "raw"
    d.mkdir(parents=True)
    for rel in IS.SOURCES["iowa_noaa"]["files"]:
        (tmp_path / "t" / "iowa_noaa" / rel).write_text("changed")
    monkeypatch.setenv("THESIS_DATA_DIR", str(tmp_path / "t"))
    with pytest.raises(SystemExit, match="checksum mismatch"):
        IS._load_noaa()


def test_noaa_rows_parse_iowa_only_skip_missing_codes_and_apply_the_10_day_delay():
    tmp = ("0130022025  18.80  20.70  42.60   -99.90 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90 -99.90\n"
           "0140022025  10.00  10.00  10.00  10.00  10.00  10.00  10.00  10.00  10.00  10.00  10.00  10.00\n")
    pcp = "0130012025   1.00   2.00  -9.99  -9.99  -9.99  -9.99  -9.99  -9.99  -9.99  -9.99  -9.99  -9.99\n"
    df = IS.noaa_rows(tmp.encode(), pcp.encode())
    t = df[df["indicator_id"] == "noaa.ia.tmean_f"]
    assert t["value"].tolist() == [18.8, 20.7, 42.6] and len(df[df["indicator_id"] == "noaa.ia.precip_in"]) == 2
    jan = t[t["period"] == "2025-01-01"].iloc[0]
    assert jan["available_at"] == pd.Timestamp("2025-02-10", tz="UTC")                      # January 31 + 10 days


def test_backfilled_history_gets_the_recorded_delay_and_real_releases_keep_their_dates():
    v = pd.DataFrame({"indicator_id": ["X"] * 4, "period": pd.to_datetime(["2000-01-01", "2000-02-01", "2020-05-01", "2020-05-01"]),
                      "value": [1.0, 2.0, 3.0, 3.5],
                      "available_at": pd.to_datetime(["2015-01-05", "2015-01-05", "2020-06-10", "2020-07-10"], utc=True)})
    out = IS.backfill_delay(v, {"X": 20})
    assert out.loc[0, "available_at"] == pd.Timestamp("2000-02-20", tz="UTC") and out.loc[0, "basis"] == "backfill_delay"
    assert out.loc[2, "available_at"] == pd.Timestamp("2020-06-10", tz="UTC") and out.loc[2, "basis"] == "vintage"
    fk = IS.first_known(out)
    assert fk[fk["period"] == "2020-05-01"]["value"].iloc[0] == 3.0                         # the value as first known
    as_of = IS.available_at_origin(out, "2020-06-30")
    assert as_of[as_of["period"] == "2020-05-01"]["value"].iloc[0] == 3.0
    assert IS.available_at_origin(out, "2020-08-01").query("period == '2020-05-01'")["value"].iloc[0] == 3.5


# ---------------------------------------------------------------------------------------- loader and harness
@pytest.fixture
def iowa_fixture(tmp_path, monkeypatch):
    """A tiny Iowa-like bottom panel (2 categories x 2 counties + a remainder) with its own checksums."""
    base = tmp_path / "iowa"
    (base / "derived/monthly").mkdir(parents=True)
    docs = tmp_path / "repo" / "docs/forecast/thesis/iowa"
    docs.mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(3)
    for cat, grp in (("V1", "vodka"), ("R1", "rum")):
        for county in ("A", "B", IM.OTHER):
            for i, m in enumerate(IM.MONTHS):
                rows.append((f"{cat}/{county}", grp, cat, county, m, 100 + i + rng.normal(0, 3), 10 + i * 0.1))
    panel = pd.DataFrame(rows, columns=["unique_id", "group", "category", "county", "month", "revenue", "bottles"])
    panel.to_parquet(base / "derived/monthly/panel_bottom.parquet", index=False)
    (docs / "category_groups.csv").write_text("category_name,canonical_category,group,first_year,last_year\n")
    monkeypatch.setenv("IOWA_DATA_DIR", str(base))
    monkeypatch.setenv("THESIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("THESIS_FINAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(D, "REPO", tmp_path / "repo")
    monkeypatch.setattr(D, "IOWA_FILES", {"derived/monthly/panel_bottom.parquet": D.sha256(base / "derived/monthly/panel_bottom.parquet"),
                                          "docs/forecast/thesis/iowa/category_groups.csv": D.sha256(docs / "category_groups.csv")})
    return base


def test_loader_returns_the_contract_panel_with_availability_month_end_plus_10_days(iowa_fixture):
    panel, inputs = D.resolve("iowa_monthly").loader(D.data_dir(), {})
    assert list(panel.columns) == ["unique_id", "ds", "y", "group", "category", "county", "available_at"]
    assert len(inputs) == 2 and panel["ds"].min() == pd.Timestamp("2012-01-01") and panel["ds"].max() == pd.Timestamp("2026-10-01")
    m = panel[panel["ds"] == "2024-02-01"].iloc[0]
    assert m["available_at"] == pd.Timestamp("2024-03-10", tz="UTC")                       # leap February ends on the 29th
    assert panel[panel["ds"] == "2026-10-01"].iloc[0]["available_at"] == pd.Timestamp("2026-11-10", tz="UTC")
    bottles, _ = D.resolve("iowa_monthly").loader(D.data_dir(), {"target": "bottles"})
    assert bottles["y"].max() < panel["y"].max()
    with pytest.raises(SystemExit, match="revenue or bottles"):
        D.resolve("iowa_monthly").loader(D.data_dir(), {"target": "profit"})
    few, _ = D.resolve("iowa_monthly").loader(D.data_dir(), {"n_categories": 1, "seed": 4})
    assert few["category"].nunique() == 1 and few["county"].nunique() == 3


def test_loader_refuses_when_the_reserved_rule_would_change(iowa_fixture, monkeypatch):
    spec = D.resolve("iowa_monthly")
    assert spec.reserved_periods == 12 and spec.reserved_start == "2025-11-01"
    short = pd.read_parquet(iowa_fixture / "derived/monthly/panel_bottom.parquet")
    short[short["month"] <= "2026-09-01"].to_parquet(iowa_fixture / "derived/monthly/panel_bottom.parquet", index=False)   # data ends a month early
    monkeypatch.setattr(D, "IOWA_FILES", {**D.IOWA_FILES, "derived/monthly/panel_bottom.parquet": D.sha256(iowa_fixture / "derived/monthly/panel_bottom.parquet")})
    with pytest.raises(SystemExit, match="reserved rule gives 2025-10-01 but the definition says 2025-11-01"):
        spec.loader(D.data_dir(), {})


def test_loader_refuses_if_the_module_constant_and_the_dataset_constant_disagree(iowa_fixture, monkeypatch):
    monkeypatch.setattr(IM, "RESERVED_START", pd.Timestamp("2025-12-01"))
    with pytest.raises(SystemExit, match="reserved rule gives"):
        D.resolve("iowa_monthly").loader(D.data_dir(), {})


def test_loader_refuses_a_changed_checksum(iowa_fixture):
    p = iowa_fixture / "derived/monthly/panel_bottom.parquet"
    df = pd.read_parquet(p)
    df.loc[0, "revenue"] += 1
    df.to_parquet(p, index=False)
    with pytest.raises(SystemExit, match="checksum mismatch"):
        D.resolve("iowa_monthly").loader(D.data_dir(), {})


def test_a_config_cannot_move_the_iowa_reserved_block(iowa_fixture, tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"name": "x", "dataset": {"id": "iowa_monthly", "subset": {}}, "horizons": [1], "origins": {"count": 1},
                               "reserved": {"periods": 1}}))
    with pytest.raises(SystemExit, match="cannot be set in a config"):
        H.run(cfg, tmp_path / "o")


def _iowa_cfg(tmp_path: Path, last: str, horizons=(1, 3), name="iowa-fixture") -> Path:
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"name": name, "dataset": {"id": "iowa_monthly", "subset": {}}, "frequency": "monthly",
                             "horizons": list(horizons), "origins": {"count": 2, "spacing": 1, "last": last}, "gap": 1,
                             "models": ["naive", "seasonal_naive"], "seed": 1}))
    return p


def test_the_harness_drops_reserved_rows_unless_the_final_path_is_used(iowa_fixture, tmp_path):
    # development run: the last target is 2025-10; the reserved months never enter a forecast or a score
    out = H.run(_iowa_cfg(tmp_path, "2025-06-01"), tmp_path / "dev")
    fc = pd.read_parquet(out / "forecasts.parquet")
    assert pd.to_datetime(fc["ds"]).max() <= IM.DEV_END
    man = json.loads((out / "manifest.json").read_text())
    assert man["reserved"]["opened"] is False and man["reserved"]["development_end"] == "2025-10-01"
    # a plan whose targets reach the reserved block is refused before anything is written
    with pytest.raises(SystemExit, match="RESERVED final period"):
        H.run(_iowa_cfg(tmp_path, "2025-09-01", name="reach"), tmp_path / "reach")
    assert not (tmp_path / "reach").exists()
    # the final path writes the opening record and may reach the reserved months
    fin = H.run(_iowa_cfg(tmp_path, "2025-09-01", name="final"), tmp_path / "final", final=True)
    rec = json.loads((fin / "final_evaluation_opened.json").read_text())
    assert rec["dataset"] == "iowa_monthly" and rec["reserved"]["start"] == "2025-11-01"
    assert pd.to_datetime(pd.read_parquet(fin / "forecasts.parquet")["ds"]).max() > IM.DEV_END
    assert (tmp_path / "ledger.jsonl").read_text().count("final evaluation opened") == 1


def test_development_only_never_returns_a_reserved_month(iowa_fixture):
    panel, _ = D.resolve("iowa_monthly").loader(D.data_dir(), {})
    dev = IM.development_only(panel, "ds")
    assert dev["ds"].max() == IM.DEV_END and dev["ds"].nunique() == 166
    assert panel["ds"].nunique() - dev["ds"].nunique() == IM.RESERVED_MONTHS
