"""Iowa case study, package C1: the monthly level tables, the category-group mapping, eligibility, the weekly item table
for RQ3 and a development-only profile. NO forecasting and no model fitting of any kind lives here.

Data: `monthly_fine.parquet` written by `tools/iowa_ingest.py --monthly` (calendar month of `ordered_on` x county x
category x store x item; exact duplicates dropped as the weekly ingest does) and the weekly table of the same ingest.
Both live OUTSIDE git (IOWA_DATA_DIR, default `data/iowa-liquor`). Git holds this code,
the names-only category mapping (docs/forecast/thesis/iowa/category_groups.csv) and the checksums in `iowa_files.py`.

RESERVED block: 2025-11 ... 2026-10 (12 months), fixed here and in `datasets.DATASETS["iowa_monthly"]`. Every figure
this module prints or writes into a report is computed from development months (<= 2025-10) only; the reserved months
are present in the data files (the harness contract needs them) and are never printed, plotted or summarised here.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets as D

GROUPS_CSV = D.REPO / "docs/forecast/thesis/iowa/category_groups.csv"
MONTHS = pd.date_range("2012-01-01", "2026-10-01", freq="MS")             # 178 months
DEV_END = pd.Timestamp("2025-10-01")
RESERVED_START = pd.Timestamp("2025-11-01")
RESERVED_MONTHS = 12
LAST36 = pd.date_range("2022-11-01", "2025-10-01", freq="MS")
MIN_HISTORY = 60                  # months of history before the reserved block
MIN_POSITIVE_SHARE = 0.90         # positive value in at least this share of the last 36 development months
OTHER = "OTHER"                   # the remainder county in the panel; the remainder category label is the same word
NO_CATEGORY = "NO CATEGORY"
UNKNOWN_COUNTY = "UNKNOWN"
COUNTY_FIXES = {"EL PASO": ""}    # not an Iowa county (1 line in 2018): treated as a missing county
GROUPS = ("whiskey", "vodka", "rum", "tequila and mezcal", "gin", "brandy", "liqueurs and cordials",
          "cocktails and ready-to-drink", "other")
ITEM_DEV_BEFORE = pd.Timestamp("2025-11-01")                              # weekly items: development = weeks before this
TOP_ITEMS = 300


def iowa_dir() -> Path:
    return Path(os.environ.get("IOWA_DATA_DIR", "data/iowa-liquor"))


def monthly_dir() -> Path:
    return iowa_dir() / "derived/monthly"


# ------------------------------------------------------------------------------------------- category groups
# Pure renames (same words, spelling or order): one canonical category name, decided from the names alone.
RENAMES = {"AMERICAN CORDIALS & LIQUEUR": "AMERICAN CORDIALS & LIQUEURS",
           "IMPORTED CORDIALS & LIQUEUR": "IMPORTED CORDIALS & LIQUEURS",
           "AMERICAN DISTILLED SPIRIT SPECIALTY": "AMERICAN DISTILLED SPIRITS SPECIALTY",
           "IMPORTED DISTILLED SPIRIT SPECIALTY": "IMPORTED DISTILLED SPIRITS SPECIALTY",
           "AMARETTO - IMPORTED": "IMPORTED AMARETTO",
           "SCHNAPPS - IMPORTED": "IMPORTED SCHNAPPS"}
# First rule that matches wins. Liqueurs come before whiskey so that "WHISKEY LIQUEUR" and "ROCK & RYE" are liqueurs.
GROUP_RULES = (("cocktails and ready-to-drink", r"COCKTAIL|\bRTD\b"),
               ("tequila and mezcal", r"TEQUILA|MEZCAL"),
               ("liqueurs and cordials", r"LIQUEUR|CORDIAL|SCHNAPPS|AMARETTO|CREME DE|TRIPLE SEC|ANISETTE|ROCK & RYE"),
               ("whiskey", r"WHISK|BOURBON|SCOTCH|\bRYE\b"),
               ("vodka", r"VODKA"),
               ("rum", r"\bRUMS?\b"),
               ("gin", r"\bGINS?\b"),
               ("brandy", r"BRANDY|BRANDIES"))


def canonical_category(name: str) -> str:
    name = (name or "").strip().upper()
    return RENAMES.get(name, name) if name else NO_CATEGORY


def assign_group(name: str) -> str:
    """Group from the category name alone (the rule that generated the committed CSV); no name -> other."""
    n = (name or "").strip().upper()
    for group, pattern in GROUP_RULES:
        if re.search(pattern, n):
            return group
    return "other"


def load_group_map(path: Path | None = None) -> dict[str, tuple[str, str]]:
    """category_name -> (canonical category, group) from the committed CSV."""
    df = pd.read_csv(path or GROUPS_CSV, dtype=str, keep_default_na=False)
    return {r.category_name: (r.canonical_category, r.group) for r in df.itertuples()}


def lookup_group(name: str, mapping: dict[str, tuple[str, str]]) -> tuple[str, str]:
    """(canonical category, group) of a category name; a name that is not in the mapping -> itself, group other."""
    key = (name or "").strip().upper()
    if key in mapping:
        return mapping[key]
    return canonical_category(key), "other"


def write_groups_csv(names_years: pd.DataFrame, path: Path | None = None) -> pd.DataFrame:
    """names_years: category_name, first_year, last_year (names as ingested; '' = no name). Names only, no sales."""
    rows = []
    for r in names_years.sort_values("category_name").itertuples():
        rows.append({"category_name": r.category_name, "canonical_category": canonical_category(r.category_name),
                     "group": assign_group(canonical_category(r.category_name)) if r.category_name else "other",
                     "first_year": int(r.first_year), "last_year": int(r.last_year)})
    out = pd.DataFrame(rows, columns=["category_name", "canonical_category", "group", "first_year", "last_year"])
    p = path or GROUPS_CSV
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False, lineterminator="\n")
    return out


# --------------------------------------------------------------------------------------------------- cleaning
def clean_fine(df: pd.DataFrame, mapping: dict[str, tuple[str, str]]) -> tuple[pd.DataFrame, dict]:
    """df: month (Timestamp), county_name, category_code, category_name, store_no, sales_dollars, sales_bottles, lines
    (strings are upper-cased/trimmed by the ingest; '' = missing). Returns (df with columns month, county, category,
    group, revenue, bottles, lines; stats).
      * county: a store's missing county is filled from the store's county when the store has exactly one county in the
        data, otherwise UNKNOWN (EL PASO, not an Iowa county, counts as missing);
      * category: a missing name is filled from the same category code in the same calendar year when that (year, code)
        has exactly one name; still no name -> NO CATEGORY (group other); names are then mapped to the canonical
        category (pure renames only) and to the group of the committed CSV (unknown name -> other)."""
    d = df.copy()
    st: dict = {"lines_total": int(d["lines"].sum())}
    d["county_name"] = d["county_name"].replace(COUNTY_FIXES)
    miss = d["county_name"] == ""
    st["lines_missing_county"] = int(d.loc[miss, "lines"].sum())
    pairs = d.loc[~miss, ["store_no", "county_name"]].drop_duplicates()
    uniq = pairs[pairs.groupby("store_no")["county_name"].transform("size") == 1].set_index("store_no")["county_name"]
    filled = d.loc[miss, "store_no"].map(uniq)
    st["lines_county_filled_from_store"] = int(d.loc[miss, "lines"][filled.notna()].sum())
    d.loc[miss, "county_name"] = filled.fillna(UNKNOWN_COUNTY)
    st["lines_county_unknown"] = int(d.loc[d["county_name"] == UNKNOWN_COUNTY, "lines"].sum())
    st["stores_with_more_than_one_county"] = int((pairs.groupby("store_no").size() > 1).sum())
    year = d["month"].dt.year
    nm = d["category_name"] == ""
    st["lines_missing_category_name"] = int(d.loc[nm, "lines"].sum())
    st["lines_missing_category_code"] = int(d.loc[d["category_code"] == "", "lines"].sum())
    st["lines_missing_both_category"] = int(d.loc[nm & (d["category_code"] == ""), "lines"].sum())
    have = ~nm & (d["category_code"] != "")
    ref = pd.DataFrame({"y": year[have], "code": d.loc[have, "category_code"], "name": d.loc[have, "category_name"]}).drop_duplicates()
    ref = ref[ref.groupby(["y", "code"])["name"].transform("size") == 1]
    sel = nm & (d["category_code"] != "")
    key = pd.MultiIndex.from_arrays([year[sel], d.loc[sel, "category_code"]])
    fill = pd.Series(ref.set_index(["y", "code"])["name"].reindex(key).to_numpy(), index=d.index[sel])
    got = fill.notna()
    d.loc[fill.index[got], "category_name"] = fill[got].to_numpy()
    st["lines_category_name_filled_from_code"] = int(d.loc[fill.index[got], "lines"].sum())
    names = d["category_name"].unique()
    cm = {n: lookup_group(n, mapping) for n in names}
    d["category"] = d["category_name"].map({n: v[0] for n, v in cm.items()})
    d["group"] = d["category_name"].map({n: v[1] for n, v in cm.items()})
    st["lines_no_category"] = int(d.loc[d["category"] == NO_CATEGORY, "lines"].sum())
    st["lines_name_not_in_mapping"] = int(d.loc[~d["category_name"].isin(list(mapping)) & (d["category_name"] != ""), "lines"].sum())
    gc = d.drop_duplicates(["category", "group"]).groupby("category")["group"].nunique()
    if (gc > 1).any():
        raise SystemExit(f"a canonical category maps to several groups: {list(gc[gc > 1].index)}")
    out = d.groupby(["month", "group", "category", "county_name"], as_index=False, sort=True).agg(
        revenue=("sales_dollars", "sum"), bottles=("sales_bottles", "sum"), lines=("lines", "sum"))
    return out.rename(columns={"county_name": "county"}), st


# ------------------------------------------------------------------------------------------------ level tables
def _grid(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Long table of every series x every month of MONTHS (missing month = 0)."""
    g = df.groupby(keys + ["month"], as_index=False)[["revenue", "bottles"]].sum()
    if not keys:
        full = pd.DataFrame({"month": MONTHS}).merge(g, on="month", how="left").fillna({"revenue": 0.0, "bottles": 0.0})
        return full[["month", "revenue", "bottles"]]
    series = g[keys].drop_duplicates().sort_values(keys)
    full = series.merge(pd.DataFrame({"month": MONTHS}), how="cross").merge(g, on=keys + ["month"], how="left")
    full[["revenue", "bottles"]] = full[["revenue", "bottles"]].fillna(0.0)
    return full.sort_values(keys + ["month"], ignore_index=True)


def level_tables(cells: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """cells: month, group, category, county, revenue, bottles. Every level of the hierarchy as a zero-filled long table."""
    return {"total": _grid(cells, []), "group": _grid(cells, ["group"]), "category": _grid(cells, ["category"]),
            "county": _grid(cells, ["county"]), "category_county": _grid(cells, ["category", "county"])}


def eligibility(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Per series, from DEVELOPMENT months only: history_months = months from the first positive revenue month up to
    2025-10; positive_last36 = months with revenue > 0 among 2022-11 ... 2025-10; eligible = history >= 60 and
    positive_last36 / 36 >= 0.90 (i.e. at least 33 of 36)."""
    dev = table[table["month"] <= DEV_END]
    wide = dev.pivot_table(index=keys, columns="month", values="revenue", aggfunc="sum", fill_value=0.0) if keys else \
        dev.set_index("month")[["revenue"]].T
    pos = (wide.to_numpy() > 0)
    n = pos.shape[1]
    first = np.where(pos.any(axis=1), pos.argmax(axis=1), n)
    hist = (n - first).astype(int)
    last36 = (wide[list(LAST36)].to_numpy() > 0).sum(axis=1).astype(int)
    out = (wide.index.to_frame(index=False) if keys else pd.DataFrame(index=range(len(wide))))
    out["history_months"], out["positive_last36"] = hist, last36
    out["eligible"] = (hist >= MIN_HISTORY) & (last36 / len(LAST36) >= MIN_POSITIVE_SHARE - 1e-12)
    return out


def bottom_panel(cells_grid: pd.DataFrame, elig: pd.DataFrame, cat_group: dict[str, str]) -> pd.DataFrame:
    """Bottom series of the panel: every eligible category x county cell as it is; the ineligible cells of a category
    summed into ONE remainder series (category, OTHER) per category, so that the category, group and total levels add up
    exactly. County-level series are then sums of the panel's bottom series: the remainder series of all categories form
    the county 'OTHER' (so a county's series excludes its ineligible cells; the true county totals are in
    monthly_county.parquet)."""
    g = cells_grid.merge(elig[["category", "county", "eligible"]], on=["category", "county"], how="left")
    keep = g[g["eligible"]].drop(columns="eligible")
    rest = g[~g["eligible"]].groupby(["category", "month"], as_index=False)[["revenue", "bottles"]].sum()
    rest["county"] = OTHER
    out = pd.concat([keep, rest[keep.columns]], ignore_index=True)
    out["group"] = out["category"].map(cat_group)
    out["unique_id"] = out["category"] + "/" + out["county"]
    return out[["unique_id", "group", "category", "county", "month", "revenue", "bottles"]].sort_values(
        ["unique_id", "month"], ignore_index=True)


def development_only(panel: pd.DataFrame, col: str = "month") -> pd.DataFrame:
    """Rows of the development months only (<= 2025-10). The only view this package prints or summarises."""
    return panel[pd.to_datetime(panel[col]) <= DEV_END]


# --------------------------------------------------------------------------------------------- weekly items (RQ3)
def weekly_items(weekly_path: Path) -> pd.DataFrame:
    """Bottles per item per ISO week (Monday label) summed over all stores, from the weekly store x item table."""
    import pyarrow.parquet as pq
    t = pq.read_table(weekly_path, columns=["week", "item_no", "bottles"])
    g = t.group_by(["item_no", "week"], use_threads=False).aggregate([("bottles", "sum")]).to_pandas()
    g = g.rename(columns={"bottles_sum": "bottles"})
    g["week"] = pd.to_datetime(g["week"])
    return g.sort_values(["item_no", "week"], ignore_index=True)


def top_items(items: pd.DataFrame, n: int = TOP_ITEMS) -> pd.DataFrame:
    """The n items with the most bottles in the development weeks (week label before 2025-11-01), each with its share of
    zero weeks: weeks without a positive net sale between the item's first positive week and the last development week
    (an absent week counts as zero). Ties are broken by item number."""
    dev = items[items["week"] < ITEM_DEV_BEFORE]
    last = dev["week"].max()
    tot = dev.groupby("item_no")["bottles"].sum().rename("dev_bottles").reset_index()
    top = tot.sort_values(["dev_bottles", "item_no"], ascending=[False, True]).head(n).reset_index(drop=True)
    pos = dev[(dev["bottles"] > 0) & dev["item_no"].isin(top["item_no"])]
    first = pos.groupby("item_no")["week"].min().rename("first_positive_week")
    npos = pos.groupby("item_no").size().rename("positive_weeks")
    out = top.merge(first, on="item_no", how="left").merge(npos, on="item_no", how="left")
    out["weeks_in_span"] = ((last - out["first_positive_week"]).dt.days // 7 + 1).astype(int)
    out["zero_week_share"] = 1.0 - out["positive_weeks"] / out["weeks_in_span"]
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


# ----------------------------------------------------------------------------------------------------- build
def _sha(path: Path) -> str:
    return D.sha256(path)


def build(fine_path: Path | None = None, out_dir: Path | None = None, groups_csv: Path | None = None, log=print) -> dict:
    """Write the monthly level tables, eligibility, the bottom panel and the weekly item table into out_dir
    (derived/monthly) and return the build report (development figures only)."""
    import pyarrow.parquet as pq
    out_dir = Path(out_dir or monthly_dir())
    fine_path = Path(fine_path or out_dir / "monthly_fine.parquet")
    mapping = load_group_map(groups_csv)
    t = pq.read_table(fine_path, columns=["month", "county_name", "category_code", "category_name", "store_no",
                                          "sales_dollars", "sales_bottles", "lines"])
    g = t.group_by(["month", "county_name", "category_code", "category_name", "store_no"], use_threads=False).aggregate(
        [("sales_dollars", "sum"), ("sales_bottles", "sum"), ("lines", "sum")]).to_pandas()
    g.columns = ["month", "county_name", "category_code", "category_name", "store_no", "sales_dollars", "sales_bottles", "lines"]
    g["month"] = pd.to_datetime(g["month"])
    del t
    cells, cstats = clean_fine(g, mapping)
    del g
    cat_group = cells.drop_duplicates("category").set_index("category")["group"].to_dict()
    tabs = level_tables(cells)
    tabs["category"]["group"] = tabs["category"]["category"].map(cat_group)
    el = {"total": eligibility(tabs["total"], []), "group": eligibility(tabs["group"], ["group"]),
          "category": eligibility(tabs["category"], ["category"]), "county": eligibility(tabs["county"], ["county"]),
          "category_county": eligibility(tabs["category_county"], ["category", "county"])}
    panel = bottom_panel(tabs["category_county"], el["category_county"], cat_group)
    for name, df in tabs.items():
        df.to_parquet(out_dir / f"monthly_{name}.parquet", index=False, compression="zstd")
    el["category_county"].to_parquet(out_dir / "eligibility_category_county.parquet", index=False, compression="zstd")
    panel.to_parquet(out_dir / "panel_bottom.parquet", index=False, compression="zstd")
    report = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tool": "forecast_worker.experiments.iowa_monthly build",
              "fine_table_sha256": _sha(fine_path), "category_groups_csv_sha256": _sha(groups_csv or GROUPS_CSV),
              "months": len(MONTHS), "first_month": str(MONTHS[0].date()), "last_month": str(MONTHS[-1].date()),
              "development_months": int((MONTHS <= DEV_END).sum()), "reserved_months": int((MONTHS > DEV_END).sum()),
              "cleaning": cstats, "levels": level_report(tabs, el, panel)}
    # weekly items (RQ3)
    wk = iowa_dir() / "derived/weekly_store_item.parquet"
    if wk.exists():
        items = weekly_items(wk)
        items.to_parquet(out_dir / "weekly_item_bottles.parquet", index=False, compression="zstd")
        top = top_items(items)
        top.to_csv(out_dir / "top300_items.csv", index=False, float_format="%.10g", lineterminator="\n")
        report["weekly_items"] = items_report(items, top, wk)
    report["profile_development"] = profile_development(tabs)
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2, default=_json) + "\n")
    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name not in ("SHA256SUMS", "monthly_fine.parquet"))
    (out_dir / "SHA256SUMS").write_text("".join(f"{_sha(p)}  {p.name}\n" for p in files) + f"{_sha(fine_path)}  monthly_fine.parquet\n")
    log(f"built {len(files)} files in {out_dir}")
    return report


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def level_report(tabs: dict[str, pd.DataFrame], el: dict[str, pd.DataFrame], panel: pd.DataFrame) -> dict:
    """Counts per level, eligible counts and the share of development revenue carried by eligible series."""
    dev = {k: development_only(v) for k, v in tabs.items()}
    total_rev = float(dev["total"]["revenue"].sum())
    out = {}
    for lvl in ("total", "group", "category", "county", "category_county"):
        e = el[lvl]
        row = {"series": int(len(e)), "eligible": int(e["eligible"].sum()), "ineligible": int((~e["eligible"]).sum())}
        if lvl == "category_county":
            keys = ["category", "county"]
            m = dev[lvl].merge(e[keys + ["eligible"]], on=keys)
            row["development_revenue_share_in_eligible"] = float(m.loc[m["eligible"], "revenue"].sum() / total_rev)
            row["development_revenue_share_in_ineligible"] = float(m.loc[~m["eligible"], "revenue"].sum() / total_rev)
            row["development_bottles_share_in_eligible"] = float(m.loc[m["eligible"], "bottles"].sum() / m["bottles"].sum())
        out[lvl] = row
    pdv = development_only(panel)
    rem = pdv[pdv["county"] == OTHER]
    out["panel"] = {"bottom_series": int(panel["unique_id"].nunique()),
                    "eligible_cell_series": int((panel["county"] != OTHER).groupby(panel["unique_id"]).first().sum()),
                    "remainder_series_one_per_category": int(panel.loc[panel["county"] == OTHER, "unique_id"].nunique()),
                    "development_revenue_share_in_remainder": float(rem["revenue"].sum() / total_rev),
                    "categories": int(panel["category"].nunique()), "counties_with_a_bottom_series": int(panel.loc[panel["county"] != OTHER, "county"].nunique()),
                    "categories_with_no_eligible_cell": int(panel.groupby("category")["county"].apply(lambda s: (s == OTHER).all()).sum())}
    eligible_cat = el["category"].set_index("category")["eligible"]
    out["category_level_note"] = {"categories_failing_the_same_rule": [str(c) for c in eligible_cat[~eligible_cat].index],
                                  "rule": "the thresholds apply to bottom series; upper-level counts are reported for information"}
    co = panel[panel["county"] != OTHER].groupby(["county", "month"], as_index=False)["revenue"].sum()
    true = tabs["county"][["county", "month", "revenue"]]
    cmp = development_only(co.merge(true, on=["county", "month"], suffixes=("_panel", "_true")))
    by_year = cmp.assign(y=cmp["month"].dt.year).groupby("y")[["revenue_panel", "revenue_true"]].sum()
    out["county_series_vs_true_county_total"] = {
        "development_revenue_in_panel_county_series_share_of_true": float(cmp["revenue_panel"].sum() / cmp["revenue_true"].sum()),
        "share_by_year": {int(y): float(r.revenue_panel / r.revenue_true) for y, r in by_year.iterrows()}}
    cat = development_only(tabs["category"])
    pos = cat[cat["revenue"] > 0]
    first, last = pos.groupby("category")["month"].min(), pos.groupby("category")["month"].max()
    dead = cat[cat["month"] >= LAST36[0]].groupby("category")["revenue"].apply(lambda s: int((s > 0).sum()) == 0)
    dead = dead[dead].index
    modal = last[last.isin(last[last < pd.Timestamp("2022-11-01")])].value_counts()
    out["category_taxonomy"] = {
        "categories_without_a_positive_month_in_the_last_36_development_months": int(len(dead)),
        "their_share_of_development_revenue": float(cat[cat["category"].isin(dead)]["revenue"].sum() / cat["revenue"].sum()),
        "categories_whose_last_positive_month_is_before_2017": int((last < pd.Timestamp("2017-01-01")).sum()),
        "most_common_last_positive_month_of_ended_categories": {"month": str(modal.index[0].date()), "categories": int(modal.iloc[0])},
        "categories_whose_first_positive_month_is_in_2016": int(((first >= pd.Timestamp("2016-01-01")) & (first < pd.Timestamp("2017-01-01"))).sum()),
        "most_common_first_positive_month_in_2016": (lambda f: {"month": str(f.index[0].date()), "categories": int(f.iloc[0])})(
            first[(first >= pd.Timestamp("2016-01-01")) & (first < pd.Timestamp("2017-01-01"))].value_counts()),
        "categories_present_from_the_first_month": int((first == MONTHS[0]).sum())}
    return out


def items_report(items: pd.DataFrame, top: pd.DataFrame, weekly_path: Path) -> dict:
    dev = items[items["week"] < ITEM_DEV_BEFORE]
    return {"weekly_table_sha256": _sha(weekly_path), "items_with_a_development_sale": int(dev["item_no"].nunique()),
            "development_weeks": int(dev["week"].nunique()), "first_week": str(dev["week"].min().date()),
            "last_development_week": str(dev["week"].max().date()),
            "top_items": int(len(top)), "top_dev_bottles_share_of_all_items": float(top["dev_bottles"].sum() / dev["bottles"].sum()),
            "top_dev_bottles_min": float(top["dev_bottles"].min()), "top_dev_bottles_max": float(top["dev_bottles"].max()),
            "zero_week_share": {q: float(top["zero_week_share"].quantile(p)) for q, p in
                                (("min", 0.0), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("max", 1.0))},
            "top_items_with_zero_week_share_over_50pct": int((top["zero_week_share"] > 0.5).sum()),
            "top_items_first_week_after_2022": int((top["first_positive_week"] >= pd.Timestamp("2022-01-01")).sum()),
            "note": "the week labelled 2025-10-27 spans into November and is counted as development by its label"}


def profile_development(tabs: dict[str, pd.DataFrame]) -> dict:
    """Development-only profile (<= 2025-10): annual totals, price per bottle, month-of-year shares, concentration,
    zero months. Descriptive only: no forecast, no model, no factor."""
    tot = development_only(tabs["total"]).copy()
    tot["year"] = tot["month"].dt.year
    ann = tot.groupby("year")[["revenue", "bottles"]].sum()
    full = ann.loc[[y for y in ann.index if y <= 2024]]
    share = tot[tot["year"] <= 2024].assign(m=lambda x: x["month"].dt.month).groupby("m")["revenue"].sum()
    out = {"development_months": int(len(tot)), "reserved_months_exist": int(len(tabs["total"]) - len(tot)),
           "annual_totals": {int(y): {"revenue": float(r.revenue), "bottles": float(r.bottles), "partial": bool(y == 2025)}
                             for y, r in ann.iterrows()},
           "revenue_per_bottle_by_year": {int(y): float(r.revenue / r.bottles) for y, r in ann.iterrows()},
           "full_year_revenue_growth_2012_to_2024_pct": float(100 * (full.loc[2024, "revenue"] / full.loc[2012, "revenue"] - 1)),
           "month_of_year_share_of_revenue_2012_2024_pct": {int(m): float(100 * v / share.sum()) for m, v in share.items()}}
    grp = development_only(tabs["group"]).groupby("group")["revenue"].sum()
    out["group_share_of_development_revenue_pct"] = {k: float(100 * v / grp.sum()) for k, v in grp.sort_values(ascending=False).items()}
    cty = development_only(tabs["county"]).groupby("county")["revenue"].sum().sort_values(ascending=False)
    out["county_concentration"] = {"counties": int(len(cty)), "top5_share_pct": float(100 * cty.head(5).sum() / cty.sum()),
                                   "top10_share_pct": float(100 * cty.head(10).sum() / cty.sum())}
    cat = development_only(tabs["category"]).groupby("category")["revenue"].sum().sort_values(ascending=False)
    out["category_concentration"] = {"categories": int(len(cat)), "top5_share_pct": float(100 * cat.head(5).sum() / cat.sum()),
                                     "top10_share_pct": float(100 * cat.head(10).sum() / cat.sum())}
    cc = development_only(tabs["category_county"])
    z = (cc.groupby(["category", "county"])["revenue"].apply(lambda s: float((s <= 0).mean())))
    out["category_county_cells"] = {"cells": int(len(z)), "median_zero_month_share": float(z.median()),
                                    "share_of_cells_with_zero_month_share_over_50pct": float((z > 0.5).mean())}
    return out


# --------------------------------------------------------------------------------------------------------- CLI
def make_groups_csv() -> pd.DataFrame:
    """Write the category-group CSV from the category names present in the fine table (names and years only)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t = pq.read_table(monthly_dir() / "monthly_fine.parquet", columns=["month", "category_name"])
    t = t.append_column("yr", pc.year(t["month"]))
    g = t.group_by("category_name").aggregate([("yr", "min"), ("yr", "max")]).to_pandas()
    g.columns = ["category_name", "first_year", "last_year"]
    return write_groups_csv(g)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Iowa monthly tables (C1); no forecasting")
    ap.add_argument("what", choices=["groups", "build"])
    a = ap.parse_args(argv)
    if a.what == "groups":
        print(make_groups_csv().groupby("group").size().to_string())
    else:
        r = build()
        print(json.dumps(r["levels"], indent=1, default=_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
