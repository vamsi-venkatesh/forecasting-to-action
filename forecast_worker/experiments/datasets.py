"""Thesis datasets: fixed sources, checksums, licences, loaders and RESERVED final periods.

Downloaded data lives OUTSIDE git under THESIS_DATA_DIR (default `thesis-data` in the working directory);
only URLs, SHA-256 checksums and loaders live here. Every loader verifies the checksum of every file it reads and
returns (panel, inputs) where panel has columns unique_id, ds, y, available_at (UTC) plus static hierarchy columns,
and inputs maps each file read to its sha256 (for the run manifest).

Reserved period: the last block of each dataset (see RESERVED_* below and docs/forecast/thesis/PROTOCOL.md). The
harness refuses any forecast whose target date falls in it unless run with --final.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return Path(os.environ.get("THESIS_DATA_DIR", "thesis-data"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked(path: Path, expected: str | None) -> str:
    if not Path(path).is_file():
        raise SystemExit(f"missing input {path}: download it first (see docs/forecast/thesis/PROTOCOL.md, Datasets)")
    got = sha256(path)
    if expected is not None and got != expected:
        raise SystemExit(f"checksum mismatch for {path}: expected {expected}, got {got}. Refusing to run on changed data.")
    return got


@dataclass(frozen=True)
class Dataset:
    id: str
    frequency: str                      # a forecast_worker.calendar name
    source_url: str
    licence: str
    files: dict[str, str]               # relative path (under data_dir unless absolute/repo) -> sha256
    reserved_periods: int               # length of the RESERVED final block, in periods
    reserved_start: str                 # first reserved period (date); asserted against the loaded data
    loader: Callable[..., tuple[pd.DataFrame, dict]]
    levels: tuple[tuple[str, tuple[str, ...]], ...] = ()   # hierarchy: (level name, grouping columns); () = none
    bottom: str = "series"
    note: str = ""
    default_subset: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- M4 monthly
M4_URL = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/"
M4_FILES = {"m4/raw/Monthly-train.csv": "63aaa56198b4a22279a2fec541f56921f3bed6d8e0f84e550206df9276f2e9b9",
            "m4/raw/Monthly-test.csv": "5e3538bf23b4a09f4078180c3e2b34859f0382e1c4f22564affc1797e8f3f48f",
            "m4/raw/M4-info.csv": "26a75cc9b9f65e351b39b0bdbb7e3464ac837df0baf541ab55abdd2ba1a14c88",
            # the 13,064 monthly IDs never used by the sealed calibration studies (calib-v5, 2026-10-22)
            "m4/dev-pool.json": "58a58eaa5aa06593f522bf2605bb59e0104ad6b7553b5851dbf446a765288ff0"}
M4_END = pd.Timestamp("2019-12-01")     # M4 dates are not reliable; every series is rebased to end here


def _read_wide(path: Path, ids: set[str] | None) -> dict[str, list[float]]:
    out = {}
    with Path(path).open(newline="") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            if ids is None or row[0] in ids:
                out[row[0]] = [float(x) for x in row[1:] if x != ""]
    return out


def m4_panel(train: Path, test: Path, ids: list[str] | None) -> pd.DataFrame:
    """Train + official test values, rebased to a common monthly grid ending at M4_END; one month publication lag."""
    want = set(ids) if ids is not None else None
    tr, te = _read_wide(train, want), _read_wide(test, want)
    frames = []
    for sid in sorted(tr):
        vals = tr[sid] + te[sid]
        ds = pd.date_range(end=M4_END, periods=len(vals), freq="MS")
        frames.append(pd.DataFrame({"unique_id": sid, "ds": ds, "y": np.asarray(vals, dtype=float)}))
    panel = pd.concat(frames, ignore_index=True)
    panel["available_at"] = (panel["ds"] + pd.offsets.MonthBegin()).dt.tz_localize("UTC")
    return panel


def load_m4_monthly(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    inputs = {str(root / k): checked(root / k, v) for k, v in M4_FILES.items()}
    pool = sorted(json.loads((root / "m4/dev-pool.json").read_text())["pool_minus_sealed"])
    n = subset.get("n_series")
    ids = sorted(random.Random(int(subset.get("seed", 20261112))).sample(pool, int(n))) if n else pool
    return m4_panel(root / "m4/raw/Monthly-train.csv", root / "m4/raw/Monthly-test.csv", ids), inputs


# ----------------------------------------------------------------------------------- German manufacturing
DE_FILE = "docs/forecast/example-files/70f76646d8b42447dde9e0683afaa05122291f272fa10a3031f829deacff27f7"


def load_de_manufacturing(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    path = REPO / DE_FILE
    inputs = {str(path): checked(path, DE_FILE.rsplit("/", 1)[-1])}
    df = pd.read_csv(path, dtype=str)
    panel = pd.DataFrame({"unique_id": df["series_id"], "ds": pd.to_datetime(df["period_start"]),
                          "y": pd.to_numeric(df["quantity"]), "available_at": pd.to_datetime(df["available_at"], utc=True)})
    return panel.sort_values(["unique_id", "ds"], ignore_index=True), inputs


# ------------------------------------------------------------------------------------------------------ M5
M5_URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
M5_FILES = {"m5/raw/m5.zip": "cc704ba15d6802f8262e6ec7d4c6041e4ad6366a94365e8c84f721e450eed774"}
M5_LEVELS = (("total", ()), ("state", ("state_id",)), ("store", ("store_id",)), ("category", ("cat_id",)),
             ("department", ("dept_id",)), ("state_category", ("state_id", "cat_id")),
             ("state_department", ("state_id", "dept_id")), ("store_category", ("store_id", "cat_id")),
             ("store_department", ("store_id", "dept_id")), ("item", ("item_id",)),
             ("state_item", ("state_id", "item_id")), ("item_store", ("item_id", "store_id")))
M5_STATIC = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def _m5_extract(root: Path, name: str) -> Path:
    target = root / "m5/extracted" / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(root / "m5/raw/m5.zip") as z:
            if name not in z.namelist():
                raise SystemExit(f"{name} is not in m5.zip")
            tmp = target.with_suffix(".part")
            with z.open(name) as src, tmp.open("wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            tmp.rename(target)
    return target


def load_m5(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    """Bottom level = item x store, daily unit sales d_1..d_1969 (train_evaluation + test_evaluation), leading zeros
    before a product's first sale removed (as datasetsforecast does). subset {"n_items": k, "seed": s}: k item_ids
    drawn with random.Random(s) from the sorted 3,049, kept in ALL 10 stores (so every hierarchy level exists)."""
    inputs = {str(root / k): checked(root / k, v) for k, v in M5_FILES.items()}
    cal = pd.read_csv(_m5_extract(root, "calendar.csv"), usecols=["date"], parse_dates=["date"])
    cal["d"] = "d_" + (np.arange(len(cal)) + 1).astype(str)     # this mirror has no `d` column: row k is day d_k
    train = pd.read_csv(_m5_extract(root, "sales_train_evaluation.csv"))
    test = pd.read_csv(_m5_extract(root, "sales_test_evaluation.csv"))
    wide = train.drop(columns="id", errors="ignore").merge(test.drop(columns="id", errors="ignore"), on=M5_STATIC, how="left")
    k = subset.get("n_items")
    if k:
        items = sorted(wide["item_id"].unique())
        keep = set(random.Random(int(subset.get("seed", 20261112))).sample(items, int(k)))
        wide = wide[wide["item_id"].isin(keep)]
    wide = wide.assign(unique_id=wide["item_id"] + "_" + wide["store_id"])
    days = [c for c in wide.columns if c.startswith("d_")]
    long = wide.melt(id_vars=["unique_id"] + M5_STATIC, value_vars=days, var_name="d", value_name="y")
    long = long.merge(cal, on="d").rename(columns={"date": "ds"}).drop(columns="d")
    long = long.sort_values(["unique_id", "ds"], ignore_index=True)
    started = long["y"].gt(0).groupby(long["unique_id"]).cummax()
    long = long[started].reset_index(drop=True)
    long["y"] = long["y"].astype(float)
    long["available_at"] = (long["ds"] + pd.Timedelta(days=1)).dt.tz_localize("UTC")   # next-day, no revisions
    for name in ("calendar.csv", "sales_train_evaluation.csv", "sales_test_evaluation.csv"):
        p = root / "m5/extracted" / name
        inputs[str(p)] = sha256(p)
    return long, inputs


M5_LEVELS_1_9 = M5_LEVELS[:9]


def m5_wide(root: Path, subset: dict) -> tuple[pd.DataFrame, list[str], pd.DataFrame, dict]:
    """The wide item x store sales table d_1..d_1969 (train_evaluation + test_evaluation), the day columns, the
    calendar (date per d_k) and the input hashes; subset as `load_m5`."""
    inputs = {str(root / k): checked(root / k, v) for k, v in M5_FILES.items()}
    cal = pd.read_csv(_m5_extract(root, "calendar.csv"), usecols=["date"], parse_dates=["date"])
    cal["d"] = "d_" + (np.arange(len(cal)) + 1).astype(str)
    train = pd.read_csv(_m5_extract(root, "sales_train_evaluation.csv"))
    test = pd.read_csv(_m5_extract(root, "sales_test_evaluation.csv"))
    wide = train.drop(columns="id", errors="ignore").merge(test.drop(columns="id", errors="ignore"), on=M5_STATIC, how="left")
    k = subset.get("n_items")
    if k:
        items = sorted(wide["item_id"].unique())
        keep = set(random.Random(int(subset.get("seed", 20261112))).sample(items, int(k)))
        wide = wide[wide["item_id"].isin(keep)]
    days = [c for c in wide.columns if c.startswith("d_")]
    for name in ("calendar.csv", "sales_train_evaluation.csv", "sales_test_evaluation.csv"):
        p = root / "m5/extracted" / name
        inputs[str(p)] = sha256(p)
    return wide.reset_index(drop=True), days, cal, inputs


def load_m5_levels(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    """M5 levels 1-9 only (PROTOCOL §18.1): the item x store series summed in WIDE form (memory: one float table,
    not the 47-million-row long panel) to total, state, store, category, department, state x category,
    state x department, store x category, store x department = 154 nodes for the full set. unique_id =
    "<level>/<key>" exactly as `harness.aggregate` labels them; column `level`. Leading zeros of a node (days before
    any of its items sold) removed, the rule `load_m5` applies to items; available next day, no revisions."""
    wide, days, cal, inputs = m5_wide(root, subset)
    dates = pd.to_datetime(cal.set_index("d").loc[days, "date"].to_numpy())
    parts = []
    for name, cols in M5_LEVELS_1_9:
        if cols:
            g = wide.groupby(list(cols), sort=True)[days].sum()
            labels = ["/".join(map(str, k if isinstance(k, tuple) else (k,))) for k in g.index]
        else:
            g = wide[days].sum().to_frame().T
            labels = ["total"]
        vals = g.to_numpy(dtype=float)
        for lab, row in zip(labels, vals):
            first = int(np.argmax(row > 0)) if (row > 0).any() else len(row)
            parts.append(pd.DataFrame({"unique_id": f"{name}/{lab}", "level": name, "ds": dates[first:], "y": row[first:]}))
    long = pd.concat(parts, ignore_index=True).sort_values(["unique_id", "ds"], ignore_index=True)
    long["available_at"] = (long["ds"] + pd.Timedelta(days=1)).dt.tz_localize("UTC")
    return long, inputs


def m5_prices(root: Path) -> pd.DataFrame:
    """Weekly sell prices per item x store (wm_yr_wk); exogenous input for later packages, not used in P0 runs."""
    return pd.read_csv(_m5_extract(root, "sell_prices.csv"))


# ------------------------------------------------------------------------------- US retail (ALFRED, P2)
def load_us_retail(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    """Census advance monthly retail sales (NSA), 13 series, from cached ALFRED vintages (package P2). The panel holds
    each month's FINAL (latest) value, used for scoring, with available_at = its FIRST release (+2 days, fred.py rule).
    Models read the target as published at each cutoff from the vintages themselves (experiments/rq1.py)."""
    from . import rq1_data as RD
    from .rq1_sources import SOURCES
    vint, inputs = RD.load_alfred("us_retail_alfred", SOURCES["us_retail_alfred"]["files"])
    fin, fr = RD.latest(vint), RD.first_release(vint)
    panel = fin[["indicator_id", "period", "value"]].merge(fr[["indicator_id", "period", "available_at"]], on=["indicator_id", "period"])
    panel = panel.rename(columns={"indicator_id": "unique_id", "period": "ds", "value": "y"})
    # months whose first ALFRED row is the series' FIRST stored vintage were back-filled when ALFRED storage began
    # (2013-05-13 for the components): that date is not their publication date, so they carry no available_at and are
    # left out of the harness's lag measurement (baseline.required_gap). The models never use this column.
    first_vintage = panel.groupby("unique_id")["available_at"].transform("min")
    panel["available_at"] = panel["available_at"].where(panel["available_at"] > first_vintage)
    return panel.sort_values(["unique_id", "ds"], ignore_index=True), inputs



# --------------------------------------------------------------------- Iowa liquor sales, monthly (package C1)
IOWA_URL = "https://data.iowa.gov/Sales-Distribution/Iowa-Liquor-Sales/m3tr-qhgy"
IOWA_FILES = {"derived/monthly/panel_bottom.parquet": "ade59e2830012e7a54d7401eed7bc39956f4c4d49a1dd0647f0d5c5ff87f7b38",
              "docs/forecast/thesis/iowa/category_groups.csv": "5653e25872fad714d60c3ab349de52573be4ab15d8aaffb576df29620fdfeded"}
IOWA_RESERVED_START = "2025-11-01"      # fixed here; a config cannot change it. 12 months: 2025-11 .. 2026-10
IOWA_LEVELS = (("total", ()), ("group", ("group",)), ("category", ("category",)), ("county", ("county",)),
               ("category_county", ("category", "county")))


def iowa_available_at(ds: pd.Series) -> pd.Series:
    """A month's sales are known 10 days after the month ends (protocol section 2)."""
    return (pd.to_datetime(ds) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10)).dt.tz_localize("UTC")


def load_iowa_monthly(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    """Iowa liquor sales as a wholesaler's ledger, monthly. Bottom series = category x county cells that passed the
    eligibility rule (>= 60 months of history before the reserved block, positive in >= 90 % of the last 36 development
    months) plus one remainder series (category, OTHER) per category, so every level adds up exactly. Panel columns:
    unique_id, ds, y, available_at (month end + 10 days, UTC), group, category, county. subset: {"target": "revenue" |
    "bottles"} (default revenue); {"n_categories": k, "seed": s} keeps k categories drawn with random.Random(s) from the
    sorted category names, with all their counties (laptop option). The panel INCLUDES the reserved months, as every
    loader does; the harness removes them unless --final. Use iowa_monthly.development_only for any other reading."""
    from . import iowa_monthly as IM
    base = IM.iowa_dir()
    inputs = {}
    for rel, digest in IOWA_FILES.items():
        path = (REPO if rel.startswith("docs/") else base) / rel
        inputs[str(path)] = checked(path, digest)
    target = subset.get("target", "revenue")
    if target not in ("revenue", "bottles"):
        raise SystemExit(f"iowa_monthly target must be revenue or bottles, not {target!r}")
    df = pd.read_parquet(base / "derived/monthly/panel_bottom.parquet")
    k = subset.get("n_categories")
    if k:
        cats = sorted(df["category"].unique())
        keep = set(random.Random(int(subset.get("seed", 20261115))).sample(cats, int(k)))
        df = df[df["category"].isin(keep)]
    panel = pd.DataFrame({"unique_id": df["unique_id"], "ds": pd.to_datetime(df["month"]), "y": df[target].astype(float),
                          "group": df["group"], "category": df["category"], "county": df["county"]})
    panel["available_at"] = iowa_available_at(panel["ds"])
    first_reserved = panel["ds"].max() - pd.offsets.MonthBegin(11)
    if first_reserved != pd.Timestamp(IOWA_RESERVED_START) or pd.Timestamp(IOWA_RESERVED_START) != IM.RESERVED_START:
        raise SystemExit(f"iowa_monthly: the reserved rule gives {first_reserved.date()} but the definition says {IOWA_RESERVED_START}")
    return panel.sort_values(["unique_id", "ds"], ignore_index=True), inputs

# ------------------------------------------------------------------------------------- synthetic (tests)
def load_synthetic(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    """Deterministic monthly data for tests: 4 bottom series in 2 groups, Jan 2010 - Dec 2019."""
    rng = np.random.default_rng(int(subset.get("seed", 7)))
    ds = pd.date_range("2010-01-01", "2019-12-01", freq="MS")
    rows = []
    for g in ("A", "B"):
        for j in (1, 2):
            base = 100 + 20 * j + (10 if g == "B" else 0)
            y = base + 15 * np.sin(2 * np.pi * np.arange(len(ds)) / 12) + np.arange(len(ds)) * 0.3 + rng.normal(0, 4, len(ds))
            rows.append(pd.DataFrame({"unique_id": f"{g}{j}", "group": g, "ds": ds, "y": np.round(y, 3)}))
    panel = pd.concat(rows, ignore_index=True)
    panel["available_at"] = (panel["ds"] + pd.offsets.MonthBegin()).dt.tz_localize("UTC")
    return panel, {}


# ------------------------------------------------------------------- GEFCom2012 load track (P16, PROTOCOL §21)
def load_gefcom2012_load(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    """Daily load sums of the 18 zones for the harness checks; the hourly data are read by the kind itself
    (experiments/load_temp_data.py, experiments/rq1_load_temp.py)."""
    from . import load_temp_data as LT
    return LT.daily_panel(root, subset)


DATASETS: dict[str, Dataset] = {d.id: d for d in (
    Dataset("m4_monthly", "monthly", M4_URL,
            "No licence file in the Mcompetitions/M4-methods repository (GitHub API: none). Published by the M4 "
            "organisers for research use (Makridakis et al. 2020, IJF 36(1)); cite the paper. Unverified beyond that.",
            M4_FILES, 18, "2018-07-01", load_m4_monthly,
            note="RESERVED = the official M4 18-month test block of every series (rebased dates 2018-07..2019-12). "
                 "Sample drawn only from the dev pool (sealed calibration IDs excluded). The dev pool's test values "
                 "were already read once in Oct 2026 development (Monthly-test-DEV-ONLY.csv).",
            default_subset={"n_series": 1000, "seed": 20261112}),
    Dataset("de_manufacturing", "monthly",
            "https://ec.europa.eu/eurostat/databrowser/view/sts_intv_m/ (Germany, NETTUR, NSA, I21, C10-C33)",
            "Eurostat: re-use permitted with acknowledgement of the source (Commission Decision 2011/833/EU; "
            "Eurostat copyright notice). File is the product's in-repo copy, sha256 70f76646...",
            {DE_FILE: DE_FILE.rsplit("/", 1)[-1]}, 12, "2025-09-01", load_de_manufacturing,
            note="24 divisions, Jan 2000 - Aug 2026, latest published values (no target vintages); available two "
                 "months after period start. Index values are not additive: no hierarchy. The last 24 months were "
                 "scored by product evaluations in Oct 2026, so the RESERVED block is not unseen."),
    Dataset("m5", "daily", M5_URL,
            "No licence file in the Nixtla/m5-forecasts mirror (GitHub API: none); data originate from the Kaggle "
            "M5 Forecasting - Accuracy competition and its rules. datasetsforecast (loader reference) is MIT. "
            "Terms for thesis use NOT verified: confirm before publishing derived data.",
            M5_FILES, 28, "2016-05-23", load_m5, levels=M5_LEVELS, bottom="item_store",
            note="RESERVED = the official M5 evaluation horizon d_1942-d_1969 (2016-05-23..2016-06-19). Full set: "
                 "30,490 bottom series; laptop subset: n_items=100 (seed 20261112) in all 10 stores = 1,000 bottom.",
            default_subset={"n_items": 100, "seed": 20261112}),
    Dataset("m5_levels", "daily", M5_URL,
            "As m5 (same files, same checksums).",
            M5_FILES, 28, "2016-05-23", load_m5_levels, bottom="m5_level_node",
            note="M5 levels 1-9 (154 nodes for the full set), summed from all 30,490 item x store series (PROTOCOL "
                 "§18.1). RESERVED as m5: d_1942-d_1969 (2016-05-23..2016-06-19)."),
    Dataset("us_retail_alfred", "monthly", "https://api.stlouisfed.org/fred/series/observations (ALFRED vintages, output_type=1)",
            "FRED/ALFRED: source-specific rights (Census Bureau data are US public domain); St. Louis Fed API terms of use "
            "https://fred.stlouisfed.org/docs/api/terms_of_use.html",
            {}, 12, "2025-10-01", load_us_retail,
            note="13 NSA advance retail series 1992-01..2026-09 (vintages retrieved 2026-11-13; components have vintages only "
                 "from 2013-05-13, RSAFSNA from 2001-06-13). RESERVED = last 12 reference months 2025-10..2026-09."),
    Dataset("iowa_monthly", "monthly", IOWA_URL,
            "Iowa Department of Revenue, Alcohol Operations Bureau, via data.iowa.gov: CC BY 4.0 (attribution required).",
            IOWA_FILES, 12, IOWA_RESERVED_START, load_iowa_monthly, levels=IOWA_LEVELS, bottom="category_county",
            note="Sales by the Iowa state warehouse to licensed stores as a wholesaler's ledger, monthly 2012-01..2026-10, "
                 "target revenue (or bottles). RESERVED = 2025-11..2026-10 (12 months). Chosen 2026-11-14 after four datasets "
                 "had been evaluated; weekly store x item forecasts for 2026-08-31..2026-10-25 were scored on 2026-11-15 "
                 "(scale benchmark), so the reserved block is not tuned on but not unseen at store level. Protocol: "
                 "docs/forecast/thesis/PROTOCOL_IOWA.md.",
            default_subset={}),
    Dataset("gefcom2012_load", "daily",
            "https://www.dropbox.com/s/epj9b57eivn79j7/GEFCom2012.zip (link on "
            "https://blog.drhongtao.com/2016/07/gefcom2012-load-forecasting-data.html)",
            "Not stated on the pages read. Academic use with citation: Hong, Pinson, Fan (2014), Global Energy "
            "Forecasting Competition 2012, Int. J. Forecasting 30(2), 357-363. Raw data not redistributed, not in git, "
            "not in the product.",
            {}, 8, "2008-06-30", load_gefcom2012_load, bottom="zone",
            note="GEFCom2012 load track with solutions merged: 18 zones (2 and 7 left out as copies of zone 3), hourly "
                 "2004-01-01..2008-06-29 complete; 11 temperature stations. Files and sha256 in "
                 "experiments/load_temp_data.FILES. RESERVED = 2008-06-30 (partial day) .. 2008-07-07 (the "
                 "competition's forecast week): never used by P16. Development data only (PROTOCOL §21)."),
    Dataset("synthetic_monthly", "monthly", "generated", "test data, no licence", {}, 12, "2019-01-01",
            load_synthetic, levels=(("total", ()), ("group", ("group",)), ("series", ("unique_id",))),
            note="for tests only"),
)}

# The ALFRED-vintage US retail set is specified, not loaded, in P0: see PROTOCOL.md "US retail with ALFRED vintages".
ALFRED_RETAIL_SPEC = {
    "id": "us_retail_alfred", "frequency": "monthly", "series": ["RSXFSN", "RSAFSNA"],          # not seasonally adjusted; IDs to confirm in ALFRED before use
    "source": "https://alfred.stlouisfed.org/ via forecast_worker.fred (api.stlouisfed.org/fred/series/observations, "
              "output_type=1, realtime_start=1776-07-04)",
    "status": "loaded in P2 as dataset us_retail_alfred (2026-11-13); see PROTOCOL §1.4", "reserved_periods": 12,
}


def resolve(dataset_id: str) -> Dataset:
    if dataset_id not in DATASETS:
        raise SystemExit(f"unknown dataset {dataset_id!r}; known: {', '.join(sorted(DATASETS))}")
    return DATASETS[dataset_id]
