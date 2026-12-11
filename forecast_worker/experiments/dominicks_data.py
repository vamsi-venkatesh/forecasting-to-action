"""P11 data (PROTOCOL.md section 16.1): Dominick's Finer Foods, six categories. Download once, then cache only.

Source: Kilts Center for Marketing, University of Chicago Booth School of Business,
https://www.chicagobooth.edu/research/kilts/research-data/dominicks (free, no login). Academic research use only;
the Kilts Center must be acknowledged. Raw files live under THESIS_DATA_DIR/dominicks_20261119/raw/ with one
manifest.json (URL, retrieval time, sha256, size, licence text). git holds only the checksums below (never the data);
`load_category` re-hashes every file it reads and refuses a changed file. The movement zips are read in place
(no unzip on disk).
"""
from __future__ import annotations

import hashlib
import json
import ssl
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets as D

ROOT = "dominicks_20261119"
BASE = "https://www.chicagobooth.edu/-/media/enterprise/centers/kilts/datasets/dominicks-dataset/"
PAGE = "https://www.chicagobooth.edu/research/kilts/research-data/dominicks"
CATEGORIES = ("che", "sna", "sdr", "bjc", "ana", "fre")
CAT_NAMES = {"che": "cheese", "sna": "snack crackers", "sdr": "soft drinks", "bjc": "bottled juice",
             "ana": "analgesics", "fre": "frozen entrees"}
LICENCE = ("These data are for academic research purposes only. Users must acknowledge in their working papers "
           "and/or publications the Kilts Center for Marketing at the University of Chicago Booth School of Business. "
           f"(text of {PAGE}, read 2026-11-19)")


def remote_files() -> dict[str, str]:
    """local name -> URL (the links on the source page; the analgesics movement zip is wana_csv.zip)."""
    f = {"dominicks-manual-and-codebook_kiltscenter.pdf": BASE + "dominicks-manual-and-codebook_kiltscenter.pdf"}
    for c in CATEGORIES:
        mz = "wana_csv.zip" if c == "ana" else f"w{c}.zip"
        f[f"w{c}_csv.zip"] = BASE + "movement_csv-files/" + mz
        f[f"upc{c}.csv"] = BASE + f"upc_csv-files/upc{c}.csv"
    return f


# sha256 of every raw file (relative to THESIS_DATA_DIR/dominicks_20261119/), from the download of 2026-11-19
# 22:20-22:32 UTC (manifest.json beside the files holds URL, time, size and licence).
FILES: dict[str, str] = {
    "raw/dominicks-manual-and-codebook_kiltscenter.pdf": "d8dc133bfe402a213bd0aebf0fe4511e938634b3e954a5057692b34735d25700",
    "raw/upcana.csv": "4d9fa4839d398e56f33b8fecc973a9b2834e40aae9dc3873427fa793248846b8",
    "raw/upcbjc.csv": "8f5fb0c24cc03e69379c249620688d9a66535b2dfdbe1c1a3ed00f2472b52e33",
    "raw/upcche.csv": "318363a838f773f99c0397f1789e67f681e21c13b0929e34a3c0be982d6523ff",
    "raw/upcfre.csv": "b55acd3618c385173011ba959769b1637da99ee93ee6b24559d0d7d3822e57d9",
    "raw/upcsdr.csv": "f505c8c341d9ed29f186bbb203d7849ddfec5f2f9b41e3501de4565bbffcc277",
    "raw/upcsna.csv": "5ce04b56bfd5c9c71d7e3e0f799acc4fcd7253326ae3c8443bd307e0b9518f12",
    "raw/wana_csv.zip": "c05413f62d60ae2db997589c1c00e41f195c2af1d8a0e6e6015c920679a0b7af",
    "raw/wbjc_csv.zip": "67a5feffd941f2abd53aa70e4c560f09523a3c9ddb4396ef50f1691233fe4d7b",
    "raw/wche_csv.zip": "9eed85e4af7425aaa94799659646999730ea1ba4339856ff6a4c3b38e09041d2",
    "raw/wfre_csv.zip": "090791a2c2131df1ce5d2e5cc0ac9be122a57c306a5f7827141895e2c3f5d70f",
    "raw/wsdr_csv.zip": "0926fb3534a4b77758f331f94d5db81ae1e2dafd650277bab85669c86921f087",
    "raw/wsna_csv.zip": "9a1d3f078efa12625ef9b4b3c9d4482aa643634a7740d83d0a8f56222a1d5be6",
}


def root() -> Path:
    return D.data_dir() / ROOT


def fetch(pause: float = 5.0) -> dict:
    """Network. One file at a time, a pause between files; writes raw/ and manifest.json. Treats files as data."""
    import certifi
    import shutil
    out = root() / "raw"
    out.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context(cafile=certifi.where())
    man = {"source_page": PAGE, "licence": LICENCE, "files": {}}
    for name, url in remote_files().items():
        free = shutil.disk_usage(out).free
        if free < 10 * 1024 ** 3 + 200 * 1024 ** 2:
            raise SystemExit(f"stopped: free disk {free / 1024 ** 3:.1f} GB would fall below 10 GB")
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        req = urllib.request.Request(url, headers={"User-Agent": "thesis-research-client/1.0"})
        with urllib.request.urlopen(req, timeout=600, context=ctx) as r:
            raw = r.read()
        (out / name).write_bytes(raw)
        man["files"][f"raw/{name}"] = {"url": url, "retrieved_utc": stamp, "bytes": len(raw),
                                       "sha256": hashlib.sha256(raw).hexdigest()}
        print(name, len(raw), flush=True)
        time.sleep(pause)
    (root() / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return man


# ------------------------------------------------------------------------------------------------ weeks
# Manual, "Week Decode table": week 1 = 09/14/89 - 09/20/89; all 400 listed weeks start exactly 7 days apart
# (checked against the table text on 2026-11-19), so week w starts on 1989-09-14 + 7 (w - 1) days (a Thursday).
WEEK1 = pd.Timestamp("1989-09-14")


def week_start(w) -> pd.Series | pd.Timestamp:
    return WEEK1 + pd.to_timedelta((np.asarray(w) - 1) * 7, unit="D") if np.ndim(w) else WEEK1 + pd.Timedelta(days=7 * (int(w) - 1))


def first_week_starting_in(year: int, month: int) -> int:
    d = pd.Timestamp(year=year, month=month, day=1)
    return int(np.ceil((d - WEEK1).days / 7)) + 1


# ------------------------------------------------------------------------------------------------ load
MOVE_COLS = ["UPC", "STORE", "WEEK", "MOVE", "QTY", "PRICE", "SALE", "PROFIT", "OK"]
DEAL_CODES = ("B", "C", "S")          # manual: B bonus buy, C coupon, S simple price reduction


def checked_files(cat: str) -> dict:
    if not FILES:
        raise SystemExit("dominicks: no recorded checksums (download first)")
    base = root()
    return {str(base / rel): D.checked(base / rel, FILES[rel]) for rel in (f"raw/w{cat}_csv.zip", f"raw/upc{cat}.csv")}


def read_movement(cat: str) -> pd.DataFrame:
    """The movement CSV inside the category zip, columns of the manual (upper case in the CSV files)."""
    p = root() / "raw" / f"w{cat}_csv.zip"
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise SystemExit(f"{p}: expected one CSV, found {names}")
        with z.open(names[0]) as fh:
            df = pd.read_csv(fh, usecols=lambda c: c.upper() in MOVE_COLS, dtype={"SALE": str}, low_memory=False)
    df.columns = [c.upper() for c in df.columns]
    return df


def read_upc(cat: str) -> pd.DataFrame:
    df = pd.read_csv(root() / "raw" / f"upc{cat}.csv", encoding="latin-1")
    df.columns = [c.upper() for c in df.columns]
    return df


def clean(mv: pd.DataFrame, min_stores: int = 3, factor: float = 5.0) -> tuple[pd.DataFrame, dict]:
    """PROTOCOL 16.1. Rows with OK = 0 dropped (manual: 1 valid, 0 trash). Units = MOVE (items, not bundles);
    unit price = PRICE / QTY (PRICE is the bundle price). A row whose unit price is not positive, or is above
    `factor` x or below 1/`factor` x the item's median unit price across stores that week (only when at least
    `min_stores` stores have a price), counts as price not recorded (reading of the protocol's wording); such
    prices and rows without one take the store's last good price. deal = SALE in B/C/S; deal_B/C/S its codes."""
    rep = {"rows_raw": int(len(mv))}
    d = mv[mv.OK == 1].copy()
    rep["rows_ok"] = int(len(d))
    d = d.drop_duplicates(["UPC", "STORE", "WEEK"], keep="first")
    rep["rows_after_duplicates"] = int(len(d))
    d["unit_price"] = np.where((d.QTY > 0) & (d.PRICE > 0), d.PRICE / d.QTY.where(d.QTY > 0), np.nan)
    # PROTOCOL 16.5 (added afterwards): the row's own recorded unit price, before the outlier rule and before the
    # last-good-price fill (the outlier rule reads every store's price of the week, so the chain price and the
    # in-between diagnostic use this column instead)
    d["unit_price_rec"] = d["unit_price"]
    med = d.groupby(["UPC", "WEEK"]).unit_price.transform("median")
    nst = d.groupby(["UPC", "WEEK"]).unit_price.transform("count")
    bad = (nst >= min_stores) & ((d.unit_price > factor * med) | (d.unit_price < med / factor))
    rep["prices_not_positive"] = int(d.unit_price.isna().sum())
    rep["prices_outlier"] = int(bad.sum())
    d.loc[bad, "unit_price"] = np.nan
    d = d.sort_values(["UPC", "STORE", "WEEK"], kind="mergesort")
    d["unit_price"] = d.groupby(["UPC", "STORE"]).unit_price.ffill()
    sale = d.SALE.fillna("").astype(str).str.strip().str.upper()
    rep["sale_codes"] = {k: int(v) for k, v in sale.value_counts().items()}
    d["deal"] = sale.isin(DEAL_CODES).astype(float)
    for c in DEAL_CODES:
        d[f"deal_{c}"] = (sale == c).astype(float)
    d = d.rename(columns={"UPC": "upc", "STORE": "store", "WEEK": "week", "MOVE": "move"})
    return d[["upc", "store", "week", "move", "unit_price", "unit_price_rec", "deal"] + [f"deal_{c}" for c in DEAL_CODES]].reset_index(drop=True), rep


def load_category(cat: str) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """(clean movement rows, UPC table, cleaning report, inputs {path: sha256})."""
    inputs = checked_files(cat)
    mv, rep = clean(read_movement(cat))
    return mv, read_upc(cat), rep, inputs


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["fetch"]:
        print(json.dumps(fetch(), indent=1))
