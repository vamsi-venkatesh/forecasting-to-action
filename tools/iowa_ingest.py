#!/usr/bin/env python
"""Iowa Liquor Sales: ingest the yearly raw zips into one weekly store x item table (step I2, no forecasting).

Reads `iowa_liquor_sales_<year>_*.zip` part by part (never a whole year of raw text at once), drops whole-row exact
duplicates once per year, keeps 11 columns, aggregates to ISO week (Monday start, labelled by the Monday date) x
store_no x item_no and writes a parquet table, an item attribute table and `ingest_report.json` (all counts + sha256).

Design: docs/forecast/IOWA_BENCHMARK.md. Stdlib + pandas + numpy (+ pyarrow for the parquet writer) only.

Rules fixed in the plan (not tunable here):
  * ids (store_no, item_no) are strings; only surrounding whitespace is stripped (leading zeros stay);
  * a CSV row is an exact duplicate when all 23 parsed fields are identical (two 64-bit row hashes = 128 bit);
    a 2016 JSON row when the parsed record (all fields, JSON types included) is identical;
  * rows with an unparseable date, a missing store, a missing item or a missing / non-finite sales_bottles are dropped
    and counted; zero and negative sales_bottles lines are kept and counted;
  * the incomplete week starting 2026-10-26 is dropped; a week with no line is simply absent (zero is implied).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import resource
import subprocess
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["invoice_id", "ordered_on", "store_no", "store_name", "store_address", "store_city", "store_zip_code",
           "county_fips_code", "county_name", "category_code", "category_name", "vendor_number", "vendor_name", "item_no",
           "im_desc", "pack", "bottle_volume_ml", "state_bottle_cost", "state_bottle_retail", "sales_bottles",
           "sales_dollars", "sales_liters", "sales_gallons"]
KEEP = ["ordered_on", "store_no", "item_no", "category_code", "vendor_number", "pack", "bottle_volume_ml",
        "state_bottle_retail", "sales_bottles", "sales_dollars", "sales_liters"]
NUMERIC = ["pack", "bottle_volume_ml", "state_bottle_retail", "sales_bottles", "sales_dollars", "sales_liters"]
INCOMPLETE_WEEK = "2026-10-26"
WEEKLY_NAME = "weekly_store_item.parquet"
ITEMS_NAME = "item_attributes.parquet"
KEY_HASH_1, KEY_HASH_2 = "0123456789abcdef", "fedcba9876543210"
STORE_BITS, ITEM_BITS = 16, 24                      # packed key = week_num << 40 | store << 24 | item (per-year aggregation)
EPOCH_MONDAY_DAYS = 4                               # 1970-01-05 is the first Monday: days-since-epoch of a Monday = 4 (mod 7)


# ----------------------------------------------------------------------------------------------------------------- helpers
def monday_days(days: np.ndarray) -> np.ndarray:
    """Days since 1970-01-01 of the Monday of the ISO week containing each day (1970-01-01 was a Thursday)."""
    d = np.asarray(days, dtype=np.int64)
    return d - ((d + 3) % 7)


def week_num(mon_days: np.ndarray) -> np.ndarray:
    return (np.asarray(mon_days, dtype=np.int64) - EPOCH_MONDAY_DAYS) // 7


def date_to_days(s: str) -> int:
    return int((np.datetime64(s, "D") - np.datetime64("1970-01-01", "D")).astype(np.int64))


def days_to_date(d: int) -> str:
    return str(np.datetime64(int(d), "D"))


def peak_rss_mb() -> float:
    """Peak resident set size of this process so far, MB (macOS reports bytes, Linux kilobytes)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == "darwin" else r / 1024, 1)


def fsum(a: np.ndarray, block: int = 1_000_000) -> float:
    """Exactly-rounded sum of a float array without building a Python list of the whole array."""
    return math.fsum(math.fsum(a[i:i + block].tolist()) for i in range(0, len(a), block))


def sha256_file(path: Path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                return h.hexdigest()
            h.update(b)


class Dicts:
    """Global string -> int32 code dictionaries (insertion order); remapped to sorted order only at the very end."""

    def __init__(self) -> None:
        self.store: dict[str, int] = {}
        self.item: dict[str, int] = {}
        self.cat: dict[str, int] = {}
        self.vendor: dict[str, int] = {}


def _codes(stripped: pd.Series, d: dict[str, int]) -> np.ndarray:
    codes, uniq = pd.factorize(stripped, sort=False)
    m = np.empty(len(uniq), dtype=np.int64)
    for i, u in enumerate(uniq):
        if u == "":
            m[i] = -1
        else:
            c = d.get(u)
            if c is None:
                c = len(d)
                d[u] = c
            m[i] = c
    return m[codes]


def _compact(df: pd.DataFrame, h1: np.ndarray, h2: np.ndarray, ctx: Dicts) -> dict[str, np.ndarray]:
    """Turn a frame of the 11 KEEP columns (all strings) into compact numpy columns. One code path for CSV and JSON."""
    s = {c: df[c].astype(str).str.strip() for c in KEEP}
    d = pd.to_datetime(s["ordered_on"].str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    ok = d.notna().to_numpy()
    days = np.zeros(len(df), dtype=np.int64)
    if ok.any():
        days[ok] = d[ok].to_numpy().astype("datetime64[D]").astype(np.int64)
    out = {"h1": h1, "h2": h2, "days": days, "date_ok": ok,
           "store": _codes(s["store_no"], ctx.store), "item": _codes(s["item_no"], ctx.item),
           "cat": _codes(s["category_code"], ctx.cat), "vendor": _codes(s["vendor_number"], ctx.vendor)}
    for c in NUMERIC:
        out[c] = pd.to_numeric(s[c], errors="coerce").to_numpy(dtype=np.float64)
        out[c + "_empty"] = (s[c] == "").to_numpy()
    return out


def _csv_chunks(zf: zipfile.ZipFile, name: str, chunksize: int):
    with zf.open(name) as fh:
        reader = pd.read_csv(fh, dtype=str, keep_default_na=False, na_filter=False, chunksize=chunksize,
                             encoding="utf-8")
        first = True
        for chunk in reader:
            if first:
                if list(chunk.columns) != COLUMNS:
                    raise ValueError(f"{name}: header differs from the 23 expected columns: {list(chunk.columns)}")
                first = False
            yield chunk


def _json_batches(zf: zipfile.ZipFile, name: str, chunksize: int, field_stats: dict):
    """Yield (records, bad_lines) in batches; field_stats collects absent / null / empty / type counts per column."""
    recs: list[dict] = []
    with zf.open(name) as raw:
        for line in io.TextIOWrapper(raw, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise ValueError("not an object")
            except ValueError:
                field_stats["unparseable_lines"] += 1
                field_stats["lines"] += 1
                continue
            field_stats["lines"] += 1
            for k in rec:
                if k not in COLUMNS:
                    field_stats["unexpected_keys"][k] += 1
            for c in COLUMNS:
                v = rec.get(c, _ABSENT)
                if v is _ABSENT:
                    field_stats["absent"][c] += 1
                elif v is None:
                    field_stats["null"][c] += 1
                elif isinstance(v, str):
                    field_stats["types"][f"{c}:str"] += 1
                    if v.strip() == "":
                        field_stats["empty"][c] += 1
                else:
                    field_stats["types"][f"{c}:{type(v).__name__}"] += 1
            recs.append(rec)
            if len(recs) >= chunksize:
                yield recs
                recs = []
    if recs:
        yield recs


_ABSENT = object()


def _json_frame(recs: list[dict]) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """KEEP columns as strings, plus the two 64-bit hashes of the canonical record, plus a hash of the type-normalised record."""
    cols: dict[str, list[str]] = {c: [] for c in KEEP}
    h1 = np.empty(len(recs), dtype=np.uint64)
    h2 = np.empty(len(recs), dtype=np.uint64)
    hn = np.empty(len(recs), dtype=np.uint64)
    for i, rec in enumerate(recs):
        digest = hashlib.blake2b(json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(),
                                 digest_size=16).digest()
        h1[i] = int.from_bytes(digest[:8], "little")
        h2[i] = int.from_bytes(digest[8:], "little")
        norm = json.dumps([(k, "" if v is None else str(v).strip()) for k, v in sorted(rec.items())],
                          separators=(",", ":"), ensure_ascii=False)
        hn[i] = int.from_bytes(hashlib.blake2b(norm.encode(), digest_size=8).digest(), "little")
        for c in KEEP:
            v = rec.get(c)
            if v is None:
                cols[c].append("")
            elif isinstance(v, str):
                cols[c].append(v)
            elif isinstance(v, float) and v.is_integer() and c in ("store_no", "item_no", "category_code", "vendor_number"):
                cols[c].append(str(int(v)))
            else:
                cols[c].append(str(v))
    return pd.DataFrame(cols), h1, h2, hn


# ----------------------------------------------------------------------------------------------------------- one year
def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def ingest_year(zip_path: Path, year: int, ctx: Dicts, chunksize: int = 250_000) -> tuple[dict, dict]:
    """Read one yearly zip. Returns (aggregates, stats). aggregates: weekly arrays + item attribute rows of the kept rows."""
    t0 = time.time()
    parts: list[dict[str, np.ndarray]] = []
    hn_all: list[np.ndarray] = []
    rows_read = 0
    kind = "json_lines" if "json" in zip_path.name.lower() else "csv"
    jstats = {"lines": 0, "unparseable_lines": 0, "absent": Counter(), "null": Counter(), "empty": Counter(),
              "types": Counter(), "unexpected_keys": Counter()}
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if not n.endswith("/"))
        for name in names:
            if kind == "csv":
                for chunk in _csv_chunks(zf, name, chunksize):
                    rows_read += len(chunk)
                    h1 = pd.util.hash_pandas_object(chunk, index=False, hash_key=KEY_HASH_1).to_numpy()
                    h2 = pd.util.hash_pandas_object(chunk, index=False, hash_key=KEY_HASH_2).to_numpy()
                    parts.append(_compact(chunk[KEEP], h1, h2, ctx))
            else:
                for recs in _json_batches(zf, name, min(chunksize, 100_000), jstats):
                    rows_read += len(recs)
                    frame, h1, h2, hn = _json_frame(recs)
                    hn_all.append(hn)
                    parts.append(_compact(frame, h1, h2, ctx))
    if kind == "json_lines":
        rows_read_lines = jstats["lines"]
        # unparseable lines produce no record; they are counted in rows_read but cannot be kept
        rows_read = rows_read_lines
    a = _concat(parts)
    parts.clear()
    n_parsed = len(a["h1"])
    dup = pd.DataFrame({"a": a["h1"], "b": a["h2"]}).duplicated().to_numpy()
    n_dup = int(dup.sum())
    stats: dict = {"format": kind, "files": names, "rows_read": int(rows_read), "duplicates_dropped": n_dup}
    if kind == "json_lines":
        hn = np.concatenate(hn_all)
        stats["unparseable_lines"] = jstats["unparseable_lines"]
        stats["duplicates_if_types_normalised"] = int(pd.Series(hn).duplicated().sum())
        stats["field_audit"] = {
            "absent_by_column": {c: int(jstats["absent"][c]) for c in COLUMNS if jstats["absent"][c]},
            "null_by_column": {c: int(jstats["null"][c]) for c in COLUMNS if jstats["null"][c]},
            "empty_string_by_column": {c: int(jstats["empty"][c]) for c in COLUMNS if jstats["empty"][c]},
            "value_types_by_column": {k: int(v) for k, v in sorted(jstats["types"].items())},
            "unexpected_keys": dict(jstats["unexpected_keys"])}
    keep_rows = ~dup
    a.pop("h1"), a.pop("h2")
    a = {k: v[keep_rows] for k, v in a.items()}
    n = len(a["days"])
    stats["rows_distinct"] = int(n + jstats["unparseable_lines"]) if kind == "json_lines" else int(n)
    stats["rows_parsed_distinct"] = int(n)

    bottles = a["sales_bottles"]
    bottles_finite = np.isfinite(bottles)
    bad_date = ~a["date_ok"]
    miss_store = a["store"] < 0
    miss_item = a["item"] < 0
    stats["dropped_unparseable_date"] = int(bad_date.sum())
    stats["dropped_missing_store"] = int(miss_store.sum())
    stats["dropped_missing_item"] = int(miss_item.sum())
    stats["dropped_missing_bottles"] = int((~bottles_finite).sum())
    stats["dropped_missing_bottles_empty_field"] = int(a["sales_bottles_empty"].sum())
    stats["dropped_missing_bottles_unparseable_nonempty"] = int(((~bottles_finite) & ~a["sales_bottles_empty"]).sum())
    kept = a["date_ok"] & ~miss_store & ~miss_item & bottles_finite
    stats["dropped_total_rows"] = int((~kept).sum()) + (jstats["unparseable_lines"] if kind == "json_lines" else 0)
    stats["rows_kept"] = int(kept.sum())
    if a["date_ok"].any():
        stats["min_date"] = days_to_date(a["days"][a["date_ok"]].min())
        stats["max_date"] = days_to_date(a["days"][a["date_ok"]].max())
    else:
        stats["min_date"] = stats["max_date"] = None
    yrs = (a["days"][a["date_ok"]].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970)
    stats["rows_with_date_outside_file_year"] = int((yrs != year).sum())
    k = {key: v[kept] for key, v in a.items()}
    del a
    nk = len(k["days"])
    kb = k["sales_bottles"]
    stats["negative_bottle_lines_kept"] = int((kb < 0).sum())
    stats["zero_bottle_lines_kept"] = int((kb == 0).sum())
    stats["kept_missing_other_fields"] = {
        c: int((~np.isfinite(k[c])).sum()) for c in ("sales_dollars", "sales_liters", "pack", "bottle_volume_ml",
                                                      "state_bottle_retail")}
    stats["kept_missing_other_fields"]["category_code"] = int((k["cat"] < 0).sum())
    stats["kept_missing_other_fields"]["vendor_number"] = int((k["vendor"] < 0).sum())
    stats["kept_bottles_sum"] = fsum(kb)

    # ---- weekly aggregation of the kept rows
    mon = monday_days(k["days"])
    wn = week_num(mon)
    if nk and (wn.min() < 0 or wn.max() >= 1 << 20):
        raise ValueError(f"{year}: week number out of range {wn.min()}..{wn.max()}")
    if len(ctx.store) >= 1 << STORE_BITS or len(ctx.item) >= 1 << ITEM_BITS:
        raise ValueError("store/item dictionary outgrew the packed key")
    key = (wn << 40) | (k["store"] << ITEM_BITS) | k["item"]
    uk, inv = np.unique(key, return_inverse=True)
    w = {"bottles": np.bincount(inv, weights=kb, minlength=len(uk)),
         "dollars": np.bincount(inv, weights=np.nan_to_num(k["sales_dollars"]), minlength=len(uk)),
         "liters": np.bincount(inv, weights=np.nan_to_num(k["sales_liters"]), minlength=len(uk)),
         "lines": np.bincount(inv, minlength=len(uk))}
    agg = {"week": (uk >> 40).astype(np.int16), "store": ((uk >> ITEM_BITS) & ((1 << STORE_BITS) - 1)).astype(np.int16),
           "item": (uk & ((1 << ITEM_BITS) - 1)).astype(np.int32), **w, "lines": w["lines"].astype(np.int32)}
    stats["weekly_rows_before_cross_year_merge"] = int(len(uk))
    stats["weekly_bottles_sum"] = fsum(agg["bottles"])
    stats["weekly_bottles_equal_kept_sum"] = stats["weekly_bottles_sum"] == stats["kept_bottles_sum"]
    stats["weekly_lines_sum"] = int(agg["lines"].sum())

    # ---- item attributes: last kept line (by date) of every item in the year
    order = np.lexsort((k["days"], k["item"]))
    it_sorted = k["item"][order]
    last = np.r_[it_sorted[1:] != it_sorted[:-1], True] if nk else np.zeros(0, bool)
    sel = order[last]
    items = {c: k[c][sel] for c in ("item", "days", "cat", "vendor", "pack", "bottle_volume_ml", "state_bottle_retail")}
    stats["seconds"] = round(time.time() - t0, 1)
    return {"weekly": agg, "items": items}, stats


# ---------------------------------------------------------------------------------------------------------------- build
def _sorted_remap(d: dict[str, int]) -> tuple[list[str], np.ndarray]:
    """Dictionary strings in sorted order and an array old_code -> rank in that order."""
    strings = list(d.keys())
    order = sorted(range(len(strings)), key=strings.__getitem__)
    rank = np.empty(len(strings), dtype=np.int64)
    rank[order] = np.arange(len(strings))
    return [strings[i] for i in order], rank


def build(raw_dir: Path, out_dir: Path, years: list[int] | None = None, chunksize: int = 250_000,
          incomplete_week: str | None = INCOMPLETE_WEEK, verify_raw_sha: bool = True, log=print) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    t_start = time.time()
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = {}
    for p in sorted(raw_dir.glob("iowa_liquor_sales_*.zip")):
        m = re.match(r"iowa_liquor_sales_(\d{4})_", p.name)
        if m and (years is None or int(m.group(1)) in years):
            zips[int(m.group(1))] = p
    if not zips:
        raise FileNotFoundError(f"no yearly zips in {raw_dir}")
    raw_sha: dict[str, str] = {}
    sha_ok: dict[str, bool | None] = {}
    if verify_raw_sha:
        sums = {}
        sf = raw_dir / "SHA256SUMS"
        if sf.exists():
            for line in sf.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    sums[parts[-1].lstrip("*")] = parts[0]
        for y, p in zips.items():
            raw_sha[p.name] = sha256_file(p)
            sha_ok[p.name] = (raw_sha[p.name] == sums[p.name]) if p.name in sums else None
        log(f"raw sha256 checked: {sum(1 for v in sha_ok.values() if v)} match, "
            f"{sum(1 for v in sha_ok.values() if v is False)} differ, {sum(1 for v in sha_ok.values() if v is None)} not listed")

    ctx = Dicts()
    rss: dict[str, float] = {}
    year_stats: dict[str, dict] = {}
    spill = out_dir / "_spill"                           # per-year weekly arrays, on disk, so memory stays flat
    spill.mkdir(exist_ok=True)
    spilled: list[str] = []
    item_parts: list[dict] = []
    for y, p in zips.items():
        res, st = ingest_year(p, y, ctx, chunksize)
        year_stats[str(y)] = st
        st["peak_rss_mb_after_year"] = rss[str(y)] = peak_rss_mb()
        for k, v in res["weekly"].items():
            np.save(spill / f"{y}_{k}.npy", v)
        spilled.append(str(y))
        item_parts.append(res["items"])
        del res
        log(f"{y}: read {st['rows_read']:,} dup {st['duplicates_dropped']:,} kept {st['rows_kept']:,} "
            f"weekly {st['weekly_rows_before_cross_year_merge']:,} sum_ok={st['weekly_bottles_equal_kept_sum']} {st['seconds']}s")

    # ---- merge years, remap ids to sorted order, aggregate weeks that straddle two files
    store_sorted, store_rank = _sorted_remap(ctx.store)
    item_sorted, item_rank = _sorted_remap(ctx.item)
    def load_col(name: str) -> np.ndarray:
        return np.concatenate([np.load(spill / f"{y}_{name}.npy") for y in spilled])

    W = {k: load_col(k) for k in ("week", "store", "item")}
    W["store"] = store_rank[W["store"]].astype(np.int16)
    W["item"] = item_rank[W["item"]].astype(np.int32)
    key = (W["store"].astype(np.int64) << 44) | (W["item"].astype(np.int64) << 20) | W["week"].astype(np.int64)
    del W["store"], W["item"], W["week"]
    order = np.argsort(key, kind="stable")
    key = key[order]
    # weeks that straddle two yearly files appear twice with the same key: they are adjacent after the sort
    start = np.r_[True, key[1:] != key[:-1]] if len(key) else np.zeros(0, bool)
    idx = np.flatnonzero(start)
    F = {"week": (key[idx] & ((1 << 20) - 1)).astype(np.int16), "item": ((key[idx] >> 20) & ((1 << 24) - 1)).astype(np.int32),
         "store": (key[idx] >> 44).astype(np.int16)}
    del key, start
    for name in ("bottles", "dollars", "liters", "lines"):
        col = load_col(name)[order]
        F[name] = np.add.reduceat(col, idx) if len(idx) else col
    del W, order, idx
    for f in spill.glob("*.npy"):
        f.unlink()
    spill.rmdir()
    F["lines"] = F["lines"].astype(np.int32)
    rss["after_merge_and_sort"] = peak_rss_mb()
    week_days = F["week"].astype(np.int64) * 7 + EPOCH_MONDAY_DAYS

    totals = {"rows_read": sum(s["rows_read"] for s in year_stats.values()),
              "duplicates_dropped": sum(s["duplicates_dropped"] for s in year_stats.values()),
              "rows_kept": sum(s["rows_kept"] for s in year_stats.values()),
              "kept_bottles_sum": math.fsum(s["kept_bottles_sum"] for s in year_stats.values()),
              "kept_lines_sum_from_weekly": int(F["lines"].sum())}
    totals["weekly_rows_all_weeks"] = int(len(week_days))

    # ---- drop the incomplete week
    dropped_week = None
    if incomplete_week:
        d0 = date_to_days(incomplete_week)
        if d0 % 7 != EPOCH_MONDAY_DAYS:
            raise ValueError(f"{incomplete_week} is not a Monday")
        if len(week_days) and week_days.max() > d0:
            raise ValueError(f"data beyond the incomplete week: max week {days_to_date(int(week_days.max()))}")
        m = week_days == d0
        dropped_week = {"week": incomplete_week, "weekly_rows": int(m.sum()), "lines": int(F["lines"][m].sum()),
                        "bottles": fsum(F["bottles"][m])}
        F = {k: v[~m] for k, v in F.items()}
        week_days = week_days[~m]
    totals["dropped_incomplete_week"] = dropped_week

    bsum = fsum(F["bottles"])
    totals["weekly_table_bottles_sum"] = bsum
    totals["weekly_table_plus_dropped_week_equals_kept_sum"] = (
        bsum + (dropped_week["bottles"] if dropped_week else 0.0)) == totals["kept_bottles_sum"]
    totals["weekly_table_plus_dropped_week_minus_kept_sum"] = bsum + (dropped_week["bottles"] if dropped_week else 0.0) - totals["kept_bottles_sum"]
    totals["weekly_table_lines_sum"] = int(F["lines"].sum())
    totals["lines_check_equal_kept_rows"] = (totals["weekly_table_lines_sum"] + (dropped_week["lines"] if dropped_week else 0)
                                             == totals["rows_kept"])

    # ---- write the weekly table (sorted by store_no, item_no, week; plain string ids)
    store_arr = pa.array(store_sorted, type=pa.string())
    item_arr = pa.array(item_sorted, type=pa.string())
    weekly_path = out_dir / WEEKLY_NAME
    schema = pa.schema([("week", pa.date32()), ("store_no", pa.string()), ("item_no", pa.string()),
                        ("bottles", pa.float64()), ("dollars", pa.float64()), ("liters", pa.float64()),
                        ("lines", pa.int32())])
    n = len(week_days)
    step = 2_000_000
    with pq.ParquetWriter(weekly_path, schema, compression="zstd") as wr:
        for i in range(0, n, step):
            s = slice(i, min(n, i + step))
            wr.write_table(pa.table({
                "week": pa.array(week_days[s].astype(np.int32), type=pa.date32()),
                "store_no": store_arr.take(pa.array(F["store"][s])),
                "item_no": item_arr.take(pa.array(F["item"][s])),
                "bottles": F["bottles"][s], "dollars": F["dollars"][s], "liters": F["liters"][s],
                "lines": F["lines"][s].astype(np.int32)}, schema=schema))
    weekly_info = {"rows": int(n), "stores": len(store_sorted), "items": len(item_sorted),
                   "first_week": days_to_date(int(week_days.min())) if n else None,
                   "last_week": days_to_date(int(week_days.max())) if n else None,
                   "columns": [f.name for f in schema], "sorted_by": ["store_no", "item_no", "week"],
                   "note": "bottles/dollars/liters are raw weekly sums (negative weeks are NOT clipped here); "
                           "a week with no line is absent (zero implied)"}
    del F
    rss["after_weekly_parquet_write"] = peak_rss_mb()

    # ---- item attribute table (latest kept line of every item, across years)
    I = {k: np.concatenate([p[k] for p in item_parts]) for k in item_parts[0]}
    item_parts.clear()
    order = np.lexsort((I["days"], I["item"]))
    srt = I["item"][order]
    last = np.r_[srt[1:] != srt[:-1], True] if len(srt) else np.zeros(0, bool)
    sel = order[last]
    cat_names = {v: k for k, v in ctx.cat.items()}
    ven_names = {v: k for k, v in ctx.vendor.items()}
    item_names = {v: k for k, v in ctx.item.items()}
    it = pd.DataFrame({
        "item_no": [item_names[int(i)] for i in I["item"][sel]],
        "last_line_date": pd.to_datetime(I["days"][sel].astype("datetime64[D]")),
        "category_code": [cat_names.get(int(c)) for c in I["cat"][sel]],
        "vendor_number": [ven_names.get(int(c)) for c in I["vendor"][sel]],
        "pack": I["pack"][sel], "bottle_volume_ml": I["bottle_volume_ml"][sel],
        "state_bottle_retail": I["state_bottle_retail"][sel]}).sort_values("item_no").reset_index(drop=True)
    items_path = out_dir / ITEMS_NAME
    it.to_parquet(items_path, index=False, compression="zstd")

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": "tools/iowa_ingest.py",
        "git_commit": _git_head(),
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                     "pyarrow": pa.__version__},
        "raw_dir": str(raw_dir),
        "raw_zip_sha256": raw_sha, "raw_zip_sha256_matches_SHA256SUMS": sha_ok,
        "rules": {"duplicate": "csv: all 23 parsed string fields identical (two 64-bit hashes); json: parsed record identical "
                               "(all fields, JSON types included); first occurrence kept; once per year",
                  "ids": "strings, whitespace stripped only", "week": "ISO week, Monday start, labelled by the Monday date",
                  "dropped_incomplete_week": incomplete_week, "kept_columns": KEEP},
        "years": year_stats, "totals": totals, "weekly_table": weekly_info, "item_table": {"rows": int(len(it))},
        "seconds_total": round(time.time() - t_start, 1), "peak_rss_mb_by_stage": {**rss, "final": peak_rss_mb()},
        "outputs": {WEEKLY_NAME: {"bytes": weekly_path.stat().st_size, "sha256": sha256_file(weekly_path)},
                    ITEMS_NAME: {"bytes": items_path.stat().st_size, "sha256": sha256_file(items_path)}},
    }
    rp = out_dir / "ingest_report.json"
    rp.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    (out_dir / "SHA256SUMS").write_text("".join(
        f"{sha256_file(out_dir / f)}  {f}\n" for f in (WEEKLY_NAME, ITEMS_NAME, "ingest_report.json")))
    log(f"weekly rows {n:,}, stores {len(store_sorted):,}, items {len(item_sorted):,}, {report['seconds_total']}s")
    return report


# ------------------------------------------------------------------------------------------------ monthly (C1)
MONTHLY_NAME = "monthly_fine.parquet"
MONTHLY_REPORT = "monthly_ingest_report.json"
MONTH_KEYS = ["month", "county_name", "category_code", "category_name", "store_no", "item_no"]
WITHHOLD_FROM_YEAR = 2025      # the reserved block starts 2025-11: money and liter sums of 2025 and 2026 are not written (flags only)


class MDicts(Dicts):
    def __init__(self) -> None:
        super().__init__()
        self.county: dict[str, int] = {}
        self.catname: dict[str, int] = {}


def norm_text(s: pd.Series) -> pd.Series:
    """Upper-case, trimmed, inner whitespace collapsed. Empty stays empty (a missing value)."""
    return s.astype(str).str.upper().str.strip().str.replace(r"\s+", " ", regex=True)


def month_index(days: np.ndarray) -> np.ndarray:
    """Months since 1970-01 of each day count."""
    return np.asarray(days, dtype=np.int64).astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)


def ingest_year_monthly(zip_path: Path, year: int, ctx: MDicts, chunksize: int = 250_000) -> tuple[pd.DataFrame, dict, dict]:
    """Same read, duplicate and keep rules as `ingest_year`; aggregates the kept rows to calendar month x county x
    category (code, name) x store x item, plus per-ISO-week totals for a reconciliation against the weekly table.
    Returns (monthly frame with integer codes, per-week totals, stats)."""
    parts: list[dict[str, np.ndarray]] = []
    kind = "json_lines" if "json" in zip_path.name.lower() else "csv"
    jstats = {"lines": 0, "unparseable_lines": 0, "absent": Counter(), "null": Counter(), "empty": Counter(),
              "types": Counter(), "unexpected_keys": Counter()}

    def extras(county: pd.Series, catname: pd.Series) -> dict[str, np.ndarray]:
        return {"county": _codes(norm_text(county), ctx.county), "catname": _codes(norm_text(catname), ctx.catname)}

    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(n for n in zf.namelist() if not n.endswith("/")):
            if kind == "csv":
                for chunk in _csv_chunks(zf, name, chunksize):
                    h1 = pd.util.hash_pandas_object(chunk, index=False, hash_key=KEY_HASH_1).to_numpy()
                    h2 = pd.util.hash_pandas_object(chunk, index=False, hash_key=KEY_HASH_2).to_numpy()
                    c = _compact(chunk[KEEP], h1, h2, ctx)
                    c.update(extras(chunk["county_name"], chunk["category_name"]))
                    parts.append(c)
            else:
                for recs in _json_batches(zf, name, min(chunksize, 100_000), jstats):
                    frame, h1, h2, _hn = _json_frame(recs)
                    c = _compact(frame, h1, h2, ctx)
                    c.update(extras(pd.Series([r.get("county_name") or "" for r in recs]),
                                    pd.Series([r.get("category_name") or "" for r in recs])))
                    parts.append(c)
    a = _concat(parts)
    parts.clear()
    n_parsed = len(a["h1"])
    dup = pd.DataFrame({"a": a["h1"], "b": a["h2"]}).duplicated().to_numpy()
    a.pop("h1"), a.pop("h2")
    kept = a["date_ok"] & (a["store"] >= 0) & (a["item"] >= 0) & np.isfinite(a["sales_bottles"]) & ~dup
    k = {key: v[kept] for key, v in a.items()}
    del a
    bott, doll, lit = k["sales_bottles"], np.nan_to_num(k["sales_dollars"]), np.nan_to_num(k["sales_liters"])
    stats = {"format": kind, "rows_parsed": int(n_parsed), "duplicates_dropped": int(dup.sum()), "rows_kept": int(kept.sum()),
             "kept_bottles_sum": fsum(bott), "kept_dollars_sum": fsum(doll), "kept_liters_sum": fsum(lit),
             "rows_missing_county": int((k["county"] < 0).sum()), "rows_missing_category_name": int((k["catname"] < 0).sum()),
             "rows_missing_category_code": int((k["cat"] < 0).sum()),
             "rows_missing_both_category": int(((k["cat"] < 0) & (k["catname"] < 0)).sum()),
             "rows_missing_dollars": int((~np.isfinite(k["sales_dollars"])).sum())}
    if kind == "json_lines":
        stats["unparseable_lines"] = jstats["unparseable_lines"]
    mon = month_index(k["days"])
    wk = week_num(monday_days(k["days"]))
    frame = pd.DataFrame({"month": mon, "county": k["county"], "cat": k["cat"], "catname": k["catname"],
                          "store": k["store"], "item": k["item"], "bottles": bott, "dollars": doll, "liters": lit,
                          "lines": np.ones(len(mon), dtype=np.int64)})
    g = frame.groupby(["month", "county", "cat", "catname", "store", "item"], sort=False, as_index=False).sum()
    wdf = pd.DataFrame({"week": wk, "bottles": bott, "dollars": doll, "lines": np.ones(len(wk), dtype=np.int64)})
    weekly = wdf.groupby("week").sum()
    stats["monthly_rows"] = int(len(g))
    return g, weekly, stats


def build_monthly(raw_dir: Path, out_dir: Path, years: list[int] | None = None, chunksize: int = 250_000, log=print) -> dict:
    """Monthly fine table (month x county x category x store x item) straight from the raw zips, reconciled against the
    existing ingest_report.json (bottles and lines per year, exactly) and the weekly parquet (per-week bottles, lines
    and dollars). Writes `monthly_fine.parquet` and `monthly_ingest_report.json` into out_dir."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = {}
    for p in sorted(raw_dir.glob("iowa_liquor_sales_*.zip")):
        m = re.match(r"iowa_liquor_sales_(\d{4})_", p.name)
        if m and (years is None or int(m.group(1)) in years):
            zips[int(m.group(1))] = p
    ctx = MDicts()
    frames, weeks, ystats = [], [], {}
    for y, p in zips.items():
        g, w, st = ingest_year_monthly(p, y, ctx, chunksize)
        frames.append(g)
        weeks.append(w)
        ystats[str(y)] = st
        log(f"{y}: kept {st['rows_kept']:,} monthly rows {st['monthly_rows']:,}")
    big = pd.concat(frames, ignore_index=True)
    frames.clear()
    big = big.groupby(["month", "county", "cat", "catname", "store", "item"], sort=True, as_index=False).sum()
    def names(d: dict[str, int]) -> np.ndarray:
        arr = np.empty(len(d) + 1, dtype=object)
        arr[-1] = ""                                  # code -1 (missing) indexes the last slot
        for s, i in d.items():
            arr[i] = s
        return arr
    month_dt = pd.to_datetime(big["month"].to_numpy().astype("datetime64[M]"))
    out = pd.DataFrame({
        "month": month_dt,
        "county_name": names(ctx.county)[big["county"].to_numpy()],
        "category_code": names(ctx.cat)[big["cat"].to_numpy()],
        "category_name": names(ctx.catname)[big["catname"].to_numpy()],
        "store_no": names(ctx.store)[big["store"].to_numpy()],
        "item_no": names(ctx.item)[big["item"].to_numpy()],
        "sales_dollars": big["dollars"].to_numpy(), "sales_bottles": big["bottles"].to_numpy(),
        "sales_liters": big["liters"].to_numpy(), "lines": big["lines"].to_numpy().astype(np.int64)})
    path = out_dir / MONTHLY_NAME
    out.to_parquet(path, index=False, compression="zstd")
    # reconciliation
    ing = json.loads((out_dir.parent / "ingest_report.json").read_text()) if (out_dir.parent / "ingest_report.json").exists() else None
    per_year, ok = {}, True
    for y, st in ystats.items():
        row = {"rows_kept": st["rows_kept"], "bottles": st["kept_bottles_sum"], "dollars": st["kept_dollars_sum"],
               "duplicates_dropped": st["duplicates_dropped"]}
        if int(y) >= WITHHOLD_FROM_YEAR:                  # years that contain reserved months: equality flags only
            row["bottles"] = row["dollars"] = None
            row["note"] = "bottles and dollars withheld (year contains reserved months); equality to the ingest report is recorded below"
        if ing and y in ing["years"]:
            r = ing["years"][y]
            row["ingest_rows_kept"], row["ingest_bottles"], row["ingest_duplicates"] = r["rows_kept"], r["kept_bottles_sum"], r["duplicates_dropped"]
            row["rows_equal"] = row["rows_kept"] == r["rows_kept"]
            row["bottles_equal_exact"] = st["kept_bottles_sum"] == r["kept_bottles_sum"]
            row["duplicates_equal"] = row["duplicates_dropped"] == r["duplicates_dropped"]
            ok &= row["rows_equal"] and row["bottles_equal_exact"] and row["duplicates_equal"]
        per_year[y] = row
    # per-week check against the weekly parquet (which holds weeks up to 2026-10-19; the 2026-10-26 week was dropped there)
    wk = pd.concat(weeks).groupby(level=0).sum()
    wpath = out_dir.parent / WEEKLY_NAME
    weekcheck = None
    if wpath.exists():
        wt = pd.read_parquet(wpath, columns=["week", "bottles", "dollars", "lines"])
        wt["wn"] = ((pd.to_datetime(wt["week"]).to_numpy().astype("datetime64[D]").astype(np.int64)) - EPOCH_MONDAY_DAYS) // 7
        ws = wt.groupby("wn")[["bottles", "dollars", "lines"]].sum()
        both = wk.join(ws, how="inner", lsuffix="_m", rsuffix="_w")
        only_m = wk.index.difference(ws.index)
        weekcheck = {"weeks_compared": int(len(both)), "weeks_only_in_monthly": [days_to_date(int(i) * 7 + EPOCH_MONDAY_DAYS) for i in only_m],
                     "weeks_only_in_weekly": int(len(ws.index.difference(wk.index))),
                     "max_abs_bottles_diff": float((both["bottles_m"] - both["bottles_w"]).abs().max()),
                     "max_abs_lines_diff": int((both["lines_m"] - both["lines_w"]).abs().max()),
                     "max_abs_dollars_diff": float((both["dollars_m"] - both["dollars_w"]).abs().max()),
                     "note": "dollar totals are not written (the compared weeks include reserved months)"}
    report = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tool": "tools/iowa_ingest.py --monthly",
              "git_commit": _git_head(), "rules": {"month": "calendar month of ordered_on", "duplicates": "as the weekly ingest (whole row, once per year)",
                                                   "kept": "valid date, store, item and finite sales_bottles (as the weekly ingest)",
                                                   "text": "county_name and category_name upper-cased, trimmed, inner whitespace collapsed; dollars/liters missing = 0",
                                                   "keys": MONTH_KEYS},
              "years": {y: ({k: (None if k in ("kept_dollars_sum", "kept_liters_sum", "kept_bottles_sum") and int(y) >= WITHHOLD_FROM_YEAR else v)
                             for k, v in st.items()}) for y, st in ystats.items()}, "reconciliation_per_year": per_year, "all_years_equal_to_ingest_report": bool(ok),
              "weekly_check": weekcheck, "rows": int(len(out)), "months": int(out["month"].nunique()),
              "first_month": str(out["month"].min().date()), "last_month": str(out["month"].max().date()),
              "totals": {"lines": int(out["lines"].sum()), "note": "bottle, dollar and liter totals over all months are not written (reserved block)"},
              "output": {MONTHLY_NAME: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}},
              "seconds": round(time.time() - t0, 1), "peak_rss_mb": peak_rss_mb()}
    (out_dir / MONTHLY_REPORT).write_text(json.dumps(report, indent=2) + "\n")
    log(f"monthly rows {len(out):,}; equal to ingest report: {ok}; {report['seconds']}s")
    return report


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", default="data/iowa-liquor/raw")
    ap.add_argument("--out-dir", default="data/iowa-liquor/derived")
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--chunksize", type=int, default=250_000)
    ap.add_argument("--skip-raw-sha", action="store_true")
    ap.add_argument("--monthly", action="store_true", help="write the monthly fine table (C1) into <out-dir>/monthly instead of the weekly one")
    a = ap.parse_args(argv)
    if a.monthly:
        build_monthly(Path(a.raw_dir), Path(a.out_dir) / "monthly", a.years, a.chunksize)
        return 0
    build(Path(a.raw_dir), Path(a.out_dir), a.years, a.chunksize, verify_raw_sha=not a.skip_raw_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
