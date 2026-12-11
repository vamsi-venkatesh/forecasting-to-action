"""GEFCom2012 load track (PROTOCOL.md §21.2, P16): hourly load of 20 zones and hourly temperature of 11 stations,
2004-01-01 to 2008-06-30, with the competition's solution files merged in.

Raw files live OUTSIDE git under THESIS_DATA_DIR/gefcom2012_load_20261121/ (downloaded and checksummed by the author;
manifest.json there). Nothing here downloads. Every file read is checked against the SHA-256 below.

Layout returned by `load_all`: one row per calendar day from 2004-01-01 to 2008-07-07 (`days`), 24 hourly columns
(h1 = the hour ending 01:00, as in the files):
  load[zone]   float array (days x 24), NaN where no value exists (history and solution merged)
  temp         float array (11 stations x days x 24), degrees F, NaN where no value exists
  holidays     the US federal holiday dates exactly as listed in Holiday_List.csv (observed dates)
Load_history.csv has 8 empty weeks (the competition's backcast weeks) and is empty after 2008-06-30 hour 6;
Load_solution.csv fills the 8 weeks and 2008-07-01..07 (zone 21 = the sum of zones, not used). temperature_history.csv
ends 2008-06-30 hour 6; temperature_solution.csv runs 2008-06-30 hour 7 to 2008-07-07 hour 24.

Run `python -m forecast_worker.experiments.load_temp_data` for the datasheet figures (JSON on stdout).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets as D

FOLDER = "gefcom2012_load_20261121"
SUB = "extracted/GEFCOM2012_Data/Load"
FILES = {   # sha256 as in the author's manifest.json of 2026-11-21
    "Holiday_List.csv": "ba3eea0f9483cee6f060a9b9782aa1e9e407705333bbfacc0471b69482fc2964",
    "Load_history.csv": "a9bfbc68d49f2cfe271eeba1357b759e226649ec459ae9fb109e178f3a60f8c5",
    "Load_solution.csv": "7b47ca0c05cea60e538628a843249a5ca5da3b5718b1babc4281eff758f06255",
    "temperature_history.csv": "19f4d0c315114cd6dc9dcb3fb175b0034287fd2062142caa1bdd89c7707b2c59",
    "temperature_solution.csv": "3e3976ad742767eb8cf494dbd2486851fcd6c46e2c7c81f7cefe31ed786932c9",
}
FIRST_DAY = pd.Timestamp("2004-01-01")
LAST_DAY = pd.Timestamp("2008-07-07")          # last day of the solution week
DEV_LAST = pd.Timestamp("2008-06-29")          # last day with a complete load and temperature history (§21.5)
RESERVED_START = "2008-06-30"                  # 2008-06-30 (partial) .. 2008-07-07: never used by P16
ALL_ZONES = tuple(range(1, 21))
COPIES = (2, 7)                                # left out as copies of zone 3 (§21.2)
ZONES = tuple(z for z in ALL_ZONES if z not in COPIES)
STATIONS = tuple(range(1, 12))
HOURS = [f"h{i}" for i in range(1, 25)]


def folder(root: Path | None = None) -> Path:
    return Path(root or D.data_dir()) / FOLDER


def _path(root: Path | None, name: str) -> Path:
    return folder(root) / SUB / name


def inputs_checked(root: Path | None = None) -> dict:
    """{path: sha256} of every raw file; refuses on a missing or changed file."""
    return {str(_path(root, n)): D.checked(_path(root, n), sha) for n, sha in FILES.items()}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).replace({"nan": None, "": None}), errors="coerce")


def _day_index(df: pd.DataFrame) -> np.ndarray:
    ds = pd.to_datetime(dict(year=df.year, month=df.month, day=df.day))
    return ((ds - FIRST_DAY).dt.days).to_numpy()


def parse_holidays(path: Path) -> list[pd.Timestamp]:
    """Holiday_List.csv: one row per holiday, one column per year, text dates such as "Friday, December 31, 2004"
    (the year is written only when it differs from the column's year). Empty cells are skipped."""
    raw = pd.read_csv(path, dtype=str)
    out = []
    for col in raw.columns[1:]:
        for cell in raw[col].dropna():
            cell = cell.strip()
            if not cell:
                continue
            m = re.match(r"^\w+, (\w+ \d+)(?:, (\d{4}))?$", cell)
            if not m:
                raise SystemExit(f"Holiday_List.csv: cannot read {cell!r}")
            out.append(pd.Timestamp(f"{m.group(1)} {m.group(2) or col}"))
    return sorted(out)


def load_all(root: Path | None = None) -> dict:
    inputs = inputs_checked(root)
    days = pd.date_range(FIRST_DAY, LAST_DAY, freq="D")
    nd = len(days)
    # ---- load: history, then the solution rows fill cells the history leaves empty
    hist = pd.read_csv(_path(root, "Load_history.csv"), dtype=str)
    sol = pd.read_csv(_path(root, "Load_solution.csv"), dtype=str)
    load, src_counts, conflicts = {}, {}, 0
    for frame, tag in ((hist, "history"), (sol, "solution")):
        for c in ("zone_id", "year", "month", "day"):
            frame[c] = frame[c].astype(int)
    for z in ALL_ZONES:
        A = np.full((nd, 24), np.nan)
        h = hist[hist.zone_id == z]
        A[_day_index(h)] = np.column_stack([_num(h[c]).to_numpy(float) for c in HOURS])
        n_hist = int(np.isfinite(A).sum())
        s = sol[sol.zone_id == z]
        S = np.column_stack([_num(s[c]).to_numpy(float) for c in HOURS])
        idx = _day_index(s)
        both = np.isfinite(A[idx]) & np.isfinite(S)
        conflicts += int((both & (A[idx] != S)).sum())
        A[idx] = np.where(np.isfinite(A[idx]), A[idx], S)
        load[z] = A
        src_counts[z] = {"history_hours": n_hist, "solution_hours_added": int(np.isfinite(A).sum()) - n_hist}
    # ---- temperature
    th = pd.read_csv(_path(root, "temperature_history.csv"), dtype=str)
    for c in ("station_id", "year", "month", "day"):
        th[c] = th[c].astype(int)
    ts = pd.read_csv(_path(root, "temperature_solution.csv"), dtype=str)
    T = np.full((len(STATIONS), nd, 24), np.nan)
    for si, st in enumerate(STATIONS):
        g = th[th.station_id == st]
        T[si, _day_index(g)] = np.column_stack([_num(g[c]).to_numpy(float) for c in HOURS])
    ts_day = (pd.to_datetime(ts["date"], format="%d%b%Y") - FIRST_DAY).dt.days.to_numpy()
    ts_hour = ts["hour"].astype(int).to_numpy() - 1
    ts_st = ts["station_id"].astype(int).to_numpy() - 1
    ts_val = _num(ts["T0_p1"]).to_numpy(float)
    t_conf = int((np.isfinite(T[ts_st, ts_day, ts_hour]) & (T[ts_st, ts_day, ts_hour] != ts_val)).sum())
    T[ts_st, ts_day, ts_hour] = np.where(np.isfinite(T[ts_st, ts_day, ts_hour]), T[ts_st, ts_day, ts_hour], ts_val)
    hol = parse_holidays(_path(root, "Holiday_List.csv"))
    return {"days": days, "load": load, "temp": T, "holidays": hol, "inputs": inputs,
            "source_counts": src_counts, "load_conflicts_history_vs_solution": conflicts,
            "temp_conflicts_history_vs_solution": t_conf}


def checks(data: dict) -> dict:
    """Datasheet figures: period, counts, missing and zero hours per zone (development days 2004-01-01..2008-06-29),
    the duplicate check of zones 2 and 7 against zone 3, temperature gaps, holidays."""
    days = data["days"]
    dev = np.asarray(days <= DEV_LAST)
    out = {"days_total": int(len(days)), "first_day": str(days[0].date()), "last_day": str(days[-1].date()),
           "development_days": int(dev.sum()), "development_last_day": str(DEV_LAST.date()),
           "load_conflicts_history_vs_solution": data["load_conflicts_history_vs_solution"],
           "temp_conflicts_history_vs_solution": data["temp_conflicts_history_vs_solution"],
           "zones": {}, "stations": {}}
    for z in ALL_ZONES:
        A = data["load"][z][dev]
        miss = ~np.isfinite(A)
        zero = np.isfinite(A) & (A <= 0)
        fin = A[np.isfinite(A)]
        out["zones"][str(z)] = {"hours": int(A.size), "missing_hours": int(miss.sum()), "zero_hours": int(zero.sum()),
                                "missing_days_any_hour": int(miss.any(axis=1).sum()),
                                "zero_days_any_hour": int(zero.any(axis=1).sum()),
                                "mean_load": round(float(fin.mean()), 1), "min_load": float(fin.min()), "max_load": float(fin.max()),
                                "used": z in ZONES, **data["source_counts"][z]}
        if zero.any():
            zd = days[dev][zero.any(axis=1)]
            out["zones"][str(z)]["zero_first_last_day"] = [str(zd.min().date()), str(zd.max().date())]
    z3 = data["load"][3][dev]
    for z in COPIES:
        A = data["load"][z][dev]
        ok = np.isfinite(A) & np.isfinite(z3) & (z3 > 0)
        r = A[ok] / z3[ok]
        out[f"zone{z}_vs_zone3"] = {"hours_compared": int(ok.sum()), "share_equal": round(float((A[ok] == z3[ok]).mean()), 6),
                                    "ratio_mean": round(float(r.mean()), 6), "ratio_min": round(float(r.min()), 6),
                                    "ratio_max": round(float(r.max()), 6), "ratio_sd": round(float(r.std()), 6)}
    T = data["temp"][:, dev]
    for si, st in enumerate(STATIONS):
        t = T[si]
        out["stations"][str(st)] = {"missing_hours": int((~np.isfinite(t)).sum()), "min_F": float(np.nanmin(t)),
                                    "max_F": float(np.nanmax(t)), "mean_F": round(float(np.nanmean(t)), 2)}
    hol = data["holidays"]
    out["holidays"] = {"count": len(hol), "first": str(hol[0].date()), "last": str(hol[-1].date()),
                       "in_development_period": int(sum(FIRST_DAY <= h <= DEV_LAST for h in hol))}
    return out


def daily_panel(root: Path, subset: dict) -> tuple[pd.DataFrame, dict]:
    """Dataset loader for the harness (`datasets.DATASETS["gefcom2012_load"]`): the 18 zones' DAILY load sums
    (NaN when a day lacks an hour), 2004-01-01..2008-07-07, available the next day. Used for the harness's reserved-
    block and gap checks only; the kind `rq1_load_temp` reads the hourly data itself through `load_all`."""
    data = load_all(root)
    rows = []
    for z in ZONES:
        A = data["load"][z]
        y = np.where(np.isfinite(A).all(axis=1), np.nansum(A, axis=1), np.nan)
        rows.append(pd.DataFrame({"unique_id": f"zone/{z}", "ds": data["days"], "y": y}))
    panel = pd.concat(rows, ignore_index=True)
    panel["available_at"] = (panel["ds"] + pd.Timedelta(days=1)).dt.tz_localize("UTC")
    return panel, data["inputs"]


if __name__ == "__main__":
    print(json.dumps(checks(load_all()), indent=1, sort_keys=True))
    sys.exit(0)
