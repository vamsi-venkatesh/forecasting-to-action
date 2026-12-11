#!/usr/bin/env python
"""Iowa Liquor Sales benchmark harness (step I4 of docs/forecast/IOWA_BENCHMARK.md).

    python -m tools.iowa_bench sample --window development
    python -m tools.iowa_bench panel  --window development --n 100 --work DIR      (or --census)
    python -m tools.iowa_bench run    --window development --n 100 --work DIR      (or --census) [--only rule3,rule1]
    python -m tools.iowa_bench score  --window development --work DIR

`sample` uses tools/iowa_profile.py's own eligibility, class and band code (profile_window); it draws the nested
samples 100 / 1,000 / 10,000 / 100,000 once (seed 20261114), proportional to the eligible population by class x volume
band with largest-remainder rounding (decision D1), plus the smooth + erratic census (D2). Lists go to the derived data
folder as samples_<window>.parquet / .json. The final window is refused unless --final-ok is given (never in I4).

`panel` writes sales_weekly.csv in the scale path's / default path's input format (series_id, week_start, qty,
available_at; as tools/scale_bench.py writes its panels). Series id = store_no|item_no; weeks from the series' first
order week to the window's last week, missing weeks 0, negative weekly totals set to 0 (counted). No row after the
window's last week is read or written: the worker takes the last 8 weeks of the file as its holdout, exactly as for
scale_bench's fresh panels.

`run` runs the plan's method table (§3) through scale_bench.spawn (one fresh subprocess per run, one run at a time),
extracts each method's holdout points to a small parquet, then prunes the large CSVs. `score` writes
docs/forecast/iowa-bench/results_<window>.json and .md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED = Path(os.environ.get("IOWA_DATA_DIR", "data/iowa-liquor")) / "derived"
DEST = ROOT / "docs" / "forecast" / "iowa-bench"
SEED = 20261114
SIZES = (100, 1_000, 10_000, 100_000)
CLASS_ORDER = ("smooth", "erratic", "intermittent", "lumpy", "no_demand")
BAND_ORDER = ("low", "mid", "high")
CENSUS_CLASSES = ("smooth", "erratic")
PUBLISH_DAYS = 7          # a week's row is published the Monday after it ends (as scale_bench.m5_weekly)
MIN_FREE_GB, MAX_SWAP_GB = 8.0, 8.0
DEFAULT_TIMEOUT, SCALE_TIMEOUT = 3 * 3600.0, 3 * 3600.0
R3 = {"scale_rule": "scale-rule-3", "workers": 6}
METHODS = {   # plan §3 at 100 and 1,000 (baselines come out of the rule-3 run's own rows)
    "rule3": ("scale", R3),
    "rule1": ("scale", {"scale_rule": "scale-rule-1", "workers": 6}),
    "rule3_ces": ("scale", {**R3, "scale_accuracy_tier": "ces"}),
    "default": ("default", {}),
}
CENSUS_METHODS = ("rule3", "rule1", "rule3_v1")
# final-window additions (I5): information-only run of rule 3 with the former calibration, and the per-size method table (plan §3)
METHODS["rule3_v1"] = ("scale", {**R3, "scale_calibration": "v1"})
SIZE_METHODS = {100: ("rule3", "rule1", "rule3_ces", "default"),
                1_000: ("rule3", "rule1", "rule3_ces", "default", "rule3_v1"),
                10_000: ("rule3", "rule1"),
                100_000: ("rule3",)}
NOT_RUN_BY_DESIGN = {10_000: ("rule3_ces", "default", "rule3_v1"), 100_000: ("rule1", "rule3_ces", "default", "rule3_v1")}
INFO_ONLY = ("rule3_v1",)
WATCH_SWAP_GB, WATCH_FREE_GB, WATCH_EVERY = 7.0, 6.0, 1.0
R1_BAND = (0.75, 0.85)
A2_RMSSE_PCT = 1.0
B1_FLOOR = -0.05
S1_SECONDS = 900.0
FIT_ESTIMATE_RATIO = 8636.0 / 3046.0   # SCALE_PATH §8.6: peak footprint 100,000 / 10,000 series (synthetic, same code)
FIT_BUDGET_MB = 11_000.0
BASELINES = {"seasonal_naive_52": "snaive", "moving_average_13": "ma13"}


def window_of(name: str, final_ok: bool = False):
    from tools.iowa_profile import WINDOWS
    if name == "final" and not final_ok:
        raise SystemExit("final window refused: pass --final-ok (step I5 only)")
    return next(w for w in WINDOWS if w.name == name)


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------------- sample
def allocate(counts: dict, n: int) -> dict:
    """Largest-remainder (Hamilton) allocation of n over cells in proportion to counts; ties by cell order."""
    total = sum(counts.values())
    if n > total:
        raise ValueError(f"sample {n} larger than population {total}")
    exact = {c: n * k / total for c, k in counts.items()}
    q = {c: int(np.floor(v)) for c, v in exact.items()}
    left = n - sum(q.values())
    order = sorted(counts, key=lambda c: (-(exact[c] - q[c]), list(counts).index(c)))
    for c in order[:left]:
        q[c] += 1
    return q


def draw(pop: pd.DataFrame, sizes=SIZES, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """pop: store_no, item_no, demand_class, volume_band. One random order per cell (seed), drawn once; a sample of size
    n = the first quota_n(cell) series of each cell's order. Nested exactly iff every cell's quota never falls as n grows;
    that is checked and a violation raises (largest remainder can in principle show the Alabama paradox)."""
    pop = pop.copy()
    pop["cell"] = pop.demand_class + "/" + pop.volume_band
    cells = [f"{c}/{b}" for c in CLASS_ORDER for b in BAND_ORDER if ((pop.demand_class == c) & (pop.volume_band == b)).any()]
    pop = pop.sort_values(["store_no", "item_no"], kind="mergesort").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    pop["cell_rank"] = -1
    for c in cells:                                   # fixed cell order, fixed within-cell order -> reproducible
        idx = np.flatnonzero(pop.cell.to_numpy() == c)
        pop.loc[idx[rng.permutation(len(idx))], "cell_rank"] = np.arange(len(idx))
    counts = {c: int((pop.cell == c).sum()) for c in cells}
    quotas = {}
    for n in sizes:
        if n > len(pop):
            continue
        quotas[n] = allocate(counts, n)
        pop[f"in_{n}"] = pop.cell_rank < pop.cell.map(quotas[n])
    ns = sorted(quotas)
    for a, b in zip(ns, ns[1:]):
        bad = [c for c in cells if quotas[a][c] > quotas[b][c]]
        if bad:
            raise ValueError(f"quota falls from {a} to {b} in cells {bad}: nesting and proportionality cannot both hold")
        assert (~pop[f"in_{a}"] | pop[f"in_{b}"]).all()
    pop["census"] = pop.demand_class.isin(CENSUS_CLASSES)
    pop["series_id"] = pop.store_no + "|" + pop.item_no
    return pop.drop(columns="cell"), {"cells": cells, "population": counts, "quotas": {str(k): v for k, v in quotas.items()}}


def cmd_sample(window: str, final_ok: bool = False, derived: Path = DERIVED) -> dict:
    from tools import iowa_profile as IP
    from tools.iowa_ingest import WEEKLY_NAME, sha256_file
    win = window_of(window, final_ok)
    P = IP.load(derived / WEEKLY_NAME)
    det: dict = {}
    rep, keys = IP.profile_window(P, win, check_sample=0, detail=det)
    del P
    pop = pd.DataFrame({k: det[k] for k in ("store_no", "item_no", "demand_class", "volume_band")})
    prof = json.loads((derived / "profile_report.json").read_text())["windows"][window]
    assert len(pop) == prof["eligibility"]["eligible"] == rep["eligibility"]["eligible"], "eligible count differs from the I2 profile"
    for c in CLASS_ORDER:
        for b in BAND_ORDER:
            assert int(((pop.demand_class == c) & (pop.volume_band == b)).sum()) == prof["volume_bands"]["class_x_band_count"][c][b]
    s, alloc = draw(pop)
    cols = ["series_id", "store_no", "item_no", "demand_class", "volume_band", "cell_rank"] + [f"in_{n}" for n in SIZES if f"in_{n}" in s] + ["census"]
    s = s[cols].sort_values("series_id").reset_index(drop=True)
    path = derived / f"samples_{window}.parquet"
    s.to_parquet(path, index=False)
    lists = {}
    for k in [f"in_{n}" for n in SIZES if f"in_{n}" in s] + ["census"]:
        sub = s[s[k]]
        lists[k] = {"series": int(len(sub)), "sha256_of_sorted_ids": sha_text("\n".join(sorted(sub.series_id))),
                    "by_class": {c: int((sub.demand_class == c).sum()) for c in CLASS_ORDER},
                    "by_cell": {f"{c}/{b}": int(((sub.demand_class == c) & (sub.volume_band == b)).sum()) for c in CLASS_ORDER for b in BAND_ORDER
                                if ((sub.demand_class == c) & (sub.volume_band == b)).any()}}
    meta = {"window": window, "seed": SEED, "rule": "decision D1: proportional to class x volume band, largest remainder, nested; D2 census",
            "eligible": int(len(s)), "eligibility_and_class_from": "tools/iowa_profile.profile_window (pre-holdout rows only)",
            "holdout_start": win.holdout_start, "last_week": win.last_week, **alloc, "lists": lists,
            "file": path.name, "file_sha256": sha256_file(path),
            "generated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
    (derived / f"samples_{window}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


# -------------------------------------------------------------------------------------------------------------- panel
def build_panel(rows: pd.DataFrame, pairs: pd.DataFrame, last_week: str, holdout_start: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """rows: week (datetime64, Monday), series_id, bottles, dollars (only weeks with an order line). pairs: series_id.
    Returns (sales frame in worker format, per-series price table, counts). Rows after last_week are dropped and counted
    (the caller should not read any; the count proves it)."""
    L, H = pd.Timestamp(last_week), pd.Timestamp(holdout_start)
    after = int((rows.week > L).sum())
    rows = rows[rows.week <= L]
    rows = rows[rows.series_id.isin(set(pairs.series_id))]
    first = rows.groupby("series_id").week.min()
    missing = sorted(set(pairs.series_id) - set(first.index))
    if missing:
        raise ValueError(f"{len(missing)} sampled series have no row: {missing[:3]}")
    first = first.reindex(sorted(pairs.series_id))
    nweeks = ((L - first).dt.days // 7 + 1).astype(int).to_numpy()
    sid = np.repeat(first.index.to_numpy(), nweeks)
    off = np.arange(nweeks.sum()) - np.repeat(np.cumsum(nweeks) - nweeks, nweeks)
    week = np.repeat(first.to_numpy(), nweeks) + off * np.timedelta64(7, "D")
    grid = pd.DataFrame({"series_id": sid, "week": week})
    full = grid.merge(rows[["series_id", "week", "bottles"]], on=["series_id", "week"], how="left")
    assert len(full) == len(grid), "duplicate week rows for a series"
    zero_filled = int(full.bottles.isna().sum())
    raw = full.bottles.fillna(0.0).to_numpy(float)
    neg = raw < 0
    hold = (full.week >= H).to_numpy()
    full["qty"] = np.maximum(raw, 0.0)
    sales = pd.DataFrame({"series_id": full.series_id, "week_start": full.week.dt.strftime("%Y-%m-%d"), "qty": full.qty,
                          "available_at": (full.week + pd.Timedelta(days=PUBLISH_DAYS)).dt.strftime("%Y-%m-%dT00:00:00Z")})
    w52 = rows[(rows.week >= H - pd.Timedelta(weeks=52)) & (rows.week < H)].groupby("series_id")[["bottles", "dollars"]].sum()
    w52 = w52.reindex(first.index).fillna(0.0)
    price = pd.DataFrame({"series_id": first.index, "bottles_52": w52.bottles.to_numpy(), "dollars_52": w52.dollars.to_numpy()})
    price["price"] = np.where(price.bottles_52 > 0, price.dollars_52 / price.bottles_52.where(price.bottles_52 > 0), np.nan)
    counts = {"series": int(len(first)), "rows": int(len(sales)), "zero_filled_weeks": zero_filled,
              "negative_weeks_set_to_zero_before_holdout": int((neg & ~hold).sum()),
              "negative_weeks_set_to_zero_in_holdout": int((neg & hold).sum()),
              "negative_bottles_removed": float(-raw[neg].sum()),
              "source_rows_after_last_week_dropped": after,
              "series_without_positive_bottles_in_52_weeks_before_holdout": int(price.price.isna().sum())}
    return sales, price, counts


def leak_check(sales: pd.DataFrame, last_week: str, holdout_start: str, holdout_weeks: int = 8) -> dict:
    ws = pd.to_datetime(sales.week_start)
    L, H = pd.Timestamp(last_week), pd.Timestamp(holdout_start)
    ends = ws.groupby(sales.series_id).max()
    hold_weeks = sorted(ws[ws >= H].unique())
    out = {"max_week_start": str(ws.max().date()), "rows_after_last_week": int((ws > L).sum()),
           "every_series_ends_on_last_week": bool((ends == L).all()),
           "holdout_weeks_in_file": len(hold_weeks), "holdout_first": str(pd.Timestamp(hold_weeks[0]).date()) if hold_weeks else None,
           "worker_holdout_from_expected": str((L - pd.Timedelta(weeks=holdout_weeks - 1)).date())}
    out["ok"] = (out["rows_after_last_week"] == 0 and out["every_series_ends_on_last_week"] and out["holdout_weeks_in_file"] == holdout_weeks
                 and out["holdout_first"] == holdout_start == out["worker_holdout_from_expected"])
    return out


def label_of(n: int | None, census: bool) -> str:
    return "census" if census else f"n{n}"


def lean_pieces(sales: pd.DataFrame, holdout_start: str, tail_weeks: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """What the scorer needs from a panel's sales file, computed from whole series (the caller passes complete series):
    per-series scales (pre_scales), the holdout actuals, and the 13-week average (rolling mean over the whole series) for
    the last `tail_weeks` weeks before the end. Saved at panel time so the big CSV can be pruned after the runs."""
    sc = pre_scales(sales, holdout_start)
    act = sales[sales.week_start >= holdout_start][["series_id", "week_start", "qty"]]
    s = sales.sort_values(["series_id", "week_start"], kind="mergesort")
    ma = s.groupby("series_id").qty.transform(lambda v: v.rolling(13, min_periods=13).mean())
    cut = (pd.Timestamp(holdout_start) - pd.Timedelta(weeks=tail_weeks)).strftime("%Y-%m-%d")
    keep = (s.week_start >= cut).to_numpy()
    tail = pd.DataFrame({"series_id": s.series_id[keep], "week_start": s.week_start[keep], "ma": ma[keep]})
    return sc, act, tail


def cmd_panel(window: str, n: int | None, census: bool, work: Path, derived: Path = DERIVED, final_ok: bool = False, chunk: int = 10_000) -> dict:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from tools.iowa_ingest import WEEKLY_NAME, sha256_file
    win = window_of(window, final_ok)
    s = pd.read_parquet(derived / f"samples_{window}.parquet")
    pick = s[s.census] if census else s[s[f"in_{n}"]]
    out = work / window / label_of(n, census)
    out.mkdir(parents=True, exist_ok=True)
    L = pd.Timestamp(win.last_week)
    filt = (pc.field("store_no").isin(pa.array(sorted(pick.store_no.unique())))) & (pc.field("week") <= pa.scalar(L.date(), pa.date32()))
    tab = pq.read_table(derived / WEEKLY_NAME, columns=["week", "store_no", "item_no", "bottles", "dollars"], filters=filt)
    key = pc.binary_join_element_wise(tab["store_no"], tab["item_no"], "|")
    tab = tab.append_column("series_id", key).select(["week", "series_id", "bottles", "dollars"])
    del key
    ids = sorted(pick.series_id)                        # chunks of the sorted ids = the same file as one pass (build_panel sorts)
    counts, prices, leaks, parts, first = None, [], [], ([], [], []), True
    for i in range(0, len(ids), chunk):
        cid = ids[i:i + chunk]
        t = tab.filter(pc.is_in(tab["series_id"], value_set=pa.array(cid))).to_pandas()
        t["week"] = pd.to_datetime(t.week)
        sales, price, c = build_panel(t, pd.DataFrame({"series_id": cid}), win.last_week, win.holdout_start)
        del t
        chk = leak_check(sales, win.last_week, win.holdout_start)
        if not chk["ok"]:
            raise SystemExit(f"leak check failed: {chk}")
        sales.to_csv(out / "sales_weekly.csv", index=False, header=first, mode="w" if first else "a")
        first = False
        for acc, piece in zip(parts, lean_pieces(sales, win.holdout_start)):
            acc.append(piece)
        prices.append(price)
        leaks.append(chk)
        counts = c if counts is None else {k: (v + c[k]) for k, v in counts.items()}
        del sales
    del tab
    price = pd.concat(prices, ignore_index=True)
    chk = {**leaks[0], "max_week_start": max(x["max_week_start"] for x in leaks), "rows_after_last_week": sum(x["rows_after_last_week"] for x in leaks),
           "every_series_ends_on_last_week": all(x["every_series_ends_on_last_week"] for x in leaks), "ok": all(x["ok"] for x in leaks), "chunks": len(leaks)}
    pd.concat(parts[0]).to_parquet(out / "bench_scales.parquet")
    pd.concat(parts[1], ignore_index=True).to_parquet(out / "bench_actuals.parquet", index=False)
    pd.concat(parts[2], ignore_index=True).to_parquet(out / "bench_matail.parquet", index=False)
    price.to_csv(out / "bench_prices.csv", index=False)
    pick[["series_id", "store_no", "item_no", "demand_class", "volume_band"]].to_csv(out / "bench_series.csv", index=False)
    meta = {"window": window, "label": label_of(n, census), "counts": counts, "leak_check": chk,
            "publish_rule": f"available_at = week_start + {PUBLISH_DAYS} days",
            "sales_weekly_sha256": sha256_file(out / "sales_weekly.csv"),
            "series_ids_sha256": sha_text("\n".join(sorted(pick.series_id))),
            "by_class": {c: int((pick.demand_class == c).sum()) for c in CLASS_ORDER}}
    (out / "bench_panel.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


# ---------------------------------------------------------------------------------------------------------------- run
def resources() -> dict:
    free = shutil.disk_usage("/System/Volumes/Data" if Path("/System/Volumes/Data").exists() else "/").free / 2**30
    swap = None
    try:
        txt = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        used = txt.split("used =")[1].split()[0]
        swap = float(used[:-1]) / (1024 if used.endswith("M") else 1) if used[-1] in "MG" else None
    except (IndexError, ValueError, OSError):
        pass
    return {"free_gb": round(free, 2), "swap_used_gb": None if swap is None else round(swap, 2)}


def _norm_day(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def read_filtered(path: Path, keep_fn, chunksize: int = 2_000_000) -> pd.DataFrame:
    """evaluation_forecasts.csv read in slices; keep_fn(frame with normalised origin / ds) -> boolean mask. Same parser and
    values as one pd.read_csv, a bounded memory at 100,000 series (the file is 5 GB there)."""
    parts = []
    for ch in pd.read_csv(path, dtype={"unique_id": str}, chunksize=chunksize):
        ch["origin"], ch["ds"] = _norm_day(ch.origin), _norm_day(ch.ds)
        parts.append(ch[keep_fn(ch)])
    return pd.concat(parts, ignore_index=True)


def holdout_points(run_dir: Path, path: str, chunksize: int = 2_000_000) -> dict[str, pd.DataFrame]:
    """Each method's holdout rows from the run's own files: {method: frame(unique_id, ds, origin, horizon, yhat, lo_80,
    hi_80, lo_90, hi_90, lo_50, hi_50, y_worker, worker_class)}; a bound a method does not write is NaN."""
    rep = json.loads((run_dir / "evaluation_report.json").read_text())
    pop = rep["population"]
    hold_from = pop["holdout_from"]
    fcp = run_dir / "evaluation_forecasts.csv"
    out = {}
    keep = ["unique_id", "ds", "origin", "horizon", "yhat", "lo_80", "hi_80", "lo_90", "hi_90", "lo_50", "hi_50", "y", "worker_class"]
    if path == "default":
        sel = rep["selection"]["selected"]
        h = read_filtered(fcp, lambda c: (c.split == "holdout") & (c.model == sel) & (c.ds >= hold_from), chunksize).rename(columns={"lo": "lo_80", "hi": "hi_80"})
        out["default"] = h.assign(lo_90=np.nan, hi_90=np.nan, worker_class=None).reindex(columns=keep)
        return out, {"holdout_from": hold_from, "holdout_origins": pop.get("holdout_origins"), "selected": sel}
    origins = list(pop["holdout_origins"])
    h = read_filtered(fcp, lambda c: (c.split == "tail") & c.origin.isin(origins) & (c.ds >= hold_from), chunksize)
    if rep.get("schema") == "scale-path-1":
        sel = rep["selection"]["selected"]
        g = h[h.model == sel].rename(columns={"lo": "lo_80", "hi": "hi_80"})
        out["rule1"] = g.assign(lo_90=np.nan, hi_90=np.nan, worker_class=None).reindex(columns=keep)
        return out, {"holdout_from": hold_from, "holdout_origins": pop["holdout_origins"], "selected": sel}
    sel = rep["selection"]["selected_by_segment"]
    h = h.rename(columns={"demand_class": "worker_class"})
    out["selection"] = h[h.model.to_numpy() == h.worker_class.map(sel).to_numpy()].reindex(columns=keep)
    for m, k in BASELINES.items():
        out[k] = h[h.model == m].reindex(columns=keep)
    return out, {"holdout_from": hold_from, "holdout_origins": pop["holdout_origins"], "selected": sel,
                 "worker_classes": rep["demand_classes"]["count"], "rule1_shadow": (rep["selection"].get("rule1_shadow") or {}).get("selected")}


def spawn_watched(path: str, data: Path, out: Path, extra: dict, timeout: float | None, watch: bool = True) -> dict:
    """tools.scale_bench.spawn's run (same command, same environment), as a Popen with a resource watchdog and without
    scale_bench's own accuracy() (it reads the whole forecasts CSV; this harness scores from the extracted holdout points).
    Every WATCH_EVERY seconds: phys_footprint (macOS, compressed pages included) of the process tree, swap used, free disk.
    Kills the tree when swap used passes WATCH_SWAP_GB or free disk falls under WATCH_FREE_GB."""
    import psutil
    from tools import scale_bench as SB
    from tools.scale_memprof import footprint
    env = {k: v for k, v in os.environ.items() if k not in ("TYPESAFE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")}
    env["PYTHONPATH"] = str(ROOT)
    prog = out.parent / f"{out.name}.progress.json"
    params = {**extra, "scale_progress_file": str(prog)} if path == "scale" else extra
    cmd = [sys.executable, "-m", "tools.scale_bench", "one", "--path", path, "--data", str(data), "--out", str(out), "--params", json.dumps(params)]
    t0 = time.perf_counter()
    errf = out.parent / f"{out.name}.stderr.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(errf, "w") as ef:                         # a file, not a pipe: nothing reads a pipe while the watchdog polls
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=ef, start_new_session=True)
    root = psutil.Process(p.pid)
    peak_total = peak_parent = 0.0
    swap_max, free_min, why = 0.0, 1e9, None
    samples = 0
    while p.poll() is None:
        time.sleep(WATCH_EVERY)
        try:
            procs = [root] + root.children(recursive=True)
            fp = [footprint(q.pid)[0] for q in procs]
            fp = [x for x in fp if x == x]
            peak_total = max(peak_total, sum(fp))
            peak_parent = max(peak_parent, fp[0] if fp else 0.0)
        except psutil.Error:
            pass
        r = resources()
        samples += 1
        swap_max = max(swap_max, r["swap_used_gb"] or 0.0)
        free_min = min(free_min, r["free_gb"])
        if watch and ((r["swap_used_gb"] or 0.0) > WATCH_SWAP_GB or r["free_gb"] < WATCH_FREE_GB):
            why = f"swap used {r['swap_used_gb']} GB (limit {WATCH_SWAP_GB})" if (r["swap_used_gb"] or 0.0) > WATCH_SWAP_GB else f"free disk {r['free_gb']} GB (limit {WATCH_FREE_GB})"
            try:
                os.killpg(os.getpgid(p.pid), 9)
            except OSError:
                pass
            break
        if timeout and time.perf_counter() - t0 > timeout:
            why = f"timeout {timeout:.0f} s"
            try:
                os.killpg(os.getpgid(p.pid), 9)
            except OSError:
                pass
            break
    p.wait()
    err = errf.read_text()[-2000:] if errf.exists() else ""
    watch_rec = {"peak_footprint_total_mb": round(peak_total, 1), "peak_footprint_parent_mb": round(peak_parent, 1), "swap_used_gb_max": swap_max,
                 "free_disk_gb_min": None if free_min == 1e9 else free_min, "samples": samples, "every_s": WATCH_EVERY,
                 "limits": {"swap_gb": WATCH_SWAP_GB, "free_gb": WATCH_FREE_GB} if watch else None}
    if why is not None:
        partial = json.loads(prog.read_text()) if prog.exists() else None
        return {"path": path, "status": "stopped", "stopped_after_seconds": round(time.perf_counter() - t0, 1), "stopped_reason": why,
                "partial_seconds": partial, "watch": watch_rec}
    if p.returncode:
        return {"path": path, "status": "failed", "stderr": (err or "")[-2000:], "watch": watch_rec, "wall_before_failure_s": round(time.perf_counter() - t0, 1)}
    rec = json.loads((out / "run.json").read_text())
    return {**rec, "status": "finished", "watch": watch_rec}


def cmd_run(window: str, n: int | None, census: bool, work: Path, only: list[str] | None = None, prune: bool = True, final_ok: bool = False, watched: bool | None = None) -> list[dict]:
    from tools import scale_bench as SB
    win = window_of(window, final_ok)
    label = label_of(n, census)
    data = work / window / label
    if not (data / "sales_weekly.csv").exists():
        raise SystemExit(f"no panel in {data}: run `panel` first")
    rec_path = work / window / "runs.json"
    methods = list(CENSUS_METHODS if census else (SIZE_METHODS[n] if window == "final" else [m for m in METHODS if m != "rule3_v1"]))
    if only:
        methods = [m for m in methods if m in only]
    for m in methods:
        runs = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        if runs.get(label, {}).get(m, {}).get("status") == "finished":
            print(f"{label} {m}: already finished, skipped", flush=True)
            continue
        res = resources()
        if res["free_gb"] < MIN_FREE_GB or (res["swap_used_gb"] or 0) > MAX_SWAP_GB:
            r = {"status": "not run: resource limit", **res}
            runs.setdefault(label, {})[m] = r
            rec_path.write_text(json.dumps(runs, indent=1, default=str) + "\n")
            print(json.dumps({label: {m: r}}), flush=True)
            break
        path, extra = METHODS[m]
        out = data / f"run_{m}"
        if out.exists():
            shutil.rmtree(out)
        t = time.perf_counter()
        timeout = DEFAULT_TIMEOUT if path == "default" else SCALE_TIMEOUT
        r = spawn_watched(path, data, out, extra, timeout) if (window == "final" if watched is None else watched) else None
        if r is None:
            try:
                r = SB.spawn(path, data, out, extra, timeout)
            except Exception as e:  # noqa: BLE001  (scale_bench's own accuracy() failed after a finished run)
                r = {**json.loads((out / "run.json").read_text()), "status": "finished", "accuracy_error": repr(e)} if (out / "run.json").exists() \
                    else {"status": "failed", "error": repr(e)}
        r.pop("accuracy", None)
        r.update({"method": m, "path": path, "params": extra, "outer_wall_seconds": round(time.perf_counter() - t, 1),
                  "timeout_seconds": timeout, "resources_before": res, "ran_at": pd.Timestamp.now(tz="UTC").isoformat()})
        if r.get("status") == "finished":
            pts, info = holdout_points(out, path)
            r["holdout_info"] = info
            r["holdout_ok"] = info["holdout_from"] == win.holdout_start
            for k, f in pts.items():
                if k in BASELINES.values() and m != "rule3":
                    continue                          # the baselines are taken from the rule-3 run only
                name = m if k in ("selection", "default", "rule1") else k
                f.to_parquet(data / f"holdout_{name}.parquet", index=False)
            if prune:
                for f in ("evaluation_forecasts.csv", "prequential_ranges.csv", "issued_forecast.csv"):
                    (out / f).unlink(missing_ok=True)
                r["pruned_after_extract"] = True
        runs = json.loads(rec_path.read_text()) if rec_path.exists() else {}
        runs.setdefault(label, {})[m] = r
        rec_path.write_text(json.dumps(runs, indent=1, default=str) + "\n")
        print(json.dumps({"label": label, "method": m, "status": r.get("status"), "wall_seconds": r.get("wall_seconds"),
                          "stopped_after_seconds": r.get("stopped_after_seconds")}), flush=True)
    return runs


# -------------------------------------------------------------------------------------------------------------- score
def pre_scales(sales: pd.DataFrame, holdout_start: str) -> pd.DataFrame:
    """Per series, rows before the holdout: mean |lag-1 diff| (MASE scale) and mean squared diff (RMSSE scale)."""
    pre = sales[sales.week_start < holdout_start].sort_values(["series_id", "week_start"])
    d = pre.groupby("series_id").qty.diff()
    sc = pd.DataFrame({"u": pre.series_id, "a": d.abs(), "q": d * d}).dropna().groupby("u").agg(a=("a", "mean"), q=("q", "mean"))
    return sc.where(sc > 0)


def pinball(y: np.ndarray, f: np.ndarray, q: float) -> float:
    e = y - f
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


def _r(v, k=4):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


def metrics(df: pd.DataFrame, sc: pd.DataFrame, price: pd.Series, mase: bool) -> dict:
    """df: unique_id, y, yhat, lo_80, hi_80, lo_90, hi_90 (one row per holdout point)."""
    if df.empty:
        return {"points": 0, "series": 0}
    y, f = df.y.to_numpy(float), df.yhat.to_numpy(float)
    e = f - y
    per = pd.DataFrame({"u": df.unique_id.to_numpy(), "q": e * e}).groupby("u").q.mean()
    rs = np.sqrt(per / sc.q.reindex(per.index))
    p = price.reindex(df.unique_id).to_numpy(float)
    okp = np.isfinite(p)
    out = {"points": int(len(df)), "series": int(df.unique_id.nunique()),
           "rmsse": _r(np.nanmean(rs)) if np.isfinite(rs).any() else None, "rmsse_series_scored": int(np.isfinite(rs).sum()),
           "bias_rel": _r(e.mean() / y.mean()) if y.mean() else None,
           "wape_bottles": _r(np.abs(e).sum() / y.sum()) if y.sum() else None,
           "wape_dollars": _r((np.abs(e[okp]) * p[okp]).sum() / (y[okp] * p[okp]).sum()) if (y[okp] * p[okp]).sum() else None,
           "dollar_series_left_out": int(df.unique_id[~okp].nunique()),
           "mean_actual": _r(y.mean()), "mean_forecast": _r(f.mean())}
    if mase:
        m = np.abs(e) / sc.a.reindex(df.unique_id).to_numpy()
        out["mase"] = _r(np.nanmean(m)) if np.isfinite(m).any() else None
    for L in (50, 80, 90):
        lo, hi = (f"lo_{L}", f"hi_{L}")
        if lo not in df:
            out[f"coverage_{L}"], out[f"ranged_{L}"] = None, 0
            continue
        g = df.dropna(subset=[lo, hi])
        out[f"coverage_{L}"] = _r(((g.y >= g[lo]) & (g.y <= g[hi])).mean()) if len(g) else None
        out[f"ranged_{L}"] = int(len(g))
        out[f"above_{L}"] = _r((g.y > g[hi]).mean()) if len(g) else None        # D7: share of actuals above the upper bound
        out[f"below_{L}"] = _r((g.y < g[lo]).mean()) if len(g) else None        # D7: share below the lower bound
        if L == 80 and len(g):
            out["width_80"] = _r((g[hi] - g[lo]).mean())
            out["pinball_10"] = _r(pinball(g.y.to_numpy(float), g[lo].to_numpy(float), 0.1))
            out["pinball_90"] = _r(pinball(g.y.to_numpy(float), g[hi].to_numpy(float), 0.9))
    out["pinball_50_point"] = _r(pinball(y, f, 0.5))
    return out


def paired(a: pd.DataFrame, b: pd.DataFrame, sc: pd.DataFrame, seed: int = SEED, n_boot: int = 10_000) -> dict:
    """Per-series mean squared error / RMSSE scale for A and B on their common points; d = A - B."""
    from scipy.stats import wilcoxon
    keys = ["unique_id", "ds"]
    m = a[keys + ["y", "yhat"]].merge(b[keys + ["yhat"]], on=keys, suffixes=("_a", "_b"))
    if m.empty:
        return {"series": 0}
    qa = ((m.yhat_a - m.y) ** 2).groupby(m.unique_id).mean()
    qb = ((m.yhat_b - m.y) ** 2).groupby(m.unique_id).mean()
    s = sc.q.reindex(qa.index)
    ok = np.isfinite(s.to_numpy())
    sa, sb = (qa / s)[ok], (qb / s)[ok]
    d = (sa - sb).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    nz = d[d != 0]
    w = wilcoxon(nz) if len(nz) >= 10 else None
    ra, rb = float(np.sqrt(sa).mean()), float(np.sqrt(sb).mean())
    return {"series": int(len(d)), "points": int(len(m)), "mean_sse_scaled_a": _r(sa.mean()), "mean_sse_scaled_b": _r(sb.mean()),
            "mean_diff_a_minus_b": _r(d.mean(), 5), "bootstrap_95ci": [_r(np.quantile(boots, 0.025), 5), _r(np.quantile(boots, 0.975), 5)],
            "bootstrap_resamples": n_boot, "wilcoxon_p": _r(w.pvalue, 6) if w is not None else None,
            "series_a_better": int((d < 0).sum()), "series_b_better": int((d > 0).sum()), "ties": int((d == 0).sum()),
            "rmsse_a": _r(ra), "rmsse_b": _r(rb), "rmsse_gap_pct": _r((ra / rb - 1) * 100, 2)}


def ma13_at(sales: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """13-week average at each point's origin: mean of the 13 weekly values ending at the origin week (every one is
    published before the origin's cutoff, origin + gap + 1 weeks, under available_at = week_start + 7 days)."""
    s = sales.sort_values(["series_id", "week_start"])
    s = s.assign(ma=s.groupby("series_id").qty.transform(lambda v: v.rolling(13, min_periods=13).mean()))
    m = points[["unique_id", "ds", "origin", "horizon"]].merge(s[["series_id", "week_start", "ma"]],
                                                              left_on=["unique_id", "origin"], right_on=["series_id", "week_start"], how="left")
    return m.drop(columns=["series_id", "week_start"]).rename(columns={"ma": "yhat"})


def ma13_from_tail(tail: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """ma13_at for a panel whose rolling mean was computed at panel time (bench_matail.parquet: series_id, week_start, ma)."""
    m = points[["unique_id", "ds", "origin", "horizon"]].merge(tail, left_on=["unique_id", "origin"], right_on=["series_id", "week_start"], how="left")
    return m.drop(columns=["series_id", "week_start"]).rename(columns={"ma": "yhat"})


def fill_ma13(sales: pd.DataFrame | None, worker: pd.DataFrame | None, ref: pd.DataFrame, tail: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """The scale path fits moving_average_13 only for series it classes slow (intermittent / lumpy); the plan's 13-week
    average baseline is for every series. Worker rows are kept as they are; series without any get the harness's own
    13-week average at the same holdout origins (no range), after it is checked equal to the worker's on the series that
    have both."""
    mine = ma13_at(sales, ref) if tail is None else ma13_from_tail(tail, ref)
    info = {"worker_points": 0 if worker is None else int(len(worker))}
    if worker is not None and len(worker):
        chk = worker.merge(mine, on=["unique_id", "ds", "origin"], suffixes=("_worker", "_harness"))
        info["checked_points"] = int(len(chk))
        info["max_abs_diff_vs_worker"] = _r(float((chk.yhat_worker - chk.yhat_harness).abs().max()), 9)
        if not len(chk) or info["max_abs_diff_vs_worker"] > 1e-5:
            raise ValueError(f"harness 13-week average differs from the worker's: {info}")
        have = set(worker.unique_id)
    else:
        have = set()
    add = mine[~mine.unique_id.isin(have) & mine.yhat.notna()]
    info["filled_series"], info["filled_points"] = int(add.unique_id.nunique()), int(len(add))
    out = pd.concat([worker, add.assign(lo_80=np.nan, hi_80=np.nan, lo_90=np.nan, hi_90=np.nan)], ignore_index=True) if worker is not None else add
    return out, info


def score_panel(data: Path, runs: dict, holdout_start: str) -> dict:
    """Scores from the panel's lean files (bench_scales / bench_actuals / bench_matail .parquet, written at panel time) when
    they exist, else from sales_weekly.csv as the development window did; the two routes give the same numbers (tested)."""
    meta = json.loads((data / "bench_panel.json").read_text())
    ser = pd.read_csv(data / "bench_series.csv", dtype=str).set_index("series_id")
    price = pd.read_csv(data / "bench_prices.csv", dtype={"series_id": str}).set_index("series_id").price
    tail = None
    if (data / "bench_scales.parquet").exists():
        sales = None
        sc = pd.read_parquet(data / "bench_scales.parquet")
        act = pd.read_parquet(data / "bench_actuals.parquet").rename(columns={"series_id": "unique_id", "week_start": "ds", "qty": "y"})
        tail = pd.read_parquet(data / "bench_matail.parquet")
    else:
        sales = pd.read_csv(data / "sales_weekly.csv", dtype={"series_id": str})
        sc = pre_scales(sales, holdout_start)
        act = sales[sales.week_start >= holdout_start][["series_id", "week_start", "qty"]].rename(
            columns={"series_id": "unique_id", "week_start": "ds", "qty": "y"})
    pts = {}
    for p in sorted(data.glob("holdout_*.parquet")):
        f = pd.read_parquet(p)
        f = f.merge(act, on=["unique_id", "ds"], how="left", suffixes=("_worker", ""))
        pts[p.stem[len("holdout_"):]] = f
    ma_info = None
    if not pts:
        runs_rec = {m: {k: r.get(k) for k in ("status", "wall_seconds", "stopped_after_seconds", "stopped_reason", "partial_seconds", "watch", "params",
                                                "resources_before", "stderr", "note")} for m, r in runs.items()}
        return {"panel": meta, "point_checks": {}, "methods": [], "common_points": {"points": 0, "series": 0}, "tables": {"all": {}}, "paired": {},
                "runs": runs_rec, "note": "no run of this panel produced holdout points"}
    if "rule3" in pts:
        ref = pts["rule3"][["unique_id", "ds", "origin", "horizon"]]
        filled, ma_info = fill_ma13(sales, pts.get("ma13", pd.DataFrame(columns=ref.columns)).drop(columns=["y"], errors="ignore"), ref, tail)
        pts["ma13"] = filled.drop(columns=["y"], errors="ignore").merge(act, on=["unique_id", "ds"], how="left")
        if "y_worker" not in pts["ma13"]:
            pts["ma13"]["y_worker"] = np.nan
    checks = {m: {"points": int(len(f)), "missing_actual": int(f.y.isna().sum()),
                  "max_abs_diff_worker_y_vs_panel": _r(float((f.y_worker - f.y).abs().max()), 6) if len(f) else None,
                  "duplicate_points": int(f.duplicated(["unique_id", "ds"]).sum())} for m, f in pts.items()}
    census = meta["label"] == "census"
    info_pts = {m: pts.pop(m) for m in INFO_ONLY if m in pts}      # information only: never in the headline's common points
    order = [m for m in ("snaive", "ma13", "rule1", "rule3", "rule3_ces", "default") if m in pts]
    keys = ["unique_id", "ds"]
    common = None
    for m in order:
        k = pts[m][keys].drop_duplicates()
        common = k if common is None else common.merge(k, on=keys)
    cls = ser.demand_class
    res = {"panel": meta, "point_checks": checks, "methods": order,
           "common_points": {"points": int(len(common)), "series": int(common.unique_id.nunique())},
           "rmsse_series_with_zero_scale": int(sc.q.isna().sum() + len(set(ser.index) - set(sc.index))),
           "ma13_fill": ma_info}
    tables = {"all": {}}
    for m in order:
        f = pts[m].merge(common, on=keys)
        tables["all"][m] = metrics(f, sc, price, mase=census)
        tables["all"][m]["own_points"] = int(len(pts[m]))
    for c in CLASS_ORDER:
        ids = set(cls.index[cls == c])
        if not ids:
            continue
        nser = len(ids)
        tables[c] = {"series_in_sample": nser, "verdict_allowed_D5": nser >= 100, "methods": {}}
        for m in order:
            f = pts[m].merge(common, on=keys)
            tables[c]["methods"][m] = metrics(f[f.unique_id.isin(ids)], sc, price, mase=c in CENSUS_CLASSES and nser >= 100)
    res["tables"] = tables
    if "rule3" in pts and info_pts:
        res["info_only_v1"] = {}
        for m, g in info_pts.items():
            both = pts["rule3"][keys].drop_duplicates().merge(g[keys].drop_duplicates(), on=keys)
            tb = {"points": int(len(both)), "overall": {}, "classes": {}}
            for name, src in (("rule3", pts["rule3"]), (m, g)):
                f = src.merge(both, on=keys)
                tb["overall"][name] = metrics(f, sc, price, mase=census)
                for c in CLASS_ORDER:
                    ids = set(cls.index[cls == c])
                    if ids and len(ids) >= 100:
                        tb["classes"].setdefault(c, {})[name] = metrics(f[f.unique_id.isin(ids)], sc, price, mase=census)
            res["info_only_v1"][m] = tb
    wc = pts.get("rule3")
    if wc is not None and "worker_class" in wc:
        x = wc.drop_duplicates("unique_id").set_index("unique_id").worker_class
        both = pd.DataFrame({"sample": cls.reindex(x.index), "worker": x})
        res["class_agreement_sample_vs_worker"] = {"series": int(len(both)), "same": int((both["sample"] == both.worker).sum()),
                                                   "cross": {f"{a}->{b}": int(k) for (a, b), k in both.groupby(["sample", "worker"]).size().items()}}
    comps = {}
    for a, b, name in (("rule3", "default", "A2 rule3 vs default"), ("rule3", "rule1", "A3 rule3 vs rule1"),
                       ("rule3", "snaive", "rule3 vs seasonal naive"), ("rule3", "ma13", "rule3 vs 13-week average")):
        if a in pts and b in pts:
            comps[name] = paired(pts[a], pts[b], sc)
    res["paired"] = comps
    res["runs"] = {m: {k: r.get(k) for k in ("status", "wall_seconds", "outer_wall_seconds", "stopped_after_seconds", "peak_rss_mb", "timing",
                                                "hashes", "holdout_info", "holdout_ok", "params", "resources_before", "stderr", "partial_seconds",
                                                "stopped_reason", "watch", "note")}
                   for m, r in runs.items()}
    for m, r in res["runs"].items():
        wall = r.get("wall_seconds")
        r["series_per_second"] = round(meta["counts"]["series"] / wall, 2) if wall else None
    return res


def _t(panel: dict | None, m: str, cls: str | None = None) -> dict | None:
    if not panel or m not in panel["tables"]["all"]:
        return None
    return panel["tables"]["all"][m] if cls is None else panel["tables"].get(cls, {}).get("methods", {}).get(m)


def _run(panel: dict | None, m: str) -> dict | None:
    return None if not panel else panel["runs"].get(m)


def claims(res: dict) -> list[dict]:
    """The plan's seven claims (§4), computed from the results dict by the rules written here (fixed before the final runs).
    Verdicts: PASS / FAIL / NOT REACHED (the run or table the rule needs does not exist). Final window only."""
    P = res["panels"]
    p10, p1k, p100k, pc_ = P.get("n10000"), P.get("n1000"), P.get("n100000"), P.get("census")
    out = []

    def add(cid, rule, numbers, verdict, note=""):
        out.append({"claim": cid, "rule": rule, "measured": numbers, "verdict": verdict, "note": note})

    # A1
    r3, sn, ma = _t(p10, "rule3"), _t(p10, "snaive"), _t(p10, "ma13")
    if r3 and sn and ma and None not in (r3["rmsse"], sn["rmsse"], ma["rmsse"]):
        ok = r3["rmsse"] < sn["rmsse"] and r3["rmsse"] < ma["rmsse"]
        add("A1", "rule 3 overall RMSSE lower than both baselines (seasonal naive, 13-week average) at 10,000 series",
            f"rule 3 {r3['rmsse']}; seasonal naive {sn['rmsse']}; 13-week average {ma['rmsse']}", "PASS" if ok else "FAIL",
            "" if ok else "no better than a baseline on real data: " + ", ".join(n for n, x in (("seasonal naive", sn), ("13-week average", ma)) if r3["rmsse"] >= x["rmsse"]))
    else:
        add("A1", "rule 3 overall RMSSE lower than both baselines at 10,000 series", "not available", "NOT REACHED")
    # A2
    pr = (p1k or {}).get("paired", {}).get("A2 rule3 vs default")
    if pr and pr.get("series"):
        gap = pr["rmsse_gap_pct"]
        a = gap <= A2_RMSSE_PCT
        lo, hi = pr["bootstrap_95ci"]
        b = not (lo is not None and lo > 0)
        verdict = "PASS" if a and b else "FAIL" if (not a and not b) else "READINGS DISAGREE"
        add("A2", f"at 1,000 series rule 3 RMSSE not more than {A2_RMSSE_PCT:g} % above the old default path's (reading 1), and the paired test "
                  "(per-series squared scaled error, rule 3 minus default; bootstrap 95 % interval) does not show rule 3 worse, i.e. lower end of the interval not above 0 (reading 2). "
                  "Both shown; both must pass; if they differ the verdict says so",
            f"RMSSE rule 3 {pr['rmsse_a']} vs default {pr['rmsse_b']} (gap {gap:+.2f} %, literal |gap| <= 1 %: {abs(gap) <= A2_RMSSE_PCT}); "
            f"paired mean diff {pr['mean_diff_a_minus_b']}, bootstrap 95 % {pr['bootstrap_95ci']}, Wilcoxon p {pr['wilcoxon_p']}, "
            f"rule 3 better on {pr['series_a_better']} series / default better on {pr['series_b_better']}", verdict,
            "reading 1 " + ("passes" if a else "fails") + ", reading 2 " + ("passes" if b else "fails"))
    else:
        add("A2", "rule 3 within 1 % of the default path at 1,000 series + paired test", "not available", "NOT REACHED")
    # A3
    r3, r1 = _t(p10, "rule3"), _t(p10, "rule1")
    if r3 and r1 and None not in (r3["rmsse"], r1["rmsse"]):
        add("A3", "rule 3 overall RMSSE lower than rule 1 at 10,000 series", f"rule 3 {r3['rmsse']}; rule 1 {r1['rmsse']}",
            "PASS" if r3["rmsse"] < r1["rmsse"] else "FAIL", "" if r3["rmsse"] < r1["rmsse"] else "rule 1 better on real data; default to be reviewed")
    else:
        add("A3", "rule 3 overall RMSSE lower than rule 1 at 10,000 series", "not available", "NOT REACHED")
    # S1
    ru = _run(p10, "rule3")
    if ru and ru.get("status") == "finished":
        w = ru["wall_seconds"]
        r1u = _run(p10, "rule1")
        add("S1", f"10,000 series finish in under {S1_SECONDS / 60:g} min ({S1_SECONDS:g} s) on the Mac at 6 workers (rule 3, the default)",
            f"rule 3 {w} s ({w / 60:.2f} min)" + (f"; rule 1 {r1u['wall_seconds']} s" if r1u and r1u.get("status") == "finished" else ""),
            "PASS" if w < S1_SECONDS else "FAIL")
    else:
        add("S1", "10,000 series finish in under 15 min at 6 workers", (ru or {}).get("status", "not run"), "NOT REACHED")
    # S2
    ru = _run(p100k, "rule3")
    if ru and ru.get("status") == "finished":
        w = ru.get("watch") or {}
        add("S2", "100,000 series: the run finishes; time and peak memory recorded",
            f"finished in {ru['wall_seconds']} s; peak footprint (parent + workers) {w.get('peak_footprint_total_mb')} MB, parent {w.get('peak_footprint_parent_mb')} MB; swap used max {w.get('swap_used_gb_max')} GB", "PASS")
    elif ru and ru.get("status") == "stopped":
        add("S2", "100,000 series: the run finishes", f"stopped at {ru.get('stopped_after_seconds')} s: {ru.get('stopped_reason')}", "FAIL",
            "reported as stopped at 100,000 series after that time")
    else:
        add("S2", "100,000 series: the run finishes", (ru or {}).get("status") or "not run", "NOT REACHED", (ru or {}).get("note", ""))
    # R1: 10,000 panel for intermittent and lumpy, the census for smooth and erratic (the classes with >= 100 series there); D5
    rows, judged = [], []
    for panel, label, classes in ((p10, "10,000", ("smooth", "erratic", "intermittent", "lumpy")), (pc_, "census", ("smooth", "erratic"))):
        if not panel:
            continue
        for c in classes:
            blk = panel["tables"].get(c)
            if not blk or not blk["verdict_allowed_D5"]:
                if blk:
                    rows.append(f"{label} {c} (n={blk['series_in_sample']}): no verdict (< 100 series)")
                continue
            m = blk["methods"].get("rule3")
            if not m or m.get("coverage_80") is None:
                continue
            ok = R1_BAND[0] <= m["coverage_80"] <= R1_BAND[1]
            judged.append((f"{label} {c}", ok))
            rows.append(f"{label} {c} (n={blk['series_in_sample']}): 80 % coverage {m['coverage_80']} -> {'in' if ok else 'outside'} band")
    if judged:
        add("R1", "rule 3's 80 % ranges cover 75 to 85 % of holdout values per class, judged for classes with >= 100 series (D5): intermittent and lumpy on the 10,000 panel, smooth and erratic on the census",
            "; ".join(rows), "PASS" if all(ok for _, ok in judged) else "FAIL",
            "ranges not validated on real data: " + ", ".join(n for n, ok in judged if not ok) if not all(ok for _, ok in judged) else "")
    else:
        add("R1", "80 % ranges cover 75 to 85 % per class", "not available", "NOT REACHED")
    # B1
    r3 = _t(p10, "rule3")
    if r3 and r3.get("bias_rel") is not None:
        cl = {c: (_t(p10, "rule3", c) or {}).get("bias_rel") for c in CLASS_ORDER if p10["tables"].get(c)}
        add("B1", f"overall bias (mean forecast minus mean actual, over mean actual) of rule 3 at 10,000 series no lower than {B1_FLOOR:+.2f}",
            f"overall {r3['bias_rel']:+.4f}; per class " + ", ".join(f"{c} {v:+.4f}" for c, v in cl.items() if v is not None),
            "PASS" if r3["bias_rel"] >= B1_FLOOR else "FAIL",
            "" if r3["bias_rel"] >= B1_FLOOR else "under-forecasting; classes below the floor: " + ", ".join(c for c, v in cl.items() if v is not None and v < B1_FLOOR))
    else:
        add("B1", "overall bias no lower than -5 %", "not available", "NOT REACHED")
    return out


def timing_table(res: dict) -> dict:
    """Seconds, series/s, per-stage seconds and memory per (panel, method), and the log-log slope of seconds vs series."""
    rows, fits = [], {}
    for label, p in res["panels"].items():
        for m, r in p["runs"].items():
            t = (r.get("timing") or {}).get("seconds") or r.get("partial_seconds") or {}
            ex = (r.get("timing") or {}).get("execution") or {}
            w = r.get("watch") or {}
            rows.append({"panel": label, "method": m, "series": p["panel"]["counts"]["series"], "status": r.get("status"), "wall_seconds": r.get("wall_seconds"),
                         "stopped_after_seconds": r.get("stopped_after_seconds"), "stopped_reason": r.get("stopped_reason"), "series_per_second": r.get("series_per_second"),
                         "stage_seconds": {k: t.get(k) for k in ("load", "classify", "backtest_total", "selection", "tail_total", "calibration", "holdout", "issue", "write") if k in t},
                         "peak_footprint_total_mb": w.get("peak_footprint_total_mb"), "peak_footprint_parent_mb": w.get("peak_footprint_parent_mb"),
                         "parent_peak_rss_mb": ex.get("parent_peak_rss_mb", r.get("peak_rss_mb")), "worker_peak_rss_mb_sum": ex.get("worker_peak_rss_mb_sum"),
                         "swap_used_gb_max": w.get("swap_used_gb_max"), "free_disk_gb_min": w.get("free_disk_gb_min")})
    for m in ("rule3", "rule1"):
        pts = sorted((x["series"], x["wall_seconds"]) for x in rows if x["method"] == m and x["panel"].startswith("n") and x["status"] == "finished" and x["wall_seconds"])
        if len(pts) >= 2:
            lx, ly = np.log([a for a, _ in pts]), np.log([b for _, b in pts])
            fits[m] = {"sizes": [a for a, _ in pts], "seconds": [b for _, b in pts], "slope": _r(np.polyfit(lx, ly, 1)[0], 3)}
    return {"rows": rows, "loglog_slope": fits}


def versions() -> dict:
    import pyarrow
    import scipy
    from tools import scale_bench as SB
    return {**SB.hardware(), "pandas": pd.__version__, "numpy": np.__version__, "pyarrow": pyarrow.__version__, "scipy": scipy.__version__}


def cmd_score(window: str, work: Path, dest: Path = DEST, derived: Path = DERIVED, final_ok: bool = False) -> dict:
    win = window_of(window, final_ok)
    runs = json.loads((work / window / "runs.json").read_text())
    samp = json.loads((derived / f"samples_{window}.json").read_text())
    res = {"window": window, "label": f"{window} window (may be looked at; not the test)" if window == "development" else window,
           "generated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "versions": versions(),
           "sample": {k: samp[k] for k in ("seed", "rule", "eligible", "population", "quotas", "lists", "file_sha256")},
           "notes": {"coverage_50": "not available on the scale path: rule2.py computes 50 % bounds and drops them before any file "
                                    "(forecast_worker/scale/rule2.py, '50 % is used by no later table or file'); rule 1 and the default "
                                    "path write one range (80 %) only",
                     "pinball": "pinball_10 / pinball_90 use the 80 % range's lower / upper bound as the 10 % / 90 % quantile (assumes the "
                                "range is the central 80 % interval); pinball_50_point uses the point forecast, which is a mean, not a median. "
                                "Mean pinball loss in bottles per point.",
                     "mase": "decision D2: MASE only in the smooth + erratic census and in classes with >= 100 series",
                     "dollars": "decision D3: each series weighted by sum(sales_dollars) / sum(bottles) over the 52 weeks before the holdout",
                     "classes": "per-class tables use the sample's class (I2 profile, history to the holdout start); the worker classifies "
                                "at its first backtest origin and can differ (agreement reported)",
                     "common_points": "every method's figures in a table are on the points all methods of that panel forecast",
                     "ma13": "the scale path fits moving_average_13 only for series it classes intermittent / lumpy; for the others the "
                             "harness computes the same 13-week average at the same holdout origins (checked equal to the worker's "
                             "rows where both exist; no range for the filled points)"},
           "panels": {}}
    for label in sorted(runs):
        res["panels"][label] = score_panel(work / window / label, runs[label], win.holdout_start)
    if window == "final":
        for label, nn in (("n100", 100), ("n1000", 1_000), ("n10000", 10_000), ("n100000", 100_000)):
            for m in NOT_RUN_BY_DESIGN.get(nn, ()):
                if label in res["panels"]:
                    res["panels"][label]["runs"].setdefault(m, {"status": "not run by design"})
        res["claims"] = claims(res)
        res["timing_table"] = timing_table(res)
        res["not_run_by_design"] = {str(n): list(v) for n, v in NOT_RUN_BY_DESIGN.items()}
        res["claim_rules_note"] = ("rules in `claims()` of tools/iowa_bench.py, committed before the final sample; A2 and R1 readings are stated there; "
                                   "verdicts are computed from this file")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"results_{window}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (dest / f"results_{window}.md").write_text(render(res))
    return res


# ------------------------------------------------------------------------------------------------------------- render
def _f(v):
    return "—" if v is None else (f"{v:,}" if isinstance(v, int) else str(v))


def render(res: dict) -> str:
    v = res["versions"]
    tag = "development window" if res["window"] == "development" else res["window"]
    L = [f"# Iowa benchmark results: {res['label']}", "",
         f"Generated {res['generated_utc']} by `tools/iowa_bench.py score` from the run records. Commit `{v['commit'][:7]}`"
         f"{' (worker code uncommitted)' if v['worker_code_dirty'] else ''}; {v['cpu']}, {v['cores']} cores, {v['memory_gb']} GB; python {v['python']}, "
         f"pandas {v['pandas']}, numpy {v['numpy']}, pyarrow {v['pyarrow']}, scipy {v['scipy']}, statsforecast {v['statsforecast']}, "
         f"mlforecast {v['mlforecast']}, lightgbm {v['lightgbm']}. **Every number here is {tag}.**", "",
         "## Samples (seed 20261114, decision D1 proportional, nested; D2 census)", "",
         "| list | series | smooth | erratic | intermittent | lumpy | sha256 of sorted ids |", "|---|---:|---:|---:|---:|---:|---|"]
    for k, x in res["sample"]["lists"].items():
        b = x["by_class"]
        L.append(f"| {k} | {x['series']:,} | {b['smooth']} | {b['erratic']} | {b['intermittent']:,} | {b['lumpy']:,} | `{x['sha256_of_sorted_ids'][:16]}…` |")
    if res.get("claims"):
        L += ["", "## Claims (computed from this file by `claims()`; final window; one look)", "",
              "| claim | pass rule | measured | verdict | note |", "|---|---|---|---|---|"]
        for c in res["claims"]:
            L.append(f"| {c['claim']} | {c['rule']} | {c['measured']} | **{c['verdict']}** | {c['note']} |")
        tt = res["timing_table"]
        L += ["", "## Timing and memory", "",
              "| panel | method | series | status | wall s | series/s | load | classify | backtest | selection | tail | calibration | holdout | issue | write | peak footprint MB (parent + workers) | parent footprint MB | parent RSS MB | workers RSS MB (sum) | swap max GB | free disk min GB |",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for x in tt["rows"]:
            st = x["stage_seconds"]
            g = lambda k: f"{st[k]:.1f}" if isinstance(st.get(k), (int, float)) else "—"
            wall = x["wall_seconds"] if x["wall_seconds"] is not None else (f"stopped at {x['stopped_after_seconds']} ({x['stopped_reason']})" if x["status"] == "stopped" else "—")
            L.append(f"| {x['panel']} | {x['method']} | {x['series']:,} | {x['status']} | {_f(wall)} | {_f(x['series_per_second'])} | " + " | ".join(g(k) for k in
                     ("load", "classify", "backtest_total", "selection", "tail_total", "calibration", "holdout", "issue", "write")) +
                     f" | {_f(x['peak_footprint_total_mb'])} | {_f(x['peak_footprint_parent_mb'])} | {_f(x['parent_peak_rss_mb'])} | {_f(x['worker_peak_rss_mb_sum'])} | {_f(x['swap_used_gb_max'])} | {_f(x['free_disk_gb_min'])} |")
        L += ["", "Log-log fit of wall seconds on series (sizes 100 to 100,000 that finished; the panels are nested proportional samples): " +
              "; ".join(f"{m}: slope {f['slope']} over sizes {f['sizes']}, seconds {f['seconds']}" for m, f in tt["loglog_slope"].items()) +
              ". One machine (Apple M4 laptop), not a server; one run per cell.", ""]
    L += ["", "Notes: " + " ".join(f"**{k}:** {t}." for k, t in res["notes"].items()), ""]
    for label, p in res["panels"].items():
        c = p["panel"]["counts"]
        L += [f"## Panel `{label}` ({tag})", "",
              f"{c['series']:,} series, {c['rows']:,} weekly rows; zero-filled weeks {c['zero_filled_weeks']:,}; negative weeks set to 0: "
              f"{c['negative_weeks_set_to_zero_before_holdout']} before the holdout, {c['negative_weeks_set_to_zero_in_holdout']} in it; "
              f"source rows after the last week read: {c['source_rows_after_last_week_dropped']}. Leak check: {p['panel']['leak_check']['ok']} "
              f"(last week {p['panel']['leak_check']['max_week_start']}, holdout from {p['panel']['leak_check']['holdout_first']}). "
              f"Common holdout points: {p['common_points']['points']:,} ({p['common_points']['series']:,} series).", "",
              "### Runs", "", "| method | status | wall s | series/s | parent peak MB | workers peak MB (sum) | load | classify | backtest | selection | tail | calibration | holdout | issue | write |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for m, r in p["runs"].items():
            t = (r.get("timing") or {}).get("seconds") or r.get("partial_seconds") or {}
            ex = (r.get("timing") or {}).get("execution") or {}
            g = lambda k: f"{t[k]:.1f}" if isinstance(t.get(k), (int, float)) else "—"
            wall = r.get("wall_seconds") if r.get("wall_seconds") is not None else (f"stopped at {r.get('stopped_after_seconds')}" if r.get("status") == "stopped" else "—")
            L.append(f"| {m} | {r.get('status')} | {wall} | {_f(r.get('series_per_second'))} | {ex.get('parent_peak_rss_mb', r.get('peak_rss_mb', '—'))} | "
                     f"{ex.get('worker_peak_rss_mb_sum', '—')} | {g('load')} | {g('classify')} | {g('backtest_total')} | {g('selection')} | {g('tail_total')} | "
                     f"{g('calibration')} | {g('holdout')} | {g('issue')} | {g('write')} |")
        L += [""] + [f"- {m}: {r.get('status')}" + (f" at {r.get('stopped_after_seconds')} s: {r.get('stopped_reason')}" if r.get("status") == "stopped" else "") for m, r in p["runs"].items()
                     if r.get("status") not in ("finished",)]
        L += ["", "Selected: " + "; ".join(f"{m} {(r.get('holdout_info') or {}).get('selected')}" for m, r in p["runs"].items() if r.get("holdout_info")), ""]
        cols = ["rmsse", "mase", "bias_rel", "wape_bottles", "wape_dollars", "coverage_80", "ranged_80", "coverage_90", "ranged_90", "width_80",
                "pinball_10", "pinball_50_point", "pinball_90", "points", "series"]
        L += ["### All series, common points", "", "| method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        for m, x in p["tables"]["all"].items():
            L.append(f"| {m} | " + " | ".join(_f(x.get(k)) if k != "mase" or "mase" in x else "too few series" for k in cols) + " |")
        d7 = ["bias_rel", "above_80", "below_80", "coverage_80", "above_90", "below_90", "coverage_90", "coverage_50", "ranged_50", "above_50", "below_50"]
        if any("above_80" in x for x in p["tables"]["all"].values()):
            L += ["", "### D7: bias with sign, and the share of actuals above the upper / below the lower bound", "",
                  "| scope | method | " + " | ".join(d7) + " |", "|---|---|" + "---:|" * len(d7)]
            for scope, blk in [("overall", p["tables"]["all"])] + [(c, p["tables"][c]["methods"]) for c in CLASS_ORDER if p["tables"].get(c)]:
                for m, x in blk.items():
                    L.append(f"| {scope} | {m} | " + " | ".join(_f(x.get(k)) for k in d7) + " |")
        if p.get("info_only_v1"):
            L += ["", "### Information only (not part of any claim): rule 3 with calibration v3 (default) vs v1, same points", "",
                  "| scope | calibration | rmsse | bias | coverage 80 | above 80 | below 80 | width 80 | coverage 90 | above 90 | below 90 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for m, tb in p["info_only_v1"].items():
                for scope, blk in [("overall", tb["overall"])] + list(tb["classes"].items()):
                    for name, x in blk.items():
                        L.append(f"| {scope} | {'v3 (rule3)' if name == 'rule3' else 'v1 (' + name + ')'} | " + " | ".join(_f(x.get(k)) for k in
                                 ("rmsse", "bias_rel", "coverage_80", "above_80", "below_80", "width_80", "coverage_90", "above_90", "below_90")) + " |")
        L += ["", "### Per class (sample class; D5: verdicts only with >= 100 series)", "",
              "| class | series | verdict allowed | method | rmsse | mase | bias | wape | coverage 80 (n) | width 80 |", "|---|---:|---|---|---:|---:|---:|---:|---|---:|"]
        for c in CLASS_ORDER:
            x = p["tables"].get(c)
            if not x:
                continue
            for m, y in x["methods"].items():
                L.append(f"| {c} | {x['series_in_sample']} | {x['verdict_allowed_D5']} | {m} | {_f(y.get('rmsse'))} | "
                         f"{_f(y.get('mase')) if 'mase' in y else 'too few series'} | {_f(y.get('bias_rel'))} | {_f(y.get('wape_bottles'))} | "
                         f"{_f(y.get('coverage_80'))} ({_f(y.get('ranged_80'))}) | {_f(y.get('width_80'))} |")
        if p.get("paired"):
            L += ["", "### Paired comparisons (per-series squared scaled error, A - B)", "",
                  "| comparison | series | mean A | mean B | mean diff | bootstrap 95 % CI | Wilcoxon p | A better / B better | RMSSE A | RMSSE B | gap % |",
                  "|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|"]
            for k, y in p["paired"].items():
                if not y.get("series"):
                    continue
                L.append(f"| {k} | {y['series']} | {y['mean_sse_scaled_a']} | {y['mean_sse_scaled_b']} | {y['mean_diff_a_minus_b']} | {y['bootstrap_95ci']} | "
                         f"{_f(y['wilcoxon_p'])} | {y['series_a_better']} / {y['series_b_better']} | {y['rmsse_a']} | {y['rmsse_b']} | {y['rmsse_gap_pct']} |")
        if p.get("ma13_fill"):
            L += ["", f"13-week average: worker rows for series it classes slow; filled by the harness for the rest: {p['ma13_fill']} (filled points carry no range)."]
        if p.get("class_agreement_sample_vs_worker"):
            a = p["class_agreement_sample_vs_worker"]
            L += ["", f"Class agreement, sample (I2) vs worker (first backtest origin): {a['same']} of {a['series']}; {a['cross']}."]
        L += ["", "Point checks: " + "; ".join(f"{m}: {x['points']} points, missing actual {x['missing_actual']}, max |worker y - panel y| "
                                               f"{x['max_abs_diff_worker_y_vs_panel']}, duplicates {x['duplicate_points']}" for m, x in p["point_checks"].items()), ""]
    return "\n".join(L)


# --------------------------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["sample", "panel", "run", "score"])
    ap.add_argument("--window", required=True, choices=["development", "final"])
    ap.add_argument("--n", type=int); ap.add_argument("--census", action="store_true")
    ap.add_argument("--work"); ap.add_argument("--only", default="")
    ap.add_argument("--no-prune", action="store_true")
    ap.add_argument("--final-ok", action="store_true", help="allow the final window (step I5 only)")
    a = ap.parse_args(argv)
    if a.window == "final" and not a.final_ok:
        raise SystemExit("final window: refused unless --final-ok is given (step I5 only)")
    fo = a.final_ok
    if a.cmd == "sample":
        print(json.dumps(cmd_sample(a.window, fo)["lists"], indent=1)); return 0
    work = Path(a.work)
    if a.cmd in ("panel", "run") and not a.census and a.n not in SIZES:
        raise SystemExit(f"--n must be one of {SIZES} or --census")
    if a.cmd == "panel":
        print(json.dumps(cmd_panel(a.window, a.n, a.census, work, final_ok=fo), indent=1)); return 0
    if a.cmd == "run":
        cmd_run(a.window, a.n, a.census, work, [x for x in a.only.split(",") if x] or None, not a.no_prune, final_ok=fo); return 0
    cmd_score(a.window, work, final_ok=fo); return 0


if __name__ == "__main__":
    raise SystemExit(main())
