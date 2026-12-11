"""Benchmark of the scale path (forecast_worker/scale) against the default path on seeded synthetic weekly panels.

    python -m tools.scale_bench all --work DIR [--sizes 100,1000,10000] [--workers 1,2,4,6] [--label L] [--out DIR]
                                    [--default-sizes 100,1000] [--include OLD_results.json:LABEL] [--compare-step1 DIR]
    python -m tools.scale_bench reuse --work DIR --n 1000 [--workers 6] [--out DIR]   # issue refit vs reuse, scored
    python -m tools.scale_bench gen --n 1000 --out DIR          # one panel
    python -m tools.scale_bench one --path scale|default --data DIR --out DIR [--params JSON]

Synthetic panel (seed 20261114 + n): weekly series ending on one Monday, 156-260 weeks long; 80 % smooth (log-normal
level, linear trend of -0.3..+0.3 % a week, yearly sine of 0-40 % with a random phase, Poisson noise), 20 % intermittent
(Poisson rate 0.05-0.8 a week); every row published 9 days after its week starts (gap 1 is the measured lag).
Each run is one fresh subprocess; `workers` = statistical-fit worker processes (step 2; 1 = in-process, step 1). Peak
memory: the parent's ru_maxrss and the sum of the workers' ru_maxrss (each worker reports its own). Accuracy is computed by ONE
function for both paths from their own holdout forecasts: MASE and RMSSE of the selected model and of seasonal naive on
the same points, bias, and the 80 % prequential range record (coverage and n per horizon) of each path.
Outputs: results.json and results.md in --out (default docs/forecast/scale-bench/; nothing is written anywhere else;
the panels and run folders stay in --work). Every run also records the sha256 of each result file (all but
scale_timing.json) so equality across worker counts is shown, not assumed.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "forecast" / "scale-bench"
END = pd.Timestamp("2026-09-28")          # a Monday
ANSWERS = {"quantity_columns": {"qty": "units"}, "missing_weeks": "missing"}
BASE = {"frequency": "weekly", "answers": ANSWERS}


def synth(n: int, seed: int | None = None, intermittent: float = 0.2) -> pd.DataFrame:
    rng = np.random.default_rng(20261114 + n if seed is None else seed)
    rows = []
    for i in range(n):
        weeks = int(rng.integers(156, 261))
        t = np.arange(weeks)
        if rng.random() < intermittent:
            mean = np.full(weeks, rng.uniform(0.05, 0.8)) * (1 + 0.2 * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 6.3)))
        else:
            level = float(np.exp(rng.normal(3.0, 1.0)))
            trend = 1 + rng.uniform(-0.003, 0.003) * t
            season = 1 + rng.uniform(0, 0.4) * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 6.3))
            mean = np.clip(level * trend * season, 0.05, None)
        y = rng.poisson(mean).astype(float)
        start = END - pd.Timedelta(weeks=weeks - 1)
        rows.append(pd.DataFrame({"series_id": f"S{i:05d}", "week_start": pd.date_range(start, periods=weeks, freq="W-MON"), "qty": y}))
    df = pd.concat(rows, ignore_index=True)
    df["available_at"] = (df.week_start + pd.Timedelta(days=9)).dt.strftime("%Y-%m-%dT00:00:00Z")
    df["week_start"] = df.week_start.dt.strftime("%Y-%m-%d")
    return df


def synth_mix(n: int, seed: int | None = None) -> pd.DataFrame:
    """Step 3a panel (seed 20261115 + n): a controlled demand-class mix, a quarter each of
    smooth   - as synth's smooth series (level, trend, yearly season, Poisson noise);
    erratic  - every week sells, sizes negative binomial with mean 5-60 and dispersion 0.5-1.5 (CV2 of sizes >= ~0.5);
    intermittent - Poisson rate 0.05-0.8 a week (as synth's intermittent series);
    lumpy    - a sale in 10-45 % of weeks, size 1 + negative binomial (mean 4-30, dispersion 0.3-0.8).
    The generating class is NOT given to the engine; it classifies from the data (generated and measured classes can
    differ near the cut-offs)."""
    rng = np.random.default_rng(20261115 + n if seed is None else seed)
    rows = []
    for i in range(n):
        weeks = int(rng.integers(156, 261))
        t = np.arange(weeks)
        kind = i % 4
        season = 1 + rng.uniform(0, 0.4) * np.sin(2 * np.pi * t / 52 + rng.uniform(0, 6.3))
        if kind == 0:
            mean = np.clip(float(np.exp(rng.normal(3.0, 1.0))) * (1 + rng.uniform(-0.003, 0.003) * t) * season, 0.05, None)
            y = rng.poisson(mean)
        elif kind == 1:
            m, k = rng.uniform(5, 60), rng.uniform(0.5, 1.5)
            mu = m * season
            y = 1 + rng.negative_binomial(k, k / (k + mu))
        elif kind == 2:
            y = rng.poisson(np.full(weeks, rng.uniform(0.05, 0.8)) * season)
        else:
            pz, m, k = rng.uniform(0.10, 0.45), rng.uniform(4, 30), rng.uniform(0.3, 0.8)
            y = (rng.random(weeks) < pz) * (1 + rng.negative_binomial(k, k / (k + m), size=weeks))
        start = END - pd.Timedelta(weeks=weeks - 1)
        rows.append(pd.DataFrame({"series_id": f"S{i:05d}", "week_start": pd.date_range(start, periods=weeks, freq="W-MON"),
                                  "qty": np.asarray(y, dtype=float), "generated_as": ["smooth", "erratic", "intermittent", "lumpy"][kind]}))
    df = pd.concat(rows, ignore_index=True)
    df["available_at"] = (df.week_start + pd.Timedelta(days=9)).dt.strftime("%Y-%m-%dT00:00:00Z")
    df["week_start"] = df.week_start.dt.strftime("%Y-%m-%d")
    return df


M5_LAST_DEV_DAY = pd.Timestamp("2016-05-22")        # d_1941; d_1942-d_1969 (2016-05-23..06-19) are the RESERVED final block


def m5_weekly(out: Path, n_items: int = 100, seed: int = 20261112, exclude_seed: int | None = None,
              exclude_draws: list[dict] | None = None) -> Path:
    """M5 development period only, aggregated to Monday weeks, written as sales_weekly.csv.

    Reads ONLY calendar.csv rows 1-1941 and sales_train_evaluation.csv (d_1..d_1941): the file holding the reserved
    block (sales_test_evaluation.csv) is never opened. The subset is the thesis laptop subset (n_items item_ids drawn with
    random.Random(seed) from the sorted 3,049, all 10 stores; experiments.datasets.load_m5's rule, reimplemented here
    without reading the test file). Weeks: complete Monday-Sunday weeks 2011-01-31 .. 2016-05-16 (the last ends on
    2016-05-22 = d_1941); leading zero weeks before a series' first sale removed; available the day after the week ends.
    Asserts that no date after 2016-05-22 exists anywhere in the frame before it is written."""
    import random
    from forecast_worker.experiments.datasets import _m5_extract, data_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out / "sales_weekly.csv").exists():
        return out
    root = data_dir()
    cal = pd.read_csv(root / "m5/extracted/calendar.csv", usecols=["date"], parse_dates=["date"], nrows=1941)
    assert len(cal) == 1941 and cal.date.max() == M5_LAST_DEV_DAY, "calendar cut"
    wide = pd.read_csv(_m5_extract(root, "sales_train_evaluation.csv"))
    days = [c for c in wide.columns if c.startswith("d_")]
    assert days[-1] == "d_1941" and len(days) == 1941, "train file must end at d_1941"
    items = sorted(wide["item_id"].unique())
    excluded = set(random.Random(int(exclude_seed)).sample(items, int(n_items))) if exclude_seed is not None else set()
    for d in exclude_draws or []:               # SCALE_PATH §9 / §10: earlier subsets re-drawn by their own rule, all excluded
        excluded |= _m5_drawn(items, d)
    pool = [i for i in items if i not in excluded]                 # step 3b: items disjoint from an earlier subset
    keep = set(random.Random(int(seed)).sample(pool, int(n_items))) if n_items else set(pool)
    assert not keep & excluded
    wide = wide[wide.item_id.isin(keep)]
    ids = (wide.item_id + "_" + wide.store_id).to_numpy()
    vals = wide[days].to_numpy(float)                               # [series, day]
    dates = cal.date.to_numpy("datetime64[ns]")
    assert pd.Timestamp(dates.max()) <= M5_LAST_DEV_DAY
    first_monday = pd.Timestamp("2011-01-31")
    i0 = int(np.searchsorted(dates, first_monday.to_datetime64()))
    nweeks = (len(days) - i0) // 7
    assert pd.Timestamp(dates[i0 + nweeks * 7 - 1]) == M5_LAST_DEV_DAY
    wk = vals[:, i0:i0 + nweeks * 7].reshape(len(ids), nweeks, 7).sum(axis=2)
    starts = pd.date_range(first_monday, periods=nweeks, freq="W-MON")
    frames = []
    for k, sid in enumerate(ids):
        nz = np.flatnonzero(wk[k] > 0)
        if not len(nz):
            continue
        a = nz[0]
        frames.append(pd.DataFrame({"series_id": sid, "week_start": starts[a:], "qty": wk[k, a:]}))
    df = pd.concat(frames, ignore_index=True)
    assert (df.week_start + pd.Timedelta(days=6)).max() <= M5_LAST_DEV_DAY, "reserved block must never be read"
    df["available_at"] = (df.week_start + pd.Timedelta(days=7)).dt.strftime("%Y-%m-%dT00:00:00Z")
    df["week_start"] = df.week_start.dt.strftime("%Y-%m-%d")
    df.to_csv(out / "sales_weekly.csv", index=False)
    (out / "m5_cut.json").write_text(json.dumps({"last_day_read": str(M5_LAST_DEV_DAY.date()), "files_read": ["calendar.csv (rows 1-1941)", "sales_train_evaluation.csv"],
                                                 "series": int(df.series_id.nunique()), "weeks": int(nweeks), "n_items": n_items, "seed": seed,
                                                 "items_excluded_from_seed": exclude_seed, "items_excluded": len(excluded),
                                                 "items_sha256": __import__("hashlib").sha256(",".join(sorted(keep)).encode()).hexdigest(),
                                                 **({"exclude_draws": exclude_draws} if exclude_draws else {})}, indent=1) + "\n")
    return out


def _m5_drawn(items: list, d: dict) -> set:
    """The items of one earlier draw, re-drawn by its own rule: Random(seed).sample from the sorted items minus the draw
    of exclude_seed (if any) minus every draw in its own exclude_draws (if any; SCALE_PATH §10: m5c excluded 3a and 3b)."""
    import random
    out = set(random.Random(int(d["exclude_seed"])).sample(items, int(d["n_items"]))) if d.get("exclude_seed") else set()
    for e in d.get("exclude_draws") or []:
        out |= _m5_drawn(items, e)
    return set(random.Random(int(d["seed"])).sample(sorted(set(items) - out), int(d["n_items"])))


def gen(n: int, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "sales_weekly.csv").exists():
        synth(n).to_csv(out / "sales_weekly.csv", index=False)
    return out


def one(path: str, data: Path, out: Path, extra: dict) -> dict:
    """Runs in its own process. Writes out/run.json with wall time, peak memory and the summary."""
    out.mkdir(parents=True, exist_ok=True)
    params = {**BASE, **extra}
    t = time.perf_counter()
    if path == "scale":
        from forecast_worker.scale import evaluate
        res = evaluate(data, out, params)
    else:
        from forecast_worker.evaluate import evaluate
        res = evaluate(data, out, params)
    wall = time.perf_counter() - t
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rec = {"path": path, "wall_seconds": round(wall, 2), "peak_rss_mb": round(rss / 2**20 if sys.platform == "darwin" else rss / 1024, 1),
           "selected": res["summary"]["selected"], "params": {k: v for k, v in extra.items() if k != "scale_progress_file"}, "timing": res.get("timing"), "hashes": hashes(out)}
    (out / "run.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def hashes(out: Path) -> dict:
    """sha256 of every result file of a run (scale_timing.json and run.json are execution records, left out)."""
    import hashlib
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())
            if p.is_file() and p.name not in ("scale_timing.json", "run.json")}


def step1_hashes(out: Path) -> dict:
    """A step-1 run's hashes with the two execution keys step 1 wrote into evaluation_report.json removed (from step 2 the
    report holds results only); every other file as written."""
    import hashlib
    h = hashes(out)
    r = json.loads((out / "evaluation_report.json").read_text()); r.pop("single_core", None); r["settings"].pop("chunk_size", None)
    h["evaluation_report.json"] = hashlib.sha256((json.dumps(r, indent=1, default=str) + "\n").encode()).hexdigest()
    return h


def accuracy(data: Path, out: Path, path: str) -> dict:
    """Holdout accuracy of the selected model vs seasonal naive on the same points + the 80 % range record."""
    rep = json.loads((out / "evaluation_report.json").read_text())
    if rep.get("schema") in ("scale-path-2", "scale-path-3"):
        return accuracy2(data, out, rep)
    sel = rep["selection"]["selected"]
    fc = pd.read_csv(out / "evaluation_forecasts.csv")
    pop = rep["population"]
    hold_from = pd.Timestamp(pop["holdout_from"])
    if path == "scale":
        h = fc[(fc.split == "tail") & fc.origin.isin(pop["holdout_origins"])]
    else:
        h = fc[fc.split == "holdout"]
    h = h[pd.to_datetime(h.ds) >= hold_from]
    sales = pd.read_csv(data / "sales_weekly.csv", parse_dates=["week_start"])
    pre = sales[sales.week_start < hold_from].sort_values(["series_id", "week_start"])
    d = pre.groupby("series_id").qty.diff()
    sc = pd.DataFrame({"u": pre.series_id, "a": d.abs(), "q": d * d}).dropna().groupby("u").agg(a=("a", "mean"), q=("q", "mean"))
    sc = sc.where(sc > 0)
    sn = "seasonal_naive_52"
    keys = ["unique_id", "origin", "ds"]
    a, b = h[h.model == sel], h[h.model == sn]
    common = a[keys].merge(b[keys], on=keys)

    def block(g):
        g = g.merge(common, on=keys)
        e = g.yhat - g.y
        s = sc.reindex(g.unique_id)
        mase = float(np.nanmean(e.abs().to_numpy() / s.a.to_numpy()))
        per = pd.DataFrame({"u": g.unique_id.to_numpy(), "q": (e * e).to_numpy()}).groupby("u").q.mean()
        rmsse = float(np.nanmean(np.sqrt(per / sc.q.reindex(per.index))))
        ranged = g.dropna(subset=["lo", "hi"])
        return {"n": int(len(g)), "mase": round(mase, 4), "rmsse": round(rmsse, 4),
                "bias_rel": round(float(e.mean() / g.y.mean()), 4) if g.y.mean() else None,
                "holdout_coverage_80": round(float(((ranged.y >= ranged.lo) & (ranged.y <= ranged.hi)).mean()), 4) if len(ranged) else None,
                "holdout_ranged_n": int(len(ranged))}
    unc = json.loads((out / "uncertainty_report.json").read_text())
    rec = [{"horizon": x["horizon"], "coverage_80_pct": x.get("coverage_pct"), "n": x.get("n"), "status": x.get("status")}
           for x in unc.get("by_horizon", [])]
    s_blk, b_blk = block(a), block(b)
    return {"selected": sel, "selected_holdout": s_blk, "seasonal_naive_holdout": b_blk,
            "mase_ratio_vs_snaive": round(s_blk["mase"] / b_blk["mase"], 4) if b_blk["mase"] else None,
            "rmsse_ratio_vs_snaive": round(s_blk["rmsse"] / b_blk["rmsse"], 4) if b_blk["rmsse"] else None,
            "range_record": {"status": unc.get("status"), "summary": unc.get("summary"), "by_horizon": rec},
            "cv_comparable_mase": {m: v.get("mase") for m, v in rep["cross_validation"]["comparable"].items()}}


def accuracy2(data: Path, out: Path, rep: dict) -> dict:
    """scale-rule-2 run: the report's per-class holdout tables (every candidate, rule-1 choice, rule-2 choice, like for
    like within the class) and, for continuity with step 1-2, accuracy()'s MASE / RMSSE of the rule-2 selection vs
    seasonal naive on their common holdout points (scales from the panel before the holdout, as accuracy())."""
    sel = rep["selection"]["selected_by_segment"]
    fc = pd.read_csv(out / "evaluation_forecasts.csv")
    pop = rep["population"]
    hold_from = pd.Timestamp(pop["holdout_from"])
    h = fc[(fc.split == "tail") & fc.origin.isin(pop["holdout_origins"]) & (pd.to_datetime(fc.ds) >= hold_from)]
    sales = pd.read_csv(data / "sales_weekly.csv", parse_dates=["week_start"])
    pre = sales[sales.week_start < hold_from].sort_values(["series_id", "week_start"])
    d = pre.groupby("series_id").qty.diff()
    sc = pd.DataFrame({"u": pre.series_id, "a": d.abs(), "q": d * d}).dropna().groupby("u").agg(a=("a", "mean"), q=("q", "mean"))
    sc = sc.where(sc > 0)
    keys = ["unique_id", "origin", "ds"]
    a = h[h.model.to_numpy() == h.demand_class.map(sel).to_numpy()]
    b = h[h.model == "seasonal_naive_52"]
    common = a[keys].merge(b[keys], on=keys)

    def block(g):
        g = g.merge(common, on=keys)
        e = g.yhat - g.y
        s = sc.reindex(g.unique_id)
        per = pd.DataFrame({"u": g.unique_id.to_numpy(), "q": (e * e).to_numpy()}).groupby("u").q.mean()
        r = g.dropna(subset=["lo_80", "hi_80"])
        return {"n": int(len(g)), "mase": round(float(np.nanmean(e.abs().to_numpy() / s.a.to_numpy())), 4),
                "rmsse": round(float(np.nanmean(np.sqrt(per / sc.q.reindex(per.index)))), 4),
                "bias_rel": round(float(e.mean() / g.y.mean()), 4) if g.y.mean() else None,
                "holdout_coverage_80": round(float(((r.y >= r.lo_80) & (r.y <= r.hi_80)).mean()), 4) if len(r) else None,
                "holdout_ranged_n": int(len(r))}
    s_blk, b_blk = block(a), block(b)
    unc = json.loads((out / "uncertainty_report.json").read_text())
    return {"rule": rep["rule"]["id"], "selected": sel, "selected_holdout": s_blk, "seasonal_naive_holdout": b_blk,
            "mase_ratio_vs_snaive": round(s_blk["mase"] / b_blk["mase"], 4) if b_blk["mase"] else None,
            "demand_classes": rep["demand_classes"], "segments": rep["selection"]["segments"],
            "rule1_shadow": {k: rep["selection"]["rule1_shadow"].get(k) for k in ("selected", "reason")} if rep["selection"].get("rule1_shadow") else None,
            "lgbm_objective": rep.get("lgbm_objective"), "holdout_by_class": rep["holdout"]["by_class"], "holdout_overall": rep["holdout"]["overall"],
            "range_record": {"status": unc.get("status"), "summary": unc.get("summary"),
                             "by_horizon": [{"horizon": x["horizon"], "coverage_80_pct": x.get("coverage_pct"), "n": x.get("n"), "status": x.get("status")}
                                            for x in unc.get("by_horizon", [])]},
            "fits": rep.get("fits"), "skipped": rep.get("skipped", {}).get("count")}


def spawn(path: str, data: Path, out: Path, extra: dict, timeout: float | None) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("TYPESAFE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")}
    env["PYTHONPATH"] = str(ROOT)
    cmd = [sys.executable, "-m", "tools.scale_bench", "one", "--path", path, "--data", str(data), "--out", str(out), "--params", json.dumps(extra)]
    t = time.perf_counter()
    prog = out.parent / f"{out.name}.progress.json"
    if path == "scale":
        cmd[-1] = json.dumps({**extra, "scale_progress_file": str(prog)})
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        partial = json.loads(prog.read_text()) if prog.exists() else None
        return {"path": path, "status": "stopped", "stopped_after_seconds": round(time.perf_counter() - t, 1), "timeout": timeout,
                "partial_seconds": partial}
    if p.returncode:
        return {"path": path, "status": "failed", "stderr": p.stderr[-2000:]}
    rec = json.loads((out / "run.json").read_text())
    return {**rec, "status": "finished", "accuracy": accuracy(data, out, path)}


def hardware() -> dict:
    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()
        except OSError:
            return None
    import lightgbm, mlforecast, statsforecast
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "forecast_worker", "tools/scale_bench.py"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    return {"machine": platform.machine(), "cpu": sysctl("machdep.cpu.brand_string"), "cores": os.cpu_count(),
            "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30, 1), "os": platform.platform(), "python": platform.python_version(),
            "statsforecast": statsforecast.__version__, "mlforecast": mlforecast.__version__, "lightgbm": lightgbm.__version__,
            "commit": commit, "worker_code_dirty": dirty}


def _speed(runs: list[dict]) -> None:
    """Speed-up and parallel efficiency vs the workers = 1 run of the same label and size."""
    for r in runs:
        base = next((x for x in runs if x.get("label") == r.get("label") and x["series"] == r["series"] and x.get("workers", 1) == 1
                     and x.get("status") == "finished" and x["path"] == r["path"]), None)
        if base and r.get("status") == "finished" and r.get("wall_seconds"):
            r["speedup"] = round(base["wall_seconds"] / r["wall_seconds"], 2)
            r["efficiency"] = round(r["speedup"] / r.get("workers", 1), 2)


def table(res: dict) -> str:
    hw = res["hardware"]
    L = ["# Scale path benchmark (synthetic weekly panels)", "",
         f"Generated by `tools/scale_bench.py` on {res['ran_at']}. Hardware: {hw['cpu']}, {hw['cores']} cores, {hw['memory_gb']} GB. "
         f"Commit `{hw['commit'][:7]}`{' (worker code uncommitted)' if hw['worker_code_dirty'] else ''}. `workers` = statistical-fit "
         "worker processes (1 = in-process, the step-1 design); rows labelled `step 1` are copied from the step-1 results file.", "",
         "## Time", "",
         "| label | path | workers | series | status | wall s | speed-up | efficiency | series/s | parent MB | workers MB (sum) | pool start | "
         "load | backtest | tail | calibration | selection | issue | write |",
         "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res["runs"]:
        sec = (r.get("timing") or {}).get("seconds") or r.get("partial_seconds") or {}
        ex = (r.get("timing") or {}).get("execution") or {}
        f = lambda k: f"{sec[k]:.1f}" if k in sec else "—"
        wall = r.get("wall_seconds"); n = r["series"]
        L.append(f"| {r.get('label', '—')} | {r['path']} | {r.get('workers', 1)} | {n:,} | {r['status']} | "
                 f"{wall if wall is not None else r.get('stopped_after_seconds', '—')} | {r.get('speedup', '—')} | {r.get('efficiency', '—')} | "
                 f"{round(n / wall, 1) if wall else '—'} | {ex.get('parent_peak_rss_mb', r.get('peak_rss_mb', '—'))} | "
                 f"{ex.get('worker_peak_rss_mb_sum', '—') if ex.get('workers', 1) > 1 else '—'} | {f('pool_start')} | {f('load')} | "
                 f"{f('backtest_total')} | {f('tail_total')} | {f('calibration')} | {f('selection')} | {f('issue')} | {f('write')} |")
    L += ["", "Backtest seconds per model (CPU seconds summed over workers):", ""]
    for r in res["runs"]:
        if r["path"] == "scale" and r.get("timing"):
            L.append(f"- {r.get('label', '—')}, {r.get('workers', 1)} workers, {r['series']:,} series: "
                     + ", ".join(f"{m} {v:.1f}" for m, v in r["timing"]["seconds"]["backtest"].items()))
    if res.get("identity"):
        L += ["", "## Outputs identical across worker counts (sha256 of every result file except scale_timing.json)", "",
              "| series | workers compared | identical | equal to step 1 (commit dee3840) |", "|---:|---|---|---|"]
        for x in res["identity"]:
            L.append(f"| {x['series']:,} | {', '.join(map(str, x['workers']))} | {x['identical']} | {x.get('equal_to_step1', '—')} |")
    L += ["", "## Accuracy next to time (holdout, same points for both models)", "",
          "| label | workers | series | selected | MASE sel | MASE snaive | ratio | RMSSE sel | RMSSE snaive | ratio | bias (rel) | 80% record | n | holdout 80% cov (n) |",
          "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for r in res["runs"]:
        a = r.get("accuracy")
        if not a:
            continue
        s, b, rr = a["selected_holdout"], a["seasonal_naive_holdout"], a["range_record"]
        summ = rr.get("summary") or {}
        L.append(f"| {r.get('label', '—')} | {r.get('workers', 1)} | {r['series']:,} | {a['selected']} | {s['mase']} | {b['mase']} | "
                 f"{a['mase_ratio_vs_snaive']} | {s['rmsse']} | {b['rmsse']} | {a['rmsse_ratio_vs_snaive']} | {s['bias_rel']} | "
                 f"{summ.get('coverage_pct')}% ({rr.get('status')}) | {summ.get('n')} | {s['holdout_coverage_80']} ({s['holdout_ranged_n']}) |")
    if res.get("speedup"):
        L += ["", "## Default path vs scale path on the same panel", ""] + [f"- {x}" for x in res["speedup"]]
    if res.get("reuse"):
        u = res["reuse"]
        L += ["", f"## Issue: re-estimate (default) vs roll the backtest fit forward (option), {u['series']:,} series, {u['workers']} workers", "",
              f"Panel cut {u['cut_weeks']} weeks before its end; issued forecasts scored on the weeks cut off. {u['note']}", "",
              "| issue | issue s | fits at issue | MASE | RMSSE | bias (rel) | 80% coverage (n ranged) | points |", "|---|---:|---:|---:|---:|---:|---|---:|"]
        for k in ("refit", "reuse"):
            x = u[k]
            L.append(f"| {k} | {x['issue_seconds']} | {x['fits_issue']} | {x['mase']} | {x['rmsse']} | {x['bias_rel']} | {x['coverage_80']} ({x['ranged_n']}) | {x['n']} |")
        L.append(f"\nForecasts that differ between the two: {u['differ_share']:.1%} of {u['refit']['n']} points; mean |difference| / mean actual = {u['mean_abs_diff_rel']}.")
    if res.get("sweep"):
        L += ["", "## Settings sweep (step 1, scale path, 1,000 series, one core): time and backtest MASE per candidate", "",
              "| variant | wall s | backtest s | fits | selected | ets | theta | ets_theta | snaive | holdout MASE ratio |", "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
        for v in res["sweep"]:
            m = (v.get("accuracy") or {}).get("cv_comparable_mase", {})
            fits = v.get("fits", {})
            L.append(f"| {v['variant']} | {v.get('wall_seconds')} | {(v.get('timing') or {}).get('seconds', {}).get('backtest_total', '—')} | {fits.get('backtest', '—')} | "
                     f"{v.get('selected')} | {m.get('ets')} | {m.get('theta')} | {m.get('ets_theta')} | {m.get('seasonal_naive_52')} | "
                     f"{(v.get('accuracy') or {}).get('mase_ratio_vs_snaive')} |")
    L += ["", "Notes: " + res["notes"], ""]
    return "\n".join(L)


def reuse(work: Path, n: int, w: int, timeout: float) -> dict:
    """Issue-time re-estimation (default) vs rolling the backtest fit forward (scale_issue_refit = False): the panel is
    cut h + gap weeks before its end, both variants issue from the cut, and the issued forecasts are scored on the cut weeks."""
    cut = 5                                            # weekly h 4 + gap 1
    full = gen(n, work / f"panel_{n}")
    sales = pd.read_csv(full / "sales_weekly.csv")
    end = pd.Timestamp(sales.week_start.max())
    short = work / f"panel_{n}_cut{cut}"
    short.mkdir(parents=True, exist_ok=True)
    sales[pd.to_datetime(sales.week_start) <= end - pd.Timedelta(weeks=cut)].to_csv(short / "sales_weekly.csv", index=False)
    act = sales.assign(ds=pd.to_datetime(sales.week_start))
    hist = act[act.ds <= end - pd.Timedelta(weeks=cut)].sort_values(["series_id", "ds"])
    d = hist.groupby("series_id").qty.diff()
    sc = pd.DataFrame({"u": hist.series_id, "a": d.abs(), "q": d * d}).dropna().groupby("u").agg(a=("a", "mean"), q=("q", "mean"))
    sc = sc.where(sc > 0)
    out, fc = {}, {}
    for k, extra in (("refit", {}), ("reuse", {"scale_issue_refit": False})):
        r = spawn("scale", short, work / f"reuse_{n}_{k}", {**extra, "workers": w, "scale_rule": "scale-rule-1"}, timeout)
        if r["status"] != "finished":
            return {"series": n, "workers": w, "status": r["status"]}
        iss = pd.read_csv(work / f"reuse_{n}_{k}" / "issued_forecast.csv")
        m = iss.assign(ds=pd.to_datetime(iss.period)).merge(act[["series_id", "ds", "qty"]], left_on=["unique_id", "ds"], right_on=["series_id", "ds"])
        e = m.forecast - m.qty
        s = sc.reindex(m.unique_id)
        per = pd.DataFrame({"u": m.unique_id.to_numpy(), "q": (e * e).to_numpy()}).groupby("u").q.mean()
        rg = m.dropna(subset=["lo", "hi"])
        rep = json.loads((work / f"reuse_{n}_{k}" / "evaluation_report.json").read_text())
        out[k] = {"issue_seconds": r["timing"]["seconds"]["issue"], "fits_issue": rep["fits"]["issue"], "n": int(len(m)),
                  "selected": r["selected"],
                  "mase": round(float(np.nanmean(e.abs().to_numpy() / s.a.to_numpy())), 4),
                  "rmsse": round(float(np.nanmean(np.sqrt(per / sc.q.reindex(per.index)))), 4),
                  "bias_rel": round(float(e.mean() / m.qty.mean()), 4),
                  "coverage_80": round(float(((rg.qty >= rg.lo) & (rg.qty <= rg.hi)).mean()), 4) if len(rg) else None, "ranged_n": int(len(rg))}
        fc[k] = m.set_index(["unique_id", "horizon"]).forecast
    both = pd.concat([fc["refit"], fc["reuse"]], axis=1, keys=["a", "b"]).dropna()
    diff = (both.a - both.b).abs()
    return {"series": n, "workers": w, "cut_weeks": cut, **out, "differ_share": float((diff > 0).mean()),
            "mean_abs_diff_rel": round(float(diff.mean() / act.qty.mean()), 4),
            "note": "Same evaluation and selection in both (the issue step is the only difference); one cut, one synthetic panel: "
                    "indicative, not a general accuracy claim."}


def gen_mix(n: int, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "sales_weekly.csv").exists():
        synth_mix(n).to_csv(out / "sales_weekly.csv", index=False)
    return out


def step3a(cmd: str, work: Path, dest: Path, sizes: list[int], ws: list[int], timeout: float, n_items: int) -> None:
    """mix: synthetic class-mix panels x workers; m5: M5 development weeks; gap100: step 1's 100-series panel under
    scale-rule-2 vs the default path's recorded holdout (results.json). Sections are merged into results_3a.json."""
    path = dest / "results_3a.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    runs = []
    if cmd == "mix":
        for n in sizes:
            data = gen_mix(n, work / f"mix_{n}")
            gen_cls = pd.read_csv(data / "sales_weekly.csv", usecols=["series_id", "generated_as"]).drop_duplicates("series_id")
            for w in ws:
                r = spawn("scale", data, work / f"mix_{n}_w{w}", {"workers": w, "scale_rule": "scale-rule-2", "scale_calibration": "v1"}, timeout)
                if r.get("status") == "finished":
                    got = pd.read_csv(work / f"mix_{n}_w{w}" / "demand_classes.csv").merge(gen_cls, left_on="unique_id", right_on="series_id")
                    r["generated_vs_measured"] = {f"{g}->{c}": int(k) for (g, c), k in got.groupby(["generated_as", "demand_class"]).size().items()}
                runs.append({"panel": "synthetic mix", "series": n, "workers": w, **r})
                print(json.dumps({k: runs[-1].get(k) for k in ("series", "workers", "status", "wall_seconds")}), flush=True)
    elif cmd == "m5":
        data = m5_weekly(work / f"m5_weekly_{n_items}", n_items)
        cut = json.loads((data / "m5_cut.json").read_text())
        for w in ws:
            r = spawn("scale", data, work / f"m5_{n_items}_w{w}", {"workers": w, "scale_rule": "scale-rule-2", "scale_calibration": "v1"}, timeout)
            runs.append({"panel": "M5 development weeks (exploratory)", "series": cut["series"], "workers": w, "m5_cut": cut, **r})
            print(json.dumps({k: runs[-1].get(k) for k in ("series", "workers", "status", "wall_seconds")}), flush=True)
    elif cmd == "gap100":
        data = gen(100, work / "panel_100")
        old = json.loads((OUT / "results.json").read_text())["runs"]
        d = next(x for x in old if x["path"] == "default" and x["series"] == 100 and x.get("status") == "finished")
        r1 = next(x for x in old if x["path"] == "scale" and x["series"] == 100 and x.get("workers", 1) == 1 and x.get("status") == "finished")
        for w in ws:
            r = spawn("scale", data, work / f"gap100_w{w}", {"workers": w, "scale_rule": "scale-rule-2", "scale_calibration": "v1"}, timeout)
            runs.append({"panel": "step-1 synthetic 100", "series": 100, "workers": w, **r,
                         "default_path_recorded": {"selected": d["accuracy"]["selected"], **d["accuracy"]["selected_holdout"]},
                         "scale_rule1_recorded": {"selected": r1["accuracy"]["selected"], **r1["accuracy"]["selected_holdout"]}})
    if cmd == "mix" and cmd in res:          # keep earlier sizes' runs (one size per call keeps memory low)
        runs = [r for r in res[cmd]["runs"] if r["series"] not in sizes] + runs
    hashes_by = {}
    for r in runs:
        hashes_by.setdefault((r["panel"], r["series"]), []).append(r.get("hashes"))
    ident = [{"panel": k[0], "series": k[1], "runs": len(v), "identical": all(x == v[0] for x in v) and v[0] is not None} for k, v in hashes_by.items()]
    res[cmd] = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "hardware": hardware(), "runs": runs, "identity": ident}
    path.write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


def table3a(res: dict) -> str:
    """results_3a.md from results_3a.json (every number copied from the run files)."""
    L = ["# Scale path step 3a benchmark (scale-rule-2)", "",
         "Generated by `tools/scale_bench.py` (mix / m5 / gap100, then render3a). M5 = development weeks only "
         "(2011-01-31 .. 2016-05-22; the reserved block d_1942-d_1969 is never read): an EXPLORATORY development result on "
         "data whose development period the thesis already used.", ""]
    for cmd in ("mix", "m5", "gap100"):
        if cmd not in res:
            continue
        sec = res[cmd]; hw = sec["hardware"]
        L += [f"## {cmd}", "", f"Ran {sec['ran_at']} on {hw['cpu']}, commit `{hw['commit'][:7]}`{' (worker code uncommitted)' if hw['worker_code_dirty'] else ''}.", "",
              "| panel | series | workers | status | wall s | classify | backtest | selection | tail | calibration | holdout | issue | write | parent MB | workers MB |",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sec["runs"]:
            t = (r.get("timing") or {}).get("seconds") or r.get("partial_seconds") or {}
            ex = (r.get("timing") or {}).get("execution") or {}
            f = lambda k: f"{t[k]:.1f}" if isinstance(t.get(k), (int, float)) else "—"
            L.append(f"| {r['panel']} | {r['series']:,} | {r['workers']} | {r['status']} | {r.get('wall_seconds', r.get('stopped_after_seconds', '—'))} | "
                     f"{f('classify')} | {f('backtest_total')} | {f('selection')} | {f('tail_total')} | {f('calibration')} | {f('holdout')} | {f('issue')} | {f('write')} | "
                     f"{ex.get('parent_peak_rss_mb', '—')} | {ex.get('worker_peak_rss_mb_sum', '—') if ex.get('workers', 1) > 1 else '—'} |")
        L += ["", "Backtest seconds per candidate (summed over workers): "]
        for r in sec["runs"]:
            bt = ((r.get("timing") or {}).get("seconds") or {}).get("backtest")
            if bt:
                L.append(f"- {r['series']:,} series, {r['workers']} workers: " + ", ".join(f"{m} {v:.1f}" for m, v in bt.items()))
        L += ["", "Outputs identical across worker counts (sha256 of every result file except scale_timing.json; includes LightGBM "
              "with threads = workers): " + "; ".join(f"{x['series']:,} series, {x['runs']} runs: {x['identical']}" for x in sec["identity"]), ""]
        seen = set()
        for r in sec["runs"]:
            a = r.get("accuracy")
            if not a or r["series"] in seen:
                continue
            seen.add(r["series"])
            dc = a["demand_classes"]
            L += [f"### {r['panel']}, {r['series']:,} series", "",
                  "Classes (share): " + ", ".join(f"{k} {v:.1%} ({dc['count'][k]})" for k, v in dc["share"].items()) +
                  (f". Generated -> measured: {r['generated_vs_measured']}" if r.get("generated_vs_measured") else ""), "",
                  f"LightGBM objective: {(a.get('lgbm_objective') or {}).get('objective')}. Rule-1 choice (same backtest): "
                  f"{(a.get('rule1_shadow') or {}).get('selected')}.", "", "| segment | series | rule-2 choice | baseline | reason |", "|---|---:|---|---|---|"]
            for seg, v in a["segments"].items():
                L.append(f"| {seg} | {v['series']} | {v['selected']} | {v['baseline']} | {v['reason']} |")
            L += ["", "Holdout per class, like for like within the class (RMSSE / MASE / bias = mean error / mean actual / "
                  "80 % and 90 % coverage / scaled 80 % interval score / points):", "",
                  "| class | model | RMSSE | MASE | bias | cov 80 | cov 90 | SIS 80 | n | series |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for seg, x in a["holdout_by_class"].items():
                for m, v in x["comparable"].items():
                    L.append(f"| {seg} | {m} | {v.get('rmsse')} | {v.get('mase')} | {v.get('bias_rel')} | {v.get('coverage_80')} | {v.get('coverage_90')} | "
                             f"{v.get('sis_80')} | {v.get('n')} | {v.get('series')} |")
            o = a["holdout_overall"]
            L += ["", f"All series, like for like ({o['population']['points']} points, {o['population']['series']} series):", "",
                  "| model | RMSSE | MASE | bias | cov 80 | cov 90 | SIS 80 |", "|---|---:|---:|---:|---:|---:|---:|"]
            for m, v in o["comparable"].items():
                L.append(f"| {m} | {v.get('rmsse')} | {v.get('mase')} | {v.get('bias_rel')} | {v.get('coverage_80')} | {v.get('coverage_90')} | {v.get('sis_80')} |")
            rr = a["range_record"]
            L += ["", f"80 % prequential record (selected rows): {rr['status']}; " + "; ".join(f"h{x['horizon']} {x['coverage_80_pct']} % n {x['n']}" for x in rr["by_horizon"]), ""]
            if cmd == "gap100":
                d, s1, sh = r["default_path_recorded"], r["scale_rule1_recorded"], a["selected_holdout"]
                L += ["Same 100-series panel as step 1, accuracy() definition (selection vs seasonal naive on common holdout points):", "",
                      "| run | selected | MASE | RMSSE | n |", "|---|---|---:|---:|---:|",
                      f"| default path (recorded, results.json) | {d['selected']} | {d['mase']} | {d['rmsse']} | {d['n']} |",
                      f"| scale-rule-1 (recorded, results.json) | {s1['selected']} | {s1['mase']} | {s1['rmsse']} | {s1['n']} |",
                      f"| scale-rule-2 (this run) | per segment {a['selected']} | {sh['mase']} | {sh['rmsse']} | {sh['n']} |", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- step 3b
SEED_3B_MIX = 20261401          # fresh synthetic mix: seed SEED_3B_MIX + n (never used before step 3b)
SEED_3B_100 = 20261402          # fresh 100-series panel, step 1's generator `synth` (80 % smooth / 20 % intermittent)
SEED_3B_M5 = 20261403           # fresh M5 subset: 100 items disjoint from the 3a subset (seed 20261112), all 10 stores


def _acc_block(h: pd.DataFrame, sc: pd.DataFrame) -> dict:
    e = h.yhat - h.y
    s = sc.reindex(h.unique_id)
    per = pd.DataFrame({"u": h.unique_id.to_numpy(), "q": (e * e).to_numpy()}).groupby("u").q.mean()
    return {"n": int(len(h)), "mase": round(float(np.nanmean(e.abs().to_numpy() / s.a.to_numpy())), 4),
            "rmsse": round(float(np.nanmean(np.sqrt(per / sc.q.reindex(per.index)))), 4),
            "bias_rel": round(float(e.mean() / h.y.mean()), 4) if h.y.mean() else None}


def _pre_scales(data: Path, hold_from: pd.Timestamp) -> pd.DataFrame:
    sales = pd.read_csv(data / "sales_weekly.csv", parse_dates=["week_start"])
    pre = sales[sales.week_start < hold_from].sort_values(["series_id", "week_start"])
    d = pre.groupby("series_id").qty.diff()
    sc = pd.DataFrame({"u": pre.series_id, "a": d.abs(), "q": d * d}).dropna().groupby("u").agg(a=("a", "mean"), q=("q", "mean"))
    return sc.where(sc > 0)


def default_singles(data: Path, default_out: Path) -> dict:
    """The default path's own fits (evaluate._forecast_at, called, not changed) of every single model at the default run's
    holdout origins, with the run's recorded LightGBM setting; `combo` is checked against the run's recorded holdout."""
    from forecast_worker.baseline import _load
    from forecast_worker.calendar import horizon, of
    from forecast_worker.evaluate import _forecast_at
    rep = json.loads((default_out / "evaluation_report.json").read_text())
    params = {**BASE}
    cal = of(params)
    h, gap, _, _ = horizon(params, cal)
    panel, _ = _load(data, ANSWERS, cal)
    hold_from = pd.Timestamp(rep["population"]["holdout_from"])
    lg = rep["selection"]["lgbm_tuning"]["settings"]
    models = {"naive", cal.seasonal_model, "ets", "theta", "ces", "combo", "lgbm_lags"}
    fc = pd.concat([_forecast_at(panel, pd.Timestamp(o), h, gap, models, cal, "conformal_w3", lgbm=lg)[0]
                    for o in rep["population"]["holdout_origins"]], ignore_index=True)
    fc = fc.merge(panel[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left")
    fc = fc[fc.y.notna() & (fc.ds >= hold_from)]
    et = fc[fc.model.isin(["ets", "theta"])].groupby(["unique_id", "origin", "ds"]).agg(yhat=("yhat", "mean"), y=("y", "first"), n=("model", "nunique")).reset_index()
    fc = pd.concat([fc, et[et.n == 2].drop(columns="n").assign(model="ets_theta")], ignore_index=True)
    rec = pd.read_csv(default_out / "evaluation_forecasts.csv")
    rec = rec[(rec.split == "holdout") & (rec.model == "combo")]
    mine = fc[fc.model == "combo"].assign(origin=lambda d: pd.to_datetime(d.origin).dt.date.astype(str), ds=lambda d: pd.to_datetime(d.ds).dt.date.astype(str))
    chk = rec.merge(mine, on=["unique_id", "origin", "ds"], suffixes=("_rec", "_now"))
    sc = _pre_scales(data, hold_from)
    keys = ["unique_id", "origin", "ds"]
    common = fc.groupby(keys).model.nunique()
    common = common[common == fc.model.nunique()].reset_index()[keys]
    out = {m: _acc_block(g.merge(common, on=keys), sc) for m, g in fc.groupby("model", sort=True)}
    return {"what": "default path fits (_forecast_at: full re-estimation at each holdout origin, ETS ZZZ, CES seasonal where two "
                    "seasons exist, tuned LightGBM setting as recorded), every single model on the same holdout points",
            "combo_reproduced": {"points": int(len(chk)), "max_abs_diff": round(float((chk.yhat_rec - chk.yhat_now).abs().max()), 6)},
            "models": out}


def diag3b(work: Path, dest: Path, timeout: float) -> None:
    """Step 3b diagnosis on step 1's 100-series panel (ALREADY SEEN data: diagnosis only). (a) the default path's own fits of
    every single model; (b) the scale path (rolled forward, CES re-estimated at every origin) under scale-rule-3 with
    accuracy_tier ces and ets_theta_ces added: every candidate and combination on the same 800 holdout points."""
    src = Path(os.environ["SCALE3B_OLD_PANEL"])          # step 1's panel_100 (read only) and its default run
    data = work / "diag_panel_100"
    data.mkdir(parents=True, exist_ok=True)
    if not (data / "sales_weekly.csv").exists():
        (data / "sales_weekly.csv").write_bytes((src / "panel_100" / "sales_weekly.csv").read_bytes())
    a = default_singles(data, src / "default_100")
    from forecast_worker.scale import candidates as K
    models = K.default_models_rule3(__import__("forecast_worker.calendar", fromlist=["WEEKLY"]).WEEKLY, "ces") + ["ets_theta_ces"]
    r = spawn("scale", data, work / "diag100_scale", {"workers": 1, "scale_rule": "scale-rule-3", "scale_calibration": "v1", "scale_accuracy_tier": "ces", "models": models}, timeout)
    rep = json.loads((work / "diag100_scale" / "evaluation_report.json").read_text())
    res = json.loads((dest / "results_3b.json").read_text()) if (dest / "results_3b.json").exists() else {}
    res["diagnosis"] = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "hardware": hardware(),
                        "panel": "step 1 synthetic 100 (seed 20261214), ALREADY SEEN in steps 1-3a: diagnosis only",
                        "default_path_singles": a,
                        "scale_path": {"what": "scale path fits: backtest 8 origins, ETS/Theta/LightGBM estimated once and rolled forward, "
                                               "CES and the intermittent models re-estimated at every origin; holdout like for like over every "
                                               "model defined for all series", "wall_seconds": r.get("wall_seconds"), "status": r.get("status"),
                                       "population": rep["holdout"]["overall"]["population"], "models": rep["holdout"]["overall"]["comparable"],
                                       "by_class": rep["holdout"]["by_class"], "segments": rep["selection"]["segments"],
                                       "backtest_seconds": (r.get("timing") or {}).get("seconds", {}).get("backtest")},
                        "default_path_recorded": next({"selected": x["accuracy"]["selected"], **x["accuracy"]["selected_holdout"]}
                                                      for x in json.loads((OUT / "results.json").read_text())["runs"]
                                                      if x["path"] == "default" and x["series"] == 100 and x.get("status") == "finished")}
    (dest / "results_3b.json").write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


def cesfwd(dest: Path) -> None:
    """AutoCES `forward` check (why roll.NO_FORWARD holds CES): fitted on 120 weeks, rolled forward to 128 weeks, against
    fit + predict on the 128 weeks, on the test fixture's generator (seeded)."""
    import warnings
    from statsforecast.models import AutoCES
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(3)
    rows = []
    for i in range(6):
        t = np.arange(150)
        y = (rng.poisson(20 * (1 + 0.3 * np.sin(2 * np.pi * t / 52))) if i % 2 == 0 else rng.poisson(rng.uniform(0.1, 0.6), 150)).astype(float)
        m = AutoCES(season_length=52).fit(y[:120])
        rows.append({"series": i, "level_last_52": round(float(y[68:120].mean()), 2),
                     "forward_h1_5": [round(float(v), 2) for v in m.forward(h=5, y=y[:128])["mean"]],
                     "refit_predict_h1_5": [round(float(v), 2) for v in AutoCES(season_length=52).fit(y[:128]).predict(h=5)["mean"]]})
    res = json.loads((dest / "results_3b.json").read_text()) if (dest / "results_3b.json").exists() else {}
    res["ces_forward_check"] = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "statsforecast": __import__("statsforecast").__version__, "rows": rows}
    (dest / "results_3b.json").write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


def guard3a(dest: Path) -> None:
    """Development evidence (ALREADY SEEN 3a runs): rule 3's combinations rebuilt from 3a's recorded backtest forecasts
    (evaluation_forecasts.csv split cv, every candidate) and compared with the class baseline on their common points, so
    the guard can be checked against what it would have done in 3a. Reads SCALE3B_3A_BENCH (3a's work folder), read only."""
    from forecast_worker.scale import candidates as K
    root = Path(os.environ["SCALE3B_3A_BENCH"])
    runs = {"gap100": ("gap100_w1", "panel_100"), "m5": ("m5_100_w1", "m5_weekly_100"), "mix 1,000": ("mix_1000_w1", "mix_1000"),
            "mix 10,000": ("mix_10000_w1", "mix_10000")}
    out = {}
    for name, (run, panel) in runs.items():
        rep = json.loads((root / run / "evaluation_report.json").read_text())
        sc = _pre_scales(root / panel, pd.Timestamp(rep["population"]["holdout_from"]))
        cl = pd.read_csv(root / run / "demand_classes.csv")
        seg = cl.set_index("unique_id").demand_class
        nonneg = set(cl.unique_id[cl.nonnegative])
        fc = pd.read_csv(root / run / "evaluation_forecasts.csv")
        cv = fc[fc.split == "cv"][["model", "unique_id", "origin", "ds", "yhat", "y"]]
        keys = ["unique_id", "origin", "ds"]
        add = []
        for comb in ("r3_fast", "r3_slow"):
            parts = K.COMBINATIONS[comb]
            g = cv[cv.model.isin(parts)].groupby(keys).agg(yhat=("yhat", "mean"), y=("y", "first"), n=("model", "nunique")).reset_index()
            g = g[g.n == len(parts)].drop(columns="n").assign(model=comb)
            m = g.unique_id.isin(nonneg)
            g.loc[m, "yhat"] = g.loc[m, "yhat"].clip(lower=0)
            add.append(g)
        cv = pd.concat([cv] + add, ignore_index=True)
        cv["segment"] = cv.unique_id.map(seg)
        res = {}
        for sg, comb, base, members in (("smooth", "r3_fast", "seasonal_naive_52", ("ets", "theta", "lgbm_global")),
                                        ("erratic", "r3_fast", "seasonal_naive_52", ("ets", "theta", "lgbm_global")),
                                        ("intermittent", "r3_slow", "moving_average_13", ("tsb", "imapa", "lgbm_global")),
                                        ("lumpy", "r3_slow", "moving_average_13", ("tsb", "imapa", "lgbm_global"))):
            g = cv[cv.segment == sg]
            if g.empty:
                continue
            row = {}
            for m in (comb,) + members + ("croston_sba", "adida"):
                pair = g[g.model.isin([m, base])]
                cnt = pair.groupby(keys).model.transform("nunique")
                pair = pair[cnt == 2]
                if pair.empty:
                    continue
                bm, mm = _acc_block(pair[pair.model == base], sc), _acc_block(pair[pair.model == m], sc)
                row[m] = {"rmsse": mm["rmsse"], "baseline_rmsse": bm["rmsse"], "vs_baseline_pct": round((mm["rmsse"] / bm["rmsse"] - 1) * 100, 2), "n": mm["n"]}
            res[sg] = {"baseline": base, "combination": comb, "models": row}
        out[name] = res
    res = json.loads((dest / "results_3b.json").read_text()) if (dest / "results_3b.json").exists() else {}
    res["guard_check_3a"] = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "note": "DEVELOPMENT evidence: 3a's own backtest "
                             "forecasts (already seen); combinations rebuilt from them, each model vs the class baseline on their common points",
                             "runs": out}
    (dest / "results_3b.json").write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


# The pre-registered fresh-panel plan (SCALE_PATH §8.3): panel -> runs (label, params). One look per panel.
R3 = {"scale_rule": "scale-rule-3", "scale_calibration": "v1"}      # as recorded (3b ran v1); cal9 / cal10 name theirs
FRESH_3B = {
    "mix1000": [("rule3 w1", {**R3, "workers": 1}), ("rule3 w6", {**R3, "workers": 6}),
                ("rule3 ces w6", {**R3, "scale_accuracy_tier": "ces", "workers": 6}), ("rule1 w1", {"scale_rule": "scale-rule-1", "workers": 1})],
    "mix10000": [("rule3 w1", {**R3, "workers": 1}), ("rule3 w6", {**R3, "workers": 6}),
                 ("rule3 ces w6", {**R3, "scale_accuracy_tier": "ces", "workers": 6})],
    "f100": [("rule3 w1", {**R3, "workers": 1}), ("rule3 w6", {**R3, "workers": 6}),
             ("rule3 ces w1", {**R3, "scale_accuracy_tier": "ces", "workers": 1}), ("rule1 w1", {"scale_rule": "scale-rule-1", "workers": 1}),
             ("default", None)],
    "m5": [("rule3 w1", {**R3, "workers": 1}), ("rule3 w6", {**R3, "workers": 6}),
           ("rule3 ces w6", {**R3, "scale_accuracy_tier": "ces", "workers": 6}), ("rule1 w1", {"scale_rule": "scale-rule-1", "workers": 1})]}


def fresh_panel(which: str, work: Path) -> tuple[Path, dict]:
    if which.startswith("mix"):
        n = int(which[3:])
        out = work / f"fresh_{which}"; out.mkdir(parents=True, exist_ok=True)
        if not (out / "sales_weekly.csv").exists():
            synth_mix(n, seed=SEED_3B_MIX + n).to_csv(out / "sales_weekly.csv", index=False)
        return out, {"panel": f"fresh synthetic mix {n:,} (synth_mix, seed {SEED_3B_MIX + n})", "series": n}
    if which == "f100":
        out = work / "fresh_f100"; out.mkdir(parents=True, exist_ok=True)
        if not (out / "sales_weekly.csv").exists():
            synth(100, seed=SEED_3B_100).to_csv(out / "sales_weekly.csv", index=False)
        return out, {"panel": f"fresh 100-series panel (step 1 generator synth, seed {SEED_3B_100})", "series": 100}
    out = m5_weekly(work / "fresh_m5", 100, seed=SEED_3B_M5, exclude_seed=20261112)
    cut = json.loads((out / "m5_cut.json").read_text())
    return out, {"panel": f"M5 development weeks, fresh items (seed {SEED_3B_M5}, 100 items disjoint from the 3a subset seed 20261112, "
                          "all 10 stores); same calendar weeks as 3a: fresh in the cross-section, not in time", "series": cut["series"], "m5_cut": cut}


def fresh3b(which: str, work: Path, dest: Path, timeout: float, default_timeout: float) -> None:
    data, info = fresh_panel(which, work)
    runs = []
    import shutil
    for label, extra in FRESH_3B[which]:
        free_mb = shutil.disk_usage(work).free / 2**20
        if free_mb < 800:                    # step 3b: the Mac's disk was full once; never start a run without room
            runs.append({"label": label, "status": "not run: disk", "free_mb": round(free_mb)})
            print(json.dumps(runs[-1]), flush=True)
            continue
        if extra is None:
            r = spawn("default", data, work / f"{which}_default", {}, default_timeout)
        else:
            r = spawn("scale", data, work / f"{which}_{label.replace(' ', '_')}", extra, timeout)
        runs.append({"label": label, **r})
        if os.environ.get("SCALE3B_PRUNE") and r.get("status") == "finished":   # after hashes + accuracy are recorded
            for f in ("evaluation_forecasts.csv", "prequential_ranges.csv", "issued_forecast.csv"):
                (work / f"{which}_{label.replace(' ', '_')}" / f).unlink(missing_ok=True)
            runs[-1]["pruned_after_scoring"] = True
        print(json.dumps({k: runs[-1].get(k) for k in ("label", "status", "wall_seconds")}), flush=True)
    groups = {}
    for r in runs:
        if r.get("hashes") and r["label"].startswith("rule3 w"):
            groups.setdefault("rule3 standard", []).append(r["hashes"])
    ident = {k: {"runs": len(v), "identical": all(x == v[0] for x in v)} for k, v in groups.items()}
    res = json.loads((dest / "results_3b.json").read_text()) if (dest / "results_3b.json").exists() else {}
    if which in res.get("fresh", {}) and any(x.get("status") == "finished" for x in res["fresh"][which]["runs"]):
        raise SystemExit(f"fresh panel {which} already has finished runs: one look per panel")
    res.setdefault("fresh", {})[which] = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "hardware": hardware(), **info,
                                          "runs": runs, "identity": ident}
    (dest / "results_3b.json").write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


def decision3b(res: dict) -> dict:
    """The pre-registered criterion of SCALE_PATH §8.3, computed from results_3b.json (nothing else)."""
    def overall(which, label="rule3 w1"):
        r = next((x for x in res.get("fresh", {}).get(which, {}).get("runs", []) if x["label"] == label and x.get("status") == "finished"), None)
        return (r or {}).get("accuracy", {}).get("holdout_overall", {}).get("comparable")
    d = {}
    for which in ("mix10000", "m5"):
        o = overall(which)
        d[which] = None if not o else {"rule3_rmsse": o["rule3_selection"]["rmsse"], "rule1_rmsse": o["rule1_selection"]["rmsse"],
                                       "rule3_lower": o["rule3_selection"]["rmsse"] < o["rule1_selection"]["rmsse"]}
    D = all(d[k] and d[k]["rule3_lower"] for k in ("mix10000", "m5"))
    t = {}
    f = res.get("fresh", {}).get("f100", {}).get("runs", [])
    dft = next((x for x in f if x["label"] == "default" and x.get("status") == "finished"), None)
    for label in ("rule3 w1", "rule3 ces w1", "rule1 w1"):
        r = next((x for x in f if x["label"] == label and x.get("status") == "finished"), None)
        if r and dft:
            m3, md = r["accuracy"]["selected_holdout"]["mase"], dft["accuracy"]["selected_holdout"]["mase"]
            t[label] = {"mase": m3, "mase_default": md, "gap_pct": round((m3 / md - 1) * 100, 2), "within_1pct": m3 <= 1.01 * md}
    return {"D_inputs": d, "D_rule3_becomes_default": D, "T": t}


def table3b(res: dict) -> str:
    """results_3b.md from results_3b.json (every number copied from the run files)."""
    L = ["# Scale path step 3b benchmark (scale-rule-3)", "", "Generated by `tools/scale_bench.py render3b` from `results_3b.json`. "
         "Rule text and plan: docs/forecast/SCALE_PATH.md §8.2 / §8.3 (committed before the fresh panels).", ""]
    if "diagnosis" in res:
        g = res["diagnosis"]
        L += ["## Diagnosis (already-seen 100-series panel: diagnosis only)", "", f"{g['panel']}. Default path combo reproduced: {g['default_path_singles']['combo_reproduced']}.", "",
              "| model | default fits MASE | RMSSE | bias | n |", "|---|---:|---:|---:|---:|"]
        for m, v in g["default_path_singles"]["models"].items():
            L.append(f"| {m} | {v['mase']} | {v['rmsse']} | {v['bias_rel']} | {v['n']} |")
        L += ["", f"Scale path fits ({g['scale_path']['population']['points']} points, {g['scale_path']['wall_seconds']} s):", "",
              "| model | MASE | RMSSE | bias | n |", "|---|---:|---:|---:|---:|"]
        for m, v in g["scale_path"]["models"].items():
            L.append(f"| {m} | {v['mase']} | {v['rmsse']} | {v['bias_rel']} | {v['n']} |")
        L += ["", "Backtest seconds per candidate: " + ", ".join(f"{m} {v}" for m, v in (g["scale_path"].get("backtest_seconds") or {}).items()), ""]
    if "ces_forward_check" in res:
        L += ["## AutoCES forward check", "", "| series | level (last 52) | forward h1-5 | fit + predict h1-5 |", "|---:|---:|---|---|"]
        for r in res["ces_forward_check"]["rows"]:
            L.append(f"| {r['series']} | {r['level_last_52']} | {r['forward_h1_5']} | {r['refit_predict_h1_5']} |")
        L.append("")
    if "guard_check_3a" in res:
        L += ["## Guard check on 3a's recorded backtests (development evidence, already seen)", "", "| run | class | model | RMSSE | baseline RMSSE | vs baseline % | n |", "|---|---|---|---:|---:|---:|---:|"]
        for run, v in res["guard_check_3a"]["runs"].items():
            for sg, x in v.items():
                for m, y in x["models"].items():
                    L.append(f"| {run} | {sg} | {m} | {y['rmsse']} | {y['baseline_rmsse']} | {y['vs_baseline_pct']} | {y['n']} |")
        L.append("")
    if "rule2_unchanged" in res:
        u = res["rule2_unchanged"]
        L += [f"Rule 2 after the refactor: {u['what']}: identical {sum(u['identical'].values())} / {u['files']} files.", ""]
    for which, sec in res.get("fresh", {}).items():
        hw = sec["hardware"]
        L += [f"## Fresh panel `{which}`: {sec['panel']}", "", f"Ran {sec['ran_at']} on {hw['cpu']}, commit `{hw['commit'][:7]}`"
              f"{' (worker code uncommitted)' if hw['worker_code_dirty'] else ''}. Rule 3 outputs identical across worker counts: {sec['identity']}.", "",
              "| run | status | wall s | backtest | tail | calibration | holdout | issue | write | parent MB | workers MB |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in sec["runs"]:
            t = (r.get("timing") or {}).get("seconds") or r.get("partial_seconds") or {}
            ex = (r.get("timing") or {}).get("execution") or {}
            f = lambda k: f"{t[k]:.1f}" if isinstance(t.get(k), (int, float)) else "—"
            L.append(f"| {r['label']} | {r['status']} | {r.get('wall_seconds', r.get('stopped_after_seconds', '—'))} | {f('backtest_total')} | {f('tail_total')} | "
                     f"{f('calibration')} | {f('holdout')} | {f('issue')} | {f('write')} | {ex.get('parent_peak_rss_mb', r.get('peak_rss_mb', '—'))} | "
                     f"{ex.get('worker_peak_rss_mb_sum', '—') if ex.get('workers', 1) > 1 else '—'} |")
        for r in sec["runs"]:
            a = r.get("accuracy")
            if not a or not r["label"].startswith("rule3") or r["label"].endswith("w6") and any(x["label"] == r["label"].replace("w6", "w1") for x in sec["runs"]):
                continue
            L += ["", f"### {r['label']}", "", "Classes: " + ", ".join(f"{k} {v:.1%}" for k, v in a["demand_classes"]["share"].items()) +
                  f". Rule-1 choice: {(a.get('rule1_shadow') or {}).get('selected')}.", "", "| class | series | rule-3 choice | reason |", "|---|---:|---|---|"]
            for sg, v in a["segments"].items():
                L.append(f"| {sg} | {v['series']} | {v['selected']} | {v['reason']} |")
            L += ["", "| class | model | RMSSE | MASE | bias | cov 80 | n | series |", "|---|---|---:|---:|---:|---:|---:|---:|"]
            for sg, x in a["holdout_by_class"].items():
                for m, v in x["comparable"].items():
                    L.append(f"| {sg} | {m} | {v.get('rmsse')} | {v.get('mase')} | {v.get('bias_rel')} | {v.get('coverage_80')} | {v.get('n')} | {v.get('series')} |")
            o = a["holdout_overall"]
            L += ["", f"All series, like for like ({o['population']['points']} points, {o['population']['series']} series):", "",
                  "| model | RMSSE | MASE | bias | cov 80 | n |", "|---|---:|---:|---:|---:|---:|"]
            for m, v in o["comparable"].items():
                L.append(f"| {m} | {v.get('rmsse')} | {v.get('mase')} | {v.get('bias_rel')} | {v.get('coverage_80')} | {v.get('n')} |")
        acc = [(r["label"], r["accuracy"]) for r in sec["runs"] if r.get("accuracy")]
        L += ["", "accuracy() definition (each run's selection vs seasonal naive on their common holdout points):", "",
              "| run | selected | MASE | RMSSE | bias | holdout 80 % cov (n) |", "|---|---|---:|---:|---:|---|"]
        for label, a in acc:
            sh = a["selected_holdout"]
            L.append(f"| {label} | {a['selected']} | {sh['mase']} | {sh['rmsse']} | {sh['bias_rel']} | {sh['holdout_coverage_80']} ({sh['holdout_ranged_n']}) |")
        L.append("")
    dec = decision3b(res)
    L += ["## Pre-registered decision (§8.3), computed from this file", "", f"```\n{json.dumps(dec, indent=1)}\n```", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- range calibration v2 acceptance (SCALE_PATH §9.3)
SEED_CAL_MIX, SEED_CAL_S, SEED_CAL_M5 = 20261911, 20261912, 20261913
M5_EARLIER = [{"seed": 20261112, "n_items": 100}, {"seed": 20261403, "n_items": 100, "exclude_seed": 20261112}]
CAL9 = {p: [("v1 w6", {**R3, "scale_calibration": "v1", "workers": 6}), ("v2 w6", {**R3, "scale_calibration": "v2", "workers": 6}),
            ("v2 w1", {**R3, "scale_calibration": "v2", "workers": 1})] for p in ("mix2000", "s500", "m5c")}
CAL_JUDGED_MIN_SERIES = 100


def cal_panel(which: str, work: Path) -> tuple[Path, dict]:
    out = work / f"cal_{which}"
    if which == "mix2000":
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "sales_weekly.csv").exists():
            synth_mix(2000, seed=SEED_CAL_MIX).to_csv(out / "sales_weekly.csv", index=False)
        return out, {"panel": f"fresh synthetic mix 2,000 (synth_mix, seed {SEED_CAL_MIX})", "series": 2000}
    if which == "s500":
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "sales_weekly.csv").exists():
            synth(500, seed=SEED_CAL_S).to_csv(out / "sales_weekly.csv", index=False)
        return out, {"panel": f"fresh 500-series panel (step 1 generator synth, seed {SEED_CAL_S})", "series": 500}
    out = m5_weekly(out, 100, seed=SEED_CAL_M5, exclude_draws=M5_EARLIER)
    cut = json.loads((out / "m5_cut.json").read_text())
    return out, {"panel": f"M5 development weeks, fresh items (seed {SEED_CAL_M5}, 100 items disjoint from the 3a (20261112) and 3b "
                          "(20261403) subsets, all 10 stores); same calendar weeks as 3a / 3b", "series": cut["series"], "m5_cut": cut}


def cal_rows(run: Path) -> pd.DataFrame:
    """Holdout rows of the selected model per class (as tools.iowa_bench.holdout_points 'selection')."""
    rep = json.loads((run / "evaluation_report.json").read_text()); pop = rep["population"]
    fc = pd.read_csv(run / "evaluation_forecasts.csv", dtype={"unique_id": str})
    sel = rep["selection"]["selected_by_segment"]
    h = fc[(fc.split == "tail") & fc.origin.isin(pop["holdout_origins"]) & (fc.ds >= pop["holdout_from"])]
    h = h[h.model.to_numpy() == h.demand_class.map(sel).to_numpy()]
    return h.dropna(subset=["y"]).sort_values(["unique_id", "origin", "ds"], kind="mergesort").reset_index(drop=True)


def cal_metrics(g: pd.DataFrame, sc: pd.Series) -> dict:
    y = g.y.to_numpy(float); s = sc.reindex(g.unique_id).to_numpy(float)
    out = {"n": int(len(g)), "series": int(g.unique_id.nunique())}
    for L, a in ((80, 0.2), (90, 0.1)):
        lo, hi = g[f"lo_{L}"].to_numpy(float), g[f"hi_{L}"].to_numpy(float)
        isc = (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
        out[str(L)] = {"coverage": float(((y >= lo) & (y <= hi)).mean()), "above": float((y > hi).mean()), "below": float((y < lo).mean()),
                       "width": float((hi - lo).mean()), "winkler": float(isc.mean()),
                       "winkler_scaled": float(np.nanmean(isc / s)), "lower_at_zero": float((lo == 0).mean()),
                       "lower_positive": float((lo > 0).mean())}
    return out


def cal_score(data: Path, v1: Path, v2: Path, name: str = "v2", info: dict | None = None) -> dict:
    """v1 vs the judged calibration `name` (run folder v2) on the same rows, §9.3's pass rule; info {label: run folder}:
    further calibrations scored on the same rows, reported only (§10.3: v2 next to v3)."""
    a, b = cal_rows(v1), cal_rows(v2)
    other = {k: cal_rows(v) for k, v in (info or {}).items()}
    keys = ["unique_id", "origin", "ds", "horizon"]
    same_keys = a[keys].equals(b[keys]); same_yhat = bool(same_keys and (a.yhat.to_numpy() == b.yhat.to_numpy()).all())
    hold_from = pd.Timestamp(json.loads((v1 / "evaluation_report.json").read_text())["population"]["holdout_from"])
    sc = _pre_scales(data, hold_from).a
    keys_i = {k: bool(x[keys].equals(a[keys]) and (x.yhat.to_numpy() == a.yhat.to_numpy()).all()) for k, x in other.items()}
    ranged = a.lo_80.notna() & b.lo_80.notna()
    a, b = a[ranged], b[ranged]
    other = {k: x[ranged.to_numpy()] for k, x in other.items()}
    cls = pd.read_csv(v2 / "demand_classes.csv", dtype={"unique_id": str}).demand_class.value_counts().to_dict()
    res = {"same_keys": bool(same_keys), "same_yhat": same_yhat, "rows": int(len(a)), "class_series": cls, "by": {}}
    if other:
        res["same_keys_yhat_info"] = keys_i
    J = name
    for nm, ga, gb, go in [("overall", a, b, other)] + [(c, a[a.demand_class == c], b[b.demand_class == c],
                                                        {k: x[x.demand_class == c] for k, x in other.items()}) for c in sorted(set(a.demand_class))]:
        res["by"][nm] = {"v1": cal_metrics(ga, sc), J: cal_metrics(gb, sc), **{k: cal_metrics(x, sc) for k, x in go.items()},
                         "judged": nm == "overall" or cls.get(nm, 0) >= CAL_JUDGED_MIN_SERIES}
    checks, ok = [], True
    for nm, r in res["by"].items():
        if not r["judged"]:
            continue
        for L, band in ((80, (0.07, 0.13)), (90, (0.03, 0.07))):
            m = r[J][str(L)]
            checks.append({"what": f"{nm} above {L}", "value": m["above"], "band": band, "pass": band[0] <= m["above"] <= band[1]})
            if nm != "overall" and m["lower_positive"] >= 0.5:
                checks.append({"what": f"{nm} below {L}", "value": m["below"], "band": band, "pass": band[0] <= m["below"] <= band[1]})
    for L in (80, 90):
        o = res["by"]["overall"]
        checks.append({"what": f"overall scaled winkler {L} {J} <= v1", "value": [o[J][str(L)]["winkler_scaled"], o["v1"][str(L)]["winkler_scaled"]],
                       "pass": o[J][str(L)]["winkler_scaled"] <= o["v1"][str(L)]["winkler_scaled"]})
    res["checks"] = checks
    res["pass"] = bool(same_yhat and all(c["pass"] for c in checks))
    return res


def cal9(which: str, work: Path, dest: Path, timeout: float) -> None:
    import shutil
    res = json.loads((dest / "results_cal.json").read_text()) if (dest / "results_cal.json").exists() else {}
    if which in res.get("fresh", {}):
        raise SystemExit(f"panel {which} already has a recorded look: one look per panel")
    data, info = cal_panel(which, work)
    runs = []
    for label, extra in CAL9[which]:
        free_gb = shutil.disk_usage(work).free / 2**30
        swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        used = float(swap.split("used = ")[1].split("M")[0]) / 1024 if "used = " in swap else 0.0
        if free_gb < 8 or used > 8:
            runs.append({"label": label, "status": "not run: resource limit", "free_gb": round(free_gb, 1), "swap_used_gb": round(used, 2)})
            break
        r = spawn("scale", data, work / f"cal_{which}_{label.replace(' ', '_')}", extra, timeout)
        r.pop("accuracy", None)
        runs.append({"label": label, **r})
        print(json.dumps({k: runs[-1].get(k) for k in ("label", "status", "wall_seconds")}), flush=True)
    done = {r["label"]: r for r in runs if r.get("status") == "finished"}
    rec = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "hardware": hardware(), **info, "runs": runs}
    if "v2 w1" in done and "v2 w6" in done:
        rec["identity_v2_w1_w6"] = done["v2 w1"]["hashes"] == done["v2 w6"]["hashes"]
    if "v1 w6" in done and "v2 w6" in done:
        rec["score"] = cal_score(data, work / f"cal_{which}_v1_w6", work / f"cal_{which}_v2_w6")
        rec["pass"] = bool(rec["score"]["pass"] and rec.get("identity_v2_w1_w6"))
    res.setdefault("fresh", {})[which] = rec
    (dest / "results_cal.json").write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


# ---------------------------------------------------------------- range calibration v3 acceptance (SCALE_PATH §10.3)
SEED_V3_MIX, SEED_V3_S, SEED_V3_M5 = 20261511, 20261512, 20261513
M5_EARLIER_V3 = M5_EARLIER + [{"seed": SEED_CAL_M5, "n_items": 100, "exclude_draws": M5_EARLIER}]     # 3a, 3b, m5c
CAL10 = {p: [("v1 w6", {**R3, "scale_calibration": "v1", "workers": 6}), ("v3 w6", {**R3, "scale_calibration": "v3", "workers": 6}),
             ("v3 w1", {**R3, "scale_calibration": "v3", "workers": 1}), ("v2 w6", {**R3, "scale_calibration": "v2", "workers": 6})]
         for p in ("mix2000v3", "s500v3", "m5d")}


def cal10_panel(which: str, work: Path) -> tuple[Path, dict]:
    out = work / f"cal10_{which}"
    if which == "mix2000v3":
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "sales_weekly.csv").exists():
            synth_mix(2000, seed=SEED_V3_MIX).to_csv(out / "sales_weekly.csv", index=False)
        return out, {"panel": f"fresh synthetic mix 2,000 (synth_mix, seed {SEED_V3_MIX})", "series": 2000}
    if which == "s500v3":
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "sales_weekly.csv").exists():
            synth(500, seed=SEED_V3_S).to_csv(out / "sales_weekly.csv", index=False)
        return out, {"panel": f"fresh 500-series panel (step 1 generator synth, seed {SEED_V3_S})", "series": 500}
    out = m5_weekly(out, 100, seed=SEED_V3_M5, exclude_draws=M5_EARLIER_V3)
    cut = json.loads((out / "m5_cut.json").read_text())
    return out, {"panel": f"M5 development weeks, fresh items (seed {SEED_V3_M5}, 100 items disjoint from the 3a (20261112), 3b "
                          "(20261403) and m5c (20261913) subsets, all 10 stores); same calendar weeks as before", "series": cut["series"],
                 "m5_cut": cut}


def cal10(which: str, work: Path, dest: Path, timeout: float) -> None:
    """SCALE_PATH §10.3: one look per panel; v1 vs v3 judged, v2 reported on the same rows."""
    import shutil
    path = dest / "results_cal3.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if which in res.get("fresh", {}):
        raise SystemExit(f"panel {which} already has a recorded look: one look per panel")
    data, info = cal10_panel(which, work)
    runs = []
    for label, extra in CAL10[which]:
        free_gb = shutil.disk_usage(work).free / 2**30
        swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        used = float(swap.split("used = ")[1].split("M")[0]) / 1024 if "used = " in swap else 0.0
        if free_gb < 8 or used > 8:
            runs.append({"label": label, "status": "not run: resource limit", "free_gb": round(free_gb, 1), "swap_used_gb": round(used, 2)})
            break
        r = spawn("scale", data, work / f"cal10_{which}_{label.replace(' ', '_')}", extra, timeout)
        r.pop("accuracy", None)
        runs.append({"label": label, **r})
        print(json.dumps({k: runs[-1].get(k) for k in ("label", "status", "wall_seconds")}), flush=True)
    done = {r["label"]: r for r in runs if r.get("status") == "finished"}
    rec = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "hardware": hardware(), **info, "runs": runs}
    if "v3 w1" in done and "v3 w6" in done:
        rec["identity_v3_w1_w6"] = {k: v for k, v in done["v3 w1"]["hashes"].items() if k != "scale_timing.json"} == \
            {k: v for k, v in done["v3 w6"]["hashes"].items() if k != "scale_timing.json"}
    if "v1 w6" in done and "v3 w6" in done:
        rec["score"] = cal_score(data, work / f"cal10_{which}_v1_w6", work / f"cal10_{which}_v3_w6", name="v3",
                                 info={"v2": work / f"cal10_{which}_v2_w6"} if "v2 w6" in done else None)
        rec["pass"] = bool(rec["score"]["pass"] and rec.get("identity_v3_w1_w6"))
    res.setdefault("fresh", {})[which] = rec
    path.write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


def cal10_iowa(label: str, data: Path, work: Path, dest: Path, timeout: float) -> None:
    """SCALE_PATH §10.3 last paragraph: Iowa development window, v1 vs v3 at 6 workers on the same rows, information only
    (panel from tools.iowa_bench panel --window development; the final window is never passed here)."""
    import shutil
    meta = json.loads((data / "bench_panel.json").read_text())
    if meta.get("window") != "development":
        raise SystemExit("cal10 iowa: development window only")
    path = dest / "results_cal3.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if label in res.get("iowa_development", {}):
        raise SystemExit(f"iowa {label} already recorded: one look")
    runs = []
    for lab, extra in (("v1 w6", {**R3, "scale_calibration": "v1", "workers": 6}), ("v3 w6", {**R3, "scale_calibration": "v3", "workers": 6})):
        free_gb = shutil.disk_usage(work).free / 2**30
        swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        used = float(swap.split("used = ")[1].split("M")[0]) / 1024 if "used = " in swap else 0.0
        if free_gb < 8 or used > 8:
            runs.append({"label": lab, "status": "not run: resource limit", "free_gb": round(free_gb, 1), "swap_used_gb": round(used, 2)}); break
        r = spawn("scale", data, work / f"iowa_{label}_{lab.replace(' ', '_')}", extra, timeout)
        r.pop("accuracy", None)
        runs.append({"label": lab, **r})
    rec = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "panel": meta, "runs": runs}
    if all(r.get("status") == "finished" for r in runs) and len(runs) == 2:
        rec["score"] = cal_score(data, work / f"iowa_{label}_v1_w6", work / f"iowa_{label}_v3_w6", name="v3")
    res.setdefault("iowa_development", {})[label] = rec
    path.write_text(json.dumps(json.loads(json.dumps(res, default=str)), indent=1) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "gen", "one", "sweep", "reuse", "mix", "m5", "gap100", "render3a", "diag3b", "guard3a", "cesfwd", "fresh3b", "render3b", "cal9", "cal10", "cal10iowa"])
    ap.add_argument("--n-items", type=int, default=100)
    ap.add_argument("--panel", choices=sorted(FRESH_3B) + sorted(CAL9) + sorted(CAL10), help="fresh3b / cal9 / cal10: which pre-registered fresh panel")
    ap.add_argument("--n", type=int); ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--path")
    ap.add_argument("--params", default="{}"); ap.add_argument("--work")
    ap.add_argument("--sizes", default="100,1000,10000"); ap.add_argument("--default-sizes", default="")
    ap.add_argument("--rule", default="scale-rule-1", help="rule for the step 1-2 `all` runs (default rule 1, as recorded)")
    ap.add_argument("--workers", default="1"); ap.add_argument("--label", default="step 2")
    ap.add_argument("--include", action="append", default=[], help="OLD_results.json:LABEL — copy that file's runs in under LABEL")
    ap.add_argument("--compare-step1", help="folder holding step-1 run folders step1_<n> to compare hashes with")
    ap.add_argument("--default-timeout", type=float, default=1200.0); ap.add_argument("--scale-timeout", type=float, default=2700.0)
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a.n, Path(a.out)); return 0
    if a.cmd == "one":
        one(a.path, Path(a.data), Path(a.out), json.loads(a.params)); return 0
    work = Path(a.work)
    dest = Path(a.out) if a.out else OUT                # results go ONLY where --out says (default: the docs folder)
    dest.mkdir(parents=True, exist_ok=True)
    ws = [int(x) for x in str(a.workers).split(",") if x]
    if a.cmd == "render3a":
        dest = Path(a.out) if a.out else OUT
        (dest / "results_3a.md").write_text(table3a(json.loads((dest / "results_3a.json").read_text())))
        return 0
    if a.cmd == "diag3b":
        diag3b(work, dest, a.scale_timeout); return 0
    if a.cmd == "cal9":
        cal9(a.panel, work, dest, a.scale_timeout); return 0
    if a.cmd == "cal10":
        cal10(a.panel, work, dest, a.scale_timeout); return 0
    if a.cmd == "cal10iowa":
        cal10_iowa(a.label, Path(a.data), work, dest, a.scale_timeout); return 0
    if a.cmd == "fresh3b":
        fresh3b(a.panel, work, dest, a.scale_timeout, a.default_timeout); return 0
    if a.cmd == "render3b":
        res = json.loads((dest / "results_3b.json").read_text())
        res["decision"] = decision3b(res)
        (dest / "results_3b.json").write_text(json.dumps(res, indent=1) + "\n")
        (dest / "results_3b.md").write_text(table3b(res)); return 0
    if a.cmd == "cesfwd":
        cesfwd(dest); return 0
    if a.cmd == "guard3a":
        guard3a(dest); return 0
    if a.cmd in ("mix", "m5", "gap100"):
        step3a(a.cmd, work, dest, [int(x) for x in a.sizes.split(",") if x], ws, a.scale_timeout, a.n_items)
        return 0
    if a.cmd == "reuse":
        r = reuse(work, a.n or 1000, ws[-1], a.scale_timeout)
        (dest / "reuse.json").write_text(json.dumps({"hardware": hardware(), "ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "reuse": r}, indent=1, default=str) + "\n")
        return 0
    if a.cmd == "sweep":
        data = gen(1000, work / "panel_1000")
        variants = {"restricted ETS, context 156, refit 4": {}, "ETS full search": {"scale_ets_search": "full"},
                    "no context cap": {"scale_context": "none"}, "refit 8 (one fit per backtest)": {"scale_refit": 8},
                    "refit 1 (every origin)": {"scale_refit": 1}}
        sweep = []
        for i, (name, extra) in enumerate(variants.items()):
            r = spawn("scale", data, work / f"sweep_{i}", {**extra, "scale_rule": "scale-rule-1"}, a.scale_timeout)
            rep = json.loads((work / f"sweep_{i}" / "evaluation_report.json").read_text()) if r["status"] == "finished" else {}
            sweep.append({"variant": name, **r, "fits": rep.get("fits")})
        (dest / "sweep.json").write_text(json.dumps({"hardware": hardware(), "ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "sweep": sweep}, indent=1, default=str) + "\n")
        return 0
    runs = []
    for inc in a.include:
        path, _, label = inc.rpartition(":")
        for r in json.loads(Path(path).read_text())["runs"]:
            runs.append({**r, "label": label, "workers": r.get("workers", 1)})
    for n in [int(x) for x in a.sizes.split(",") if x]:
        data = gen(n, work / f"panel_{n}")
        for w in ws:
            runs.append({"series": n, "label": a.label, "workers": w,
                         **spawn("scale", data, work / f"scale_{n}_w{w}", {"workers": w, "scale_rule": a.rule}, a.scale_timeout)})
            print(json.dumps({k: runs[-1].get(k) for k in ("path", "series", "workers", "status", "wall_seconds", "stopped_after_seconds")}), flush=True)
    for n in [int(x) for x in a.default_sizes.split(",") if x]:
        data = gen(n, work / f"panel_{n}")
        runs.append({"series": n, "label": a.label, "workers": 1, **spawn("default", data, work / f"default_{n}", {}, a.default_timeout)})
    _speed(runs)
    identity = []
    for n in sorted({r["series"] for r in runs if r.get("label") == a.label and r["path"] == "scale"}):
        rs = [r for r in runs if r.get("label") == a.label and r["path"] == "scale" and r["series"] == n and r.get("hashes")]
        if not rs:
            continue
        x = {"series": n, "workers": [r["workers"] for r in rs], "identical": all(r["hashes"] == rs[0]["hashes"] for r in rs),
             "hashes": rs[0]["hashes"]}
        ref = Path(a.compare_step1) / f"step1_{n}" if a.compare_step1 else None
        if ref and (ref / "evaluation_report.json").exists():
            x["equal_to_step1"] = step1_hashes(ref) == rs[0]["hashes"]
        identity.append(x)
    speed = []
    for n in sorted({r["series"] for r in runs}):
        s = next((r for r in runs if r["path"] == "scale" and r["series"] == n and r["status"] == "finished" and r.get("label") == a.label), None)
        d = next((r for r in runs if r["path"] == "default" and r["series"] == n and r.get("label") == a.label), None)
        if s and d and d["status"] == "finished":
            speed.append(f"{n:,} series: default {d['wall_seconds']} s, scale {s['wall_seconds']} s = {d['wall_seconds'] / s['wall_seconds']:.1f}x faster")
    old = json.loads((OUT / "sweep.json").read_text()).get("sweep") if (OUT / "sweep.json").exists() else None
    reuse_rec = json.loads((dest / "reuse.json").read_text()).get("reuse") if (dest / "reuse.json").exists() else None
    res = {"ran_at": pd.Timestamp.now(tz="UTC").isoformat(), "hardware": hardware(), "runs": runs, "identity": identity,
           "speedup": speed, "sweep": old, "reuse": reuse_rec,
           "notes": "Synthetic data only (no real retail data yet: Iowa is step 3). One process per run, `workers` worker "
                    "processes inside it for the statistical fits; parent and per-worker peak memory from each process's own "
                    "ru_maxrss. Accuracy is computed from each run's own holdout forecasts with one function. Range record = "
                    "the v9 prequential record (scale path: batched copy of calibration.prequential_v9, proven equal)."}
    slim = json.loads(json.dumps(res, default=str))
    (dest / "results.json").write_text(json.dumps(slim, indent=1) + "\n")
    (dest / "results.md").write_text(table(slim))
    return 0


if __name__ == "__main__":
    sys.exit(main())
