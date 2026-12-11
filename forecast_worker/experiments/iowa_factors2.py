"""Addition D11 of PROTOCOL_IOWA_OPS.md (commit 16c7b87), Part A: weekly product forecast with own price (group P) and
events (W1, as D9). Post hoc, exploratory, second attempt.

    python -m forecast_worker.experiments.iowa_factors2 time [--variant H+W1+P] [--workers 4]   one block, timed (scratch)
    python -m forecast_worker.experiments.iowa_factors2 select --shard i/n [--workers 4]       parts only (never the tables)
    python -m forecast_worker.experiments.iowa_factors2 finalize                               the tables and manifest, once
    python -m forecast_worker.experiments.iowa_factors2 results <run dir>
    python -m forecast_worker.experiments verify <run dir>

Fixed by D11 Part A:
  * P (per product and week): unit price of a week = dollars / bottles of that week. Current price at origin t =
    the product rule value.price_from_revenue over the product's last 8 weeks with sales up to t (see the reading
    below). Features of target row d (origin d - 1), all from weeks <= d - 1: log current price; its log change
    against the current price 4, 13 and 52 weeks earlier; log of the current price over the median current price of
    the product's category (panel items with a price); weeks since the last change of the weekly unit price above
    0.5 % (between consecutive weeks with sales). The same value for both horizons (an as-of column).
  * W1: the D9 calendar, unchanged (iowa_factors.calendar_weekly; known in advance).
  * variants H, H+P, H+W1, H+W1+P in the weekly global model of the scale path, settings unchanged; every variant
    trains on the same rows (the added columns never remove a row).
  * 26 origins, every second week of the tuning year (weeks before 4 November 2024), the 1,714 eligible items,
    horizons 1 and 2, loss as D9 (iowa_factors.scaled_errors).
  * controls: P -> three copies whose price features of each product are those of another product of the same
    category (a fixed permutation within the category, seeds 1 to 3); W1 -> the 26-week shift of D9.
  * readings (i) all target weeks, (ii) target weeks that hold a W1 event or lie one week before one, (iii) for P,
    product-weeks within 8 weeks after a change of the weekly unit price above 2 %; (ii) and (iii) descriptive.
  * pass rule on (i), as D9: paired difference to the baseline (H for P and W1, H+W1 for H+W1+P) with a Holm p below
    0.05 over the two horizons and a bootstrap interval below zero at one horizon or more, and a pooled error below
    every control. The P controls are applied where P is: H+P~perm1..3 for H+P, H+W1+P~perm1..3 for H+W1+P.

D11.1 (commit 6a06293) settles: the current price is value.price_from_revenue (dollars over bottles of the last 8
weeks with sales; "median" in D11 was an error, point 3); the horizon-2 target of origin 2024-10-21 (the first week of
year 1) is left out (point 4); the permuted-price copies are applied wherever price appears, 11 variants (point 5);
Part A starts only when 3 GB are free (point 6; config min_start_gb); a running shard stops below 1.2 GB (min_free_gb).

Race fix (D9): the shard processes only write parts; `finalize` builds the tables, under an exclusive lock file, and
refuses to run while a part is missing.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import iowa_factors as F
from . import iowa_ops as O
from .. import value as V

PROTOCOL = "PROTOCOL_IOWA_OPS.md addition D11 Part A (commit 16c7b87)"
CFG = Path(__file__).resolve().parent / "configs" / "iowa_factors2.json"
SEL_EVERY = 2
N_ORIGINS = 26
SEL_H = (1, 2)
PERM_SEEDS = (1, 2, 3)
CHANGE_READ = 0.02             # reading (iii): within 8 weeks after a change above 2 %
AFTER_WEEKS = 8
PH = "post hoc, exploratory, second attempt"
from ..scale.price import CHANGE_P, P_COLS  # noqa: E402  (D12: moved)


# ------------------------------------------------------------------------------------------------ price features
# D12: the generic price functions moved to the product path (scale/price.py), unchanged.
from ..scale.price import change_weeks, current_price, permutation, price_features, price_table, unit_price, with_w1  # noqa: E402,F401


# ------------------------------------------------------------------------------------------------ variants
def variants() -> list[tuple[str, dict]]:
    """name -> {"w1": None | "real" | "shift26", "p": None | "real" | seed}."""
    v = [("H", {}), ("H+P", {"p": "real"}), ("H+W1", {"w1": "real"}), ("H+W1+P", {"w1": "real", "p": "real"}),
         ("H+W1~shift26", {"w1": "shift26"})]
    v += [(f"H+P~perm{s}", {"p": s}) for s in PERM_SEEDS]
    v += [(f"H+W1+P~perm{s}", {"w1": "real", "p": s}) for s in PERM_SEEDS]
    return v


GROUP_TESTS = {"P": ("H+P", "H", [f"H+P~perm{s}" for s in PERM_SEEDS]),
               "W1": ("H+W1", "H", ["H+W1~shift26"]),
               "W1+P": ("H+W1+P", "H+W1", [f"H+W1+P~perm{s}" for s in PERM_SEEDS])}


class Tables:
    """Builds a variant's added-column table on demand from the price arrays and the W1 tables."""

    def __init__(self, Yu, Du, ids, weeks, cats):
        self.ids, self.weeks, self.cats = ids, weeks, cats
        self.feat = price_features(Yu, Du, cats)
        self.w1 = {"real": F.calendar_weekly(), "shift26": F.calendar_weekly(shift_events=F.SHIFT_W1)}
        self.w1["shift26"] = self.w1["shift26"].rename(columns=lambda c: c.replace("w1:", "w1~shift26:", 1))

    def write(self, spec: dict, path: Path) -> dict | None:
        if not spec:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        if spec.get("p") is None:                         # W1 only: the per-period table of D9
            t = self.w1[spec["w1"]].astype(np.float32)
            t.index.name = "ds"
            t.reset_index().to_parquet(path, index=False)
            return {"path": str(path), "sha256": O._sha(path), "known": sorted(t.columns)}
        p = spec["p"]
        src = None if p == "real" else permutation(self.cats, p)
        pt = price_table(self.feat, self.ids, self.weeks, src, "p:" if p == "real" else f"p~perm{p}:")
        known = []
        if spec.get("w1"):
            pt, known = with_w1(pt, self.w1[spec["w1"]])
        pt.to_parquet(path, index=False, compression="zstd")
        return {"path": str(path), "sha256": O._sha(path), "known": sorted(known)}


# ------------------------------------------------------------------------------------------------ origins and readings
def selection_origins(weeks: pd.DatetimeIndex) -> list[int]:
    a = weeks.get_loc(pd.Timestamp(O.YEARS["tuning"][0]))
    o = [a + SEL_EVERY * k for k in range(N_ORIGINS)]
    # D11: 26 origin weeks of the tuning year (every second week from its first week, all before 2024-11-04). The
    # horizon-2 target of the last origin (2024-10-21) is the week of 2024-11-04, the first week of year 1: D11.1
    # point 4 leaves that one target week out (`tuning_targets_only`).
    assert weeks[o[-1]] < F.SEL_END and weeks[o[-1]] + pd.Timedelta(weeks=max(SEL_H)) <= F.SEL_END
    return o


def selection_blocks(weeks: pd.DatetimeIndex) -> list[tuple[int, list[int]]]:
    sel = set(selection_origins(weeks))
    return [(b, [o for o in org if o in sel]) for b, org in enumerate(O.block_origins(weeks)) if sel & set(org)]


def tuning_targets_only(err: pd.DataFrame) -> pd.DataFrame:
    """D11.1 point 4: only points whose target week lies in the tuning year (before 2024-11-04)."""
    tw = pd.to_datetime(err.origin) + pd.to_timedelta(7 * err.horizon.astype(int), unit="D")
    return err[(tw < F.SEL_END).to_numpy()].reset_index(drop=True)


def event_weeks() -> set[str]:
    """Target weeks holding an event of the W1 list or lying one week before one (W1 columns |h0 or |h1 > 0)."""
    w = F.calendar_weekly()
    ev = [c for c in w.columns if c.endswith("|h0") or c.endswith("|h1")]
    return {str(d.date()) for d in w.index[(w[ev] > 0).any(axis=1)]}


def after_change(Yu, Du, ids, weeks) -> set[tuple[str, str]]:
    """(item, target week) within 1..8 weeks after a week whose unit price changed by more than 2 %."""
    C = change_weeks(unit_price(Yu, Du), CHANGE_READ)
    out = set()
    for i, c in zip(*np.nonzero(C)):
        for k in range(1, AFTER_WEEKS + 1):
            if c + k < len(weeks):
                out.add((ids[i], str(weeks[c + k].date())))
    return out


# ------------------------------------------------------------------------------------------------ the stage
def _resolved(cfg: dict) -> dict:
    return {"stage": "factors2_select", "protocol": PROTOCOL, "config": cfg, "variants": [v for v, _ in variants()],
            "origins": {"every": SEL_EVERY, "count": N_ORIGINS}, "horizons": list(SEL_H), "perm_seeds": list(PERM_SEEDS),
            "shift_w1": F.SHIFT_W1, "price": {"columns": P_COLS, "weeks": O.PRICE_WEEKS, "change_feature": CHANGE_P,
                                              "change_reading": CHANGE_READ, "after_weeks": AFTER_WEEKS},
            "system": {k: v for k, v in F.run_params(1, None, False).items() if k != "workers"}}


def _ctx():
    items, weeks, Y, D, u, ids = F._ctx_arrays()
    cats = O.categories(ids)
    return items, weeks, Y, D, u, ids, cats


def _stem(b: int, v: str) -> str:
    return f"b{b:02d}_{v.replace('+', '_').replace('~', '-')}"


def jobs(weeks) -> list[tuple[int, list[int], str, dict]]:
    return [(b, org, v, spec) for b, org in selection_blocks(weeks) for v, spec in variants()]


def select(workers: int = 4, shard: str | None = None, cfg_path: Path = CFG) -> Path:
    """Parts only. Resumable; with --shard i/n only jobs j with j % n == i are run."""
    from .datasets import data_dir
    from .harness import verify
    cfg = json.loads(Path(cfg_path).read_text())
    out = O.run_dir("iowa_factors2_select", _resolved(cfg))
    if (out / "manifest.json").exists():
        return out
    rec = data_dir() / "runs" / cfg["forecasts_run"]
    if verify(rec):
        raise SystemExit("recorded forecasts do not verify")
    free0 = shutil.disk_usage(rec).free / 1e9
    if free0 < float(cfg.get("min_start_gb", 3.0)) and not any((out / "parts").glob("*.parquet")):
        raise SystemExit(f"refused: {free0:.2f} GB free, Part A starts only with {cfg.get('min_start_gb', 3.0)} GB (D11.1 point 6)")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    items, weeks, Y, D, u, ids, cats = _ctx()
    tabs = Tables(Y[u], D[u], ids, weeks, cats)
    recf = pd.read_parquet(rec / "system_forecasts.parquet")
    allorg = O.block_origins(weeks)
    i0, n = F._shard(shard)
    work = out / f"work_{i0}"
    exog_cache: dict[str, dict | None] = {}
    for j, (b, sorg, v, spec) in enumerate(jobs(weeks)):
        stem = _stem(b, v)
        if (out / "parts" / f"{stem}.parquet").exists() or j % n != i0:
            continue
        free = shutil.disk_usage(out).free / 1e9
        if free < float(cfg.get("min_free_gb", 1.2)):
            raise SystemExit(f"stopped: {free:.2f} GB free, below {cfg.get('min_free_gb', 1.2)} GB")
        if v not in exog_cache:
            exog_cache[v] = tabs.write(spec, work / "exog" / f"{v.replace('+', '_').replace('~', '-')}.parquet")
        exog = exog_cache[v]
        keep = {str(weeks[o].date()) for o in allorg[b]} if v == "H" else {str(weeks[o].date()) for o in sorg}
        bw = work / f"b{b:02d}"
        for old in work.glob("b[0-9][0-9]"):              # one block's panel on disk at a time
            if old != bw:
                shutil.rmtree(old, ignore_errors=True)
        t, meta = F.block_run(bw, ids, weeks, Y[u], allorg[b], F.run_params(workers, exog, False), keep)
        if v == "H":
            r = recf[recf.origin.isin(keep)].sort_values(["unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
            s_ = t.sort_values(["unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
            cols = ["unique_id", "origin", "horizon", "yhat", "lo_80", "hi_80", "model"]
            same = len(r) == len(s_) and r[cols].equals(s_[cols])
            meta["equals_recorded"], meta["recorded_rows_compared"] = bool(same), int(len(r))
            if not same:
                raise SystemExit(f"H does not reproduce the recorded forecasts in block {b}")
        t = t[t.origin.isin({str(weeks[o].date()) for o in sorg}) & t.horizon.isin(SEL_H)]
        t[["unique_id", "origin", "horizon", "yhat", "model", "demand_class"]].to_parquet(out / "parts" / f"{stem}.parquet", index=False)
        (out / "parts" / f"{stem}.json").write_text(json.dumps({"block": b, "variant": v, "free_gb_before": round(free, 2), **meta}, indent=1) + "\n")
        print(f"{stem} {meta['seconds']} s, {free:.2f} GB free", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    return out


def finalize(cfg_path: Path = CFG) -> Path:
    """The tables and the manifest, once: an exclusive lock file; refused while a part is missing."""
    from .datasets import data_dir
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg = json.loads(Path(cfg_path).read_text())
    res = _resolved(cfg)
    out = O.run_dir("iowa_factors2_select", res)
    if (out / "manifest.json").exists():
        return out
    items, weeks, Y, D, u, ids, cats = _ctx()
    jb = jobs(weeks)
    stems = [_stem(b, v) for b, _, v, _ in jb]
    missing = [s for s in stems if not (out / "parts" / f"{s}.parquet").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(stems)} parts missing, e.g. {missing[:3]}")
    try:
        fd = os.open(out / "finalize.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("another finalize holds the lock") from None
    os.close(fd)
    fc = pd.concat([pd.read_parquet(out / "parts" / f"{s}.parquet").assign(method=v) for s, (_, _, v, _) in zip(stems, jb)], ignore_index=True)
    meta = [json.loads((out / "parts" / f"{s}.json").read_text()) for s in stems]
    start = weeks.get_loc(pd.Timestamp(O.YEARS["tuning"][0]))
    E = O.eligible(Y, start)
    err = pd.concat([F.scaled_errors(g, items, weeks, Y, E, start).assign(method=v) for v, g in fc.groupby("method", sort=False)], ignore_index=True)
    n_all = len(err)
    err = tuning_targets_only(err)
    dropped = n_all - len(err)
    # target week of each point
    wk = pd.DatetimeIndex(weeks)
    err["target"] = [str((pd.Timestamp(o) + pd.Timedelta(weeks=int(h))).date()) for o, h in zip(err.origin, err.horizon)]
    ev = event_weeks()
    ac = after_change(Y[u], D[u], ids, wk)
    err["event"] = err.target.isin(ev)
    err["after_change"] = [(s, t) in ac for s, t in zip(err.series, err.target)]
    tabs = selection_tables(err, cfg)
    names = []
    for k, df in tabs.items():
        names.append(O._write(out, f"{k}.csv" if isinstance(df, pd.DataFrame) else f"{k}.json", df))
    sel = tabs["selected"]
    names.append(O._write(out, "run_parts.json", meta))
    pts = err.pivot_table(index=["origin", "series", "horizon"], columns="method", values="loss", aggfunc="first")
    info = {"eligible_items_tuning": int(E.sum()), "origins": sorted(fc.origin.unique().tolist()), "horizons": list(SEL_H),
            "points_common": int(pts.dropna().shape[0]), "event_target_weeks": sorted(t for t in ev if t in set(err.target)),
            "result": sel["result"], "label": PH,
            "points_left_out_target_in_year1": int(dropped), "left_out_rule": "D11.1 point 4: the horizon-2 target of origin 2024-10-21"}
    names.append(O._write(out, "info.json", info))
    shutil.rmtree(out / "parts")
    (out / "finalize.lock").unlink()
    rec = data_dir() / "runs" / cfg["forecasts_run"]
    O.write_manifest(out, "iowa_factors2_select", res, [O.WEEKLY, O.WAREHOUSE, O.ITEMS, rec / "manifest.json", Path(cfg_path)], names,
                     started, t0, {"wall_seconds_parts_sum": round(sum(m["seconds"] for m in meta), 1)})
    return out


def selection_tables(err: pd.DataFrame, cfg: dict) -> dict:
    """Pooled error per variant on the points every variant has, for readings (i), (ii), (iii); the paired tests of
    reading (i) (rq2.run_family, DM-HLN with overlap lags of spacing 2, block bootstrap, Holm over the two horizons) and
    the comparison with each control."""
    from .rq2 import run_family
    allv = [v for v, _ in variants()]
    w = err.pivot_table(index=["origin", "series", "horizon"], columns="method", values="loss", aggfunc="first")
    flags = err.drop_duplicates(["origin", "series", "horizon"]).set_index(["origin", "series", "horizon"])[["event", "after_change", "target"]]
    common = w[allv].dropna().join(flags)
    rows = []
    for reading, m in (("i all target weeks", np.ones(len(common), bool)), ("ii event weeks", common.event.to_numpy(bool)),
                       ("iii after a price change", common.after_change.to_numpy(bool))):
        c = common[m]
        for v in allv:
            rows.append({"reading": reading, "variant": v, "pooled_error": float(c[v].mean()),
                         **{f"error_h{h}": float(c[v].xs(h, level="horizon").mean()) for h in SEL_H}, "points": int(len(c))})
    pooled = pd.DataFrame(rows)
    long = common[allv].reset_index().melt(id_vars=["origin", "series", "horizon"], var_name="method", value_name="loss")
    tests, groups = [], {}
    pe = pooled[pooled.reading == "i all target weeks"].set_index("variant").pooled_error
    for g, (a, b, ctrl) in GROUP_TESTS.items():
        specs = [{"filter": {"horizon": h}, "a": a, "b": b, "loss": "loss", "h": h} for h in SEL_H]
        r = run_family(specs, long, SEL_EVERY, int(cfg["n_boot"]), int(cfg["seed"]))
        r.insert(0, "group", g)
        tests.append(r)
        pa = {int(x.horizon): bool(x.dm_p_holm < 0.05 and x.ci_hi < 0) for x in r.itertuples()}
        cond_b = {c: bool(pe[a] < pe[c]) for c in ctrl}
        groups[g] = {"variant": a, "baseline": b, "pooled_error": float(pe[a]), "baseline_pooled_error": float(pe[b]),
                     "a_by_horizon": pa, "condition_a": any(pa.values()), "controls": {c: float(pe[c]) for c in ctrl},
                     "condition_b_by_control": cond_b, "condition_b": all(cond_b.values()), "passed": any(pa.values()) and all(cond_b.values())}
    w1 = groups["W1"]["passed"]
    p = groups["W1+P"]["passed"] if w1 else groups["P"]["passed"]
    driver = "H" + ("+W1" if w1 else "") + ("+P" if p else "")
    sel = {"groups": groups, "passed": [g for g in GROUP_TESTS if groups[g]["passed"]], "driver": driver,
           "result": "no group passed; driver forecast = H" if driver == "H" else f"driver forecast = {driver}",
           "driver_rule": "W1 is in the driver when test W1 passes; P is in it when the P test of the same baseline passes "
                          "(H+W1+P vs H+W1 if W1 is in, else H+P vs H)",
           "reading_of_condition_a": "as D9: at one or more of the two horizons the Holm p < 0.05 and the bootstrap interval of "
                                     "(variant - baseline) entirely below zero", "label": PH}
    return {"pooled": pooled, "tests": pd.concat(tests, ignore_index=True), "selected": sel}


# ------------------------------------------------------------------------------------------------ timing probe
def time_one(variant: str = "H+W1+P", workers: int = 4) -> dict:
    import tempfile
    cfg = json.loads(CFG.read_text())
    free = shutil.disk_usage(Path.home()).free / 1e9
    if free < float(cfg.get("min_start_gb", 3.0)):
        raise SystemExit(f"refused: {free:.2f} GB free, Part A needs {cfg.get('min_start_gb', 3.0)} GB (D11.1 point 6)")
    t0 = time.perf_counter()
    items, weeks, Y, D, u, ids, cats = _ctx()
    tabs = Tables(Y[u], D[u], ids, weeks, cats)
    t_tab = time.perf_counter() - t0
    spec = dict(variants())[variant]
    b, sorg = selection_blocks(weeks)[1]
    work = Path(tempfile.mkdtemp(prefix="iowa_factors2_time_", dir=str(Path(os.environ.get("TMPDIR", "/tmp")))))
    peak = {"bytes": 0}
    try:
        exog = tabs.write(spec, work / "exog" / "x.parquet")
        size_exog = (work / "exog" / "x.parquet").stat().st_size if exog else 0
        import threading
        stop = threading.Event()
        def watch():
            while not stop.is_set():
                s = sum(f.stat().st_size for f in work.rglob("*") if f.is_file())
                peak["bytes"] = max(peak["bytes"], s)
                stop.wait(2.0)
        th = threading.Thread(target=watch, daemon=True)
        th.start()
        t, meta = F.block_run(work, ids, weeks, Y[u], O.block_origins(weeks)[b], F.run_params(workers, exog, False),
                              {str(weeks[o].date()) for o in sorg})
        stop.set()
        th.join()
    finally:
        shutil.rmtree(work)
    return {"variant": variant, "block": b, "selected_origins_in_block": len(sorg), "seconds_block": meta["seconds"],
            "seconds_tables": round(t_tab, 1), "rows": int(len(t)), "exog_bytes": size_exog, "peak_work_bytes": peak["bytes"],
            "parent_peak_rss_mb": meta["parent_peak_rss_mb"], "lgbm_seconds": meta["lgbm_seconds"],
            "blocks": len(selection_blocks(weeks)), "variants": len(variants())}


# ------------------------------------------------------------------------------------------------ follow-up (only if a group passed)
SELECTED = Path(__file__).resolve().parent / "configs" / "iowa_factors2_selected.json"


def _selected() -> dict:
    if not SELECTED.exists():
        raise SystemExit(f"{SELECTED} is missing: the selection must be committed before the follow-up")
    sel = json.loads(SELECTED.read_text())
    if not sel["passed"] or sel["driver"] == "H":
        raise SystemExit("no group passed; driver forecast = H (D11): the follow-up is not run")
    return sel


def driver_spec(driver: str) -> dict:
    """The added columns of the driver forecast: H+P -> price; H+W1 -> W1; H+W1+P -> both."""
    spec = {}
    if "+W1" in driver:
        spec["w1"] = "real"
    if driver.endswith("+P"):
        spec["p"] = "real"
    if not spec or driver not in ("H+P", "H+W1", "H+W1+P"):
        raise SystemExit(f"unknown driver {driver}")
    return spec


def _resolved_run(cfg: dict, sel: dict) -> dict:
    return {"stage": "factors2_run", "protocol": PROTOCOL, "amendment": "D11.1 (commit 6a06293)", "config": cfg,
            "selected": {k: sel[k] for k in ("passed", "driver", "selection_run")}, "selected_sha256": O._sha(SELECTED),
            "driver_spec": driver_spec(sel["driver"]), "system": {k: v for k, v in F.run_params(1, None).items() if k != "workers"},
            "block": O.BLOCK, "warmup": O.WARMUP}


def run(workers: int = 4, cfg_path: Path = CFG) -> Path:
    """D11 follow-up: the driver forecast for every block of iowa_ops.forecasts (same origins, refits and panel as the
    recorded forecasts), then iowa_factors.evaluate_driver: settings on the tuning year, year 1 and year 2 accuracy,
    ordering simulation and paired differences, the driver's D3 live setting. Resumable (parts per block)."""
    from .datasets import data_dir
    from .harness import verify
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg, sel = json.loads(Path(cfg_path).read_text()), _selected()
    res = _resolved_run(cfg, sel)
    out = O.run_dir("iowa_factors2_run", res)
    if (out / "manifest.json").exists():
        return out
    runs = data_dir() / "runs"
    fc_dir = runs / cfg["forecasts_run"]
    pc = json.loads(O.POSTHOC.read_text())
    rec = {k: runs / v for k, v in pc["recorded_runs"].items()}
    for d in [fc_dir, runs / sel["selection_run"], *rec.values()]:
        if verify(d):
            raise SystemExit(f"{d} does not verify")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    items, weeks, Y, D, u, ids, cats = _ctx()
    tabs = Tables(Y[u], D[u], ids, weeks, cats)
    work = out / "work"
    exog = tabs.write(driver_spec(sel["driver"]), work / "exog.parquet")
    blocks = O.block_origins(weeks)
    for b, org in enumerate(blocks):
        part = out / "parts" / f"block_{b:02d}.parquet"
        if part.exists():
            continue
        free = shutil.disk_usage(out).free / 1e9
        if free < float(cfg.get("min_free_gb", 1.2)):
            raise SystemExit(f"stopped: {free:.2f} GB free, below {cfg.get('min_free_gb', 1.2)} GB")
        bw = work / "block"
        shutil.rmtree(bw, ignore_errors=True)
        t, meta = F.block_run(bw, ids, weeks, Y[u], org, F.run_params(workers, exog), {str(weeks[o].date()) for o in org})
        t.to_parquet(part, index=False, compression="zstd")
        (out / "parts" / f"block_{b:02d}.json").write_text(json.dumps({"block": b, "free_gb_before": round(free, 2), **meta}, indent=1) + "\n")
        shutil.rmtree(bw, ignore_errors=True)
        print(f"block {b} {meta['seconds']} s, {free:.2f} GB free", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    fc = pd.concat([pd.read_parquet(out / "parts" / f"block_{b:02d}.parquet") for b in range(len(blocks))], ignore_index=True)
    fc = fc.sort_values(["unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
    fc.to_parquet(out / "driver_forecasts.parquet", index=False, compression="zstd")
    meta = [json.loads((out / "parts" / f"block_{b:02d}.json").read_text()) for b in range(len(blocks))]
    names = ["driver_forecasts.parquet", O._write(out, "blocks.json", meta)]
    names += F.evaluate_driver(out, fc, fc_dir, rec, pc, cfg)
    shutil.rmtree(out / "parts")
    O.write_manifest(out, "iowa_factors2_run", res,
                     [O.WEEKLY, O.WAREHOUSE, O.ITEMS, O.COSTS, fc_dir / "system_forecasts.parquet", Path(cfg_path), SELECTED, O.POSTHOC, O.CHOSEN]
                     + [rec[k] / "manifest.json" for k in rec], names, started, t0,
                     {"scale_seconds_sum": round(sum(m["seconds"] for m in meta), 1), "label": PH})
    return out


def seal2(workers: int = 4) -> Path:
    """The second sealed forecast (D11): the driver forecast with data to the week of 2026-10-19 for the weeks
    2026-10-26 .. 2026-12-28, items as the first seal (eligible at the data end). Price columns come from weeks up to
    2026-10-19 only. Category totals have no own price (D11 defines P per product): their sealed forecast is H, the
    history forecast, stated in the summary. The first seal and the D3 settings are not read or changed."""
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    sel = _selected()
    H = len(pd.date_range(*O.LIVE, freq="7D"))
    spec = driver_spec(sel["driver"])
    res = {"name": "iowa_factors2_seal2", "protocol": PROTOCOL + ", live test", "data_end": str(O.DATA_END.date()),
           "weeks": list(O.LIVE), "horizon": H, "driver": sel["driver"], "driver_spec": spec, "selected_sha256": O._sha(SELECTED),
           "categories": "history forecast H (no own price for a category)",
           "system": {k: v for k, v in O.scale_params(H, H, 1).items() if k != "workers"}}
    out = O.run_dir("iowa_factors2_seal2", res)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already sealed")
    out.mkdir(parents=True, exist_ok=True)
    items, weeks, Y, D = O.demand_matrix()
    if weeks[-1] != O.DATA_END:
        raise SystemExit("the weekly table does not end at the data end of the first seal")
    e = O.eligible(Y, len(weeks))
    ids = [items[i] for i in np.flatnonzero(e)]
    Ye, De, cat = Y[e], D[e], O.categories(items)[e]
    cats = sorted(set(cat))
    Yc = np.stack([Ye[cat == k].sum(axis=0) for k in cats])
    tabs = Tables(Ye, De, ids, weeks, cat)
    exog = tabs.write(spec, out / "factor_table.parquet")
    work = out / "work"
    O.write_panel(work / "items" / "sales_weekly.csv", ids, weeks, Ye, len(weeks) - 1)
    O.write_panel(work / "categories" / "sales_weekly.csv", ["cat_" + k for k in cats], weeks, Yc, len(weeks) - 1)
    runs = {"items": O.run_scale(work / "items", out / "scale_items", {**O.scale_params(H, H, workers), "scale_lgbm_exog": exog}),
            "categories": O.run_scale(work / "categories", out / "scale_categories", O.scale_params(H, H, workers))}
    f = pd.concat([O._issued(out / "scale_items", "item"), O._issued(out / "scale_categories", "category")], ignore_index=True)
    f["method"] = "driver"
    f = f.sort_values(["level", "series", "horizon"], kind="mergesort").reset_index(drop=True)
    fw = [str(d.date()) for d in pd.date_range(*O.LIVE, freq="7D")]
    if sorted(set(f.week)) != fw:
        raise SystemExit("second seal: weeks differ from the live weeks")
    f.to_parquet(out / "sealed_forecast_driver.parquet", index=False, compression="zstd")
    tab = pd.read_parquet(out / "factor_table.parquet")
    first = tab.groupby("unique_id").ds.max()
    summary = {"items": len(ids), "categories": len(cats), "weeks": fw, "driver": sel["driver"],
               "factor_table_columns": [c for c in tab.columns if c not in ("unique_id", "ds")],
               "price_rows_last_target_week": str(pd.Timestamp(first.max()).date()), "price_from_weeks_up_to": str(O.DATA_END.date()),
               "rows": {lv: int((f.level == lv).sum()) for lv in ("item", "category")}, "points_missing": int(f.forecast.isna().sum()),
               "sealed_forecast_driver_sha256": O._sha(out / "sealed_forecast_driver.parquet"),
               "scale_runs": {k: {kk: v[kk] for kk in ("seconds", "rule", "calibration", "selected")} for k, v in runs.items()},
               "categories_note": "category totals: history forecast H (no own price)",
               "first_seal_untouched": "iowa_ops_seal-b89b64284d5f (sha256 2a955950c7deac87b88a7407891c815a783c509e83561c4b018d11714199336f)",
               "label": PH}
    (out / "seal_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    shutil.rmtree(work)
    keep = ["sealed_forecast_driver.parquet", "seal_summary.json", "factor_table.parquet"]
    for sub in ("scale_items", "scale_categories"):
        for nm in ("issued_forecast.csv", "selection_frozen.json", "scale_issue_calibration.json", "evaluation_report.json", "scale_timing.json"):
            if (out / sub / nm).exists():
                keep.append(f"{sub}/{nm}")
        for nm in ("evaluation_forecasts.csv", "prequential_ranges.csv", "demand_classes.csv", "uncertainty_report.json"):
            (out / sub / nm).unlink(missing_ok=True)
    O.write_manifest(out, "iowa_factors2_seal2", res, [O.WEEKLY, O.WAREHOUSE, O.ITEMS, SELECTED], keep, started, t0)
    return out


def live_table(weekly: Path, dest: Path) -> dict:
    """The --factors table of iowa_ops.live_test for the D11 driver H+P: the per-item price table built from a newer
    weekly store x item table (rebuilt by tools/iowa_ingest.py; no network here), for the items live_test uses (eligible
    at 2026-10-26 with a pack size) and the weeks up to the live end. Each row d uses weeks up to d - 1 only."""
    import tempfile
    sel = _selected()
    if driver_spec(sel["driver"]) != {"p": "real"}:
        raise SystemExit("live_table builds the price table of driver H+P only")
    new = O.newer_weeks(weekly)
    if not new:
        raise SystemExit(f"refused: {weekly} has no week after {O.DATA_END.date()}")
    end = min(pd.Timestamp(new[-1]), O.last_live_week())
    with tempfile.TemporaryDirectory() as tmp:
        wh = Path(tmp) / "warehouse_live.parquet"
        O.build_warehouse(weekly, wh, end)
        items, weeks, Y, D = O.demand_matrix(wh, end)
    start = weeks.get_loc(pd.Timestamp(O.LIVE[0]))
    E = O.eligible(Y, start) & np.isfinite(O.packs(items))
    ids = [items[i] for i in np.flatnonzero(E)]
    tabs = Tables(Y[E], D[E], ids, weeks, O.categories(items)[E])
    exog = tabs.write({"p": "real"}, Path(dest))
    return {**exog, "items": len(ids), "end": str(end.date())}


# ------------------------------------------------------------------------------------------------ results tables
def results(d: Path) -> str:
    from .harness import verify
    d = Path(d)
    if verify(d):
        raise SystemExit(f"{d} does not verify")
    pooled, tests = pd.read_csv(d / "pooled.csv"), pd.read_csv(d / "tests.csv")
    sel = json.loads((d / "selected.json").read_text())
    L = []
    for rd, g in pooled.groupby("reading", sort=False):
        L += ["", f"Pooled scaled absolute error, reading {rd} ({int(g.points.iloc[0]):,} points; {PH}; file `pooled.csv`):", "",
              "| variant | pooled error | horizon 1 | horizon 2 |", "|---|---:|---:|---:|"]
        for r in g.itertuples():
            L.append(f"| {r.variant} | {r.pooled_error:.5f} | {r.error_h1:.5f} | {r.error_h2:.5f} |")
    L += ["", "Condition (a), variant minus baseline, reading (i) (DM-HLN, overlap lags at origin spacing 2; block bootstrap; "
          "Holm over the two horizons; file `tests.csv`):", "",
          "| test | variant | baseline | horizon | mean difference | 95 % interval | DM-HLN p | Holm p | (a) |", "|---|---|---|---:|---:|---|---:|---:|---|"]
    for r in tests.itertuples():
        ok = sel["groups"][r.group]["a_by_horizon"][str(int(r.horizon))]
        L.append(f"| {r.group} | {r.a} | {r.b} | {int(r.horizon)} | {r.mean_diff:+.5f} | {r.ci_lo:+.5f} to {r.ci_hi:+.5f} | {r.dm_p:.3g} | {r.dm_p_holm:.3g} | {'yes' if ok else 'no'} |")
    L += ["", "Pass or fail (file `selected.json`):", "", "| test | pooled error | baseline | (a) | controls (pooled error) | (b) | passed |",
          "|---|---:|---:|---|---|---|---|"]
    for g, x in sel["groups"].items():
        cs = "; ".join(f"{c} {v:.5f}" for c, v in x["controls"].items())
        L.append(f"| {g} | {x['pooled_error']:.5f} | {x['baseline_pooled_error']:.5f} | {'yes' if x['condition_a'] else 'no'} | {cs} | "
                 f"{'yes' if x['condition_b'] else 'no'} | {'yes' if x['passed'] else 'no'} |")
    L += ["", f"Result: {sel['result']}."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.iowa_factors2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tm = sub.add_parser("time")
    tm.add_argument("--variant", default="H+W1+P")
    tm.add_argument("--workers", type=int, default=4)
    se = sub.add_parser("select")
    se.add_argument("--workers", type=int, default=4)
    se.add_argument("--shard", default=None)
    sub.add_parser("finalize")
    rn = sub.add_parser("run")
    rn.add_argument("--workers", type=int, default=4)
    lt = sub.add_parser("live-table")
    lt.add_argument("weekly", type=Path)
    lt.add_argument("dest", type=Path)
    s2 = sub.add_parser("seal2")
    s2.add_argument("--workers", type=int, default=4)
    rs = sub.add_parser("results")
    rs.add_argument("dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "time":
        print(json.dumps(time_one(a.variant, a.workers), indent=1, default=str))
    elif a.cmd == "select":
        print(select(a.workers, a.shard))
    elif a.cmd == "finalize":
        print(finalize())
    elif a.cmd == "run":
        print(run(a.workers))
    elif a.cmd == "seal2":
        print(seal2(a.workers))
    elif a.cmd == "live-table":
        print(json.dumps(live_table(a.weekly, a.dest), indent=1))
    else:
        print(results(a.dir), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
