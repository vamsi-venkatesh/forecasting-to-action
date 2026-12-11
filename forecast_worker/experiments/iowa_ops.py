"""Iowa operations case (docs/forecast/thesis/PROTOCOL_IOWA_OPS.md, sections 1-6): one company, the state warehouse.

    python -m forecast_worker.experiments.iowa_ops seal        [--workers 6]      section 6, the sealed live forecast
    python -m forecast_worker.experiments.iowa_ops forecasts   [--workers 6]      system forecasts for every simulated week
    python -m forecast_worker.experiments.iowa_ops simulate    configs/iowa_ops.json   sections 2-5 (tuning, year 1, 2, ...)
    python -m forecast_worker.experiments.iowa_ops posthoc_inactive                 addition D7 (post hoc, exploratory)
    python -m forecast_worker.experiments verify <run dir>

Demand of an item in a week = bottles of that item ordered by all stores in that week (sum over stores of
derived/weekly_store_item.parquet; a negative weekly total is set to 0 and counted). Weeks are Mondays.

Timing (protocol section 3, tested). Simulated week t = 0..T-1 of a year. At the END of week t the demand of weeks
<= t is known and an order is placed; with lead time L weeks it arrives at the START of week t + L + 1, so the order-up-to
level must cover weeks t+1 .. t+L+1 (W = L + 1 weeks; lead time 1 -> W = 2, "each order covers two weeks"). In week t:
receive what is due, fill min(on hand, demand), the rest is lost, hold the end stock. Orders are whole cases (`pack`),
order-up-to S: q = round_up_to_case(max(S - position, 0)), position = on hand + on order. Start stock of a year = the
method's order-up-to level at the decision made at the end of the week before the year, rounded up to whole cases, with
nothing on order.

Costs (section 3): c_t, p_t = the state's bottle cost and retail price last recorded in a week <= t - 1 (known at the
decision before week t); holding per bottle on hand at the end of week t = 0.25 c_t / 52; lost bottle = p_t - c_t.
Fill rate = sum p_t * filled / sum p_t * demand over items and weeks (price weighted).

Every forecast for week t uses only weeks < t: the history matrix handed to a method at the end of week t is
Y[:, :t+1] (absolute indices), and the system's forecasts come from the scale path with rows published only up to the
origin (tested).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import value as V
from ..value import (case_round, choose, conservation, costs, fixed_rule, lowest_cost, oracle,  # noqa: F401  (moved
                     policy_levels, pool_quantiles, seasonal_index, simulate_weeks, spreadsheet, spreadsheet_weekly,  # to the product
                     spreadsheet_window)                                                                      # module, P3)

IOWA = Path(os.environ.get("IOWA_DATA_DIR", "data/iowa-liquor"))
DERIVED = IOWA / "derived"
WEEKLY = DERIVED / "weekly_store_item.parquet"
ITEMS = DERIVED / "item_attributes.parquet"
COSTS = DERIVED / "item_cost_history.parquet"
WAREHOUSE = DERIVED / "warehouse_weekly_item.parquet"
DATA_END = pd.Timestamp("2026-10-19")          # the last week anyone may read (protocol section 1 / 9)
FIRST_WEEK = pd.Timestamp("2012-01-02")
YEARS = {"tuning": ("2023-11-06", "2024-10-28"), "year1": ("2024-11-04", "2025-10-27"), "year2": ("2025-11-03", "2026-10-19")}
LIVE = ("2026-10-26", "2026-12-28")
ELIG_WEEKS, ELIG_SHARE, ELIG_RECENT = 104, 0.80, 8
HOLD_RATE = 0.25
K_GRID = [round(2.0 + 0.25 * i, 2) for i in range(17)]          # fixed rule 2.0 .. 6.0
Z_GRID = [round(0.25 * i, 2) for i in range(13)]                # spreadsheet 0.0 .. 3.0
TAU_GRID = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99]
TARGET_FILL = 0.95
SEASON = 52
Z80 = 1.2815515655446004                                        # standard normal 0.90 quantile (80 % central range)


# ------------------------------------------------------------------------------------------------ data
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def weeks_axis(end: pd.Timestamp = DATA_END) -> pd.DatetimeIndex:
    return pd.date_range(FIRST_WEEK, end, freq="7D")


def build_warehouse(src: Path = WEEKLY, out: Path = WAREHOUSE, end: pd.Timestamp = DATA_END) -> dict:
    """Sum over stores per item and week (weeks <= DATA_END only; any later row is counted and dropped)."""
    t = pd.read_parquet(src, columns=["week", "item_no", "bottles", "dollars"])
    t["week"] = pd.to_datetime(t.week)
    late = int((t.week > end).sum())
    t = t[t.week <= end]
    g = t.groupby(["item_no", "week"], sort=True, observed=True)[["bottles", "dollars"]].sum().reset_index()
    neg = g.bottles < 0
    info = {"source_rows": int(len(t)), "rows_after_data_end_dropped": late, "item_weeks": int(len(g)),
            "negative_item_weeks_set_to_zero": int(neg.sum()), "negative_bottles_removed": float(-g.bottles[neg].sum())}
    g["bottles"] = g.bottles.clip(lower=0.0)
    g.to_parquet(out, index=False, compression="zstd")
    info["sha256"] = _sha(out)
    info["source_sha256"] = _sha(src)
    (out.with_suffix(".json")).write_text(json.dumps(info, indent=1) + "\n")
    return info


def demand_matrix(path: Path = WAREHOUSE, end: pd.Timestamp = DATA_END) -> tuple[list[str], pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """(items sorted, weeks 2012-01-02 .. DATA_END, Y bottles (n, T) with 0 for absent weeks, dollars (n, T))."""
    g = pd.read_parquet(path)
    g["week"] = pd.to_datetime(g.week)
    if (g.week > end).any():
        raise SystemExit("warehouse table has a week after the data end")
    weeks = weeks_axis(end)
    items = sorted(g.item_no.unique())
    ii = pd.Index(items).get_indexer(g.item_no)
    wi = weeks.get_indexer(g.week)
    if (wi < 0).any():
        raise SystemExit("a week is not a Monday of the axis")
    Y = np.zeros((len(items), len(weeks)))
    D = np.zeros_like(Y)
    Y[ii, wi] = g.bottles.to_numpy(float)
    D[ii, wi] = g.dollars.to_numpy(float)
    return items, weeks, Y, D


def rows_present(items: list[str], weeks: pd.DatetimeIndex, path: Path = WAREHOUSE) -> np.ndarray:
    """True where the warehouse table has a row (an order line by some store) for the item and week."""
    g = pd.read_parquet(path, columns=["item_no", "week"])
    R = np.zeros((len(items), len(weeks)), bool)
    R[pd.Index(items).get_indexer(g.item_no), weeks.get_indexer(pd.to_datetime(g.week))] = True
    return R


def eligible(Y: np.ndarray, start_ix: int) -> np.ndarray:
    """Section 1: demand > 0 in >= 80 % of the 104 weeks before the year and > 0 in at least one of the last 8 of them
    (the product function forecast_worker.value.eligible with this protocol's constants)."""
    return V.eligible(Y, start_ix, ELIG_WEEKS, ELIG_SHARE, ELIG_RECENT)


def cost_price(items: list[str], weeks: pd.DatetimeIndex, path: Path = COSTS) -> tuple[np.ndarray, np.ndarray]:
    """(c, p) as (n, T) matrices: the value last recorded in a week <= t (forward filled; NaN before the first record).
    The caller shifts by one week for 'known at the decision before week t'."""
    h = pd.read_parquet(path)
    h = h[h.week <= DATA_END]
    ii = pd.Index(items).get_indexer(h.item_no)
    wi = weeks.get_indexer(h.week)
    ok = (ii >= 0) & (wi >= 0)
    out = []
    for col in ("state_bottle_cost", "state_bottle_retail"):
        M = np.full((len(items), len(weeks)), np.nan)
        v = h[col].to_numpy(float)
        m = ok & np.isfinite(v)
        M[ii[m], wi[m]] = v[m]
        out.append(pd.DataFrame(M.T).ffill().to_numpy().T)
    return out[0], out[1]


def packs(items: list[str], path: Path = ITEMS) -> np.ndarray:
    a = pd.read_parquet(path, columns=["item_no", "pack"]).set_index("item_no").pack
    p = a.reindex(items).to_numpy(float)
    return np.where(np.isfinite(p) & (p >= 1), np.round(p), np.nan)


def categories(items: list[str], path: Path = ITEMS) -> np.ndarray:
    a = pd.read_parquet(path, columns=["item_no", "category_code"]).set_index("item_no").category_code
    return a.reindex(items).fillna("unknown").astype(str).to_numpy()


# ------------------------------------------------------------------------------------------------ spreadsheet method


# ------------------------------------------------------------------------------------------------ system (scale path)
ANSWERS = {"quantity_columns": {"qty": "units"}, "missing_weeks": "zero"}
PUBLISH_DAYS = 7          # a week's row is published the Monday after it ends (tools/iowa_bench.py)


def write_panel(path: Path, ids: list[str], weeks: pd.DatetimeIndex, Y: np.ndarray, last_ix: int) -> dict:
    """The product's input file (series_id, week_start, qty, available_at) with weeks from each series' first positive
    week to weeks[last_ix]; nothing after last_ix is written (counted as proof)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w") as fh:
        fh.write("series_id,week_start,qty,available_at\n")
        wk = weeks[: last_ix + 1]
        ws = wk.strftime("%Y-%m-%d").to_numpy()
        av = (wk + pd.Timedelta(days=PUBLISH_DAYS)).strftime("%Y-%m-%dT00:00:00Z").to_numpy()
        for sid, y in zip(ids, Y[:, : last_ix + 1]):
            pos = np.flatnonzero(y > 0)
            a = int(pos[0]) if len(pos) else 0
            q = np.char.mod("%.6g", y[a:])
            lines = np.char.add(np.char.add(np.char.add(np.char.add(np.char.add(np.char.add(sid + ",", ws[a:]), ","), q), ","), av[a:]), "\n")
            fh.write("".join(lines.tolist()))
            rows += len(lines)
    return {"rows": rows, "series": len(ids), "last_week": str(weeks[last_ix].date())}


def scale_params(horizon: int, holdout: int, workers: int) -> dict:
    """Scale path defaults (rule scale-rule-3, calibration v3: params left out); only the job's horizon, gap 0 (the
    target week is the week after the last data week), the holdout (>= horizon) and the worker count are set."""
    return {"frequency": "weekly", "answers": ANSWERS, "horizon": int(horizon), "gap": 0, "holdout": int(holdout),
            "workers": int(workers)}


def run_scale(work: Path, out: Path, params: dict) -> dict:
    from ..scale import evaluate
    from ..scale.pipeline import DEFAULT_RULE
    from ..scale.fastcal import calibration_of
    out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    res = evaluate(work, out, params)
    return {"seconds": round(time.perf_counter() - t, 2), "rule": DEFAULT_RULE, "calibration": calibration_of(params),
            "selected": res["summary"].get("selected"), "timing": res.get("timing")}


# ------------------------------------------------------------------------------------------------ run folders
def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def write_manifest(out: Path, name: str, resolved: dict, inputs: list[Path], outputs: list[str], started: str, t0: float,
                   extra: dict | None = None) -> None:
    """The harness's manifest shape (harness._write_manifest): `verify` re-hashes manifest, outputs and inputs."""
    from .harness import _git, _peak_rss_mb, _versions
    m = {"experiment": name, "config_sha256": hashlib.sha256(_canon(resolved).encode()).hexdigest(), "config": resolved,
         "inputs": {str(p): _sha(p) for p in sorted(inputs, key=str)}, "outputs": {n: _sha(out / n) for n in outputs},
         "environment": _versions(), "git": _git(), "started_utc": started,
         "wall_seconds": round(time.perf_counter() - t0, 2), "peak_rss_mb": _peak_rss_mb()}
    if extra:
        m["run"] = extra
    text = json.dumps(m, indent=1, sort_keys=True, default=str) + "\n"
    (out / "manifest.json").write_text(text)
    (out / "manifest.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "  manifest.json\n")


def run_dir(name: str, resolved: dict) -> Path:
    from .datasets import data_dir
    return data_dir() / "runs" / f"{name}-{hashlib.sha256(_canon(resolved).encode()).hexdigest()[:12]}"


# ------------------------------------------------------------------------------------------------ section 6: the seal
def _issued(out: Path, level: str) -> pd.DataFrame:
    f = pd.read_csv(out / "issued_forecast.csv", dtype={"unique_id": str})
    return pd.DataFrame({"level": level, "series": f.unique_id, "method": "system", "origin": f.origin, "week": f.period,
                         "horizon": f.horizon.astype(int), "forecast": f.forecast,
                         "lo_80": f["lo"], "hi_80": f["hi"], "lo_50": f.get("lo_50"), "hi_50": f.get("hi_50"),
                         "lo_90": f.get("lo_90"), "hi_90": f.get("hi_90"), "model": f.model.astype(str),
                         "range_method": f.get("method", pd.Series("", index=f.index)).astype(str)})


def seal(workers: int = 6) -> Path:
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    H = len(pd.date_range(*LIVE, freq="7D"))
    resolved = {"name": "iowa_ops_seal", "protocol": "docs/forecast/thesis/PROTOCOL_IOWA_OPS.md section 6",
                "data_end": str(DATA_END.date()), "weeks": list(LIVE), "horizon": H,
                "eligibility": {"weeks": ELIG_WEEKS, "share": ELIG_SHARE, "recent": ELIG_RECENT},
                "system": {k: v for k, v in scale_params(H, H, 1).items() if k != "workers"},
                "spreadsheet": "section 4 per week + 80 % range f -/+ 1.2816 sd26 (deviation note D1)",
                "categories": "sum of the eligible items of each category_code (item_attributes)"}
    out = run_dir("iowa_ops_seal", resolved)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already sealed")
    out.mkdir(parents=True, exist_ok=True)
    items, weeks, Y, _ = demand_matrix()
    if weeks[-1] != DATA_END:
        raise SystemExit("the data do not end on the week of 2026-10-19")
    e = eligible(Y, len(weeks))
    ids = [items[i] for i in np.flatnonzero(e)]
    Ye = Y[e]
    cat = categories(items)[e]
    c, p = cost_price(items, weeks)
    no_cost = int((~np.isfinite(c[e, -1]) | ~np.isfinite(p[e, -1])).sum())
    cats = sorted(set(cat))
    Yc = np.stack([Ye[cat == k].sum(axis=0) for k in cats])
    work = out / "work"
    pi = write_panel(work / "items" / "sales_weekly.csv", ids, weeks, Ye, len(weeks) - 1)
    pc = write_panel(work / "categories" / "sales_weekly.csv", ["cat_" + k for k in cats], weeks, Yc, len(weeks) - 1)
    runs = {"items": run_scale(work / "items", out / "scale_items", scale_params(H, H, workers)),
            "categories": run_scale(work / "categories", out / "scale_categories", scale_params(H, H, workers))}
    sysf = pd.concat([_issued(out / "scale_items", "item"), _issued(out / "scale_categories", "category")], ignore_index=True)
    fw = [str(d.date()) for d in pd.date_range(*LIVE, freq="7D")]
    sp = []
    for level, sid, M in (("item", ids, Ye), ("category", ["cat_" + k for k in cats], Yc)):
        f, lo, hi = spreadsheet_weekly(M, H)
        sp.append(pd.DataFrame({"level": level, "series": np.repeat(sid, H), "method": "spreadsheet",
                                "origin": str(DATA_END.date()), "week": np.tile(fw, len(sid)), "horizon": np.tile(np.arange(1, H + 1), len(sid)),
                                "forecast": f.ravel(), "lo_80": lo.ravel(), "hi_80": hi.ravel(), "model": "spreadsheet_section4",
                                "range_method": "f -/+ 1.2816 sd26, lower clipped at 0"}))
    sealed = pd.concat([sysf] + sp, ignore_index=True).sort_values(["level", "series", "method", "horizon"], kind="mergesort").reset_index(drop=True)
    bad = sorted(set(sealed.week) - set(fw))
    if bad:
        raise SystemExit(f"sealed weeks differ from {LIVE}: {bad[:3]}")
    sealed.to_parquet(out / "sealed_forecast.parquet", index=False, compression="zstd")
    summary = {"data_end": str(DATA_END.date()), "weeks": fw, "items": len(ids), "categories": len(cats),
               "eligible_items_without_cost_or_price_on_2026_10_19": no_cost,
               "rows": {f"{lv}/{m}": int(len(g)) for (lv, m), g in sealed.groupby(["level", "method"])},
               "system_points_missing": int(sealed[sealed.method == "system"].forecast.isna().sum()),
               "panels": {"items": pi, "categories": pc},
               "scale_runs": {k: {kk: v[kk] for kk in ("seconds", "rule", "calibration", "selected")} for k, v in runs.items()},
               "scoring_fixed_in_protocol": "WAPE and 80 % range coverage on every week published by 15 December 2026, "
                                            "system and spreadsheet",
               "sealed_forecast_sha256": _sha(out / "sealed_forecast.parquet")}
    (out / "seal_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    import shutil
    shutil.rmtree(work)
    keep = ["sealed_forecast.parquet", "seal_summary.json"]
    for sub in ("scale_items", "scale_categories"):
        for n in ("issued_forecast.csv", "selection_frozen.json", "scale_issue_calibration.json", "evaluation_report.json", "scale_timing.json"):
            if (out / sub / n).exists():
                keep.append(f"{sub}/{n}")
    write_manifest(out, "iowa_ops_seal", resolved, [WEEKLY, WAREHOUSE, ITEMS, COSTS], keep, started, t0,
                   {"timing": {k: v["timing"] for k, v in runs.items()}})
    return out


# ------------------------------------------------------------------------------------------------ simulation (sections 2-5)


# ------------------------------------------------------------------------------------------------ system forecasts, every simulated week
WARMUP = "2022-11-07"           # deviation D2: the error pool's warm-up starts here
BLOCK = 8                       # deviation D2 / scale path weekly default: estimated every 8 weeks, rolled forward between
FC_HORIZON = 3                  # h = 1..3 covers the author-time-2 sensitivity window (W = 3)
FC_HOLDOUT = 8                  # scale path default holdout: the block's origins are its tail


def block_origins(weeks: pd.DatetimeIndex) -> list[list[int]]:
    """Decision origins (absolute week indices) from WARMUP to DATA_END in blocks of 8 consecutive weeks."""
    a = weeks.get_loc(pd.Timestamp(WARMUP))
    o = list(range(a, len(weeks)))
    return [o[i:i + BLOCK] for i in range(0, len(o), BLOCK)]


def union_items(Y: np.ndarray, weeks: pd.DatetimeIndex) -> np.ndarray:
    m = np.zeros(Y.shape[0], bool)
    for a, _ in YEARS.values():
        m |= eligible(Y, weeks.get_loc(pd.Timestamp(a)))
    return m


def _selected_tail(out: Path, origins: set[str]) -> tuple[pd.DataFrame, dict]:
    rep = json.loads((out / "evaluation_report.json").read_text())
    sel = rep["selection"]["selected_by_segment"]
    keep = []
    for ch in pd.read_csv(out / "evaluation_forecasts.csv", dtype={"unique_id": str}, chunksize=2_000_000):
        t = ch[(ch.split == "tail") & ch.origin.isin(origins)]
        keep.append(t[t.model.to_numpy() == t.demand_class.map(sel).to_numpy()])
    t = pd.concat(keep, ignore_index=True)
    return t[["unique_id", "origin", "horizon", "ds", "yhat", "lo_50", "hi_50", "lo_80", "hi_80", "lo_90", "hi_90",
              "y", "model", "demand_class"]], {"selected_by_segment": sel, "cut": rep["population"].get("holdout_from"),
                                                 "backtest_origins": rep["population"].get("backtest_origins")}


def forecasts(workers: int = 6) -> Path:
    """Deviation D2: one scale-path evaluation per block of 8 decision weeks. Block b's panel ends at the week after its
    last origin (published rows only); the backtest ends at the block's first origin (holdout 8), the models are
    estimated once there (weekly refit 8) and rolled forward to every origin of the block (the tail), each origin's
    history masked to what was published by it. Resumable: a finished block's rows are kept as a part file."""
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    resolved = {"name": "iowa_ops_forecasts", "protocol": "PROTOCOL_IOWA_OPS.md sections 4, D2", "warmup": WARMUP,
                "block": BLOCK, "system": {k: v for k, v in scale_params(FC_HORIZON, FC_HOLDOUT, 1).items() if k != "workers"},
                "items": "union of the eligible items of the tuning year, year 1 and year 2", "data_end": str(DATA_END.date())}
    out = run_dir("iowa_ops_forecasts", resolved)
    if (out / "manifest.json").exists():
        return out
    (out / "parts").mkdir(parents=True, exist_ok=True)
    items, weeks, Y, _ = demand_matrix()
    u = union_items(Y, weeks)
    ids = [items[i] for i in np.flatnonzero(u)]
    blocks, info = block_origins(weeks), []
    for b, org in enumerate(blocks):
        part = out / "parts" / f"block_{b:02d}.parquet"
        meta = out / "parts" / f"block_{b:02d}.json"
        if part.exists() and meta.exists():
            info.append(json.loads(meta.read_text()))
            continue
        last = min(org[-1] + 1, len(weeks) - 1)
        work = out / "work"
        if work.exists():
            import shutil
            shutil.rmtree(work)
        pi = write_panel(work / "panel" / "sales_weekly.csv", ids, weeks, Y[u], last)
        r = run_scale(work / "panel", work / "scale", scale_params(FC_HORIZON, FC_HOLDOUT, workers))
        names = {str(weeks[o].date()) for o in org}
        t, sel = _selected_tail(work / "scale", names)
        t.to_parquet(part, index=False, compression="zstd")
        tm = json.loads((work / "scale" / "scale_timing.json").read_text())
        rec = {"block": b, "origins": sorted(names), "panel_last_week": pi["last_week"], "rows": pi["rows"],
               "seconds": r["seconds"], **sel, "parent_peak_rss_mb": tm["execution"].get("parent_peak_rss_mb"),
               "worker_peak_rss_mb_sum": tm["execution"].get("worker_peak_rss_mb_sum"),
               "origins_without_forecast_h1": {o: int(len(ids) - (t[(t.origin == o) & (t.horizon == 1)].unique_id.nunique())) for o in sorted(names)}}
        meta.write_text(json.dumps(rec, indent=1) + "\n")
        info.append(rec)
        import shutil
        shutil.rmtree(work)
        print(f"block {b + 1}/{len(blocks)} {rec['origins'][0]}..{rec['origins'][-1]} {r['seconds']} s", flush=True)
    allf = pd.concat([pd.read_parquet(out / "parts" / f"block_{b:02d}.parquet") for b in range(len(blocks))], ignore_index=True)
    allf = allf.sort_values(["unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
    allf.to_parquet(out / "system_forecasts.parquet", index=False, compression="zstd")
    summary = {"items": len(ids), "blocks": len(blocks), "origins": int(allf.origin.nunique()), "rows": int(len(allf)),
               "seconds_scale_total": round(sum(x["seconds"] for x in info), 1),
               "max_parent_peak_rss_mb": max(x["parent_peak_rss_mb"] or 0 for x in info),
               "max_worker_peak_rss_mb_sum": max(x["worker_peak_rss_mb_sum"] or 0 for x in info), "blocks_detail": info}
    (out / "forecasts_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    import shutil
    shutil.rmtree(out / "parts")
    write_manifest(out, "iowa_ops_forecasts", resolved, [WEEKLY, WAREHOUSE, ITEMS], ["system_forecasts.parquet", "forecasts_summary.json"],
                   started, t0)
    return out


# ------------------------------------------------------------------------------------------------ deviation D2: price, cost, system level
MARKUP = 1.5
PRICE_WEEKS = 8
POOL = 52


def price_from_dollars(Y: np.ndarray, D: np.ndarray, start: int, T: int) -> np.ndarray:
    """D2.1: p for week start+t = dollars / bottles of the item over its last 8 weeks with sales before the decision
    (the product function forecast_worker.value.price_from_revenue)."""
    return V.price_from_revenue(Y, D, start, T, PRICE_WEEKS)


def recorded_cost_price(items, weeks, start: int, T: int) -> tuple[np.ndarray, np.ndarray]:
    """D2.1 exploratory: the state's recorded cost and price last recorded in a week <= t-1 (NaN where none)."""
    c, p = cost_price(items, weeks)
    return c[:, start - 1: start - 1 + T], p[:, start - 1: start - 1 + T]


def forecast_tensor(fc: pd.DataFrame, items: list[str], weeks: pd.DatetimeIndex, H: int = FC_HORIZON,
                    col: str = "yhat") -> np.ndarray:
    """F[i, origin week index, h-1] from the cache (NaN where the system made no forecast)."""
    F = np.full((len(items), len(weeks), H), np.nan)
    ii = pd.Index(items).get_indexer(fc.unique_id.astype(str))
    oi = weeks.get_indexer(pd.to_datetime(fc.origin))
    m = (ii >= 0) & (oi >= 0) & (fc.horizon.to_numpy() <= H)
    F[ii[m], oi[m], fc.horizon.to_numpy()[m] - 1] = fc[col].to_numpy(float)[m]
    return F


def system_levels(F: np.ndarray, Y: np.ndarray, start: int, T: int, W: int, taus) -> tuple[np.ndarray, dict]:
    """D2.2: the product function forecast_worker.value.system_levels with this protocol's pool of 52 errors."""
    return V.system_levels(F, Y, start, T, W, taus, POOL)


# ------------------------------------------------------------------------------------------------ one year
CHOSEN = Path(__file__).resolve().parent / "configs" / "iowa_ops_chosen.json"
CONFIG = Path(__file__).resolve().parent / "configs" / "iowa_ops.json"


class Ctx:
    """Everything a year run reads, loaded once."""

    def __init__(self, fc_dir: Path):
        self.items, self.weeks, self.Y, self.D = demand_matrix()
        self.R = rows_present(self.items, self.weeks)
        self.pack = packs(self.items)
        self.cat = categories(self.items)
        self.fc_path = fc_dir / "system_forecasts.parquet"
        fc = pd.read_parquet(self.fc_path)
        self.F = forecast_tensor(fc, self.items, self.weeks)
        self.LO = forecast_tensor(fc, self.items, self.weeks, 2, "lo_80")
        self.HI = forecast_tensor(fc, self.items, self.weeks, 2, "hi_80")
        a = self.weeks.get_loc(pd.Timestamp(WARMUP))
        self.block_first = set(range(a, len(self.weeks), BLOCK))


def _rule_levels(kind: str, x: float, Y, start, T, W, Ssys=None, taus=None):
    if kind == "fixed":
        f = policy_levels(fixed_rule(x), Y, start, W)
    elif kind == "spreadsheet":
        f = policy_levels(spreadsheet(x), Y, start, W)
    elif kind == "oracle":
        f = oracle(Y, start, W)
    else:
        M = Ssys[taus.index(x)]
        f = lambda t: M[:, t + 1]
    return lambda t: np.nan_to_num(f(t), nan=0.0)      # no forecast for an item at a decision: no order (counted)


def year_frame(ctx: Ctx, year: str):
    a, b = YEARS[year]
    s, e = ctx.weeks.get_loc(pd.Timestamp(a)), ctx.weeks.get_loc(pd.Timestamp(b))
    T = e - s + 1
    E = eligible(ctx.Y, s)
    P = price_from_dollars(ctx.Y, ctx.D, s, T + 1)
    no_price = E & ~np.isfinite(P[:, :T]).all(axis=1)
    no_pack = E & ~np.isfinite(ctx.pack)
    keep = E & ~no_price & ~no_pack
    return {"year": year, "start": s, "end": e, "T": T, "eligible": int(E.sum()), "keep": keep,
            "dropped_no_price": int(no_price.sum()), "dropped_no_pack": int(no_pack.sum()), "P": P[keep], "C": P[keep] / MARKUP}


def run_settings(ctx: Ctx, yf: dict, W: int, lead: int, grids: dict, keep_paths: set, hold_rates=(HOLD_RATE,)):
    """Every (method, setting) of `grids` on one year; per-item-week cost matrices kept for `keep_paths`."""
    k, s, T = yf["keep"], yf["start"], yf["T"]
    Y = ctx.Y[k]
    dem = Y[:, s: s + T]
    taus = list(grids.get("system", []))
    Ssys, sysinfo = (system_levels(ctx.F[k], Y, s, T, W, taus) if taus else (None, {}))
    rows, kept = [], {}
    for kind, values in grids.items():
        for x in values:
            sim = simulate_weeks(dem, _rule_levels(kind, x, Y, s, T, W, Ssys, taus), ctx.pack[k], lead)
            if conservation(sim) > 1e-6:
                raise SystemExit(f"conservation broken: {kind} {x}")
            for hr in hold_rates:
                c = costs(sim, dem, yf["C"][:, :T], yf["P"][:, :T], hr)
                rows.append({"method": kind, "setting": x, "hold_rate": hr, "lead_time": lead,
                             **{kk: v for kk, v in c.items() if kk != "per_item_week_total"}})
                if (kind, x) in keep_paths and hr == HOLD_RATE:
                    kept[(kind, x)] = {"cost": c["per_item_week_total"], "sim": sim}
    return pd.DataFrame(rows), kept, sysinfo


def confirm(kept: dict, pairs: list, lags: int, n_boot: int = 2000, seed: int = 20261117) -> pd.DataFrame:
    """Section 5: per-item-week total cost, system minus other, paired by item; pooled DM-HLN over weeks on the mean over
    items (lags = W - 1, harness overlap rule) and a moving-block bootstrap (block = lags + 1, RQ3b); Holm over the two."""
    from . import significance as SG
    rows = []
    for i, (a, b) in enumerate(pairs):
        fr = []
        for m in (a, b):
            cc = kept[m]["cost"]
            ii, tt = np.meshgrid(np.arange(cc.shape[0]), np.arange(cc.shape[1]), indexing="ij")
            fr.append(pd.DataFrame({"method": f"{m[0]}={m[1]}", "origin": tt.ravel(), "series": ii.ravel(), "cost": cc.ravel()}))
        r = SG.compare(pd.concat(fr, ignore_index=True), f"{a[0]}={a[1]}", f"{b[0]}={b[1]}", "cost", lags=lags,
                       block=lags + 1, n_boot=n_boot, seed=seed + i)
        ta, tb = float(kept[a]["cost"].sum()), float(kept[b]["cost"].sum())
        rows.append({**r, "total_a": ta, "total_b": tb, "total_diff": ta - tb, "diff_pct_of_b": (ta - tb) / tb * 100,
                     "ci_total_lo": r["ci_lo"] * r["n"], "ci_total_hi": r["ci_hi"] * r["n"]})
    out = pd.DataFrame(rows)
    rej, adj = SG.holm(out["dm_p"].to_numpy(float), 0.05)
    out["dm_p_holm"], out["holm_reject"] = adj, rej
    out["verdict"] = [SG.verdict(r.ci_lo, r.ci_hi, bool(x), r.a, r.b) for r, x in zip(out.itertuples(), rej)]
    return out


def accuracy(ctx: Ctx, yf: dict) -> pd.DataFrame:
    """Section 5: WAPE, MASE, bias of the system and the spreadsheet forecast at 1 and 2 weeks ahead, targets = the
    year's weeks; MASE scale per item = mean |lag-1 difference| of the weeks before the year (zero scale: left out)."""
    k, s, T = yf["keep"], yf["start"], yf["T"]
    Y = ctx.Y[k]
    scale = np.abs(np.diff(Y[:, :s], axis=1)).mean(axis=1)
    rows = []
    for h in (1, 2):
        tg = np.arange(s, s + T)
        y = Y[:, tg]
        fs = ctx.F[k][:, tg - h, h - 1]
        sp = np.stack([spreadsheet_weekly(Y[:, : a + 1], h)[0][:, h - 1] for a in tg - h], axis=1)
        lo, hi = ctx.LO[k][:, tg - h, h - 1], ctx.HI[k][:, tg - h, h - 1]
        _, slo, shi = zip(*[spreadsheet_weekly(Y[:, : a + 1], h) for a in tg - h])
        slo = np.stack([x[:, h - 1] for x in slo], axis=1)
        shi = np.stack([x[:, h - 1] for x in shi], axis=1)
        for name, f, l, u in (("system", fs, lo, hi), ("spreadsheet", sp, slo, shi)):
            m = np.isfinite(f)
            ok = m & (scale[:, None] > 0)
            r = np.isfinite(l) & np.isfinite(u) & m
            rows.append({"method": name, "horizon": h, "points": int(m.sum()), "points_missing": int((~m).sum()),
                         "wape": float(np.abs(f - y)[m].sum() / y[m].sum()),
                         "mase": float((np.abs(f - y) / np.where(scale > 0, scale, np.nan)[:, None])[ok].mean()),
                         "bias_rel": float((f - y)[m].sum() / y[m].sum()),
                         "coverage_80": float(((y >= l) & (y <= u))[r].mean()) if r.any() else math.nan,
                         "coverage_points": int(r.sum()), "share_above_80": float((y > u)[r].mean()) if r.any() else math.nan,
                         "share_below_80": float((y < l)[r].mean()) if r.any() else math.nan,
                         "items_zero_scale": int((scale <= 0).sum())})
    return pd.DataFrame(rows)


def cycle_log(ctx: Ctx, yf: dict, sim: dict) -> pd.DataFrame:
    """Section 5 / D2.3, one row per weekly cycle (the system at its chosen setting)."""
    from ..monitoring import drift_signal
    k, s, T = yf["keep"], yf["start"], yf["T"]
    Y, R, F, LO, HI, cat = ctx.Y[k], ctx.R[k], ctx.F[k], ctx.LO[k], ctx.HI[k], ctx.cat[k]
    cats = sorted(set(cat))
    rows = []
    for t in range(T):
        a = s + t
        lvl = 0
        for cg in cats:
            m = cat == cg
            tg = np.arange(max(a - 12, 1), a + 1)
            fr = pd.DataFrame({"period": [str(ctx.weeks[w].date()) for w in tg],
                               "forecast": np.nansum(F[m][:, tg - 1, 0], axis=0), "actual": Y[m][:, tg].sum(axis=0)})
            lvl += drift_signal(fr)["status"] == "review rising error"
        tg = np.arange(a - 12, a + 1)
        y, l, u = Y[:, tg], LO[:, tg - 1, 0], HI[:, tg - 1, 0]
        r = np.isfinite(l) & np.isfinite(u)
        cov = float(((y >= l) & (y <= u))[r].mean()) if r.any() else math.nan
        q = sim["ordered"][:, t]
        rows.append({"cycle_week": str(ctx.weeks[a].date()), "weeks_read": a + 1, "last_week_read": str(ctx.weeks[a].date()),
                     "check_missing_week": bool(R[:, a].sum() == 0), "eligible_rows_this_week": int(R[:, a].sum()),
                     "check_level_shift_categories_flagged": int(lvl), "categories_checked": len(cats),
                     "coverage_80_last_13_weeks": cov, "check_coverage_outside_band": bool(not (0.65 <= cov <= 0.92)) if np.isfinite(cov) else True,
                     "alerts": int(R[:, a].sum() == 0) + int(lvl > 0) + int(not (np.isfinite(cov) and 0.65 <= cov <= 0.92)),
                     "items_reforecast": int(np.isfinite(F[:, a, :2]).all(axis=1).sum()), "items": int(len(Y)),
                     "models_reestimated_this_week": bool(a in ctx.block_first),
                     "proposals": int((q > 0).sum()), "proposal_bottles": float(q.sum()),
                     "proposal_value_usd": float((q * yf["C"][:, t + 1]).sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ stages
def _grids(cfg: dict) -> dict:
    return {"fixed": cfg["grids"]["fixed_k"], "spreadsheet": cfg["grids"]["spreadsheet_z"], "system": cfg["grids"]["system_tau"]}


def _write(out: Path, name: str, obj) -> str:
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(out / name, index=False, float_format="%.10g", lineterminator="\n")
    else:
        (out / name).write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    return name


def run_stage(stage: str, cfg_path: Path = CONFIG) -> Path:
    from .datasets import data_dir
    from .harness import verify
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg = json.loads(Path(cfg_path).read_text())
    fc_dir = data_dir() / "runs" / cfg["forecasts_run"]
    bad = verify(fc_dir)
    if bad:
        raise SystemExit(f"forecast cache does not verify: {bad}")
    inputs = [WEEKLY, WAREHOUSE, ITEMS, COSTS, fc_dir / "system_forecasts.parquet", Path(cfg_path)]
    chosen = None
    if stage != "tuning":
        chosen = json.loads(CHOSEN.read_text())
        inputs.append(CHOSEN)
    resolved = {"stage": stage, "config": cfg, "chosen": chosen}
    out = run_dir(f"iowa_ops_{stage}", resolved)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(fc_dir)
    W, lead = int(cfg["lead_time"]) + 1, int(cfg["lead_time"])
    grids, names, extra = _grids(cfg), [], {}
    if stage == "tuning":
        yf = year_frame(ctx, "tuning")
        curve, _, sysinfo = run_settings(ctx, yf, W, lead, grids, set())
        ch = {kind: choose([(r.setting, r.fill_rate) for r in curve[curve.method == kind].itertuples()], cfg["target_fill"]) for kind in grids}
        if any(v is None for v in ch.values()):
            raise SystemExit(f"a method reaches no fill rate >= {cfg['target_fill']}: {ch}")
        _, kept, _ = run_settings(ctx, yf, W, lead, {"system": [ch["system"]]}, {("system", ch["system"])})
        names += [_write(out, "curve.csv", curve), _write(out, "chosen.json", {"chosen": ch, "rule": "smallest setting with tuning-year fill rate >= 0.95",
                  "fill_rates": {k: float(curve[(curve.method == k) & (curve.setting == v)].fill_rate.iloc[0]) for k, v in ch.items()}}),
                  _write(out, "cycle_log.csv", cycle_log(ctx, yf, kept[("system", ch["system"])]["sim"]))]
        extra["system_levels"] = sysinfo
    elif stage in ("year1", "year2"):
        ch = chosen["chosen"]
        yf = year_frame(ctx, stage)
        keep = {(k, v) for k, v in ch.items()} | {("oracle", 0)}
        curve, kept, sysinfo = run_settings(ctx, yf, W, lead, {**grids, "oracle": [0]}, keep)
        pairs = [(("system", ch["system"]), ("spreadsheet", ch["spreadsheet"])), (("system", ch["system"]), ("fixed", ch["fixed"]))]
        conf = confirm(kept, pairs, lags=W - 1, n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]))
        conf.insert(0, "role", "confirmatory" if stage == "year1" else "descriptive (year 2, seen in a descriptive report on 16 November 2026)")
        at = curve.merge(pd.DataFrame([{"method": k, "setting": v} for k, v in keep]), on=["method", "setting"])
        names += [_write(out, "curve.csv", curve), _write(out, "chosen_results.csv", at), _write(out, "comparisons.csv", conf),
                  _write(out, "accuracy.csv", accuracy(ctx, yf)),
                  _write(out, "cycle_log.csv", cycle_log(ctx, yf, kept[("system", ch["system"])]["sim"]))]
        rows = []
        for (kk, v), d in sorted(kept.items()):
            cc = d["cost"]
            rows.append(pd.DataFrame({"method": kk, "setting": v, "item": np.repeat([ctx.items[i] for i in np.flatnonzero(yf["keep"])], cc.shape[1]),
                                      "week": np.tile([str(ctx.weeks[yf["start"] + t].date()) for t in range(cc.shape[1])], cc.shape[0]),
                                      "total_cost": cc.ravel()}))
        pd.concat(rows, ignore_index=True).to_parquet(out / "item_week_costs.parquet", index=False, compression="zstd")
        names.append("item_week_costs.parquet")
        if stage == "year2":          # D2.1 exploratory: recorded cost and price where they exist
            c, p = recorded_cost_price(ctx.items, ctx.weeks, yf["start"], yf["T"])
            c, p = c[yf["keep"]], p[yf["keep"]]
            ok = np.isfinite(c).all(axis=1) & np.isfinite(p).all(axis=1)
            side = []
            for (kk, v), d in sorted(kept.items()):
                dem = ctx.Y[yf["keep"]][:, yf["start"]: yf["start"] + yf["T"]]
                sm = {x: d["sim"][x][ok] for x in ("on_hand", "filled", "lost")}
                for label, cc, pp in (("dollars_per_bottle / 1.5 (D2)", yf["C"][ok, :yf["T"]], yf["P"][ok, :yf["T"]]), ("recorded", c[ok], p[ok])):
                    r = costs(sm, dem[ok], cc, pp)
                    side.append({"method": kk, "setting": v, "cost_source": label, "items": int(ok.sum()),
                                 **{x: y for x, y in r.items() if x != "per_item_week_total"}})
            names.append(_write(out, "recorded_cost_side_run.csv", pd.DataFrame(side)))
            extra["recorded_side_run_items_without_full_record"] = int((~ok).sum())
        extra["system_levels"] = sysinfo
    elif stage == "sensitivity":
        ch = chosen["chosen"]
        rows = []
        for yr in ("year1", "year2"):
            yf = year_frame(ctx, yr)
            g = {k: [v] for k, v in ch.items()} | {"oracle": [0]}
            a, _, _ = run_settings(ctx, yf, W, lead, g, set(), hold_rates=tuple(cfg["sensitivity"]["hold_rates"]) + (HOLD_RATE,))
            L2 = int(cfg["sensitivity"]["lead_time"])
            b, _, _ = run_settings(ctx, yf, L2 + 1, L2, g, set())
            rows.append(pd.concat([a, b], ignore_index=True).assign(year=yr))
        names.append(_write(out, "sensitivity.csv", pd.concat(rows, ignore_index=True)))
    else:
        raise SystemExit(f"unknown stage {stage}")
    if stage != "sensitivity":
        names.append(_write(out, "year_info.json", {k: v for k, v in yf.items() if k not in ("keep", "P", "C")} |
                            {"items_simulated": int(yf["keep"].sum()), "start_week": str(ctx.weeks[yf["start"]].date()),
                             "end_week": str(ctx.weeks[yf["end"]].date()),
                             "dollar_share_of_year": float(ctx.D[yf["keep"]][:, yf["start"]: yf["end"] + 1].sum() / ctx.D[:, yf["start"]: yf["end"] + 1].sum())}))
    write_manifest(out, f"iowa_ops_{stage}", resolved, inputs, names, started, t0, extra)
    return out


# ------------------------------------------------------------------------------------------------ addition D3: live ordering test
LIVE_CHOSEN = Path(__file__).resolve().parent / "configs" / "iowa_ops_live_chosen.json"
D3_GRIDS = {"fixed": [round(2.0 + 0.25 * i, 2) for i in range(25)],            # 2.0 .. 8.0
            "spreadsheet": [round(0.25 * i, 2) for i in range(21)],             # 0.0 .. 5.0
            "system": TAU_GRID + [0.995, 0.999]}
LIVE_LAST_PUBLISHED_BY = pd.Timestamp("2026-12-15")       # D3: weeks the state has published by 15 December 2026


def live_select(cfg_path: Path = CONFIG) -> Path:
    """D3 selection step: year 2, base costs, lead time 1, extended grids; a NEW run folder."""
    from .datasets import data_dir
    from .harness import verify
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg = json.loads(Path(cfg_path).read_text())
    fc_dir = data_dir() / "runs" / cfg["forecasts_run"]
    if verify(fc_dir):
        raise SystemExit("forecast cache does not verify")
    resolved = {"stage": "live_select", "protocol": "PROTOCOL_IOWA_OPS.md addition D3", "year": "year2", "lead_time": 1,
                "hold_rate": HOLD_RATE, "grids": D3_GRIDS, "rule": "lowest total cost in year 2 per method", "config": cfg}
    out = run_dir("iowa_ops_live_select", resolved)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(fc_dir)
    yf = year_frame(ctx, "year2")
    curve, _, info = run_settings(ctx, yf, 2, 1, D3_GRIDS, set())
    sel = lowest_cost(curve, D3_GRIDS)
    names = [_write(out, "curve.csv", curve), _write(out, "live_chosen.json", {"chosen": sel, "rule": resolved["rule"]})]
    write_manifest(out, "iowa_ops_live_select", resolved, [WEEKLY, WAREHOUSE, ITEMS, COSTS, fc_dir / "system_forecasts.parquet", Path(cfg_path)],
                   names, started, t0, {"system_levels": info})
    return out


def live_compare(Y, D, F, pack, start: int, T: int, settings: dict, n_boot: int = 2000, seed: int = 20261215) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The live test's core on arrays (tested): the three methods at their fixed settings plus perfect foresight over
    weeks start .. start+T-1, D2 costs, lead time 1; paired comparison system vs each other method, Holm over the two."""
    P = price_from_dollars(Y, D, start, T + 1)
    C = P / MARKUP
    S, _ = system_levels(F, Y, start, T, 2, [settings["system"]])
    dem = Y[:, start: start + T]
    rows, kept = [], {}
    for kind in ("system", "spreadsheet", "fixed", "oracle"):
        x = settings.get(kind, 0)
        sim = simulate_weeks(dem, _rule_levels(kind, x, Y, start, T, 2, S, [settings["system"]]), pack, 1)
        c = costs(sim, dem, C[:, :T], P[:, :T])
        rows.append({"method": kind, "setting": x, **{k: v for k, v in c.items() if k != "per_item_week_total"}})
        kept[(kind, x)] = {"cost": c["per_item_week_total"], "sim": sim}
    pairs = [(("system", settings["system"]), ("spreadsheet", settings["spreadsheet"])),
             (("system", settings["system"]), ("fixed", settings["fixed"]))]
    return pd.DataFrame(rows), confirm(kept, pairs, lags=1, n_boot=n_boot, seed=seed)


def live_compare_driver(Y, D, F, Fd, pack, start: int, T: int, settings: dict, driver_setting: float, n_boot: int = 2000,
                        seed: int = 20261216) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Addition D9: the driver forecast (outside factors that passed) as a fourth method of the D3 live test, at its
    setting fixed on year 2 (configs/iowa_factors_live_chosen.json). The three existing methods are computed exactly as
    in live_compare; the driver is compared with each of them (paired by item, Holm over the three)."""
    P = price_from_dollars(Y, D, start, T + 1)
    C = P / MARKUP
    S, _ = system_levels(F, Y, start, T, 2, [settings["system"]])
    Sd, _ = system_levels(Fd, Y, start, T, 2, [driver_setting])
    dem = Y[:, start: start + T]
    rows, kept = [], {}
    for kind, x, lv in (("driver", driver_setting, _rule_levels("system", driver_setting, Y, start, T, 2, Sd, [driver_setting])),
                        ("system", settings["system"], _rule_levels("system", settings["system"], Y, start, T, 2, S, [settings["system"]])),
                        ("spreadsheet", settings["spreadsheet"], _rule_levels("spreadsheet", settings["spreadsheet"], Y, start, T, 2)),
                        ("fixed", settings["fixed"], _rule_levels("fixed", settings["fixed"], Y, start, T, 2))):
        sim = simulate_weeks(dem, lv, pack, 1)
        c = costs(sim, dem, C[:, :T], P[:, :T])
        rows.append({"method": kind, "setting": x, **{k: v for k, v in c.items() if k != "per_item_week_total"}})
        kept[(kind, x)] = {"cost": c["per_item_week_total"], "sim": sim}
    d = ("driver", driver_setting)
    pairs = [(d, ("system", settings["system"])), (d, ("spreadsheet", settings["spreadsheet"])), (d, ("fixed", settings["fixed"]))]
    return pd.DataFrame(rows), confirm(kept, pairs, lags=1, n_boot=n_boot, seed=seed)


def last_live_week() -> pd.Timestamp:
    """The last week start whose row is published (week start + 7 days) by 15 December 2026: Monday 2026-12-07."""
    d = LIVE_LAST_PUBLISHED_BY - pd.Timedelta(days=PUBLISH_DAYS)
    return d - pd.Timedelta(days=d.weekday())


def newer_weeks(weekly: Path) -> list[str]:
    """Weeks after DATA_END in a weekly store x item table (empty: the live test cannot run)."""
    w = pd.to_datetime(pd.read_parquet(weekly, columns=["week"]).week.unique())
    return sorted(str(x.date()) for x in w if x > DATA_END)


def live_test(weekly: Path, workers: int = 6, factors: Path | None = None) -> Path:
    """D3 live ordering test. Refuses unless `weekly` (a store x item weekly table rebuilt by tools/iowa_ingest.py from a
    newer state file) holds weeks after 2026-10-19. Live weeks = 2026-10-26 .. the last week published by 15 December 2026
    (a week is published the Monday after it ends). Items = the sealed forecast's eligible items (as of 2026-10-19)."""
    from .datasets import data_dir
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    new = newer_weeks(weekly)
    if not new:
        raise SystemExit(f"refused: {weekly} has no week after {DATA_END.date()}; the live test needs newer published weeks")
    end = min(pd.Timestamp(new[-1]), last_live_week())
    if end <= DATA_END:
        raise SystemExit("refused: no newer week was published by 15 December 2026")
    settings = {k: float(v) for k, v in json.loads(LIVE_CHOSEN.read_text())["chosen"].items()}
    cfg = json.loads(CONFIG.read_text())
    resolved = {"stage": "live_test", "protocol": "PROTOCOL_IOWA_OPS.md addition D3", "weekly": str(weekly), "end": str(end.date()),
                "settings": settings}
    out = run_dir("iowa_ops_live_test", resolved)
    out.mkdir(parents=True, exist_ok=True)
    wh = out / "warehouse_live.parquet"
    build_warehouse(weekly, wh, end)
    items, weeks, Y, D = demand_matrix(wh, end)
    start = weeks.get_loc(pd.Timestamp(LIVE[0]))
    T = len(weeks) - start
    E = eligible(Y, start)
    pack = packs(items)
    E &= np.isfinite(pack)
    ids = [items[i] for i in np.flatnonzero(E)]
    # system forecasts: the cached origins up to 2026-10-12 plus one scale evaluation whose tail covers 2026-10-19 .. end - 1
    fc_dir = data_dir() / "runs" / cfg["forecasts_run"]
    fc = pd.read_parquet(fc_dir / "system_forecasts.parquet")
    work = out / "work"
    write_panel(work / "panel" / "sales_weekly.csv", ids, weeks, Y[E], len(weeks) - 1)
    run_scale(work / "panel", work / "scale", scale_params(FC_HORIZON, FC_HOLDOUT, workers))
    need = {str(weeks[o].date()) for o in range(start - 1, len(weeks) - 1)}
    t, _ = _selected_tail(work / "scale", need)
    if set(t.origin) != need:
        raise SystemExit(f"live forecasts miss origins {sorted(need - set(t.origin))}")
    fc = pd.concat([fc[~fc.origin.isin(need)], t], ignore_index=True)
    F = forecast_tensor(fc, [items[i] for i in np.flatnonzero(E)], weeks)
    res, comp = live_compare(Y[E], D[E], F, pack[E], start, T, settings, int(cfg["n_boot"]))
    import shutil
    shutil.rmtree(work)
    extra_names = []
    from . import iowa_factors as IF
    if IF.DRIVER_LIVE.exists():          # D9: the driver forecast as a fourth method (the three above are unchanged)
        if factors is None:
            raise SystemExit("refused: D9 driver forecast needs --factors, a factor table rebuilt from factor rows published by "
                             "each live origin (iowa_factors.write_variant with the selected groups)")
        dch = json.loads(IF.DRIVER_LIVE.read_text())["chosen"]["driver"]
        known = sorted(c for c in pd.read_parquet(factors).columns if c.startswith("w1"))
        exog = {"path": str(factors), "sha256": _sha(Path(factors)), "known": known}
        write_panel(work / "panel" / "sales_weekly.csv", ids, weeks, Y[E], len(weeks) - 1)
        run_scale(work / "panel", work / "scale", {**scale_params(FC_HORIZON, FC_HOLDOUT, workers), "scale_lgbm_exog": exog})
        td, _ = _selected_tail(work / "scale", need)
        if set(td.origin) != need:
            raise SystemExit(f"live driver forecasts miss origins {sorted(need - set(td.origin))}")
        dfc = pd.read_parquet(data_dir() / "runs" / json.loads(IF.DRIVER_LIVE.read_text())["run"] / "driver_forecasts.parquet")
        dfc = pd.concat([dfc[~dfc.origin.isin(need)], td], ignore_index=True)
        Fd = forecast_tensor(dfc, [items[i] for i in np.flatnonzero(E)], weeks)
        rd, cd = live_compare_driver(Y[E], D[E], F, Fd, pack[E], start, T, settings, float(dch), int(cfg["n_boot"]))
        shutil.rmtree(work)
        extra_names = [_write(out, "live_results_driver.csv", rd), _write(out, "live_comparisons_driver.csv", cd)]
    names = extra_names + [_write(out, "live_results.csv", res), _write(out, "live_comparisons.csv", comp),
             _write(out, "live_info.json", {"weeks": [str(w.date()) for w in weeks[start:]], "items": len(ids), "settings": settings})]
    write_manifest(out, "iowa_ops_live_test", resolved, [weekly, ITEMS, LIVE_CHOSEN, fc_dir / "system_forecasts.parquet"], names, started, t0)
    return out


# ------------------------------------------------------------------------------------------------ section 6: scoring the sealed forecasts
SEALS = {"seal1": ("iowa_ops_seal-b89b64284d5f", "sealed_forecast.parquet",
                   "2a955950c7deac87b88a7407891c815a783c509e83561c4b018d11714199336f"),
         "seal2": ("iowa_factors2_seal2-802f62254670", "sealed_forecast_driver.parquet",
                   "eeecc9f261677b1c21c19e567231c2db156675e28ad073ec16774d1efd5737e6")}


def seal_actuals(sealed: pd.DataFrame, items: list[str], weeks: pd.DatetimeIndex, Y: np.ndarray, cat_of: dict) -> pd.DataFrame:
    """Outcome of every sealed row: an item's demand (bottles, sum over stores, negative weekly total set to 0 as in
    build_warehouse; an item without a row in a week has demand 0, counted) and a category total = the sum of the sealed
    items of that category_code (deviation D1, the seal's own definition). Rows whose week is not in `weeks` are dropped."""
    ix = pd.Index(items)
    seal_items = sorted(sealed.loc[sealed.level == "item", "series"].unique())
    wk = [str(w.date()) for w in weeks]
    rows = []
    for sid in seal_items:
        i = ix.get_indexer([sid])[0]
        y = Y[i] if i >= 0 else np.zeros(len(weeks))
        rows.append(pd.DataFrame({"level": "item", "series": sid, "week": wk, "actual": y, "item_in_table": i >= 0}))
    act = pd.concat(rows, ignore_index=True)
    it = act.copy()
    it["series"] = "cat_" + it.series.map(cat_of)
    cat = it.groupby(["series", "week"], sort=True).actual.sum().reset_index()
    cat["level"], cat["item_in_table"] = "category", True
    return pd.concat([act, cat[act.columns]], ignore_index=True)


def score_sealed(sealed: pd.DataFrame, actual: pd.DataFrame, by: tuple = ()) -> pd.DataFrame:
    """Section 6 scoring (tested): pooled WAPE = sum |f - y| / sum y and coverage of the 80 % range (share of outcomes
    with lo_80 <= y <= hi_80) over every scored week, per level and method (and `by`)."""
    m = sealed.merge(actual, on=["level", "series", "week"], how="inner", validate="many_to_one")
    rows = []
    for key, g in m.groupby(["level", "method", *by], sort=True):
        f, y, lo, hi = (g[c].to_numpy(float) for c in ("forecast", "actual", "lo_80", "hi_80"))
        ok = np.isfinite(f)
        r = ok & np.isfinite(lo) & np.isfinite(hi)
        rows.append({**dict(zip(["level", "method", *by], key if isinstance(key, tuple) else (key,))),
                     "series": int(g.series.nunique()), "weeks": int(g.week.nunique()), "points": int(ok.sum()),
                     "points_missing": int((~ok).sum()), "actual_sum": float(y[ok].sum()),
                     "wape": float(np.abs(f - y)[ok].sum() / y[ok].sum()), "bias_rel": float((f - y)[ok].sum() / y[ok].sum()),
                     "coverage_80": float(((y >= lo) & (y <= hi))[r].mean()), "share_above_80": float((y > hi)[r].mean()),
                     "share_below_80": float((y < lo)[r].mean()), "coverage_points": int(r.sum())})
    return pd.DataFrame(rows)


def live_score(weekly: Path) -> Path:
    """Section 6 (and the second seal of D11): WAPE and 80 % range coverage of the sealed forecasts on every live week in
    `weekly` up to the last week published by 15 December 2026. The sealed files are read only and checked against
    their recorded sha256; both seal folders must pass `verify`."""
    from .datasets import data_dir
    from .harness import verify
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    runs = data_dir() / "runs"
    paths = {}
    for k, (d, f, sha) in SEALS.items():
        if verify(runs / d):
            raise SystemExit(f"{d} does not verify")
        if _sha(runs / d / f) != sha:
            raise SystemExit(f"{d}/{f} differs from its recorded sha256")
        paths[k] = runs / d / f
    new = newer_weeks(weekly)
    if not new:
        raise SystemExit(f"refused: {weekly} has no week after {DATA_END.date()}")
    end = min(pd.Timestamp(new[-1]), last_live_week())
    resolved = {"stage": "live_score", "protocol": "PROTOCOL_IOWA_OPS.md section 6 (and D11 second seal)", "weekly": str(weekly),
                "end": str(end.date()), "seals": {k: list(v) for k, v in SEALS.items()},
                "scoring": "WAPE and 80 % range coverage, pooled over the scored weeks, per level and method"}
    out = run_dir("iowa_ops_live_score", resolved)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)
    wh = out / "warehouse_live.parquet"
    wh_info = build_warehouse(weekly, wh, end)
    items, weeks, Y, _ = demand_matrix(wh, end)
    wh.unlink()
    wh.with_suffix(".json").unlink()
    s = weeks.get_loc(pd.Timestamp(LIVE[0]))
    lw = weeks[s:]
    sealed = pd.concat([pd.read_parquet(p) for p in paths.values()], ignore_index=True)
    seal_items = sorted(sealed.loc[sealed.level == "item", "series"].unique())
    cat_of = dict(zip(seal_items, categories(seal_items)))
    act = seal_actuals(sealed, items, lw, Y[:, s:], cat_of)
    scored = sealed[sealed.week.isin({str(w.date()) for w in lw})]
    overall = score_sealed(scored, act)
    by_h = score_sealed(scored, act, ("horizon",))
    itm = act[act.level == "item"]
    info = {"weeks_scored": [str(w.date()) for w in lw], "end": str(end.date()), "seal_items": len(seal_items),
            "seal_items_without_any_row_in_the_table": int((~itm.groupby("series").item_in_table.first()).sum()),
            "seal_items_with_zero_demand_in_all_scored_weeks": int((itm.groupby("series").actual.sum() == 0).sum()),
            "seal_categories": int(act[act.level == "category"].series.nunique()),
            "warehouse": {k: v for k, v in wh_info.items() if k != "sha256"},
            "seal2_categories_note": "seal 2's category totals are the history forecast H (no own price for a category)"}
    names = [_write(out, "live_score.csv", overall), _write(out, "live_score_by_horizon.csv", by_h),
             _write(out, "live_score_info.json", info)]
    write_manifest(out, "iowa_ops_live_score", resolved, [weekly, ITEMS, *paths.values()], names, started, t0)
    return out


# ------------------------------------------------------------------------------------------------ addition D7: post hoc, inactive-item rule
POSTHOC = Path(__file__).resolve().parent / "configs" / "iowa_ops_posthoc_inactive.json"
RULE = "system_inactive_rule"          # method name of the system with the D7 rule in the D7 run's tables


def inactive_mask(Y: np.ndarray, weeks_n: int = 26) -> np.ndarray:
    """M[i, o]: item i has no week with demand > 0 in the weeks o - weeks_n + 1 .. o (D6.2 / guards.apply's rule; weeks
    without a row are 0 in Y). Uses nothing after o."""
    sold = (Y > 0).astype(np.int64)
    c = np.concatenate([np.zeros((Y.shape[0], 1), np.int64), np.cumsum(sold, axis=1)], axis=1)
    o = np.arange(Y.shape[1])
    return (c[:, o + 1] - c[:, np.maximum(o + 1 - int(weeks_n), 0)]) == 0


def apply_inactive(F: np.ndarray, M: np.ndarray, value: float = 0.0) -> np.ndarray:
    """A copy of F[i, origin, h] with every finite entry set to `value` where M[i, origin] (missing forecasts stay missing)."""
    G = F.copy()
    G[np.isfinite(G) & M[:, :, None]] = value
    return G


def with_rule(ctx: "Ctx", weeks_n: int | None):
    """D7: a shallow copy of ctx whose system forecasts carry the inactive rule (point 0, range missing); None = off."""
    import copy
    if weeks_n is None:
        return ctx, np.zeros(ctx.Y.shape, bool)
    M = inactive_mask(ctx.Y, weeks_n)
    on = copy.copy(ctx)
    on.F, on.LO, on.HI = apply_inactive(ctx.F, M), apply_inactive(ctx.LO, M, np.nan), apply_inactive(ctx.HI, M, np.nan)
    return on, M


def rule_counts(ctx: "Ctx", M: np.ndarray, yf: dict) -> dict:
    """Forecasts the rule sets to zero in one period: (a) the simulated items, the period's decisions (origins
    start-1 .. end), horizons 1-3; (b) the D6.1 count's frame (every item of the forecast file, origins start .. end,
    horizons 1 and 2)."""
    s, e, k = yf["start"], yf["end"], yf["keep"]
    out = {}
    for name, rows, o0, H in (("simulated_items_decisions_h1_3", k, s - 1, 3), ("d61_frame_all_items_h1_2", np.isfinite(ctx.F).any(axis=(1, 2)), s, 2)):
        F, Mm = ctx.F[rows][:, o0: e + 1, :H], M[rows][:, o0: e + 1, None]
        z = np.isfinite(F) & Mm
        pos = z & (F > 0)
        out[name] = {"forecasts_set_to_zero": int(z.sum()), "of_them_above_zero": int(pos.sum()),
                     "items_with_a_forecast_above_zero_set_to_zero": int(pos.any(axis=(1, 2)).sum()),
                     "forecast_units_removed": float(F[pos].sum()), "items": int(rows.sum()), "origins": int(e + 1 - o0)}
    out["inactive_item_decisions"] = int(M[k][:, s - 1: e + 1].sum())
    return out


def _same_csv(df: pd.DataFrame, path: Path) -> bool:
    """True when df written by _write's CSV format is byte-equal to the recorded file."""
    return df.to_csv(index=False, float_format="%.10g", lineterminator="\n") == path.read_text()


def posthoc_inactive(cfg_path: Path = CONFIG, post_path: Path = POSTHOC) -> Path:
    """Addition D7 (post hoc, exploratory): the recorded system forecasts with the inactive-item rule; one run."""
    from .datasets import data_dir
    from .harness import verify
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg, pc = json.loads(Path(cfg_path).read_text()), json.loads(Path(post_path).read_text())
    if pc["forecasts_run"] != cfg["forecasts_run"]:
        raise SystemExit("D7 must read the recorded forecasts of the case")
    runs = data_dir() / "runs"
    fc_dir, rec = runs / pc["forecasts_run"], {k: runs / v for k, v in pc["recorded_runs"].items()}
    for d in [fc_dir, *rec.values()]:
        if verify(d):
            raise SystemExit(f"{d} does not verify")
    chosen_rec = json.loads(CHOSEN.read_text())
    resolved = {"stage": "posthoc_inactive", "config": cfg, "posthoc": pc, "chosen_recorded": chosen_rec["chosen"]}
    out = run_dir("iowa_ops_posthoc_inactive", resolved)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(fc_dir)
    on, M = with_rule(ctx, int(pc["inactive_weeks"]))
    W, lead, grids = int(cfg["lead_time"]) + 1, int(cfg["lead_time"]), _grids(cfg)
    taus, bs = list(grids["system"]), pc["baseline_settings"]
    # 1. the system's setting again on the tuning year, with the rule: section 4 rule and lowest cost
    yt = year_frame(ctx, "tuning")
    ct, _, _ = run_settings(on, yt, W, lead, {"system": taus}, set())
    sel = {"fill": choose([(r.setting, r.fill_rate) for r in ct.itertuples()], cfg["target_fill"]),
           "lowest_cost": lowest_cost(ct, {"system": taus})["system"]["setting"]}
    if sel["fill"] is None:
        raise SystemExit("no tau reaches the fill target with the rule")
    rec_sys = {"fill": chosen_rec["chosen"]["system"], "lowest_cost": float(pd.read_csv(rec["tuning"] / "curve.csv").query("method == 'system'").set_index("setting").total.idxmin())}
    checks, rows, curves, comps, accs, counts, extra = {}, [], [], [], [], {}, {"selection": sel, "recorded_system": rec_sys}
    for yr in ("tuning", "year1", "year2"):
        yf = year_frame(ctx, yr)
        # rule off: the recorded run's grids again; must equal the recorded curve byte for byte
        g_off = grids if yr == "tuning" else {**grids, "oracle": [0]}
        keep_off = {("system", rec_sys[x]) for x in sel} | {(m, bs[x][m]) for x in bs for m in bs[x]}
        off, kept_off, _ = run_settings(ctx, yf, W, lead, g_off, keep_off)
        checks[f"{yr}_rule_off_curve_equals_recorded"] = _same_csv(off, rec[yr] / "curve.csv")
        if yr != "tuning":
            cr = pd.read_csv(rec[yr] / "comparisons.csv")
            c0 = confirm(kept_off, [(("system", rec_sys["fill"]), ("spreadsheet", bs["fill"]["spreadsheet"])),
                                    (("system", rec_sys["fill"]), ("fixed", bs["fill"]["fixed"]))], lags=W - 1, n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]))
            checks[f"{yr}_rule_off_comparisons_equal_recorded"] = bool(np.allclose(c0[["total_diff", "ci_total_lo", "ci_total_hi", "dm_p", "dm_p_holm"]].to_numpy(float),
                                                                                   cr[["total_diff", "ci_total_lo", "ci_total_hi", "dm_p", "dm_p_holm"]].to_numpy(float), rtol=1e-8, atol=1e-6))
            a0 = accuracy(ctx, yf)
            checks[f"{yr}_rule_off_accuracy_equals_recorded"] = _same_csv(a0, rec[yr] / "accuracy.csv")
        # rule on: the system only
        keep_on = {("system", sel["fill"]), ("system", sel["lowest_cost"])}
        cv, kept_on, info_on = run_settings(on, yf, W, lead, {"system": taus}, keep_on)
        curves.append(cv.assign(method=RULE, period=yr))
        kept = {**kept_off, **{(RULE, t): v for (_, t), v in kept_on.items()}}
        for x in ("fill", "lowest_cost"):
            for lab, m, s_ in [("recorded", "system", rec_sys[x]), ("with rule", RULE, sel[x])] + [("recorded", b, bs[x][b]) for b in ("spreadsheet", "fixed")]:
                r = (off[(off.method == m) & (off.setting == s_)] if lab == "recorded" else cv[cv.setting == s_]).iloc[0]
                rows.append({"period": yr, "selection": x, "method": m, "setting": s_, "version": lab,
                             **{c: r[c] for c in ("avg_stock_usd", "holding", "lost_margin", "total", "fill_rate", "weeks_without_stockout", "bottles_lost", "bottles_demanded")}})
            c = confirm(kept, [((RULE, sel[x]), ("spreadsheet", bs[x]["spreadsheet"])), ((RULE, sel[x]), ("fixed", bs[x]["fixed"]))],
                        lags=W - 1, n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]))
            c.insert(0, "role", "post hoc, exploratory; not a test of a pre-specified claim")
            comps.append(c.assign(period=yr, selection=x))
        accs.append(accuracy(on, yf).assign(period=yr, version="with rule (system rows); spreadsheet unchanged"))
        S, _ = system_levels(on.F[yf["keep"]], ctx.Y[yf["keep"]], yf["start"], yf["T"], W, [sel["fill"], sel["lowest_cost"]])
        Mk = M[yf["keep"]][:, yf["start"] - 1: yf["start"] + yf["T"]]
        counts[yr] = {**rule_counts(ctx, M, yf), "inactive_decisions_with_order_level_above_0": {
            str(sel["fill"]): int((Mk & (S[0] > 0)).sum()), str(sel["lowest_cost"]): int((Mk & (S[1] > 0)).sum())},
            "system_levels_with_rule": info_on}
    extra["rule_off_checks"] = checks
    if not all(checks.values()):
        raise SystemExit(f"rule off does not reproduce the recorded runs: {checks}")
    names = [_write(out, "rows.csv", pd.DataFrame(rows)), _write(out, "curve_with_rule.csv", pd.concat(curves, ignore_index=True)),
             _write(out, "comparisons.csv", pd.concat(comps, ignore_index=True)), _write(out, "accuracy_with_rule.csv", pd.concat(accs, ignore_index=True)),
             _write(out, "selection.json", {"with_rule": sel, "recorded": rec_sys, "baselines": bs, "tuning_curve_with_rule": ct.to_dict("records")}),
             _write(out, "rule_counts.json", counts), _write(out, "rule_off_checks.json", checks)]
    write_manifest(out, "iowa_ops_posthoc_inactive", resolved,
                   [WEEKLY, WAREHOUSE, ITEMS, COSTS, fc_dir / "system_forecasts.parquet", Path(cfg_path), Path(post_path), CHOSEN]
                   + [rec[k] / "manifest.json" for k in rec], names, started, t0, extra)
    return out


# ------------------------------------------------------------------------------------------------ results file
def _f(x, d=4):
    return "n/a" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (f"{x:,.{d}f}" if isinstance(x, float) else f"{x:,}")


def _usd(x):
    return f"{x:,.0f}"


LABEL = {"tuning": "tuning year 2023-11-06 to 2024-10-28", "year1": "year 1, 2024-11-04 to 2025-10-27 (confirmatory)",
         "year2": "year 2, 2025-11-03 to 2026-10-19 (seen in a descriptive report on 16 November 2026)"}


def _method_table(at: pd.DataFrame) -> list[str]:
    L = ["| method | setting | avg stock USD | holding USD | lost margin USD | total cost USD | fill rate | weeks without stock-out |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    order = {"system": 0, "spreadsheet": 1, "fixed": 2, "oracle": 3}
    for r in sorted(at.itertuples(), key=lambda r: order[r.method]):
        name = {"oracle": "perfect foresight (reference)"}.get(r.method, r.method)
        L.append(f"| {name} | {'-' if r.method == 'oracle' else r.setting} | {_usd(r.avg_stock_usd)} | {_usd(r.holding)} | "
                 f"{_usd(r.lost_margin)} | {_usd(r.total)} | {r.fill_rate:.4f} | {r.weeks_without_stockout:.4f} |")
    return L


def _cmp_table(c: pd.DataFrame) -> list[str]:
    L = ["| comparison | total A USD | total B USD | A - B USD | % of B | 95 % block-bootstrap interval of A - B, USD | DM-HLN p | Holm p | verdict |",
         "|---|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in c.itertuples():
        L.append(f"| {r.a} vs {r.b} | {_usd(r.total_a)} | {_usd(r.total_b)} | {_usd(r.total_diff)} | {r.diff_pct_of_b:.2f} | "
                 f"{_usd(r.ci_total_lo)} to {_usd(r.ci_total_hi)} | {r.dm_p:.3g} | {r.dm_p_holm:.3g} | {r.verdict} |")
    return L


def report(dirs: dict, dest: Path) -> str:
    """RESULTS_IOWA_OPS.md from the run folders only (every number below is read from a file there)."""
    from .harness import verify
    ld = {k: Path(v) for k, v in dirs.items()}
    mf = {k: json.loads((d / "manifest.json").read_text()) for k, d in ld.items()}
    ver = {k: (verify(d) or ["ok"]) for k, d in ld.items()}
    ch = json.loads((ld["tuning"] / "chosen.json").read_text())
    L = ["# Results: Iowa operations case (PROTOCOL_IOWA_OPS.md sections 2-6, deviations D1, D2)", "",
         "Written by `python -m forecast_worker.experiments.iowa_ops report` from the run folders listed at the end; every number "
         "is read from a file in a folder that `verify` accepts. Costs are stated simulation inputs (D2: price = dollars per bottle "
         "of the item's last 8 sales weeks, cost = price / 1.5), not the warehouse's books.", ""]
    c1 = pd.read_csv(ld["year1"] / "comparisons.csv")
    L += ["## 1. Confirmatory result (year 1, 2024-11-04 to 2025-10-27)", "",
          "Total cost (holding + lost margin) of the system minus the other method at the settings chosen on the tuning year, paired "
          "by item; pooled DM-HLN over weeks on the mean over items (lags 1), moving-block bootstrap (block 2), Holm over the two.", ""]
    L += _cmp_table(c1) + [""]
    L += ["Expected before the run (section 0): system 5 to 15 % below the spreadsheet method and more than 15 % below the fixed rule.", ""]
    L += ["## 2. Settings chosen on the tuning year (2023-11-06 to 2024-10-28)", "",
          "| method | setting | tuning-year fill rate |", "|---|---:|---:|"]
    for k, nm in (("fixed", "fixed rule k"), ("spreadsheet", "spreadsheet z"), ("system", "system τ")):
        L.append(f"| {nm} | {ch['chosen'][k]} | {ch['fill_rates'][k]:.4f} |")
    L.append("")
    for yr in ("year1", "year2"):
        at = pd.read_csv(ld[yr] / "chosen_results.csv")
        info = json.loads((ld[yr] / "year_info.json").read_text())
        L += [f"## {'3' if yr == 'year1' else '4'}. Stock and cost, {LABEL[yr]}", "",
              f"Items simulated {info['items_simulated']:,} of {info['eligible']:,} eligible (dropped: no price {info['dropped_no_price']}, "
              f"no pack {info['dropped_no_pack']}); share of the year's dollars {info['dollar_share_of_year']:.4f}; {info['T']} weeks.", ""]
        L += _method_table(at) + [""]
        if yr == "year2":
            L += ["Year 2 comparisons (descriptive, same test):", ""] + _cmp_table(pd.read_csv(ld[yr] / "comparisons.csv")) + [""]
            sd = pd.read_csv(ld[yr] / "recorded_cost_side_run.csv")
            L += ["Exploratory (D2.1): the same year 2 runs costed with the recorded state cost and price vs D2's dollars per bottle / 1.5 "
                  f"({int(sd['items'].iloc[0]):,} items with a full record).", "",
                  "| method | setting | cost source | avg stock USD | total cost USD | fill rate |", "|---|---:|---|---:|---:|---:|"]
            for r in sd.itertuples():
                L.append(f"| {r.method} | {r.setting} | {r.cost_source} | {_usd(r.avg_stock_usd)} | {_usd(r.total)} | {r.fill_rate:.4f} |")
            L.append("")
    L += ["## 5. Cost against fill rate, every setting", ""]
    for yr in ("tuning", "year1", "year2"):
        cv = pd.read_csv(ld[yr] / "curve.csv")
        L += [f"{LABEL[yr]}:", "", "| method | setting | fill rate | total cost USD | avg stock USD |", "|---|---:|---:|---:|---:|"]
        for r in cv.itertuples():
            L.append(f"| {r.method} | {r.setting} | {r.fill_rate:.4f} | {_usd(r.total)} | {_usd(r.avg_stock_usd)} |")
        L.append("")
    L += ["## 6. Forecast accuracy (targets in the year; WAPE and bias relative to the actual total)", ""]
    for yr in ("year1", "year2"):
        a = pd.read_csv(ld[yr] / "accuracy.csv")
        L += [f"{LABEL[yr]}:", "", "| method | weeks ahead | points | WAPE | MASE | bias | 80 % coverage (n) | above / below the range |",
              "|---|---:|---:|---:|---:|---:|---|---|"]
        for r in a.itertuples():
            L.append(f"| {r.method} | {r.horizon} | {r.points:,} | {r.wape:.4f} | {r.mase:.4f} | {r.bias_rel:+.4f} | "
                     f"{_f(r.coverage_80)} ({r.coverage_points:,}) | {_f(r.share_above_80)} / {_f(r.share_below_80)} |")
        L.append("")
    L += ["## 7. Weekly cycle log (reason 8; D2.3 checks)", "",
          "| year | cycles | missing-week alerts | cycles with a level-shift flag (median categories flagged of those checked) | cycles with coverage outside 0.65-0.92 | cycles with models re-estimated | median items re-forecast | proposals per cycle (mean) | proposal value per cycle USD (mean) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for yr in ("tuning", "year1", "year2"):
        g = pd.read_csv(ld[yr] / "cycle_log.csv")
        L.append(f"| {yr} | {len(g)} | {int(g.check_missing_week.sum())} | {int((g.check_level_shift_categories_flagged > 0).sum())} ({g.check_level_shift_categories_flagged.median():.0f} of {int(g.categories_checked.iloc[0])}) | "
                 f"{int(g.check_coverage_outside_band.sum())} | {int(g.models_reestimated_this_week.sum())} | {int(g.items_reforecast.median()):,} | "
                 f"{g.proposals.mean():,.1f} | {_usd(g.proposal_value_usd.mean())} |")
    L += ["", "Per-cycle rows: `cycle_log.csv` in each year's run folder.", ""]
    if "sensitivity" in ld:
        sv = pd.read_csv(ld["sensitivity"] / "sensitivity.csv")
        L += ["## 8. Sensitivity (exploratory; settings as chosen at lead time 1 and holding rate 0.25)", "",
              "| year | method | setting | lead time | holding rate | total cost USD | avg stock USD | fill rate |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in sv.sort_values(["year", "lead_time", "hold_rate", "method"]).itertuples():
            L.append(f"| {r.year} | {r.method} | {r.setting} | {r.lead_time} | {r.hold_rate} | {_usd(r.total)} | {_usd(r.avg_stock_usd)} | {r.fill_rate:.4f} |")
        L.append("")
    fs = json.loads((ld["forecasts"] / "forecasts_summary.json").read_text())
    L += ["## 9. Time and memory", "",
          f"System forecasts for every simulated week: {fs['items']:,} items (union of the three years' eligible items), {fs['blocks']} "
          f"scale-path evaluations of 8 weeks each, {fs['origins']} weekly origins; scale-path time {fs['seconds_scale_total']:,} s in total, "
          f"{fs['seconds_scale_total'] / fs['blocks']:.1f} s per evaluation (6 workers); largest parent peak {fs['max_parent_peak_rss_mb']:,} MB, "
          f"largest worker peak sum {fs['max_worker_peak_rss_mb_sum']:,} MB (ru_maxrss). Whole forecast run {mf['forecasts']['wall_seconds']:,} s wall.", ""]
    L += ["| run folder | wall s | peak RSS MB (parent) | verify |", "|---|---:|---:|---|"]
    for k, d in ld.items():
        L.append(f"| `{d.name}` | {mf[k]['wall_seconds']:,} | {mf[k]['peak_rss_mb']:,} | {'; '.join(ver[k])} |")
    L += ["", "## 10. Run record", ""]
    for yr in ("tuning", "year1", "year2"):
        si = mf[yr]["run"]["system_levels"]
        L.append(f"- {yr}: system decisions without a forecast {si['forecast_missing_item_decisions']:,} (no order placed for those); "
                 f"error pool per item {si['min_pool_size']} to 52 two-week errors.")
    L += ["- Year 2's 1,956 decisions without a forecast are its last week's (origin 2026-10-19, the last data week: the scale path's "
          "tail needs the next week published). An order placed at the end of the last week arrives after the year, so no cost "
          "or fill number depends on it." if mf["year2"]["run"]["system_levels"]["forecast_missing_item_decisions"] == json.loads((ld["year2"] / "year_info.json").read_text())["items_simulated"] else
          "- Year 2: see the count above.",
          f"- Settings recorded in `forecast_worker/experiments/configs/iowa_ops_chosen.json` before year 1 ran; config "
          f"`configs/iowa_ops.json`. Commits: code and runs at {', '.join(sorted({mf[k]['git']['commit'][:7] for k in mf}))}.",
          "- No bug was found or fixed after the tuning year; no setting was changed after year 1 or year 2 were run.", ""]
    if "live_select" in ld:
        lc = json.loads((ld["live_select"] / "live_chosen.json").read_text())["chosen"]
        note = json.loads(LIVE_CHOSEN.read_text()) if LIVE_CHOSEN.exists() else {}
        L += ["## 11. Live ordering test: settings fixed (addition D3; a selection, not a result)", "",
              "Rule fixed in D3 before any newer Iowa data: per method the setting with the lowest total cost in year 2 (base costs, "
              "lead time 1) on the extended grids (k 2.0-8.0, z 0.0-5.0, τ adds 0.995 and 0.999). Year 2 has been seen; these "
              "numbers only document the choice. The live weeks from 2026-10-26 are the test.", "",
              "| method | setting | year 2 total cost USD | year 2 avg stock USD | year 2 fill rate | at grid edge |", "|---|---:|---:|---:|---:|---|"]
        for k in ("system", "spreadsheet", "fixed"):
            v = lc[k]
            tie = [x for x in note.get("year2_at_chosen", {}).get(k, {}).get("settings_with_the_same_total", []) if x != v["setting"]]
            edge = "yes" if v["at_edge"] else (f"tied with {', '.join(map(str, tie))} (see Edge)" if tie else "no")
            L.append(f"| {k} | {v['setting']} | {_usd(v['total'])} | {_usd(v['avg_stock_usd'])} | {v['fill_rate']:.4f} | {edge} |")
        if note.get("edge_note"):
            L += ["", "Edge: " + note["edge_note"]]
        L += ["", f"Run folder `{ld['live_select'].name}`; recorded in `forecast_worker/experiments/configs/iowa_ops_live_chosen.json`.", ""]
        L += ["## 12. Exploratory, post hoc (addition D3; read from the pre-specified curves, chosen after seeing year 1 and year 2)", "",
              "(a) Average stock in USD at a fill rate of 0.95, linear interpolation between the two neighbouring settings of each curve:", "",
              "| year | system | spreadsheet | fixed rule | system vs spreadsheet | system vs fixed rule |", "|---|---:|---:|---:|---:|---:|"]
        for yr in ("tuning", "year1", "year2"):
            cv = pd.read_csv(ld[yr] / "curve.csv")
            st = {}
            for k in ("system", "spreadsheet", "fixed"):
                g = cv[cv.method == k].sort_values("setting")
                st[k] = float(np.interp(TARGET_FILL, g.fill_rate.to_numpy(), g.avg_stock_usd.to_numpy())) \
                    if g.fill_rate.is_monotonic_increasing and g.fill_rate.min() <= TARGET_FILL <= g.fill_rate.max() else math.nan
            L.append(f"| {yr} | {_usd(st['system'])} | {_usd(st['spreadsheet'])} | {_usd(st['fixed'])} | "
                     f"{(st['system'] / st['spreadsheet'] - 1) * 100:+.1f} % | {(st['system'] / st['fixed'] - 1) * 100:+.1f} % |")
        tc = pd.read_csv(ld["tuning"] / "curve.csv")
        grid = _grids(json.loads(CONFIG.read_text()))
        L += ["", "(b) Each method at the setting with the lowest total cost in the tuning year, applied unchanged:", "",
              "| method | tuning-year lowest-cost setting | at grid edge | tuning total USD | year 1 total USD | year 1 fill rate | year 2 total USD | year 2 fill rate |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
        for k in ("system", "spreadsheet", "fixed"):
            g = tc[tc.method == k]
            r = g.loc[g.total.idxmin()]
            edge = "yes (top)" if r.setting == max(grid[k]) else "yes (bottom)" if r.setting == min(grid[k]) else "no"
            y = {yr: pd.read_csv(ld[yr] / "curve.csv").query("method == @k and setting == @r.setting").iloc[0] for yr in ("year1", "year2")}
            L.append(f"| {k} | {r.setting} | {edge} | {_usd(r.total)} | {_usd(y['year1'].total)} | {y['year1'].fill_rate:.4f} | "
                     f"{_usd(y['year2'].total)} | {y['year2'].fill_rate:.4f} |")
        L.append("")
    L += ["## 13. Limits (section 5)", "",
          "- Costs are stated inputs (D2.1), not the warehouse's books; lead time (1 week) and weekly review are assumptions.",
          "- Store orders stand for demand: demand that was never ordered is not seen, and lost sales are simulated, not observed.",
          "- Year 2 was seen in a descriptive report on 16 November 2026. One company, one dataset.",
          "- The system's order level uses its own past two-week errors (D2.2); the product's issued ranges are reported for coverage only.", ""]
    text = "\n".join(L) + "\n"
    dest.write_text(text)
    return text


PH = "post hoc, exploratory; not a test of a pre-specified claim"


def posthoc_tables(d: Path) -> str:
    """The tables of RESULTS_IOWA_OPS.md 'Post hoc sensitivity D7', read only from the D7 run folder `d`."""
    from .harness import verify
    d = Path(d)
    bad = verify(d)
    if bad:
        raise SystemExit(f"{d} does not verify: {bad}")
    rows, comp = pd.read_csv(d / "rows.csv"), pd.read_csv(d / "comparisons.csv")
    acc, cnt = pd.read_csv(d / "accuracy_with_rule.csv"), json.loads((d / "rule_counts.json").read_text())
    sel = json.loads((d / "selection.json").read_text())
    L = [f"Tuning-year choice of τ, {PH}:", "", "| selection | τ recorded | τ with the rule |", "|---|---:|---:|"]
    L += [f"| {x} | {sel['recorded'][x]} | {sel['with_rule'][x]} |" for x in ("fill", "lowest_cost")] + [""]
    L += [f"Forecasts set to zero by the rule, {PH}:", "",
          "| period | simulated items: forecasts set to 0 (h 1-3, the period's decisions) | of them above 0 | items | bottles removed | inactive item-decisions | of them with an order level above 0 (fill τ / lowest-cost τ) | D6.1 frame (all 2,238 items, h 1-2): forecasts above 0 set to 0 | items | bottles removed |",
          "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|"]
    for yr in ("tuning", "year1", "year2"):
        a, b, c = cnt[yr]["simulated_items_decisions_h1_3"], cnt[yr]["d61_frame_all_items_h1_2"], cnt[yr]["inactive_decisions_with_order_level_above_0"]
        L.append(f"| {yr} | {a['forecasts_set_to_zero']:,} | {a['of_them_above_zero']:,} | {a['items_with_a_forecast_above_zero_set_to_zero']} | {_usd(a['forecast_units_removed'])} | "
                 f"{cnt[yr]['inactive_item_decisions']:,} | {' / '.join(f'{v:,}' for v in c.values())} | {b['of_them_above_zero']:,} | {b['items_with_a_forecast_above_zero_set_to_zero']} | {_usd(b['forecast_units_removed'])} |")
    L.append("")
    for x, title in (("fill", "settings by the section 4 rule (fill rate at least 0.95 in the tuning year)"),
                     ("lowest_cost", "settings with the lowest tuning-year total cost")):
        L += [f"Stock and cost, {title}; {PH}:", "",
              "| period | method | setting | version | avg stock USD | lost bottles | total cost USD | fill rate |", "|---|---|---:|---|---:|---:|---:|---:|"]
        for r in rows[rows.selection == x].itertuples():
            m = "system" if r.method in ("system", RULE) else r.method
            L.append(f"| {r.period} | {m} | {r.setting} | {r.version} | {_usd(r.avg_stock_usd)} | {_usd(r.bottles_lost)} | {_usd(r.total)} | {r.fill_rate:.4f} |")
        L += ["", f"Paired difference, system with the rule minus the baseline, same test as section 5 (DM-HLN lags 1, block bootstrap block 2, Holm over the two per period); {PH}:", "",
              "| period | comparison | total A USD | total B USD | A - B USD | % of B | 95 % block-bootstrap interval of A - B, USD | DM-HLN p | Holm p |",
              "|---|---|---:|---:|---:|---:|---|---:|---:|"]
        for r in comp[comp.selection == x].itertuples():
            L.append(f"| {r.period} | system with rule={r.a.split('=')[1]} vs {r.b} | {_usd(r.total_a)} | {_usd(r.total_b)} | {_usd(r.total_diff)} | {r.diff_pct_of_b:.2f} | "
                     f"{_usd(r.ci_total_lo)} to {_usd(r.ci_total_hi)} | {r.dm_p:.3g} | {r.dm_p_holm:.3g} |")
        L.append("")
    L += [f"Forecast accuracy with the rule (system rows changed, spreadsheet rows as recorded; changed forecasts have no range, so coverage n is smaller); {PH}:", "",
          "| period | method | weeks ahead | points | WAPE | MASE | bias | 80 % coverage (n) | above / below the range |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for r in acc.itertuples():
        L.append(f"| {r.period} | {r.method} | {r.horizon} | {r.points:,} | {r.wape:.4f} | {r.mase:.4f} | {r.bias_rel:+.4f} | {_f(r.coverage_80)} ({r.coverage_points:,}) | "
                 f"{_f(r.share_above_80)} / {_f(r.share_below_80)} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.iowa_ops")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal")
    s.add_argument("--workers", type=int, default=6)
    f = sub.add_parser("forecasts")
    f.add_argument("--workers", type=int, default=6)
    r = sub.add_parser("stage")
    r.add_argument("name", choices=["tuning", "year1", "year2", "sensitivity"])
    r.add_argument("--config", type=Path, default=CONFIG)
    rp = sub.add_parser("report")
    rp.add_argument("--dirs", type=Path, required=True, help="JSON file {stage: run folder}")
    rp.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[2] / "docs/forecast/thesis/RESULTS_IOWA_OPS.md")
    sub.add_parser("live_select")
    ph = sub.add_parser("posthoc_inactive", help="addition D7: post hoc, the recorded system forecasts with the inactive-item rule")
    ph.add_argument("--posthoc", type=Path, default=POSTHOC)
    pt = sub.add_parser("posthoc_tables", help="print the D7 tables from a D7 run folder")
    pt.add_argument("dir", type=Path)
    lt = sub.add_parser("live_test")
    lt.add_argument("--weekly", type=Path, required=True, help="a NEWER weekly store x item table (after 2026-10-19)")
    lt.add_argument("--workers", type=int, default=6)
    lt.add_argument("--factors", type=Path, default=None, help="D9: factor table for the driver forecast at the live origins")
    ls = sub.add_parser("live_score", help="section 6: WAPE and 80 %% coverage of both sealed forecasts on the live weeks")
    ls.add_argument("--weekly", type=Path, required=True, help="a NEWER weekly store x item table (after 2026-10-19)")
    a = ap.parse_args(argv)
    if a.cmd == "live_score":
        print(live_score(a.weekly))
    if a.cmd == "live_select":
        print(live_select())
    if a.cmd == "posthoc_inactive":
        print(posthoc_inactive(CONFIG, a.posthoc))
    if a.cmd == "posthoc_tables":
        print(posthoc_tables(a.dir), end="")
    if a.cmd == "live_test":
        print(live_test(a.weekly, a.workers, a.factors))
    if a.cmd == "report":
        report(json.loads(a.dirs.read_text()), a.dest)
    if a.cmd == "stage":
        print(run_stage(a.name, a.config))
    if a.cmd == "forecasts":
        print(forecasts(a.workers))
    if a.cmd == "seal":
        out = seal(a.workers)
        print(out)
        print((out / "seal_summary.json").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
