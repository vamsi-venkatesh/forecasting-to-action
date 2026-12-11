"""P11 Part B: decision reading on Dominick's store data (PROTOCOL.md section 16.4, sources as amended in 16.5).

    python -m forecast_worker.experiments.rq1_dominicks_cost run forecast_worker/experiments/configs/rq1_dominicks_cost.json

STATED SIMULATION INPUTS, NOT DATA: holding cost 1 per unit-week, shortage cost 10 per lost unit (2, 5, 20 as
sensitivity), order cost 0, lead time 1 week, review every week, pack 1, no minimum, lost sales, starting stock by
rq3.py's rule. The demand path is the recorded SALES of each item-store (MOVE), not demand: a sell-out looks like
low demand. A week without a valid row counts as 0 sales in the stock flow and is left out of coverage, of the
error pools and of the alpha updates.

Timing (Dominick's week numbers). The order for week t is placed at the end of week t - 1 (arrives at the start of
t, lead time 1) and uses only what is known at the end of week t - 2: the horizon-2 forecast issued at t - 2 and the
sales of weeks up to t - 2. LightGBM (H, H+P, H+Pchain): the model of the latest window origin O_k <= t - 2 (trained
only on targets <= O_k in the robustness run), features at the issue week t - 2, read from that run's
forecasts_h2_weekly.parquet; issue weeks 325 .. 371, so targets 327 .. 373 (week 326 would need an issue at 324,
before the first window origin, and has no such forecast). ETS (AutoETS season 1, the product wrapper, missing weeks
filled by the last valid week as in Part A) is refitted at every issue week on weeks 156 .. t - 2. Seasonal naive:
the (filled) sales of week t - 52. Every forecast is floored at `forecast_floor` units (log errors need f > 0).

Order level (adaptive calibration of PROTOCOL 15.8, the same for every source): level_i(t) = f_i(t) exp(q), q = the
alpha_i-quantile (inverted cdf) of the source's own past log errors log(y / f) over the item-stores of the same
category (the unit one LightGBM model is fitted on) for all targets m <= t - 2 with a valid row (at least 12); a week
with 0 sales gives log error -inf (it stays in the pool). alpha_i starts at tau and, at the decision for t, is
updated once with the outcome of week t - 2 (now known): alpha_i <- clip(alpha_i + 0.05 (tau - c), 0.5, 0.999),
c = 1 if the sales of t - 2 were at or below its level. Orders: max(level - position, 0), rounded up to whole units.
Errors of targets 327 and 328 enter the pools; levels exist for targets 329 .. 373.

Simulated weeks 328 .. 373 (period 0 = week 328, served from the starting stock alone, identical for every source;
the first order is placed at its end for week 329). Every reading covers weeks 329 .. 373 (45 weeks), all
1,800 item-stores. Starting stock = ceil(mean valid sales of the 28 weeks ending at week 328 x window 1).
Perfect foresight (simulate.Oracle) is the reference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import dominicks_data as DD
from . import rq1_dominicks as R
from . import significance as SG
from . import simulate as S

CAVEAT = ("STATED SIMULATION INPUTS, NOT DATA: costs, lead time and the starting stock are assumptions. The data "
          "record sales, not demand: a sell-out looks like low demand.")
LGBM_SOURCES = ("H", "H+P", "H+Pchain")


# ------------------------------------------------------------------------------------------------ order levels
def adaptive_levels(F: np.ndarray, Y: np.ndarray, groups: np.ndarray, tau: float, gamma: float, bounds, min_errors: int,
                    first_level: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """F, Y: (n items, K consecutive target weeks); F[:, j] is issued two weeks before target j, Y NaN = no valid row.
    Level for column j >= first_level from the errors of columns m <= j - 2 (same group) and alpha updated by the
    outcome of column j - 2. Returns levels (n, K), the alpha used (n, K), and the pool size per item and column."""
    n, K = F.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        E = np.where(np.isfinite(Y), np.log(Y / F), np.nan)
    lv, al, npool = np.full((n, K), np.nan), np.full((n, K), np.nan), np.zeros((n, K), int)
    alpha = np.full(n, float(tau))
    for j in range(first_level, K):
        m = j - 2
        if m >= first_level:
            ok = np.isfinite(Y[:, m]) & np.isfinite(lv[:, m])
            c = (Y[:, m] <= lv[:, m]).astype(float)
            alpha = np.where(ok, np.clip(alpha + gamma * (tau - c), bounds[0], bounds[1]), alpha)
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            pool = E[idx, : m + 1]
            pool = pool[~np.isnan(pool)]
            if len(pool) < min_errors:
                raise SystemExit(f"group {g}, column {j}: {len(pool)} past errors, fewer than {min_errors}")
            q = np.quantile(pool, alpha[idx], method="inverted_cdf")
            lv[idx, j] = F[idx, j] * np.exp(q)
            npool[idx, j] = len(pool)
        al[:, j] = alpha
    return lv, al, npool


# ------------------------------------------------------------------------------------------------ simulation
class LevelPolicy:
    """Order up to the level fixed from information at t - 2; nothing when the arrival is after the last period.
    Records end-of-period on hand and cumulative shortage cost per item."""

    def __init__(self, levels: np.ndarray | None, T: int, oracle=None):
        self.levels, self.T, self.oracle = levels, int(T), oracle
        self.on_hand, self.short = [], []

    def decide(self, state, info):
        self.on_hand.append(state.on_hand.copy())
        self.short.append(state.costs["shortage"].copy())
        t = state.t
        if t + 1 >= self.T:
            return S.Orders(np.zeros(state.on_hand.shape))
        if self.oracle is not None:
            return self.oracle.decide(state, {"t": t})
        return S.Orders(np.maximum(self.levels[:, t + 1] - state.position(), 0.0))


def params(P: dict, ratio: float) -> S.Params:
    return S.Params(holding_cost=float(P["holding_cost"]), shortage_cost=float(P["holding_cost"]) * float(ratio),
                    order_cost=float(P["order_cost"]), lead_time=1, review_period=1, pack_size=1, min_order=0, backlog=False)


def simulate_one(demand: np.ndarray, levels: np.ndarray | None, prm: S.Params, on0: np.ndarray, oracle: bool = False) -> dict:
    """demand (n, T) sim periods; levels (n, T): column p = level for period p (column 0 unused). Per period and item:
    on hand at the end, lost units, holding, shortage and total cost."""
    n, T = demand.shape
    orc = S.Oracle(prm, np.concatenate([demand, np.zeros((n, prm.window + 1))], axis=1)) if oracle else None
    pol = LevelPolicy(levels, T, orc)
    res = S.simulate(demand, pol, lambda t: {"t": t}, prm, on0)
    oh = np.stack(pol.on_hand, axis=1)
    sc = np.diff(np.concatenate([np.zeros((n, 1)), np.stack(pol.short, axis=1)], axis=1), axis=1)
    tot = res.cycle_costs.T
    hold = tot - sc
    cons = float(np.abs(on0 + res.received - res.filled - res.on_hand_end).max())
    if not np.allclose(hold, prm.holding_cost * oh, atol=1e-6):
        raise SystemExit("holding cost per period != h x on hand")
    return {"on_hand": oh, "lost": sc / prm.shortage_cost, "holding": hold, "shortage": sc, "total": tot,
            "conservation_error": cons, "orders": np.stack([q for _, q in res.decisions], axis=1)}


def start_stock(Y: np.ndarray, col_first: int, trail: int, W: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu = np.nanmean(Y[:, col_first - trail + 1: col_first + 1], axis=1)
    return np.ceil(np.nan_to_num(mu) * W)


# ------------------------------------------------------------------------------------------------ forecasts
def _ets_task(args):
    from statsforecast.models import AutoETS
    from .models import _sf
    cat, ids, Yf, starts, u_idx = args

    class _Cal:
        freq = "W-THU"
    rows = []
    for i, sid in enumerate(ids):
        v = Yf[i, : u_idx + 1]
        m = np.isfinite(v)
        rows.append(pd.DataFrame({"unique_id": sid, "ds": starts[: u_idx + 1][m], "y": v[m]}))
    fc = _sf(pd.concat(rows, ignore_index=True), 2, ids, AutoETS(season_length=1), _Cal, 1)
    fc = fc.sort_values(["unique_id", "ds"], kind="mergesort")
    fc["h"] = fc.groupby("unique_id").cumcount() + 1
    return cat, u_idx, fc[fc.h == 2].set_index("unique_id").yhat.reindex(ids).to_numpy(float)


def build_inputs(P: dict) -> dict:
    """Panels (same code and selection as Part A), recorded sales of target weeks, and the weekly h = 2 forecasts
    of every source aligned to them."""
    w0 = DD.first_week_starting_in(*P["train_start"])
    t_first = DD.first_week_starting_in(*P["first_target"])
    hmax, nwin = int(P["horizon"]), int(P["windows"])
    origins_w = [t_first - 1 + hmax * k for k in range(nwin)]
    w_end = origins_w[-1] + hmax
    tw = np.arange(origins_w[0] + 2, w_end + 1)             # targets with an h = 2 issue: 327 .. 373
    ids, cats, Ys, Yfs, inputs, tasks = [], [], [], [], {}, []
    for cat in P["categories"]:
        mv, _, _, inp = DD.load_category(cat)
        inputs.update(inp)
        keep = R.select_series(mv, w0, origins_w[0], int(P["n_series"]), float(P["min_valid_share"]))
        panel = R.build_panel(mv, keep, cat, w0, w_end, int(P["regular_price_weeks"]))
        del mv
        Y = panel["Y"]
        Yf = pd.DataFrame(Y).T.ffill().T.to_numpy()
        starts = pd.DatetimeIndex(DD.week_start(panel["weeks"]))
        ids += panel["ids"]
        cats += [cat] * len(panel["ids"])
        Ys.append(Y)
        Yfs.append(Yf)
        for u in tw - 2:
            tasks.append((cat, panel["ids"], Yf, starts, int(np.flatnonzero(panel["weeks"] == u)[0])))
        weeks = panel["weeks"]
    Y = np.vstack(Ys)
    Yf = np.vstack(Yfs)
    col = {int(w): int(np.flatnonzero(weeks == w)[0]) for w in tw}
    F = {}
    run = Path(P["_robust_run_dir"])
    wk = pd.read_parquet(run / "forecasts_h2_weekly.parquet")
    pos = {s: i for i, s in enumerate(ids)}
    for v in LGBM_SOURCES:
        g = wk[(wk.method == f"lgbm:{v}") & wk.week.isin(tw)]
        if g.duplicated(["series", "week"]).any():
            raise SystemExit(f"{v}: more than one issue per series and week")
        M = np.full((len(ids), len(tw)), np.nan)
        M[g.series.map(pos).to_numpy(), g.week.to_numpy() - tw[0]] = g.yhat.to_numpy()
        F[v] = M
    F["seasonal_naive_52"] = np.stack([Yf[:, col[w] - 52] for w in tw], axis=1)
    import multiprocessing as mp
    ets = np.full((len(ids), len(tw)), np.nan)
    with ProcessPoolExecutor(max_workers=int(P["workers"]), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(_ets_task, tasks, chunksize=2))
    for cat, u_idx, vals in res:
        rows = [pos[s] for s in ids if s.startswith(cat + "_")]
        ets[rows, int(weeks[u_idx]) + 2 - tw[0]] = vals
    F["ets"] = ets
    return {"ids": ids, "cats": np.array(cats), "weeks": weeks, "tw": tw, "col": col, "Y": Y, "F": F, "inputs": inputs,
            "origins": origins_w}


# ------------------------------------------------------------------------------------------------ readings
def weekly_frame(sim: dict, Yt: np.ndarray, lv: np.ndarray | None, weeks: np.ndarray, **tag) -> pd.DataFrame:
    """Per week (periods 1..T-1): means over items, coverage counts."""
    sl = slice(1, None)
    valid = np.isfinite(Yt[:, sl])
    d = np.nan_to_num(Yt[:, sl])
    cov_n = valid.sum(axis=0)
    cov_y = ((Yt[:, sl] <= lv[:, sl]) & valid).sum(axis=0) if lv is not None else np.full(cov_n.shape, -1)
    return pd.DataFrame({**tag, "week": weeks[sl], "demand": d.sum(axis=0), "lost": sim["lost"][:, sl].sum(axis=0),
                         "mean_on_hand": sim["on_hand"][:, sl].mean(axis=0), "mean_holding": sim["holding"][:, sl].mean(axis=0),
                         "mean_shortage": sim["shortage"][:, sl].mean(axis=0), "mean_total": sim["total"][:, sl].mean(axis=0),
                         "covered": cov_y, "coverage_points": cov_n, "items": Yt.shape[0]})


def summarise(wf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ratio, src, lab), g in wf.groupby(["ratio", "source", "target"], sort=True):
        d = float(g.demand.sum())
        cov = float(g.covered.sum() / g.coverage_points.sum()) if (g.covered >= 0).all() else math.nan
        rows.append({"ratio": ratio, "source": src, "target": lab, "tau": float(g.tau.iloc[0]), "weeks": len(g),
                     "items": int(g["items"].iloc[0]), "coverage": cov, "coverage_points": int(g.coverage_points.sum()),
                     "fill_rate": (d - float(g.lost.sum())) / d, "mean_on_hand": float(g.mean_on_hand.mean()),
                     "mean_holding_cost": float(g.mean_holding.mean()), "mean_shortage_cost": float(g.mean_shortage.mean()),
                     "mean_total_cost": float(g.mean_total.mean()),
                     "total_cost": float(g.mean_total.mean() * len(g) * int(g["items"].iloc[0])), "lost_units": float(g.lost.sum()),
                     "demand_units": d})
    return pd.DataFrame(rows)


def compare_cost(wf: pd.DataFrame, a: str, b: str, B: dict) -> dict:
    w = wf.pivot(index="week", columns="source", values="mean_total").sort_index()
    d = (w[a] - w[b]).to_numpy(float)
    ci = SG.block_bootstrap_ci(d, int(B["block"]), int(B["n_boot"]), int(B["seed"]))
    dm = SG.dm_hln(d, lags=int(B["dm_lags"]))
    mb = float(w[b].mean())
    return {"a": a, "b": b, "weeks": len(d), "mean_a": float(w[a].mean()), "mean_b": mb, "mean_diff": float(d.mean()),
            "pct": 100 * float(d.mean()) / mb, "pct_lo": 100 * ci["lo"] / mb, "pct_hi": 100 * ci["hi"] / mb,
            "ci_lo": ci["lo"], "ci_hi": ci["hi"], "dm_stat": dm["stat"], "dm_p": dm["p"], "block": ci["block"]}


PAIRS = [("H+P", "H"), ("H+Pchain", "H"), ("H+P", "ets"), ("H+Pchain", "ets")]


def run(cfg: dict, out: Path | None = None) -> Path:
    from .datasets import data_dir
    from .iowa_ops import _canon, write_manifest
    t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    P = cfg["params"]
    resolved = {"name": cfg["name"], "kind": cfg["kind"], "protocol": cfg["protocol"], "seed": cfg["seed"], "params": P}
    out = Path(out) if out else data_dir() / "runs" / f"{cfg['name']}-{hashlib.sha256(_canon(resolved).encode()).hexdigest()[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    rdir = data_dir() / P["robust_run"]
    wfile = rdir / "forecasts_h2_weekly.parquet"
    if hashlib.sha256(wfile.read_bytes()).hexdigest() != P["weekly_file_sha256"]:
        raise SystemExit("forecasts_h2_weekly.parquet changed")
    D = build_inputs({**P, "_robust_run_dir": str(rdir)})
    tw, Y, F, cats = D["tw"], D["Y"], D["F"], D["cats"]
    Yt = np.stack([Y[:, D["col"][w]] for w in tw], axis=1)           # recorded sales of target weeks 327 .. 373
    floor = float(P["forecast_floor"])
    audit = {}
    for s, M in F.items():
        audit[s] = {"nan": int(np.isnan(M).sum()), "below_floor": int((M < floor).sum()), "cells": int(M.size)}
        F[s] = np.where(np.isfinite(M), np.maximum(M, floor), floor)
    # checks against the robustness run: the weekly h = 2 issue at each window origin = its h = 2 forecast
    fc = pd.read_parquet(rdir / "forecasts.parquet")
    fc2 = fc[(fc.horizon == 2)]
    pos = {s: i for i, s in enumerate(D["ids"])}
    chk = {}
    for s in list(LGBM_SOURCES) + ["ets"]:
        g = fc2[fc2.method == (f"lgbm:{s}" if s != "ets" else "ets")]
        a = g.yhat.to_numpy()
        b = D["F"][s][g.series.map(pos).to_numpy(), g.week.to_numpy() - tw[0]]
        b_raw = b if s != "ets" else b
        chk[s] = {"points": int(len(g)), "max_abs_diff_after_floor": float(np.max(np.abs(np.maximum(a, floor) - b_raw)))}
    first_level = 2                                                  # column of week 329
    sim_weeks = tw[1:]                                               # 328 .. 373; period p = sim_weeks[p]
    Ys = Yt[:, 1:]
    demand = np.nan_to_num(Ys)
    on0 = start_stock(Y, D["col"][int(sim_weeks[0])], int(P["start_stock_trail"]), 1)
    A = P["adaptive"]
    ratios = [float(P["shortage_to_holding"])] + [float(r) for r in P["sensitivity"]]
    frames, alog, cons = [], [], []
    sources = list(P["sources"])
    for ratio in ratios:
        prm = params(P, ratio)
        sim = simulate_one(demand, None, prm, on0, oracle=True)
        cons.append(sim["conservation_error"])
        frames.append(weekly_frame(sim, Ys, None, sim_weeks, ratio=ratio, source="perfect_foresight", target="-", tau=math.nan))
        taus = [(f"{int(ratio)}/{int(ratio) + 1}", ratio / (ratio + 1))]
        if ratio == float(P["shortage_to_holding"]):
            taus = [(f"{t:g}", float(t)) for t in P["targets"]] + taus
        for lab, tau in taus:
            for s in sources:
                lv, al, npool = adaptive_levels(F[s], Yt, cats, tau, float(A["gamma"]), tuple(A["alpha_bounds"]),
                                                int(A["min_errors"]), first_level)
                lvs = lv[:, 1:]                                      # column p = level for period p
                sim = simulate_one(demand, lvs, prm, on0)
                cons.append(sim["conservation_error"])
                frames.append(weekly_frame(sim, Ys, lvs, sim_weeks, ratio=ratio, source=s, target=lab, tau=tau))
                alog.append({"ratio": ratio, "source": s, "target": lab, "mean_alpha_last": float(al[:, -1].mean()),
                             "min_pool": int(npool[:, first_level:].min()), "max_pool": int(npool[:, -1].max())})
    wf = pd.concat(frames, ignore_index=True)
    met = summarise(wf)
    base = float(P["shortage_to_holding"])
    lab0 = f"{int(base)}/{int(base) + 1}"
    comps = []
    for ratio in ratios:
        lab = f"{int(ratio)}/{int(ratio) + 1}"
        g = wf[(wf.ratio == ratio) & (wf.target == lab)]
        for a, b in PAIRS:
            comps.append({"ratio": ratio, "target": lab, **compare_cost(g, a, b, P["bootstrap"])})
    comps = pd.DataFrame(comps)
    matched = matched_stock(met[met.ratio == base], float(P["matched_fill_rate"]))
    a0 = met[(met.ratio == base)]
    pf = {r: float(met[(met.ratio == r) & (met.source == "perfect_foresight")].mean_total_cost.iloc[0]) for r in ratios}
    checks = {"perfect_foresight_lowest": {str(r): bool(pf[r] < met[(met.ratio == r) & (met.source != "perfect_foresight")].mean_total_cost.min())
                                           for r in ratios},
              "costs_non_negative": bool((wf[["mean_holding", "mean_shortage", "mean_total"]].to_numpy() >= -1e-9).all()),
              "stock_non_decreasing_in_tau": {s: bool(np.all(np.diff(g.sort_values("tau").mean_on_hand) >= 0))
                                              for s, g in a0[a0.source != "perfect_foresight"].groupby("source")},
              "fill_non_decreasing_in_tau": {s: bool(np.all(np.diff(g.sort_values("tau").fill_rate) >= 0))
                                             for s, g in a0[a0.source != "perfect_foresight"].groupby("source")},
              "max_conservation_error_units": float(max(cons)), "window_origin_check": chk, "forecast_audit": audit}
    summary = {"caveat": CAVEAT, "items": int(len(D["ids"])), "items_per_category": {c: int((cats == c).sum()) for c in P["categories"]},
               "simulated_weeks": [int(sim_weeks[0]), int(sim_weeks[-1]), len(sim_weeks)],
               "reading_weeks": [int(sim_weeks[1]), int(sim_weeks[-1]), len(sim_weeks) - 1],
               "forecast_target_weeks": [int(tw[0]), int(tw[-1]), len(tw)],
               "target_weeks_without_forecast": [int(tw[0]) - 1], "starting_stock_total": float(on0.sum()),
               "starting_stock_mean": float(on0.mean()),
               "missing_sales_item_weeks_in_reading": int((~np.isfinite(Ys[:, 1:])).sum()),
               "zero_sales_item_weeks_in_reading": int((Ys[:, 1:] == 0).sum()),
               "window_origins": D["origins"], "alpha_log": alog, "checks": checks, "label_base": lab0,
               "robust_run": str(rdir), "weekly_file_sha256": P["weekly_file_sha256"]}
    wf.to_csv(out / "weekly.csv", index=False, float_format="%.10g", lineterminator="\n")
    met.to_csv(out / "metrics.csv", index=False, float_format="%.10g", lineterminator="\n")
    comps.to_csv(out / "comparisons.csv", index=False, float_format="%.10g", lineterminator="\n")
    matched.to_csv(out / "matched_fill.csv", index=False, float_format="%.10g", lineterminator="\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    outputs = ["weekly.csv", "metrics.csv", "comparisons.csv", "matched_fill.csv", "summary.json", "resolved_config.json"]
    ins = [Path(p) for p in D["inputs"]] + [wfile, rdir / "forecasts.parquet", rdir / "manifest.json"]
    write_manifest(out, cfg["name"], resolved, ins, outputs, started, t0, {"caveat": CAVEAT})
    return out


def matched_stock(met: pd.DataFrame, fill: float) -> pd.DataFrame:
    """Mean on hand at fill rate `fill`, linear interpolation between neighbouring targets (sorted by tau), first
    crossing; 'not reached' outside a source's range (as rq1_early_cost2.matched_stock)."""
    rows = []
    for src, g in met[met.source != "perfect_foresight"].groupby("source", sort=True):
        g = g.sort_values("tau")
        fr, st = g.fill_rate.to_numpy(float), g.mean_on_hand.to_numpy(float)
        val, seg = math.nan, None
        for i in range(len(fr) - 1):
            a, b = fr[i], fr[i + 1]
            if min(a, b) <= fill <= max(a, b) and a != b:
                val, seg = float(st[i] + (fill - a) / (b - a) * (st[i + 1] - st[i])), f"{g.target.iloc[i]}..{g.target.iloc[i + 1]}"
                break
        rows.append({"source": src, "fill_target": fill, "stock_at_fill": val, "status": "interpolated" if seg else "not reached",
                     "segment": seg, "fill_min": float(fr.min()), "fill_max": float(fr.max())})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.rq1_dominicks_cost")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config", type=Path)
    r.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    print(f"output {run(json.loads(a.config.read_text()), a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
