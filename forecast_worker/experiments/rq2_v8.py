"""P5c experiment kind `calibration_v8`: the rq2 calibration kind's methods (native, split, aci, product) plus the
policy-v8 candidates of conformal_v8 (v7_split_series, scaled_pooled, scaled_series, recency_series), on the same
points, scored by coverage, scaled width and scaled interval (Winkler) score at 50/80/90, overall and under each
regime rule in params["regimes"] (target window and volatility terciles). Outputs as rq2 kinds; the selection rule
of docs/forecast/RANGE_CALIBRATION_2026-11-13.md §2 is applied to results.json["selection_inputs"] by hand in the doc.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import calibration as C
from . import conformal as CF
from . import conformal_v8 as V8
from . import metrics as M
from . import models as MD
from .rq2 import OUT, _f, _regimes, _scales_at, _write, cells, point_losses, run_family


def kind_calibration_v8(resolved, spec, cal, panel, nodes, origins, out):
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    t0 = time.perf_counter()
    parts, skipped = [], []
    for o in origins:
        fc, sk = MD.stat_quantiles_at(nodes, o, H, gap, set(resolved["models"]), cal, int(P.get("n_jobs", 1)))
        sig = C.local_scale(nodes, o, cal, gap).rename("sigma").rename_axis("unique_id").reset_index()
        parts.append(fc.merge(_scales_at(nodes, o, gap, cal), on="unique_id", how="left").merge(sig, on="unique_id", how="left"))
        skipped += sk
    t_fit = time.perf_counter() - t0
    fc = pd.concat(parts, ignore_index=True)
    act = nodes[["unique_id", "ds", "y", "available_at"]].rename(columns={"available_at": "target_available_at"})
    fc = fc.merge(act, on=["unique_id", "ds"], how="left").rename(columns={"unique_id": "series"})
    fc = fc[fc["y"].notna() & np.isfinite(fc["s_m"])].reset_index(drop=True)
    cutoff_of = lambda o: pd.Timestamp(pd.Timestamp(o) + cal.periods(gap + 1), tz="UTC")
    base_cols = ["model", "series", "origin", "horizon", "ds", "y", "yhat", "s_m", "target_available_at"]
    cb, info = CF.calibrate(fc[base_cols], cutoff_of, int(P.get("window", 36)), float(P.get("gamma", 0.05)))
    cb8, info8 = V8.calibrate_v8(fc[base_cols + ["sigma"]], cutoff_of, int(P.get("window", 36)),
                                 half_life=float(P.get("half_life", 12)))
    cb = pd.concat([cb, cb8], ignore_index=True)
    key = ["model", "series", "origin", "horizon"]
    base = fc[key + ["ds", "y", "yhat", "s_m"] + list(M.QCOLS)].copy()
    rows = [base.assign(method="native")]
    for meth, g in cb.groupby("method", sort=True):
        m = base[key + ["ds", "y", "yhat", "s_m"]].merge(g, on=key, how="inner")
        grid = {"q50": m["yhat"], "q25": m["lo_50"], "q75": m["hi_50"], "q10": m["lo_80"], "q90": m["hi_80"], "q05": m["lo_90"], "q95": m["hi_90"]}
        rows.append(m[key + ["ds", "y", "yhat", "s_m", "method"]].assign(**{c: np.asarray(grid[c], dtype=float) for c in M.QCOLS}))
    long = pd.concat(rows, ignore_index=True)
    long, crossed = MD.sort_quantiles(long)
    long = long.dropna(subset=list(M.QCOLS))
    warm = int(P.get("warmup_origins", 0))
    eval_origins = set(origins[warm:])
    long["scored"] = long["origin"].isin(eval_origins)
    n_methods = long["method"].nunique()
    cnt = long[long.scored].groupby(key)["method"].nunique()
    full = set(cnt[cnt == n_methods].index)
    long["scored"] &= pd.Series([k in full for k in zip(*(long[c] for c in key))], index=long.index)
    ev = point_losses(long[long.scored])
    tables = [cells(ev, ["model", "method"]).assign(regime_rule="all", regime="all")]
    labels = {}
    for rule in P.get("regimes", []):
        lab = _regimes(rule, ev, nodes, min(eval_origins), gap, cal)
        labels[rule["type"]] = lab
        tables.append(cells(ev.assign(regime=lab), ["model", "method", "regime"]).assign(regime_rule=rule["type"]))
    metrics = pd.concat(tables, ignore_index=True)
    metrics = metrics[["regime_rule", "regime"] + [c for c in metrics.columns if c not in ("regime_rule", "regime")]]
    metrics = metrics.sort_values(["regime_rule", "regime", "model", "method", "horizon"], kind="mergesort").reset_index(drop=True)
    cands = [m for m in V8.METHODS if m != "v7_split_series"]
    pairs = [(c, "v7_split_series") for c in cands] + [(c, "native") for c in cands] + [("v7_split_series", "native")]
    specs = [{"filter": {"model": model, "horizon": h}, "a": a, "b": b, "loss": "is_s_80", "h": h}
             for model in sorted(ev.model.unique()) for h in H for a, b in pairs]
    comps = run_family(specs, ev, int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"]))
    reg = pd.DataFrame({k: v for k, v in labels.items()}, index=ev.index) if labels else pd.DataFrame(index=ev.index)
    fx = long.assign(dataset=spec.id, level=spec.bottom, origin=lambda x: pd.to_datetime(x.origin).dt.strftime("%Y-%m-%d"),
                     ds=lambda x: pd.to_datetime(x.ds).dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "model", "method", "y", "yhat", *M.QCOLS, "s_m", "scored"]]
    fx = fx.sort_values(["model", "method", "series", "origin", "horizon"], kind="mergesort")
    head = metrics[(metrics.horizon == "all") & (metrics.regime_rule == "all")]
    sel = head[head.model == P.get("selection_model", "ets")].set_index("method")
    ref = float(sel.loc["v7_split_series", "is_s_80"]) if "v7_split_series" in sel.index else np.nan
    selection_inputs = [{"method": m, "coverage_80": _f(float(sel.loc[m, "coverage_80"])), "is_s_80": _f(float(sel.loc[m, "is_s_80"])),
                         "is_s_80_rel_v7": _f(float(sel.loc[m, "is_s_80"]) / ref), "width_s_80": _f(float(sel.loc[m, "width_s_80"]))}
                        for m in sel.index]
    results = {"kind": "calibration_v8", "eval_origins": [str(pd.Timestamp(o).date()) for o in sorted(eval_origins)],
               "warmup_origins": [str(pd.Timestamp(o).date()) for o in origins[:warm]], "calibration_counters": info,
               "v8_counters": info8, "quantile_rows_reordered": crossed, "regime_rules": P.get("regimes", []),
               "selection_model": P.get("selection_model", "ets"), "selection_inputs": selection_inputs,
               "regime_points": {k: {str(a): int(b) for a, b in v[ev.method == "native"].value_counts().items()} for k, v in reg.items()},
               "headline": [{k: _f(v) for k, v in r.items()} for r in head.to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")]}
    population = {"points_scored_per_method": int(len(ev) // max(n_methods, 1)), "methods": n_methods,
                  "points_total_rows": int(len(long)), "eval_origins": len(eval_origins)}
    _write(out, resolved, fx, metrics, comps, results, skipped)
    return OUT, population, {"base_forecast_seconds": round(t_fit, 1)}
