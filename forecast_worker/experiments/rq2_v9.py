"""Item 12 experiment kind `calibration_v9`: prequential (strictly out-of-sample, rolling) evaluation of the interval
policy v9 candidates of conformal_v9 against `v8_issued`, scored by coverage, scaled width and scaled interval
(Winkler) score at 50/80/90, overall and under each regime rule in params["regimes"]. The pre-stated selection rule
(docs/forecast/RANGE_CALIBRATION_2026-11-13.md section 8) is applied to results.json["selection_inputs"] of the two
development runs by tools in the doc (it spans both sets, so no single run can apply it).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import calibration as C
from . import conformal_v9 as V9
from . import metrics as M
from . import models as MD
from .rq2 import OUT, _f, _regimes, _scales_at, _write, cells, point_losses, run_family


def kind_calibration_v9(resolved, spec, cal, panel, nodes, origins, out):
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
    lag = int(P.get("issued_lag", 24))
    lag_of = lambda o: pd.Timestamp(o) - cal.periods(lag)
    cols = ["model", "series", "origin", "horizon", "ds", "y", "yhat", "s_m", "target_available_at", "sigma"]
    t1 = time.perf_counter()
    cb, info = V9.calibrate_v9(fc[cols], cutoff_of, lag_of, int(P.get("window", 36)), half_life=float(P.get("half_life", 12)))
    t_cal = time.perf_counter() - t1
    key = ["model", "series", "origin", "horizon"]
    base = fc[key + ["ds", "y", "yhat", "s_m"] + list(M.QCOLS)].copy()
    rows = [base.assign(method="native")]
    for meth, g in cb.groupby("method", sort=True):
        m = base[key + ["ds", "y", "yhat", "s_m"]].merge(g, on=key, how="inner")
        grid = {"q50": m["yhat"], "q25": m["lo_50"], "q75": m["hi_50"], "q10": m["lo_80"], "q90": m["hi_80"], "q05": m["lo_90"], "q95": m["hi_90"]}
        rows.append(m[key + ["ds", "y", "yhat", "s_m", "method"]].assign(**{c: np.asarray(grid[c], dtype=float) for c in M.QCOLS}))
    long = pd.concat(rows, ignore_index=True)
    long, crossed = MD.sort_quantiles(long)
    before = long.groupby("method").size()
    long = long.dropna(subset=list(M.QCOLS))
    warm = int(P.get("warmup_origins", 0))
    eval_origins = set(origins[warm:])
    long["scored"] = long["origin"].isin(eval_origins)
    n_methods = long["method"].nunique()
    cnt = long[long.scored].groupby(key)["method"].nunique()
    full = set(cnt[cnt == n_methods].index)
    eval_keys = long[long.scored & (long.method == "native")].groupby(key).size().index
    long["scored"] &= pd.Series([k in full for k in zip(*(long[c] for c in key))], index=long.index)
    dropped_like_for_like = int(len(eval_keys) - len(full))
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
    cands = [m for m in V9.SELECTABLE if m != "v8_issued"]
    specs = [{"filter": {"model": model, "horizon": h}, "a": a, "b": "v8_issued", "loss": "is_s_80", "h": h}
             for model in sorted(ev.model.unique()) for h in H for a in cands]
    comps = run_family(specs, ev, int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"]))
    sel_model = P.get("selection_model", "ets")
    # 80 % coverage per target month across the recovery window (German rule only)
    recovery = []
    for rule in P.get("regimes", []):
        w = (rule.get("windows") or {}).get("recovery") if rule["type"] == "target_window" else None
        if w:
            r = ev[(ev.model == sel_model) & (ev.ds >= pd.Timestamp(w[0])) & (ev.ds <= pd.Timestamp(w[1]))]
            for (meth, ds), g in r.groupby(["method", "ds"], sort=True):
                recovery.append({"method": meth, "target": str(pd.Timestamp(ds).date()), "n": int(len(g)), "coverage_80": _f(float(g.cov_80.mean()))})
    reg = pd.DataFrame({k: v for k, v in labels.items()}, index=ev.index) if labels else pd.DataFrame(index=ev.index)
    fx = long.assign(dataset=spec.id, level=spec.bottom, origin=lambda x: pd.to_datetime(x.origin).dt.strftime("%Y-%m-%d"),
                     ds=lambda x: pd.to_datetime(x.ds).dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "model", "method", "y", "yhat", *M.QCOLS, "s_m", "scored"]]
    fx = fx.sort_values(["model", "method", "series", "origin", "horizon"], kind="mergesort")
    head = metrics[(metrics.horizon == "all") & (metrics.regime_rule == "all")]
    sel = head[head.model == sel_model].set_index("method")
    ref = float(sel.loc["v8_issued", "is_s_80"]) if "v8_issued" in sel.index else np.nan
    refw = float(sel.loc["v8_issued", "width_s_80"]) if "v8_issued" in sel.index else np.nan
    selection_inputs = [{"method": m, "selectable": m in V9.SELECTABLE, "coverage_50": _f(float(sel.loc[m, "coverage_50"])),
                         "coverage_80": _f(float(sel.loc[m, "coverage_80"])), "coverage_90": _f(float(sel.loc[m, "coverage_90"])),
                         "is_s_80": _f(float(sel.loc[m, "is_s_80"])), "is_s_80_rel_v8_issued": _f(float(sel.loc[m, "is_s_80"]) / ref),
                         "width_s_80": _f(float(sel.loc[m, "width_s_80"])), "width_s_80_rel_v8_issued": _f(float(sel.loc[m, "width_s_80"]) / refw)}
                        for m in sel.index]
    results = {"kind": "calibration_v9", "eval_origins": [str(pd.Timestamp(o).date()) for o in sorted(eval_origins)],
               "warmup_origins": [str(pd.Timestamp(o).date()) for o in origins[:warm]], "v9_counters": info,
               "issued_lag_periods": lag, "rows_before_dropna": {str(k): int(v) for k, v in before.items()},
               "points_dropped_not_like_for_like": dropped_like_for_like,
               "quantile_rows_reordered": crossed, "regime_rules": P.get("regimes", []),
               "selection_model": sel_model, "selection_inputs": selection_inputs, "recovery_by_month": recovery,
               "regime_points": {k: {str(a): int(b) for a, b in v[ev.method == "native"].value_counts().items()} for k, v in reg.items()},
               "headline": [{k: _f(v) for k, v in r.items()} for r in head.to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")],
               "comparisons_note": "exploratory: paired block-bootstrap of is_s_80 vs v8_issued per horizon; no confirmatory claim"}
    population = {"points_scored_per_method": int(len(ev) // max(n_methods, 1)), "methods": n_methods,
                  "points_total_rows": int(len(long)), "eval_origins": len(eval_origins)}
    _write(out, resolved, fx, metrics, comps, results, skipped)
    return OUT, population, {"base_forecast_seconds": round(t_fit, 1), "calibration_seconds": round(t_cal, 1)}
