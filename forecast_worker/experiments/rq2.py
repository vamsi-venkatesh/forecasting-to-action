"""RQ2 experiment kinds (package P1): calibration, hierarchy, inner_validation, foundation.

Each kind is called by harness.run after the P0 checks (reserved block removed, origins placed, data lag checked)
and writes, into the hashed run directory: resolved_config.json, forecasts.parquet (long, quantile grid q05..q95),
metrics.csv, comparisons.csv (paired tests, BH-controlled), results.json (machine-readable summary), skipped.json.
Every number in docs/forecast/thesis/RESULTS_RQ2_DEV.md comes from one of these files.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import warnings

import numpy as np
import pandas as pd

from ..baseline import training_at
from . import conformal as CF
from . import metrics as M
from . import models as MD
from . import significance as SG

OUT = ["resolved_config.json", "forecasts.parquet", "metrics.csv", "comparisons.csv", "results.json", "skipped.json"]
LV = tuple(M.INTERVALS)


def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else (round(float(x), 6) if isinstance(x, (float, np.floating)) else x)


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _write(out, resolved, forecasts: pd.DataFrame, metrics: pd.DataFrame, comps: pd.DataFrame, results: dict, skipped: list):
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pandas(forecasts.reset_index(drop=True), preserve_index=False), out / "forecasts.parquet", compression="zstd")
    metrics.to_csv(out / "metrics.csv", index=False, float_format="%.10g", lineterminator="\n")
    comps.to_csv(out / "comparisons.csv", index=False, float_format="%.10g", lineterminator="\n")
    (out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True, default=str, allow_nan=False) + "\n")
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    (out / "skipped.json").write_text(json.dumps(sorted(skipped, key=_canon), indent=1, sort_keys=True) + "\n")


def _scales_at(nodes, origin, gap, cal):
    from .harness import _scales
    return _scales(training_at(nodes, origin, gap, cal), cal.season)


def point_losses(df: pd.DataFrame, qcols=M.QCOLS, taus=M.QUANTILES) -> pd.DataFrame:
    """Per-point scale-free losses on columns y, yhat (q50 used as the point), q-grid, s_m."""
    y, s = df["y"].to_numpy(float), df["s_m"].to_numpy(float)
    q = df[list(qcols)].to_numpy(float)
    out = {"ae_s": np.abs(y - df["q50"].to_numpy(float)) / s,
           "crps_s": M.crps_from_quantiles(y, q, taus) / s}
    for L, (lo_t, hi_t) in M.INTERVALS.items():
        lo_c, hi_c = f"q{int(round(lo_t * 100)):02d}", f"q{int(round(hi_t * 100)):02d}"
        if lo_c in df and hi_c in df:
            lo, hi = df[lo_c].to_numpy(float), df[hi_c].to_numpy(float)
            out[f"cov_{L}"] = np.where(np.isfinite(lo) & np.isfinite(hi), M.covered(y, lo, hi).astype(float), np.nan)   # no interval -> no coverage
            out[f"width_s_{L}"] = (hi - lo) / s
            out[f"is_s_{L}"] = M.interval_score(y, lo, hi, L) / s
    return df.assign(**out)


def cells(df: pd.DataFrame, by: list[str], qcols=M.QCOLS, taus=M.QUANTILES) -> pd.DataFrame:
    rows = []
    hz = [(str(h), g) for h, g in df.groupby("horizon", sort=True)] + [("all", df)]
    for hlabel, part in hz:
        for key, g in part.groupby(by, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            r = dict(zip(by, key))
            r.update({"horizon": hlabel, "n": len(g), "series": g["series"].nunique(), "mase": g["ae_s"].mean(), "crps_s": g["crps_s"].mean(),
                      "wql": M.weighted_quantile_loss(g["y"].to_numpy(float), g[list(qcols)].to_numpy(float), taus)})
            for L in LV:
                if f"cov_{L}" in g:
                    r.update({f"coverage_{L}": g[f"cov_{L}"].mean(), f"width_s_{L}": g[f"width_s_{L}"].mean(), f"is_s_{L}": g[f"is_s_{L}"].mean()})
            rows.append(r)
    return pd.DataFrame(rows)


def run_family(specs: list[dict], frame: pd.DataFrame, spacing: int, n_boot: int, seed: int, q: float = 0.05) -> pd.DataFrame:
    """specs: [{"filter": {...}, "a":, "b":, "loss":, "h":}]; frame long with method/origin/series. BH over all."""
    rows = []
    for i, sp in enumerate(specs):
        g = frame
        for k, v in sp["filter"].items():
            g = g[g[k] == v]
        lags = SG.overlap_lags(sp["h"], spacing)
        r = SG.compare(g, sp["a"], sp["b"], sp["loss"], lags=lags, block=lags + 1, n_boot=n_boot, seed=seed + i)
        rows.append({**{k: v for k, v in sp["filter"].items()}, "horizon": sp["h"], **r})
    comps = pd.DataFrame(rows)
    if comps.empty:
        return comps
    rej, adj = SG.benjamini_hochberg(comps["dm_p"].to_numpy(float) if "dm_p" in comps else np.array([]), q)
    hrej, hadj = SG.holm(comps["dm_p"].to_numpy(float), q)
    comps["dm_p_bh"] = adj
    comps["bh_reject"] = rej
    comps["dm_p_holm"] = hadj
    comps["verdict"] = [SG.verdict(r.ci_lo, r.ci_hi, bool(b), r.a, r.b) if r.n else "no common points"
                        for r, b in zip(comps.itertuples(), rej)]
    comps["family_size"] = int(np.isfinite(comps["dm_p"].to_numpy(float)).sum())
    return comps


# ------------------------------------------------------------------------------------------------ calibration
def _regimes(rule: dict, pts: pd.DataFrame, nodes, first_eval, gap, cal) -> pd.Series:
    if not rule:
        return pd.Series("all", index=pts.index)
    if rule["type"] == "target_window":
        lab = pd.Series("other", index=pts.index)
        for name, (a, b) in rule["windows"].items():
            lab[(pts["ds"] >= pd.Timestamp(a)) & (pts["ds"] <= pd.Timestamp(b))] = name
        return lab
    if rule["type"] == "volatility_terciles":
        tr = training_at(nodes, first_eval, gap, cal).sort_values(["unique_id", "ds"])
        n = int(rule.get("last_obs", 36))
        vol = tr.groupby("unique_id")["y"].apply(lambda y: float(np.std(np.diff(np.log(y.to_numpy(float)[-n:])), ddof=1)) if len(y) > 2 and (y > 0).all() else np.nan)
        lo, hi = np.nanquantile(vol.to_numpy(), [1 / 3, 2 / 3])
        lab = vol.map(lambda v: "low_vol" if v <= lo else ("high_vol" if v > hi else "mid_vol") if math.isfinite(v) else "undefined")
        return pts["series"].map(lab).fillna("undefined")
    raise SystemExit(f"unknown regime rule {rule['type']}")


def kind_calibration(resolved, spec, cal, panel, nodes, origins, out):
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    t0 = time.perf_counter()
    parts, skipped = [], []
    for o in origins:
        fc, sk = MD.stat_quantiles_at(nodes, o, H, gap, set(resolved["models"]), cal, int(P.get("n_jobs", 1)))
        parts.append(fc.merge(_scales_at(nodes, o, gap, cal), on="unique_id", how="left"))
        skipped += sk
    t_fit = time.perf_counter() - t0
    fc = pd.concat(parts, ignore_index=True)
    act = nodes[["unique_id", "ds", "y", "available_at"]].rename(columns={"available_at": "target_available_at"})
    fc = fc.merge(act, on=["unique_id", "ds"], how="left").rename(columns={"unique_id": "series"})
    fc = fc[fc["y"].notna() & np.isfinite(fc["s_m"])].reset_index(drop=True)
    cutoff_of = lambda o: pd.Timestamp(pd.Timestamp(o) + cal.periods(gap + 1), tz="UTC")
    cb, info = CF.calibrate(fc[["model", "series", "origin", "horizon", "ds", "y", "yhat", "s_m", "target_available_at"]],
                            cutoff_of, int(P.get("window", 36)), float(P.get("gamma", 0.05)))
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
    long["regime"] = _regimes(P.get("regime", {}), long, nodes, min(eval_origins), gap, cal)
    ev = point_losses(long[long.scored])
    metrics = pd.concat([cells(ev, ["model", "method"]).assign(regime="all"),
                         cells(ev, ["model", "method", "regime"])], ignore_index=True)
    metrics = metrics[["regime"] + [c for c in metrics.columns if c != "regime"]]
    metrics = metrics.sort_values(["regime", "model", "method", "horizon"], kind="mergesort").reset_index(drop=True)
    pairs = [("split", "native"), ("aci", "native"), ("product", "native"), ("aci", "split"), ("product", "split"), ("aci", "product")]
    regimes = [r for r in P.get("report_regimes", []) if r in set(ev.regime)]
    specs = []
    for model in sorted(ev.model.unique()):
        for h in H:
            for a, b in pairs:
                for loss in ("is_s_80", "crps_s"):
                    specs.append({"filter": {"model": model, "horizon": h, "regime_f": "all"}, "a": a, "b": b, "loss": loss, "h": h})
                for rg in regimes:
                    specs.append({"filter": {"model": model, "horizon": h, "regime_f": rg}, "a": a, "b": b, "loss": "is_s_80", "h": h})
    evx = pd.concat([ev.assign(regime_f="all")] + [ev[ev.regime == rg].assign(regime_f=rg) for rg in regimes], ignore_index=True)
    comps = run_family(specs, evx, int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"]))
    comps = comps.rename(columns={"regime_f": "regime"})
    # forecasts file: every method, every point, with the scored flag
    fx = long.assign(dataset=spec.id, level=spec.bottom, origin=lambda x: pd.to_datetime(x.origin).dt.strftime("%Y-%m-%d"),
                     ds=lambda x: pd.to_datetime(x.ds).dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "model", "method", "y", "yhat", *M.QCOLS, "s_m", "regime", "scored"]]
    fx = fx.sort_values(["model", "method", "series", "origin", "horizon"], kind="mergesort")
    head = metrics[metrics.horizon == "all"]
    results = {"kind": "calibration", "eval_origins": [str(pd.Timestamp(o).date()) for o in sorted(eval_origins)],
               "warmup_origins": [str(pd.Timestamp(o).date()) for o in origins[:warm]], "calibration_counters": info,
               "quantile_rows_reordered": crossed, "regime_rule": P.get("regime", {}),
               "regime_points_native_all_models": {str(k): int(v) for k, v in ev[ev.method == "native"].groupby("regime").size().items()},
               "headline": [{k: _f(v) for k, v in r.items()} for r in head.to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")]}
    population = {"points_scored_per_method": int(len(ev) // max(n_methods, 1)), "methods": n_methods,
                  "points_total_rows": int(len(long)), "eval_origins": len(eval_origins)}
    _write(out, resolved, fx, metrics, comps, results, skipped)
    return OUT, population, {"base_forecast_seconds": round(t_fit, 1)}


# ------------------------------------------------------------------------------------------------ hierarchy
def kind_hierarchy(resolved, spec, cal, panel, nodes, origins, out):
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, SeasonalNaive
    from . import reconcile as R
    P, H = resolved["params"], resolved["horizons"]
    t0 = time.perf_counter()
    order = {name: i for i, (name, _) in enumerate(spec.levels)}
    ids = nodes.drop_duplicates("unique_id")[["level", "unique_id"]]
    ids = ids.assign(o=ids.level.map(order)).sort_values(["o", "unique_id"])
    node_ids, node_level = ids.unique_id.tolist(), ids.level.tolist()
    S, bottom_ids, _ = R.summing_matrix(panel, spec.levels, node_ids)
    n, m = S.shape
    E, pool, hmax = len(origins), int(P.get("pool", 56)), max(H)
    first_cut = origins[0] - pd.Timedelta(days=hmax + pool - 1)
    W = int((origins[-1] - first_cut).days) + 1
    start = first_cut - pd.Timedelta(days=int(P.get("train_days", 730)))
    df = nodes[(nodes.ds >= start) & (nodes.ds <= origins[-1] + pd.Timedelta(days=hmax))][["unique_id", "ds", "y"]]
    # a bottom series before its first sale has no row (P0 loader); inside this window it is a true zero, and the
    # aggregates already exclude it, so filling 0 keeps every node's y coherent. Count recorded in results.
    full_idx = pd.MultiIndex.from_product([node_ids, pd.date_range(start, origins[-1] + pd.Timedelta(days=hmax), freq="D")], names=["unique_id", "ds"])
    before = len(df)
    df = df.set_index(["unique_id", "ds"]).reindex(full_idx, fill_value=0.0).reset_index()
    zero_filled = int(len(df) - before)
    base_name = P.get("base", "ets_ana7")
    model = AutoETS(season_length=7, model="ANA") if base_name == "ets_ana7" else SeasonalNaive(season_length=7)
    sf = StatsForecast(models=[model], freq="D", n_jobs=int(P.get("n_jobs", 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = sf.cross_validation(df=df, h=hmax, n_windows=W, step_size=1, refit=False)
    cv = cv.reset_index() if "unique_id" not in cv.columns else cv
    col = [c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
    t_base = time.perf_counter() - t0
    cv["h"] = (cv["ds"] - cv["cutoff"]).dt.days.astype(int)
    cuts = sorted(cv["cutoff"].unique())
    ci = {c: i for i, c in enumerate(cuts)}
    ni = {u: i for i, u in enumerate(node_ids)}
    need = sorted(set(H) | {1})
    F = {h: np.full((len(cuts), n), np.nan) for h in need}
    Y = {h: np.full((len(cuts), n), np.nan) for h in need}
    for h in need:
        g = cv[cv.h == h]
        r, c = g["cutoff"].map(ci).to_numpy(), g["unique_id"].map(ni).to_numpy()
        F[h][r, c], Y[h][r, c] = g[col].to_numpy(float), g["y"].to_numpy(float)
    del cv
    methods = ["base", "bottom_up", "ols", "wls_struct", "mint_shrink"]
    taus = np.array(M.QUANTILES)
    recs, coh, demo, lam = [], [], [], []
    for o in origins:
        sc = _scales_at(nodes, o, 0, cal).set_index("unique_id").reindex(node_ids)
        s_m, s2 = sc["s_m"].to_numpy(float), sc["s2_1"].to_numpy(float)
        oi = ci[pd.Timestamp(o)]
        e1_rows = [ci[c] for c in cuts if c <= pd.Timestamp(o) - pd.Timedelta(days=1)][-pool:]
        E1 = Y[1][e1_rows] - F[1][e1_rows]
        G = {"bottom_up": R.projection(S, "bottom_up")[0], "ols": R.projection(S, "ols")[0],
             "wls_struct": R.projection(S, "wls_struct")[0]}
        G["mint_shrink"], inf = R.projection(S, "mint_shrink", E1)
        lam.append({"origin": str(pd.Timestamp(o).date()), "lambda": inf["lambda"], "pool": len(e1_rows)})
        for h in H:
            yhat, y = F[h][oi], Y[h][oi]
            rows = [ci[c] for c in cuts if c <= pd.Timestamp(o) - pd.Timedelta(days=h)][-pool:]
            Eh = Y[h][rows] - F[h][rows]
            samples = yhat[None, :] + Eh
            for meth in methods:
                pt = yhat if meth == "base" else R.reconcile(S, G[meth], yhat)
                smp = samples if meth == "base" else R.reconcile(S, G[meth], samples)
                qs = np.quantile(smp, taus, axis=0).T            # n x 7
                ce = R.coherence_error(S, pt)
                coh.append({"origin": str(pd.Timestamp(o).date()), "horizon": h, "method": meth,
                            "mean_scaled_coherence_error": float(np.nanmean((ce / s_m)[: n - m])),
                            "max_abs_coherence_error": float(ce.max())})
                recs.append(pd.DataFrame({"origin": pd.Timestamp(o), "horizon": h, "series": node_ids, "level": node_level,
                                          "method": meth, "y": y, "yhat": pt, "s_m": s_m, "s2_1": s2,
                                          **{c: qs[:, k] for k, c in enumerate(M.QCOLS)}}))
            # endpoint-adding demonstration on bottom-up: marginal bottom quantiles added vs the joint distribution
            bq = np.quantile(samples[:, n - m:], taus, axis=0)        # 7 x m marginal bottom quantiles
            added = (S @ bq.T)                                        # n x 7: endpoints summed
            joint = np.quantile(R.reconcile(S, G["bottom_up"], samples), taus, axis=0).T
            for name, grid in (("endpoints_added", added), ("joint_samples", joint)):
                demo.append(pd.DataFrame({"origin": pd.Timestamp(o), "horizon": h, "series": node_ids, "level": node_level,
                                          "method": name, "y": y, "yhat": joint[:, 3], "s_m": s_m,
                                          **{c: grid[:, k] for k, c in enumerate(M.QCOLS)}}))
    long = pd.concat(recs, ignore_index=True)
    long = long[np.isfinite(long.s_m) & np.isfinite(long.y)]
    ev = point_losses(long).assign(sse_s=lambda x: (x.y - x.yhat) ** 2 / x.s2_1)
    metrics = cells(ev, ["level", "method"])
    rms = [{"level": lv, "method": me, "horizon": str(h), "rmsse": float(g.groupby("series").sse_s.mean().pow(0.5).mean())}
           for (lv, me, h), g in ev.groupby(["level", "method", "horizon"])]
    rms += [{"level": lv, "method": me, "horizon": "all", "rmsse": float(g.groupby("series").sse_s.mean().pow(0.5).mean())}
            for (lv, me), g in ev.groupby(["level", "method"])]
    metrics = metrics.merge(pd.DataFrame(rms), on=["level", "method", "horizon"], how="left")
    metrics["level_order"] = metrics.level.map(order)
    metrics = metrics.sort_values(["level_order", "method", "horizon"], kind="mergesort").drop(columns="level_order").reset_index(drop=True)
    dm = point_losses(pd.concat(demo, ignore_index=True).pipe(lambda d: d[np.isfinite(d.s_m)]))
    agg_levels = [lv for lv, _ in spec.levels[:-1]]
    demo_tab = cells(dm[dm.level.isin(agg_levels)], ["level", "method"])
    demo_tab = demo_tab[demo_tab.horizon == "all"][["level", "method", "n", "coverage_50", "coverage_80", "coverage_90",
                                                     "width_s_80", "width_s_90", "is_s_80", "is_s_90", "crps_s"]]
    pairs = [("mint_shrink", "base"), ("mint_shrink", "bottom_up"), ("bottom_up", "base"), ("ols", "mint_shrink"),
             ("wls_struct", "mint_shrink")]
    specs = [{"filter": {"level": lv, "horizon": h}, "a": a, "b": b, "loss": loss, "h": h}
             for lv, _ in spec.levels for h in H for a, b in pairs for loss in ("ae_s", "crps_s")]
    comps = run_family(specs, ev, int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"]))
    cohd = pd.DataFrame(coh).groupby("method").agg(mean_scaled=("mean_scaled_coherence_error", "mean"),
                                                   max_abs=("max_abs_coherence_error", "max")).reset_index()
    fx = long.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), model=base_name,
                     ds=lambda x: (pd.to_datetime(x.origin) + pd.to_timedelta(x.horizon, unit="D")).dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "model", "method", "y", "yhat", *M.QCOLS, "s_m"]]
    fx = fx.sort_values(["method", "series", "origin", "horizon"], kind="mergesort")
    results = {"kind": "hierarchy", "base_model": base_name, "nodes": n, "bottom": m, "levels": [lv for lv, _ in spec.levels],
               "eval_origins": [str(pd.Timestamp(o).date()) for o in origins], "base_cv_windows": W, "joint_error_pool": pool,
               "zero_filled_rows_before_first_sale": zero_filled, "train_start": str(start.date()),
               "mint_lambda": lam, "coherence": cohd.to_dict("records"),
               "endpoint_demo": [{k: _f(v) for k, v in r.items()} for r in demo_tab.to_dict("records")],
               "headline": [{k: _f(v) for k, v in r.items()} for r in metrics[metrics.horizon == "all"].to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")],
               "probabilistic_method": "empirical joint h-step errors of the base model at the last `pool` daily origins whose targets "
                                       "were observed by the origin, added to the base forecast as joint sample paths, each path "
                                       "reconciled with the method's G; quantiles from the reconciled paths",
               "mint_covariance": "shrinkage covariance of the joint 1-step errors from the same pool (out-of-sample, not in-sample residuals)"}
    population = {"points_per_method": int(len(long) // len(methods)), "methods": len(methods), "nodes": n, "bottom": m}
    _write(out, resolved, fx, metrics, comps, results, [])
    (out / "endpoint_demo.csv").write_text(demo_tab.to_csv(index=False, float_format="%.10g", lineterminator="\n"))
    return OUT + ["endpoint_demo.csv"], population, {"timing_seconds": {"base_cross_validation": round(t_base, 1), "total_kind": round(time.perf_counter() - t0, 1)}}


# ------------------------------------------------------------------------------------------- inner validation
def _ml_model(lags, transform, params, cal):
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from mlforecast.target_transforms import Differences, GlobalSklearnTransformer
    from sklearn.preprocessing import FunctionTransformer
    tt = {"none": None, "diff1": [Differences([1])],
          "log1p": [GlobalSklearnTransformer(FunctionTransformer(func=np.log1p, inverse_func=np.expm1))]}[transform]
    return MLForecast(models={"lgbm": lgb.LGBMRegressor(**params)}, freq=cal.freq, lags=list(lags),
                      lag_transforms={1: [RollingMean(window_size=cal.roll)]}, date_features=list(cal.date_features),
                      target_transforms=tt, num_threads=1)


def grid_of(P: dict) -> list[dict]:
    from ..evaluate import LGBM_PARAMS
    out = []
    for ln, lags in sorted(P["lag_sets"].items()):
        for tr in P["transforms"]:
            for pn, over in sorted(P["param_sets"].items()):
                out.append({"lags": ln, "lag_list": lags, "transform": tr, "params": pn, "lgbm": {**LGBM_PARAMS, **over}})
    return out


def inner_select(train: pd.DataFrame, origin, grid: list[dict], h: int, windows: int, step: int, scale: pd.Series,
                 cal, make=_ml_model) -> tuple[dict, list[dict], dict]:
    """Time-ordered validation INSIDE the outer training window: MLForecast.cross_validation on `train` only (every
    row has ds <= origin), `windows` inner cutoffs `step` apart, the last ending on the training window's last
    period. Scores |y - yhat| / s_m (s_m from the same training window). Returns (best, all scores, audit)."""
    if train["ds"].max() > pd.Timestamp(origin):
        raise SystemExit("inner validation was handed data after the outer origin")
    scores, audit = [], {"max_ds_seen": str(train["ds"].max().date()), "inner_cutoffs": None}
    for g in grid:
        mf = make(g["lag_list"], g["transform"], g["lgbm"], cal)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = mf.cross_validation(df=train, n_windows=windows, h=h, step_size=step, refit=True)
        audit["inner_cutoffs"] = sorted(str(pd.Timestamp(c).date()) for c in cv["cutoff"].unique())
        audit["max_validation_ds"] = str(cv["ds"].max().date())
        s = ((cv["y"] - cv["lgbm"]).abs() / cv["unique_id"].map(scale)).replace([np.inf, -np.inf], np.nan).mean()
        scores.append({"lags": g["lags"], "transform": g["transform"], "params": g["params"], "inner_mase": float(s)})
    best_i = int(np.nanargmin([s["inner_mase"] for s in scores]))
    return grid[best_i], scores, audit


def kind_inner_validation(resolved, spec, cal, panel, nodes, origins, out):
    from ..evaluate import _lgbm
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    grid = grid_of(P)
    t0 = time.perf_counter()
    recs, chosen, inner_all, skipped = [], [], [], []
    for o in origins:
        train = training_at(nodes, o, gap, cal)
        lengths = train.groupby("unique_id").size()
        need = cal.min_ml + int(P["inner_windows"]) * int(P["inner_step"]) + max(H)
        ids = sorted(lengths[lengths >= need].index)
        skipped += [{"unique_id": s, "origin": str(o.date()), "model": "lgbm_*", "reason": f"fewer than {need} months for inner validation"}
                    for s in sorted(set(lengths.index) - set(ids))]
        tr = train[train.unique_id.isin(ids)][["unique_id", "ds", "y"]]
        sc = _scales_at(nodes, o, gap, cal).set_index("unique_id")
        best, scores, audit = inner_select(tr, o, grid, max(H) + gap, int(P["inner_windows"]), int(P["inner_step"]), sc["s_m"], cal)
        inner_all += [{**s, "origin": str(o.date())} for s in scores]
        chosen.append({"origin": str(o.date()), "lags": best["lags"], "transform": best["transform"], "params": best["params"], **audit})
        steps = max(H) + gap
        mf = _ml_model(best["lag_list"], best["transform"], best["lgbm"], cal)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mf.fit(tr)
            ft = mf.predict(steps).rename(columns={"lgbm": "yhat"}).assign(model="lgbm_tuned")
        long_lag = bool(cal.long_lag) and all(lengths[i] >= cal.long_lag * 2 + cal.min_ml for i in ids)
        fp = _lgbm(train, steps, ids, long_lag, cal, "point")[["unique_id", "ds", "yhat"]].assign(model="lgbm_product")
        fs, _ = MD.stat_quantiles_at(nodes[nodes.unique_id.isin(ids)], o, H, gap, {cal.seasonal_model}, cal)
        for f in (ft, fp):
            f["step"] = f.groupby("unique_id").cumcount() + 1
            f["horizon"] = f["step"] - gap
        both = pd.concat([ft, fp], ignore_index=True)
        both = both[both.horizon.isin(H)].drop(columns="step").assign(origin=o)
        both = pd.concat([both, fs[["unique_id", "ds", "yhat", "model", "horizon", "origin"]]], ignore_index=True)
        recs.append(both.merge(sc[["s_m"]].reset_index(), on="unique_id", how="left"))
    t_all = time.perf_counter() - t0
    fc = pd.concat(recs, ignore_index=True).merge(nodes[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left")
    fc = fc.rename(columns={"unique_id": "series", "model": "method"})
    fc = fc[fc.y.notna() & np.isfinite(fc.s_m)]
    cnt = fc.groupby(["series", "origin", "horizon"]).method.nunique()
    full = cnt[cnt == fc.method.nunique()].index
    fc = fc.set_index(["series", "origin", "horizon"]).loc[lambda x: x.index.isin(full)].reset_index()
    fc["ae_s"] = (fc.y - fc.yhat).abs() / fc.s_m
    fc["sse"] = (fc.y - fc.yhat) ** 2
    rows = []
    for (me, h), g in list(fc.groupby(["method", "horizon"])) + [((me, "all"), g) for me, g in fc.groupby("method")]:
        rows.append({"method": me, "horizon": str(h), "n": len(g), "series": g.series.nunique(), "mase": g.ae_s.mean(), "mae": (g.y - g.yhat).abs().mean()})
    metrics = pd.DataFrame(rows).sort_values(["method", "horizon"], kind="mergesort").reset_index(drop=True)
    specs = [{"filter": {"horizon": h}, "a": a, "b": b, "loss": "ae_s", "h": h}
             for h in H for a, b in (("lgbm_tuned", "lgbm_product"), ("lgbm_tuned", cal.seasonal_model), ("lgbm_product", cal.seasonal_model))]
    comps = run_family(specs, fc, int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"]))
    fx = fc.assign(dataset=spec.id, level=spec.bottom, origin=lambda x: pd.to_datetime(x.origin).dt.strftime("%Y-%m-%d"),
                   ds=lambda x: pd.to_datetime(x.ds).dt.strftime("%Y-%m-%d"), model="lgbm")
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "model", "method", "y", "yhat", "s_m"]].sort_values(["method", "series", "origin", "horizon"], kind="mergesort")
    results = {"kind": "inner_validation", "selection": "per outer origin, inside its own training window",
               "grid_size": len(grid), "chosen": chosen, "inner_scores": inner_all,
               "headline": [{k: _f(v) for k, v in r.items()} for r in metrics[metrics.horizon == "all"].to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")]}
    _write(out, resolved, fx, metrics, comps, results, skipped)
    return OUT, {"points_per_method": int(len(fc) // fc.method.nunique()), "methods": int(fc.method.nunique())}, {"kind_seconds": round(t_all, 1)}


# ------------------------------------------------------------------------------------------------ foundation
CHRONOS = {
    "chronos_bolt": {"id": "amazon/chronos-bolt-small", "path": "venv:share/models/chronos-bolt-small",
                     "trained_quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]},
    "chronos2": {"id": "amazon/chronos-2", "revision": "29ec3766d36d6f73f0696f85560a422f50e8498c", "path": "data:models/chronos-2",
                 "trained_quantiles": [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]},
}


def _chronos_path(name):
    import sys
    from pathlib import Path
    from . import datasets as D
    kind, rel = CHRONOS[name]["path"].split(":", 1)
    return (Path(sys.prefix) / rel) if kind == "venv" else D.data_dir() / rel


_PIPES: dict = {}


def _chronos(name, train, ids, steps, context, cal):
    import os
    import torch
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from chronos import BaseChronosPipeline
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("THESIS_TORCH_THREADS", "4")))
    if name not in _PIPES:
        _PIPES[name] = BaseChronosPipeline.from_pretrained(str(_chronos_path(name)), device_map="cpu", dtype=torch.float32)
    pipe = _PIPES[name]
    trained = CHRONOS[name]["trained_quantiles"]
    taus = [t for t in M.QUANTILES if trained[0] <= t <= trained[-1]]
    groups = {s: g.sort_values("ds") for s, g in train[train.unique_id.isin(ids)].groupby("unique_id")}
    order = [s for s in ids if s in groups]
    ctx = [torch.tensor(groups[s].y.to_numpy(dtype=np.float32)[-context:]) for s in order]
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q, _ = pipe.predict_quantiles(ctx, prediction_length=steps, quantile_levels=taus)
    q = np.stack([x.numpy() for x in q]) if isinstance(q, list) else q.numpy()
    q = q.reshape(len(order), -1, steps, len(taus)) if q.ndim == 4 else q.reshape(len(order), steps, len(taus))[:, None]
    q = q[:, 0]
    rows = []
    for i, s in enumerate(order):
        dates = pd.date_range(groups[s].ds.iloc[-1], periods=steps + 1, freq=cal.freq)[1:]
        d = {"unique_id": s, "ds": dates, "model": name}
        for c, t in zip(M.QCOLS, M.QUANTILES):
            d[c] = q[i, :, taus.index(t)] if t in taus else np.nan
        d["yhat"] = d["q50"]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def kind_foundation(resolved, spec, cal, panel, nodes, origins, out):
    from . import datasets as D
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    fm = [m for m in resolved["models"] if m in CHRONOS]
    sm = [m for m in resolved["models"] if m not in CHRONOS]
    why = {}
    for name in fm:
        p = _chronos_path(name)
        if not (p / "model.safetensors").exists():
            why[name] = f"weights not found at {p}"
    recs, skipped, timing = [], [], {m: 0.0 for m in resolved["models"]}
    for o in origins:
        train = training_at(nodes, o, gap, cal)
        lengths = train.groupby("unique_id").size()
        ids = sorted(lengths[lengths >= cal.min_any].index)
        steps = max(H) + gap
        t = time.perf_counter()
        fs, sk = MD.stat_quantiles_at(nodes, o, H, gap, set(sm), cal, int(P.get("n_jobs", 1)))
        timing["statistical"] = timing.get("statistical", 0.0) + time.perf_counter() - t
        skipped += sk
        parts = [fs.drop(columns="origin")]
        for name in fm:
            if name in why:
                continue
            t = time.perf_counter()
            f = _chronos(name, train, ids, steps, int(P.get("context", 512)), cal)
            timing[name] += time.perf_counter() - t
            f["step"] = f.groupby("unique_id").cumcount() + 1
            f["horizon"] = f["step"] - gap
            parts.append(f[f.horizon.isin(H)].drop(columns="step"))
        fc = pd.concat(parts, ignore_index=True).assign(origin=o)
        recs.append(fc.merge(_scales_at(nodes, o, gap, cal), on="unique_id", how="left"))
    fc = pd.concat(recs, ignore_index=True).merge(nodes[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left")
    fc = fc.rename(columns={"unique_id": "series", "model": "method"})
    fc = fc[fc.y.notna() & np.isfinite(fc.s_m)]
    cnt = fc.groupby(["series", "origin", "horizon"]).method.nunique()
    full = cnt[cnt == fc.method.nunique()].index
    fc = fc.set_index(["series", "origin", "horizon"]).loc[lambda x: x.index.isin(full)].reset_index()
    common = ("q10", "q25", "q50", "q75", "q90")         # Bolt is trained on 0.1..0.9 only: q05/q95 are not native
    taus5 = (0.1, 0.25, 0.5, 0.75, 0.9)
    ev = point_losses(fc, common, taus5)
    metrics = cells(ev, ["method"], common, taus5).rename(columns={"crps_s": "crps5_s", "wql": "wql5"})
    metrics = metrics.sort_values(["method", "horizon"], kind="mergesort").reset_index(drop=True)   # 90% columns NaN for Bolt
    pairs = [(a, b) for a, b in (("chronos2", "ets"), ("chronos2", "chronos_bolt"), ("chronos_bolt", "ets"),
                                 ("chronos2", cal.seasonal_model)) if a in set(ev.method) and b in set(ev.method)]
    specs = [{"filter": {"horizon": h}, "a": a, "b": b, "loss": loss, "h": h} for h in H for a, b in pairs for loss in ("ae_s", "crps_s")]
    comps = run_family(specs, ev, int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"]))
    fx = fc.assign(dataset=spec.id, level=spec.bottom, origin=lambda x: pd.to_datetime(x.origin).dt.strftime("%Y-%m-%d"),
                   ds=lambda x: pd.to_datetime(x.ds).dt.strftime("%Y-%m-%d"), model=lambda x: x.method)
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "model", "method", "y", "yhat", *M.QCOLS, "s_m"]]
    fx = fx.sort_values(["method", "series", "origin", "horizon"], kind="mergesort")
    weights = {}
    for name in fm:
        p = _chronos_path(name)
        if (p / "model.safetensors").exists():
            weights[name] = {**{k: v for k, v in CHRONOS[name].items() if k != "path"}, "path": str(p),
                             "model_safetensors_sha256": D.sha256(p / "model.safetensors"), "config_sha256": D.sha256(p / "config.json"),
                             "licence": "Apache-2.0 (Hugging Face model card metadata)"}
    results = {"kind": "foundation", "weights": weights, "not_run": why, "device": "cpu (float32)",
               "torch_threads": int(__import__("os").environ.get("THESIS_TORCH_THREADS", "4")),
               "quantiles_note": "chronos_bolt is trained on quantiles 0.1..0.9; its q05/q95 are not produced (NaN). CRPS/wQL use the "
                                 "common grid 0.1/0.25/0.5/0.75/0.9 for every model; 90% metrics only for models with q05/q95.",
               "training_overlap": P.get("training_overlap_note", ""),
               "headline": [{k: _f(v) for k, v in r.items()} for r in metrics[metrics.horizon == "all"].to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")]}
    _write(out, resolved, fx, metrics, comps, results, skipped)
    return OUT, {"points_per_method": int(len(fc) // max(fc.method.nunique(), 1)), "methods": int(fc.method.nunique())}, \
        {"timing_seconds": {k: round(v, 1) for k, v in timing.items()}}


RUNNERS = {"calibration": kind_calibration, "hierarchy": kind_hierarchy, "inner_validation": kind_inner_validation,
           "foundation": kind_foundation}


def run_kind(resolved, spec, cal, panel, nodes, origins, out):
    if resolved["kind"] == "rq3_inventory":                 # package P3a; imported here (rq3 imports rq2)
        from .rq3 import kind_inventory
        return kind_inventory(resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] in ("rq3_windows", "rq3_capacity", "rq3_constrained"):    # package P3b
        from .rq3b import KINDS
        return KINDS[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] == "calibration_v8":                    # package P5c: interval policy v8 candidates
        from .rq2_v8 import kind_calibration_v8
        return kind_calibration_v8(resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] == "calibration_v9":                    # item 12: interval policy v9 candidates (prequential)
        from .rq2_v9 import kind_calibration_v9
        return kind_calibration_v9(resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] == "rq1_iowa":                                # Iowa case study C2
        from .rq1_iowa import KINDS as RQ1_IOWA
        return RQ1_IOWA[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] in ("rq1_t1_monthly", "rq1_t1_m5"):           # T1 (PROTOCOL_T1.md)
        from .rq1_t1_monthly import KINDS as T1A
        from .rq1_t1_m5 import KINDS as T1B
        return {**T1A, **T1B}[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] == "rq1_m5_levels":                           # P13 (PROTOCOL section 18)
        from .rq1_m5_levels import KINDS as M5L
        return M5L[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] == "rq1_m5_snap_cost":                        # P14 (PROTOCOL section 19)
        from .rq1_m5_snap_cost import KINDS as M5S
        return M5S[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] == "rq1_load_temp":                           # P16 (PROTOCOL section 21)
        from .rq1_load_temp import KINDS as LTK
        return LTK[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] == "rq1_de_leading":                          # P12 (PROTOCOL section 17)
        from .rq1_de_leading import KINDS as DEL
        return DEL[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] in ("rq1_indicators", "rq1_text"):            # package P2
        from .rq1 import KINDS as RQ1
        return RQ1[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
    if resolved["kind"] not in RUNNERS:
        raise SystemExit(f"unknown experiment kind {resolved['kind']!r}; known: {sorted(RUNNERS)}")
    return RUNNERS[resolved["kind"]](resolved, spec, cal, panel, nodes, origins, out)
