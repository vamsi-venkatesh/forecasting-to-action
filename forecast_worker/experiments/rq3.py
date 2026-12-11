"""RQ3 experiment kind `rq3_inventory` (package P3a): do better forecasts or uncertainty estimates lower simulated
inventory cost under the same operating assumptions?

Decision dates = the harness origins (spacing = review period, gap 0). At each decision date t the policy sees, via
simulate.InfoSource, only demand published by the end of t (M5: next-day availability, lag 1) and the forecast made
at origin t. Forecast sources (rolling re-forecast at every review date):
  seasonal naive 7, AutoETS(ANA, 7) (P1's M5 base), LightGBM tuned by P1's inner validation (rq2.inner_select) on the
  training window before the first forecast cutoff. All three are fitted once at the first cutoff and rolled forward
  with refit=False (as P1's rq2_hierarchy_m5), so every cutoff uses only data up to itself.
Lead-time demand distribution: joint sample paths = the forecast path + each of the last `pool` joint h-step error
paths whose targets were all observed by t (cutoff c with c + Hmax <= t); the window sum is taken per path, then the
quantile. Never a sum of per-period quantiles (P1: rq2_hierarchy_m5-edc372fbc003, endpoint-adding 7.8x too wide).

STATED SIMULATION INPUTS, NOT DATA: M5 has no stock, costs, lead times or capacities; its sales are censored by
stockouts, so "demand" below is observed sales, which is not unconstrained demand. Savings are simulated savings.
"""
from __future__ import annotations

import math
import random
import time
import warnings

import numpy as np
import pandas as pd

from . import metrics as M
from . import rq2
from . import significance as SG
from . import simulate as S

CAVEAT = ("STATED SIMULATION INPUTS: M5 records no stock, costs, lead times, pack sizes, budgets or storage; every such "
          "value here is an assumption set in the config. Observed M5 sales are censored by stockouts and are used as "
          "demand ONLY under that caveat: a policy cannot sell more than the historical sales path, and sales lost in "
          "history are invisible. All savings are simulated savings on development data.")


def error_pool(cutoffs: list, origin, hmax: int, pool: int) -> list:
    """Cutoffs whose whole hmax-step target path was observed by `origin` (c + hmax <= origin), the last `pool`."""
    ok = [c for c in cutoffs if c + pd.Timedelta(days=hmax) <= pd.Timestamp(origin)]
    return ok[-pool:]


def stockout_flags(Y: np.ndarray, run: int = 7, min_rate: float = 1.0, trail: int = 28) -> np.ndarray:
    """PRE-STATED RULE: an item-day is a likely stockout if it lies in a run of >= `run` consecutive zero-sales days
    and the item sold >= `min_rate` units/day on average over the `trail` days before the run started."""
    n, T = Y.shape
    flag = np.zeros_like(Y, dtype=bool)
    for i in range(n):
        t = 0
        while t < T:
            if Y[i, t] == 0:
                e = t
                while e < T and Y[i, e] == 0:
                    e += 1
                if e - t >= run and t >= trail and Y[i, t - trail:t].mean() >= min_rate:
                    flag[i, t:e] = True
                t = e
            else:
                t += 1
    return flag


def _cv_stat(df, model, hmax, n_windows, n_jobs):
    from statsforecast import StatsForecast
    sf = StatsForecast(models=[model], freq="D", n_jobs=n_jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = sf.cross_validation(df=df, h=hmax, n_windows=n_windows, step_size=1, refit=False)
    cv = cv.reset_index() if "unique_id" not in cv.columns else cv
    col = [c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
    return cv.rename(columns={col: "yhat"})[["unique_id", "ds", "cutoff", "yhat"]]


def _cv_lgbm(df, cutoff0, hmax, n_windows, P, cal):
    train = df[df.ds <= cutoff0]
    sc = train.groupby("unique_id")["y"].apply(lambda g: M.seasonal_scale(g.to_numpy(), cal.season))
    grid = rq2.grid_of(P["lgbm_grid"])
    best, scores, audit = rq2.inner_select(train, cutoff0, grid, hmax, int(P["lgbm_grid"]["inner_windows"]),
                                           int(P["lgbm_grid"]["inner_step"]), sc, cal)
    mf = rq2._ml_model(best["lag_list"], best["transform"], best["lgbm"], cal)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = mf.cross_validation(df=df, n_windows=n_windows, h=hmax, step_size=1, refit=False)
    chosen = {"lags": best["lags"], "transform": best["transform"], "params": best["params"]}
    return cv.rename(columns={"lgbm": "yhat"})[["unique_id", "ds", "cutoff", "yhat"]], chosen, scores, audit


def _cv_chronos(df, cuts, hmax, P, cal):
    """P3b, optional (params.chronos2 = true): zero-shot Chronos-2 median path at EVERY daily cutoff, context = the
    last `chronos_context` days up to and including the cutoff (nothing later). M5 is in Chronos-2's training data
    (PROTOCOL 12.8), so its M5 scores are not clean out-of-sample evidence."""
    parts = []
    ids = sorted(df.unique_id.unique())
    for c in cuts:
        f = rq2._chronos("chronos2", df[df.ds <= c], ids, hmax, int(P.get("chronos_context", 512)), cal)
        parts.append(f[["unique_id", "ds", "yhat"]].assign(cutoff=c))
    return pd.concat(parts, ignore_index=True)[["unique_id", "ds", "cutoff", "yhat"]]


def _tensor(cv, ids, cuts, hmax):
    F = np.full((len(cuts), len(ids), hmax), np.nan)
    ci = {pd.Timestamp(c): k for k, c in enumerate(cuts)}
    ii = {u: k for k, u in enumerate(ids)}
    h = (cv["ds"] - cv["cutoff"]).dt.days.to_numpy() - 1
    F[cv["cutoff"].map(ci).to_numpy(), cv["unique_id"].map(ii).to_numpy(), h] = cv["yhat"].to_numpy(float)
    return F


def _comparisons(runs: dict, pairs: list, items: np.ndarray, lags: int, block: int, n_boot: int, seed: int, tag: dict):
    rows = []
    for i, (a, b) in enumerate(pairs):
        frames = []
        for m in (a, b):
            cc = runs[m].cycle_costs[:, items]
            c_idx, s_idx = np.meshgrid(np.arange(cc.shape[0]), items, indexing="ij")
            frames.append(pd.DataFrame({"method": m, "origin": c_idx.ravel(), "series": s_idx.ravel(), "cost": cc.ravel()}))
        r = SG.compare(pd.concat(frames), a, b, "cost", lags=lags, block=block, n_boot=n_boot, seed=seed + i)
        tot_a, tot_b = float(runs[a].total()[items].sum()), float(runs[b].total()[items].sum())
        rows.append({**tag, **r, "total_a": tot_a, "total_b": tot_b, "total_diff": tot_a - tot_b,
                     "items": int(len(items)), "ci_total_lo": r.get("ci_lo", math.nan) * r.get("n", 0),
                     "ci_total_hi": r.get("ci_hi", math.nan) * r.get("n", 0)})
    comps = pd.DataFrame(rows)
    rej, adj = SG.benjamini_hochberg(comps["dm_p"].to_numpy(float), 0.05)
    hrej, hadj = SG.holm(comps["dm_p"].to_numpy(float), 0.05)
    comps["dm_p_bh"], comps["bh_reject_exploratory"] = adj, rej
    comps["dm_p_holm"], comps["holm_reject_confirmatory"] = hadj, hrej
    comps["verdict_bh"] = [SG.verdict(r.ci_lo, r.ci_hi, bool(x), r.a, r.b) for r, x in zip(comps.itertuples(), rej)]
    comps["verdict_holm"] = [SG.verdict(r.ci_lo, r.ci_hi, bool(x), r.a, r.b) for r, x in zip(comps.itertuples(), hrej)]
    comps["family_size"] = len(comps)
    return comps


def _row(tag, name, r: S.Result, items):
    tot = {c: float(r.costs[c][items].sum()) for c in S.COSTS}
    d = float(r.demand[items].sum())
    return {**tag, "policy": name, "items": int(len(items)), "total_cost": sum(tot.values()),
            **{f"{c}_cost": v for c, v in tot.items()}, "demand_units": d, "shortage_units": float(r.short[items].sum()),
            "fill_rate": float(r.filled[items].sum() / d) if d else math.nan,
            "cycle_service_level": float(r.cycle_service[items].mean()),
            "avg_inventory_units": float(r.avg_inventory[items].sum()),
            "violations_storage_periods": r.violations["storage_periods"], "violations_budget_reviews": r.violations["budget_reviews"],
            "violations_negative_stock": r.violations["negative_stock"],
            "items_below_target_service": int((r.cycle_service[items] < r.params["target_service"] - 1e-12).sum())
            if r.params.get("target_service") is not None else None,
            "units_cut_budget": r.cuts["budget_cut"], "units_cut_storage": r.cuts["storage_cut"]}


def build_forecasts(resolved, P, cal, nodes, origins, ids=None) -> dict:
    """Series, demand matrix, rolling forecasts + joint error pools and window accuracy for one block of decision
    origins (P3a body, unchanged; P3b calls it once per development window). `ids`: a fixed series list (P3b keeps
    the same items in every window); None = the P3a seeded sample."""
    from statsforecast.models import AutoETS, SeasonalNaive
    timing = {}
    R = int(P["review_period"])
    hmax = int(max(resolved["horizons"]))
    origins = [pd.Timestamp(o) for o in origins]
    pool, lag = int(P["pool"]), int(P["data_lag_periods"])
    T = len(origins) * R
    first_cut = origins[0] - pd.Timedelta(days=hmax + pool - 1)
    cuts = list(pd.date_range(first_cut, origins[-1], freq="D"))
    start = first_cut - pd.Timedelta(days=int(P["train_days"]))
    end = origins[-1] + pd.Timedelta(days=hmax)
    # series: bottom item-stores selling since before the training window (no zero-fill needed); seeded sample
    first = nodes.groupby("unique_id")["ds"].min()
    eligible = sorted(first[first <= start].index)
    if ids is None:
        k = int(P["n_series"])
        ids = sorted(random.Random(int(resolved["seed"])).sample(eligible, min(k, len(eligible))))
    df = nodes[nodes.unique_id.isin(ids) & (nodes.ds >= start) & (nodes.ds <= end)][["unique_id", "ds", "y"]]
    days = pd.date_range(start, end, freq="D")
    full = pd.MultiIndex.from_product([ids, days], names=["unique_id", "ds"])
    df = df.set_index(["unique_id", "ds"]).reindex(full).reset_index()
    missing = int(df.y.isna().sum())
    if missing:
        raise SystemExit(f"{missing} item-days missing inside the window; the loader should not leave gaps")
    Y = df.pivot(index="unique_id", columns="ds", values="y").loc[ids].to_numpy(float)
    day_ix = {d: i for i, d in enumerate(days)}
    off = day_ix[origins[0]]
    # forecasts at every daily cutoff (paths + error pools), refit=False
    cv_chronos = None
    if P.get("chronos2"):
        # FIRST, before LightGBM / statsforecast workers load their OpenMP runtime: torch loaded after LightGBM
        # segfaulted (exit 139) on macOS arm64 in the first rq3_chronos_m5 attempt
        tc = time.perf_counter()
        cv_chronos = _cv_chronos(df, cuts, hmax, P, cal)
        timing["cv_chronos2"] = time.perf_counter() - tc
    tc = time.perf_counter()
    cvs = {"snaive7": _cv_stat(df, SeasonalNaive(season_length=7), hmax, len(cuts), int(P.get("n_jobs", 1)))}
    timing["cv_snaive7"] = time.perf_counter() - tc
    tc = time.perf_counter()
    cvs["ets_ana7"] = _cv_stat(df, AutoETS(season_length=7, model="ANA"), hmax, len(cuts), int(P.get("n_jobs", 1)))
    timing["cv_ets_ana7"] = time.perf_counter() - tc
    tc = time.perf_counter()
    cvs["lgbm_tuned"], chosen, inner_scores, inner_audit = _cv_lgbm(df, cuts[0], hmax, len(cuts), P, cal)
    timing["cv_lgbm_tuned_incl_inner_validation"] = time.perf_counter() - tc
    if cv_chronos is not None:
        cvs["chronos2"] = cv_chronos
    sources = list(cvs)
    tensors = {s: _tensor(cvs[s], ids, cuts, hmax) for s in sources}
    for s, F in tensors.items():
        if np.isnan(F).any():
            raise SystemExit(f"{s}: {int(np.isnan(F).sum())} forecast cells missing")
    actual = np.stack([Y[:, day_ix[c] + 1: day_ix[c] + 1 + hmax] for c in cuts])        # (cuts, n, hmax)
    ci = {c: k for k, c in enumerate(cuts)}
    fc_records, audit = {s: {} for s in sources}, []
    for o in origins:
        pc = error_pool(cuts, o, hmax, pool)
        rows = [ci[c] for c in pc]
        audit.append({"origin": str(o.date()), "pool": len(rows), "last_error_cutoff": str(pc[-1].date()),
                      "last_error_target": str((pc[-1] + pd.Timedelta(days=hmax)).date())})
        for s in sources:
            F = tensors[s]
            fc_records[s][day_ix[o]] = {"path": F[ci[o]], "errors": actual[rows] - F[rows]}
    # accuracy of the window demand at the decision origins (links forecast quality to cost)
    W0 = int(P["base"]["lead_time"]) + R - 1
    tau0 = P["base"]["shortage_to_holding"] / (P["base"]["shortage_to_holding"] + 1.0)
    acc = []
    for o in origins:
        hist = Y[:, : day_ix[o] + 1][:, -int(P["train_days"]):]
        scale = np.abs(hist[:, 7:] - hist[:, :-7]).mean(axis=1) * W0
        realised = Y[:, day_ix[o] + 1: day_ix[o] + 1 + W0].sum(axis=1)
        for s in sources:
            rec = fc_records[s][day_ix[o]]
            acc.append(pd.DataFrame({"origin": str(o.date()), "series": ids, "source": s, "window": W0,
                                     "y_window": realised, "yhat_window": np.maximum(rec["path"][:, :W0], 0).sum(axis=1),
                                     "q_tau_window": S.window_quantile(rec, W0, tau0), "tau": tau0, "scale_window": scale}))
    acc = pd.concat(acc, ignore_index=True)
    acc["ase_window"] = (acc.y_window - acc.yhat_window).abs() / acc.scale_window
    acc["pinball_tau_s"] = np.where(acc.y_window >= acc.q_tau_window, tau0 * (acc.y_window - acc.q_tau_window),
                                    (1 - tau0) * (acc.q_tau_window - acc.y_window)) / acc.scale_window
    acc["covered_le_q"] = acc.y_window <= acc.q_tau_window
    acc["sb_window"] = (acc.yhat_window - acc.y_window) / acc.scale_window
    accuracy = (acc.replace([np.inf, -np.inf], np.nan).groupby("source")
                .agg(n=("ase_window", "size"), mase_window=("ase_window", "mean"), scaled_bias_window=("sb_window", "mean"), pinball_tau_scaled=("pinball_tau_s", "mean"),
                     share_le_q_tau=("covered_le_q", "mean")).reset_index())
    return dict(ids=ids, eligible=eligible, Y=Y, days=days, day_ix=day_ix, off=off, T=T, R=R, hmax=hmax, lag=lag,
                pool=pool, cuts=cuts, start=start, sources=sources, fc_records=fc_records, audit=audit, chosen=chosen,
                inner_scores=inner_scores, inner_audit=inner_audit, acc=acc, accuracy=accuracy, W0=W0, tau0=tau0,
                timing=timing)


def kind_inventory(resolved, spec, cal, panel, nodes, origins, out):
    t0 = time.perf_counter()
    P = resolved["params"]
    R = int(P["review_period"])
    hmax = int(max(resolved["horizons"]))
    leads = sorted({int(x) for x in P["sensitivity"]["lead_times"]})
    if max(leads) + R - 1 > hmax:
        raise SystemExit(f"horizons must reach the longest protection window {max(leads) + R - 1}")
    if int(resolved["origins"]["spacing"]) != R or resolved["gap"] != 0:
        raise SystemExit("rq3_inventory: origin spacing must equal the review period and gap must be 0")
    origins = [pd.Timestamp(o) for o in origins]
    F = build_forecasts(resolved, P, cal, nodes, origins)
    (ids, eligible, Y, days, day_ix, off, T, lag, pool, cuts, start, sources, fc_records, audit, chosen, inner_scores,
     inner_audit, acc, accuracy, timing) = (F[k] for k in (
        "ids", "eligible", "Y", "days", "day_ix", "off", "T", "lag", "pool", "cuts", "start", "sources", "fc_records",
        "audit", "chosen", "inner_scores", "inner_audit", "acc", "accuracy", "timing"))
    # stockout robustness rule on the simulated days (+ the oracle's look-ahead)
    flags = stockout_flags(Y)
    sim_span = slice(off, off + T + hmax)
    flagged_items = flags[:, sim_span].any(axis=1)
    keep_items = np.where(~flagged_items)[0]
    all_items = np.arange(len(ids))
    # simulation grid
    ts = time.perf_counter()
    settings = [{"shortage_to_holding": float(r), "lead_time": int(L)} for r in P["sensitivity"]["shortage_to_holding"] for L in leads]
    base_key = (float(P["base"]["shortage_to_holding"]), int(P["base"]["lead_time"]))
    rows, comps, base_runs, sim_audit = [], [], None, []
    for st in settings:
        prm = S.Params(holding_cost=float(P["holding_cost"]), shortage_cost=float(P["holding_cost"]) * st["shortage_to_holding"],
                       order_cost=float(P["order_cost"]), lead_time=st["lead_time"], review_period=R,
                       min_order=int(P.get("min_order", 0)), pack_size=int(P.get("pack_size", 1)),
                       target_service=P.get("target_service"), backlog=bool(P.get("backlog", False)))
        W = prm.window
        mu0 = Y[:, off - 27: off + 1].mean(axis=1)       # identical starting stock for every policy (visible at t=0)
        on0 = np.ceil(mu0 * W)
        demand = Y[:, off: off + T]
        runs = {}
        policies = {"fixed_rule": (S.FixedRule(prm, k=float(P["safety_k"])), None),
                    "oracle_perfect_foresight": (S.Oracle(prm, Y[:, off: off + T + hmax]), None)}
        for s in sources:
            policies[f"point|{s}"] = (S.PointPolicy(prm, k=float(P["safety_k"])), s)
            policies[f"quantile|{s}"] = (S.QuantilePolicy(prm), s)
            # POST-HOC, EXPLORATORY (added after the first dev run showed tau = p/(p+h) over-stocks): shortage is
            # charged once per lost unit while holding accrues every period of a review cycle, so p/(p + h*R)
            policies[f"quantile_cycle|{s}"] = (S.QuantilePolicy(prm, tau=prm.shortage_cost / (prm.shortage_cost + prm.holding_cost * R)), s)
        for name, (pol, src) in policies.items():
            info = S.InfoSource(Y, lag, off, fc_records[src] if src else {})
            runs[name] = S.simulate(demand, pol, info.at, prm, on0)
            r = runs[name]
            cons = float(np.abs(on0 + r.received - r.filled - r.on_hand_end).max())
            sim_audit.append({**st, "policy": name, "max_conservation_error_units": cons})
        tag = {"shortage_to_holding": st["shortage_to_holding"], "lead_time": st["lead_time"]}
        for variant, items in (("all", all_items), ("excl_likely_stockouts", keep_items)):
            for name, r in runs.items():
                rows.append(_row({**tag, "variant": variant}, name, r, items))
        is_base = (st["shortage_to_holding"], st["lead_time"]) == base_key
        fpairs = [(f"{p}|{a}", f"{p}|{b}") for p in ("point", "quantile")
                  for a, b in (("ets_ana7", "snaive7"), ("lgbm_tuned", "snaive7"), ("lgbm_tuned", "ets_ana7"))]
        ppairs = [(f"quantile|{s}", f"point|{s}") for s in sources] + [(f"point|{s}", "fixed_rule") for s in sources] + \
                 [(f"quantile|{s}", "fixed_rule") for s in sources]
        lags_dm = int(P.get("dm_lags", 2))
        if is_base:
            base_runs = runs
            for variant, items in (("all", all_items), ("excl_likely_stockouts", keep_items)):
                comps.append(_comparisons(runs, fpairs + ppairs, items, lags_dm, lags_dm + 1, int(P["n_boot"]), int(resolved["seed"]),
                                          {**tag, "variant": variant, "family": f"base_{variant}"}))
        if is_base:
            comps.append(_comparisons(runs, [(f"quantile_cycle|{s}", f"point|{s}") for s in sources] +
                                      [(f"quantile_cycle|{s}", f"quantile|{s}") for s in sources], all_items, lags_dm, lags_dm + 1,
                                      int(P["n_boot"]), int(resolved["seed"]), {**tag, "variant": "all", "family": "posthoc_quantile_cycle"}))
        comps.append(_comparisons(runs, [(f"quantile|{s}", f"point|{s}") for s in sources] +
                                  [(f"quantile_cycle|{s}", f"point|{s}") for s in sources] + fpairs[3:5], all_items, lags_dm,
                                  lags_dm + 1, int(P["n_boot"]), int(resolved["seed"]),
                                  {**tag, "variant": "all", "family": f"sensitivity_r{st['shortage_to_holding']:g}_L{st['lead_time']}"}))
    timing["simulation_grid"] = time.perf_counter() - ts
    metrics = pd.DataFrame(rows)
    comps = pd.concat(comps, ignore_index=True)
    fx = acc.assign(dataset=spec.id)[["dataset", "source", "series", "origin", "window", "y_window", "yhat_window",
                                      "q_tau_window", "tau", "scale_window", "ase_window", "pinball_tau_s"]]
    fx = fx.sort_values(["source", "series", "origin"], kind="mergesort")
    base_tab = metrics[(metrics.shortage_to_holding == base_key[0]) & (metrics.lead_time == base_key[1]) & (metrics.variant == "all")]
    results = {"kind": "rq3_inventory", "caveat": CAVEAT, "series": len(ids), "series_eligible": len(eligible),
               "decision_origins": [str(o.date()) for o in origins], "simulated_periods": T,
               "simulated_days": [str(days[off].date()), str(days[off + T - 1].date())],
               "forecast_cutoffs": [str(cuts[0].date()), str(cuts[-1].date()), len(cuts)], "train_start": str(start.date()),
               "data_lag_periods": lag, "error_pool": pool, "error_pool_audit": audit,
               "lgbm_chosen": chosen, "lgbm_inner_scores": inner_scores, "lgbm_inner_audit": inner_audit,
               "accuracy_window": [{k: rq2._f(v) for k, v in r.items()} for r in accuracy.to_dict("records")],
               "stockout_rule": {"run_zero_days": 7, "min_trailing_rate": 1.0, "trailing_days": 28,
                                 "items_flagged": int(flagged_items.sum()), "items_kept": int(len(keep_items))},
               "base": {"shortage_to_holding": base_key[0], "lead_time": base_key[1]},
               "base_table": [{k: rq2._f(v) for k, v in r.items()} for r in base_tab.to_dict("records")],
               "max_conservation_error_units": max(a["max_conservation_error_units"] for a in sim_audit),
               "skipped_sources": P.get("skipped_sources", {}),
               "multiple_testing": "BH (q=0.05) is exploratory on development runs; Holm (alpha=0.05) is the confirmatory "
                                   "correction (PROTOCOL section 6). Both reported per family.",
               "bootstrap": f"moving blocks of {int(P.get('dm_lags', 2)) + 1} consecutive review cycles, all items resampled "
                            "jointly; loss = cost per item per review cycle",
               "stated_inputs": {k: P[k] for k in ("holding_cost", "order_cost", "safety_k", "review_period", "base", "sensitivity")}}
    population = {"series": len(ids), "decision_origins": len(origins), "settings": len(settings), "policies": len(base_runs)}
    rq2._write(out, resolved, fx, metrics, comps, results, [])
    return rq2.OUT, population, {"timing_seconds": {k: round(v, 1) for k, v in {**timing, "total_kind": time.perf_counter() - t0}.items()}}
