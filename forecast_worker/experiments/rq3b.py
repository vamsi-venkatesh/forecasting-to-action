"""RQ3 package P3b kinds: several development windows, shared receiving capacity, active constraints.

  rq3_windows      the P3a forecast x policy matrix in `windows.count` non-overlapping development windows with ONE
                   item set; per-window and pooled costs, spread, ordering checks, ratio x lead-time sensitivity,
                   accuracy/bias/calibration-vs-cost decomposition.
  rq3_capacity     the same matrix under a shared receiving capacity C (+ hard-capped overtime O) at several levels,
                   against the unconstrained run on the same windows.
  rq3_constrained  pack size, minimum order, budget, storage and expediting switched on one at a time and together.

Windows. The LAST window is the harness's origins (so the harness's reserved-period refusal covers it); window k
before it is the same origins moved back k * `windows.spacing_days` days. spacing is a multiple of the review period
(same weekdays) and >= simulated periods + Hmax, so no simulated day or look-ahead target of one window falls inside
another window's simulated days. Items: the P3a rule (item-stores selling since before the training window, seeded
sample of n_series) applied to the EARLIEST window's training start, so every window has the same items.

Stated-input rules (no value is read from the future of a window unless said so):
  D_w        = sum over items of the 28-day mean sales visible at the window's first decision (as the start stock).
  capacity   C = round(level x D_w) units/day; overtime O = round(overtime_fraction x C), overtime_cost per unit.
  pack_i     = max(1, round(pack_days x mu_i)), mu_i the same 28-day mean; minimum order_i = moq_packs x pack_i.
  budget     = quantile `budget_quantile` over reviews of the total units ordered by the forecast-free fixed rule,
               unconstrained, in the same window (unit cost 1). storage = quantile `storage_quantile` over reviews of
               that run's gross position right after ordering. THESE TWO USE THE WINDOW'S OWN DEMAND PATH THROUGH THE
               REFERENCE RUN: they are simulation inputs (the same limit for every policy), not information any policy
               uses; chosen so the limits bind for a forecast-free reference about half the time.
  expediting = simulate.Expediting on every deployable policy (forecast path if it has one, else trailing mean),
               expedite lead time and premium per unit as stated. The oracle is never expedited.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import pandas as pd

from . import rq2
from . import rq3
from . import significance as SG
from . import simulate as S

PRIMARY = ["fixed_rule", "point|snaive7", "point|ets_ana7", "point|lgbm_tuned", "quantile|snaive7", "quantile|ets_ana7",
           "quantile|lgbm_tuned"]


# ------------------------------------------------------------------------------------------------ windows + items
def dev_windows(origins, n: int, spacing: int, R: int, hmax: int) -> list[list[pd.Timestamp]]:
    """Oldest first; the last one is `origins` itself."""
    origins = [pd.Timestamp(o) for o in origins]
    T = len(origins) * R
    if spacing % R:
        raise SystemExit("windows.spacing_days must be a multiple of the review period")
    if spacing < T + hmax:
        raise SystemExit(f"windows.spacing_days {spacing} < simulated periods + Hmax {T + hmax}: windows would overlap")
    return [[o - pd.Timedelta(days=spacing * k) for o in origins] for k in range(n - 1, -1, -1)]


def train_start(first_origin, hmax: int, pool: int, train_days: int) -> pd.Timestamp:
    """The same training start as rq3.build_forecasts."""
    return pd.Timestamp(first_origin) - pd.Timedelta(days=hmax + pool - 1) - pd.Timedelta(days=train_days)


def common_ids(nodes, windows, P, hmax: int, seed: int) -> tuple[list, int]:
    start = train_start(windows[0][0], hmax, int(P["pool"]), int(P["train_days"]))
    first = nodes.groupby("unique_id")["ds"].min()
    eligible = sorted(first[first <= start].index)
    return sorted(random.Random(seed).sample(eligible, min(int(P["n_series"]), len(eligible)))), len(eligible)


def _prep(resolved, cal, nodes, origins):
    P = resolved["params"]
    R, hmax = int(P["review_period"]), int(max(resolved["horizons"]))
    leads = sorted({int(x) for x in P.get("sensitivity", {}).get("lead_times", [P["base"]["lead_time"]])} | {int(P["base"]["lead_time"])})
    if max(leads) + R - 1 > hmax:
        raise SystemExit(f"horizons must reach the longest protection window {max(leads) + R - 1}")
    if int(resolved["origins"]["spacing"]) != R or resolved["gap"] != 0:
        raise SystemExit("rq3: origin spacing must equal the review period and gap must be 0")
    wins = dev_windows(origins, int(P["windows"]["count"]), int(P["windows"]["spacing_days"]), R, hmax)
    ids, n_eligible = common_ids(nodes, wins, P, hmax, int(resolved["seed"]))
    Fs, timing = [], {}
    for k, w in enumerate(wins):
        t = time.perf_counter()
        Fs.append(rq3.build_forecasts(resolved, P, cal, nodes, w, ids=ids))
        timing[f"forecasts_w{k + 1}"] = time.perf_counter() - t
    return P, wins, ids, n_eligible, Fs, timing


def _wlabel(F) -> dict:
    d = F["days"]
    return {"sim_start": str(d[F["off"]].date()), "sim_end": str(d[F["off"] + F["T"] - 1].date())}


# ------------------------------------------------------------------------------------------------ simulation
def params(P, ratio: float, L: int, **extra) -> S.Params:
    return S.Params(holding_cost=float(P["holding_cost"]), shortage_cost=float(P["holding_cost"]) * float(ratio),
                    order_cost=float(P["order_cost"]), lead_time=int(L), review_period=int(P["review_period"]),
                    min_order=extra.pop("min_order", int(P.get("min_order", 0))),
                    pack_size=extra.pop("pack_size", int(P.get("pack_size", 1))),
                    target_service=P.get("target_service"), backlog=bool(P.get("backlog", False)), **extra)


def mu_visible(F) -> np.ndarray:
    """28-day mean sales per item visible at the window's first decision (also sets the start stock)."""
    off = F["off"]
    return F["Y"][:, off - 27: off + 1].mean(axis=1)


def run_window(F, prm: S.Params, P, expedite: bool = False) -> dict:
    """Every policy of P3a (fixed, point, quantile, post-hoc quantile_cycle, oracle) on one window, same start stock and
    demand path for all. expedite: the stated expediting rule on top of every deployable policy."""
    Y, off, T, hmax, lag, R = F["Y"], F["off"], F["T"], F["hmax"], F["lag"], prm.review_period
    on0 = np.ceil(mu_visible(F) * prm.window)
    demand = Y[:, off: off + T]
    pols = {"fixed_rule": (S.FixedRule(prm, k=float(P["safety_k"])), None)}
    for s in F["sources"]:
        pols[f"point|{s}"] = (S.PointPolicy(prm, k=float(P["safety_k"])), s)
        pols[f"quantile|{s}"] = (S.QuantilePolicy(prm), s)
        pols[f"quantile_cycle|{s}"] = (S.QuantilePolicy(prm, tau=prm.shortage_cost / (prm.shortage_cost + prm.holding_cost * R)), s)
    if expedite:
        pols = {k: (S.Expediting(p, prm, use_forecast=s is not None), s) for k, (p, s) in pols.items()}
    pols["oracle_perfect_foresight"] = (S.Oracle(prm, Y[:, off: off + T + hmax]), None)
    runs = {}
    for name, (pol, src) in pols.items():
        info = S.InfoSource(Y, lag, off, F["fc_records"][src] if src else {})
        r = runs[name] = S.simulate(demand, pol, info.at, prm, on0)
        # units: start stock + shelved units = sold + end stock; dock arrivals = shelved + still deferred; demand = sold + lost
        r.conservation_error = float(max(np.abs(on0 + r.received - r.filled - r.on_hand_end).max(),
                                         np.abs(r.arrived - r.received - r.deferred_end).max(),
                                         np.abs(r.demand - r.filled - r.lost).max() if not prm.backlog else 0.0))
    return runs


def row(tag: dict, name: str, r: S.Result) -> dict:
    tot = {c: float(v.sum()) for c, v in r.costs.items()}
    d = float(r.demand.sum())
    out = {**tag, "policy": name, "items": int(len(r.demand)), "total_cost": sum(tot.values()),
           **{f"{c}_cost": tot.get(c, 0.0) for c in S.COSTS + ("overtime", "dock_holding")},
           "demand_units": d, "shortage_units": float(r.short.sum()), "fill_rate": float(r.filled.sum() / d) if d else math.nan,
           "cycle_service_level": float(r.cycle_service.mean()), "avg_inventory_units": float(r.avg_inventory.sum()),
           "ordered_units": float(r.ordered.sum()),
           "units_cut_budget": r.cuts["budget_cut"], "units_cut_storage": r.cuts["storage_cut"],
           "units_added_pack_moq": r.cuts["pack_moq_added"], "units_expedited": r.cuts["expedited"],
           "budget_binding_reviews": r.cuts["budget_binding_reviews"], "storage_binding_reviews": r.cuts["storage_binding_reviews"],
           "violations_storage_periods": r.violations["storage_periods"], "violations_budget_reviews": r.violations["budget_reviews"],
           "violations_negative_stock": r.violations["negative_stock"],
           "max_conservation_error_units": float(getattr(r, "conservation_error", math.nan))}
    cap = r.capacity
    C = r.params["receive_capacity"]
    out.update({"regular_units": float((cap["utilization"] * C).sum()) if cap else float(r.received.sum()),
                "overtime_units": float(cap["overtime_units"].sum()) if cap else 0.0,
                "deferred_unit_days": float(cap["deferred_units"].sum()) if cap else 0.0,
                "max_deferred_units": float(cap["deferred_units"].max()) if cap else 0.0,
                "deferred_end_units": float(r.deferred_end.sum()),
                "capacity_shortage_units": float(cap["capacity_shortage_units"].sum()) if cap else 0.0,
                "days_at_full_regular_capacity": int((cap["utilization"] >= 1 - 1e-12).sum()) if cap else 0,
                "violations_capacity_periods": int(r.violations.get("capacity_periods", 0))})
    return out


# ------------------------------------------------------------------------------------------------ comparisons
def pooled_comparisons(runs_by_w: list[dict], pairs: list, P, seed: int, tag: dict) -> pd.DataFrame:
    """Paired cost differences over ALL windows: loss = cost per item per review cycle, origin index = window-major
    cycle index; DM-HLN + moving-block bootstrap (blocks may span a window boundary), BH and Holm over the family."""
    lags = int(P.get("dm_lags", 2))
    rows = []
    for i, (a, b) in enumerate(pairs):
        frames = []
        for m in (a, b):
            for w, runs in enumerate(runs_by_w):
                cc = runs[m].cycle_costs
                c_idx, s_idx = np.meshgrid(np.arange(cc.shape[0]) + w * cc.shape[0], np.arange(cc.shape[1]), indexing="ij")
                frames.append(pd.DataFrame({"method": m, "origin": c_idx.ravel(), "series": s_idx.ravel(), "cost": cc.ravel()}))
        r = SG.compare(pd.concat(frames, ignore_index=True), a, b, "cost", lags=lags, block=lags + 1, n_boot=int(P["n_boot"]), seed=seed + i)
        ta = float(sum(runs[a].total().sum() for runs in runs_by_w))
        tb = float(sum(runs[b].total().sum() for runs in runs_by_w))
        rows.append({**tag, **r, "total_a": ta, "total_b": tb, "total_diff": ta - tb, "windows": len(runs_by_w),
                     "ci_total_lo": r.get("ci_lo", math.nan) * r.get("n", 0), "ci_total_hi": r.get("ci_hi", math.nan) * r.get("n", 0)})
    comps = pd.DataFrame(rows)
    rej, adj = SG.benjamini_hochberg(comps["dm_p"].to_numpy(float), 0.05)
    hrej, hadj = SG.holm(comps["dm_p"].to_numpy(float), 0.05)
    comps["dm_p_bh"], comps["bh_reject_exploratory"] = adj, rej
    comps["dm_p_holm"], comps["holm_reject_confirmatory"] = hadj, hrej
    comps["verdict_bh"] = [SG.verdict(r.ci_lo, r.ci_hi, bool(x), r.a, r.b) for r, x in zip(comps.itertuples(), rej)]
    comps["verdict_holm"] = [SG.verdict(r.ci_lo, r.ci_hi, bool(x), r.a, r.b) for r, x in zip(comps.itertuples(), hrej)]
    comps["family_size"] = len(comps)
    return comps


def base_pairs(sources) -> list:
    f = [(f"{p}|{a}", f"{p}|{b}") for p in ("point", "quantile")
         for a, b in (("ets_ana7", "snaive7"), ("lgbm_tuned", "snaive7"), ("lgbm_tuned", "ets_ana7"))]
    return f + [(f"quantile|{s}", f"point|{s}") for s in sources] + [(f"point|{s}", "fixed_rule") for s in sources] + \
        [(f"quantile|{s}", "fixed_rule") for s in sources]


def ordering_checks(tot: dict) -> dict:
    """The P3a base-setting orderings (RESULTS_RQ3_DEV.md), true/false in one window's totals."""
    src = ("snaive7", "ets_ana7", "lgbm_tuned")
    return {"point_lgbm_lt_ets_lt_snaive": tot["point|lgbm_tuned"] < tot["point|ets_ana7"] < tot["point|snaive7"],
            "quantile_lgbm_lt_ets_lt_snaive": tot["quantile|lgbm_tuned"] < tot["quantile|ets_ana7"] < tot["quantile|snaive7"],
            "point_lt_quantile_every_source": all(tot[f"point|{s}"] < tot[f"quantile|{s}"] for s in src),
            "every_point_lt_fixed_rule": all(tot[f"point|{s}"] < tot["fixed_rule"] for s in src),
            "quantile_snaive_gt_fixed_rule": tot["quantile|snaive7"] > tot["fixed_rule"],
            "cheapest_deployable": min((k for k in tot if k != "oracle_perfect_foresight"), key=tot.get)}


def _spread(metrics: pd.DataFrame, keys: list) -> pd.DataFrame:
    g = metrics.groupby(keys + ["policy"], sort=False)["total_cost"]
    return g.agg(pooled="sum", mean="mean", sd="std", min="min", max="max").reset_index()


def _acc_frames(Fs, spec_id):
    parts = []
    for k, F in enumerate(Fs):
        parts.append(F["acc"].assign(dataset=spec_id, window=f"w{k + 1}"))
    fx = pd.concat(parts, ignore_index=True)[["dataset", "window", "source", "series", "origin", "y_window",
                                              "yhat_window", "q_tau_window", "tau", "scale_window", "ase_window", "sb_window",
                                              "pinball_tau_s", "covered_le_q"]]
    return fx.sort_values(["window", "source", "series", "origin"], kind="mergesort").reset_index(drop=True)


def _common_results(kind, P, wins, ids, n_eligible, Fs):
    return {"kind": kind, "caveat": rq3.CAVEAT, "series": len(ids), "series_eligible_in_earliest_window": n_eligible,
            "item_rule": "P3a rule (selling since before the training window, random.Random(seed).sample) applied to the "
                         "earliest window's training start; the same items in every window",
            "windows": [{"window": f"w{k + 1}", "decision_origins": [str(o.date()) for o in w], **_wlabel(F),
                         "forecast_cutoffs": [str(F["cuts"][0].date()), str(F["cuts"][-1].date()), len(F["cuts"])],
                         "train_start": str(F["start"].date()), "lgbm_chosen": F["chosen"],
                         "last_target": str((w[-1] + pd.Timedelta(days=F["hmax"])).date())}
                        for k, (w, F) in enumerate(zip(wins, Fs))],
            "window_spacing_days": int(P["windows"]["spacing_days"]),
            "stated_inputs": {k: P[k] for k in ("holding_cost", "order_cost", "safety_k", "review_period", "base") if k in P}}


def _finish(out, resolved, spec, Fs, metrics, comps, results, t0, timing, population, extra_files=()):
    fx = _acc_frames(Fs, spec.id)
    rq2._write(out, resolved, fx, metrics, comps, results, [])
    for name, frame in extra_files:
        frame.to_csv(out / name, index=False, float_format="%.10g", lineterminator="\n")
    timing["total_kind"] = time.perf_counter() - t0
    return rq2.OUT + [n for n, _ in extra_files], population, {"timing_seconds": {k: round(v, 1) for k, v in timing.items()}}


# ------------------------------------------------------------------------------------------------ kinds
def kind_windows(resolved, spec, cal, panel, nodes, origins, out):
    t0 = time.perf_counter()
    P, wins, ids, n_el, Fs, timing = _prep(resolved, cal, nodes, origins)
    base = (float(P["base"]["shortage_to_holding"]), int(P["base"]["lead_time"]))
    settings = [(float(r), int(L)) for r in P["sensitivity"]["shortage_to_holding"] for L in P["sensitivity"]["lead_times"]]
    ts = time.perf_counter()
    rows, by_setting = [], {}
    for st in settings:
        by_setting[st] = []
        for k, F in enumerate(Fs):
            runs = run_window(F, params(P, *st), P)
            by_setting[st].append(runs)
            rows += [row({"window": f"w{k + 1}", "shortage_to_holding": st[0], "lead_time": st[1]}, n, r) for n, r in runs.items()]
    metrics = pd.DataFrame(rows)
    seed = int(resolved["seed"])
    src = Fs[0]["sources"]
    comps = [pooled_comparisons(by_setting[base], base_pairs(src), P, seed, {"family": "pooled_base", "shortage_to_holding": base[0], "lead_time": base[1]}),
             pooled_comparisons(by_setting[base], [(f"quantile_cycle|{s}", f"point|{s}") for s in src], P, seed,
                                {"family": "pooled_posthoc_quantile_cycle", "shortage_to_holding": base[0], "lead_time": base[1]})]
    for k in range(len(Fs)):
        comps.append(pooled_comparisons([by_setting[base][k]], base_pairs(src), P, seed,
                                        {"family": f"w{k + 1}_base", "shortage_to_holding": base[0], "lead_time": base[1]}))
    for st in settings:
        if st != base:
            comps.append(pooled_comparisons(by_setting[st], [(f"quantile|{s}", f"point|{s}") for s in src] +
                                            [("point|lgbm_tuned", "point|ets_ana7"), ("quantile|lgbm_tuned", "quantile|ets_ana7")], P, seed,
                                            {"family": f"pooled_sensitivity_r{st[0]:g}_L{st[1]}", "shortage_to_holding": st[0], "lead_time": st[1]}))
    comps = pd.concat(comps, ignore_index=True)
    timing["simulation_and_comparisons"] = time.perf_counter() - ts
    bm = metrics[(metrics.shortage_to_holding == base[0]) & (metrics.lead_time == base[1])]
    checks = {f"w{k + 1}": ordering_checks(dict(zip(g.policy, g.total_cost))) for k, (_, g) in enumerate(bm.groupby("window", sort=True))}
    spread = _spread(metrics, ["shortage_to_holding", "lead_time"])
    # decomposition: accuracy / bias / calibration of each source next to the cost of the policies that use it
    dec = []
    for k, F in enumerate(Fs + [None]):
        w = f"w{k + 1}" if F is not None else "pooled"
        acc = F["acc"] if F is not None else pd.concat([f["acc"] for f in Fs])
        acc = acc.replace([np.inf, -np.inf], np.nan)
        part = bm if F is None else bm[bm.window == w]
        tot = part.groupby("policy")["total_cost"].sum()
        for s in src:
            a = acc[acc.source == s]
            dec.append({"window": w, "source": s, "points": int(len(a)), "mase_window": a.ase_window.mean(),
                        "scaled_bias_window": a.sb_window.mean(), "share_le_q_tau": a.covered_le_q.mean(),
                        "pinball_tau_scaled": a.pinball_tau_s.mean(), "tau": float(a.tau.iloc[0]),
                        # unit-weighted (high-volume items count more, as they do in cost)
                        "unit_bias": float((a.yhat_window - a.y_window).sum() / a.y_window.sum()),
                        "wape": float((a.yhat_window - a.y_window).abs().sum() / a.y_window.sum()),
                        "q_tau_over_actual_units": float(a.q_tau_window.sum() / a.y_window.sum()),
                        "oracle_cost": float(tot["oracle_perfect_foresight"]),
                        **{f"{p}_cost": float(tot[f"{p}|{s}"]) for p in ("point", "quantile", "quantile_cycle")},
                        **{f"{p}_gap_to_oracle": float(tot[f"{p}|{s}"] - tot["oracle_perfect_foresight"]) for p in ("point", "quantile", "quantile_cycle")},
                        **{f"{p}_cost_over_oracle": float(tot[f"{p}|{s}"] / tot["oracle_perfect_foresight"]) for p in ("point", "quantile", "quantile_cycle")}})
    dec = pd.DataFrame(dec)
    cells = dec[dec.window != "pooled"]
    corr = {}
    for p in ("point", "quantile", "quantile_cycle"):
        y = cells[f"{p}_cost_over_oracle"]
        corr[p] = {"spearman_vs_mase_window": float(y.corr(cells.mase_window, method="spearman")),
                   "spearman_vs_unit_bias": float(y.corr(cells.unit_bias, method="spearman")),
                   "spearman_vs_wape": float(y.corr(cells.wape, method="spearman")),
                   "spearman_vs_q_tau_over_actual_units": float(y.corr(cells.q_tau_over_actual_units, method="spearman")),
                   "spearman_vs_scaled_bias_window": float(y.corr(cells.scaled_bias_window, method="spearman")),
                   "spearman_vs_share_le_q_tau_minus_tau": float(y.corr(cells.share_le_q_tau - cells.tau, method="spearman")),
                   "spearman_vs_pinball_tau_scaled": float(y.corr(cells.pinball_tau_scaled, method="spearman")),
                   "cells": int(len(cells))}
    results = {**_common_results("rq3_windows", P, wins, ids, n_el, Fs), "base": {"shortage_to_holding": base[0], "lead_time": base[1]},
               "ordering_checks_base": checks,
               "pooled_base": [{k: rq2._f(v) for k, v in r.items()} for r in spread[(spread.shortage_to_holding == base[0]) & (spread.lead_time == base[1])].to_dict("records")],
               "decomposition_rank_correlations_descriptive": corr,
               "decomposition_note": "descriptive: 12 window x source cells, cost divided by the same window's oracle cost; "
                                     "a rank correlation over 12 cells is not evidence of a cause",
               "max_conservation_error_units": float(metrics.max_conservation_error_units.max()),
               "sensitivity": P["sensitivity"]}
    population = {"series": len(ids), "windows": len(Fs), "decision_origins_per_window": len(wins[0]), "settings": len(settings),
                  "policies": int(metrics.policy.nunique())}
    return _finish(out, resolved, spec, Fs, metrics, comps, results, t0, timing, population,
                   [("decomposition.csv", dec), ("spread.csv", spread)])


def capacity_levels(F, cfg: dict) -> list[dict]:
    D = float(mu_visible(F).sum())
    out = []
    for lv in cfg["levels"]:
        C = float(round(float(lv) * D))
        out.append({"level": float(lv), "D_units_per_day": D, "receive_capacity": C,
                    "overtime_capacity": float(round(float(cfg["overtime_fraction"]) * C)), "overtime_cost": float(cfg["overtime_cost"])})
    return out


def kind_capacity(resolved, spec, cal, panel, nodes, origins, out):
    t0 = time.perf_counter()
    P, wins, ids, n_el, Fs, timing = _prep(resolved, cal, nodes, origins)
    cfg = P["capacity"]
    ratio, L = float(P["base"]["shortage_to_holding"]), int(P["base"]["lead_time"])
    ts = time.perf_counter()
    rows, by_level, used = [], {"none": []}, []
    for k, F in enumerate(Fs):
        runs = run_window(F, params(P, ratio, L), P)
        by_level["none"].append(runs)
        rows += [row({"window": f"w{k + 1}", "capacity_level": "none", "receive_capacity": None, "overtime_capacity": None}, n, r) for n, r in runs.items()]
        for c in capacity_levels(F, cfg):
            lab = f"{c['level']:g}"
            runs = run_window(F, params(P, ratio, L, receive_capacity=c["receive_capacity"], overtime_capacity=c["overtime_capacity"],
                                        overtime_cost=c["overtime_cost"]), P)
            by_level.setdefault(lab, []).append(runs)
            used.append({"window": f"w{k + 1}", **c})
            rows += [row({"window": f"w{k + 1}", "capacity_level": lab, "receive_capacity": c["receive_capacity"],
                          "overtime_capacity": c["overtime_capacity"]}, n, r) for n, r in runs.items()]
    metrics = pd.DataFrame(rows)
    seed, src = int(resolved["seed"]), Fs[0]["sources"]
    blab = f"{float(cfg['base_level']):g}"
    names = list(by_level["none"][0])
    # capacity vs unconstrained, same policy: merge the two settings into one run dict per window
    merged = [{**{f"cap{blab}:{n}": r for n, r in a.items()}, **{f"none:{n}": r for n, r in b.items()}}
              for a, b in zip(by_level[blab], by_level["none"])]
    comps = [pooled_comparisons(merged, [(f"cap{blab}:{n}", f"none:{n}") for n in names if n != "oracle_perfect_foresight"], P, seed,
                                {"family": f"pooled_capacity{blab}_vs_none"}),
             pooled_comparisons(by_level[blab], base_pairs(src), P, seed, {"family": f"pooled_base_pairs_at_capacity{blab}"})]
    comps = pd.concat(comps, ignore_index=True)
    timing["simulation_and_comparisons"] = time.perf_counter() - ts
    spread = _spread(metrics, ["capacity_level"])
    results = {**_common_results("rq3_capacity", P, wins, ids, n_el, Fs), "capacity_rule": cfg, "capacity_used": used,
               "base_level": float(cfg["base_level"]),
               "ordering_checks_by_level": {lab: {f"w{k + 1}": ordering_checks({n: float(r.total().sum()) for n, r in runs.items()})
                                                 for k, runs in enumerate(lst)} for lab, lst in by_level.items()},
               "violations_capacity_periods": int(metrics.violations_capacity_periods.sum()),
               "max_conservation_error_units": float(metrics.max_conservation_error_units.max())}
    population = {"series": len(ids), "windows": len(Fs), "levels": len(by_level), "policies": len(names)}
    return _finish(out, resolved, spec, Fs, metrics, comps, results, t0, timing, population, [("spread.csv", spread)])


def constraint_values(F, runs_free: dict, P, cfg: dict) -> dict:
    mu = mu_visible(F)
    pack = np.maximum(1, np.round(float(cfg["pack_days"]) * mu)).astype(int)
    ref = runs_free["fixed_rule"]
    orders = np.array([o.sum() for _, o in ref.decisions])
    return {"pack_size": tuple(int(x) for x in pack), "min_order": tuple(int(x) * int(cfg["moq_packs"]) for x in pack),
            "budget_per_review": float(np.quantile(orders, float(cfg["budget_quantile"]), method="inverted_cdf")),
            "storage_capacity": float(np.quantile(ref.review_gross, float(cfg["storage_quantile"]), method="inverted_cdf")),
            "expedite_lead_time": int(cfg["expedite_lead_time"]), "expedite_premium": float(cfg["expedite_premium"])}


SCENARIOS = {"none": (), "pack_moq": ("pack_size", "min_order"), "budget": ("budget_per_review",), "storage": ("storage_capacity",),
             "expedite": ("expedite_lead_time", "expedite_premium"),
             "all": ("pack_size", "min_order", "budget_per_review", "storage_capacity", "expedite_lead_time", "expedite_premium")}


def kind_constrained(resolved, spec, cal, panel, nodes, origins, out):
    t0 = time.perf_counter()
    P, wins, ids, n_el, Fs, timing = _prep(resolved, cal, nodes, origins)
    cfg = P["constraints"]
    ratio, L = float(P["base"]["shortage_to_holding"]), int(P["base"]["lead_time"])
    ts = time.perf_counter()
    rows, by_sc, used = [], {s: [] for s in SCENARIOS}, []
    for k, F in enumerate(Fs):
        free = run_window(F, params(P, ratio, L), P)
        vals = constraint_values(F, free, P, cfg)
        mu = mu_visible(F)
        used.append({"window": f"w{k + 1}", "budget_per_review": vals["budget_per_review"], "storage_capacity": vals["storage_capacity"],
                     "D_units_per_day": float(mu.sum()), "budget_over_weekly_D": vals["budget_per_review"] / (float(mu.sum()) * int(P["review_period"])),
                     "storage_over_D": vals["storage_capacity"] / float(mu.sum()),
                     "pack_size_median": float(np.median(vals["pack_size"])), "pack_size_max": int(max(vals["pack_size"])),
                     "items_pack_gt_1": int(sum(p > 1 for p in vals["pack_size"])),
                     "min_order_median": float(np.median(vals["min_order"])),
                     "expedite_lead_time": vals["expedite_lead_time"], "expedite_premium": vals["expedite_premium"]})
        for sc, keys in SCENARIOS.items():
            runs = free if sc == "none" else run_window(F, params(P, ratio, L, **{x: vals[x] for x in keys}), P,
                                                        expedite="expedite_lead_time" in keys)
            by_sc[sc].append(runs)
            rows += [row({"window": f"w{k + 1}", "scenario": sc}, n, r) for n, r in runs.items()]
    metrics = pd.DataFrame(rows)
    seed, src = int(resolved["seed"]), Fs[0]["sources"]
    names = list(by_sc["none"][0])
    merged = [{**{f"all:{n}": r for n, r in a.items()}, **{f"none:{n}": r for n, r in b.items()}} for a, b in zip(by_sc["all"], by_sc["none"])]
    comps = pd.concat([pooled_comparisons(merged, [(f"all:{n}", f"none:{n}") for n in names if n != "oracle_perfect_foresight"], P, seed,
                                          {"family": "pooled_all_constraints_vs_none"}),
                       pooled_comparisons(by_sc["all"], base_pairs(src), P, seed, {"family": "pooled_base_pairs_all_constraints"})],
                      ignore_index=True)
    timing["simulation_and_comparisons"] = time.perf_counter() - ts
    spread = _spread(metrics, ["scenario"])
    results = {**_common_results("rq3_constrained", P, wins, ids, n_el, Fs), "constraint_rule": cfg, "constraint_values": used,
               "scenarios": {k: list(v) for k, v in SCENARIOS.items()},
               "ordering_checks_by_scenario": {sc: {f"w{k + 1}": ordering_checks({n: float(r.total().sum()) for n, r in runs.items()})
                                                    for k, runs in enumerate(lst)} for sc, lst in by_sc.items()},
               "violations": {c: int(metrics[c].sum()) for c in ("violations_storage_periods", "violations_budget_reviews", "violations_negative_stock")},
               "max_conservation_error_units": float(metrics.max_conservation_error_units.max())}
    population = {"series": len(ids), "windows": len(Fs), "scenarios": len(SCENARIOS), "policies": len(names)}
    return _finish(out, resolved, spec, Fs, metrics, comps, results, t0, timing, population, [("spread.csv", spread)])


KINDS = {"rq3_windows": kind_windows, "rq3_capacity": kind_capacity, "rq3_constrained": kind_constrained}
