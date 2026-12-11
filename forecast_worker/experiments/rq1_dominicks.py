"""P11 Part A: known-answer check on Dominick's store data with prices and deals (PROTOCOL.md section 16.1-16.3).

    python -m forecast_worker.experiments.rq1_dominicks run forecast_worker/experiments/configs/rq1_dominicks.json

Data (16.1, dominicks_data): six categories; OK = 0 rows dropped; units = MOVE; unit price = PRICE / QTY, cleaned;
deal = SALE in B/C/S. Weeks are Dominick's week numbers; week w starts 1989-09-14 + 7 (w - 1). Training starts with
the first week that starts in September 1992 (156). Targets: the 48 weeks from the first week that starts in December
1995 (326 .. 373), six windows of 8; window k is forecast from origin O_k = 325 + 8 k (the week before it), h = 1..8.
Series: per category, among item-stores with a valid row in >= 80 % of the training weeks 156 .. 325, the 300 with the
most units there. A week without a valid row is missing (NaN), never zero; such targets are not scored.

Features of one forecast row (origin week t, target week w = t + h), encoding fixed before any run:
  H        units at t, t-1, t-2, t-3, t-7, t-12; mean units over the last 4, 13 and 52 weeks to t (missing weeks
           skipped); units at w - 52 (<= t since h <= 8); ISO week of year of w. Every unit value is divided by
           the item-store's mean units over the training weeks 156 .. 325 (known at every origin); so is the target,
           and the forecast is multiplied back.
  plan     price_ratio = unit price / the item-store's highest unit price over the 12 weeks up to that week; deal,
           deal_B, deal_C, deal_S. A week without a valid row: price = the store's last good price, deal codes NaN.
  H+P      H + plan of the target week w (the retailer's own plan, taken as known at the forecast date).
  H+P_last H + plan of the origin week t (last known values; a separate model trained the same way).
  H+P~shift26  H + the plan of week w - 26 in place of week w.
  H+P~exch{s}  H + the plan of week w of another item at the same store: per store, the store's selected series
               are shuffled (seed s) and each takes the plan of the next one in the shuffled order (no series keeps
               its own when a store has >= 2 series).
Model: direct pooled LightGBM (evaluate.LGBM_PARAMS + one of the four param sets of rq2_inner_validation), one model
per category x window x variant x horizon, trained on every origin t >= 156 with t + h <= O_k and a valid target.
Inner validation: the same rows with target week <= O_k - 8 fit, target weeks O_k - 7 .. O_k scored by mean
|y - yhat| / s_m; the lowest is refitted on all rows.
Robustness readings (PROTOCOL 16.5, added after the Part A result; config `mode: robustness`), all read at the
target week w, each a separate model trained the same way:
  H+D      H + deal, deal_B, deal_C, deal_S (no price column).
  H+Pchain H + deal columns + chain_ratio: the median recorded unit price (PRICE / QTY of valid rows, before any
           cleaning, so that no rule reads the own store) of the same item at the OTHER stores in week w, at least 3
           of them, divided by the highest such chain price over the 12 weeks up to w; a week with fewer than 3
           other stores takes the last known chain share. The store's own price and units never enter it.
  H+Pcut   H + deal columns + price_cut = 1 if the own price_ratio <= 0.95 (at least 5 % below regular), else 0.
  Diagnostic: per item-store week, `inbetween` = 1 if the own recorded unit price (rounded to the cent) is not one
  of the two most frequent recorded prices of that item-store in weeks w-6 .. w+6 (ties: the higher price first);
  NaN when no price is recorded in w. A diagnostic only (it reads later weeks); no forecast uses it.
  Part B input: every model of horizon 2 also issues forecasts at the weekly origins O_k .. O_k + 7 (the window's
  model, features at the issue week) into forecasts_h2_weekly.parquet.
References: seasonal naive (52), naive, ETS (statsforecast AutoETS season 1, the product wrapper `models._sf`), each
on the item-store history 156 .. O_k with missing weeks filled by the last valid week (deviation: the wrappers need
a gap-free series).
Scales per window (training weeks 156 .. O_k, pairs of valid weeks only): s_m = mean |y_t - y_(t-52)|,
s2 = mean (y_t - y_(t-1))^2. ae_s = |y - yhat| / s_m; sse = (y - yhat)^2 / s2; RMSSE = mean over series of
sqrt(mean sse).
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import dominicks_data as DD
from . import significance as SG

PLAN = ["price_ratio", "deal", "deal_B", "deal_C", "deal_S"]
DEAL = ["deal", "deal_B", "deal_C", "deal_S"]
ROBUST_COLS = {"H+D": DEAL, "H+Pchain": ["chain_ratio"] + DEAL, "H+Pcut": ["price_cut"] + DEAL}
LAGS = (0, 1, 2, 3, 7, 12)            # units at t - k
ROLLS = (4, 13, 52)
H_COLS = [f"y_t{'-' + str(k) if k else ''}" for k in LAGS] + [f"mean{n}" for n in ROLLS] + ["y_w-52", "woy"]
REFS = ["seasonal_naive_52", "naive", "ets"]


# ------------------------------------------------------------------------------------------------ panel
def select_series(mv: pd.DataFrame, w0: int, w1: int, n: int, share: float) -> pd.DataFrame:
    tr = mv[(mv.week >= w0) & (mv.week <= w1)]
    g = tr.groupby(["upc", "store"]).agg(valid=("move", "size"), units=("move", "sum")).reset_index()
    need = share * (w1 - w0 + 1)
    g = g[g.valid >= need].sort_values(["units", "upc", "store"], ascending=[False, True, True], kind="mergesort")
    return g.head(n).reset_index(drop=True)


def build_panel(mv: pd.DataFrame, keep: pd.DataFrame, cat: str, w0: int, w_end: int, reg_weeks: int) -> dict:
    """Matrices series x weeks (w0 .. w_end): Y (units, NaN = no valid row) and the plan columns."""
    ids = [f"{cat}_{u}_{s}" for u, s in zip(keep.upc, keep.store)]
    weeks = np.arange(w0, w_end + 1)
    sub = mv.merge(keep[["upc", "store"]], on=["upc", "store"])
    sub = sub[(sub.week >= w0) & (sub.week <= w_end)]
    sub = sub.assign(series=[f"{cat}_{u}_{s}" for u, s in zip(sub.upc, sub.store)])
    def mat(col):
        return sub.pivot(index="series", columns="week", values=col).reindex(index=ids, columns=weeks).to_numpy(float)
    Y = mat("move")
    price = pd.DataFrame(mat("unit_price")).T.ffill().T.to_numpy()        # store's last good price
    regular = pd.DataFrame(price).T.rolling(reg_weeks, min_periods=1).max().T.to_numpy()
    plan = {"price_ratio": price / regular}
    for c in PLAN[1:]:
        plan[c] = mat(c)
    with np.errstate(invalid="ignore"):
        plan["price_cut"] = np.where(np.isfinite(plan["price_ratio"]), (plan["price_ratio"] <= 0.95 + 1e-12).astype(float), np.nan)
    price_rec = mat("unit_price_rec") if "unit_price_rec" in sub.columns else np.full(Y.shape, np.nan)
    chain = chain_price(mv, keep, weeks) if "unit_price_rec" in mv.columns else np.full(Y.shape, np.nan)
    creg = pd.DataFrame(chain).T.rolling(reg_weeks, min_periods=1).max().T.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        share = chain / creg
    plan["chain_ratio"] = pd.DataFrame(share).T.ffill().T.to_numpy()      # last known chain share
    return {"ids": ids, "weeks": weeks, "Y": Y, "plan": plan, "price": price, "price_rec": price_rec, "chain_price": chain,
            "store": keep.store.to_numpy(), "upc": keep.upc.to_numpy()}


def chain_price(mv: pd.DataFrame, keep: pd.DataFrame, weeks: np.ndarray, min_other: int = 3) -> np.ndarray:
    """PROTOCOL 16.5: per selected item-store and week, the median recorded unit price of the same item at the OTHER
    stores (valid rows with a positive price), NaN when fewer than `min_other` other stores have one."""
    out = np.full((len(keep), len(weeks)), np.nan)
    sub = mv[mv.upc.isin(set(keep.upc)) & (mv.week >= weeks[0]) & (mv.week <= weeks[-1])]
    for upc, g in sub.groupby("upc", sort=True):
        M = g.pivot(index="store", columns="week", values="unit_price_rec").reindex(columns=weeks)
        A, stores = M.to_numpy(float), M.index.to_numpy()
        for i in np.flatnonzero(keep.upc.to_numpy() == upc):
            B = A[stores != keep.store.iloc[i]]
            cnt = np.isfinite(B).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(B, axis=0) if len(B) else np.full(len(weeks), np.nan)
            out[i] = np.where(cnt >= min_other, med, np.nan)
    return out


def inbetween(price_rec: np.ndarray, half: int = 6) -> np.ndarray:
    """PROTOCOL 16.5 diagnostic: 1 if the week's recorded price (cents) is not one of the two most frequent recorded
    prices of the series in weeks j-half .. j+half (ties: higher price first), 0 if it is, NaN if none recorded."""
    C = np.round(price_rec * 100)
    S, W = C.shape
    out = np.full((S, W), np.nan)
    for i in range(S):
        row = C[i]
        for j in np.flatnonzero(np.isfinite(row)):
            v = row[max(j - half, 0): j + half + 1]
            v = v[np.isfinite(v)]
            vals, cnt = np.unique(v, return_counts=True)
            order = sorted(range(len(vals)), key=lambda k: (-cnt[k], -vals[k]))[:2]
            out[i, j] = 0.0 if row[j] in set(vals[order]) else 1.0
    return out


def exchange_perm(stores: np.ndarray, seed: int) -> np.ndarray:
    """perm[i] = the series whose plan series i receives: per store a seeded shuffle, each takes the next one."""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(stores))
    for s in np.unique(stores):
        idx = np.flatnonzero(stores == s)
        if len(idx) < 2:
            continue
        order = idx[rng.permutation(len(idx))]
        perm[order] = np.roll(order, -1)
    return perm


def plan_source(variant: str, plan: dict, perm: dict) -> tuple[dict, str]:
    """(plan matrices to read, column rule): rule 'target' = week w, 'origin' = week t, 'shift26' = week w - 26."""
    if variant == "H+P" or variant in ROBUST_COLS:
        return plan, "target"
    if variant == "H+P_last":
        return plan, "origin"
    if variant == "H+P~shift26":
        return plan, "shift26"
    if variant.startswith("H+P~exch"):
        p = perm[int(variant.removeprefix("H+P~exch"))]
        return {k: v[p] for k, v in plan.items()}, "target"
    raise ValueError(variant)


def plan_cols(variant: str) -> list[str]:
    return ROBUST_COLS.get(variant, PLAN)


def features(panel: dict, mu: np.ndarray, origins: np.ndarray, h: int, variant: str, perm: dict) -> np.ndarray:
    """Rows for every series x origin index in `origins` (column indices into panel weeks), target index o + h.
    Returns X (len(origins) * S, features), series-major within each origin block."""
    Y = panel["Y"] / mu[:, None]
    S, W = Y.shape
    ok = np.isfinite(Y)
    csum = np.concatenate([np.zeros((S, 1)), np.cumsum(np.where(ok, Y, 0.0), axis=1)], axis=1)
    ccnt = np.concatenate([np.zeros((S, 1)), np.cumsum(ok, axis=1)], axis=1)
    def at(M, j):
        return M[:, j] if 0 <= j < W else np.full(S, np.nan)
    blocks = []
    starts = pd.DatetimeIndex(DD.week_start(panel["weeks"]))
    src, rule = plan_source(variant, panel["plan"], perm) if variant != "H" else (None, None)
    for o in origins:
        w = o + h
        cols = [at(Y, o - k) for k in LAGS]
        for n in ROLLS:
            a = max(o + 1 - n, 0)
            c = ccnt[:, o + 1] - ccnt[:, a]
            with np.errstate(invalid="ignore", divide="ignore"):
                cols.append(np.where(c > 0, (csum[:, o + 1] - csum[:, a]) / c, np.nan))
        cols.append(at(Y, w - 52))
        cols.append(np.full(S, float(starts[w].isocalendar()[1]) if w < W else np.nan))
        if variant != "H":
            j = {"target": w, "origin": o, "shift26": w - 26}[rule]
            cols += [at(src[c], j) for c in plan_cols(variant)]
        blocks.append(np.column_stack(cols))
    return np.vstack(blocks)


def feature_names(variant: str) -> list[str]:
    if variant == "H":
        return list(H_COLS)
    tag = {"H+P": "w", "H+P_last": "t", **{v: "w" for v in ROBUST_COLS}}.get(variant) or variant.split("~")[1]
    return H_COLS + [f"{c}@{tag}" for c in plan_cols(variant)]


# ------------------------------------------------------------------------------------------------ scales
def scales(Y: np.ndarray, last: int) -> tuple[np.ndarray, np.ndarray]:
    A = Y[:, : last + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s_m = np.nanmean(np.abs(A[:, 52:] - A[:, :-52]), axis=1)
        s2 = np.nanmean((A[:, 1:] - A[:, :-1]) ** 2, axis=1)
    return s_m, s2


# ------------------------------------------------------------------------------------------------ fitting
def _lgbm(params: dict):
    import lightgbm as lgb
    from ..evaluate import LGBM_PARAMS
    return lgb.LGBMRegressor(**{**LGBM_PARAMS, **params})


def _rows(panel, mu, h, variant, perm, o_lo, o_hi, tgt_hi):
    """Training rows: origins o_lo .. o_hi (indices), target index <= tgt_hi, valid target."""
    origins = np.arange(o_lo, o_hi + 1)
    origins = origins[origins + h <= tgt_hi]
    X = features(panel, mu, origins, h, variant, perm)
    y = np.concatenate([panel["Y"][:, o + h] / mu for o in origins])
    tw = np.repeat(origins + h, len(mu))
    sid = np.tile(np.arange(len(mu)), len(origins))
    m = np.isfinite(y)
    return X[m], y[m], tw[m], sid[m]


def fit_unit(args):
    """One category x variant: all windows x horizons, inner selection per model. Returns forecast rows + choices."""
    cat, variant, panel, mu, perm, origins_idx, H, param_sets = args
    out, chosen, weekly = [], [], []
    for k, O in enumerate(origins_idx):
        s_m, _ = scales(panel["Y"], O)
        for h in H:
            X, y, tw, sid = _rows(panel, mu, h, variant, perm, 0, O - h, O)
            fit_m, val_m = tw <= O - 8, tw > O - 8
            scores = {}
            for name, ps in sorted(param_sets.items()):
                mdl = _lgbm(ps).fit(X[fit_m], y[fit_m])
                yh = mdl.predict(X[val_m]) * mu[sid[val_m]]
                yy = y[val_m] * mu[sid[val_m]]
                with np.errstate(invalid="ignore", divide="ignore"):
                    e = np.abs(yy - yh) / s_m[sid[val_m]]
                scores[name] = float(np.nanmean(e[np.isfinite(e)]))
            best = min(sorted(scores), key=lambda n: scores[n])
            mdl = _lgbm(param_sets[best]).fit(X, y)
            Xf = features(panel, mu, np.array([O]), h, variant, perm)
            yhat = mdl.predict(Xf) * mu
            out.append(pd.DataFrame({"series": panel["ids"], "window": k, "origin_week": int(panel["weeks"][O]),
                                     "horizon": h, "week": int(panel["weeks"][O + h]), "method": f"lgbm:{variant}", "yhat": yhat}))
            if h == 2:     # Part B input: the same model issues at the weekly origins O .. O + 7 (features at the issue week)
                W = panel["Y"].shape[1]
                iss = np.array([o for o in range(O, O + 8) if o + h < W])
                yw = mdl.predict(features(panel, mu, iss, h, variant, perm)) * np.tile(mu, len(iss))
                weekly.append(pd.DataFrame({"cat": cat, "series": np.tile(panel["ids"], len(iss)), "window": k,
                                            "issue_week": np.repeat(panel["weeks"][iss], len(mu)).astype(int),
                                            "week": np.repeat(panel["weeks"][iss + h], len(mu)).astype(int),
                                            "method": f"lgbm:{variant}", "yhat": yw}))
            chosen.append({"cat": cat, "variant": variant, "window": k, "horizon": h, "params": best, "inner": scores,
                           "train_rows": int(len(y)), "max_train_target_week": int(panel["weeks"][tw.max()])})
    return pd.concat(out, ignore_index=True), chosen, (pd.concat(weekly, ignore_index=True) if weekly else None)


def references(panel: dict, origins_idx, H) -> pd.DataFrame:
    from statsforecast.models import AutoETS
    from .models import _sf
    class _Cal:
        freq = "W-THU"
    Yf = pd.DataFrame(panel["Y"]).T.ffill().T.to_numpy()
    starts = pd.DatetimeIndex(DD.week_start(panel["weeks"]))
    out = []
    for k, O in enumerate(origins_idx):
        rows = []
        for i, sid in enumerate(panel["ids"]):
            v = Yf[i, : O + 1]
            m = np.isfinite(v)
            rows.append(pd.DataFrame({"unique_id": sid, "ds": starts[: O + 1][m], "y": v[m]}))
        train = pd.concat(rows, ignore_index=True)
        ets = _sf(train, max(H), panel["ids"], AutoETS(season_length=1), _Cal, 1)
        ets = ets.sort_values(["unique_id", "ds"], kind="mergesort")
        ets["h"] = ets.groupby("unique_id").cumcount() + 1
        ets = ets.set_index(["unique_id", "h"]).yhat
        for h in H:
            base = {"series": panel["ids"], "window": k, "origin_week": int(panel["weeks"][O]), "horizon": h, "week": int(panel["weeks"][O + h])}
            out.append(pd.DataFrame({**base, "method": "seasonal_naive_52", "yhat": Yf[:, O + h - 52]}))
            out.append(pd.DataFrame({**base, "method": "naive", "yhat": Yf[:, O]}))
            out.append(pd.DataFrame({**base, "method": "ets", "yhat": ets.reindex(pd.MultiIndex.from_arrays([panel["ids"], [h] * len(panel["ids"])])).to_numpy()}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------ reading
def cell(g: pd.DataFrame) -> dict:
    return {"n": int(len(g)), "series": int(g.series.nunique()), "mase": float(g.ae_s.mean()),
            "rmsse": float(g.groupby("series").sse.mean().pow(0.5).mean())}


def metric_table(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for me, g in fc.groupby("method"):
        rows.append({"method": me, "cat": "pooled", "deal_week": "all", **cell(g)})
        for c, gc in g.groupby("cat"):
            rows.append({"method": me, "cat": c, "deal_week": "all", **cell(gc)})
        for d, gd in g.groupby("deal_week"):
            rows.append({"method": me, "cat": "pooled", "deal_week": str(d), **cell(gd)})
            for c, gc in gd.groupby("cat"):
                rows.append({"method": me, "cat": c, "deal_week": str(d), **cell(gc)})
    m = pd.DataFrame(rows)
    hh = m[m.method == "lgbm:H"].set_index(["cat", "deal_week"])
    idx = pd.MultiIndex.from_arrays([m.cat, m.deal_week])
    m["pct_mase_vs_H"] = 100 * (m.mase.to_numpy() / hh.mase.reindex(idx).to_numpy() - 1)
    m["pct_rmsse_vs_H"] = 100 * (m.rmsse.to_numpy() / hh.rmsse.reindex(idx).to_numpy() - 1)
    return m.sort_values(["cat", "deal_week", "method"], kind="mergesort").reset_index(drop=True)


def compare(fc, a, b, B, seed, filt=None):
    g = fc if not filt else fc.loc[np.logical_and.reduce([fc[k] == v for k, v in filt.items()])]
    r = SG.compare(g.rename(columns={"week": "t"}), a, b, "ae_s", key_t="t", key_i="series", lags=B["lags"],
                   block=B["block"], n_boot=B["n_boot"], seed=seed)
    if r.get("n"):
        r["pct_change"] = 100 * r["mean_diff"] / r["mean_b"]
        r["pct_lo"], r["pct_hi"] = 100 * r["ci_lo"] / r["mean_b"], 100 * r["ci_hi"] / r["mean_b"]
    return {**(filt or {}), **r}


def comparisons(fc, cats, controls, B) -> pd.DataFrame:
    conf = compare(fc, "lgbm:H+P", "lgbm:H", B, B["seed"])
    conf.update(family="confirmatory (one test)")
    ex = []
    for c in cats:
        ex.append(({"cat": c}, "lgbm:H+P", "lgbm:H"))
        ex.append(({"cat": c}, "lgbm:H+P_last", "lgbm:H"))
    ex.append((None, "lgbm:H+P_last", "lgbm:H"))
    for ctl in controls:
        ex.append((None, "lgbm:H+P", ctl))
        ex.append((None, ctl, "lgbm:H"))
    for v in ["lgbm:H", "lgbm:H+P", "lgbm:H+P_last"] + controls:
        ex.append((None, v, "ets"))
    ex += [(None, "lgbm:H", "seasonal_naive_52"), (None, "lgbm:H", "naive"), (None, "ets", "seasonal_naive_52")]
    ex += [({"deal_week": 1}, "lgbm:H+P", "lgbm:H"), ({"deal_week": 0}, "lgbm:H+P", "lgbm:H")]
    rows = [{**compare(fc, a, b, B, B["seed"] + 1 + i, f), "family": "exploratory (BH)"} for i, (f, a, b) in enumerate(ex)]
    e = pd.DataFrame(rows)
    rej, adj = SG.benjamini_hochberg(e.dm_p.to_numpy(float), 0.05)
    e["dm_p_bh"], e["bh_reject"] = adj, rej
    return pd.concat([pd.DataFrame([conf]), e], ignore_index=True)


def known_answer(met: pd.DataFrame, conf: dict, controls: list[str]) -> dict:
    pooled = met[(met.cat == "pooled") & (met.deal_week == "all")].set_index("method")
    pc = met[(met.deal_week == "all") & (met.method == "lgbm:H+P")].set_index("cat").pct_mase_vs_H
    parts = {
        "1_pooled_fall_at_least_5pct": bool(conf["pct_change"] <= -5.0),
        "2_interval_below_zero": bool(conf["ci_hi"] < 0),
        "3_HP_below_every_control": bool(all(pooled.mase["lgbm:H+P"] < pooled.mase[c] for c in controls)),
        "4_sdr_gain_exceeds_ana_gain": bool(pc["sdr"] < pc["ana"]),
    }
    return {"parts": parts, "found": all(parts.values()), "pct_change": conf["pct_change"], "pct_sdr": float(pc["sdr"]),
            "pct_ana": float(pc["ana"]), "pooled_mase": {m: float(pooled.mase[m]) for m in ["lgbm:H+P"] + controls}}


def robustness(fc, cats, variants, B, part_a_H) -> tuple[pd.DataFrame, dict]:
    """PROTOCOL 16.5: row 0 = H+Pchain against H pooled (the robustness reading, seed of 16.3); then every variant
    against H, pooled and per category, all weeks / deal weeks / other weeks; then the diagnostic (H+P against H on
    in-between-price weeks and the others, pooled and per category). Intervals as 16.3; BH over the rest."""
    main = compare(fc, "lgbm:H+Pchain", "lgbm:H", B, B["seed"])
    main.update(family="robustness reading (16.5)")
    ex = []
    for v in variants:
        for c in [None] + cats:
            for d in (None, 1, 0):
                f = {k: x for k, x in (("cat", c), ("deal_week", d)) if x is not None}
                ex.append((f or None, v, "lgbm:H", "variant"))
    for c in [None] + cats:
        for ib in (1.0, 0.0):
            f = {"inbetween": ib, **({"cat": c} if c else {})}
            ex.append((f, "lgbm:H+P", "lgbm:H", "diagnostic"))
    rows = [{**compare(fc, a, b, B, B["seed"] + 1 + i, f), "family": fam} for i, (f, a, b, fam) in enumerate(ex)]
    e = pd.DataFrame(rows)
    ok = e.dm_p.notna()
    e["dm_p_bh"], e["bh_reject"] = np.nan, False
    rej, adj = SG.benjamini_hochberg(e.loc[ok, "dm_p"].to_numpy(float), 0.05)
    e.loc[ok, "dm_p_bh"], e.loc[ok, "bh_reject"] = adj, rej
    comps = pd.concat([pd.DataFrame([main]), e], ignore_index=True)
    hp = e[(e.a == "lgbm:H+P") & (e.family == "variant") & e.cat.isna() & e.deal_week.isna()].iloc[0]
    diag = []
    for c in ["pooled"] + cats:
        g = fc[(fc.method == "lgbm:H") & ((fc.cat == c) if c != "pooled" else True)]
        n = len(g)
        diag.append({"cat": c, "points": n, "inbetween_share": float((g.inbetween == 1).sum() / n),
                     "no_price_recorded_share": float(g.inbetween.isna().sum() / n)})
    out = {"robust": bool(main["pct_change"] <= -5.0 and main["ci_hi"] < 0),
           "rule": "robust if H+Pchain lowers the pooled error by at least 5 % with an interval below zero (16.5)",
           "HPchain_vs_H": {k: main[k] for k in ("pct_change", "pct_lo", "pct_hi", "mean_a", "mean_b", "n", "dm_p")},
           "HP_vs_H_this_run": {k: float(hp[k]) for k in ("pct_change", "pct_lo", "pct_hi", "mean_a", "mean_b", "n")},
           "pooled_H_this_run": float(main["mean_b"]), "pooled_H_part_a": float(part_a_H),
           "H_reproduces_part_a": bool(abs(float(main["mean_b"]) - float(part_a_H)) < 1e-8),
           "diagnostic_shares": diag}
    return comps, out


# ------------------------------------------------------------------------------------------------ data summary
def data_summary(cat, mv, upc, keep, panel, rep, origins_idx, n_examples=3) -> dict:
    Y, valid = panel["Y"], np.isfinite(panel["Y"])
    deal = panel["plan"]["deal"]
    price = panel["price"]
    prev = np.concatenate([np.full((len(Y), 1), np.nan), price[:, :-1]], axis=1)
    chg = valid & np.isfinite(prev) & (np.abs(price - prev) > 0.005)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu_deal = float(np.nanmean(np.where(valid & (deal == 1), Y, np.nan)))
        mu_other = float(np.nanmean(np.where(valid & (deal == 0), Y, np.nan)))
    lo, hi = origins_idx[0] + 1, origins_idx[-1] + 8
    names = dict(zip(upc.UPC, upc.DESCRIP.astype(str).str.strip()))
    sizes = dict(zip(upc.UPC, upc.SIZE.astype(str).str.strip()))
    ex = []
    dmat = {c: panel["plan"][c] for c in PLAN}
    for i in [0, len(Y) // 2, len(Y) - 1][:n_examples]:
        cols = range(lo - 6, lo + 6)
        code = lambda j: "".join(c[-1] for c in ("deal_B", "deal_C", "deal_S") if dmat[c][i, j] == 1) or ("-" if np.isfinite(dmat["deal"][i, j]) else "missing")
        ex.append({"product": names.get(panel["upc"][i], "?"), "size": sizes.get(panel["upc"][i], "?"), "upc": int(panel["upc"][i]),
                   "store": int(panel["store"][i]),
                   "weeks": [{"week": int(panel["weeks"][j]), "start": str(DD.week_start(int(panel["weeks"][j])).date()),
                              "units": None if not np.isfinite(Y[i, j]) else float(Y[i, j]),
                              "unit_price": None if not np.isfinite(price[i, j]) else round(float(price[i, j]), 3),
                              "deal": code(j)} for j in cols]})
    return {"cat": cat, "name": DD.CAT_NAMES[cat], "cleaning": rep, "item_stores_total": int(mv.groupby(["upc", "store"]).ngroups),
            "series_kept": int(len(keep)), "weeks": [int(panel["weeks"][0]), int(panel["weeks"][-1])],
            "series_weeks": int(Y.size), "valid_series_weeks": int(valid.sum()), "missing_series_weeks": int((~valid).sum()),
            "missing_target_points": int((~valid[:, lo:hi + 1]).sum()),
            "deal_share": float(np.nanmean(deal[valid] == 1)), "price_change_share": float(chg.sum() / valid.sum()),
            "deal_code_share": {c: float(np.nanmean(panel["plan"][c][valid] == 1)) for c in ("deal_B", "deal_C", "deal_S")},
            "mean_units_deal_weeks": mu_deal, "mean_units_other_weeks": mu_other,
            "deal_lift_ratio": mu_deal / mu_other if mu_other else None, "examples": ex}


# ------------------------------------------------------------------------------------------------ run
def run(cfg: dict, out: Path | None = None) -> Path:
    from .iowa_ops import run_dir, write_manifest
    t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    P = cfg["params"]
    resolved = {"name": cfg["name"], "kind": cfg["kind"], "protocol": cfg["protocol"], "seed": cfg["seed"], "params": P}
    out = Path(out) if out else run_dir(cfg["name"], resolved)
    out.mkdir(parents=True, exist_ok=True)
    fixed = {"shift_weeks": 26, "inner_weeks": 8, "price_outlier_factor": 5, "price_outlier_min_stores": 3, "horizon": 8}
    if any(P[k] != v for k, v in fixed.items()):
        raise SystemExit(f"rq1_dominicks: these values are fixed in the code (PROTOCOL 16): {fixed}")
    w0 = DD.first_week_starting_in(*P["train_start"])
    t_first = DD.first_week_starting_in(*P["first_target"])
    nwin, hmax = int(P["windows"]), int(P["horizon"])
    H = list(range(1, hmax + 1))
    origins_w = [t_first - 1 + hmax * k for k in range(nwin)]
    w_end = origins_w[-1] + hmax
    robust = P.get("mode", "part_a") == "robustness"
    if robust:
        variants, controls = list(P["variants"]), []
        if variants[:2] != ["H", "H+P"] or any(v not in ROBUST_COLS for v in variants[2:]):
            raise SystemExit(f"rq1_dominicks robustness: variants must be H, H+P, then of {sorted(ROBUST_COLS)}")
    else:
        controls = ["lgbm:H+P~shift26"] + [f"lgbm:H+P~exch{s}" for s in P["exchange_seeds"]]
        variants = ["H", "H+P", "H+P_last", "H+P~shift26"] + [f"H+P~exch{s}" for s in P["exchange_seeds"]]
    inputs, summaries, panels, tasks = {}, {}, {}, []
    for cat in P["categories"]:
        mv, upc, rep, inp = DD.load_category(cat)
        inputs.update(inp)
        keep = select_series(mv, w0, origins_w[0], int(P["n_series"]), float(P["min_valid_share"]))
        panel = build_panel(mv, keep, cat, w0, w_end, int(P["regular_price_weeks"]))
        oi = [int(np.flatnonzero(panel["weeks"] == o)[0]) for o in origins_w]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu = np.nanmean(panel["Y"][:, : oi[0] + 1], axis=1)
        perm = {s: exchange_perm(panel["store"], s) for s in P["exchange_seeds"]}
        summaries[cat] = data_summary(cat, mv, upc, keep, panel, rep, oi)
        summaries[cat]["exchange_fixed_points"] = {str(s): int((p == np.arange(len(p))).sum()) for s, p in perm.items()}
        panels[cat] = (panel, oi, mu)
        if robust:
            panel["inbetween"] = inbetween(panel["price_rec"])
            summaries[cat]["chain"] = {"chain_price_missing_share": float(np.mean(~np.isfinite(panel["chain_price"]))),
                                       "chain_ratio_missing_share": float(np.mean(~np.isfinite(panel["plan"]["chain_ratio"])))}
        for v in variants:
            tasks.append((cat, v, panel, mu, perm, oi, H, P["param_sets"]))
        del mv
        print(f"{cat} loaded {time.perf_counter() - t0:.0f}s", flush=True)
    t_prep = time.perf_counter() - t0
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=int(P["workers"]), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(fit_unit, tasks))
    t_fit = time.perf_counter() - t0 - t_prep
    parts = [r[0] for r in res]
    chosen = [c for r in res for c in r[1]]
    weekly = pd.concat([r[2] for r in res if r[2] is not None], ignore_index=True)
    rows = []
    for cat, (panel, oi, mu) in panels.items():
        parts.append(references(panel, oi, H))
        for k, O in enumerate(oi):
            s_m, s2 = scales(panel["Y"], O)
            for h in H:
                rows.append(pd.DataFrame({"series": panel["ids"], "window": k, "horizon": h, "cat": cat,
                                          "y": panel["Y"][:, O + h], "s_m": s_m, "s2": s2,
                                          "deal_week": panel["plan"]["deal"][:, O + h],
                                          **({"inbetween": panel["inbetween"][:, O + h]} if robust else {})}))
    truth = pd.concat(rows, ignore_index=True)
    fc = pd.concat(parts, ignore_index=True).merge(truth, on=["series", "window", "horizon"], how="left")
    n_all = len(fc)
    fc = fc[np.isfinite(fc.y) & np.isfinite(fc.s_m) & (fc.s_m > 0) & np.isfinite(fc.s2) & (fc.s2 > 0)]
    key = ["series", "window", "horizon"]
    cnt = fc.groupby(key).method.transform("nunique")
    fc = fc[(cnt == fc.method.nunique()) & np.isfinite(fc.yhat)].copy()
    cnt = fc.groupby(key).method.transform("nunique")
    fc = fc[cnt == fc.method.nunique()].copy()
    fc["deal_week"] = fc.deal_week.fillna(0).astype(int)
    fc["ae_s"] = (fc.y - fc.yhat).abs() / fc.s_m
    fc["sse"] = (fc.y - fc.yhat) ** 2 / fc.s2
    met = metric_table(fc)
    if robust:
        comps, rob = robustness(fc, list(P["categories"]), [f"lgbm:{v}" for v in variants[1:]], P["test"], P["part_a_pooled_H"])
        conf, ka = json.loads(comps.iloc[[0]].to_json(orient="records"))[0], rob
    else:
        comps = comparisons(fc, list(P["categories"]), controls, P["test"])
        conf = json.loads(comps.iloc[[0]].to_json(orient="records"))[0]
        ka = known_answer(met, conf, controls)
    pfreq = pd.DataFrame(chosen).groupby(["variant", "params"]).size().rename("n").reset_index()
    fx = fc.sort_values(["method", "series", "window", "horizon"], kind="mergesort")[
        ["cat", "series", "window", "origin_week", "horizon", "week", "method", "y", "yhat", "s_m", "s2", "ae_s", "sse", "deal_week"]
        + (["inbetween"] if robust else [])]
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pandas(fx.reset_index(drop=True), preserve_index=False), out / "forecasts.parquet", compression="zstd")
    fx.to_csv(out / "forecasts.csv.gz", index=False, float_format="%.8g", compression={"method": "gzip", "mtime": 0})
    weekly = weekly.sort_values(["method", "series", "issue_week"], kind="mergesort").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(weekly, preserve_index=False), out / "forecasts_h2_weekly.parquet", compression="zstd")
    met.to_csv(out / "metrics.csv", index=False, float_format="%.10g", lineterminator="\n")
    comps.to_csv(out / "comparisons.csv", index=False, float_format="%.10g", lineterminator="\n")
    pfreq.to_csv(out / "selection_params.csv", index=False, lineterminator="\n")
    pts = {"rows_before_filter": int(n_all), "points_per_method": int(len(fc) // fc.method.nunique()),
           "methods": sorted(fc.method.unique()), "series": int(fc.series.nunique()), "target_weeks": int(fc.week.nunique()),
           "target_weeks_first_last": [int(fc.week.min()), int(fc.week.max())]}
    results = {"weeks": {"train_start": w0, "first_target": t_first, "origins": origins_w, "last_target": w_end,
                         "train_start_date": str(DD.week_start(w0).date()), "first_target_date": str(DD.week_start(t_first).date()),
                         "last_target_date": str(DD.week_start(w_end).date())},
               "variants": variants, "feature_names": {v: feature_names(v) for v in variants}, "points": pts,
               "confirmatory": conf,
               "known_answer": ka, "chosen": chosen,
               "timing_seconds": {"prep": round(t_prep, 1), "fits": round(t_fit, 1), "total": round(time.perf_counter() - t0, 1)}}
    (out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True, default=str) + "\n")
    (out / "data_summary.json").write_text(json.dumps(summaries, indent=1, sort_keys=True, default=str) + "\n")
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    outputs = ["forecasts.parquet", "forecasts_h2_weekly.parquet", "forecasts.csv.gz", "metrics.csv", "comparisons.csv", "selection_params.csv", "results.json",
               "data_summary.json", "resolved_config.json"]
    write_manifest(out, cfg["name"], resolved, [Path(p) for p in inputs], outputs, started, t0,
                   {"licence": DD.LICENCE, "points": pts})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.rq1_dominicks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config", type=Path)
    r.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = run(json.loads(a.config.read_text()), a.out)
    print(f"output {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
