"""Item 12 (interval policy v9) candidates: calibrate as late as the data allows, evaluated prequentially.

Same rolling-origin points and availability rule as conformal.py: a past row calibrates origin o iff its origin < o
and its target is published by cutoff(o). Design, candidates and the selection rule were committed before any run:
docs/forecast/RANGE_CALIBRATION_2026-11-13.md section 8.

Input frame: model, series, origin, horizon, ds, y, yhat, s_m, target_available_at, sigma (calibration.local_scale of
the series at THAT row's origin; NaN when undefined).

Selectable:  v8_issued (v8 construction on the pool usable `lag` periods earlier), latest_split, latest_recency,
             rolling_tuned (W in WINDOWS by inner prequential score), aci_tuned (gamma in GAMMAS by inner prequential
             score), vol_scaled.
References:  rolling_w12, rolling_w24, aci_g<gamma>.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import calibration as C
from .conformal import LEVELS, _pool, conformal_q

WINDOWS = (12, 24, 36)
GAMMAS = (0.005, 0.01, 0.02, 0.05)
SELECTABLE = ("v8_issued", "latest_split", "latest_recency", "rolling_tuned", "aci_tuned", "vol_scaled")
REFERENCES = tuple(f"rolling_w{w}" for w in WINDOWS if w != 36) + tuple(f"aci_g{g}" for g in GAMMAS)
METHODS = SELECTABLE + REFERENCES


def _series_q(pool, sid, col, L, min_scores):
    g = pool.get(sid)
    if g is None:
        return np.nan
    s = g[col].to_numpy(float); s = s[np.isfinite(s)]
    return conformal_q(s, L)[0] if len(s) >= min_scores else np.nan


def _recency_q(g, L, half_life, min_scores):
    if g is None:
        return np.nan
    ae = g["ae"].to_numpy(float); ok = np.isfinite(ae)
    if ok.sum() < min_scores:
        return np.nan
    w = 0.5 ** (g["age"].to_numpy(float) / half_life)
    return C.weighted_conformal_q(ae[ok], w[ok], L)[0]


def _with_age(pool):
    ages = {og: i for i, og in enumerate(sorted(pool["origin"].unique(), reverse=True))}
    return pool.assign(age=pool["origin"].map(ages))


def _is80(y, lo, hi, s):
    if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(s) and s > 0):
        return np.nan
    a = 0.2
    return ((hi - lo) + 2 / a * (max(lo - y, 0.0) + max(y - hi, 0.0))) / s


def calibrate_v9(frame: pd.DataFrame, cutoff_of, lag_of, window: int = 36, min_scores: int = 10, half_life: float = 12.0):
    out = []
    info = {"points": 0, "vol_scaled_fallback_points": 0, "aci_capped_infinite": 0, "aci_zero_width": 0,
            "rolling_choice": {}, "aci_choice": {}}
    frame = frame.assign(ae=(frame["y"] - frame["yhat"]).abs())
    frame = frame.assign(sc=frame["ae"] / frame["sigma"].where(frame["sigma"] > 0))
    for (model, h), fm in frame.groupby(["model", "horizon"], sort=True):
        fm = fm.sort_values(["origin", "series"])
        aci_sum = {(g, L): {} for g in GAMMAS for L in LEVELS}
        pending = []                      # (available_at, kind, key, value)
        arm_sum = {("w", w): [0.0, 0] for w in WINDOWS} | {("g", g): [0.0, 0] for g in GAMMAS}
        for o in sorted(fm["origin"].unique()):
            cut = cutoff_of(o)
            still = []
            for avail, kind, key, v in pending:
                if avail <= cut:
                    if kind == "aci":
                        d = aci_sum[key[0]]; d[key[1]] = d.get(key[1], 0.0) + v
                    elif np.isfinite(v):
                        arm_sum[key][0] += v; arm_sum[key][1] += 1
                else:
                    still.append((avail, kind, key, v))
            pending = still
            cur = fm[fm["origin"] == o]
            if cur.empty:
                continue
            pools = {w: _pool(fm, o, cut, w) for w in WINDOWS}
            if pools[36].empty:
                continue
            by = {w: {s: g for s, g in pools[w].groupby("series")} for w in WINDOWS}
            rec = {s: g for s, g in _with_age(pools[36]).groupby("series")}
            ol = lag_of(o)
            lp = _pool(fm, ol, cutoff_of(ol), window)
            lag = {s: g for s, g in _with_age(lp).groupby("series")} if not lp.empty else {}
            # inner prequential choice (per model, horizon, origin) from feedback published by cut
            mean = lambda k: arm_sum[k][0] / arm_sum[k][1] if arm_sum[k][1] else np.inf
            w_star = 36 if not any(arm_sum[("w", w)][1] for w in WINDOWS) else min(WINDOWS, key=lambda w: (round(mean(("w", w)), 12), -w))
            g_star = GAMMAS[0] if not any(arm_sum[("g", g)][1] for g in GAMMAS) else min(GAMMAS, key=lambda g: (round(mean(("g", g)), 12), g))
            info["rolling_choice"][str(w_star)] = info["rolling_choice"].get(str(w_star), 0) + 1
            info["aci_choice"][str(g_star)] = info["aci_choice"].get(str(g_star), 0) + 1
            yhat, sig, sid = cur["yhat"].to_numpy(float), cur["sigma"].to_numpy(float), cur["series"].to_numpy()
            yv, sm, av = cur["y"].to_numpy(float), cur["s_m"].to_numpy(float), cur["target_available_at"].to_numpy()
            n = len(cur)
            rows = {m: {f"{s}_{L}": np.full(n, np.nan) for L in LEVELS for s in ("lo", "hi")} for m in METHODS}

            def put(m, i, L, r):
                if np.isfinite(r):
                    rows[m][f"lo_{L}"][i], rows[m][f"hi_{L}"][i] = yhat[i] - r, yhat[i] + r

            for i, s in enumerate(sid):
                info["points"] += 1
                ok_sig = np.isfinite(sig[i]) and sig[i] > 0
                vol_fb = False
                for L in LEVELS:
                    put("v8_issued", i, L, _recency_q(lag.get(s), L, half_life, min_scores))
                    put("latest_recency", i, L, _recency_q(rec.get(s), L, half_life, min_scores))
                    rw = {w: _series_q(by[w], s, "ae", L, min_scores) for w in WINDOWS}
                    put("latest_split", i, L, rw[36])
                    for w in WINDOWS:
                        if w != 36:
                            put(f"rolling_w{w}", i, L, rw[w])
                    put("rolling_tuned", i, L, rw[w_star])
                    qs = _series_q(by[36], s, "sc", L, min_scores)
                    if ok_sig and np.isfinite(qs):
                        put("vol_scaled", i, L, qs * sig[i])
                    else:
                        put("vol_scaled", i, L, rw[36]); vol_fb = True
                    # ACI per gamma on the series' window-36 |e| pool
                    g36 = by[36].get(s)
                    sc36 = g36["ae"].to_numpy(float) if g36 is not None else np.array([])
                    sc36 = sc36[np.isfinite(sc36)]
                    a = 1 - L / 100
                    for gm in GAMMAS:
                        if len(sc36) < min_scores:
                            continue
                        at = a + gm * aci_sum[(gm, L)].get(s, 0.0)
                        if at <= 0:
                            r = float(sc36.max()); info["aci_capped_infinite"] += 1
                        elif at >= 1:
                            r = 0.0; info["aci_zero_width"] += 1
                        else:
                            r = conformal_q(sc36, 100 * (1 - at))[0]
                        put(f"aci_g{gm}", i, L, r)
                info["vol_scaled_fallback_points"] += int(vol_fb)
            for m in METHODS:
                for a_, b_ in ((50, 80), (80, 90)):
                    rows[m][f"lo_{b_}"] = np.fmin(rows[m][f"lo_{b_}"], rows[m][f"lo_{a_}"])
                    rows[m][f"hi_{b_}"] = np.fmax(rows[m][f"hi_{b_}"], rows[m][f"hi_{a_}"])
            rows["aci_tuned"] = {k: v.copy() for k, v in rows[f"aci_g{g_star}"].items()}
            # feedback (delivered once the target is published): ACI errors per level, inner scores per arm
            for i, s in enumerate(sid):
                for gm in GAMMAS:
                    for L in LEVELS:
                        lo, hi = rows[f"aci_g{gm}"][f"lo_{L}"][i], rows[f"aci_g{gm}"][f"hi_{L}"][i]
                        if np.isfinite(lo) and np.isfinite(hi):
                            err = float(not (lo <= yv[i] <= hi))
                            pending.append((av[i], "aci", ((gm, L), s), (1 - L / 100) - err))
                    pending.append((av[i], "arm", ("g", gm), _is80(yv[i], rows[f"aci_g{gm}"]["lo_80"][i], rows[f"aci_g{gm}"]["hi_80"][i], sm[i])))
                for w in WINDOWS:
                    m = "latest_split" if w == 36 else f"rolling_w{w}"
                    pending.append((av[i], "arm", ("w", w), _is80(yv[i], rows[m]["lo_80"][i], rows[m]["hi_80"][i], sm[i])))
            for m in METHODS:
                out.append(pd.DataFrame({"model": model, "method": m, "horizon": int(h), "origin": o, "series": sid, **rows[m]}))
    cols = ["model", "method", "series", "origin", "horizon"] + [f"{s}_{L}" for L in LEVELS for s in ("lo", "hi")]
    res = pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
    return res, info
