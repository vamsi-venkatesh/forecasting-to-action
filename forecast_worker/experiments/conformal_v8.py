"""P5c range-calibration candidates for policy v8, on the same rolling-origin points and availability rule as
conformal.py (a past row calibrates origin o iff origin < o and its target is published by cutoff(o)).

Input frame: model, series, origin, horizon, ds, y, yhat, target_available_at, sigma (calibration.local_scale of the
series at THAT origin; NaN when undefined). Per (model, horizon, origin), the 36 most recent usable origins:

  v7_split_series   v7 reference: per-series |y - yhat| finite-sample quantile (>= min_scores own scores)
  scaled_pooled     |y - yhat| / sigma pooled across series; range yhat +- q * sigma(series, origin)
  scaled_series     the same scaled scores, per-series quantile (>= min_scores own scores)
  recency_series    per-series |y - yhat| weighted quantile, weight 0.5 ** (age / half_life), age in origins

Points whose sigma is undefined (or whose series has too few own scores) take the v7 rule and are counted.
Nested 50/80/90 levels come from one sorted score set (monotone). The quantile code is the product's
(forecast_worker.calibration), so the thesis measures what the product runs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import calibration as C
from .conformal import LEVELS, _pool, conformal_q

METHODS = ("v7_split_series", "scaled_pooled", "scaled_series", "recency_series")


def _q(scores, L, min_scores):
    s = np.asarray(scores, dtype=float); s = s[np.isfinite(s)]
    return conformal_q(s, L)[0] if len(s) >= min_scores else np.nan


def calibrate_v8(frame: pd.DataFrame, cutoff_of, window: int = 36, min_scores: int = 10, half_life: float = 12.0):
    out = []
    info = {"sigma_undefined_points": 0, "series_too_short_points": 0, "points": 0}
    frame = frame.assign(ae=(frame["y"] - frame["yhat"]).abs())
    frame = frame.assign(sc=frame["ae"] / frame["sigma"])
    for (model, h), fm in frame.groupby(["model", "horizon"], sort=True):
        fm = fm.sort_values(["origin", "series"])
        for o in sorted(fm["origin"].unique()):
            pool = _pool(fm, o, cutoff_of(o), window)
            cur = fm[fm["origin"] == o]
            if pool.empty or cur.empty:
                continue
            ages = {og: i for i, og in enumerate(sorted(pool["origin"].unique(), reverse=True))}
            pool = pool.assign(age=pool["origin"].map(ages))
            by = {s: g for s, g in pool.groupby("series")}
            sc_all = pool["sc"].to_numpy(float); sc_all = sc_all[np.isfinite(sc_all)]
            yhat, sig, sid = cur["yhat"].to_numpy(float), cur["sigma"].to_numpy(float), cur["series"].to_numpy()
            rows = {m: {"method": m} for m in METHODS}
            for m in METHODS:
                for L in LEVELS:
                    rows[m][f"lo_{L}"] = np.full(len(cur), np.nan); rows[m][f"hi_{L}"] = np.full(len(cur), np.nan)
            pooled_q = {L: (conformal_q(sc_all, L)[0] if len(sc_all) >= min_scores else np.nan) for L in LEVELS}
            for i, s in enumerate(sid):
                g = by.get(s)
                info["points"] += 1
                v7 = {L: (_q(g["ae"], L, min_scores) if g is not None else np.nan) for L in LEVELS}
                if not np.isfinite(v7[80]):
                    info["series_too_short_points"] += 1
                ok_sig = np.isfinite(sig[i]) and sig[i] > 0
                if not ok_sig:
                    info["sigma_undefined_points"] += 1
                for L in LEVELS:
                    rad = {"v7_split_series": v7[L],
                           "scaled_pooled": pooled_q[L] * sig[i] if ok_sig else v7[L],
                           "scaled_series": (_q(g["sc"], L, min_scores) * sig[i] if (ok_sig and g is not None) else v7[L]),
                           "recency_series": (C.weighted_conformal_q(g["ae"].to_numpy(float), 0.5 ** (g["age"].to_numpy(float) / half_life), L)[0]
                                              if g is not None and np.isfinite(g["ae"]).sum() >= min_scores else np.nan)}
                    for m in ("scaled_series", "recency_series"):
                        if not np.isfinite(rad[m]):
                            rad[m] = v7[L]
                    for m in METHODS:
                        r = rad[m]
                        if np.isfinite(r):
                            rows[m][f"lo_{L}"][i], rows[m][f"hi_{L}"][i] = yhat[i] - r, yhat[i] + r
            for m in METHODS:
                # nested monotone: widen a lower level never, a higher level up to the lower one if crossed
                for a, b in ((50, 80), (80, 90)):
                    rows[m][f"lo_{b}"] = np.fmin(rows[m][f"lo_{b}"], rows[m][f"lo_{a}"])
                    rows[m][f"hi_{b}"] = np.fmax(rows[m][f"hi_{b}"], rows[m][f"hi_{a}"])
                out.append(pd.DataFrame({"model": model, "horizon": int(h), "origin": o, "series": sid, **rows[m]}))
    cols = ["model", "method", "series", "origin", "horizon"] + [f"{s}_{L}" for L in LEVELS for s in ("lo", "hi")]
    res = pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
    return res, info
