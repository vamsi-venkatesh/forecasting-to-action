"""Interval calibration methods compared in RQ2 (P1), all on the same rolling-origin points.

Input: one frame of point forecasts with columns model, series, origin, horizon, ds, y, yhat, s_m (the seasonal
scale of that series at THAT origin), target_available_at (UTC publication time of the target row).

Availability rule (the only one used): a past forecast row r may calibrate origin o iff
    r.origin < o  and  r.target_available_at <= cutoff(o),   cutoff(o) = o + (gap + 1) periods, UTC
which is exactly the product's training_at cutoff: at o nothing published later is known. `usable` implements it and
`test_rq2_conformal.py` proves a future residual cannot enter.

Methods (each returns lo/hi for the 50, 80 and 90% central intervals):
  native        the model's own intervals (StatsForecast levels 50/80/90), passed through
  split         split conformal, per horizon, pooled across series on scale-free scores |y - yhat| / s_m from the
                last `window` usable origins; finite-sample quantile ceil((n+1)L)/n; interval yhat +- q * s_m
  aci           adaptive conformal inference (Gibbs & Candes 2021): the split score pool, but the level is updated
                online per series and horizon, alpha_t = alpha + gamma * sum_{s known by t} (alpha - err_s); with
                delayed feedback the sum runs only over past intervals whose target is published by t.
                alpha_t <= 0 (the paper's infinite interval) is capped at the largest pool score and counted.
  product       the product's pooled log-ratio method, reusing calibration.quantile / calibration.bounds /
                calibration._log_scores unchanged (policy v6: positive series pooled per horizon, otherwise the
                additive per-series fallback). The product only issues 80%; 50/90 apply the same code at other levels.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import calibration as C
from .metrics import INTERVALS

LEVELS = tuple(INTERVALS)            # 50, 80, 90


def usable(past: pd.DataFrame, origin: pd.Timestamp, cutoff: pd.Timestamp) -> pd.DataFrame:
    return past[(past["origin"] < origin) & (past["target_available_at"] <= cutoff)]


def conformal_q(scores: np.ndarray, level: int) -> tuple[float, bool]:
    """Finite-sample split-conformal quantile; (value, capped) where capped means ceil((n+1)L) > n."""
    s = np.sort(scores[np.isfinite(scores)])
    n = len(s)
    if n == 0:
        return math.nan, False
    k = math.ceil((n + 1) * level / 100)
    return float(s[min(k, n) - 1]), k > n


def _pool(past, origin, cutoff, window):
    u = usable(past, origin, cutoff)
    keep = sorted(u["origin"].unique())[-window:]
    return u[u["origin"].isin(keep)]


def calibrate(frame: pd.DataFrame, cutoff_of, window: int = 36, gamma: float = 0.05,
              min_scores: int = 10) -> tuple[pd.DataFrame, dict]:
    """Adds split / aci / product bounds for every (model, origin, horizon) whose calibration pool is defined.
    Returns long rows [model, method, series, origin, horizon, lo_50, hi_50, lo_80, ...] and counters."""
    out, info = [], {"aci_capped_infinite": 0, "aci_zero_width": 0, "split_capped": 0, "product_fallback_points": 0,
                     "product_undefined_points": 0}
    frame = frame.assign(score=(frame["y"] - frame["yhat"]).abs() / frame["s_m"])
    for (model, h), fm in frame.groupby(["model", "horizon"], sort=True):
        fm = fm.sort_values(["origin", "series"])
        origins = sorted(fm["origin"].unique())
        aci_sum = {L: {} for L in LEVELS}            # series -> running sum of (alpha - err) over KNOWN past intervals
        pending = []                                 # (target_available_at, series, level, alpha - err)
        for o in origins:
            cut = cutoff_of(o)
            cur = fm[fm["origin"] == o]
            pool = _pool(fm, o, cut, window)
            # deliver the ACI feedback whose targets are now published
            still = []
            for avail, sid, L, v in pending:
                if avail <= cut:
                    aci_sum[L][sid] = aci_sum[L].get(sid, 0.0) + v
                else:
                    still.append((avail, sid, L, v))
            pending = still
            scores = pool["score"].to_numpy(dtype=float)
            scores = scores[np.isfinite(scores)]
            if len(scores) < min_scores:
                continue
            row = {"model": model, "horizon": int(h), "origin": o}
            split = {"method": "split"}
            aci = {"method": "aci"}
            prod = {"method": "product"}
            yhat, sm, sid = cur["yhat"].to_numpy(float), cur["s_m"].to_numpy(float), cur["series"].to_numpy()
            # product: positive series of this pool (every pooled row y > 0 and yhat > 0)
            posok = pool.groupby("series").apply(lambda g: bool((g.y > 0).all() and (g.yhat > 0).all()), include_groups=False)
            positive = set(posok[posok].index)
            plog = pool[pool["series"].isin(positive)]
            for L in LEVELS:
                q, capped = conformal_q(scores, L)
                info["split_capped"] += int(capped)
                split[f"lo_{L}"], split[f"hi_{L}"] = yhat - q * sm, yhat + q * sm
                a = 1 - L / 100
                at = np.array([a + gamma * aci_sum[L].get(s, 0.0) for s in sid])
                qa = np.empty(len(at))
                for i, ai in enumerate(at):
                    if ai <= 0:
                        qa[i] = scores.max(); info["aci_capped_infinite"] += 1
                    elif ai >= 1:
                        qa[i] = 0.0; info["aci_zero_width"] += 1
                    else:
                        qa[i] = conformal_q(scores, 100 * (1 - ai))[0]
                aci[f"lo_{L}"], aci[f"hi_{L}"] = yhat - qa * sm, yhat + qa * sm
                err = ~((cur["y"].to_numpy(float) >= aci[f"lo_{L}"]) & (cur["y"].to_numpy(float) <= aci[f"hi_{L}"]))
                for s, e, av in zip(sid, err, cur["target_available_at"]):
                    pending.append((av, s, L, a - float(e)))
                # product (calibration.py v6 code paths, unchanged)
                logq = C.quantile(C._log_scores(plog), L) if len(positive) >= C.POLICY["minimum_pool_series"] else None
                lo_p, hi_p = np.full(len(cur), np.nan), np.full(len(cur), np.nan)
                for i, (s, yh) in enumerate(zip(sid, yhat)):
                    if logq is not None and s in positive and yh > 0:
                        entry = {"form": "log", "log_q": logq}
                    else:
                        g = pool[pool["series"] == s]
                        entry = {"form": "additive", "radius": C.quantile((g.y - g.yhat).abs(), L)}
                        if L == 80:
                            info["product_fallback_points"] += 1
                    lo_p[i], hi_p[i] = (np.nan if v is None else v for v in C.bounds(entry, float(yh)))
                if L == 80:
                    info["product_undefined_points"] += int(np.isnan(lo_p).sum())
                prod[f"lo_{L}"], prod[f"hi_{L}"] = lo_p, hi_p
            for m in (split, aci, prod):
                out.append(pd.DataFrame({**row, "series": sid, **m}))
    cols = ["model", "method", "series", "origin", "horizon"] + [f"{s}_{L}" for L in LEVELS for s in ("lo", "hi")]
    res = pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
    return res, info
