"""Standard scaled accuracy metrics for the thesis experiments (pure functions; no product code depends on them).

What the product pipeline reports (baseline._scale, evaluate._metrics) is NOT changed here. For the record, the
product's MASE divides by the mean absolute FIRST difference (lag 1) of each series, computed ONCE per series on
the segment before the holdout (evaluate: rows up to `selection_end` that were available by the decision cutoff;
baseline: rows up to `cut_end`) and shared across every origin. That is neither seasonal MASE nor a scale
refitted at each origin.

Definitions used by the experiment harness (one scale per series AND per origin, from that origin's own training
window y_1..y_n, i.e. only data available at the origin):

  seasonal scale     s_m  = 1/(n-m) * sum_{t=m+1..n} |y_t - y_{t-m}|          (Hyndman & Koehler 2006, seasonal MASE)
  squared scale      s2_k = 1/(n-k) * sum_{t=k+1..n} (y_t - y_{t-k})^2        (M5 RMSSE uses k = 1)
  MASE   (block)     mean_h |y_h - yhat_h| / s_m
  RMSSE  (block)     sqrt( mean_h (y_h - yhat_h)^2 / s2_k )
  scaled bias        mean_h (yhat_h - y_h) / s_m         (positive = over-forecast, the product's sign convention)
  skill score        1 - score_model / score_reference    (reference = seasonal naive on the SAME points)

A scale that is zero or has fewer than one difference is undefined (NaN), never 0 or 1; the caller counts it.
"""
from __future__ import annotations

import math

import numpy as np


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def seasonal_scale(train, m: int) -> float:
    """Mean absolute seasonal difference of the training window (lag m; m = 1 gives the non-seasonal scale)."""
    y = _arr(train)
    if m < 1 or len(y) <= m:
        return math.nan
    s = float(np.mean(np.abs(y[m:] - y[:-m])))
    return s if s > 0 and math.isfinite(s) else math.nan


def squared_scale(train, k: int = 1) -> float:
    """Mean squared lag-k difference of the training window (k = 1 is the M5 RMSSE denominator)."""
    y = _arr(train)
    if k < 1 or len(y) <= k:
        return math.nan
    s = float(np.mean((y[k:] - y[:-k]) ** 2))
    return s if s > 0 and math.isfinite(s) else math.nan


def mase(y, yhat, train, m: int) -> float:
    return float(np.mean(np.abs(_arr(y) - _arr(yhat)))) / seasonal_scale(train, m)


def rmsse(y, yhat, train, k: int = 1) -> float:
    return math.sqrt(float(np.mean((_arr(y) - _arr(yhat)) ** 2)) / squared_scale(train, k))


def scaled_bias(y, yhat, train, m: int) -> float:
    return float(np.mean(_arr(yhat) - _arr(y))) / seasonal_scale(train, m)


def skill_score(score: float, reference: float) -> float:
    """1 - score/reference: > 0 means better than the reference. Undefined when the reference is 0 or not finite."""
    if not (math.isfinite(score) and math.isfinite(reference)) or reference <= 0:
        return math.nan
    return 1.0 - score / reference


# ------------------------------------------------------------------------------------ probabilistic (P1)
# The quantile grid every probabilistic model/method reports, and the central intervals built from it.
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
INTERVALS = {50: (0.25, 0.75), 80: (0.1, 0.9), 90: (0.05, 0.95)}
QCOLS = tuple(f"q{int(round(t * 100)):02d}" for t in QUANTILES)        # q05 q10 q25 q50 q75 q90 q95


def pinball(y, q, tau: float) -> np.ndarray:
    """Quantile (pinball) loss rho_tau(y - q) = max(tau (y-q), (tau-1)(y-q)), elementwise."""
    u = _arr(y) - _arr(q)
    return np.maximum(tau * u, (tau - 1.0) * u)


def crps_from_quantiles(y, qmat, taus=QUANTILES) -> np.ndarray:
    """CRPS approximated on a quantile grid: (1/K) sum_k 2 rho_{tau_k}(y, q_k) (Gneiting & Raftery 2007 eq. 21
    / Gneiting & Ranjan 2011 quantile decomposition; the integral over tau replaced by the mean over the K grid
    levels, as GluonTS' mean_wQuantileLoss does). qmat has one column per tau. Elementwise over rows."""
    qmat = np.asarray(qmat, dtype=float).reshape(len(_arr(y)), len(taus))
    return np.mean([2.0 * pinball(y, qmat[:, k], t) for k, t in enumerate(taus)], axis=0)


def weighted_quantile_loss(y, qmat, taus=QUANTILES) -> float:
    """wQL = mean_k [ 2 sum_i rho_{tau_k}(y_i, q_ik) / sum_i |y_i| ] (GluonTS / Chronos benchmark definition)."""
    y = _arr(y)
    qmat = np.asarray(qmat, dtype=float).reshape(len(y), len(taus))
    denom = float(np.sum(np.abs(y)))
    if denom <= 0:
        return math.nan
    return float(np.mean([2.0 * pinball(y, qmat[:, k], t).sum() / denom for k, t in enumerate(taus)]))


def interval_score(y, lo, hi, level: int) -> np.ndarray:
    """Winkler / interval score of a central (level)% interval (Gneiting & Raftery 2007 eq. 43), elementwise:
    (hi - lo) + 2/alpha (lo - y)_+ + 2/alpha (y - hi)_+, alpha = 1 - level/100."""
    y, lo, hi = _arr(y), _arr(lo), _arr(hi)
    a = 1.0 - level / 100.0
    return (hi - lo) + 2.0 / a * np.clip(lo - y, 0, None) + 2.0 / a * np.clip(y - hi, 0, None)


def covered(y, lo, hi) -> np.ndarray:
    y, lo, hi = _arr(y), _arr(lo), _arr(hi)
    return (y >= lo) & (y <= hi)


def quantiles_from_intervals(point, half: dict) -> dict:
    """A symmetric quantile grid from a point forecast and the half-widths of the 50/80/90% intervals:
    q50 = point, q(0.5 -/+ L/200) = point -/+ half[L]. Returns {column: array}."""
    p = _arr(point)
    out = {"q50": p}
    for level, (lo_t, hi_t) in INTERVALS.items():
        hw = _arr(half[level])
        out[f"q{int(round(lo_t * 100)):02d}"] = p - hw
        out[f"q{int(round(hi_t * 100)):02d}"] = p + hw
    return {c: out[c] for c in QCOLS}
