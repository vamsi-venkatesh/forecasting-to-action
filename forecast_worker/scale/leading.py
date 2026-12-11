"""The LASSO leading-indicator method of D11 Part B (Sagaert et al. 2018), generic: used by the product's monthly
leading-indicator test (scale/leading_test.py, PROTOCOL_IOWA_OPS.md addition D12 point 2) and by the D11 experiment
(experiments/iowa_leading.py imports it from here, unchanged).

Target z(L) = log y(L) - log y(L - 12). Inputs: 11 month dummies of the target month, z at lags 0..11 before the
origin, and each indicator at leads h..12 (its year-on-year change of period L - k as known at the forecast's cut; a
period not yet published carries the latest published value). Standardised on the training rows; penalty by 5-fold
forward-chaining validation with the one-standard-error rule.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

NSLOT = 12                       # slots j = 0..11: period t - j (lead h + j for horizon h)
NLAG = 12
MAX_ITER = 10000                 # coordinate-descent iterations per penalty
N_ALPHAS = 100                   # penalties on a log grid from alpha_max ...
ALPHA_EPS = 0.01                 # ... down to ALPHA_EPS x alpha_max (glmnet's lambda.min.ratio for n < p)
FOLDS = 5


def as_of(vint: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Each (indicator, period) value as known at `cutoff`: rows published by then, the latest per period
    (experiments.rq1_data.as_of, copied)."""
    c = pd.Timestamp(cutoff)
    c = c.tz_localize("UTC") if c.tzinfo is None else c
    v = vint[vint["available_at"] <= c]
    return v.sort_values(["indicator_id", "period", "available_at"]).drop_duplicates(["indicator_id", "period"], keep="last")


def kinds(vint: pd.DataFrame) -> dict[str, str]:
    """Year-on-year transform per indicator: weather -> deviation from earlier years' same-month mean; a series with a
    value <= 0 (GDELT tone) -> arithmetic change; else log change. (The rule of rq1_iowa.placebo.)"""
    out = {}
    for ind, v in vint.groupby("indicator_id"):
        out[ind] = "weather" if ind.startswith("noaa.") else ("diff" if bool((v["value"] <= 0).any()) else "log")
    return out


def yoy(s: pd.Series, kind: str) -> pd.Series:
    """s: values by period (monthly, sorted). Year-on-year change per period (NaN where undefined)."""
    s = s.sort_index()
    if kind == "weather":
        df = pd.DataFrame({"x": s.to_numpy(float), "m": s.index.month}, index=s.index)
        prior = df.groupby("m")["x"].transform(lambda x: x.expanding().mean().shift(1))
        return pd.Series(df["x"].to_numpy() - prior.to_numpy(), index=s.index)
    prev = s.reindex(s.index - pd.DateOffset(months=12)).to_numpy(float)
    x = s.to_numpy(float)
    if kind == "diff":
        return pd.Series(x - prev, index=s.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(np.where((x > 0) & (prev > 0), np.log(x) - np.log(prev), np.nan), index=s.index)


def indicator_slots(vint: pd.DataFrame, t, ids: list[str], kd: dict[str, str], cut) -> tuple[np.ndarray, pd.Timestamp]:
    """(n_indicators x 12) array: slot j = the year-on-year change of period t - j as known at the cut (the moment the forecast from origin t is made); a period not
    published by then carries the latest published period's value. Returns also the latest available_at read."""
    t = pd.Timestamp(t)
    view = as_of(vint, cut)
    view = view[view["period"] <= t]
    out = np.full((len(ids), NSLOT), np.nan)
    for i, ind in enumerate(ids):
        s = view[view["indicator_id"] == ind].set_index("period")["value"]
        if s.empty:
            continue
        z = yoy(s, kd[ind]).dropna()
        if z.empty:
            continue
        per = z.index.to_numpy()
        val = z.to_numpy(float)
        for j in range(NSLOT):
            q = np.datetime64(t - pd.DateOffset(months=j))
            k = np.searchsorted(per, q, side="right") - 1
            if k >= 0:
                out[i, j] = val[k]
    seen = view["available_at"].max() if len(view) else pd.NaT
    return out, seen


def zseries(y: np.ndarray) -> np.ndarray:
    """z(q) = log y(q) - log y(q - 12) on a monthly axis (NaN for the first 12)."""
    z = np.full(len(y), np.nan)
    z[12:] = np.log(y[12:]) - np.log(y[:-12])
    return z


def columns(h: int, ids: list[str] | None) -> list[str]:
    """Names of the design columns of horizon h: month dummies, lags of z, indicator leads h..12 (L+I only)."""
    c = [f"month{m}" for m in range(2, 13)] + [f"zlag{k}" for k in range(NLAG)]
    if ids is not None:
        c += [f"{ind}|lead{h + j}" for ind in ids for j in range(0, 13 - h)]
    return c


def design(ix: np.ndarray, h: int, z: np.ndarray, slots: np.ndarray | None, month0: int = 1) -> np.ndarray:
    """Rows for origin indices ix (positions on the monthly axis): month dummies of the target month t + h, z(t - k) for
    k = 0..11, and (if slots) the indicator slots j = 0..12-h (leads h..12) known at the cut of t. `slots` is indexed
    by origin position on the axis."""
    ix = np.asarray(ix, int)
    tm = (ix + h + month0 - 1) % 12 + 1                       # month0: calendar month of position 0
    dm = (tm[:, None] == np.arange(2, 13)[None, :]).astype(float)
    lags = np.stack([np.where(ix - k >= 0, z[np.maximum(ix - k, 0)], np.nan) for k in range(NLAG)], axis=1)
    parts = [dm, lags]
    if slots is not None:
        parts.append(slots[ix][:, :, : 13 - h].reshape(len(ix), -1))
    return np.hstack(parts)


# ------------------------------------------------------------------------------------------------ LASSO
def one_se(alphas: np.ndarray, mean: np.ndarray, se: np.ndarray) -> int:
    """Index of the largest penalty whose mean validation error is within one standard error of the minimum."""
    b = int(np.nanargmin(mean))
    ok = np.flatnonzero(mean <= mean[b] + se[b])
    return int(ok[np.argmax(alphas[ok])])


def _std(X: np.ndarray):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, np.inf)
    return mu, sd


def lasso_fit(X: np.ndarray, y: np.ndarray, n_alphas: int = N_ALPHAS, eps: float = ALPHA_EPS, folds: int = FOLDS):
    """Forward-chaining CV (TimeSeriesSplit, rows in time order) on a log grid from alpha_max, one-SE rule, refit on
    every row. Returns (predict function, coefficients on the standardised inputs, chosen alpha, info)."""
    from sklearn.linear_model import lasso_path
    from sklearn.model_selection import TimeSeriesSplit
    mu, sd = _std(X)
    Xs = (X - mu) / sd
    ym = y.mean()
    amax = float(np.max(np.abs(Xs.T @ (y - ym))) / len(y))
    amax = amax if amax > 0 else 1e-6
    alphas = amax * np.logspace(0, math.log10(eps), n_alphas)
    errs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr, va in TimeSeriesSplit(n_splits=folds).split(X):
            m, s = _std(X[tr])
            yt = y[tr].mean()
            _, c, _ = lasso_path((X[tr] - m) / s, y[tr] - yt, alphas=alphas, max_iter=MAX_ITER)
            p = ((X[va] - m) / s) @ c + yt
            errs.append(np.mean((p - y[va, None]) ** 2, axis=0))
        E = np.vstack(errs)
        mean, se = E.mean(axis=0), E.std(axis=0, ddof=1) / math.sqrt(len(E))
        k = one_se(alphas, mean, se)
        _, C, _ = lasso_path(Xs, y - ym, alphas=alphas, max_iter=MAX_ITER)
    coef = C[:, k]

    def predict(Xn):
        return ((Xn - mu) / sd) @ coef + ym
    return predict, coef, float(alphas[k]), {"alpha_index": k, "alpha_min_index": int(np.nanargmin(mean))}
