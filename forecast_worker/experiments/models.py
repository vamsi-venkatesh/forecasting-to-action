"""Quantile forecasts for the P1 experiments.

The statistical models are the product's own specifications (evaluate._forecast_at): Naive, SeasonalNaive(season),
AutoETS (monthly: seasonal 12 for series with >= cal.min_seasonal observations at the origin, else non-seasonal),
the same history thresholds and the same availability rule (baseline.training_at). The only difference is that
StatsForecast is asked for its 50, 80 and 90% intervals instead of 80% alone, giving the quantile grid
q05..q95 (q50 = the model's point forecast). Product code is not changed; `test_rq2.py` checks that the 80% bounds
equal the product wrapper's.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..baseline import training_at
from .metrics import INTERVALS, QCOLS

SF_NAME = {"naive": "Naive", "seasonal": "SeasonalNaive", "ets": "AutoETS"}


def _sf(train, steps, ids, model, cal, n_jobs):
    from statsforecast import StatsForecast
    sf = StatsForecast(models=[model], freq=cal.freq, n_jobs=n_jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fc = sf.forecast(h=steps, df=train[train["unique_id"].isin(ids)][["unique_id", "ds", "y"]], level=list(INTERVALS))
    fc = fc.reset_index() if "unique_id" not in fc.columns else fc
    col = [c for c in fc.columns if c not in ("unique_id", "ds") and "-lo-" not in c and "-hi-" not in c][0]
    out = {"unique_id": fc["unique_id"].to_numpy(), "ds": fc["ds"].to_numpy(), "yhat": fc[col].to_numpy(float), "q50": fc[col].to_numpy(float)}
    for L, (lo_t, hi_t) in INTERVALS.items():
        out[f"q{int(round(lo_t * 100)):02d}"] = fc[f"{col}-lo-{L}"].to_numpy(float)
        out[f"q{int(round(hi_t * 100)):02d}"] = fc[f"{col}-hi-{L}"].to_numpy(float)
    return pd.DataFrame(out)


def stat_quantiles_at(nodes: pd.DataFrame, origin, horizons, gap: int, models, cal, n_jobs: int = 1) -> tuple[pd.DataFrame, list[dict]]:
    from statsforecast.models import AutoETS, Naive, SeasonalNaive
    train = training_at(nodes, origin, gap, cal)
    lengths = train.groupby("unique_id").size()
    ids = sorted(lengths[lengths >= cal.min_any].index)
    seas = sorted(lengths[lengths >= cal.min_seasonal].index)
    short = sorted(set(ids) - set(seas))
    steps = max(horizons) + gap
    parts, skipped = [], []
    if "naive" in models and ids:
        parts.append(_sf(train, steps, ids, Naive(), cal, n_jobs).assign(model="naive"))
    if cal.seasonal_model in models and seas:
        parts.append(_sf(train, steps, seas, SeasonalNaive(season_length=cal.season), cal, n_jobs).assign(model=cal.seasonal_model))
        skipped += [{"unique_id": s, "origin": str(pd.Timestamp(origin).date()), "model": cal.seasonal_model,
                     "reason": f"fewer than {cal.min_seasonal} {cal.unit}s of history at this origin"} for s in short]
    if "ets" in models:
        if cal.name == "monthly":
            for subset, season in ((seas, 12), (short, 1)):
                if subset:
                    parts.append(_sf(train, steps, subset, AutoETS(season_length=season), cal, n_jobs).assign(model="ets"))
        elif ids:
            parts.append(_sf(train, steps, ids, AutoETS(season_length=1), cal, n_jobs).assign(model="ets"))
    if not parts:
        return pd.DataFrame(columns=["model", "unique_id", "ds", "horizon", "yhat", *QCOLS, "origin"]), skipped
    fc = pd.concat(parts, ignore_index=True)
    fc["step"] = fc.groupby(["model", "unique_id"]).cumcount() + 1
    fc = fc[fc["step"] > gap].copy()
    fc["horizon"] = fc["step"] - gap
    fc = fc[fc["horizon"].isin(list(horizons))].drop(columns="step")
    fc["origin"] = pd.Timestamp(origin)
    fc["ds"] = pd.to_datetime(fc["ds"])
    return fc.reset_index(drop=True), skipped


def sort_quantiles(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Monotone rearrangement of the grid (Chernozhukov, Fernandez-Val & Galichon 2010): sort q05..q95 per row.
    Returns the frame and the number of rows that were out of order."""
    q = frame[list(QCOLS)].to_numpy(float)
    bad = int((np.diff(q, axis=1) < 0).any(axis=1).sum())
    frame = frame.copy()
    frame[list(QCOLS)] = np.sort(q, axis=1)
    return frame, bad
