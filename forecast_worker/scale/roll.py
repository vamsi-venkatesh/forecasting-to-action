"""The rolling backtest of the scale path: per series, per origin, a point forecast from parameters fitted at a
scheduled origin and rolled forward (StatsForecast `forward`: fitted parameters applied to the longer history, no
re-estimation). No `level` is ever passed: every range of this path comes from our own calibration of these
out-of-sample errors (SCALE_RESEARCH §5.1 change 1).

Leakage: the history a model sees at origin o is exactly baseline.training_at's: rows with ds <= o, values not published
by the issue cutoff o + (gap + 1) periods masked and forward-filled from the known past. A fit made at an earlier
origin only ever saw data published by that earlier cutoff, so rolling it forward cannot use later information.

`chunks` is the single place the series are split; step 2 (parallel) runs one Roller per chunk in a persistent pool.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from ..calendar import Calendar
from .candidates import registry
from .panel import Panel


def chunks(n_series: int, size: int) -> list[range]:
    size = max(1, int(size))
    return [range(i, min(n_series, i + size)) for i in range(0, n_series, size)]


def origin_grid(cal: Calendar, origins: list[pd.Timestamp], gap: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(origins as datetime64, issue cutoffs as int ns UTC, target dates [n_origins, h])."""
    o = np.array([pd.Timestamp(x).to_datetime64() for x in origins], dtype="datetime64[ns]")
    cut = np.array([pd.Timestamp(x + cal.periods(gap + 1)).value for x in origins], dtype=np.int64)
    tg = np.array([[pd.Timestamp(x + cal.periods(gap + k)).to_datetime64() for k in range(1, h + 1)] for x in origins],
                  dtype="datetime64[ns]").reshape(len(origins), h)
    return o, cut, tg


def history(y: np.ndarray, avail: np.ndarray, t: int, cutoff: int) -> np.ndarray:
    """Values up to position t that were published by `cutoff`; unpublished ones forward-filled from the known past."""
    hist, av = y[: t + 1], avail[: t + 1]
    late = av > cutoff
    if not late.any():
        return hist
    hist = hist.copy(); hist[late] = np.nan
    s = pd.Series(hist).ffill().to_numpy()
    return s[~np.isnan(s)]


# Candidates whose StatsForecast `forward` is not used although it exists: AutoCES (2.1.1) `forward` returned forecasts
# of 1,000-8,700 on series of level ~20 (measured step 3b, SCALE_PATH §8.1), so CES is re-estimated at every origin.
NO_FORWARD = {"ces"}

# Memory (SCALE_PATH §8.6): the fitted state kept between calls is used only by `forward`, which reads these models'
# parameters, never their in-sample arrays (statsforecast 2.1.1: AutoETS.forward -> ets_f reads m, components, par, fit,
# n_params; AutoTheta.forward -> forward_theta reads m, modeltype, par; Naive / SeasonalNaive.forward call forecast(y)).
# So the in-sample arrays (one to three floats per history period per series and model) are dropped after each fit.
# Every forecast is unchanged (sha256 of every result file, SCALE_PATH §8.6).
SLIM = {"AutoETS": ("residuals", "fitted", "actual_residuals", "states"), "AutoTheta": ("residuals", "fitted", "states"),
        "Naive": ("residuals", "fitted"), "SeasonalNaive": ("residuals", "fitted")}


def slim(fitted):
    keys = SLIM.get(type(fitted).__name__)
    md = getattr(fitted, "model_", None)
    if keys and isinstance(md, dict):
        for k in keys:
            md.pop(k, None)
    return fitted


class Roller:
    """Series rows[i] of one chunk, with the fitted state of every (model, series) kept between calls."""

    def __init__(self, panel: Panel, rows: range, cal: Calendar, gap: int, h: int, opts: dict):
        self.p, self.rows, self.cal, self.gap, self.h, self.opts = panel, list(rows), cal, gap, h, opts
        self.fitted: dict[tuple[str, int], tuple[tuple, object]] = {}
        self.factories = registry(cal)
        self.fits = 0

    def keep(self, models) -> None:
        self.fitted = {k: v for k, v in self.fitted.items() if k[0] in set(models)}

    def roll(self, models: list[str], origins: list[pd.Timestamp], refit_at: set[int], seconds: dict,
             applies: dict | None = None) -> tuple[dict, list[dict]]:
        """Point forecasts of `models` at `origins` (index j refits when j in refit_at, otherwise rolls the last fit
        forward). Returns column arrays (model, row, origin index, horizon, ds, yhat) and the skips.
        applies (step 3a): {model: demand classes}; a listed model runs only for series whose panel.segment is in its set
        (not a skip: the model is not a candidate there). Models without `forward` (the intermittent ones) are
        re-estimated at every origin."""
        p, cal, gap, h = self.p, self.cal, self.gap, self.h
        applies = applies or {}
        cap = self.opts.get("context")
        o64, cuts, targets = origin_grid(cal, origins, gap, h)
        steps = h + gap
        out = {"model": [], "row": [], "origin": [], "horizon": [], "ds": [], "yhat": []}
        skipped: list[dict] = []
        hz = np.arange(1, h + 1)
        for m in models:
            factory = self.factories[m]
            t0 = time.perf_counter()
            only = applies.get(m)
            for r in self.rows:
                if only is not None and p.segment[r] not in only:
                    continue
                sl = p.series(r)
                ds, y, av = p.ds[sl], p.y[sl], p.avail[sl]
                pos = np.searchsorted(ds, o64, side="right") - 1
                for j in range(len(origins)):
                    t = int(pos[j])
                    if t < 0 or ds[t] != o64[j]:
                        reason = "series ended before this origin" if len(ds) and ds[-1] < o64[j] else f"fewer than {cal.min_any} {cal.unit}s of history at this origin"
                        skipped.append({"unique_id": p.ids[r], "origin": str(pd.Timestamp(o64[j]).date()), "model": m, "reason": reason})
                        continue
                    hist = history(y, av, t, min(int(cuts[j]), p.now))
                    if cap:
                        hist = hist[-int(cap):]
                    if len(hist) < cal.min_any:
                        skipped.append({"unique_id": p.ids[r], "origin": str(pd.Timestamp(o64[j]).date()), "model": m,
                                        "reason": f"fewer than {cal.min_any} {cal.unit}s of history at this origin"})
                        continue
                    key, model = factory(cal, len(hist), self.opts)
                    if key is None:
                        skipped.append({"unique_id": p.ids[r], "origin": str(pd.Timestamp(o64[j]).date()), "model": m, "reason": model})
                        continue
                    prev = self.fitted.get((m, r))
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            if m in NO_FORWARD or not hasattr(model, "forward"):   # fit every origin (3a intermittent; 3b CES)
                                mean = np.asarray(model.new().fit(y=hist).predict(h=steps)["mean"], dtype=float)[gap:]
                                self.fits += 1
                            else:
                                if j in refit_at or prev is None or prev[0] != key:
                                    prev = (key, slim(model.new().fit(y=hist))); self.fitted[(m, r)] = prev; self.fits += 1
                                mean = np.asarray(prev[1].forward(h=steps, y=hist)["mean"], dtype=float)[gap:]
                    except Exception as exc:          # a fit that fails is recorded, never silently replaced
                        self.fitted.pop((m, r), None)
                        skipped.append({"unique_id": p.ids[r], "origin": str(pd.Timestamp(o64[j]).date()), "model": m,
                                        "reason": f"fit failed: {type(exc).__name__}: {str(exc)[:100]}"})
                        continue
                    if not np.isfinite(mean).all():
                        skipped.append({"unique_id": p.ids[r], "origin": str(pd.Timestamp(o64[j]).date()), "model": m, "reason": "non-finite forecast"})
                        continue
                    out["model"].append(np.full(h, m, dtype=object)); out["row"].append(np.full(h, r))
                    out["origin"].append(np.full(h, j)); out["horizon"].append(hz)
                    out["ds"].append(targets[j]); out["yhat"].append(mean)
            seconds[m] = seconds.get(m, 0.0) + time.perf_counter() - t0
        return {k: (np.concatenate(v) if v else np.array([])) for k, v in out.items()}, skipped


def frame(parts: list[dict], panel: Panel, origins: list[pd.Timestamp]) -> pd.DataFrame:
    """Chunk outputs -> one long frame (model, unique_id, origin, ds, horizon, yhat), deterministic order."""
    parts = [x for x in parts if len(x["yhat"])]
    if not parts:
        return pd.DataFrame(columns=["model", "unique_id", "origin", "ds", "horizon", "yhat"])
    cat = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    ids = np.array(panel.ids, dtype=object)
    oo = np.array([pd.Timestamp(o).to_datetime64() for o in origins], dtype="datetime64[ns]")
    df = pd.DataFrame({"model": cat["model"], "unique_id": ids[cat["row"].astype(int)], "origin": oo[cat["origin"].astype(int)],
                       "ds": cat["ds"].astype("datetime64[ns]"), "horizon": cat["horizon"].astype(int), "yhat": cat["yhat"].astype(float)})
    return df.sort_values(["model", "unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
