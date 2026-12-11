"""Global LightGBM of the scale path (step 3a, SCALE_RESEARCH §3.3 / §5.1 change 5): ONE model across all series per
estimation, through MLForecast. A copy written for the scale path; `experiments.rq2._ml_model`, `evaluate.LGBM_PARAMS`
and the default path's LightGBM are not imported for fitting and not changed.

- Estimation follows the statistical candidates' schedule: estimated at the backtest origins in `refit_at` (weekly
  refit 8 = once), between them the fitted model is applied to the longer history (MLForecast `predict(new_df=...)`:
  the trained trees, features recomputed from the history known at that origin, no re-estimation). The tail only
  applies the backtest model; the issue re-estimates on all published data (as `issue_refit`). No 10-refit
  `pooled_w10`: ranges come from the same out-of-sample calibration as every other candidate.
- History per series = roll.history (rows up to the origin, values unpublished by its cutoff masked and forward-filled):
  the same leakage rule as the statistical candidates. A series needs Calendar.min_ml periods.
- Features: the Calendar's lags (+ its long seasonal lag), a rolling mean of lag 1 over Calendar.roll periods, the
  Calendar's date features. The target is divided per series by the mean of its last `season` known values at that
  origin (or of all of them, or 1 if they are all zero) and multiplied back: one model across very different levels.
  D6 (PROTOCOL_IOWA_OPS.md): that scale ("season", the default, kept for the case's runs) divides the whole history
  of an item that sold a few units in the last season by a tiny mean (item 917176: 2 bottles in 52 weeks, scale
  0.0385, its December 2021 weeks became targets of 8,008), and one sale leaving the 52-week window changes the
  training targets several-fold, so the retrained model's forecast for every item with zero recent lags jumped
  (x 405 between the Iowa cycles of 2025-12-01 and 2025-12-08). Scale "stable" (params["scale_lgbm_scale"], set by
  the product) divides by max(mean of the last season, mean of all known values): the history's mean is at most 1
  after scaling and the scale moves by about 1/n per new week.
- Objective (recorded rule, decided once from the data published before the first backtest origin):
  every value >= 0, every value an integer and at least one zero -> Tweedie (variance power 1.1, the setting common in
  M5 solutions; not tuned here); otherwise L2 regression.
- Threads: the scale path always trains with THREADS = 1, whatever params["workers"] is. `deterministic` and
  `force_row_wise` make LightGBM reproducible for a FIXED thread count only: its histogram sums are split per thread, so
  the thread count changes the last bits of the trees' leaf values. Measured on synthetic mix 10,000 (seed 20271401):
  n_jobs 1 vs 6 gave 1,005 of 320,000 backtest forecasts differing (max relative 4.0e-16), from 4,000 series up, none
  at 3,000 or fewer; that was the 1 vs 6 worker difference of SCALE_PATH §8.4. The model runs in the parent while the
  pool workers fit the statistical candidates (rule2._roll), so the single thread costs no wall time there.
- Added columns (PROTOCOL_IOWA_OPS.md addition D9, opt-in, params["scale_lgbm_exog"]): a table of per-period columns
  shared by every series (outside factors). Training row (series, ds) gets the table's row ds; the builder of the table
  guarantees that row ds uses only values available when the period before ds ended. For a forecast from origin o, a
  column listed as known in advance (calendar) takes its own row of each target period; every other column takes the
  row of the first period after o (its value as of the origin) for every target period. Without the parameter no column
  is added and the model, its inputs and its forecasts are exactly the default path's.
- Per-series added columns (PROTOCOL_IOWA_OPS.md addition D11 Part A, opt-in): when the table of
  params["scale_lgbm_exog"] has a `unique_id` column, its rows are per (series, period) instead of per period (own
  price). The same rules apply per series: training row (series, ds) gets the table's row (series, ds), built by its
  builder from values up to the period before ds; a forecast from origin o takes, for an as-of column, the row
  (series, o + 1) for every target period and, for a known-in-advance column, the row (series, target period). A
  table without `unique_id` is read exactly as before.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

from ..calendar import Calendar
from .panel import Panel
from .roll import history, origin_grid

NAME = "lgbm_global"
PARAMS = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 50, "subsample": 1.0,
          "colsample_bytree": 1.0, "random_state": 0, "deterministic": True, "force_row_wise": True, "verbose": -1}
TWEEDIE_POWER = 1.1
THREADS = 1                   # LightGBM n_jobs of the scale path, never the worker count (docstring)
SCALES = ("season", "stable")   # params["scale_lgbm_scale"]; "season" (the default) keeps the case's forecasts byte for byte


class Exog:
    """The added columns of one run (docstring, last point). `table`: indexed by period start, float columns;
    `known`: the columns known in advance."""

    def __init__(self, table: pd.DataFrame, known=()):
        t = table.copy()
        self.per_series = "unique_id" in t.columns          # D11: rows per (series, period); otherwise per period
        uid = t.pop("unique_id").astype(str).to_numpy() if self.per_series else None
        import re
        safe = {str(c): re.sub(r"[^A-Za-z0-9_]", "_", str(c)) for c in t.columns}   # LightGBM refuses JSON characters
        if len(set(safe.values())) != len(safe):
            raise SystemExit("scale path: added-column names collide after removing special characters")
        t.columns = [safe[str(c)] for c in t.columns]
        known = [safe.get(str(c), str(c)) for c in known]
        if self.per_series:
            t.index = pd.MultiIndex.from_arrays([uid, pd.DatetimeIndex(t.index).astype("datetime64[ns]")], names=["unique_id", "ds"])
            if not t.index.is_unique:
                raise SystemExit("scale path: the per-series added-column table needs one row per series and period")
            t = t.sort_index()
        else:
            t.index = pd.DatetimeIndex(t.index).astype("datetime64[ns]")
            if not t.index.is_unique or not t.index.is_monotonic_increasing:
                raise SystemExit("scale path: the added-column table needs one sorted row per period")
        self.t = t.astype(np.float32)
        self.cols = [str(c) for c in t.columns]
        self.known = [c for c in self.cols if c in set(known)]
        self.asof = [c for c in self.cols if c not in set(known)]
        if set(known) - set(self.cols):
            raise SystemExit("scale path: known-in-advance columns missing from the added-column table")

    def rows(self, ds: np.ndarray, names: np.ndarray | None = None) -> pd.DataFrame:
        """The table's rows at the periods `ds` (per-series table: at (names, ds)); NaN where the table has none."""
        d = pd.DatetimeIndex(ds).astype("datetime64[ns]")
        if self.per_series:
            return self.t.reindex(pd.MultiIndex.from_arrays([np.asarray(names, dtype=str), d])).reset_index(drop=True)
        return self.t.reindex(d).reset_index(drop=True)

    def future(self, uid: np.ndarray, o64, step, steps: int, names: np.ndarray | None = None) -> pd.DataFrame:
        """X_df for MLForecast.predict: per series in `uid` the periods o + 1 .. o + steps (`names`: the series' ids,
        needed by a per-series table)."""
        o = pd.Timestamp(o64)
        fut = pd.DatetimeIndex([o + step * k for k in range(1, steps + 1)]).astype("datetime64[ns]")
        if self.per_series:
            n = len(uid)
            nm = np.repeat(np.asarray(names, dtype=str), steps)
            dd = np.tile(fut.to_numpy(), n)
            v = self.t.reindex(pd.MultiIndex.from_arrays([nm, dd])).reset_index(drop=True)
            if self.asof:
                first = self.t.reindex(pd.MultiIndex.from_arrays([np.asarray(names, dtype=str), np.repeat(fut[:1].to_numpy(), n)]))
                v.loc[:, self.asof] = np.repeat(first[self.asof].to_numpy(), steps, axis=0)
            X = pd.DataFrame({"unique_id": np.repeat(uid, steps), "ds": dd})
            return pd.concat([X, v[self.cols].astype(np.float32)], axis=1)
        v = self.t.reindex(fut)
        if self.asof:
            v.loc[:, self.asof] = np.repeat(self.t.reindex(fut[:1])[self.asof].to_numpy(), steps, axis=0)
        n = len(uid)
        X = pd.DataFrame({"unique_id": np.repeat(uid, steps), "ds": np.tile(fut.to_numpy(), n)})
        vals = np.tile(v.to_numpy(np.float32), (n, 1))
        return pd.concat([X, pd.DataFrame(vals, columns=self.cols)], axis=1)


def exog_of(s: dict) -> "Exog | None":
    """The run's added columns from settings s["lgbm_exog"] = {"path", "sha256", "known"} (None: the default path)."""
    spec = (s or {}).get("lgbm_exog")
    if not spec:
        return None
    import hashlib
    from pathlib import Path
    raw = Path(spec["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise SystemExit("scale path: the added-column table does not match its recorded sha256")
    t = pd.read_parquet(spec["path"])
    return Exog(t.set_index("ds"), spec.get("known") or [])


def objective(panel: Panel, origin, cutoff: int) -> dict:
    o = pd.Timestamp(origin).to_datetime64()
    m = (panel.ds <= o) & (panel.avail <= min(int(cutoff), int(panel.now))) & ~panel.imputed
    v = panel.y[m]
    nonneg = bool(len(v) and (v >= 0).all()); integer = bool(len(v) and (v == np.round(v)).all()); zeros = bool((v == 0).any())
    obj = "tweedie" if nonneg and integer and zeros else "regression"
    return {"objective": obj, "rule": "tweedie if every value >= 0, every value an integer and at least one zero "
            "(data published before the first backtest origin); else regression (L2)",
            "nonnegative": nonneg, "integer": integer, "has_zeros": zeros, "values": int(len(v)),
            **({"tweedie_variance_power": TWEEDIE_POWER} if obj == "tweedie" else {})}


def lags(cal: Calendar) -> list[int]:
    return sorted(set(cal.lags) | ({cal.long_lag} if cal.long_lag else set()))


class GlobalLGBM:
    def __init__(self, panel: Panel, cal: Calendar, gap: int, h: int, threads: int, obj: dict, scale: str = "season",
                 exog: Exog | None = None):
        if scale not in SCALES:
            raise SystemExit(f"scale path: scale_lgbm_scale must be one of {', '.join(SCALES)}")
        self.p, self.cal, self.gap, self.h, self.threads, self.obj, self.scale = panel, cal, gap, h, int(threads), obj, scale
        self.exog = exog
        self.mf = None
        self.fits = 0
        self.keep_rows = max(lags(cal)) + cal.roll + 2       # rows a prediction needs (features use no more)

    def _model(self):
        import lightgbm as lgb
        from mlforecast import MLForecast
        from mlforecast.lag_transforms import RollingMean
        extra = {"objective": "tweedie", "tweedie_variance_power": TWEEDIE_POWER} if self.obj["objective"] == "tweedie" \
            else {"objective": "regression"}
        return MLForecast(models={NAME: lgb.LGBMRegressor(**PARAMS, **extra, n_jobs=self.threads)}, freq=self.cal.freq,
                          lags=lags(self.cal), lag_transforms={1: [RollingMean(window_size=self.cal.roll)]},
                          date_features=list(self.cal.date_features), num_threads=1)

    def _frame(self, o64, cut: int, only: np.ndarray | None, full: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list]:
        """(full history frame, last keep_rows per series, scale per row index, skips) at one origin. full = False (an
        origin that only predicts): the full frame is not built (None) and the last-rows frame is built directly, the
        same rows in the same order as full.groupby(unique_id).tail(keep_rows) (memory, SCALE_PATH §8.6)."""
        p, cal = self.p, self.cal
        ids, dss, ys, tails, sc, skipped = [], [], [], [], np.full(len(p.ids), np.nan), []
        rows = range(len(p.ids)) if only is None else only
        for r in rows:
            sl = p.series(r)
            ds, y, av = p.ds[sl], p.y[sl], p.avail[sl]
            t = int(np.searchsorted(ds, o64, side="right")) - 1
            if t < 0 or ds[t] != o64:
                continue                                    # recorded by the statistical candidates' skip list
            hist = history(y, av, t, min(cut, p.now))
            if len(hist) < cal.min_ml:
                skipped.append({"unique_id": p.ids[r], "origin": str(pd.Timestamp(o64).date()), "model": NAME,
                                "reason": f"fewer than {cal.min_ml} {cal.unit}s of history at this origin"})
                continue
            last = hist[-cal.season:]
            if self.scale == "stable":                      # D6: never below the mean of all known values
                s = max(float(last.mean()), float(hist.mean()))
                s = s if s > 0 else 1.0
            else:
                s = float(last.mean()) if last.mean() > 0 else (float(hist.mean()) if hist.mean() > 0 else 1.0)
            sc[r] = s
            if full:
                ids.append(np.full(len(hist), r, dtype=np.int64)); dss.append(ds[t + 1 - len(hist): t + 1]); ys.append(hist / s)
            else:
                k = min(len(hist), self.keep_rows)
                ids.append(np.full(k, r, dtype=np.int64)); dss.append(ds[t + 1 - k: t + 1]); ys.append((hist / s)[len(hist) - k:])
        if not ids:
            return pd.DataFrame(), pd.DataFrame(), sc, skipped
        df = pd.DataFrame({"unique_id": np.concatenate(ids), "ds": np.concatenate(dss), "y": np.concatenate(ys)})
        if self.exog is not None:                           # D9 added columns (none on the default path)
            names = np.asarray(p.ids, dtype=object)[df.unique_id.to_numpy()] if self.exog.per_series else None
            df = pd.concat([df, self.exog.rows(df.ds.to_numpy(), names)], axis=1)
        if not full:
            return None, df, sc, skipped
        tail = df.groupby("unique_id", sort=False).tail(self.keep_rows).reset_index(drop=True)
        return df, tail, sc, skipped

    def roll(self, origins: list, refit_at: set[int], seconds: dict, only: np.ndarray | None = None) -> tuple[dict, list[dict], int]:
        """Same contract as roll.Roller.roll for the one global model: column arrays and skips. `only`: series rows to
        forecast (and, at an estimation, to train on); None = all."""
        o64, cuts, targets = origin_grid(self.cal, origins, self.gap, self.h)
        steps = self.h + self.gap
        out = {"model": [], "row": [], "origin": [], "horizon": [], "ds": [], "yhat": []}
        skipped, fits0, t0 = [], self.fits, time.perf_counter()
        for j in range(len(origins)):
            fit = j in refit_at or self.mf is None
            df, tail, sc, sk = self._frame(o64[j], int(cuts[j]), only, full=fit)
            skipped += sk
            if tail.empty:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if fit:
                    self.mf = self._model().fit(df, static_features=[], dropna=False)
                    self.fits += 1
                del df
                if self.exog is None:
                    fc = self.mf.predict(h=steps, new_df=tail)
                else:
                    uid = tail.unique_id.drop_duplicates().to_numpy()
                    names = np.asarray(self.p.ids, dtype=object)[uid.astype(np.int64)] if self.exog.per_series else None
                    fc = self.mf.predict(h=steps, new_df=tail, X_df=self.exog.future(uid, o64[j], self.cal.step, steps, names))
            fc = fc.sort_values(["unique_id", "ds"], kind="mergesort")
            r = fc.unique_id.to_numpy(np.int64).reshape(-1, steps)[:, 0]
            yh = fc[NAME].to_numpy(float).reshape(-1, steps)[:, self.gap:] * sc[r][:, None]
            good = np.isfinite(yh).all(axis=1)
            for k in np.nonzero(~good)[0]:
                skipped.append({"unique_id": self.p.ids[int(r[k])], "origin": str(pd.Timestamp(o64[j]).date()), "model": NAME,
                                "reason": "non-finite forecast"})
            r, yh = r[good], yh[good]
            n = len(r)
            out["model"].append(np.full(n * self.h, NAME, dtype=object)); out["row"].append(np.repeat(r, self.h))
            out["origin"].append(np.full(n * self.h, j)); out["horizon"].append(np.tile(np.arange(1, self.h + 1), n))
            out["ds"].append(np.tile(targets[j], n)); out["yhat"].append(yh.reshape(-1))
        seconds[NAME] = seconds.get(NAME, 0.0) + time.perf_counter() - t0
        return {k: (np.concatenate(v) if v else np.array([])) for k, v in out.items()}, skipped, self.fits - fits0
