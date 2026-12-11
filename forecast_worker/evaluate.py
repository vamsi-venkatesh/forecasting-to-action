"""Candidate models, a frozen selection rule, and a single holdout evaluation (brief A3/A4, Phase 2).

Candidates (each skipped where unsuitable, and the skip is recorded):
  naive                 last observed value
  seasonal_naive_52     same week last year; only series with >= 104 weeks of history at the origin
  ets                   AutoETS, non-seasonal (a 52-period seasonal ETS is not appropriate for weekly data of
                        this length); StatsForecast's own intervals
  lgbm_lags             LightGBM on lags 1-4 (+ lag 52 where every series has >= 104 weeks), a 4-week rolling
                        mean and week-of-year; fixed, documented hyper-parameters (no tuning, so no inner
                        search to leak); conformal intervals built from the training data only
Protocol:
  1. Rolling-origin evaluation on data before the holdout, same data lag as the baselines (gap weeks).
  2. The selection RULE is written and hashed before any holdout forecast exists.
  3. The rule picks on the like-for-like population (every model forecast the same series, origins, weeks).
  4. The holdout (last `holdout_weeks`) is forecast once, for the selected model and the baselines only.
  Promotion into use is not done here: a person approves it in the engine.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import LEVEL, _load, _scale, check_gap, enough_history, training_at
from .calendar import WEEKLY, Calendar, horizon, of

LGBM_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 10,
               "subsample": 1.0, "colsample_bytree": 1.0, "random_state": 0, "n_jobs": 1, "verbose": -1}
INTERVAL_METHOD = "pooled_w10"        # chosen by the frozen interval study (forecast_worker/interval_study.py)
INTERVALS = {"lgbm_lags": {
    "method": "pooled_w10", "status": "not_validated",
    "summary": "Two frozen interval studies: for a nominal 80%, coverage was 80-84% on four weekly sets (three NordWerk "
               "realisations, UCI retail) but 58.0% on UCI Bike Sharing daily and 88.0% on four real daily German "
               "grid-load series (SMARD). The frozen rule needed 75-85% everywhere, so these ranges are NOT validated: "
               "read them as a rough indication. Nothing in planning uses them.",
    "evidence": "docs/forecast/evidence/intervals/test.json, docs/forecast/evidence/intervals-2/test.json"},
    "baselines": {"method": "StatsForecast model intervals", "status": "not_validated",
                  "summary": "The baselines' own intervals over-cover (91-99% in evaluation) and are wide."}}
# P5a: LightGBM settings chosen by time-ordered inner validation inside the training window before the first selection
# origin (thesis RQ2 §3: MASE 0.783 tuned vs 0.989 fixed on M4 monthly; reuses experiments.rq2.inner_select). A small
# bounded grid and a time budget keep product runs fast; the fixed LGBM_PARAMS setting is always scored first, so it
# is the fallback when the budget ends or history is too short. params["lgbm_tuning"] = "fixed" restores the old setting.
LGBM_TUNING = {"version": 1, "default": "inner_validation", "inner_windows": 3, "budget_seconds": 90,
               "transforms": ["none", "log1p", "diff1"],
               "param_sets": {"product": {}, "deeper": {"num_leaves": 31, "n_estimators": 300, "min_child_samples": 20},
                              "shallow": {"num_leaves": 7, "n_estimators": 400, "learning_rate": 0.03}},
               "lag_sets": "product lags; monthly also lags 1-12",
               "evidence": "docs/forecast/thesis/RESULTS_RQ2_DEV.md §3 (rq2_inner_validation-f8ece9543780)"}
RULE = {"version": 2, "metric": "mase", "population": "like_for_like",
        "select": "lowest MASE among candidates that beat the best valid simple baseline by >= 5%",
        "otherwise": "keep the best baseline", "min_improvement": 0.05, "holdout": "evaluated once, after the rule"}


def _stats(train: pd.DataFrame, h: int, ids: list[str], name: str, model, cal: Calendar = WEEKLY) -> pd.DataFrame:
    from statsforecast import StatsForecast
    sf = StatsForecast(models=[model], freq=cal.freq, n_jobs=1)
    fc = sf.forecast(h=h, df=train[train["unique_id"].isin(ids)][["unique_id", "ds", "y"]], level=[LEVEL])
    fc = fc.reset_index() if "unique_id" not in fc.columns else fc
    col = [c for c in fc.columns if c not in ("unique_id", "ds") and "-lo-" not in c and "-hi-" not in c][0]
    return pd.DataFrame({"model": name, "unique_id": fc["unique_id"], "ds": fc["ds"], "yhat": fc[col],
                         "lo": fc[f"{col}-lo-{LEVEL}"], "hi": fc[f"{col}-hi-{LEVEL}"]})


def _mlf(long: bool, cal: Calendar, settings: dict | None = None):
    if settings:                                    # an inner-validated setting (P5a): the thesis model builder
        from .experiments.rq2 import _ml_model
        return _ml_model(settings["lag_list"], settings["transform"], settings["lgbm"], cal)
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    lags = list(cal.lags) + ([cal.long_lag] if long and cal.long_lag else [])
    return MLForecast(models={"lgbm": lgb.LGBMRegressor(**LGBM_PARAMS)}, freq=cal.freq, lags=lags,
                      lag_transforms={1: [RollingMean(window_size=cal.roll)]}, date_features=list(cal.date_features),
                      num_threads=1)


def _lgbm(train: pd.DataFrame, h: int, ids: list[str], long: bool, cal: Calendar = WEEKLY,
          interval: str = "conformal_w3", settings: dict | None = None) -> pd.DataFrame:
    from mlforecast.utils import PredictionIntervals
    df = train[train["unique_id"].isin(ids)][["unique_id", "ds", "y"]]
    mf = _mlf(long, cal, settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if interval == "conformal_w3":
            mf.fit(df, prediction_intervals=PredictionIntervals(n_windows=3, h=h))
            fc = mf.predict(h, level=[LEVEL])
            lo, hi = fc[f"lgbm-lo-{LEVEL}"], fc[f"lgbm-hi-{LEVEL}"]
        elif interval == "point":
            mf.fit(df)
            fc = mf.predict(h)
            lo, hi = np.nan, np.nan
        else:
            from .intervals import pooled_bounds
            mf.fit(df)
            fc = mf.predict(h)
            lo, hi = pooled_bounds(df, fc, lambda: _mlf(long, cal, settings), h, cal, interval, LEVEL)
    return pd.DataFrame({"model": "lgbm_lags", "unique_id": fc["unique_id"], "ds": fc["ds"], "yhat": fc["lgbm"],
                         "lo": lo, "hi": hi})


def _forecast_at(panel: pd.DataFrame, origin, h: int, gap: int, models: set[str], cal: Calendar = WEEKLY,
                 interval: str = "conformal_w3", available_by=None, lgbm: dict | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """`lgbm`: an inner-validated LightGBM setting (None = the fixed LGBM_PARAMS, as every thesis run used)."""
    from statsforecast.models import AutoETS, Naive, SeasonalNaive
    train = training_at(panel, origin, gap, cal, available_by)
    lengths = train.groupby("unique_id").size()
    ids = sorted(lengths[lengths >= cal.min_any].index)
    seas = sorted(lengths[lengths >= cal.min_seasonal].index)
    ml_ids = sorted(lengths[lengths >= cal.min_ml].index)
    out, skipped = [], []
    steps = h + gap
    sm = cal.seasonal_model
    if "naive" in models:
        out.append(_stats(train, steps, ids, "naive", Naive(), cal))
    if sm in models and seas:
        out.append(_stats(train, steps, seas, sm, SeasonalNaive(season_length=cal.season), cal))
    if "ets" in models:
        if cal.name == "monthly":
            # Monthly business cycles have 12 periods, unlike the deliberately non-seasonal weekly ETS.
            seasonal_ids = sorted(set(ids) & set(seas))
            short_ids = sorted(set(ids) - set(seasonal_ids))
            for subset, season in ((seasonal_ids, 12), (short_ids, 1)):
                if subset:
                    out.append(_stats(train, steps, subset, "ets", AutoETS(season_length=season), cal))
        else:
            out.append(_stats(train, steps, ids, "ets", AutoETS(season_length=1), cal))
    # Further open-source statistical models (Nixtla StatsForecast, Apache-2.0). Seasonal where two seasons exist.
    from statsforecast.models import AutoARIMA, AutoCES, AutoTheta
    seasonal_ids = sorted(set(ids) & set(seas)); short_ids = sorted(set(ids) - set(seasonal_ids))
    extra = {"theta": AutoTheta, "arima": AutoARIMA, "ces": AutoCES}
    for name in [m for m in ("theta", "arima", "ces") if m in models or ("combo" in models and m != "arima")]:
        for subset, season in ((seasonal_ids, cal.season), (short_ids, 1)):
            if subset:
                frame = _stats(train, steps, subset, name, extra[name](season_length=season), cal)
                out.append(frame if name in models else frame.assign(model="_" + name))
    if "mstl" in models:
        # MSTL (StatsForecast, Apache-2.0): trend by non-seasonal AutoETS, seasons by STL; daily adds a yearly cycle
        # once a series has two years. Series without two full seasons are skipped and recorded.
        from statsforecast.models import MSTL
        yearly = sorted(i for i in seasonal_ids if cal.name == "daily" and lengths[i] >= 730)
        for subset, seasons in ((sorted(set(seasonal_ids) - set(yearly)), [cal.season]), (yearly, [cal.season, 365])):
            if subset:
                out.append(_stats(train, steps, subset, "mstl", MSTL(season_length=seasons, trend_forecaster=AutoETS(model="ZZN")), cal))
        skipped += [{"unique_id": sid, "origin": str(origin.date()), "model": "mstl", "reason": f"fewer than {cal.min_seasonal} {cal.unit}s of history at this origin"} for sid in short_ids]
    if "chronos" in models:
        from . import foundation
        why = foundation.available()
        if why:
            skipped += [{"unique_id": sid, "origin": str(origin.date()), "model": "chronos", "reason": why} for sid in ids]
        elif ids:
            out.append(foundation.forecast(train, steps, ids, cal.freq, LEVEL))
    if "combo" in models and "ets" not in models:
        for subset, season in ((seasonal_ids, cal.season if cal.name == "monthly" else 1), (short_ids, 1)):
            if subset:
                out.append(_stats(train, steps, subset, "_ets", AutoETS(season_length=season), cal))
    if "lgbm_lags" in models and ml_ids:
        long = bool(cal.long_lag) and len(ml_ids) > 0 and all(lengths[i] >= cal.long_lag * 2 + cal.min_ml for i in ml_ids)
        out.append(_lgbm(train, steps, ml_ids, long, cal, interval, lgbm))
    for sid in ids:
        if sid not in seas and sm in models:
            skipped.append({"unique_id": sid, "origin": str(origin.date()), "model": sm,
                            "reason": f"fewer than {cal.min_seasonal} {cal.unit}s of history at this origin"})
        if sid not in ml_ids and "lgbm_lags" in models:
            skipped.append({"unique_id": sid, "origin": str(origin.date()), "model": "lgbm_lags",
                            "reason": f"fewer than {cal.min_ml} {cal.unit}s of history at this origin"})
    fc = pd.concat(out, ignore_index=True)
    if "combo" in models:
        # Equal-weight ETS + Theta + CES; its ranges come from the separate calibration, never averaged quantiles.
        parts = fc[fc.model.isin(["ets", "_ets", "theta", "_theta", "ces", "_ces"])].assign(model=lambda x: x.model.str.lstrip("_"))
        mean = parts.groupby(["unique_id", "ds"]).agg(yhat=("yhat", "mean"), n=("model", "nunique")).reset_index()
        mean = mean[mean.n == 3].drop(columns="n").assign(model="combo", lo=np.nan, hi=np.nan)
        fc = pd.concat([fc[~fc.model.str.startswith("_")], mean], ignore_index=True)
    fc["step"] = fc.groupby(["model", "unique_id"]).cumcount() + 1
    fc = fc[fc["step"] > gap].copy()
    fc["horizon"] = fc["step"] - gap
    fc["origin"] = origin
    return fc.drop(columns="step"), skipped


def _grid(cal: Calendar, long: bool) -> list[dict]:
    product = list(cal.lags) + ([cal.long_lag] if long and cal.long_lag else [])
    lag_sets = {"product": product}
    if cal.name == "monthly" and product != list(range(1, 13)):
        lag_sets["full12"] = list(range(1, 13))
    out = [{"lags": ln, "lag_list": lags, "transform": tr, "params": pn, "lgbm": {**LGBM_PARAMS, **over}}
           for ln, lags in lag_sets.items() for tr in LGBM_TUNING["transforms"] for pn, over in LGBM_TUNING["param_sets"].items()]
    return out                                      # out[0] = the fixed product setting (product lags, none, product)


def tune_lgbm(panel: pd.DataFrame, origin, h: int, gap: int, cal: Calendar, params: dict, clock=None) -> dict:
    """Choose LightGBM settings by time-ordered inner validation on data up to `origin` only (the first selection
    origin, so neither selection nor holdout data is seen). Returns the receipt stored in the run's evidence:
    {method, settings (None = fixed LGBM_PARAMS), chosen, inner_scores, audit, seconds, budget_seconds, reason}."""
    import time
    clock = clock or time.perf_counter
    mode = params.get("lgbm_tuning") or LGBM_TUNING["default"]
    fixed = {"method": "fixed", "settings": None, "chosen": {"lags": "product", "transform": "none", "params": "product"},
             "lgbm_params": LGBM_PARAMS, "inner_scores": [], "policy": LGBM_TUNING}
    if mode == "fixed":
        return {**fixed, "reason": "fixed settings requested (lgbm_tuning = fixed)"}
    if mode != "inner_validation":
        raise SystemExit(f"unknown lgbm_tuning {mode!r}: use inner_validation or fixed")
    from .experiments.rq2 import inner_select
    train = training_at(panel, origin, gap, cal)
    lengths = train.groupby("unique_id").size()
    windows = int(LGBM_TUNING["inner_windows"])
    steps = h + gap
    step = max(1, steps // 2)
    need = cal.min_ml + windows * step + steps
    ids = sorted(lengths[lengths >= need].index)
    if not ids:
        return {**fixed, "reason": f"no series has the {need} {cal.unit}s inner validation needs: fixed settings kept"}
    long = bool(cal.long_lag) and all(lengths[i] >= cal.long_lag * 2 + cal.min_ml for i in ids)
    df = train[train["unique_id"].isin(ids)][["unique_id", "ds", "y"]]
    scale = pd.Series({sid: _scale(g["y"].to_numpy()) for sid, g in df.groupby("unique_id")}, dtype=float)
    budget = float(params.get("lgbm_tuning_budget_seconds") or LGBM_TUNING["budget_seconds"])
    grid, scores, audit, t0 = _grid(cal, long), [], {}, clock()
    for g in grid:
        if scores and clock() - t0 > budget:
            break
        if g["transform"] == "log1p" and (df["y"] < 0).any():
            scores.append({"lags": g["lags"], "transform": g["transform"], "params": g["params"], "inner_mase": None,
                           "skipped": "negative values: log1p undefined"})
            continue
        try:
            _, sc, audit = inner_select(df, origin, [g], steps, windows, step, scale, cal)
            v = sc[0]["inner_mase"]
            scores.append({**sc[0], "inner_mase": round(v, 6) if math.isfinite(v) else None})
        except (ValueError, ZeroDivisionError) as exc:                   # a setting that cannot fit is recorded
            scores.append({"lags": g["lags"], "transform": g["transform"], "params": g["params"], "inner_mase": None,
                           "skipped": str(exc)[:160]})
    scored = [i for i, x in enumerate(scores) if x.get("inner_mase") is not None]
    seconds = round(clock() - t0, 2)
    if not scored:
        return {**fixed, "reason": "no setting could be scored by inner validation: fixed settings kept", "inner_scores": scores,
                "seconds": seconds}
    best = min(scored, key=lambda i: scores[i]["inner_mase"])
    g = grid[best]
    return {"method": "inner_validation", "settings": None if best == 0 else {k: g[k] for k in ("lags", "lag_list", "transform", "params", "lgbm")},
            "chosen": {"lags": g["lags"], "lag_list": g["lag_list"], "transform": g["transform"], "params": g["params"]},
            "lgbm_params": g["lgbm"], "inner_scores": scores, "evaluated": len(scores), "grid_size": len(grid),
            "budget_seconds": budget, "seconds": seconds, "series": len(ids), "inner_windows": windows, "inner_step": step,
            "origin": str(pd.Timestamp(origin).date()), "audit": audit, "policy": LGBM_TUNING,
            "reason": f"lowest inner MASE {scores[best]['inner_mase']} of {len(scored)} scored settings"
                      + ("" if len(scores) == len(grid) else f" (time budget {budget:.0f} s reached after {len(scores)} of {len(grid)})")}


def origin_scales(panel: pd.DataFrame, frame: pd.DataFrame, cal: Calendar, gap: int) -> pd.Series:
    """Seasonal MASE scale per (series, origin): the mean absolute lag-`season` difference of that series' training
    window at that origin (experiments.metrics.seasonal_scale, Hyndman & Koehler 2006). Aligned to `frame`."""
    from .experiments.metrics import seasonal_scale
    cache = {}
    for o in sorted(frame["origin"].unique()):
        tr = training_at(panel, pd.Timestamp(o), gap, cal)
        for sid, g in tr.groupby("unique_id"):
            cache[(sid, pd.Timestamp(o))] = seasonal_scale(g["y"].to_numpy(), cal.season)
    return pd.Series([cache.get((u, pd.Timestamp(o)), math.nan) for u, o in zip(frame["unique_id"], frame["origin"])],
                     index=frame.index, dtype=float)


def _metrics(df: pd.DataFrame, scales: dict) -> dict:
    if df.empty:
        return {"n": 0, "mae": None, "bias": None, "mase": None, "coverage": None, "mean_width": None}
    err = df["yhat"] - df["y"]
    sc = df["unique_id"].map(scales)
    mase = (err.abs() / sc).where(sc.notna())
    ranged=df.dropna(subset=['lo','hi'])
    return {"n": int(len(df)), "mae": round(float(err.abs().mean()), 4), "bias": round(float(err.mean()), 4),
            "mase": round(float(mase.mean()), 4) if mase.notna().any() else None,
            "coverage": round(float(((ranged["y"] >= ranged["lo"]) & (ranged["y"] <= ranged["hi"])).mean()), 4) if len(ranged) else None,
            "mean_width": round(float((ranged["hi"] - ranged["lo"]).mean()), 4) if len(ranged) else None,
            **({"mase_seasonal": _smase(df, err)} if "s_m" in df else {})}


def _smase(df: pd.DataFrame, err: pd.Series) -> float | None:
    """P5a: standard seasonal MASE, scale per series AND origin (`s_m`, see origin_scales); an ADDITIONAL field, the
    product's `mase` (one lag-1 scale per series) is unchanged."""
    v = (err.abs() / df["s_m"]).replace([np.inf, -np.inf], np.nan)
    return round(float(v.mean()), 4) if v.notna().any() else None


def _like_for_like(scored: pd.DataFrame, scales: dict) -> tuple[dict, dict]:
    keys = ["unique_id", "origin", "ds"]
    sets = [set(map(tuple, g[keys].astype(str).to_numpy())) for _, g in scored.groupby("model")]
    common = set.intersection(*sets) if sets else set()
    mask = scored[keys].astype(str).apply(tuple, axis=1).isin(common)
    pop = {"points": len(common), "series": sorted({c[0] for c in common})}
    return pop, {m: _metrics(g, scales) for m, g in scored[mask].groupby("model")}


def select(comparable: dict) -> dict:
    """The frozen rule, applied to cross-validation results only."""
    def valid(v):
        score = v.get("mase")
        return isinstance(score, (int, float)) and math.isfinite(score) and score >= 0
    baselines = {k: v for k, v in comparable.items()
                 if (k == "naive" or k.startswith("seasonal_naive_")) and valid(v)}
    if not baselines:
        raise SystemExit("no valid baseline MASE on the comparable population; a model cannot be selected")
    best_base = min(baselines, key=lambda k: baselines[k]["mase"])
    base, base_mase = best_base, baselines[best_base]["mase"]
    winners = {k: v for k, v in comparable.items()
               if k != "naive" and not k.startswith("seasonal_naive_") and valid(v) and base_mase > 0
               and v["mase"] <= base_mase * (1 - RULE["min_improvement"])}
    if winners:
        chosen = min(winners, key=lambda k: winners[k]["mase"])
        return {"selected": chosen, "reason": f"MASE {winners[chosen]['mase']} vs {base} {base_mase} "
                                              f"({(1 - winners[chosen]['mase'] / base_mase) * 100:.1f}% better)"}
    return {"selected": best_base, "reason": f"no candidate beat {base} (MASE {base_mase}) by "
                                             f"{RULE['min_improvement'] * 100:.0f}%: the baseline stays"}


def evaluate(data: Path, out: Path, params: dict) -> dict:
    from . import calibration, driver_model
    cal = of(params)
    policy_version = int(params.get("interval_policy") or calibration.DEFAULT_POLICY["version"])
    panel, info = _load(data, params.get("answers") or {}, cal)
    panel=panel[panel.available_at.isna() | (panel.available_at<=pd.Timestamp.now(tz='UTC'))]
    h, gap, holdout, n_origins = horizon(params, cal)
    models = set(params.get("models") or ["naive", cal.seasonal_model, "ets", "theta", "ces", "combo", "lgbm_lags"])
    interval = params.get("interval_method") or INTERVAL_METHOD
    last = panel["ds"].max()
    cut_end = last - cal.periods(holdout)
    spacing=calibration.DEFAULT_POLICY['calibration_spacing'][cal.name]
    windows=calibration.DEFAULT_POLICY['calibration_windows'];windows=windows[cal.name] if isinstance(windows,dict) else windows
    cal_origins = [cut_end - cal.periods(h + gap + k*spacing) for k in range(windows)][::-1]
    selection_end = cal_origins[0] - cal.periods(gap)
    origins = [selection_end - cal.periods(h + gap + k) for k in range(n_origins)][::-1]
    separated = origins[0] >= panel.ds.min() + cal.periods(cal.min_any)
    if not separated:
        selection_end = cut_end
        origins = [cut_end - cal.periods(h + gap + k) for k in range(n_origins)][::-1]
    # a gap below the data lag measured on rows up to the first origin is refused
    enough_history(panel, origins[0], cal, h=h, gap=gap, holdout=holdout, n_origins=n_origins)
    info = {**info, **check_gap(panel, gap, cal, before=origins[0]), "frequency": cal.name, "interval_method": interval}
    tuning = tune_lgbm(panel, origins[0], h, gap, cal, params) if "lgbm_lags" in models else None
    lg = tuning["settings"] if tuning else None
    (out / "lgbm_settings.json").write_text(json.dumps({"settings": lg, "receipt": tuning}, indent=1, default=str) + "\n")
    decision_cutoff=pd.Timestamp((cal_origins[0]+cal.periods(gap+1)) if separated else (cut_end+cal.step),tz='UTC')
    scales = {sid: _scale(g[(g["ds"] <= selection_end)&(g.available_at<=decision_cutoff)]["y"].to_numpy()) for sid, g in panel.groupby("unique_id")}
    cv, skipped = [], []
    from .progress import report
    for i, origin in enumerate(origins):
        report('cross-validation', i, len(origins), f"{len(models)} models forecast from {origin.date()}")
        fc, sk = _forecast_at(panel, origin, h, gap, models, cal, interval, lgbm=lg)
        cv.append(fc)
        skipped += sk
    cv = pd.concat(cv).merge(panel, on=["unique_id", "ds"], how="left")
    cv = cv[cv["y"].notna() & ~cv["imputed"] & (cv.available_at<=decision_cutoff)]
    cv["s_m"] = origin_scales(panel, cv, cal, gap)          # P5a: seasonal MASE scale per series and origin
    normal = cv[~cv["stockout"]]
    pop, comparable = _like_for_like(normal, scales)
    report('selection', len(origins), len(origins), 'scoring every model on the same points; freezing the choice')
    # ---- freeze the rule and the choice BEFORE any holdout forecast exists ----
    decision = select(comparable)
    base_model=decision['selected']
    indicators=pd.read_csv(data/'indicators.csv') if (data/'indicators.csv').exists() else pd.DataFrame()
    driver_cv=None;driver_cv_control=None;driver_cv_active=[]
    driver_cv_evidence=None
    if separated and cal.name=='monthly' and not indicators.empty and params.get('allow_drivers',True):
        point=normal[normal.model==base_model].drop(columns=['y','imputed','stockout','available_at'],errors='ignore')
        driver_cv,driver_cv_active=driver_model.augment(point,panel,indicators,cal,gap)
        driver_cv_control,_=driver_model.augment(point,panel,indicators,cal,gap,control=True)
        driver_cv=driver_cv.merge(panel,on=['unique_id','ds'],how='left');driver_cv_control=driver_cv_control.merge(panel,on=['unique_id','ds'],how='left')
        evidence=driver_model.evidence(driver_cv,cv[cv.model==base_model],driver_cv_control,driver_cv_active)
        driver_cv_evidence={k:v for k,v in evidence.items() if k!='policy'}
        if evidence.get('eligible'):
            decision={'selected':'driver_direct','reason':f"Point-in-time driver model improves {base_model} CV MAE by {evidence['uplift_pct']:.1f}%; final holdout qualification still required."}
            cv=pd.concat([cv,driver_cv],ignore_index=True)
            normal=cv[~cv.stockout]
            comparable['driver_direct']=_metrics(driver_cv,scales)
    frozen = {"rule": RULE, "cv_comparable": comparable, "decision": decision,
              "lgbm_params": (tuning or {}).get("lgbm_params", LGBM_PARAMS),
              "lgbm_tuning": {k: v for k, v in tuning.items() if k != "seconds"} if tuning else None,   # timing is not frozen
              "calendar": {"frequency": cal.name, "season": cal.season, "horizon": h, "gap": gap},
              "ets": "seasonal 12 with >=24 monthly observations; otherwise non-seasonal",
              "uncertainty_policy":calibration.policy_record(policy_version),"driver_policy":driver_model.POLICY,
              "driver_base_model":base_model,"driver_cv_evidence":driver_cv_evidence,"protocol":"selection → calibration → untouched holdout" if separated else "insufficient history for a separate calibration block"}
    frozen_sha = hashlib.sha256(json.dumps(frozen, sort_keys=True, default=str).encode()).hexdigest()
    (out / "selection_frozen.json").write_text(json.dumps({**frozen, "sha256": frozen_sha}, indent=1, default=str) + "\n")
    # ---- holdout: once, for the selected model and the baselines ----
    # Calibration radii are frozen before the first holdout forecast/actual is read.
    uncertainty=None;calibration_fc=pd.DataFrame()
    if separated:
        first_test_cutoff=pd.Timestamp(cut_end+cal.step,tz='UTC')
        report('calibration', 0, len(cal_origins), f'{len(cal_origins)} later origins measure the range width')
        calibration_parts=[]
        for k,o in enumerate(cal_origins):
            if k%3==0:report('calibration', k, len(cal_origins), f'range test origin {o.date()}')
            calibration_parts.append(_forecast_at(panel,o,h,gap,{base_model if decision['selected']=='driver_direct' else decision['selected']},cal,'point',lgbm=lg)[0])
        calibration_fc=pd.concat(calibration_parts,ignore_index=True)
        if decision['selected']=='driver_direct':calibration_fc,_=driver_model.augment(calibration_fc,panel,indicators,cal,gap)
        calibration_fc=calibration_fc.merge(panel,on=['unique_id','ds'],how='left')
        calibration_fc=calibration_fc[calibration_fc.y.notna()&~calibration_fc.imputed&~calibration_fc.stockout&(calibration_fc.available_at<=first_test_cutoff)]
        if calibration.needs_sigma(policy_version):calibration_fc=calibration.attach_sigma(calibration_fc,panel,cal,gap)
        uncertainty=calibration.fit(calibration_fc,data,decision['selected'],cal.name,h,gap,first_test_cutoff.isoformat(),sorted(panel.unique_id.unique()),{k:params.get(k) for k in ('unit','target_kind','currency','spec_version')},policy=policy_version)
        (out/'uncertainty_frozen.json').write_text(json.dumps(uncertainty,indent=1)+'\n')
    ho_models = {base_model, "naive", cal.seasonal_model} & models
    report('holdout', 0, holdout // h, 'one look at the untouched final periods')
    ho_origins = [cut_end - cal.periods(gap) + cal.periods(h * k) for k in range(holdout // h)]
    ho = pd.concat([_forecast_at(panel, o, h, gap, ho_models, cal, interval, lgbm=lg)[0] for o in ho_origins]).merge(panel, on=["unique_id", "ds"], how="left")
    ho = ho[ho["y"].notna() & ~ho["imputed"] & (ho["ds"] > cut_end)]
    ho["s_m"] = origin_scales(panel, ho, cal, gap)
    driver_validation=None
    if decision['selected']=='driver_direct':
        points=ho[ho.model==base_model].drop(columns=['y','imputed','stockout','available_at'],errors='ignore')
        driver_ho,active=driver_model.augment(points,panel,indicators,cal,gap)
        control,_=driver_model.augment(points,panel,indicators,cal,gap,control=True)
        driver_ho=driver_ho.merge(panel,on=['unique_id','ds'],how='left');control=control.merge(panel,on=['unique_id','ds'],how='left')
        driver_validation=driver_model.evidence(driver_ho[~driver_ho.stockout],ho[(ho.model==base_model)&~ho.stockout],control[~control.stockout],active)
        ho=pd.concat([ho,driver_ho],ignore_index=True)
        contract={'policy':driver_model.POLICY,'base_model':base_model,'indicator_ids':sorted(indicators.indicator_id.unique()),'selection_sha256':frozen_sha,'validation':driver_validation}
        (out/'driver_model.json').write_text(json.dumps(contract,indent=1)+'\n')
    if uncertainty and calibration.needs_sigma(policy_version):ho=calibration.attach_sigma(ho,panel,cal,gap)
    uncertainty_report=calibration.audit(uncertainty,ho[(ho.model==decision['selected'])&~ho.stockout]) if uncertainty else {'status':'insufficient history for separate calibration','by_horizon':[],'nodes':[],'policy':calibration.DEFAULT_POLICY}
    late_fc=pd.DataFrame()
    if uncertainty and policy_version>=9:
        # item 12 (policy v9): AFTER the holdout test, forecast every later origin whose 1-step target is published, then
        # (a) the prequential record over all calibration + later origins, (b) the issue-time radii on the latest errors
        late_origins=[]
        while cal_origins[-1]+cal.periods(spacing*(len(late_origins)+1))<=last-cal.periods(gap+1):late_origins.append(cal_origins[-1]+cal.periods(spacing*(len(late_origins)+1)))
        report('recalibration',0,max(len(late_origins),1),f'{len(late_origins)} later origins: ranges calibrated on the latest published errors')
        parts=[]
        for k,o in enumerate(late_origins):
            if k%3==0:report('recalibration',k,len(late_origins),f'later origin {o.date()}')
            parts.append(_forecast_at(panel,o,h,gap,{base_model if decision['selected']=='driver_direct' else decision['selected']},cal,'point',lgbm=lg)[0])
        if parts:
            late_fc=pd.concat(parts,ignore_index=True)
            if decision['selected']=='driver_direct':late_fc,_=driver_model.augment(late_fc,panel,indicators,cal,gap)
            late_fc=late_fc.merge(panel,on=['unique_id','ds'],how='left')
            late_fc=late_fc[late_fc.y.notna()]
            late_fc=late_fc[~late_fc.imputed.astype(bool)&~late_fc.stockout.astype(bool)]
        rows=pd.concat([calibration_fc,late_fc],ignore_index=True)
        rows=rows[rows.unique_id.isin(uncertainty['series'])]
        cutoff_of=lambda o:pd.Timestamp(pd.Timestamp(o)+cal.periods(gap+1),tz='UTC')
        scored=calibration.prequential_v9(rows,cutoff_of,uncertainty['policy'],cal.name)
        record=calibration.record_v9(scored,uncertainty['policy'],h)
        issue_cut=rows.available_at.max() if len(rows) else first_test_cutoff
        issue=calibration.issue_calibration_v9(rows,uncertainty,issue_cut)
        holdout_audit=uncertainty_report
        keep=('by_method','nodes','series_methods','fallback_series','frozen_sha256','policy','qualification')
        uncertainty_report={**{k:holdout_audit[k] for k in keep if k in holdout_audit},**record,'holdout_audit':holdout_audit,'issue_calibration':issue,
                            'qualification':uncertainty['policy']['qualification'],
                            'scope':'The range verdict is the prequential record: at every evaluated origin the range was built only from '
                                    'errors whose targets were already published, then scored on its target. Per horizon an exact '
                                    'binomial test on the design-effect sample, Holm across horizons; per series the same, Holm across '
                                    'series. The issued ranges are refitted on the latest published errors (holdout period included), '
                                    'so the holdout test (holdout_audit) used an earlier radius. Not a per-series or future guarantee.'}
        pd.DataFrame(scored).to_csv(out/'prequential_ranges.csv',index=False,float_format='%.6f')
    (out/'uncertainty_report.json').write_text(json.dumps(uncertainty_report,indent=1)+'\n')
    if uncertainty:
        selected=ho.model==decision['selected'];bounded=calibration.apply_leaf(ho[selected],uncertainty)
        ho.loc[selected,['lo','hi']]=bounded[['lo','hi']]
    ho_pop, ho_comp = _like_for_like(ho[~ho["stockout"]], scales)
    report = {
        "population": {"origins": [str(o.date()) for o in origins], "holdout_from": str((cut_end + cal.step).date()),
                       "holdout_origins": [str(o.date()) for o in ho_origins], "series": sorted(panel["unique_id"].unique()),
                       "horizon_weeks": h, "gap_weeks": gap, "interval_level": LEVEL, **info},
        "cross_validation": {"comparable_population": pop, "comparable": comparable,
                             "per_model": {m: {"overall": _metrics(g, scales),
                                               "by_horizon": {int(k): _metrics(v, scales) for k, v in g.groupby("horizon")},
                                               "by_series": {k: _metrics(v, scales) for k, v in g.groupby("unique_id")},
                                               "stockout_weeks": _metrics(cv[(cv["model"] == m) & cv["stockout"]], scales)}
                                           for m, g in normal.groupby("model")}},
        "selection": {**decision, "frozen_sha256": frozen_sha, "rule": RULE, "lgbm_tuning": tuning},
        "intervals": INTERVALS,"uncertainty":uncertainty_report,"drivers":driver_validation,
        "promotion_eligible":driver_validation is None or driver_validation['eligible'],
        "holdout": {"population": ho_pop, "comparable": ho_comp},
        "skipped": skipped,
        "note": "Intervals: statistical models' own; LightGBM conformal from training windows. Negative interval "
                "bounds are reported as produced (not clipped). Promotion requires a person's approval."}
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    fc_out = pd.concat([cv.assign(split="cv"), calibration_fc.assign(split='calibration'), ho.assign(split="holdout")]+([late_fc.assign(split='late_calibration')] if len(late_fc) else []))
    fc_out = fc_out[["split", "model", "origin", "unique_id", "ds", "horizon", "yhat", "lo", "hi", "y", "imputed", "stockout"]]
    fc_out["origin"], fc_out["ds"] = pd.to_datetime(fc_out["origin"]).dt.date.astype(str), pd.to_datetime(fc_out["ds"]).dt.date.astype(str)
    fc_out.sort_values(["split", "model", "unique_id", "origin", "ds"]).to_csv(out / "evaluation_forecasts.csv", index=False, float_format="%.6f")
    from .test_report import render
    summary_for_report = {"selected": decision["selected"], "frequency": cal.name, "horizon": h, "frozen_sha256": frozen_sha}
    (out / "forecast_test_report.html").write_text(render(data, report, summary_for_report, ho, bool(params.get("fixture"))))
    return {"outputs": ["evaluation_report.json", "selection_frozen.json", "evaluation_forecasts.csv",'uncertainty_report.json',"forecast_test_report.html","lgbm_settings.json"]+(['uncertainty_frozen.json'] if uncertainty else [])+(['prequential_ranges.csv'] if len(late_fc) else [])+(['driver_model.json'] if driver_validation is not None else []),
            "summary": {"frequency": cal.name, "horizon": h, "gap": gap, "selected": decision["selected"], "reason": decision["reason"], "frozen_sha256": frozen_sha,
                        "cv_comparable": comparable, "holdout_comparable": ho_comp, "origins": len(origins),
                        'promotion_eligible':report['promotion_eligible'],'driver_validation':driver_validation,'uncertainty_status':uncertainty_report['status'],
                        'lgbm_tuning':{k:(tuning or {}).get(k) for k in ('method','chosen','reason','seconds')} if tuning else None}}
