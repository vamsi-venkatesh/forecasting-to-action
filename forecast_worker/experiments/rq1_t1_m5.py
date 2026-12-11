"""T1 Part B (PROTOCOL_T1.md section 2): predictors known in advance, on M5 (development period only).

Kind `rq1_t1_m5`. M5 laptop subset (100 items, seed 20261112, 1,000 item-store series), daily, gap 0, harness
origins (8, 28 days apart, the last one's 28-day window ends on 2016-05-22, the last development day). The run refuses
when the reserved block (from 2016-05-23) was opened; the calendar and price helpers keep only days before it
(`dev_calendar`), and `panel` (the loader's unfiltered table) is never used.

Model: pooled LightGBM via MLForecast (recursive, one model per origin and variant), inner validation as the harness's
M5 `lgbm_tuned` (rq3_inventory_m5: grid of 2 lag sets x 2 target transforms x 2 parameter sets, 3 inner windows 7 days
apart, h = 28, inner score = mean |y - yhat| / s_7 inside the training window), chosen per origin x variant from the
same grid. Training rows: the last `train_days` (730) days up to the origin, series with >= 109 days there
(cal.min_ml 60 + 3 x 7 + 28, the inner-validation need); identical for every variant.

Feature encoding (fixed before any run; RESULTS_T1_DEV.md, method):
  H  sales lags (the grid's lag set), rolling means of lag 1 over 7 and 28 days, day of week, day of month, month.
  E  for the TARGET day (the row's own date; MLForecast's dynamic exogenous columns): ev_any (1 if event_name_1 or _2),
     ev_type_Cultural / _National / _Religious / _Sporting (1 if event_type_1 or _2 is that type), ev_name1, ev_name2
     (integer codes of the sorted development-period names, 0 = none).
  S  snap: the SNAP flag of the store's state for the target day.
  P  price_norm = sell_price of the target day's week / the item-store's highest weekly price in the training window
     (weeks up to the origin's week). Training rows: their own week's price. Forecast rows: P_last = the origin week's price on every target day
     (known at the forecast date); P_real = the realized price of the target day's week ("planned-price scenario /
     oracle"). One fitted model, two forecast inputs.
Controls: H+E+S~shift14 (E and S columns of day d = the real values of day d - 14, i.e. moved 14 days later; 0 before
the calendar starts); H+Erand_k+S (k = 0..9): each year's real event days placed at the same number of uniformly
random dates of that year (seed per draw from the config), names/types kept in date order; SNAP real.
Reference models: seasonal naive (7) and the harness's `ets` (daily: non-seasonal AutoETS), full history to the origin.
Error (PROTOCOL.md section 5, M5 RMSSE): squared scale s2 = mean squared first difference of the item-store's whole
history up to the origin; point loss sse = (y - yhat)^2 / s2; RMSSE = per series sqrt(mean sse over its points), then
the mean over series. MASE (s_7) reported for reading.
Confirmatory (the only T1 claim): lgbm:H+E+S vs lgbm:H, loss = mean sse over the band's days per (origin, series),
bands 1-7 / 8-14 / 15-28, Holm over the 3; verdict needs Holm rejection AND a block-bootstrap interval excluding 0.
"""
from __future__ import annotations

import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..baseline import training_at
from . import datasets as D
from . import metrics as M
from . import models as MD
from .rq1_iowa import _NoNetwork
from .rq1_t1_monthly import stability
from .rq2 import OUT, _f, _write, grid_of, run_family
from .significance import verdict

EV_TYPES = ("Cultural", "National", "Religious", "Sporting")
E_COLS = ["ev_any"] + [f"ev_type_{t}" for t in EV_TYPES] + ["ev_name1", "ev_name2"]
S_COLS = ["snap"]
P_COLS = ["price_norm"]
BANDS = {"1-7": (1, 7), "8-14": (8, 14), "15-28": (15, 28)}
REAL = "lgbm:H+E+S+P_real (planned-price scenario / oracle)"


# ------------------------------------------------------------------------------------------- calendar / prices
def dev_calendar(raw: pd.DataFrame, reserved_start) -> pd.DataFrame:
    """calendar.csv of this mirror (row k = day d_k, no `d` column) cut to days BEFORE the reserved block."""
    cal = raw.copy()
    cal["ds"] = pd.to_datetime(cal["date"])
    cal = cal[cal["ds"] < pd.Timestamp(reserved_start)].reset_index(drop=True)
    if (cal["ds"] >= pd.Timestamp(reserved_start)).any():
        raise SystemExit("refused: a reserved day entered the calendar")
    for c in ("event_name_1", "event_type_1", "event_name_2", "event_type_2"):
        cal[c] = cal[c].where(cal[c].notna() & (cal[c].astype(str) != "NA"), None)
    return cal


def event_features(cal: pd.DataFrame) -> pd.DataFrame:
    names = sorted(set(cal.event_name_1.dropna()) | set(cal.event_name_2.dropna()))
    code = {n: i + 1 for i, n in enumerate(names)}
    out = pd.DataFrame({"ds": cal.ds})
    out["ev_any"] = (cal.event_name_1.notna() | cal.event_name_2.notna()).astype(int).to_numpy()
    for t in EV_TYPES:
        out[f"ev_type_{t}"] = ((cal.event_type_1 == t) | (cal.event_type_2 == t)).astype(int).to_numpy()
    out["ev_name1"] = cal.event_name_1.map(code).fillna(0).astype(int).to_numpy()
    out["ev_name2"] = cal.event_name_2.map(code).fillna(0).astype(int).to_numpy()
    return out


def snap_features(cal: pd.DataFrame) -> pd.DataFrame:
    parts = [pd.DataFrame({"ds": cal.ds, "state_id": st, "snap": cal[f"snap_{st}"].astype(int)}) for st in ("CA", "TX", "WI")]
    return pd.concat(parts, ignore_index=True)


def shift_later(feat: pd.DataFrame, cols: list[str], days: int = 14) -> pd.DataFrame:
    """Value at day d = the real value at day d - days (the information moved `days` later); 0 where d - days is
    before the calendar. `feat` has a ds column (and optionally state_id)."""
    keys = [c for c in feat.columns if c not in cols and c != "ds"]
    src = feat.assign(ds=feat.ds + pd.Timedelta(days=days))
    out = feat[["ds"] + keys].merge(src[["ds"] + keys + cols], on=["ds"] + keys, how="left")
    out[cols] = out[cols].fillna(0).astype(int)
    return out


def random_event_calendar(cal: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Each calendar year's event rows (days with event_name_1) moved to as many uniformly random days of that year
    (without replacement), kept in date order. SNAP and everything else unchanged."""
    rng = np.random.default_rng(seed)
    out = cal.copy()
    ev = ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]
    out[ev] = None
    for y, g in cal.groupby(cal.ds.dt.year, sort=True):
        real = g[g.event_name_1.notna()]
        if real.empty:
            continue
        pos = np.sort(rng.choice(g.index.to_numpy(), size=len(real), replace=False))
        out.loc[pos, ev] = real[ev].to_numpy()
    return out


def daily_prices(prices: pd.DataFrame, cal: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """unique_id (item_store), ds, wm_yr_wk, sell_price for the development days only."""
    p = prices.assign(unique_id=prices.item_id + "_" + prices.store_id)
    p = p[p.unique_id.isin(ids)][["unique_id", "wm_yr_wk", "sell_price"]]
    days = cal[["ds", "wm_yr_wk"]]
    return days.merge(p, on="wm_yr_wk", how="inner")


def price_norm(pd_: pd.DataFrame, origin, days: pd.DatetimeIndex, how: str) -> pd.DataFrame:
    """price_norm for `days`: how='own' = the day's own week price; how='last' = the origin week's price on every
    day. Denominator: the item-store's highest weekly price over the weeks of `pd_` up to the origin's week (the
    caller passes the training window and the forecast days, so: the highest price in the training window)."""
    origin = pd.Timestamp(origin)
    wk0 = int(pd_.loc[pd_.ds == origin, "wm_yr_wk"].iloc[0]) if (pd_.ds == origin).any() else None
    known = pd_[pd_.wm_yr_wk <= wk0] if wk0 is not None else pd_.iloc[0:0]
    den = known.groupby("unique_id").sell_price.max()
    sel = pd_[pd_.ds.isin(days)][["unique_id", "ds", "sell_price"]]
    if how == "last":
        last = pd_[pd_.ds == origin].set_index("unique_id").sell_price
        sel = sel.assign(sell_price=sel.unique_id.map(last))
    elif how != "own":
        raise ValueError(how)
    return sel.assign(price_norm=sel.sell_price / sel.unique_id.map(den))[["unique_id", "ds", "price_norm"]]


# ------------------------------------------------------------------------------------------------ the model
def make_model(lags, transform, params, cal):
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from mlforecast.target_transforms import GlobalSklearnTransformer
    from sklearn.preprocessing import FunctionTransformer
    tt = {"none": None, "log1p": [GlobalSklearnTransformer(FunctionTransformer(func=np.log1p, inverse_func=np.expm1))]}[transform]
    return MLForecast(models={"lgbm": lgb.LGBMRegressor(**params)}, freq=cal.freq, lags=list(lags),
                      lag_transforms={1: [RollingMean(window_size=7), RollingMean(window_size=28)]},
                      date_features=["dayofweek", "day", "month"], target_transforms=tt, num_threads=1)


def inner_select(train, origin, grid, h, windows, step, scale, cal):
    """rq2.inner_select with the exogenous columns kept DYNAMIC (static_features=[]): validation windows inside the
    training window only."""
    if train["ds"].max() > pd.Timestamp(origin):
        raise SystemExit("inner validation was handed data after the outer origin")
    scores = []
    for g in grid:
        mf = make_model(g["lag_list"], g["transform"], g["lgbm"], cal)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = mf.cross_validation(df=train, n_windows=windows, h=h, step_size=step, refit=True, static_features=[])
        s = ((cv["y"] - cv["lgbm"]).abs() / cv["unique_id"].map(scale)).replace([np.inf, -np.inf], np.nan).mean()
        scores.append({"lags": g["lags"], "transform": g["transform"], "params": g["params"], "inner_mase": float(s),
                       "max_validation_ds": str(cv["ds"].max().date())})
    best = int(np.nanargmin([s["inner_mase"] for s in scores]))
    return grid[best], scores


def exog_for(variant: dict, frame: pd.DataFrame, feats: dict) -> pd.DataFrame:
    """frame: unique_id, ds (+ y). Adds the variant's exogenous columns for each row's own date."""
    out = frame
    if variant["E"]:
        out = out.merge(feats["E"][variant["E"]], on="ds", how="left")
    if variant["S"]:
        out = out.merge(feats["S"][variant["S"]], on=["ds", "state_id"], how="left")
    return out


def variants(seeds: list[int]) -> dict:
    v = {"H": {"E": None, "S": None, "P": False}, "H+E": {"E": "real", "S": None, "P": False},
         "H+S": {"E": None, "S": "real", "P": False}, "H+E+S": {"E": "real", "S": "real", "P": False},
         "H+E+S+P": {"E": "real", "S": "real", "P": True}, "H+E+S~shift14": {"E": "shift14", "S": "shift14", "P": False}}
    for k, _ in enumerate(seeds):
        v[f"H+Erand{k}+S"] = {"E": f"rand{k}", "S": "real", "P": False}
    return v


def fit_task(args):
    """One origin x one variant: inner selection, final fit on all training rows, 28-day forecast(s), gains."""
    o, vname, var, train, future, feats, prices, grid, P, cal, state_of = args
    o = pd.Timestamp(o)
    tr = exog_for(var, train.assign(state_id=train.unique_id.map(state_of)), feats).drop(columns="state_id")
    fu = exog_for(var, future.assign(state_id=future.unique_id.map(state_of)), feats).drop(columns="state_id")
    if var["P"]:
        tr = tr.merge(price_norm(prices, o, pd.DatetimeIndex(sorted(tr.ds.unique())), "own"), on=["unique_id", "ds"], how="left")
    scale = train.groupby("unique_id")["y"].apply(lambda g: M.seasonal_scale(g.to_numpy(), cal.season))
    t0 = time.perf_counter()
    best, scores = inner_select(tr, o, grid, int(P["hmax"]), int(P["lgbm_grid"]["inner_windows"]), int(P["lgbm_grid"]["inner_step"]), scale, cal)
    mf = make_model(best["lag_list"], best["transform"], best["lgbm"], cal)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mf.fit(tr, static_features=[])
        outs = {}
        if var["P"]:
            days = pd.DatetimeIndex(sorted(fu.ds.unique()))
            for tag, how in (("P_last", "last"), ("P_real", "own")):
                X = fu.merge(price_norm(prices, o, days, how), on=["unique_id", "ds"], how="left")
                outs[f"lgbm:{vname}_last" if tag == "P_last" else REAL] = mf.predict(int(P["hmax"]), X_df=X)
        else:
            outs[f"lgbm:{vname}"] = mf.predict(int(P["hmax"]), X_df=fu if len(fu.columns) > 2 else None)
    names = list(mf.ts.features_order_)
    g = mf.models_["lgbm"].booster_.feature_importance(importance_type="gain")
    gains = [{"variant": vname, "origin": str(o.date()), "horizon": int(P["hmax"]), "feature": f, "gain": float(x)} for f, x in zip(names, g)]
    rows = [f.rename(columns={"lgbm": "yhat"}).assign(method=m, origin=o) for m, f in outs.items()]
    chosen = {"variant": vname, "origin": str(o.date()), "lags": best["lags"], "transform": best["transform"], "params": best["params"],
              "params_set": f"{best['lags']}|{best['transform']}|{best['params']}", "train_rows": int(len(tr)), "features": names,
              "seconds": round(time.perf_counter() - t0, 1)}
    return pd.concat(rows, ignore_index=True), chosen, scores, gains


# ------------------------------------------------------------------------------------------------------- kind
def run_t1_m5(resolved, spec, cal, panel, nodes, origins, out):
    reserved = pd.Timestamp(spec.reserved_start)
    if (nodes["ds"] >= reserved).any():
        raise SystemExit("refused: T1 is development only; this run opened the reserved block")
    del panel                                    # the loader's unfiltered table is never used here
    with _NoNetwork():
        return _run(resolved, spec, cal, nodes, origins, out, reserved)


def _run(resolved, spec, cal, nodes, origins, out, reserved):
    t0 = time.perf_counter()
    P = dict(resolved["params"])
    H = resolved["horizons"]
    P["hmax"] = hmax = int(max(H))
    if resolved["gap"] != 0 or H != list(range(1, hmax + 1)):
        raise SystemExit("rq1_t1_m5: gap must be 0 and horizons 1..28")
    root = D.data_dir()
    cal_path = D._m5_extract(root, "calendar.csv")
    pr_path = D._m5_extract(root, "sell_prices.csv")
    inputs = {str(cal_path): D.sha256(cal_path), str(pr_path): D.sha256(pr_path)}
    calendar = dev_calendar(pd.read_csv(cal_path, keep_default_na=False, na_values=["NA", ""]), reserved)
    seeds = [int(s) for s in P["random_event_seeds"]]
    E = {"real": event_features(calendar)}
    E["shift14"] = shift_later(E["real"], E_COLS, 14)
    for k, s in enumerate(seeds):
        E[f"rand{k}"] = event_features(random_event_calendar(calendar, s))
    Sx = {"real": snap_features(calendar)}
    Sx["shift14"] = shift_later(Sx["real"], S_COLS, 14)
    feats = {"E": E, "S": Sx}
    ids_all = sorted(nodes.unique_id.unique())
    # store -> state / category from the id (item_store = CAT_DEPT_ITEM_STATE_STORE)
    state_of = {u: u.split("_")[-2] for u in ids_all}
    cat_of = {u: u.split("_")[0] for u in ids_all}
    prices = daily_prices(D.m5_prices(root), calendar, ids_all)
    if prices.ds.max() >= reserved:
        raise SystemExit("refused: a reserved day entered the prices")
    grid = grid_of(P["lgbm_grid"])
    V = variants(seeds)
    tasks, refs, scales, elig = [], [], [], {}
    need = cal.min_ml + int(P["lgbm_grid"]["inner_windows"]) * int(P["lgbm_grid"]["inner_step"]) + hmax
    only = P.get("only_origins")                 # timing probe only; never set in the committed config
    use_origins = [o for i, o in enumerate(origins) if only is None or i in only]
    for o in use_origins:
        o = pd.Timestamp(o)
        start = o - pd.Timedelta(days=int(P["train_days"]) - 1)
        win = nodes[(nodes.ds >= start) & (nodes.ds <= o)]
        n = win.groupby("unique_id").size()
        ids = sorted(n[n >= need].index)
        elig[str(o.date())] = len(ids)
        train = win[win.unique_id.isin(ids)][["unique_id", "ds", "y"]].reset_index(drop=True)
        days = pd.date_range(o + pd.Timedelta(days=1), periods=hmax, freq="D")
        future = pd.MultiIndex.from_product([ids, days], names=["unique_id", "ds"]).to_frame(index=False)
        pr = prices[prices.unique_id.isin(ids) & (prices.ds >= start) & (prices.ds <= days[-1])].reset_index(drop=True)
        for vname, var in V.items():
            tasks.append((o, vname, var, train, future, feats, pr if var["P"] else None, grid, P, cal, state_of))
        sub = nodes[nodes.unique_id.isin(ids)]
        fs, _ = MD.stat_quantiles_at(sub, o, H, 0, {cal.seasonal_model, "ets"}, cal)
        refs.append(fs[["unique_id", "ds", "yhat", "model", "horizon", "origin"]].rename(columns={"model": "method"}))
        from .harness import _scales
        sc = _scales(training_at(sub, o, 0, cal), cal.season)
        scales.append(sc.assign(origin=o))
    t_prep = time.perf_counter() - t0
    workers = int(P.get("workers", 4))
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(fit_task, tasks))
    t_fit = time.perf_counter() - t0 - t_prep
    lg = pd.concat([r[0] for r in res], ignore_index=True)
    lg["horizon"] = (lg.ds - lg.origin).dt.days
    chosen = [r[1] for r in res]
    inner = [{**s, "variant": r[1]["variant"], "origin": r[1]["origin"]} for r in res for s in r[2]]
    gains = pd.DataFrame([g for r in res for g in r[3]])
    fc = pd.concat([lg[["unique_id", "ds", "yhat", "method", "horizon", "origin"]], pd.concat(refs, ignore_index=True)], ignore_index=True)
    fc["ds"], fc["origin"] = pd.to_datetime(fc.ds), pd.to_datetime(fc.origin)
    fc = fc.merge(nodes[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left").merge(pd.concat(scales), on=["unique_id", "origin"], how="left")
    fc = fc.rename(columns={"unique_id": "series"})
    fc = fc[fc.y.notna() & np.isfinite(fc.yhat) & np.isfinite(fc.s2_1) & (fc.s2_1 > 0) & np.isfinite(fc.s_m) & (fc.s_m > 0)]
    key = ["series", "origin", "horizon"]
    cnt = fc.groupby(key).method.nunique()
    full = cnt[cnt == fc.method.nunique()].index
    fc = fc.set_index(key).loc[lambda x: x.index.isin(full)].reset_index()
    fc["sse"] = (fc.y - fc.yhat) ** 2 / fc.s2_1
    fc["ae_s"] = (fc.y - fc.yhat).abs() / fc.s_m
    fc["band"] = pd.cut(fc.horizon, [0, 7, 14, 28], labels=list(BANDS)).astype(str)
    # splits (pre-specified): event day, SNAP day of the store's state, category, price change in the window
    ev = E["real"].set_index("ds").ev_any
    fc["event_day"] = fc.ds.map(ev).astype(int)
    snap = Sx["real"].set_index(["ds", "state_id"]).snap
    fc["state_id"] = fc.series.map(state_of)
    fc["snap_day"] = snap.reindex(pd.MultiIndex.from_arrays([fc.ds, fc.state_id])).to_numpy().astype(int)
    fc["cat"] = fc.series.map(cat_of)
    pchg = []
    for o in use_origins:
        o = pd.Timestamp(o)
        w = prices[(prices.ds >= o) & (prices.ds <= o + pd.Timedelta(days=hmax))]
        rng_ = w.groupby("unique_id").sell_price.agg(lambda s: s.nunique(dropna=True) > 1)
        pchg.append(pd.DataFrame({"series": rng_.index, "origin": o, "price_change": rng_.to_numpy().astype(int)}))
    fc = fc.merge(pd.concat(pchg), on=["series", "origin"], how="left")
    fc["price_change"] = fc.price_change.fillna(0).astype(int)
    metrics, splits = _tables(fc, cal)
    comps = _comparisons(fc, resolved, P, seeds, cal)
    ext = E_COLS + S_COLS + P_COLS
    st_rows, st_sum = [], []
    for v, g in gains.groupby("variant"):
        fe = [f for f in ext if f in set(g.feature)]
        if not fe:
            continue
        tab, summ = stability(g, fe)
        st_rows.append(tab.assign(variant=v))
        st_sum.append({"variant": v, "features": len(fe), "jaccard_mean": summ["jaccard_mean"], "external_gain_share_mean": summ["external_gain_share_mean"]})
    st_tab, st_sum = pd.concat(st_rows, ignore_index=True), pd.DataFrame(st_sum)
    ch = pd.DataFrame(chosen)
    pfreq = ch.groupby(["variant", "params_set"]).size().rename("n").reset_index()
    for name, tab in (("splits.csv", splits), ("selection_topk.csv", st_tab), ("selection_summary.csv", st_sum),
                      ("selection_params.csv", pfreq), ("gains.csv", gains)):
        tab.to_csv(out / name, index=False, float_format="%.10g", lineterminator="\n")
    fx = fc.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), ds=lambda x: x.ds.dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "series", "origin", "horizon", "ds", "band", "method", "y", "yhat", "s2_1", "s_m", "event_day", "snap_day", "cat", "price_change"]]
    fx = fx.sort_values(["method", "series", "origin", "horizon"], kind="mergesort")
    results = {"kind": resolved["kind"], "variants": list(V), "methods": sorted(fc.method.unique()),
               "feature_encoding": {"H": "grid lag set, RollingMean 7 and 28 of lag 1, dayofweek, day, month",
                                    "E": E_COLS, "S": S_COLS, "P": P_COLS},
               "eligible_series_per_origin": elig, "origins": [str(pd.Timestamp(o).date()) for o in use_origins],
               "calendar_last_day": str(calendar.ds.max().date()), "prices_last_day": str(prices.ds.max().date()),
               "random_event_seeds": seeds, "chosen": chosen, "inner_scores": inner,
               "selection_summary": [{k: _f(v) for k, v in r.items()} for r in st_sum.to_dict("records")],
               "headline": [{k: _f(v) for k, v in r.items()} for r in metrics[metrics.band == "all"].to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")]}
    _write(out, resolved, fx, metrics, comps, results, [])
    pop = {"points_per_method": int(len(fc) // fc.method.nunique()), "methods": int(fc.method.nunique()), "series": int(fc.series.nunique())}
    extra = ["splits.csv", "selection_topk.csv", "selection_summary.csv", "selection_params.csv", "gains.csv"]
    return OUT + extra, pop, {"timing_seconds": {"prep": round(t_prep, 1), "fits": round(t_fit, 1), "total_kind": round(time.perf_counter() - t0, 1),
                                                 "task_seconds_max": max(c["seconds"] for c in chosen)}, "workers": workers, "_inputs": inputs}


def _cell(g: pd.DataFrame) -> dict:
    return {"n": len(g), "series": g.series.nunique(), "rmsse": float(g.groupby("series").sse.mean().pow(0.5).mean()),
            "msse": float(g.sse.mean()), "mase": float(g.ae_s.mean())}


def _tables(fc: pd.DataFrame, cal):
    rows = []
    for me, g in fc.groupby("method"):
        for b, part in list(g.groupby("band")) + [("all", g)]:
            rows.append({"method": me, "band": b, **_cell(part)})
    m = pd.DataFrame(rows)
    ref = m[m.method == cal.seasonal_model].set_index("band")
    hh = m[m.method == "lgbm:H"].set_index("band")
    m["skill_rmsse_vs_snaive7"] = 1 - m.rmsse / m.band.map(ref.rmsse)
    m["rel_rmsse_vs_H"] = m.rmsse / m.band.map(hh.rmsse) - 1
    m["rel_msse_vs_H"] = m.msse / m.band.map(hh.msse) - 1
    m = m.sort_values(["method", "band"], kind="mergesort").reset_index(drop=True)
    srows = []
    for split, cols in (("event_day", ["event_day"]), ("snap_day_by_category", ["cat", "snap_day"]), ("price_change", ["price_change"])):
        for key, part in fc.groupby(cols):
            key = key if isinstance(key, tuple) else (key,)
            for me, g in part.groupby("method"):
                srows.append({"split": split, "group": "|".join(f"{c}={k}" for c, k in zip(cols, key)), "method": me, **_cell(g)})
    s = pd.DataFrame(srows)
    hs = s[s.method == "lgbm:H"].set_index(["split", "group"])
    idx = pd.MultiIndex.from_arrays([s.split, s.group])
    s["rel_msse_vs_H"] = s.msse.to_numpy() / hs.msse.reindex(idx).to_numpy() - 1
    s["rel_rmsse_vs_H"] = s.rmsse.to_numpy() / hs.rmsse.reindex(idx).to_numpy() - 1
    return m, s.sort_values(["split", "group", "method"], kind="mergesort").reset_index(drop=True)


def _comparisons(fc, resolved, P, seeds, cal):
    """Loss per (origin, series, band) = mean sse over the band's days. Origins 28 days apart and bands <= 28 days
    do not overlap: 0 autocovariances, block 1."""
    lb = fc.groupby(["method", "origin", "series", "band"], as_index=False).sse.mean()
    nb, seed = int(P.get("n_boot", 2000)), int(resolved["seed"])
    spacing = int(resolved["origins"]["spacing"])
    mk = lambda pairs: [{"filter": {"band": b}, "a": a, "b": bb, "loss": "sse", "h": BANDS[b][1]} for b in BANDS for a, bb in pairs]
    c1 = run_family(mk([("lgbm:H+E+S", "lgbm:H")]), lb, spacing, nb, seed).assign(family="confirmatory (Holm over 3 bands)")
    c1["verdict_holm"] = [verdict(r.ci_lo, r.ci_hi, bool(r.dm_p_holm <= 0.05), r.a, r.b) for r in c1.itertuples()]
    expl = [("lgbm:H+E", "lgbm:H"), ("lgbm:H+S", "lgbm:H"), ("lgbm:H+E+S+P_last", "lgbm:H+E+S"), (REAL, "lgbm:H+E+S"),
            (REAL, "lgbm:H+E+S+P_last"), ("lgbm:H+E+S", "lgbm:H+E+S~shift14"), ("lgbm:H+E+S~shift14", "lgbm:H"),
            ("lgbm:H", cal.seasonal_model), ("lgbm:H", "ets"), ("ets", cal.seasonal_model)]
    expl += [("lgbm:H+E+S", f"lgbm:H+Erand{k}+S") for k in range(len(seeds))]
    c2 = run_family(mk(expl), lb, spacing, nb, seed + 500).assign(family="exploratory (BH over this family)", verdict_holm="")
    return pd.concat([c1, c2], ignore_index=True)


KINDS = {"rq1_t1_m5": run_t1_m5}
