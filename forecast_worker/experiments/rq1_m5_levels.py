"""P13 (PROTOCOL.md §18, commit 23cbb44): calendar events and SNAP days read by hierarchy level on M5 (RQ1).

Kind `rq1_m5_levels`, dataset `m5_levels` (levels 1-9 summed from all 30,490 item x store series, 154 nodes). Every
node is fitted directly; 28-day forecasts from each origin.

Variants (§18.2)
  A   `arima`  : AutoARIMA (statsforecast), weekly season (7), order by information criterion (statsforecast default
                 AICc, stepwise search); `arimax` : the SAME search with exactly the two published regressors of the
                 target day: snap_n = number of states with SNAP (0-3) and ev = 1 if a special event (event_name_1 or
                 event_name_2). Each variant runs its own search with identical settings.
  A2  `arimax2`: as arimax, SNAP = the series' own state's flag where the series lies in one state (state, store,
                 state x category, state x department, store x category, store x department), else snap_n; the event
                 flag split by the four event types.
  B   `lgbm:H`, `lgbm:H+E+S`: pooled LightGBM per level (all series of the level in one model) with the feature
                 encoding of rq1_t1_m5.py (make_model, E_COLS; S = own state's SNAP flag, snap_n where the series spans
                 all three states). "Per horizon band": the inner validation (rq1_t1_m5 grid, 3 windows 7 days
                 apart, h = 28) chooses the grid point separately for each band 1-7 / 8-14 / 15-28 from that band's
                 inner error; each band's forecast comes from its own chosen and refitted model.
  A-split (§18.5.1): `arimax_s` (snap_n only) and `arimax_e` (ev only), the same order search.
  Controls (arimax and lgbm:H+E+S only): both regressors moved 14 days later (`~shift14`); events at random dates of
           the same year, 1 draw (§18.5.1), real SNAP (`~rand0`).
  References: `ets` (statsforecast AutoETS, season 7) and `seasonal_naive_7`.
Training data: ARIMA family, ETS and seasonal naive see the node's whole history up to the origin; LightGBM the last
`train_days` (730) days (as rq1_t1_m5).
Timing: every fit asserts that its sales history ends at or before the origin (`assert_history`); regressor values
of target days are calendar facts only.
Loss (§18.4): RMSSE per (series, origin) over the 28 days, scale = mean squared first difference of the node's
history to the origin. Level figure = unweighted mean over the level's series and origins; sales-weighted beside it
(weight = the node's dollar sales over the 28 days up to the origin, units x sell_price, normalised within level
and origin, then averaged over origins: the M5 weight rule applied per origin).
Size: percent change in level RMSSE (A / B - 1) with a 95 % bootstrap interval: origins resampled, series
resampled within level where the level has more than one, both at once. DM-HLN on the per-origin mean RMSSE
difference (origins 28 days apart: 0 lags), Holm over the 9 levels per comparison.
"""
from __future__ import annotations

import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import datasets as D
from . import metrics as M
from . import rq1_t1_m5 as TB
from .rq1_iowa import _NoNetwork
from .rq2 import OUT, _f, _write, grid_of
from . import significance as SG

LEVELS = [name for name, _ in D.M5_LEVELS_1_9]
LEVEL_NO = {name: i + 1 for i, name in enumerate(LEVELS)}
ONE_STATE = {"state", "store", "state_category", "state_department", "store_category", "store_department"}
BANDS = {"1-7": (1, 7), "8-14": (8, 14), "15-28": (15, 28)}
STATES = ("CA", "TX", "WI")
EV_TYPE_COLS = [f"ev_type_{t}" for t in TB.EV_TYPES]
CAL_VARIANTS = ("real", "shift14", "rand0")         # §18.5.1: one random-date draw
PUBLISHED_ES_GAIN = {1: 25.5, 2: 10.1, 3: 5.6, 4: 17.3, 5: 11.3, 6: 6.2, 7: 4.7, 8: 3.4, 9: 2.7}   # ES td vs ESX, %
SNAIVE = "seasonal_naive_7"


# ------------------------------------------------------------------------------------------------ calendar
def level_of(uid: str) -> str:
    return uid.split("/", 1)[0]


def state_of(uid: str) -> str | None:
    """The single state a node lies in, or None (total, category, department span all three)."""
    lv = level_of(uid)
    if lv not in ONE_STATE:
        return None
    return uid.split("/")[1].split("_")[0]


def day_features(cal: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day (index ds): ev (any event), the four type flags, the name codes of rq1_t1_m5, the
    three state SNAP flags and snap_n (number of states with SNAP)."""
    ev = TB.event_features(cal).set_index("ds")
    out = ev.rename(columns={"ev_any": "ev"})
    for st in STATES:
        out[f"snap_{st}"] = cal[f"snap_{st}"].astype(int).to_numpy()
    out["snap_n"] = out[[f"snap_{st}" for st in STATES]].sum(axis=1)
    return out.astype(int)


def shift_days(F: pd.DataFrame, days: int = 14) -> pd.DataFrame:
    """Value at day d = the real value at day d - days (moved `days` later); 0 before the calendar starts."""
    idx = F.index
    src = F.copy()
    src.index = src.index + pd.Timedelta(days=days)
    return src.reindex(idx).fillna(0).astype(int)


def calendar_variants(cal: pd.DataFrame, seeds: list[int]) -> dict[str, pd.DataFrame]:
    real = day_features(cal)
    out = {"real": real, "shift14": shift_days(real, 14)}
    for k, s in enumerate(seeds):
        r = day_features(TB.random_event_calendar(cal, s))
        r[[f"snap_{st}" for st in STATES] + ["snap_n"]] = real[[f"snap_{st}" for st in STATES] + ["snap_n"]]   # real SNAP
        out[f"rand{k}"] = r
    return out


def snap_for(F: pd.DataFrame, uid: str) -> pd.Series:
    st = state_of(uid)
    return F[f"snap_{st}"] if st else F["snap_n"]


def arima_X(F: pd.DataFrame, uid: str, days: pd.DatetimeIndex, form: str) -> np.ndarray:
    """form 'pub': [snap_n, ev] (the published two); 's': [snap_n] only; 'e': [ev] only (§18.5.1);
    'a2': [own-state SNAP or snap_n, four event-type flags]."""
    G = F.reindex(days)
    if G.isna().any().any():
        raise SystemExit("a regressor day is missing from the calendar")
    if form == "pub":
        return G[["snap_n", "ev"]].to_numpy(float)
    if form == "s":
        return G[["snap_n"]].to_numpy(float)
    if form == "e":
        return G[["ev"]].to_numpy(float)
    if form == "a2":
        return np.column_stack([snap_for(F, uid).reindex(days).to_numpy(float), G[EV_TYPE_COLS].to_numpy(float)])
    raise ValueError(form)


# ----------------------------------------------------------------------------------------------- timing
def assert_history(ds_max, origin, what: str) -> None:
    if pd.Timestamp(ds_max) > pd.Timestamp(origin):
        raise SystemExit(f"timing: {what} was handed a sales value of {pd.Timestamp(ds_max).date()}, after the origin "
                         f"{pd.Timestamp(origin).date()}")


def history_at(series: pd.DataFrame, origin) -> pd.DataFrame:
    """The node's rows (ds, y) up to and including the origin: the only sales a fit at this origin may see."""
    hist = series[series.ds <= pd.Timestamp(origin)]
    assert_history(hist.ds.max(), origin, "history cut")
    return hist


# ------------------------------------------------------------------------------------------ statistical models
def seasonal_naive(y: np.ndarray, h: int, m: int = 7) -> np.ndarray:
    return np.array([y[len(y) - m + ((k - 1) % m)] for k in range(1, h + 1)], dtype=float)


def _drop_constant(Xtr, Xfu):
    keep = np.nanstd(Xtr, axis=0) > 0
    return Xtr[:, keep], Xfu[:, keep], int((~keep).sum())


def stat_task(args):
    """One node x one origin: seasonal naive, ETS, ARIMA, ARIMAX (+ 3 controls), ARIMAX2. args = (uid, origin,
    hist_ds_max, y, X) with y = the node's sales up to the origin and X = {method: (X_train, X_future)}."""
    uid, origin, hist_ds_max, y, X, h = args
    assert_history(hist_ds_max, origin, f"stat_task {uid}")
    from statsforecast.models import AutoARIMA, AutoETS
    y = np.asarray(y, dtype=float)
    out, info = {SNAIVE: seasonal_naive(y, h)}, []
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["ets"] = np.asarray(AutoETS(season_length=7).fit(y).predict(h)["mean"], dtype=float)
        except Exception as e:                                  # recorded; the point drops out like-for-like
            info.append({"series": uid, "origin": str(pd.Timestamp(origin).date()), "method": "ets", "error": repr(e)[:200]})
        for method, xx in [("arima", None)] + list(X.items()):
            try:
                m = AutoARIMA(season_length=7)
                if xx is None:
                    m.fit(y)
                    f = m.predict(h)["mean"]
                    dropped = 0
                else:
                    Xtr, Xfu, dropped = _drop_constant(*xx)
                    if Xtr.shape[1]:
                        m.fit(y, X=Xtr)
                        f = m.predict(h, X=Xfu)["mean"]
                    else:
                        m.fit(y)
                        f = m.predict(h)["mean"]
                out[method] = np.asarray(f, dtype=float)
                arma = [int(a) for a in m.model_["arma"]]
                info.append({"series": uid, "origin": str(pd.Timestamp(origin).date()), "method": method,
                             "order_p_q_P_Q_s_d_D": arma, "aicc": _f(float(m.model_.get("aicc", math.nan))),
                             "constant_regressors_dropped": dropped})
            except Exception as e:
                info.append({"series": uid, "origin": str(pd.Timestamp(origin).date()), "method": method, "error": repr(e)[:200]})
    return uid, str(pd.Timestamp(origin).date()), out, info, round(time.perf_counter() - t0, 2)


# ------------------------------------------------------------------------------------------------ LightGBM
def lgbm_task(args):
    """One level x one origin x one B variant: per-band inner selection on the rq1_t1_m5 grid, refit of each band's
    chosen grid point on all training rows, 28-day recursive forecast; each band keeps its own model's days."""
    level, origin, vname, train, future, grid, P, cal = args
    origin = pd.Timestamp(origin)
    assert_history(train.ds.max(), origin, f"lgbm_task {level}/{vname}")
    h, windows, step = int(P["hmax"]), int(P["lgbm_grid"]["inner_windows"]), int(P["lgbm_grid"]["inner_step"])
    base = train[["unique_id", "ds", "y"]]
    scale = base.groupby("unique_id")["y"].apply(lambda g: M.seasonal_scale(g.to_numpy(), cal.season))
    t0 = time.perf_counter()
    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for gi, g in enumerate(grid):
            mf = TB.make_model(g["lag_list"], g["transform"], g["lgbm"], cal)
            cv = mf.cross_validation(df=train, n_windows=windows, h=h, step_size=step, refit=True, static_features=[])
            if cv["ds"].max() > origin:
                raise SystemExit("inner validation reached past the origin")
            hz = (cv["ds"] - cv["cutoff"]).dt.days
            e = ((cv["y"] - cv["lgbm"]).abs() / cv["unique_id"].map(scale)).replace([np.inf, -np.inf], np.nan)
            row = {"grid": gi, "lags": g["lags"], "transform": g["transform"], "params": g["params"]}
            for b, (lo, hi) in BANDS.items():
                row[f"inner_{b}"] = float(e[(hz >= lo) & (hz <= hi)].mean())
            scores.append(row)
        best = {b: int(np.nanargmin([s[f"inner_{b}"] for s in scores])) for b in BANDS}
        preds = {}
        for gi in sorted(set(best.values())):
            g = grid[gi]
            mf = TB.make_model(g["lag_list"], g["transform"], g["lgbm"], cal)
            mf.fit(train, static_features=[])
            preds[gi] = mf.predict(h, X_df=future if len(future.columns) > 2 else None)
    parts = []
    for b, (lo, hi) in BANDS.items():
        p = preds[best[b]]
        hz = (p["ds"] - origin).dt.days
        parts.append(p[(hz >= lo) & (hz <= hi)].assign(band_model=b))
    fc = pd.concat(parts, ignore_index=True).rename(columns={"lgbm": "yhat"}).assign(method=f"lgbm:{vname}", origin=origin)
    chosen = {"level": level, "origin": str(origin.date()), "variant": vname,
              **{f"grid_{b}": f"{grid[i]['lags']}|{grid[i]['transform']}|{grid[i]['params']}" for b, i in best.items()},
              "train_rows": int(len(train)), "series": int(train.unique_id.nunique()), "seconds": round(time.perf_counter() - t0, 1)}
    return fc[["unique_id", "ds", "yhat", "method", "origin"]], chosen, [{**s, "level": level, "origin": str(origin.date()), "variant": vname} for s in scores]


B_VARIANTS = {"H": None, "H+E+S": "real", "H+E+S~shift14": "shift14", "H+Erand0+S": "rand0"}


def lgbm_frame(frame: pd.DataFrame, Fv: pd.DataFrame | None) -> pd.DataFrame:
    """frame: unique_id, ds (+ y). Adds E_COLS (the target day's events) and `snap` (own state, else snap_n)."""
    if Fv is None:
        return frame
    E = Fv.rename(columns={"ev": "ev_any"})[TB.E_COLS]
    out = frame.merge(E, left_on="ds", right_index=True, how="left")
    snap = np.empty(len(out), dtype=int)
    for uid, idx in out.groupby("unique_id").indices.items():
        snap[idx] = snap_for(Fv, uid).reindex(out["ds"].iloc[idx]).to_numpy()
    out["snap"] = snap
    if out[TB.E_COLS + ["snap"]].isna().any().any():
        raise SystemExit("a LightGBM regressor day is missing from the calendar")
    return out


# ------------------------------------------------------------------------------------------------ weights
def dollar_weights(root, origins, uids) -> pd.DataFrame:
    """Dollar sales of each node over the 28 days up to and including each origin (units x the week's sell_price;
    no price = not on sale = 0). Only days up to the origin are read."""
    wide, days, cal, _ = D.m5_wide(root, {})
    calf = pd.read_csv(D._m5_extract(root, "calendar.csv"), usecols=["date", "wm_yr_wk"], parse_dates=["date"])
    calf["d"] = "d_" + (np.arange(len(calf)) + 1).astype(str)
    pr = D.m5_prices(root).pivot_table(index=["item_id", "store_id"], columns="wm_yr_wk", values="sell_price", aggfunc="first")
    pr = pr.reindex(pd.MultiIndex.from_frame(wide[["item_id", "store_id"]]))
    rows = []
    for o in origins:
        o = pd.Timestamp(o)
        sel = calf[(calf.date > o - pd.Timedelta(days=28)) & (calf.date <= o)]
        assert_history(sel.date.max(), o, "dollar_weights")
        dollars = np.zeros(len(wide))
        for d, wk in zip(sel.d, sel.wm_yr_wk):
            dollars += np.nan_to_num(wide[d].to_numpy(float) * pr[wk].to_numpy(float))
        w = wide[list(D.M5_STATIC)].assign(dollars=dollars)
        for name, cols in D.M5_LEVELS_1_9:
            if cols:
                g = w.groupby(list(cols), sort=True).dollars.sum()
                lab = ["/".join(map(str, k if isinstance(k, tuple) else (k,))) for k in g.index]
                vals = g.to_numpy()
            else:
                lab, vals = ["total"], [w.dollars.sum()]
            rows += [{"series": f"{name}/{l}", "origin": o, "dollars": float(v)} for l, v in zip(lab, vals)]
    out = pd.DataFrame(rows)
    missing = set(uids) - set(out.series)
    if missing:
        raise SystemExit(f"weights: nodes without a weight: {sorted(missing)[:5]}")
    return out[out.series.isin(uids)]


# ------------------------------------------------------------------------------------------------ the kind
def run_m5_levels(resolved, spec, cal, panel, nodes, origins, out):
    if spec.id != "m5_levels":
        raise SystemExit("rq1_m5_levels runs on dataset m5_levels only")
    del panel                                    # the loader's unfiltered table is never used here
    reserved = pd.Timestamp(spec.reserved_start)
    P = dict(resolved["params"])
    replication = bool(P.get("replication", False))
    if replication:
        if len(origins) != 1 or pd.Timestamp(origins[0]) != reserved - pd.Timedelta(days=1):
            raise SystemExit("replication line: exactly one origin, the day before the published window (2016-05-22)")
    elif (nodes["ds"] >= reserved).any():
        raise SystemExit("refused: the development run was handed a reserved day")
    with _NoNetwork():
        return _run(resolved, spec, cal, nodes, origins, out, reserved, P, replication)


def _run(resolved, spec, cal, nodes, origins, out, reserved, P, replication):
    t0 = time.perf_counter()
    H = resolved["horizons"]
    P["hmax"] = h = int(max(H))
    if resolved["gap"] != 0 or H != list(range(1, h + 1)) or h != 28:
        raise SystemExit("rq1_m5_levels: gap 0 and horizons 1..28")
    root = D.data_dir()
    cal_path, pr_path = D._m5_extract(root, "calendar.csv"), D._m5_extract(root, "sell_prices.csv")
    inputs = {str(cal_path): D.sha256(cal_path), str(pr_path): D.sha256(pr_path)}
    last_day = nodes.ds.max()
    calendar = TB.dev_calendar(pd.read_csv(cal_path, keep_default_na=False, na_values=["NA", ""]), last_day + pd.Timedelta(days=1))
    seeds = [int(s) for s in P["random_event_seeds"]]
    if len(seeds) != 1:
        raise SystemExit("§18.5.1: one random-date draw")
    F = calendar_variants(calendar, seeds)
    nodes = nodes.assign(level=nodes.unique_id.map(level_of))
    levels = [lv for lv in LEVELS if lv in set(P.get("levels", LEVELS))]
    nodes = nodes[nodes.level.isin(levels)]
    only = P.get("only_origins")                 # the small check (§18.5) only
    use = [pd.Timestamp(o) for i, o in enumerate(origins) if only is None or i in only]
    uids = sorted(nodes.unique_id.unique())
    by_id = {u: g[["ds", "y"]].reset_index(drop=True) for u, g in nodes.groupby("unique_id", sort=True)}

    # ---- statistical tasks
    stat_tasks, scales = [], []
    for o in use:
        days = pd.date_range(o + pd.Timedelta(days=1), periods=h, freq="D")
        for u in uids:
            hist = history_at(by_id[u], o)
            y = hist.y.to_numpy(float)
            X = {}
            for v in CAL_VARIANTS:
                name = "arimax" if v == "real" else f"arimax~{v}"
                X[name] = (arima_X(F[v], u, pd.DatetimeIndex(hist.ds), "pub"), arima_X(F[v], u, days, "pub"))
            for name, form in (("arimax2", "a2"), ("arimax_s", "s"), ("arimax_e", "e")):
                X[name] = (arima_X(F["real"], u, pd.DatetimeIndex(hist.ds), form), arima_X(F["real"], u, days, form))
            stat_tasks.append((u, o, hist.ds.max(), y, X, h))
            scales.append({"series": u, "origin": o, "s2_1": M.squared_scale(y, 1),
                           "hist_days": len(y)})
    # ---- LightGBM tasks
    grid = grid_of(P["lgbm_grid"])
    lg_tasks = []
    for o in use:
        start = o - pd.Timedelta(days=int(P["train_days"]) - 1)
        days = pd.date_range(o + pd.Timedelta(days=1), periods=h, freq="D")
        for lv in levels:
            ids = [u for u in uids if level_of(u) == lv]
            win = nodes[nodes.unique_id.isin(ids) & (nodes.ds >= start) & (nodes.ds <= o)][["unique_id", "ds", "y"]].reset_index(drop=True)
            assert_history(win.ds.max(), o, "LightGBM window")
            fut = pd.MultiIndex.from_product([ids, days], names=["unique_id", "ds"]).to_frame(index=False)
            for vname, cv in B_VARIANTS.items():
                Fv = F[cv] if cv else None
                lg_tasks.append((lv, o, vname, lgbm_frame(win, Fv), lgbm_frame(fut, Fv), grid, P, cal))
    t_prep = time.perf_counter() - t0
    workers = int(P.get("workers", 8))
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        lg_res = list(ex.map(lgbm_task, lg_tasks))
    t_lgbm = time.perf_counter() - t0 - t_prep
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        st_res = list(ex.map(stat_task, stat_tasks, chunksize=2))
    t_stat = time.perf_counter() - t0 - t_prep - t_lgbm

    # ---- assemble forecasts
    rows = []
    for u, o, fcs, _, _ in st_res:
        days = pd.date_range(pd.Timestamp(o) + pd.Timedelta(days=1), periods=h, freq="D")
        for mth, f in fcs.items():
            rows.append(pd.DataFrame({"unique_id": u, "ds": days, "yhat": f, "method": mth, "origin": pd.Timestamp(o)}))
    fc = pd.concat(rows + [r[0] for r in lg_res], ignore_index=True)
    fc["origin"] = pd.to_datetime(fc.origin)
    fc["horizon"] = (fc.ds - fc.origin).dt.days
    fc = fc.merge(nodes[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left").rename(columns={"unique_id": "series"})
    fc = fc.merge(pd.DataFrame(scales)[["series", "origin", "s2_1"]], on=["series", "origin"], how="left")
    fc["level"] = fc.series.map(level_of)
    n_methods = fc.method.nunique()
    ok = fc[fc.y.notna() & np.isfinite(fc.yhat) & np.isfinite(fc.s2_1) & (fc.s2_1 > 0)]
    cnt = ok.groupby(["series", "origin"]).size()
    full = cnt[cnt == n_methods * h].index
    dropped = [{"series": s, "origin": str(pd.Timestamp(o).date())} for s, o in cnt[cnt != n_methods * h].index]
    fc = ok.set_index(["series", "origin"]).loc[lambda x: x.index.isin(full)].reset_index()
    fc["sse"] = (fc.y - fc.yhat) ** 2 / fc.s2_1
    W = dollar_weights(root, use, uids)
    R = fc.groupby(["level", "series", "origin", "method"], as_index=False).sse.mean()
    R["rmsse"] = np.sqrt(R.sse)
    R = R.merge(W, on=["series", "origin"], how="left")
    R["w"] = R.dollars / R.groupby(["level", "origin", "method"]).dollars.transform("sum")
    metrics = level_table(R)
    comps = comparisons(R, int(P.get("n_boot", 2000)), int(resolved["seed"]))
    gains = gain_at_level(metrics, comps)
    sanity = sanity_checks(metrics, comps)
    stat_info = [i for r in st_res for i in r[3]]
    errors = [i for i in stat_info if "error" in i]
    fx = fc.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), ds=lambda x: x.ds.dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "method", "y", "yhat", "s2_1"]].sort_values(
        ["method", "series", "origin", "horizon"], kind="mergesort")
    R.assign(origin=R.origin.dt.strftime("%Y-%m-%d")).sort_values(["level", "method", "series", "origin"], kind="mergesort").to_csv(
        out / "rmsse_series_origin.csv", index=False, float_format="%.10g", lineterminator="\n")
    pd.DataFrame(stat_info).to_json(out / "arima_orders.jsonl", orient="records", lines=True)
    pd.DataFrame([c for r in lg_res for c in r[2]]).to_csv(out / "lgbm_inner_scores.csv", index=False, float_format="%.10g", lineterminator="\n")
    ladder = [{"level": LEVEL_NO[lv], "name": lv, "published_es_gain_pct": PUBLISHED_ES_GAIN[LEVEL_NO[lv]],
               **{f"{k}_pct": _f(_pct(comps, lv, a, b, "unweighted")) for k, (a, b) in
                  {"arimax_vs_arima": ("arimax", "arima"), "arimax_s_vs_arima": ("arimax_s", "arima"),
                   "arimax_e_vs_arima": ("arimax_e", "arima"), "hes_vs_h": ("lgbm:H+E+S", "lgbm:H")}.items()}} for lv in levels]
    results = {"kind": resolved["kind"], "protocol": "PROTOCOL.md §18 (commit 23cbb44)", "replication_line": replication,
               "levels": levels, "series_per_level": {lv: int(sum(level_of(u) == lv for u in uids)) for lv in levels},
               "origins": [str(o.date()) for o in use], "calendar_last_day": str(calendar.ds.max().date()),
               "sales_last_day_loaded": str(last_day.date()), "random_event_seeds": seeds,
               "methods": sorted(fc.method.unique()), "dropped_series_origin": dropped, "fit_errors": errors,
               "timing_assertions": {"stat_fits": len(stat_tasks), "lgbm_tasks": len(lg_tasks),
                                     "rule": "every fit asserts its sales history ends at or before the origin"},
               "lgbm_chosen": [r[1] for r in lg_res], "gain_at_level": gains, "sanity": sanity, "ladder": ladder,
               "published_es_gain_pct_note": "Makridakis et al. 2022, ES td vs ESX, levels 1-9 (as quoted in the task brief)"}
    _write(out, resolved, fx, metrics, comps, results, [])
    pop = {"points_per_method": int(len(fc) // n_methods), "methods": int(n_methods), "series": int(fc.series.nunique()),
           "series_origin_dropped": len(dropped)}
    extra = ["rmsse_series_origin.csv", "arima_orders.jsonl", "lgbm_inner_scores.csv"]
    return OUT + extra, pop, {
        "timing_seconds": {"prep": round(t_prep, 1), "lgbm": round(t_lgbm, 1), "stat": round(t_stat, 1),
                           "total_kind": round(time.perf_counter() - t0, 1),
                           "stat_task_seconds_max": max(r[4] for r in st_res), "stat_task_seconds_mean": round(float(np.mean([r[4] for r in st_res])), 2),
                           "lgbm_task_seconds_max": max(r[1]["seconds"] for r in lg_res),
                           "lgbm_task_seconds_mean": round(float(np.mean([r[1]["seconds"] for r in lg_res])), 2)},
        "tasks": {"stat": len(stat_tasks), "lgbm": len(lg_tasks)}, "workers": workers, "_inputs": inputs}


# ------------------------------------------------------------------------------------------------ reading
def level_table(R: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (lv, me), g in R.groupby(["level", "method"]):
        wtd = g.groupby("origin").apply(lambda x: float((x.w * x.rmsse).sum()), include_groups=False).mean()
        rows.append({"level_no": LEVEL_NO[lv], "level": lv, "method": me, "series": g.series.nunique(),
                     "origins": g.origin.nunique(), "rmsse": float(g.rmsse.mean()), "rmsse_weighted": float(wtd)})
    m = pd.DataFrame(rows)
    sn = m[m.method == SNAIVE].set_index("level")
    m["rel_rmsse_vs_snaive"] = m.rmsse / m.level.map(sn.rmsse)
    return m.sort_values(["level_no", "method"], kind="mergesort").reset_index(drop=True)


def _mats(R, lv, a, b):
    g = R[(R.level == lv) & R.method.isin([a, b])]
    A = g[g.method == a].pivot(index="series", columns="origin", values="rmsse")
    B = g[g.method == b].pivot(index="series", columns="origin", values="rmsse").reindex_like(A)
    Wt = g[g.method == a].pivot(index="series", columns="origin", values="dollars").reindex_like(A)
    return A.to_numpy(float), B.to_numpy(float), Wt.to_numpy(float)


def _level_value(A, Wt, si, oi, weighted):
    a = A[np.ix_(si, oi)]
    if not weighted:
        return float(np.nanmean(a))
    w = np.where(np.isfinite(a), Wt[np.ix_(si, oi)], 0.0)
    return float(np.nanmean(np.nansum(a * w, axis=0) / w.sum(axis=0)))


def pct_interval(A, B, Wt, n_boot, seed, weighted):
    """Percent change of the level figure A / B - 1 and its 95 % bootstrap interval (origins resampled; series
    resampled within level when there is more than one; both together)."""
    ns, no = A.shape
    si0, oi0 = np.arange(ns), np.arange(no)
    est = _level_value(A, Wt, si0, oi0, weighted) / _level_value(B, Wt, si0, oi0, weighted) - 1
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for k in range(n_boot):
        oi = rng.integers(0, no, no)
        si = rng.integers(0, ns, ns) if ns > 1 else si0
        bs[k] = _level_value(A, Wt, si, oi, weighted) / _level_value(B, Wt, si, oi, weighted) - 1
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi)


PAIRS = [("arimax", "arima", "main"), ("arimax2", "arima", "secondary"), ("lgbm:H+E+S", "lgbm:H", "main"),
         ("arimax_s", "arima", "split"), ("arimax_e", "arima", "split"), ("arimax", "arimax_s", "split"),
         ("arimax", "arimax_e", "split"),
         ("arimax~shift14", "arima", "control"), ("arimax~rand0", "arima", "control"),
         ("lgbm:H+E+S~shift14", "lgbm:H", "control"), ("lgbm:H+Erand0+S", "lgbm:H", "control"),
         ("arimax", "arimax~shift14", "vs control"), ("arimax", "arimax~rand0", "vs control"),
         ("lgbm:H+E+S", "lgbm:H+E+S~shift14", "vs control"), ("lgbm:H+E+S", "lgbm:H+Erand0+S", "vs control"),
         ("arima", SNAIVE, "reference"), ("ets", SNAIVE, "reference"), ("lgbm:H", "arima", "reference")]


def comparisons(R: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    have = set(R.method)
    for pi, (a, b, fam) in enumerate(PAIRS):
        if a not in have or b not in have:
            continue
        for lv in [x for x in LEVELS if x in set(R.level)]:
            A, B, Wt = _mats(R, lv, a, b)
            dm = SG.dm_hln(np.nanmean(A - B, axis=0), 0)
            for wi, weighted in enumerate((False, True)):
                est, lo, hi = pct_interval(A, B, Wt, n_boot, seed + 1000 * pi + 10 * LEVEL_NO[lv] + wi, weighted)
                rows.append({"family": fam, "a": a, "b": b, "level_no": LEVEL_NO[lv], "level": lv,
                             "weighting": "weighted" if weighted else "unweighted", "series": A.shape[0], "origins": A.shape[1],
                             "rmsse_a": _level_value(A, Wt, np.arange(A.shape[0]), np.arange(A.shape[1]), weighted),
                             "rmsse_b": _level_value(B, Wt, np.arange(A.shape[0]), np.arange(A.shape[1]), weighted),
                             "pct": est, "ci_lo": lo, "ci_hi": hi, "dm_stat": dm["stat"] if not weighted else math.nan,
                             "dm_p": dm["p"] if not weighted else math.nan})
    c = pd.DataFrame(rows)
    c["dm_p_holm"] = math.nan
    for (a, b), g in c[c.weighting == "unweighted"].groupby(["a", "b"]):
        _, adj = SG.holm(g.dm_p.to_numpy(float))
        c.loc[g.index, "dm_p_holm"] = adj
    return c


def _pct(comps, lv, a, b, weighting):
    g = comps[(comps.level == lv) & (comps.a == a) & (comps.b == b) & (comps.weighting == weighting)]
    return float(g.pct.iloc[0]) * 100 if len(g) else math.nan


def gain_at_level(metrics: pd.DataFrame, comps: pd.DataFrame) -> list[dict]:
    """§18.4: change below zero, interval below zero, and error below both kinds of control (14-day shift and each
    random-date draw). Read on the unweighted figure (primary) and given for the weighted one."""
    out = []
    for a, b, controls in (("arimax", "arima", ["arimax~shift14", "arimax~rand0"]),
                           ("lgbm:H+E+S", "lgbm:H", ["lgbm:H+E+S~shift14", "lgbm:H+Erand0+S"])):
        for lv in metrics.level.unique():
            for wt in ("unweighted", "weighted"):
                g = comps[(comps.a == a) & (comps.b == b) & (comps.level == lv) & (comps.weighting == wt)]
                if g.empty:
                    continue
                r = g.iloc[0]
                col = "rmsse" if wt == "unweighted" else "rmsse_weighted"
                m = metrics[metrics.level == lv].set_index("method")[col]
                below = all(m[a] < m[c] for c in controls if c in m)
                out.append({"a": a, "b": b, "level": lv, "level_no": LEVEL_NO[lv], "weighting": wt, "pct": _f(r.pct),
                            "ci_lo": _f(r.ci_lo), "ci_hi": _f(r.ci_hi), "below_zero": bool(r.pct < 0), "interval_below_zero": bool(r.ci_hi < 0),
                            "below_all_controls": bool(below), "gain_at_level": bool(r.pct < 0 and r.ci_hi < 0 and below)})
    return out


def sanity_checks(metrics: pd.DataFrame, comps: pd.DataFrame) -> dict:
    """(i) ARIMA and ETS against seasonal naive per level; (ii) controls against the no-regressor model;
    (iii) gains above 15 % at levels 2-9 flagged."""
    i = metrics[metrics.method.isin(["arima", "ets"])][["level_no", "level", "method", "rel_rmsse_vs_snaive"]]
    ii = comps[(comps.family == "control") & (comps.weighting == "unweighted")][["level_no", "a", "b", "pct", "ci_lo", "ci_hi"]]
    gain_pairs = {("arimax", "arima"), ("arimax2", "arima"), ("arimax_s", "arima"), ("arimax_e", "arima"), ("lgbm:H+E+S", "lgbm:H")}
    main = comps[[(x, y) in gain_pairs for x, y in zip(comps.a, comps.b)] & (comps.level_no >= 2).to_numpy()]
    iii = main[main.pct < -0.15][["level_no", "a", "b", "weighting", "pct"]]
    return {"i_ratio_to_snaive": [{k: _f(v) for k, v in r.items()} for r in i.to_dict("records")],
            "ii_controls_vs_no_regressor": [{k: _f(v) for k, v in r.items()} for r in ii.to_dict("records")],
            "iii_gain_above_15pct_levels_2_9": [{k: _f(v) for k, v in r.items()} for r in iii.to_dict("records")]}


KINDS = {"rq1_m5_levels": run_m5_levels}
