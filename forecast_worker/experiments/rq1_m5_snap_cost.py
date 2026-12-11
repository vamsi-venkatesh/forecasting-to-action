"""P14 (PROTOCOL.md §19, released commit e94374c): SNAP on M5 by category, the source split in LightGBM, and a
capacity-cost reading (RQ1, RQ3).

Kind `rq1_m5_snap_cost`, dataset `m5_levels` (the nodes of §18.1). Series: levels 3 (store), 4 (category),
5 (department), 6 (state x category), 8 (store x category), 9 (store x department) = 129 nodes for the full set.
Origins (§19.2): 17, 28 days apart, the last window ending 2016-05-22; the first `n_warmup` (4) are warm-up only:
every model is fitted there, their errors feed the capacity quantile of §19.4 C, and they are never scored.

Variants (§19.3)
  ARIMA family, the search of §18.5.1 (statsforecast AutoARIMA, season 7, stepwise, AICc): `arima`; `arimax_s` with
  the SNAP count of the target day (snap_n, 0-3, as §18 arimax_s); control `arimax_s~perm`: the same with each
  state's SNAP days permuted within each calendar month (same number of SNAP days per month and state; seed in the
  config), snap_n recomputed from the permuted flags.
  LightGBM family, the grid and per-band selection of §18 (rq1_m5_levels.lgbm_task): `lgbm:H`, `lgbm:H+S`,
  `lgbm:H+E`, `lgbm:H+E+S` (date features day of week and month), and `lgbm:Hd`, `lgbm:Hd+S`, `lgbm:Hd+E`,
  `lgbm:Hd+E+S` (plus day of month: the date features of rq1_t1_m5.make_model, i.e. the §18 encoding). S = the
  series' own state's SNAP flag (snap_n where the series spans all three states), E = the E_COLS of rq1_t1_m5.
  Control `lgbm:Hd+S~perm` (the permuted SNAP calendar).
  Benchmarks: `ets` (AutoETS, season 7) and `seasonal_naive_7`.
Timing: every fit asserts its sales history ends at or before the origin; the capacity quantile at origin o_k uses
only errors of origins whose whole 28-day window ends at or before o_k (asserted). Calendars are known in advance.
Progress: one line per finished task to THESIS_DATA_DIR/logs/<name>.log (flushed); each finished task is saved under
<run dir>/_partial/ and a restarted run skips it (resume without refit).
"""
from __future__ import annotations

import hashlib
import math
import os
import pickle
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets as D
from . import metrics as M
from . import rq1_m5_levels as L
from . import rq1_t1_m5 as TB
from . import significance as SG
from .rq1_iowa import _NoNetwork
from .rq2 import OUT, _f, _write, grid_of

LEVELS = ["store", "category", "department", "state_category", "store_category", "store_department"]
LEVEL_NO = {lv: L.LEVEL_NO[lv] for lv in LEVELS}
CATS = ("FOODS", "HOBBIES", "HOUSEHOLD")
STATES = L.STATES
BANDS = L.BANDS
SNAIVE = L.SNAIVE
DATE_FEATURES = {"": ["dayofweek", "month"], "d": ["dayofweek", "day", "month"]}
LGBM_VARIANTS = {   # name: (date-feature key, use E, use S, SNAP calendar)
    "H": ("", False, False, "real"), "H+S": ("", False, True, "real"), "H+E": ("", True, False, "real"),
    "H+E+S": ("", True, True, "real"),
    "Hd": ("d", False, False, "real"), "Hd+S": ("d", False, True, "real"), "Hd+E": ("d", True, False, "real"),
    "Hd+E+S": ("d", True, True, "real"), "Hd+S~perm": ("d", False, True, "perm")}
STAT_METHODS = (SNAIVE, "ets", "arima", "arimax_s", "arimax_s~perm")
COST_RATIOS = (0.5, 1.0, 3.0)
PRIMARY_RATIO = 1.0


# ------------------------------------------------------------------------------------------------ series
def category_of(uid: str) -> str | None:
    for part in uid.split("/")[1:]:
        for c in CATS:
            if part == c or part.startswith(c + "_"):
                return c
    return None


def store_of(uid: str) -> str | None:
    lv = L.level_of(uid)
    return uid.split("/")[1] if lv in ("store", "store_category", "store_department") else None


# ------------------------------------------------------------------------------------------------ calendar
def permute_snap(F: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Each state's SNAP flags permuted among the days of each calendar month (count per month kept); snap_n from the
    permuted flags. Events untouched (the permuted calendar is used for SNAP only)."""
    rng = np.random.default_rng(seed)
    out = F.copy()
    month = F.index.to_period("M")
    for st in STATES:
        col = f"snap_{st}"
        v = F[col].to_numpy().copy()
        for _, idx in pd.Series(np.arange(len(F))).groupby(month).groups.items():
            idx = np.asarray(idx)
            v[idx] = rng.permutation(v[idx])
        out[col] = v
    out["snap_n"] = out[[f"snap_{st}" for st in STATES]].sum(axis=1)
    return out.astype(int)


def check_regressors(raw_cal: pd.DataFrame, F: dict) -> dict:
    """§19.6: the SNAP and event regressors equal the raw calendar; the permuted calendar keeps each state's monthly
    count and differs from the real one."""
    real = F["real"]
    c = raw_cal.set_index("ds")
    snap_ok = all((real[f"snap_{st}"].to_numpy() == c.loc[real.index, f"snap_{st}"].astype(int).to_numpy()).all() for st in STATES)
    n_ok = bool((real.snap_n.to_numpy() == sum(c.loc[real.index, f"snap_{st}"].astype(int).to_numpy() for st in STATES)).all())
    ev_raw = c.loc[real.index, "event_name_1"].notna() | c.loc[real.index, "event_name_2"].notna()
    ev_ok = bool((real.ev.to_numpy() == ev_raw.astype(int).to_numpy()).all())
    p = F["perm"]
    month = real.index.to_period("M")
    count_ok = all((real.groupby(month)[f"snap_{st}"].sum() == p.groupby(month)[f"snap_{st}"].sum()).all() for st in STATES)
    differs = {st: float((real[f"snap_{st}"] != p[f"snap_{st}"]).mean()) for st in STATES}
    corr = {st: float(np.corrcoef(real[f"snap_{st}"], p[f"snap_{st}"])[0, 1]) for st in STATES}
    ok = bool(snap_ok and n_ok and ev_ok and count_ok and all(v > 0 for v in differs.values()))
    return {"ok": ok, "snap_flags_equal_raw": bool(snap_ok), "snap_n_equals_raw_sum": n_ok, "event_flag_equals_raw": ev_ok,
            "perm_keeps_monthly_counts": bool(count_ok), "perm_share_days_changed": differs, "perm_corr_with_real": corr,
            "days_checked": int(len(real))}


def lgbm_frame(frame: pd.DataFrame, Fe: pd.DataFrame, Fs: pd.DataFrame, use_e: bool, use_s: bool) -> pd.DataFrame:
    """frame: unique_id, ds (+ y). Adds the target day's E_COLS (from Fe) and `snap` (own state, else snap_n, from Fs)
    as the variant asks. Encoding as rq1_m5_levels.lgbm_frame."""
    out = frame
    if use_e:
        E = Fe.rename(columns={"ev": "ev_any"})[TB.E_COLS]
        out = out.merge(E, left_on="ds", right_index=True, how="left")
    if use_s:
        out = out.copy()
        snap = np.empty(len(out), dtype=int)
        for uid, idx in out.groupby("unique_id").indices.items():
            snap[idx] = L.snap_for(Fs, uid).reindex(out["ds"].iloc[idx]).to_numpy()
        out["snap"] = snap
    extra = [c for c in out.columns if c not in ("unique_id", "ds", "y")]
    if extra and out[extra].isna().any().any():
        raise SystemExit("a LightGBM regressor day is missing from the calendar")
    return out


# ------------------------------------------------------------------------------------------------ tasks
def stat_task(args):
    """One node x one origin: seasonal naive, ETS, arima, arimax_s, arimax_s~perm. args = (uid, origin, hist_ds_max,
    y, X, h) with X = {method: (X_train, X_future)}. Seconds per fit are returned."""
    uid, origin, hist_ds_max, y, X, h = args
    L.assert_history(hist_ds_max, origin, f"stat_task {uid}")
    from statsforecast.models import AutoARIMA, AutoETS
    y = np.asarray(y, dtype=float)
    o = str(pd.Timestamp(origin).date())
    out, info, secs = {SNAIVE: L.seasonal_naive(y, h)}, [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.perf_counter()
        try:
            out["ets"] = np.asarray(AutoETS(season_length=7).fit(y).predict(h)["mean"], dtype=float)
        except Exception as e:
            info.append({"series": uid, "origin": o, "method": "ets", "error": repr(e)[:200]})
        secs["ets"] = round(time.perf_counter() - t, 2)
        for method, xx in [("arima", None)] + list(X.items()):
            t = time.perf_counter()
            try:
                m = AutoARIMA(season_length=7)
                dropped = 0
                if xx is None:
                    m.fit(y)
                    f = m.predict(h)["mean"]
                else:
                    Xtr, Xfu, dropped = L._drop_constant(*xx)
                    if Xtr.shape[1]:
                        m.fit(y, X=Xtr)
                        f = m.predict(h, X=Xfu)["mean"]
                    else:
                        m.fit(y)
                        f = m.predict(h)["mean"]
                out[method] = np.asarray(f, dtype=float)
                info.append({"series": uid, "origin": o, "method": method,
                             "order_p_q_P_Q_s_d_D": [int(a) for a in m.model_["arma"]],
                             "aicc": _f(float(m.model_.get("aicc", math.nan))), "constant_regressors_dropped": dropped})
            except Exception as e:
                info.append({"series": uid, "origin": o, "method": method, "error": repr(e)[:200]})
            secs[method] = round(time.perf_counter() - t, 2)
    return {"uid": uid, "origin": o, "fc": out, "info": info, "secs": secs, "seconds": round(sum(secs.values()), 2)}


def make_model(lags, transform, params, cal, date_features):
    """rq1_t1_m5.make_model with the date features as an argument (§19.3: with and without day of month)."""
    import lightgbm as lgb
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean
    from mlforecast.target_transforms import GlobalSklearnTransformer
    from sklearn.preprocessing import FunctionTransformer
    tt = {"none": None, "log1p": [GlobalSklearnTransformer(FunctionTransformer(func=np.log1p, inverse_func=np.expm1))]}[transform]
    return MLForecast(models={"lgbm": lgb.LGBMRegressor(**params)}, freq=cal.freq, lags=list(lags),
                      lag_transforms={1: [RollingMean(window_size=7), RollingMean(window_size=28)]},
                      date_features=list(date_features), target_transforms=tt, num_threads=1)


def lgbm_task(args):
    """One level x one origin x one LightGBM variant: per-band inner selection on the §18 grid, refit of each band's
    chosen grid point on all training rows, 28-day recursive forecast (rq1_m5_levels.lgbm_task, date features given)."""
    level, origin, vname, train, future, grid, P, cal, date_features = args
    origin = pd.Timestamp(origin)
    L.assert_history(train.ds.max(), origin, f"lgbm_task {level}/{vname}")
    h, windows, step = int(P["hmax"]), int(P["lgbm_grid"]["inner_windows"]), int(P["lgbm_grid"]["inner_step"])
    scale = train.groupby("unique_id")["y"].apply(lambda g: M.seasonal_scale(g.to_numpy(), cal.season))
    t0 = time.perf_counter()
    scores = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for gi, g in enumerate(grid):
            mf = make_model(g["lag_list"], g["transform"], g["lgbm"], cal, date_features)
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
            mf = make_model(g["lag_list"], g["transform"], g["lgbm"], cal, date_features)
            mf.fit(train, static_features=[])
            preds[gi] = mf.predict(h, X_df=future if len(future.columns) > 2 else None)
    parts = []
    for b, (lo, hi) in BANDS.items():
        p = preds[best[b]]
        hz = (p["ds"] - origin).dt.days
        parts.append(p[(hz >= lo) & (hz <= hi)])
    fc = pd.concat(parts, ignore_index=True).rename(columns={"lgbm": "yhat"}).assign(method=f"lgbm:{vname}", origin=origin)
    secs = round(time.perf_counter() - t0, 1)
    chosen = {"level": level, "origin": str(origin.date()), "variant": vname,
              **{f"grid_{b}": f"{grid[i]['lags']}|{grid[i]['transform']}|{grid[i]['params']}" for b, i in best.items()},
              "train_rows": int(len(train)), "series": int(train.unique_id.nunique()), "seconds": secs}
    return {"fc": fc[["unique_id", "ds", "yhat", "method", "origin"]], "chosen": chosen,
            "scores": [{**s, "level": level, "origin": str(origin.date()), "variant": vname} for s in scores], "seconds": secs}


def _run_task(item):
    key, fn, args = item
    return key, fn(args)


# ------------------------------------------------------------------------------------------------ resumable runner
class Progress:
    def __init__(self, path: Path, total: int, done: int):
        self.path, self.total, self.done, self.t0, self.new = path, total, done, time.perf_counter(), 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.line(f"start: {total} tasks, {done} already saved (resumed)")

    def line(self, text: str) -> None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(f"{stamp} {text}\n")
            fh.flush()
            os.fsync(fh.fileno())

    def tick(self, key: str, seconds: float) -> None:
        self.done += 1
        self.new += 1
        el = time.perf_counter() - self.t0
        eta = el / self.new * (self.total - self.done)
        self.line(f"done {self.done}/{self.total} {key} task_s={seconds:.1f} elapsed_h={el / 3600:.2f} eta_h={eta / 3600:.2f}")


def _part_path(pdir: Path, key: str) -> Path:
    return pdir / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".pkl")


# The _partial pickles are written by this run itself (same run directory, same config hash) and read back only by a
# restart of that run; they are never taken from outside.
def run_tasks(gen, keys: list[str], pdir: Path, progress: Progress, workers: int) -> dict:
    """Runs the tasks the generator yields (key, fn, args) that are not saved yet, at most 2 x workers in flight;
    every result is pickled (write to a temp name, then rename) before the progress line. Returns {key: result}."""
    import multiprocessing as mp
    pdir.mkdir(parents=True, exist_ok=True)
    results = {}
    for k in keys:
        p = _part_path(pdir, k)
        if p.exists():
            results[k] = pickle.loads(p.read_bytes())
    todo = (item for item in gen if item[0] not in results)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        running = set()
        for item in todo:
            running.add(ex.submit(_run_task, item))
            if len(running) >= 2 * workers:
                fin, running = wait(running, return_when=FIRST_COMPLETED)
                for f in fin:
                    _save(f.result(), pdir, results, progress)
        while running:
            fin, running = wait(running, return_when=FIRST_COMPLETED)
            for f in fin:
                _save(f.result(), pdir, results, progress)
    return results


def _save(kr, pdir, results, progress):
    key, res = kr
    p = _part_path(pdir, key)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(res))
    tmp.replace(p)
    results[key] = res
    progress.tick(key, float(res["seconds"]))


# ------------------------------------------------------------------------------------------------ the kind
def run_m5_snap_cost(resolved, spec, cal, panel, nodes, origins, out):
    if spec.id != "m5_levels":
        raise SystemExit("rq1_m5_snap_cost runs on dataset m5_levels only")
    del panel
    if (nodes["ds"] >= pd.Timestamp(spec.reserved_start)).any():
        raise SystemExit("refused: the development run was handed a reserved day")
    with _NoNetwork():
        return _run(resolved, spec, cal, nodes, origins, out)


def _run(resolved, spec, cal, nodes, origins, out):
    t0 = time.perf_counter()
    P = dict(resolved["params"])
    H = resolved["horizons"]
    P["hmax"] = h = int(max(H))
    if resolved["gap"] != 0 or H != list(range(1, h + 1)) or h != 28:
        raise SystemExit("rq1_m5_snap_cost: gap 0 and horizons 1..28")
    origins = [pd.Timestamp(o) for o in origins]
    n_warm = int(P["n_warmup"])
    if any((b - a).days != 28 for a, b in zip(origins, origins[1:])):
        raise SystemExit("origins must be 28 days apart")
    if str((origins[-1] + pd.Timedelta(days=h)).date()) != "2016-05-22":
        raise SystemExit("§19.2: the last window ends 2016-05-22")
    if len(origins) - n_warm < 1:
        raise SystemExit("no scored origin")
    root = D.data_dir()
    cal_path, pr_path = D._m5_extract(root, "calendar.csv"), D._m5_extract(root, "sell_prices.csv")
    inputs = {str(cal_path): D.sha256(cal_path), str(pr_path): D.sha256(pr_path)}
    last_day = nodes.ds.max()
    calendar = TB.dev_calendar(pd.read_csv(cal_path, keep_default_na=False, na_values=["NA", ""]), last_day + pd.Timedelta(days=1))
    real = L.day_features(calendar)
    F = {"real": real, "perm": permute_snap(real, int(P["perm_seed"]))}
    reg_check = check_regressors(calendar, F)
    if not reg_check["ok"]:
        raise SystemExit(f"regressors do not match the raw calendar: {reg_check}")

    nodes = nodes.assign(level=nodes.unique_id.map(L.level_of))
    levels = [lv for lv in LEVELS if lv in set(P.get("levels", LEVELS))]
    nodes = nodes[nodes.level.isin(levels)]
    stores = P.get("stores")
    if stores:                                   # the small check (§19.6): 2 stores with their categories and departments
        nodes = nodes[nodes.unique_id.map(store_of).isin(stores)]
    uids = sorted(nodes.unique_id.unique())
    by_id = {u: g[["ds", "y"]].reset_index(drop=True) for u, g in nodes.groupby("unique_id", sort=True)}
    grid = grid_of(P["lgbm_grid"])
    workers = int(P.get("workers", 8))

    def stat_gen():
        for o in origins:
            days = pd.date_range(o + pd.Timedelta(days=1), periods=h, freq="D")
            for u in uids:
                hist = L.history_at(by_id[u], o)
                hd = pd.DatetimeIndex(hist.ds)
                X = {"arimax_s": (L.arima_X(F["real"], u, hd, "s"), L.arima_X(F["real"], u, days, "s")),
                     "arimax_s~perm": (L.arima_X(F["perm"], u, hd, "s"), L.arima_X(F["perm"], u, days, "s"))}
                yield f"stat|{u}|{o.date()}", stat_task, (u, o, hist.ds.max(), hist.y.to_numpy(float), X, h)

    def lgbm_gen():
        for o in origins:
            start = o - pd.Timedelta(days=int(P["train_days"]) - 1)
            days = pd.date_range(o + pd.Timedelta(days=1), periods=h, freq="D")
            for lv in levels:
                ids = [u for u in uids if L.level_of(u) == lv]
                if not ids:
                    continue
                win = nodes[nodes.unique_id.isin(ids) & (nodes.ds >= start) & (nodes.ds <= o)][["unique_id", "ds", "y"]].reset_index(drop=True)
                L.assert_history(win.ds.max(), o, "LightGBM window")
                fut = pd.MultiIndex.from_product([ids, days], names=["unique_id", "ds"]).to_frame(index=False)
                for vname, (dkey, use_e, use_s, scal) in LGBM_VARIANTS.items():
                    Fs = F[scal]
                    yield (f"lgbm|{lv}|{o.date()}|{vname}", lgbm_task,
                           (lv, o, vname, lgbm_frame(win, F["real"], Fs, use_e, use_s), lgbm_frame(fut, F["real"], Fs, use_e, use_s),
                            grid, P, cal, DATE_FEATURES[dkey]))

    lv_present = [lv for lv in levels if any(L.level_of(u) == lv for u in uids)]
    lg_keys = [f"lgbm|{lv}|{o.date()}|{v}" for o in origins for lv in lv_present for v in LGBM_VARIANTS]
    st_keys = [f"stat|{u}|{o.date()}" for o in origins for u in uids]
    pdir = out / "_partial"
    log_path = root / "logs" / f"{resolved['name']}.log"
    prog = Progress(log_path, len(lg_keys) + len(st_keys),
                    sum(_part_path(pdir, k).exists() for k in lg_keys + st_keys))
    t_prep = time.perf_counter() - t0
    lg_res = run_tasks(lgbm_gen(), lg_keys, pdir, prog, workers)
    t_lgbm = time.perf_counter() - t0 - t_prep
    st_res = run_tasks(stat_gen(), st_keys, pdir, prog, workers)
    t_stat = time.perf_counter() - t0 - t_prep - t_lgbm
    prog.line("all tasks done; assembling readings")

    # ---- assemble forecasts
    rows = []
    for k in st_keys:
        r = st_res[k]
        days = pd.date_range(pd.Timestamp(r["origin"]) + pd.Timedelta(days=1), periods=h, freq="D")
        for mth, f in r["fc"].items():
            rows.append(pd.DataFrame({"unique_id": r["uid"], "ds": days, "yhat": f, "method": mth, "origin": pd.Timestamp(r["origin"])}))
    fc = pd.concat(rows + [lg_res[k]["fc"] for k in lg_keys], ignore_index=True)
    fc["origin"] = pd.to_datetime(fc.origin)
    fc["horizon"] = (fc.ds - fc.origin).dt.days
    fc = fc.merge(nodes[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left").rename(columns={"unique_id": "series"})
    scales = pd.DataFrame([{"series": u, "origin": o, "s2_1": M.squared_scale(L.history_at(by_id[u], o).y.to_numpy(float), 1)}
                           for o in origins for u in uids])
    fc = fc.merge(scales, on=["series", "origin"], how="left")
    fc["level"] = fc.series.map(L.level_of)
    fc["category"] = fc.series.map(category_of)
    n_methods = fc.method.nunique()
    ok = fc[fc.y.notna() & np.isfinite(fc.yhat) & np.isfinite(fc.s2_1) & (fc.s2_1 > 0)]
    cnt = ok.groupby(["series", "origin"]).size()
    full = cnt[cnt == n_methods * h].index
    dropped = [{"series": s, "origin": str(pd.Timestamp(o).date())} for s, o in cnt[cnt != n_methods * h].index]
    fc = ok.set_index(["series", "origin"]).loc[lambda x: x.index.isin(full)].reset_index()

    scored = origins[n_warm:]
    xmas = [o for o in scored if any(d.month == 12 and d.day == 25 for d in pd.date_range(o + pd.Timedelta(days=1), periods=h))]
    sets = {"all_scored": scored, "without_25dec": [o for o in scored if o not in xmas]}

    # ---- RMSSE per series x origin (scored origins)
    fs = fc[fc.origin.isin(scored)].copy()
    fs["sse"] = (fs.y - fs.yhat) ** 2 / fs.s2_1
    R = fs.groupby(["level", "series", "origin", "method"], as_index=False).sse.mean()
    R["rmsse"] = np.sqrt(R.sse)
    W = L.dollar_weights(root, scored, uids)
    R = R.merge(W, on=["series", "origin"], how="left")
    R["category"] = R.series.map(category_of)
    n_boot, seed = int(P.get("n_boot", 2000)), int(resolved["seed"])

    # ---- capacity cost (§19.4 C)
    C, cal_checks = capacity_cost(fc, origins, n_warm, h)
    metrics = level_table(R, sets)
    readA, foodA = reading_a(R, sets, n_boot, seed)
    readB = reading_b(R, sets, n_boot, seed)
    readC, cover = reading_c(C, sets, n_boot, seed)
    comps = pd.concat([readA, readB, readC], ignore_index=True)
    sanity = {"regressors": reg_check, "capacity": cal_checks,
              "coverage_20_95": {"ok": bool(cover[(cover.ratio == PRIMARY_RATIO)].coverage.between(0.20, 0.95).all()),
                                 "note": "primary ratio 1 (target 0.5); per model, level, scored set in coverage.csv"},
              "ratio_to_snaive": [{k: _f(v) for k, v in r.items()} for r in
                                  metrics[metrics.method.isin(["arima", "ets", "lgbm:Hd", "lgbm:H"])][
                                      ["set", "level", "method", "rel_rmsse_vs_snaive"]].to_dict("records")]}
    st_list = [st_res[k] for k in st_keys]
    fit_secs = pd.DataFrame([{"method": m, "s": s} for r in st_list for m, s in r["secs"].items()])
    timing_fit = {m: {"mean": round(float(g.s.mean()), 2), "max": round(float(g.s.max()), 2), "n": int(len(g))}
                  for m, g in fit_secs.groupby("method")}
    stat_info = [i for r in st_list for i in r["info"]]
    errors = [i for i in stat_info if "error" in i]

    fx = fc.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), ds=lambda x: x.ds.dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "level", "series", "origin", "horizon", "ds", "method", "y", "yhat", "s2_1"]].sort_values(
        ["method", "series", "origin", "horizon"], kind="mergesort")
    R.assign(origin=R.origin.dt.strftime("%Y-%m-%d")).sort_values(["level", "method", "series", "origin"], kind="mergesort").to_csv(
        out / "rmsse_series_origin.csv", index=False, float_format="%.10g", lineterminator="\n")
    C.assign(origin=C.origin.dt.strftime("%Y-%m-%d")).sort_values(["ratio", "method", "series", "origin"], kind="mergesort").to_csv(
        out / "cost_series_origin.csv", index=False, float_format="%.10g", lineterminator="\n")
    cover.to_csv(out / "coverage.csv", index=False, float_format="%.10g", lineterminator="\n")
    foodA.to_csv(out / "food_specific.csv", index=False, float_format="%.10g", lineterminator="\n")
    pd.DataFrame(stat_info).to_json(out / "arima_orders.jsonl", orient="records", lines=True)
    pd.DataFrame([c for k in lg_keys for c in lg_res[k]["scores"]]).to_csv(out / "lgbm_inner_scores.csv", index=False, float_format="%.10g", lineterminator="\n")
    results = {"kind": resolved["kind"], "protocol": "PROTOCOL.md §19 (commit e94374c)", "levels": lv_present,
               "series_per_level": {lv: int(sum(L.level_of(u) == lv for u in uids)) for lv in lv_present},
               "stores_filter": stores, "origins": [str(o.date()) for o in origins], "warmup_origins": [str(o.date()) for o in origins[:n_warm]],
               "scored_origins": [str(o.date()) for o in scored], "windows_with_25dec": [str(o.date()) for o in xmas],
               "perm_seed": int(P["perm_seed"]), "cost_ratios": list(COST_RATIOS), "primary_ratio": PRIMARY_RATIO,
               "methods": sorted(fc.method.unique()), "dropped_series_origin": dropped, "fit_errors": errors,
               "timing_assertions": {"stat_fits": len(st_keys), "lgbm_tasks": len(lg_keys),
                                     "rule": "every fit asserts its sales history ends at or before the origin; capacity "
                                             "quantiles use only windows ended at or before the origin (asserted)"},
               "verdicts": verdicts(comps), "sanity": sanity, "seconds_per_fit": timing_fit,
               "lgbm_chosen": [lg_res[k]["chosen"] for k in lg_keys]}
    _write(out, resolved, fx, metrics, comps, results, [])
    pop = {"points_per_method": int(len(fc) // n_methods), "methods": int(n_methods), "series": int(fc.series.nunique()),
           "series_origin_dropped": len(dropped)}
    extra = ["rmsse_series_origin.csv", "cost_series_origin.csv", "coverage.csv", "food_specific.csv", "arima_orders.jsonl",
             "lgbm_inner_scores.csv"]
    prog.line("readings written")
    return OUT + extra, pop, {
        "timing_seconds": {"prep": round(t_prep, 1), "lgbm": round(t_lgbm, 1), "stat": round(t_stat, 1),
                           "total_kind": round(time.perf_counter() - t0, 1),
                           "stat_task_seconds_mean": round(float(np.mean([r["seconds"] for r in st_list])), 2),
                           "stat_task_seconds_max": max(r["seconds"] for r in st_list),
                           "lgbm_task_seconds_mean": round(float(np.mean([lg_res[k]["seconds"] for k in lg_keys])), 2),
                           "lgbm_task_seconds_max": max(lg_res[k]["seconds"] for k in lg_keys),
                           "seconds_per_fit": timing_fit,
                           "note": "resumed runs: task seconds are those of the run that fitted the task"},
        "tasks": {"stat": len(st_keys), "lgbm": len(lg_keys)}, "workers": workers, "_inputs": inputs}


# ------------------------------------------------------------------------------------------------ capacity
def band_of(hz):
    hz = np.asarray(hz)
    return np.where(hz <= 7, "1-7", np.where(hz <= 14, "8-14", "15-28"))


def excess_cost(cap, y, ratio, c_o: float = 1.0):
    """Daily excess cost against perfect knowledge: c_o max(C - y, 0) + c_u max(y - C, 0), c_u = ratio x c_o."""
    cap, y = np.asarray(cap, float), np.asarray(y, float)
    return c_o * np.maximum(cap - y, 0) + ratio * c_o * np.maximum(y - cap, 0)


def capacity_cost(fc: pd.DataFrame, origins: list, n_warm: int, h: int) -> tuple[pd.DataFrame, dict]:
    """§19.4 C. For every scored origin o_k, series, model and day: C = max(f, 0) x (1 + q), q = the empirical quantile
    at tau = c_u / (c_u + c_o) of the model's relative errors y / f - 1 (f > 0) on the same series and horizon band at
    every earlier origin (all of them end at or before o_k; at least 4). Daily cost c_o max(C - y, 0) + c_u max(y - C, 0)
    with c_o = 1, c_u = ratio; summed over the 28 days per series and origin; coverage = share of days with y <= C."""
    d = fc[["series", "level", "category", "origin", "horizon", "ds", "method", "y", "yhat"]].copy()
    d["band"] = band_of(d.horizon)
    pos = d.yhat > 0
    d["rel"] = np.where(pos, d.y / d.yhat.where(pos, np.nan) - 1, np.nan)
    rows, min_pool, neg_c, zero_ok, assert_n = [], math.inf, 0, True, 0
    for k in range(n_warm, len(origins)):
        o = origins[k]
        earlier = origins[:k]
        if len(earlier) < 4:
            raise SystemExit("§19.4 C: at least 4 earlier origins")
        for e in earlier:                          # the whole window of an earlier origin must have ended by o
            if e + pd.Timedelta(days=h) > o:
                raise SystemExit(f"timing: the capacity quantile at {o.date()} would use a window ending after the origin")
            assert_n += 1
        pool = d[d.origin.isin(earlier) & d.rel.notna()]
        if len(pool) and pool.ds.max() > o:
            raise SystemExit("timing: a calibration value after the origin")
        cur = d[d.origin == o]
        for ratio in COST_RATIOS:
            tau = ratio / (1 + ratio)
            q = pool.groupby(["series", "method", "band"]).rel.quantile(tau).rename("q")
            n = pool.groupby(["series", "method", "band"]).rel.size().rename("n_pool")
            min_pool = min(min_pool, int(n.min()))
            c = cur.join(q, on=["series", "method", "band"]).join(n, on=["series", "method", "band"])
            cap = np.maximum(c.yhat.to_numpy(), 0) * (1 + c.q.to_numpy())
            neg_c += int((cap < 0).sum())
            y = c.y.to_numpy()
            cost = excess_cost(cap, y, ratio)
            zero_ok &= bool(np.all(excess_cost(y, y, ratio) == 0))                                 # C = y costs nothing
            c = c.assign(ratio=ratio, capacity=cap, cost=cost, covered=(y <= cap).astype(float))
            rows.append(c.groupby(["ratio", "level", "category", "series", "origin", "method"], as_index=False, dropna=False).agg(
                cost=("cost", "sum"), coverage=("covered", "mean"), y_sum=("y", "sum"), n_days=("cost", "size"),
                q_missing=("capacity", lambda s: int(s.isna().sum()))))
    C = pd.concat(rows, ignore_index=True)
    checks = {"capacity_never_negative": neg_c == 0, "negative_capacity_points": neg_c, "cost_of_C_equals_y_is_zero": zero_ok,
              "min_errors_in_a_quantile_pool": None if min_pool == math.inf else int(min_pool),
              "points_without_quantile": int(C.q_missing.sum()), "earlier_window_assertions": assert_n,
              "nonpositive_forecasts_excluded_from_pool": int((~pos).sum())}
    return C, checks


# ------------------------------------------------------------------------------------------------ readings
def level_table(R: pd.DataFrame, sets: dict) -> pd.DataFrame:
    rows = []
    for sname, os_ in sets.items():
        g0 = R[R.origin.isin(os_)]
        for (lv, cat, me), g in g0.assign(category=g0.category.fillna("all")).groupby(["level", "category", "method"]):
            rows.append({"set": sname, "level_no": LEVEL_NO[lv], "level": lv, "category": cat, "method": me,
                         "series": g.series.nunique(), "origins": g.origin.nunique(), "rmsse": float(g.rmsse.mean())})
        for (lv, me), g in g0.groupby(["level", "method"]):
            w = g.dollars / g.groupby("origin").dollars.transform("sum")
            rows.append({"set": sname, "level_no": LEVEL_NO[lv], "level": lv, "category": "ALL", "method": me,
                         "series": g.series.nunique(), "origins": g.origin.nunique(), "rmsse": float(g.rmsse.mean()),
                         "rmsse_weighted": float((w * g.rmsse).groupby(g.origin).sum().mean())})
    m = pd.DataFrame(rows)
    sn = m[m.method == SNAIVE].set_index(["set", "level", "category"]).rmsse
    m["rel_rmsse_vs_snaive"] = m.rmsse / pd.Series(list(zip(m.set, m.level, m.category))).map(sn).to_numpy()
    return m.sort_values(["set", "level_no", "category", "method"], kind="mergesort").reset_index(drop=True)


def mats(R, a, b, value="rmsse", wcol="dollars"):
    """Series x origin matrices of a and b (and of the weight column) on the rows R."""
    A = R[R.method == a].pivot(index="series", columns="origin", values=value).sort_index(axis=1)
    B = R[R.method == b].pivot(index="series", columns="origin", values=value).reindex_like(A)
    Wt = R[R.method == a].pivot(index="series", columns="origin", values=wcol).reindex_like(A) if wcol in R else A * 0 + 1
    return A.to_numpy(float), B.to_numpy(float), Wt.to_numpy(float)


def cell(R, a, b, n_boot, seed, weighted=False, value="rmsse", wcol="dollars") -> dict:
    A, B, Wt = mats(R, a, b, value, wcol)
    if A.size == 0 or B.size == 0 or np.isnan(B).all():
        return {}
    est, lo, hi = L.pct_interval(A, B, Wt, n_boot, seed, weighted)
    dm = SG.dm_hln(np.nanmean(A - B, axis=0), 0)
    si, oi = np.arange(A.shape[0]), np.arange(A.shape[1])
    return {"series": A.shape[0], "origins": A.shape[1], "value_a": L._level_value(A, Wt, si, oi, weighted),
            "value_b": L._level_value(B, Wt, si, oi, weighted), "pct": est, "ci_lo": lo, "ci_hi": hi,
            "dm_stat": dm["stat"] if not weighted else math.nan, "dm_p": dm["p"] if not weighted else math.nan}


def _holm(c: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    c["dm_p_holm"] = math.nan
    if c.empty:
        return c
    u = c[c.weighting == "unweighted"]
    for _, g in u.groupby(keys, dropna=False):
        _, adj = SG.holm(g.dm_p.to_numpy(float))
        c.loc[g.index, "dm_p_holm"] = adj
    return c


A_PAIRS = [("arimax_s", "arima", "arimax_s~perm"), ("lgbm:Hd+S", "lgbm:Hd", "lgbm:Hd+S~perm")]
A_LEVELS = ["category", "department", "state_category", "store_category", "store_department"]
B_PAIRS = [("lgbm:Hd+S", "lgbm:Hd", "lgbm:Hd+S~perm"), ("lgbm:Hd+E", "lgbm:Hd", None), ("lgbm:Hd+E+S", "lgbm:Hd+S", None),
           ("lgbm:H+S", "lgbm:H", None), ("lgbm:H+E", "lgbm:H", None), ("lgbm:H+E+S", "lgbm:H+S", None)]
B_LEVELS = ["store", "store_category", "store_department"]
C_PAIRS = [("arimax_s", "arima", "arimax_s~perm"), ("lgbm:Hd+S", "lgbm:Hd", "lgbm:Hd+S~perm")]


def reading_a(R, sets, n_boot, seed):
    """§19.4 A: SNAP pairs per category at levels 4, 5, 6, 8, 9; Holm per pair (and set) over its category x level
    cells; the permuted control in every cell; the food-specific interval of (FOODS change - HOBBIES change)."""
    rows, food = [], []
    for si, (sname, os_) in enumerate(sets.items()):
        Rs = R[R.origin.isin(os_)]
        for pi, (a, b, ctrl) in enumerate(A_PAIRS):
            for li, lv in enumerate(A_LEVELS):
                for ci, cat in enumerate(CATS):
                    g = Rs[(Rs.level == lv) & (Rs.category == cat)]
                    if g.empty:
                        continue
                    for wi, wt in enumerate((False, True)):
                        s0 = seed + 100000 * si + 10000 * pi + 100 * li + 10 * ci + wi
                        r = cell(g, a, b, n_boot, s0, wt)
                        if not r:
                            continue
                        rc = cell(g, ctrl, b, n_boot, s0, wt) if ctrl in set(g.method) else {}
                        rows.append({"reading": "A", "set": sname, "a": a, "b": b, "control": ctrl, "level_no": LEVEL_NO[lv],
                                     "level": lv, "category": cat, "ratio": math.nan,
                                     "weighting": "weighted" if wt else "unweighted", **r,
                                     "control_pct": rc.get("pct", math.nan), "control_ci_lo": rc.get("ci_lo", math.nan),
                                     "control_ci_hi": rc.get("ci_hi", math.nan)})
                gF, gH = Rs[(Rs.level == lv) & (Rs.category == "FOODS")], Rs[(Rs.level == lv) & (Rs.category == "HOBBIES")]
                if not gF.empty and not gH.empty and a in set(gF.method):
                    est, lo, hi = diff_interval(gF, gH, a, b, n_boot, seed + 7 + 100000 * si + 10000 * pi + 100 * li)
                    food.append({"set": sname, "a": a, "b": b, "level_no": LEVEL_NO[lv], "level": lv,
                                 "foods_minus_hobbies_pct": est, "ci_lo": lo, "ci_hi": hi, "interval_below_zero": bool(hi < 0)})
    c = _holm(pd.DataFrame(rows), ["set", "a", "b"])
    return c, pd.DataFrame(food)


def diff_interval(gF, gH, a, b, n_boot, seed):
    """(FOODS percent change) - (HOBBIES percent change), 95 % bootstrap: origins resampled jointly, series within
    each category."""
    AF, BF, _ = mats(gF, a, b)
    AH, BH, _ = mats(gH, a, b)
    if AF.shape[1] != AH.shape[1]:
        raise SystemExit("food-specific: origin sets differ")
    def val(A, B, si, oi):
        return np.nanmean(A[np.ix_(si, oi)]) / np.nanmean(B[np.ix_(si, oi)]) - 1
    no = AF.shape[1]
    est = val(AF, BF, np.arange(AF.shape[0]), np.arange(no)) - val(AH, BH, np.arange(AH.shape[0]), np.arange(no))
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for k in range(n_boot):
        oi = rng.integers(0, no, no)
        sf = rng.integers(0, AF.shape[0], AF.shape[0]) if AF.shape[0] > 1 else np.arange(1)
        sh = rng.integers(0, AH.shape[0], AH.shape[0]) if AH.shape[0] > 1 else np.arange(1)
        bs[k] = val(AF, BF, sf, oi) - val(AH, BH, sh, oi)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def reading_b(R, sets, n_boot, seed):
    rows = []
    for si, (sname, os_) in enumerate(sets.items()):
        Rs = R[R.origin.isin(os_)]
        for pi, (a, b, ctrl) in enumerate(B_PAIRS):
            for li, lv in enumerate(B_LEVELS):
                g = Rs[Rs.level == lv]
                if g.empty:
                    continue
                for wi, wt in enumerate((False, True)):
                    s0 = seed + 200000 + 100000 * si + 1000 * pi + 10 * li + wi
                    r = cell(g, a, b, n_boot, s0, wt)
                    if not r:
                        continue
                    rc = cell(g, ctrl, b, n_boot, s0, wt) if ctrl else {}
                    rows.append({"reading": "B", "set": sname, "a": a, "b": b, "control": ctrl, "level_no": LEVEL_NO[lv],
                                 "level": lv, "category": "ALL", "ratio": math.nan, "weighting": "weighted" if wt else "unweighted",
                                 **r, "control_pct": rc.get("pct", math.nan), "control_ci_lo": rc.get("ci_lo", math.nan),
                                 "control_ci_hi": rc.get("ci_hi", math.nan)})
    return _holm(pd.DataFrame(rows), ["set", "a", "b"])


def reading_c(C, sets, n_boot, seed):
    """§19.4 C: cost change per pair at levels 3, 8, 9, all series and FOODS series, each ratio; Holm per pair, ratio
    and set over its level x subset cells; coverage per model; comparable only within 5 points of coverage."""
    rows, cov = [], []
    Cs_all = C.assign(category=C.category.fillna("ALL"))
    for si, (sname, os_) in enumerate(sets.items()):
        Cs = Cs_all[Cs_all.origin.isin(os_)]
        for (ratio, lv, me), g in Cs.groupby(["ratio", "level", "method"]):
            cov.append({"set": sname, "ratio": ratio, "level": lv, "method": me, "coverage": float(g.coverage.mean()),
                        "series": g.series.nunique(), "origins": g.origin.nunique()})
        for ri, ratio in enumerate(COST_RATIOS):
            for pi, (a, b, ctrl) in enumerate(C_PAIRS):
                for li, lv in enumerate(B_LEVELS):
                    for gi, sub in enumerate(("ALL", "FOODS")):
                        g = Cs[(Cs.ratio == ratio) & (Cs.level == lv)]
                        if sub == "FOODS":
                            g = g[g.category == "FOODS"]
                        if g.empty or a not in set(g.method):
                            continue
                        s0 = seed + 500000 + 100000 * si + 10000 * ri + 1000 * pi + 10 * li + gi
                        r = cell(g, a, b, n_boot, s0, False, value="cost", wcol="__none__")
                        rc = cell(g, ctrl, b, n_boot, s0, False, value="cost", wcol="__none__")
                        ca, cb = float(g[g.method == a].coverage.mean()), float(g[g.method == b].coverage.mean())
                        rows.append({"reading": "C", "set": sname, "a": a, "b": b, "control": ctrl, "level_no": LEVEL_NO[lv],
                                     "level": lv, "category": sub, "ratio": ratio, "weighting": "unweighted", **r,
                                     "control_pct": rc.get("pct", math.nan), "control_ci_lo": rc.get("ci_lo", math.nan),
                                     "control_ci_hi": rc.get("ci_hi", math.nan), "coverage_a": ca, "coverage_b": cb,
                                     "comparable": bool(abs(ca - cb) <= 0.05)})
    return _holm(pd.DataFrame(rows), ["set", "a", "b", "ratio"]), pd.DataFrame(cov)


def verdicts(comps: pd.DataFrame) -> list[dict]:
    """§19.4: a gain only if the interval is below zero AND Holm p < 0.05 AND the change is below the permuted control
    (a's value below the control's value). Pairs without a permuted control in §19.3 carry `control_rule: none`."""
    out = []
    u = comps[comps.weighting == "unweighted"]
    for r in u.to_dict("records"):
        has_ctrl = isinstance(r.get("control"), str)
        below_ctrl = bool(r["pct"] < r["control_pct"]) if has_ctrl and math.isfinite(r.get("control_pct", math.nan)) else None
        iv = bool(r["ci_hi"] < 0)
        holm = bool(r["dm_p_holm"] < 0.05) if math.isfinite(r["dm_p_holm"]) else False
        comparable = r.get("comparable", True)
        comparable = True if (comparable is None or (isinstance(comparable, float) and math.isnan(comparable))) else bool(comparable)
        out.append({"reading": r["reading"], "set": r["set"], "a": r["a"], "b": r["b"], "level": r["level"], "category": r["category"],
                    "ratio": _f(r["ratio"]), "pct": _f(r["pct"]), "ci_lo": _f(r["ci_lo"]), "ci_hi": _f(r["ci_hi"]),
                    "dm_p_holm": _f(r["dm_p_holm"]), "control_pct": _f(r.get("control_pct")),
                    "interval_below_zero": iv, "holm_below_005": holm, "below_permuted_control": below_ctrl,
                    "control_rule": "permuted" if has_ctrl else "none (no permuted control in §19.3)",
                    "comparable_coverage": comparable,
                    "gain": bool(iv and holm and bool(below_ctrl) and comparable) if has_ctrl else None})
    return out


KINDS = {"rq1_m5_snap_cost": run_m5_snap_cost}
