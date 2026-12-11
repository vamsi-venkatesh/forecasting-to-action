"""P16 (PROTOCOL.md §21, commit aa4cb0e): temperature as an outside signal for day-ahead electricity load,
GEFCom2012, 18 zones (RQ1, RQ3). Kind `rq1_load_temp`, dataset `gefcom2012_load`.

Decision and timing (§21.3): at the end of day D - 1 the capacity of every hour of day D is fixed. Known: load and
observed temperature up to the last hour of D - 1 and the calendar of D. The temperature of D is NOT known; the
variants that use it are bounds (H+T) or a simulation (H+Tsim).

Models (§21.4), one per zone, refitted at the start of each month on all earlier days (targets before the month's
first day), forecasting every day of that month from that day's own features (a direct day-ahead model: every
feature of day D is computed from load up to D - 1, the calendar of D and the variant's temperature):
  shared    hour, day of week, day of year, US federal holiday (Holiday_List.csv as listed); load at the same hour 1, 2
            and 7 days before; mean, minimum and maximum load of D - 1.
  lgbm:H          no temperature.
  lgbm:H+Tlag     observed temperature of D - 1: same hour, daily mean, minimum, maximum.
  lgbm:H+Tsim{s}  temperature of D with a simulated forecast error of total sd s (2, 4, 6 F; 4 is main) as a day-level
                  plus an hour-level Gaussian error of equal variance (sd s/sqrt 2 each), plus the Tlag features. The
                  model is trained on the same noisy series. Hours of D - 1 that enter a D feature (the three hours
                  before hours 1-3) are observed values: they are known at the decision time.
  lgbm:H+T        observed temperature of D: same hour, the three hours before, daily mean, minimum, maximum; plus Tlag.
  lgbm:H+T~perm   as H+T on a temperature series whose whole days are permuted within each calendar month (one
                  permutation for every station; seed in the config); Tlag also from the permuted series.
  LightGBM settings: the product's fixed defaults `forecast_worker.evaluate.LGBM_PARAMS`, untuned.
  Station: per zone, the station whose H+T model has the lowest mean absolute error on the last 8 weeks of 2005
  (2005-11-06..2005-12-31; the same monthly refits), chosen once. Second reading `@mean`: the mean of the 11 stations.
  Other methods: `seasonal_naive_7d` (same hour 7 days before); `hong` = Hong's benchmark regression (OLS: trend,
  month, weekday x hour, T, T^2, T^3, and T^k x month, T^k x hour, k = 1..3) on the observed temperature of D at the
  chosen station (`hong@mean`: the mean station), refitted monthly like the others.
Forecasts are made for every day from 2005-01-01 (2005 = warm-up year: station choice, error pool) to the last
scored day; only the scored days (params score_start..score_end) are scored.

Scoring (§21.5): hourly absolute error divided by the zone's in-sample mean absolute error of the 168-hour seasonal
naive (hours 2004-01-08..2005-12-31, before the first scored day); MAPE beside it. Missing or zero load hours are
left out of training targets and of every score. Size: percent change of the mean scaled error over zones and
days, two-way bootstrap (zones with replacement; days in moving blocks of 14) with 2,000 draws, seed = the config
seed (0); share of zones with a lower error. DM-HLN on the daily mean (over zones and hours) of the loss difference
with 7 autocovariances; Holm at 0.05 over the confirmatory family of §21.6 (H+Tlag, H+Tsim4, H+T vs H).
Capacity cost (§21.7): C = max(f, 0) x (1 + q), q the tau-quantile (linear interpolation) of the model's own
relative errors y / f - 1 (f > 0) for that zone and block of the day (hours 1-6, 7-12, 13-18, 19-24) on all earlier
forecast days (at least 60), tau = c_u / (c_u + c_o); cost c_o max(C - y, 0) + c_u max(y - C, 0), c_o = 1, summed
over the hours of a day. Ratios 1, 3 (primary), 10.

Progress: one line per finished task to THESIS_DATA_DIR/logs/<name>.log; each finished task is saved under
<run dir>/_partial/ and a restarted run skips it (the P14 runner).
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pandas as pd

from . import load_temp_data as LT
from . import rq1_m5_snap_cost as S
from . import significance as SG
from .rq1_iowa import _NoNetwork
from .rq2 import OUT, _f, _write

SNAIVE = "seasonal_naive_7d"
LGBM_VARIANTS = {   # name: (Tlag source, T-of-D source); sources: None | "obs" | "sim<sd>" | "perm"
    "H": (None, None), "H+Tlag": ("obs", None), "H+Tsim2": ("obs", "sim2"), "H+Tsim4": ("obs", "sim4"),
    "H+Tsim6": ("obs", "sim6"), "H+T": ("obs", "obs"), "H+T~perm": ("perm", "perm")}
TEMP_VARIANTS = [v for v in LGBM_VARIANTS if v != "H"]
SIM_SDS = (2, 4, 6)
READINGS = {"chosen": "", "mean": "@mean"}
COST_RATIOS = (1.0, 3.0, 10.0)
PRIMARY_RATIO = 3.0
BLOCKS = ((0, 6), (6, 12), (12, 18), (18, 24))           # hour columns 0..23 = hours 1..24
CONFIRMATORY = ("H+Tlag", "H+Tsim4", "H+T")
DESCRIPTIVE = ("H+Tsim2", "H+Tsim6", "H+T~perm")
SELECT_FIRST, SELECT_LAST = pd.Timestamp("2005-11-06"), pd.Timestamp("2005-12-31")
FORECAST_START = pd.Timestamp("2005-01-01")
SCALE_FIRST, SCALE_LAST = pd.Timestamp("2004-01-08"), pd.Timestamp("2005-12-31")
MIN_POOL_DAYS = 60
BLOCK_DAYS = 14
DM_LAGS = 7
BASE_COLS = ["hour", "dow", "doy", "holiday", "L1", "L2", "L7", "Lmean1", "Lmin1", "Lmax1"]
TLAG_COLS = ["Tl_h", "Tl_mean", "Tl_min", "Tl_max"]
TDAY_COLS = ["T_h", "T_h1", "T_h2", "T_h3", "T_mean", "T_min", "T_max"]


def method_name(v: str, reading: str = "chosen") -> str:
    return f"lgbm:{v}" + (READINGS[reading] if v != "H" else "")


# ------------------------------------------------------------------------------------------------ temperature series
def permute_days(days: pd.DatetimeIndex, seed: int) -> np.ndarray:
    """Index array p with T_perm[d] = T[p[d]]: whole days permuted among the days of each calendar month."""
    rng = np.random.default_rng(seed)
    p = np.arange(len(days))
    month = np.asarray(days.year * 100 + days.month)
    for m in np.unique(month):
        idx = np.flatnonzero(month == m)
        p[idx] = idx[rng.permutation(len(idx))]
    return p


def noisy(T: np.ndarray, sd: float, seed: int, source: int) -> np.ndarray:
    """T (days x 24) + a day-level and an hour-level Gaussian error, each of sd / sqrt(2), so the total sd is `sd`.
    Deterministic in (seed, source, sd)."""
    rng = np.random.default_rng([int(seed), int(source), int(round(sd * 10))])
    s = sd / math.sqrt(2)
    return T + rng.normal(0, s, (T.shape[0], 1)) + rng.normal(0, s, T.shape)


def temp_sources(T: np.ndarray, perm: np.ndarray, sim_seed: int, source: int) -> dict:
    """The series one zone's variants read for one station (or the mean, source 0): obs, perm, sim<sd>."""
    out = {"obs": T, "perm": T[perm]}
    for sd in SIM_SDS:
        out[f"sim{sd}"] = noisy(T, sd, sim_seed, source)
    return out


# ------------------------------------------------------------------------------------------------ features
def calendar_cols(days: pd.DatetimeIndex, holidays) -> dict:
    hol = set(pd.Timestamp(h) for h in holidays)
    return {"dow": np.asarray(days.dayofweek, float), "doy": np.asarray(days.dayofyear, float),
            "holiday": np.array([d in hol for d in days], float)}


def features(Y: np.ndarray, cal: dict, d_idx: np.ndarray, tlag: np.ndarray | None = None,
             tday: np.ndarray | None = None, tprev: np.ndarray | None = None) -> np.ndarray:
    """Feature rows for target days d_idx (each x 24 hours, day-major). Y, tlag, tday, tprev: days x 24 arrays.
    Load and tlag are read only at days d - 1, d - 2, d - 7; tday only at day d; tprev (the series for the hours of
    d - 1 that the three-hours-before features reach) only at day d - 1."""
    d_idx = np.asarray(d_idx)
    if (d_idx < 7).any():
        raise SystemExit("features need 7 earlier days")
    n = len(d_idx)
    rep = lambda v: np.repeat(v, 24)
    cols = [np.tile(np.arange(1, 25, dtype=float), n), rep(cal["dow"][d_idx]), rep(cal["doy"][d_idx]),
            rep(cal["holiday"][d_idx]), Y[d_idx - 1].ravel(), Y[d_idx - 2].ravel(), Y[d_idx - 7].ravel(),
            rep(np.nanmean(Y[d_idx - 1], axis=1)), rep(np.nanmin(Y[d_idx - 1], axis=1)), rep(np.nanmax(Y[d_idx - 1], axis=1))]
    if tlag is not None:
        P = tlag[d_idx - 1]
        cols += [P.ravel(), rep(P.mean(axis=1)), rep(P.min(axis=1)), rep(P.max(axis=1))]
    if tday is not None:
        Td = tday[d_idx]
        both = np.concatenate([tprev[d_idx - 1], Td], axis=1)          # 48 hours: d - 1, then d
        cols += [Td.ravel()] + [both[:, 24 - k:48 - k].ravel() for k in (1, 2, 3)]
        cols += [rep(Td.mean(axis=1)), rep(Td.min(axis=1)), rep(Td.max(axis=1))]
    return np.column_stack(cols)


def variant_features(v: str, Y, cal, d_idx, src: dict) -> np.ndarray:
    lag, day = LGBM_VARIANTS[v]
    tlag = src[lag] if lag else None
    tday = src[day] if day else None
    tprev = None if day is None else (src["perm"] if day == "perm" else src["obs"])
    return features(Y, cal, d_idx, tlag, tday, tprev)


def column_names(v: str) -> list[str]:
    lag, day = LGBM_VARIANTS[v]
    return BASE_COLS + (TLAG_COLS if lag else []) + (TDAY_COLS if day else [])


def valid_target(Y: np.ndarray) -> np.ndarray:
    """Missing and zero hours are left out of training targets and of scoring (§21.2)."""
    return np.isfinite(Y) & (Y > 0)


# ------------------------------------------------------------------------------------------------ models
def fit_predict_lgbm(v, Y, cal, src, train_days, fc_days, params):
    import lightgbm as lgb
    Xtr = variant_features(v, Y, cal, train_days, src)
    ytr = Y[train_days].ravel()
    ok = valid_target(Y[train_days]).ravel()
    m = lgb.LGBMRegressor(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr[ok], ytr[ok])
        f = m.predict(variant_features(v, Y, cal, fc_days, src))
    return f.reshape(len(fc_days), 24), int(ok.sum())


def hong_design(T: np.ndarray, days: pd.DatetimeIndex, d_idx: np.ndarray) -> np.ndarray:
    """Hong's benchmark (GEFCom2012 'vanilla'): intercept, trend, month (12), weekday x hour (168), T, T^2, T^3,
    T^k x month (36), T^k x hour (72). T in hundreds of F, trend in years, for conditioning (OLS is invariant)."""
    n = len(d_idx) * 24
    hour = np.tile(np.arange(24), len(d_idx))
    month = np.repeat(np.asarray(days.month)[d_idx] - 1, 24)
    wd = np.repeat(np.asarray(days.dayofweek)[d_idx], 24)
    trend = (np.repeat(d_idx, 24) * 24 + hour) / 8760.0
    t = T[d_idx].ravel() / 100.0
    X = [np.ones(n), trend]
    M = np.zeros((n, 12)); M[np.arange(n), month] = 1
    WH = np.zeros((n, 168)); WH[np.arange(n), wd * 24 + hour] = 1
    Hh = np.zeros((n, 24)); Hh[np.arange(n), hour] = 1
    X += [M, WH]
    for k in (1, 2, 3):
        tk = t ** k
        X += [tk, M * tk[:, None], Hh * tk[:, None]]
    return np.column_stack(X)


def fit_predict_hong(Y, T, days, train_days, fc_days):
    Xtr = hong_design(T, days, train_days)
    ytr = Y[train_days].ravel()
    ok = valid_target(Y[train_days]).ravel()
    beta, *_ = np.linalg.lstsq(Xtr[ok], ytr[ok], rcond=None)
    return (hong_design(T, days, fc_days) @ beta).reshape(len(fc_days), 24)


def leak_probe(Y, cal, src, d: int) -> dict:
    """Timing check inside the run: values of load and temperature from day d on are replaced; the features of day d
    must not change for H and H+Tlag (and the Tlag/load parts of every variant), and must change for H+T."""
    Y2 = Y.copy(); Y2[d:] = Y2[d:] * 1.7 + 11
    src2 = {k: a.copy() for k, a in src.items()}
    for k in src2:
        src2[k][d:] = src2[k][d:] + 9.0
    same, changed = {}, {}
    for v in LGBM_VARIANTS:
        a = variant_features(v, Y, cal, np.array([d]), src)
        b = variant_features(v, Y2, cal, np.array([d]), src2)
        nb = len(BASE_COLS) + (len(TLAG_COLS) if LGBM_VARIANTS[v][0] else 0)
        same[v] = bool(np.array_equal(a[:, :nb], b[:, :nb], equal_nan=True))
        changed[v] = bool(not np.array_equal(a, b, equal_nan=True))
    ok = all(same.values()) and not changed["H"] and not changed["H+Tlag"] and changed["H+T"]
    return {"ok": bool(ok), "load_and_lag_parts_unchanged": same, "any_feature_changed": changed}


# ------------------------------------------------------------------------------------------------ tasks
def month_starts(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.date_range(first.replace(day=1), last, freq="MS"))


def select_task(args):
    """One zone: H+T with each station, the monthly refits of Nov and Dec 2005, MAE on 2005-11-06..2005-12-31."""
    zone, Y, temps, perm, days, holidays, params = args
    t0 = time.perf_counter()
    cal = calendar_cols(days, holidays)
    sel = np.flatnonzero((days >= SELECT_FIRST) & (days <= SELECT_LAST))
    mae = {}
    for si, T in enumerate(temps):
        src = {"obs": T, "perm": T[perm]}
        err, n = 0.0, 0
        for ms in month_starts(SELECT_FIRST, SELECT_LAST):
            m0 = int(days.get_loc(ms))
            fc_days = sel[(sel >= m0) & (days[sel] < ms + pd.offsets.MonthBegin(1))]
            train = np.arange(7, m0)
            f, _ = fit_predict_lgbm("H+T", Y, cal, src, train, fc_days, params)
            ok = valid_target(Y[fc_days])
            err += float(np.abs(Y[fc_days] - f)[ok].sum()); n += int(ok.sum())
        mae[LT.STATIONS[si]] = err / n
    best = min(mae, key=lambda s: (mae[s], s))
    return {"zone": zone, "mae": mae, "station": int(best), "seconds": round(time.perf_counter() - t0, 1)}


def zone_month_task(args):
    """One zone x one month: every method fitted on the days before the month's first day, forecasting the month's
    days in [first_fc, last_fc]. Returns forecasts (days x 24) per method."""
    zone, ms, Y, srcs, days, holidays, params, first_fc, last_fc = args
    t0 = time.perf_counter()
    cal = calendar_cols(days, holidays)
    m0 = int(days.get_loc(ms))
    nxt = ms + pd.offsets.MonthBegin(1)
    fc_days = np.flatnonzero((days >= max(ms, first_fc)) & (days < nxt) & (days <= last_fc))
    train = np.arange(7, m0)
    if train.max() >= fc_days.min() or days[train.max()] >= ms:
        raise SystemExit("timing: a training target on or after the month's first day")
    out, info = {SNAIVE: Y[fc_days - 7].copy()}, {"zone": zone, "month": str(ms.date()), "train_days": int(len(train))}
    for reading, suffix in READINGS.items():
        src = srcs[reading]
        for v in LGBM_VARIANTS:
            if v == "H" and reading != "chosen":
                continue
            f, n = fit_predict_lgbm(v, Y, cal, src, train, fc_days, params)
            out[method_name(v, reading)] = f
            info["train_rows"] = n
        out["hong" + suffix] = fit_predict_hong(Y, src["obs"], days, np.arange(0, m0), fc_days)
    probe = {r: leak_probe(Y, cal, srcs[r], int(fc_days[0])) for r in READINGS}
    return {"zone": zone, "month": str(ms.date()), "days": fc_days, "fc": out, "info": info, "probe": probe,
            "seconds": round(time.perf_counter() - t0, 1)}


# ------------------------------------------------------------------------------------------------ the kind
def run_load_temp(resolved, spec, cal, panel, nodes, origins, out):
    if spec.id != "gefcom2012_load":
        raise SystemExit("rq1_load_temp runs on dataset gefcom2012_load only")
    del panel, cal
    if (nodes["ds"] >= pd.Timestamp(spec.reserved_start)).any():
        raise SystemExit("refused: the development run was handed a reserved day")
    with _NoNetwork():
        return _run(resolved, spec, nodes, origins, out)


def _run(resolved, spec, nodes, origins, out):
    t0 = time.perf_counter()
    P = dict(resolved["params"])
    from ..evaluate import LGBM_PARAMS
    params = dict(LGBM_PARAMS)
    s0, s1 = pd.Timestamp(P["score_start"]), pd.Timestamp(P["score_end"])
    want = pd.date_range(s0 - pd.Timedelta(days=1), s1 - pd.Timedelta(days=1), freq="D")
    if resolved["gap"] != 0 or resolved["horizons"] != [1] or list(pd.DatetimeIndex(origins)) != list(want):
        raise SystemExit("rq1_load_temp: gap 0, horizon 1, one origin per scored day (D - 1)")
    if s0 < pd.Timestamp("2006-01-01") or s1 > LT.DEV_LAST:
        raise SystemExit("§21.5: scored days lie in 2006-01-01..2008-06-29")
    zones = [int(z) for z in P["zones"]]
    if not set(zones) <= set(LT.ZONES):
        raise SystemExit(f"zones must be among {LT.ZONES}")
    data = LT.load_all()
    keep = data["days"] < pd.Timestamp(spec.reserved_start)
    days = data["days"][keep]
    nd = len(days)
    Yz = {z: data["load"][z][:nd] for z in zones}
    T = data["temp"][:, :nd]
    if not np.isfinite(T).all():
        raise SystemExit("a temperature hour is missing in the development days")
    holidays = [h for h in data["holidays"] if h < pd.Timestamp(spec.reserved_start)]
    perm = permute_days(days, int(P["perm_seed"]))
    sim_seed = int(P["sim_seed"])
    Tmean = T.mean(axis=0)
    workers = int(P.get("workers", 8))
    root = LT.D.data_dir()
    pdir = out / "_partial"

    # ---- station choice (one task per zone), then zone x month tasks
    sel_keys = [f"select|{z}" for z in zones]
    months = month_starts(FORECAST_START, s1)
    zm_keys = [f"zm|{z}|{m.date()}" for z in zones for m in months]
    prog = S.Progress(root / "logs" / f"{resolved['name']}.log", len(sel_keys) + len(zm_keys),
                      sum(S._part_path(pdir, k).exists() for k in sel_keys + zm_keys))

    def sel_gen():
        for z in zones:
            yield f"select|{z}", select_task, (z, Yz[z], [T[i] for i in range(T.shape[0])], perm, days, holidays, params)

    t_prep = time.perf_counter() - t0
    sel_res = S.run_tasks(sel_gen(), sel_keys, pdir, prog, workers)
    station = {z: sel_res[f"select|{z}"]["station"] for z in zones}
    src_cache = {}

    def src_for(source: int, Tser):
        if source not in src_cache:
            src_cache[source] = temp_sources(Tser, perm, sim_seed, source)
        return src_cache[source]

    def zm_gen():
        for z in zones:
            st = station[z]
            srcs = {"chosen": src_for(st, T[st - 1]), "mean": src_for(0, Tmean)}
            for m in months:
                yield (f"zm|{z}|{m.date()}", zone_month_task,
                       (z, m, Yz[z], srcs, days, holidays, params, FORECAST_START, s1))

    t_sel = time.perf_counter() - t0 - t_prep
    zm_res = S.run_tasks(zm_gen(), zm_keys, pdir, prog, workers)
    t_fit = time.perf_counter() - t0 - t_prep - t_sel
    prog.line("all tasks done; assembling readings")

    # ---- assemble forecasts (long: zone, day, hour, method)
    rows = []
    for k in zm_keys:
        r = zm_res[k]
        d = r["days"]
        for mth, f in r["fc"].items():
            rows.append(pd.DataFrame({"zone": r["zone"], "d": np.repeat(d, 24), "hour": np.tile(np.arange(1, 25), len(d)),
                                      "method": mth, "yhat": f.ravel()}))
    fc = pd.concat(rows, ignore_index=True)
    fc["y"] = np.nan
    for z in zones:
        msk = fc.zone == z
        fc.loc[msk, "y"] = Yz[z][fc.loc[msk, "d"].to_numpy(), fc.loc[msk, "hour"].to_numpy() - 1]
    fc["ds"] = days[fc.d.to_numpy()]
    fc["valid"] = valid_target(fc.y.to_numpy())
    fc["scored"] = (fc.ds >= s0) & (fc.ds <= s1)
    methods = sorted(fc.method.unique())
    scale = {z: insample_scale(Yz[z], days) for z in zones}
    fc["scale"] = fc.zone.map(scale)

    # ---- per zone-day errors (scored days)
    E = zone_day_errors(fc[fc.scored])
    # ---- capacity cost
    C, cap_checks = capacity_cost(fc, s0, s1)
    sets = {"all": zones, "without_9_10": [z for z in zones if z not in (9, 10)]}
    n_boot, seed = int(P.get("n_boot", 2000)), int(resolved["seed"])
    comps = comparisons(E, C, sets, n_boot, seed)
    cover = coverage_table(C, sets)
    per_zone = per_zone_table(E, C)
    metrics = metric_table(E, sets)
    verdict = verdicts(comps, E, sets)
    probes = [p for k in zm_keys for p in zm_res[k]["probe"].values()]
    fsc = fc[fc.scored]
    sanity = {
        "leak_probe": {"tasks": len(probes), "all_ok": bool(all(p["ok"] for p in probes))},
        "forecasts_positive": {m: _f(float((g.yhat > 0).mean())) for m, g in fsc.groupby("method")},
        "forecasts_all_positive": bool((fsc.yhat > 0).all()),
        "capacity": cap_checks,
        "coverage_vs_tau": [{k: _f(v) if isinstance(v, float) else v for k, v in r.items()}
                            for r in cover[cover.set == "all"].to_dict("records")],
        "station_choice": {str(z): {"station": station[z], "mae_by_station": {str(s): _f(v) for s, v in sel_res[f'select|{z}']['mae'].items()}}
                           for z in zones},
        "scales_insample_snaive168": {str(z): _f(scale[z]) for z in zones},
        "missing_or_zero_hours_left_out_of_scoring": int((~fsc[fsc.method == SNAIVE].valid).sum()),
        "perm_keeps_month_days": check_perm(days, perm),
    }
    # ---- write
    fx = fc.assign(dataset=spec.id, ds=fc.ds.dt.strftime("%Y-%m-%d"))[
        ["dataset", "zone", "ds", "hour", "method", "y", "yhat", "valid", "scored"]].sort_values(
        ["method", "zone", "ds", "hour"], kind="mergesort")
    E.assign(ds=E.ds.dt.strftime("%Y-%m-%d")).sort_values(["method", "zone", "ds"], kind="mergesort").to_csv(
        out / "errors_zone_day.csv", index=False, float_format="%.10g", lineterminator="\n")
    C.assign(ds=C.ds.dt.strftime("%Y-%m-%d")).sort_values(["ratio", "method", "zone", "ds"], kind="mergesort").to_csv(
        out / "cost_zone_day.csv", index=False, float_format="%.10g", lineterminator="\n")
    cover.to_csv(out / "coverage.csv", index=False, float_format="%.10g", lineterminator="\n")
    per_zone.to_csv(out / "per_zone.csv", index=False, float_format="%.10g", lineterminator="\n")
    pd.DataFrame([{"zone": z, "station": station[z], **{f"mae_st{s}": v for s, v in sel_res[f'select|{z}']['mae'].items()}}
                  for z in zones]).to_csv(out / "station_choice.csv", index=False, float_format="%.10g", lineterminator="\n")
    task_secs = [zm_res[k]["seconds"] for k in zm_keys]
    results = {"kind": resolved["kind"], "protocol": "PROTOCOL.md §21 (commit aa4cb0e)", "zones": zones,
               "score_start": str(s0.date()), "score_end": str(s1.date()), "forecast_start": str(FORECAST_START.date()),
               "scored_days": int(E.ds.nunique()), "methods": methods, "lgbm_params": params,
               "perm_seed": int(P["perm_seed"]), "sim_seed": sim_seed, "sim_sds": list(SIM_SDS),
               "cost_ratios": list(COST_RATIOS), "primary_ratio": PRIMARY_RATIO, "bootstrap": {
                   "draws": n_boot, "seed": seed, "zones": "with replacement", "days": f"moving blocks of {BLOCK_DAYS}"},
               "dm_lags": DM_LAGS, "station": {str(z): station[z] for z in zones},
               "verdicts": verdict, "sanity": sanity,
               "timing": {"prep_s": round(t_prep, 1), "select_s": round(t_sel, 1), "fit_s": round(t_fit, 1),
                          "zone_month_task_s_mean": round(float(np.mean(task_secs)), 2), "zone_month_task_s_max": max(task_secs),
                          "select_task_s": {str(z): sel_res[f'select|{z}']['seconds'] for z in zones},
                          "workers": workers, "note": "resumed runs: task seconds are those of the run that fitted the task"}}
    _write(out, resolved, fx, metrics, comps, results, [])
    prog.line("readings written")
    extra = ["errors_zone_day.csv", "cost_zone_day.csv", "coverage.csv", "per_zone.csv", "station_choice.csv"]
    pop = {"zones": len(zones), "scored_days": int(E.ds.nunique()), "methods": len(methods),
           "scored_hours_per_method": int(fsc[fsc.method == SNAIVE].valid.sum())}
    return OUT + extra, pop, {"timing_seconds": {"prep": round(t_prep, 1), "select": round(t_sel, 1), "fit": round(t_fit, 1),
                                                 "total_kind": round(time.perf_counter() - t0, 1)},
                              "tasks": {"select": len(sel_keys), "zone_month": len(zm_keys)}, "workers": workers}


def check_perm(days, perm) -> dict:
    month = np.asarray(days.year * 100 + days.month)
    same_month = bool((month[perm] == month).all())
    bijection = bool(np.array_equal(np.sort(perm), np.arange(len(perm))))
    return {"ok": same_month and bijection, "same_month": same_month, "each_day_once": bijection,
            "share_days_moved": _f(float((perm != np.arange(len(perm))).mean()))}


# ------------------------------------------------------------------------------------------------ scores
def insample_scale(Y: np.ndarray, days: pd.DatetimeIndex) -> float:
    """Mean |y_t - y_{t-168}| over the hours of 2004-01-08..2005-12-31 where both hours are valid."""
    i0, i1 = int(days.get_loc(SCALE_FIRST)), int(days.get_loc(SCALE_LAST))
    a, b = Y[i0:i1 + 1], Y[i0 - 7:i1 - 6]
    ok = valid_target(a) & valid_target(b)
    return float(np.abs(a - b)[ok].mean())


def zone_day_errors(f: pd.DataFrame) -> pd.DataFrame:
    g = f[f.valid].assign(sae=lambda x: (x.y - x.yhat).abs() / x.scale, ape=lambda x: (x.y - x.yhat).abs() / x.y)
    return g.groupby(["zone", "ds", "method"], as_index=False).agg(sae=("sae", "mean"), ape=("ape", "mean"), n_hours=("sae", "size"))


def block_of(hour) -> np.ndarray:
    return (np.asarray(hour) - 1) // 6


def quantile_pool(E: np.ndarray, k: int, taus) -> np.ndarray | None:
    """tau-quantiles of the finite values in rows 0..k-1 of E (days x hours of one block); None below 60 days."""
    P = E[:k]
    days_with = int(np.isfinite(P).any(axis=1).sum())
    if days_with < MIN_POOL_DAYS:
        return None
    v = P[np.isfinite(P)]
    return np.quantile(v, taus)


def capacity_cost(fc: pd.DataFrame, s0, s1) -> tuple[pd.DataFrame, dict]:
    """§21.7. For each zone, method, block and scored day D: q from the relative errors of all forecast days before D
    (f > 0, valid y). Returns cost per (ratio, zone, day, method) and checks."""
    taus = np.array([r / (1 + r) for r in COST_RATIOS])
    rows, neg, min_pool, in_band, in_band_n, earlier_ok = [], 0, math.inf, {}, {}, True
    for (z, m), g in fc.groupby(["zone", "method"], sort=True):
        g = g.sort_values(["d", "hour"])
        dd = np.unique(g.d.to_numpy())
        F = g.yhat.to_numpy().reshape(len(dd), 24)
        Yv = g.y.to_numpy().reshape(len(dd), 24)
        V = g.valid.to_numpy().reshape(len(dd), 24)
        if not (np.diff(dd) == 1).all():
            raise SystemExit("capacity: forecast days must be consecutive")
        R = np.where(V & (F > 0), Yv / np.where(F > 0, F, np.nan) - 1, np.nan)
        dsd = pd.DatetimeIndex(g.ds.to_numpy().reshape(len(dd), 24)[:, 0])
        sc = np.flatnonzero((dsd >= s0) & (dsd <= s1))
        Q = np.full((len(dd), 4, len(taus)), np.nan)
        for b, (h0, h1) in enumerate(BLOCKS):
            Eb = R[:, h0:h1]
            for k in sc:
                q = quantile_pool(Eb, k, taus)
                if q is None:
                    raise SystemExit(f"§21.7: fewer than {MIN_POOL_DAYS} earlier days for zone {z} {m} on {dsd[k].date()}")
                earlier_ok &= bool(dd[:k].max() < dd[k])
                min_pool = min(min_pool, int(np.isfinite(Eb[:k]).sum()))
                Q[k, b] = q
        for ti, ratio in enumerate(COST_RATIOS):
            q = np.repeat(Q[sc][:, :, ti], 6, axis=1)                     # days x 24
            cap = np.maximum(F[sc], 0) * (1 + q)
            neg += int((cap < 0).sum())
            y = Yv[sc]
            v = V[sc]
            cost = np.where(v, S.excess_cost(cap, np.where(v, y, 0), ratio), 0.0)
            cov = np.where(v, (y <= cap).astype(float), np.nan)
            band = np.where(v, ((cap >= 0.5 * y) & (cap <= 2 * y)).astype(float), np.nan)
            key = (m, ratio)
            in_band[key] = in_band.get(key, 0.0) + float(np.nansum(band))
            in_band_n[key] = in_band_n.get(key, 0) + int(v.sum())
            rows.append(pd.DataFrame({"ratio": ratio, "zone": z, "ds": dsd[sc], "method": m, "cost": cost.sum(axis=1),
                                      "coverage": np.nanmean(cov, axis=1), "covered_hours": np.nansum(cov, axis=1),
                                      "n_hours": v.sum(axis=1), "y_sum": np.where(v, y, 0).sum(axis=1)}))
    C = pd.concat(rows, ignore_index=True)
    checks = {"capacity_never_negative": neg == 0, "negative_capacity_points": neg,
              "min_errors_in_a_quantile_pool": None if min_pool == math.inf else int(min_pool),
              "pool_uses_only_earlier_days": bool(earlier_ok),
              "share_capacity_between_0.5_and_2_times_load": {f"{m}|{r:g}": _f(in_band[(m, r)] / in_band_n[(m, r)])
                                                               for (m, r) in sorted(in_band)},
              "cost_of_C_equals_y_is_zero": bool(np.all(S.excess_cost(np.ones(3), np.ones(3), 3.0) == 0))}
    return C, checks


# ------------------------------------------------------------------------------------------------ comparisons
def zone_day_matrix(T: pd.DataFrame, method: str, value: str, zones) -> tuple[np.ndarray, list]:
    w = T[(T.method == method) & T.zone.isin(zones)].pivot(index="zone", columns="ds", values=value).sort_index().sort_index(axis=1)
    return w.to_numpy(float), list(w.columns)


def block_bootstrap_pct(A: np.ndarray, B: np.ndarray, n_boot: int, seed: int, block: int = BLOCK_DAYS):
    """pct = mean(A) / mean(B) - 1 over zones x days; 95 % interval from a two-way bootstrap: zones with replacement
    (when more than one), days in moving blocks of `block` consecutive days; the same draws for A and B."""
    if A.shape != B.shape or not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise SystemExit("bootstrap: matrices must be complete and of one shape")
    nz, ndy = A.shape
    est = A.mean() / B.mean() - 1
    rng = np.random.default_rng(seed)
    b = min(block, ndy)
    nblk = int(math.ceil(ndy / b))
    starts = rng.integers(0, ndy - b + 1, (n_boot, nblk))
    di = (starts[:, :, None] + np.arange(b)[None, None, :]).reshape(n_boot, -1)[:, :ndy]
    zi = rng.integers(0, nz, (n_boot, nz)) if nz > 1 else np.zeros((n_boot, 1), int)
    wz = np.zeros((n_boot, nz)); np.add.at(wz, (np.arange(n_boot)[:, None], zi), 1)
    wd = np.zeros((n_boot, ndy)); np.add.at(wd, (np.arange(n_boot)[:, None], di), 1)
    num = np.einsum("bz,zd,bd->b", wz, A, wd)
    den = np.einsum("bz,zd,bd->b", wz, B, wd)
    lo, hi = np.percentile(num / den - 1, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def pair_cell(T, a, b, value, zones, n_boot, seed) -> dict:
    A, da = zone_day_matrix(T, a, value, zones)
    B, db = zone_day_matrix(T, b, value, zones)
    if A.size == 0 or B.size == 0 or da != db:
        return {}
    est, lo, hi = block_bootstrap_pct(A, B, n_boot, seed)
    dm = SG.dm_hln((A - B).mean(axis=0), DM_LAGS)
    return {"zones": int(A.shape[0]), "days": int(A.shape[1]), "value_a": float(A.mean()), "value_b": float(B.mean()),
            "pct": est, "ci_lo": lo, "ci_hi": hi, "dm_stat": dm["stat"], "dm_p": dm["p"],
            "share_zones_lower": float((A.mean(axis=1) < B.mean(axis=1)).mean())}


def comparisons(E, C, sets, n_boot, seed) -> pd.DataFrame:
    """Every method against lgbm:H, for the error (sae and ape) and for the cost at each ratio; per scored set and
    station reading. Holm over the confirmatory family (H+Tlag, H+Tsim4, H+T vs H) per (measure, set, reading,
    ratio); other pairs are descriptive (dm_p_holm empty)."""
    rows = []
    b = "lgbm:H"
    for sname, zones in sets.items():
        for reading, suffix in READINGS.items():
            ctrl = method_name("H+T~perm", reading)
            pairs = [(method_name(v, reading), "confirmatory" if v in CONFIRMATORY else "descriptive", v)
                     for v in CONFIRMATORY + DESCRIPTIVE] + [("hong" + suffix, "descriptive", "hong")]
            if reading == "chosen":
                pairs.append((SNAIVE, "descriptive", "snaive"))
            for measure, T, ratios, value in (("scaled_error", E, [math.nan], "sae"), ("mape", E, [math.nan], "ape"),
                                              ("cost", C, list(COST_RATIOS), "cost")):
                for ratio in ratios:
                    Tr = T if measure != "cost" else T[T.ratio == ratio]
                    rc = pair_cell(Tr, ctrl, b, value, zones, n_boot, seed)
                    for a, fam, v in pairs:
                        r = pair_cell(Tr, a, b, value, zones, n_boot, seed)
                        if not r:
                            continue
                        row = {"measure": measure, "set": sname, "reading": reading, "ratio": ratio, "a": a, "b": b,
                               "variant": v, "family": fam, "control": ctrl if a != ctrl else None, **r,
                               "control_value": rc.get("value_a", math.nan), "control_pct": rc.get("pct", math.nan)}
                        if measure == "cost":
                            Ca, Cb = Tr[(Tr.method == a) & Tr.zone.isin(zones)], Tr[(Tr.method == b) & Tr.zone.isin(zones)]
                            ca = float(Ca.covered_hours.sum() / Ca.n_hours.sum())
                            cb = float(Cb.covered_hours.sum() / Cb.n_hours.sum())
                            row.update(coverage_a=ca, coverage_b=cb, tau=ratio / (1 + ratio), comparable=bool(abs(ca - cb) <= 0.05))
                        else:
                            row.update(coverage_a=math.nan, coverage_b=math.nan, tau=math.nan, comparable=None)
                        rows.append(row)
    c = pd.DataFrame(rows)
    c["dm_p_holm"] = math.nan
    conf = c[c.family == "confirmatory"]
    for _, g in conf.groupby(["measure", "set", "reading", "ratio"], dropna=False):
        _, adj = SG.holm(g.dm_p.to_numpy(float))
        c.loc[g.index, "dm_p_holm"] = adj
    cols = ["measure", "set", "reading", "ratio", "a", "b", "variant", "family", "control", "zones", "days", "value_a",
            "value_b", "pct", "ci_lo", "ci_hi", "dm_stat", "dm_p", "dm_p_holm", "share_zones_lower", "control_value",
            "control_pct", "coverage_a", "coverage_b", "tau", "comparable"]
    return c[cols]


def coverage_table(C, sets) -> pd.DataFrame:
    rows = []
    for sname, zones in sets.items():
        for (ratio, m), g in C[C.zone.isin(zones)].groupby(["ratio", "method"]):
            cov = float(g.covered_hours.sum() / g.n_hours.sum())
            tau = ratio / (1 + ratio)
            rows.append({"set": sname, "ratio": ratio, "method": m, "tau": tau, "coverage": cov,
                         "coverage_minus_tau": cov - tau, "zones": int(g.zone.nunique()), "days": int(g.ds.nunique()),
                         "total_cost": float(g.cost.sum())})
    t = pd.DataFrame(rows)
    base = t[t.method == "lgbm:H"].set_index(["set", "ratio"]).total_cost
    t["cost_rel_to_H"] = t.total_cost / pd.Series(list(zip(t.set, t.ratio))).map(base).to_numpy()
    return t


def per_zone_table(E, C) -> pd.DataFrame:
    e = E.groupby(["zone", "method"], as_index=False).agg(mean_scaled_error=("sae", "mean"), mape=("ape", "mean"))
    base = e[e.method == "lgbm:H"].set_index("zone").mean_scaled_error
    e["error_pct_vs_H"] = e.mean_scaled_error / e.zone.map(base) - 1
    c = C.groupby(["zone", "method", "ratio"], as_index=False).agg(cost=("cost", "sum"), covered=("covered_hours", "sum"),
                                                                    n=("n_hours", "sum"))
    c["coverage"] = c.covered / c.n
    cb = c[c.method == "lgbm:H"].set_index(["zone", "ratio"]).cost
    c["cost_pct_vs_H"] = c.cost / pd.Series(list(zip(c.zone, c.ratio))).map(cb).to_numpy() - 1
    cw = c.pivot_table(index=["zone", "method"], columns="ratio", values=["cost_pct_vs_H", "coverage"])
    cw.columns = [f"{a}_r{b:g}" for a, b in cw.columns]
    return e.merge(cw.reset_index(), on=["zone", "method"], how="left")


def metric_table(E, sets) -> pd.DataFrame:
    rows = []
    for sname, zones in sets.items():
        g0 = E[E.zone.isin(zones)]
        for m, g in g0.groupby("method"):
            rows.append({"set": sname, "zone": "ALL", "method": m, "mean_scaled_error": float(g.sae.mean()),
                         "mape_pct": 100 * float(g.ape.mean()), "zone_days": int(len(g)), "hours": int(g.n_hours.sum())})
    for (z, m), g in E.groupby(["zone", "method"]):
        rows.append({"set": "zone", "zone": str(z), "method": m, "mean_scaled_error": float(g.sae.mean()),
                     "mape_pct": 100 * float(g.ape.mean()), "zone_days": int(len(g)), "hours": int(g.n_hours.sum())})
    t = pd.DataFrame(rows)
    sn = t[t.method == SNAIVE].set_index(["set", "zone"]).mean_scaled_error
    t["rel_to_snaive"] = t.mean_scaled_error / pd.Series(list(zip(t.set, t.zone))).map(sn).to_numpy()
    return t


def verdicts(comps: pd.DataFrame, E: pd.DataFrame, sets: dict) -> list[dict]:
    """§21.6 (error) and §21.7 (cost at ratio 3) for the confirmatory variants, per set and station reading.
    Error pass: Holm p < 0.05 with the change below zero and the interval below zero; mean error below H+T~perm;
    mean error below H and below the seasonal naive. Cost 'lowers cost': interval below zero, Holm p < 0.05, cost below
    H+T~perm, coverage within 5 points of H (else 'not comparable')."""
    out = []
    for r in comps[comps.family == "confirmatory"].to_dict("records"):
        if r["measure"] == "mape" or (r["measure"] == "cost" and r["ratio"] != PRIMARY_RATIO):
            continue
        iv = bool(r["ci_hi"] < 0)
        holm = bool(math.isfinite(r["dm_p_holm"]) and r["dm_p_holm"] < 0.05 and r["pct"] < 0)
        below_ctrl = bool(r["value_a"] < r["control_value"])
        rec = {"measure": r["measure"], "set": r["set"], "reading": r["reading"], "ratio": _f(r["ratio"]), "a": r["a"],
               "b": r["b"], "pct": _f(r["pct"]), "ci_lo": _f(r["ci_lo"]), "ci_hi": _f(r["ci_hi"]),
               "dm_p_holm": _f(r["dm_p_holm"]), "interval_below_zero": iv, "holm_in_favour": holm,
               "below_permuted_control": below_ctrl,
               "primary": bool(r["set"] == "all" and r["reading"] == "chosen")}
        if r["measure"] == "scaled_error":
            zones = sets[r["set"]]
            sn = float(E[(E.method == SNAIVE) & E.zone.isin(zones)].sae.mean())
            below_h_sn = bool(r["value_a"] < r["value_b"] and r["value_a"] < sn)
            rec.update(below_H_and_snaive=below_h_sn, snaive_value=_f(sn), passes=bool(iv and holm and below_ctrl and below_h_sn))
        else:
            comp = bool(r["comparable"])
            rec.update(coverage_a=_f(r["coverage_a"]), coverage_b=_f(r["coverage_b"]), comparable_coverage=comp,
                       lowers_cost=bool(iv and holm and below_ctrl and comp) if comp else "not comparable")
        out.append(rec)
    return out


KINDS = {"rq1_load_temp": run_load_temp}
