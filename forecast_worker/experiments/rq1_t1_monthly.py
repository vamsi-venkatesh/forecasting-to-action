"""T1 Part A (PROTOCOL_T1.md section 1): the methods the proposal names, on the monthly RQ1 track.

Kind `rq1_t1_monthly`. Datasets, origins, horizons, gap, indicator set and the rq1 parameters are those of the
development configs rq1_indicators_de / rq1_indicators_us (copied unchanged into the T1 configs). Development only:
the kind refuses a run in which the reserved block was opened.

Added methods, every one issued at the rq1 cutoff C(O) = O + gap + 1 months from the target history as known at C(O)
(`rq1.target_view`, months <= O), horizon h targeting O + gap + h:
  * naive, ets, arima: StatsForecast Naive, AutoETS, AutoARIMA with the season rules of the harness wrapper
    (`evaluate._forecast_at`: season 12 when a series has >= cal.min_seasonal = 24 months at the origin, else 1).
  * dynamic regression (regression with ARIMA errors, StatsForecast ARIMA with exogenous regressors), per series,
    origin and horizon. The ARIMA order (p, d, q)(P, D, Q)_m and the constant/drift choice come from the AutoARIMA
    search on history only at that origin and are reused unchanged by the three variants:
      dr:history   the reused order, no regressor;
      dr:realtime  + the 4 indicators as known at C(O) (`rq1_data.as_of`; months <= O + gap, as rq1), each entered
                   at the lag k_i = L - p*_i (L = target month, p*_i = latest month of indicator i published by C(O)),
                   so the target month's regressor is the latest published value and no later value is used;
      dr:oracle    + the 4 indicators' final vintage with no delay: p*_i = O + gap, lag k = h (rq1's oracle month).
    Regressor = log of the indicator level, standardised on the training rows of that fit only. The three variants
    are estimated on the same months: those where every real-time and oracle regressor exists (the first k months of
    a series have no lagged regressor). The full-history AutoARIMA forecast is reported as `arima` (deviation
    2026-11-15 in PROTOCOL_T1.md). If the order search fails, every arima / dr cell of that series and origin is the
    seasonal-naive forecast; if one regression fit fails, that cell is; both counts are reported.
  * selection stability of the recorded LightGBM real-time variant and its 10 placebo draws: the rq1 tasks are
    rebuilt exactly as `rq1.run_rq1` builds them, those 11 variants are refitted with total-gain logging, and their
    forecasts are compared value for value with the recorded run before any gain is used (refused if different).
Reused from the recorded rq1 run (read from its folder, which is verified first; its forecasts.parquet and results.json
are inputs of this run): snaive and every lgbm:* / arx:* forecast and the MASE scale s_m.
Pre-specified test (secondary family): dr:realtime vs dr:history, Holm over the 4 horizons; verdict = Holm rejection
AND a block-bootstrap 95% interval excluding 0. Everything else is descriptive / exploratory (BH).
"""
from __future__ import annotations

import itertools
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import datasets as D
from . import rq1
from . import rq1_data as RD
from .rq1_iowa import _NoNetwork
from .rq2 import OUT, _f, _write, run_family
from .significance import verdict

STAT = ("naive", "ets", "arima")
DR = ("dr:history", "dr:realtime", "dr:oracle")
TOPK = 5


def _months(a, b) -> int:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return (b.year - a.year) * 12 + b.month - a.month


# ------------------------------------------------------------------------------------------ regressors
def indicator_logs(view: pd.DataFrame, last_period) -> dict[str, pd.Series]:
    """log level per indicator from a vintage view, periods <= last_period (values <= 0 dropped)."""
    out = {}
    for ind in sorted(view["indicator_id"].unique()):
        s = view[(view.indicator_id == ind) & (view.period <= pd.Timestamp(last_period))].set_index("period")["value"].sort_index()
        s = s[s > 0]
        out[ind] = np.log(s.astype(float))
    return out


def lagged_regressors(logs: dict[str, pd.Series], pstar: dict, months: pd.DatetimeIndex, L) -> tuple[pd.DataFrame, dict]:
    """Regressor i for month t = logs_i[t - k_i] with k_i = L - p*_i (months). Returns (frame indexed by `months`,
    lags). By construction month L uses logs_i[p*_i] and every month <= L uses a period <= p*_i."""
    cols, lags = {}, {}
    for ind, s in logs.items():
        k = _months(pstar[ind], L)
        if k < 0:
            raise ValueError("a regressor period after the target month")
        lags[ind] = k
        src = [m - pd.DateOffset(months=k) for m in months]
        cols[ind] = s.reindex(pd.DatetimeIndex(src)).to_numpy(float)
    return pd.DataFrame(cols, index=months), lags


def standardise(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def order_of(model) -> dict:
    """The AutoARIMA choice: order, seasonal order, season length, constant / drift."""
    p, q, P, Q, m, d, Dd = (int(x) for x in model.model_["arma"])
    coef = model.model_["coef"]
    return {"order": (p, d, q), "seasonal_order": (P, Dd, Q), "season_length": m,
            "include_mean": "intercept" in coef, "include_drift": "drift" in coef}


class Inadmissible(ValueError):
    """A fixed-order fit that the AutoARIMA search itself would reject (deviation 2 of 2026-11-15)."""


def admissible(fit: dict) -> bool:
    """The admissibility test StatsForecast's AutoARIMA search applies to every candidate (statsforecast/arima.py,
    `myarima`, copied): the smallest root modulus of the expanded AR polynomial 1 - phi(B) and of the expanded MA
    polynomial 1 + theta(B) must be >= 1.01, and every coefficient variance must be defined (`checkarima`)."""
    minroot = 2.0
    for vec, sign in ((np.asarray(fit["model"]["phi"], float), -1.0), (np.asarray(fit["model"]["theta"], float), 1.0)):
        k = np.abs(vec) > 1e-8
        last = int(np.max(np.where(k)[0])) if k.any() else 0
        if k.any():
            r = np.polynomial.polynomial.polyroots(np.append(1.0, sign * vec[: last + 1]))
            if r.size:
                minroot = min(minroot, float(np.min(np.abs(r))))
    vc = fit.get("var_coef")
    bad_var = vc is not None and bool(np.isnan(np.sqrt(np.diag(np.asarray(vc, float)))).any())
    return minroot >= 1.01 and not bad_var


def fit_fixed(y: np.ndarray, X: np.ndarray | None, order: dict, steps: int, Xf: np.ndarray | None) -> float:
    """ARIMA with the given (reused) order, optionally with regressors; the forecast `steps` ahead. A fit that fails
    the search's own admissibility test raises Inadmissible (the caller falls back to seasonal naive and counts it)."""
    from statsforecast.models import ARIMA
    m = ARIMA(order=order["order"], seasonal_order=order["seasonal_order"], season_length=order["season_length"],
              include_mean=order["include_mean"], include_drift=order["include_drift"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(y, X=X)
        if not admissible(m.model_):
            raise Inadmissible("fit fails the AutoARIMA admissibility test")
        f = m.predict(steps, X=Xf)["mean"]
    return float(f[-1])


# --------------------------------------------------------------------------------------- one origin
def origin_task(args):
    """Every series at one outer origin O: naive / ets / arima and the three dr variants for every horizon."""
    O, gap, H, wide, rt_view, final_view, min_seasonal = args
    from statsforecast.models import AutoARIMA, AutoETS
    O = pd.Timestamp(O)
    rt_logs = indicator_logs(rt_view, O + pd.DateOffset(months=gap))
    rt_pstar = {i: s.index.max() for i, s in rt_logs.items()}
    or_logs = indicator_logs(final_view, O + pd.DateOffset(months=gap))
    or_pstar = {i: O + pd.DateOffset(months=gap) for i in or_logs}
    steps = gap + max(H)
    rows, audit = [], []
    for s in wide.columns:
        col = wide[s].dropna()
        col = col[col.index <= O]
        if col.empty or col.index.max() != O or len(pd.date_range(col.index.min(), O, freq="MS")) != len(col):
            audit.append({"series": s, "origin": str(O.date()), "event": "skipped: history not contiguous up to the origin"})
            continue
        y = col.to_numpy(float)
        season = 12 if len(y) >= min_seasonal else 1
        k12 = lambda h: math.ceil((gap + h) / 12)
        sn = {h: float(col.get(O + pd.DateOffset(months=gap + h - 12 * k12(h)), math.nan)) for h in H}
        out = {("naive", h): float(y[-1]) for h in H}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e = AutoETS(season_length=season).fit(y).predict(steps)["mean"]
            out.update({("ets", h): float(e[gap + h - 1]) for h in H})
        except Exception as ex:                       # counted, never silently replaced
            audit.append({"series": s, "origin": str(O.date()), "event": f"ets failed: {type(ex).__name__}"})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                am = AutoARIMA(season_length=season).fit(y)
                a = am.predict(steps)["mean"]
            order = order_of(am)
            if not np.isfinite(a).all():
                raise ValueError("non-finite AutoARIMA forecast")
            out.update({("arima", h): float(a[gap + h - 1]) for h in H})
        except Exception as ex:
            order = None
            audit.append({"series": s, "origin": str(O.date()), "event": f"fallback_order_search: {type(ex).__name__}"})
            out.update({(m, h): sn[h] for m in ("arima",) + DR for h in H})
        if order is not None:
            for h in H:
                L = O + pd.DateOffset(months=gap + h)
                future = pd.date_range(O + pd.DateOffset(months=1), L, freq="MS")
                allm = col.index.append(future)
                Xrt, lag_rt = lagged_regressors(rt_logs, rt_pstar, allm, L)
                Xor, lag_or = lagged_regressors(or_logs, or_pstar, allm, L)
                ok = (Xrt.loc[col.index].notna().all(1) & Xor.loc[col.index].notna().all(1)).to_numpy()
                fut_ok = Xrt.loc[future].notna().all().all() and Xor.loc[future].notna().all().all()
                first = int(np.argmax(ok)) if ok.any() else len(ok)
                if not fut_ok or not ok[first:].all() or len(ok) - first < 2 * 12 + 2:
                    audit.append({"series": s, "origin": str(O.date()), "horizon": h, "event": "fallback_no_regressor_sample"})
                    out.update({(m, h): sn[h] for m in DR})
                    continue
                yy = y[first:]
                audit.append({"series": s, "origin": str(O.date()), "horizon": h, "event": "fit", "order": order,
                              "rows": int(len(yy)), "rows_dropped_for_lags": first, "lags_realtime": lag_rt, "lags_oracle": lag_or})
                for m, X in (("dr:history", None), ("dr:realtime", Xrt), ("dr:oracle", Xor)):
                    try:
                        if X is None:
                            v = fit_fixed(yy, None, order, gap + h, None)
                        else:
                            xtr, xf = standardise(X.loc[col.index].to_numpy(float)[first:], X.loc[future].to_numpy(float))
                            v = fit_fixed(yy, xtr, order, gap + h, xf)
                        if not math.isfinite(v):
                            raise ValueError("non-finite")
                        out[(m, h)] = v
                    except Exception as ex:
                        audit.append({"series": s, "origin": str(O.date()), "horizon": h, "event": f"fallback_fit {m}: {type(ex).__name__}"})
                        out[(m, h)] = sn[h]
        for (m, h), v in out.items():
            rows.append({"series": s, "origin": O, "horizon": h, "method": m, "yhat": v})
    return pd.DataFrame(rows), audit


# ------------------------------------------------------------------- selection stability (rq1 rebuilt)
def rebuild_rq1_tasks(resolved, P, tvint, ind, origins, gap, H, only: list[str]):
    """The task tuples `rq1.run_rq1` builds (same code path, copied without change of logic), restricted to `only`."""
    first_t, last_O = pd.Timestamp(P["train_start"]), origins[-1]
    ts = list(pd.date_range(first_t, last_O, freq="MS"))
    series = sorted(tvint["indicator_id"].unique())
    lags = rq1.lag_features(tvint, ts, gap, series)
    ext = {"history": pd.DataFrame({"t": ts})}
    ext["realtime"] = rq1.ext_features(ind, ts, gap, "realtime")
    ext["oracle"] = rq1.ext_features(ind, ts, gap, "oracle")
    for k in range(int(P.get("placebo_draws", 10))):
        ext[f"placebo{k}"] = rq1.ext_features(rq1.placebo_vintages(ind, int(resolved["seed"]) + k, "placebo"), ts, gap, "realtime")
    for k in range(int(P.get("shuffled_draws", 5))):
        ext[f"shuffled{k}"] = rq1.ext_features(rq1.placebo_vintages(ind, int(resolved["seed"]) + 1000 + k, "shuffled"), ts, gap, "realtime")
    base = lags.dropna(subset=["y_t"] + [f"lag{k}" for k in range(1, 25)])
    ok_t = set(base.t)
    for v in ext.values():
        cols = [c for c in v.columns if c != "t"]
        ok_t &= set(v.loc[v[cols].notna().all(axis=1), "t"]) if cols else set(v.t)
    base = base[base.t.isin(ok_t)].reset_index(drop=True)
    labels_of = {}
    for O in origins:
        w = rq1.target_view(tvint, rq1.cutoff(O, gap))
        long = w.stack().rename("yL").reset_index().rename(columns={"period": "L", "indicator_id": "series"})
        for h in H:
            b = base[base.t <= rq1._m(O, -(gap + h))].assign(L=lambda x: x.t.map(lambda t: rq1._m(t, gap + h)))
            b = b.merge(long, on=["series", "L"], how="inner")
            b = b[(b.yL > 0) & (b.y_t > 0)]
            labels_of[(O, h)] = b.assign(z=np.log(b.yL / b.y_t), tmonth=b.L.dt.month)
    grid = sorted((pn, {**rq1._lgbm_base(), **over}) for pn, over in P["param_sets"].items())
    tasks = []
    for name in only:
        v = ext[name]
        cols = [c for c in v.columns if c != "t"]
        bv = base.merge(v, on="t", how="left")
        lab = {k: x.merge(v, on="t", how="left") for k, x in labels_of.items()}
        tasks.append((name, bv, cols, lab, origins, H, gap, grid, int(P.get("inner_months", 12)), float(P.get("ridge_alpha", 1.0))))
    return tasks


def gain_task(args):
    """`rq1._task` for LightGBM only, with the final model's total gain per feature recorded."""
    name, base, ext_cols, labels, origins, horizons, gap, grid, inner_months, alpha = args
    feats = [f"lag{k}" for k in rq1.LAGS] + list(rq1.SA) + ext_cols
    rows, chosen, gains = [], [], []
    for O in origins:
        for h in horizons:
            tr = rq1.with_seasonal(labels[(O, h)], gap, h)
            te = rq1.with_seasonal(base[(base.t == O)].assign(tmonth=rq1._m(O, gap + h).month), gap, h)
            if tr.empty or te.empty:
                continue
            Xtr_l, Xte_l = rq1.design(tr, feats, False), rq1.design(te, feats, False)
            z = tr["z"].to_numpy(float)
            split = rq1._m(O, -inner_months)
            fit_in, val = (tr["L"] <= split).to_numpy(), (tr["L"] > split).to_numpy()
            scores = []
            for pn, params in grid:
                if fit_in.sum() < 50 or val.sum() == 0:
                    scores.append(math.nan)
                    continue
                m = rq1._fit_lgbm(Xtr_l[fit_in], z[fit_in], params)
                scores.append(float(np.mean(np.abs(m.predict(Xtr_l[val]) - z[val]))))
            best = int(np.nanargmin(scores)) if np.isfinite(scores).any() else 0
            m = rq1._fit_lgbm(Xtr_l, z, grid[best][1])
            zl = m.predict(Xte_l)
            g = m.booster_.feature_importance(importance_type="gain")
            names = feats + ["tmonth"]
            gains += [{"variant": name, "origin": str(O.date()), "horizon": h, "feature": f, "gain": float(v)} for f, v in zip(names, g)]
            chosen.append({"variant": name, "origin": str(O.date()), "horizon": h, "params": grid[best][0]})
            rows.append(pd.DataFrame({"series": te["series"].to_numpy(), "origin": O, "horizon": h, "method": f"lgbm:{name}",
                                      "yhat": te["y_t"].to_numpy(float) * np.exp(zl)}))
    return name, pd.concat(rows, ignore_index=True), chosen, gains


def stability(gains: pd.DataFrame, ext_features: list[str], k: int = TOPK) -> tuple[pd.DataFrame, dict]:
    """Per feature: share of (origin, horizon) cells in which it is among the top-k external features by total gain.
    Jaccard: per horizon, the mean over origin pairs of |A n B| / |A u B| of the top-k sets; then the mean over
    horizons. Ties are broken by feature name (fixed)."""
    g = gains[gains.feature.isin(ext_features)].sort_values(["origin", "horizon", "gain", "feature"], ascending=[True, True, False, True])
    top = g.groupby(["origin", "horizon"]).head(k)
    cells = top.groupby(["origin", "horizon"]).feature.apply(frozenset)
    share = (top.groupby("feature").size() / len(cells)).reindex(ext_features).fillna(0.0)
    jac = {}
    for h, part in cells.groupby(level="horizon"):
        sets = list(part)
        pairs = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
        jac[int(h)] = float(np.mean(pairs)) if pairs else math.nan
    tot = gains.groupby(["origin", "horizon"]).gain.sum()
    ext = gains[gains.feature.isin(ext_features)].groupby(["origin", "horizon"]).gain.sum()
    return (pd.DataFrame({"feature": share.index, "top_share": share.to_numpy()}),
            {"jaccard_by_horizon": jac, "jaccard_mean": float(np.nanmean(list(jac.values()))),
             "external_gain_share_mean": float((ext / tot).mean())})


# ------------------------------------------------------------------------------------------------- kind
def run_t1_monthly(resolved, spec, cal, panel, nodes, origins, out):
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    t0 = time.perf_counter()
    reserved = pd.Timestamp(spec.reserved_start)
    if (nodes["ds"] >= reserved).any():
        raise SystemExit("refused: T1 is development only; this run opened the reserved block")
    with _NoNetwork():
        return _run(resolved, spec, cal, panel, nodes, origins, out, P, gap, H, t0, reserved)


def _run(resolved, spec, cal, panel, nodes, origins, out, P, gap, H, t0, reserved):
    from . import harness
    tvint, inputs = rq1._target_vintages(P, panel, nodes)
    tvint = tvint[tvint.period < reserved]
    ind, inp = rq1._load_ext(P, "indicators")
    inputs.update(inp)
    ind = ind[(ind.period < reserved) & ind.indicator_id.isin(P["indicators"]["ids"])]
    # the recorded rq1 run: verified, then read
    rec_dir = D.data_dir() / "runs" / P["reuse_run"]
    probs = harness.verify(rec_dir)
    if probs:
        raise SystemExit(f"refused: recorded run {rec_dir.name} does not verify: {probs}")
    for n in ("forecasts.parquet", "results.json", "manifest.json"):
        inputs[str(rec_dir / n)] = D.sha256(rec_dir / n)
    rec = pd.read_parquet(rec_dir / "forecasts.parquet")
    rec["origin"] = pd.to_datetime(rec["origin"])
    if sorted(rec.origin.unique()) != sorted(pd.Timestamp(o) for o in origins):
        raise SystemExit("refused: the recorded run's origins differ from this config's")
    # 1. statistical baselines and dynamic regression, one task per origin
    fin = RD.latest(ind)
    tasks = []
    for O in origins:
        w = rq1.target_view(tvint, rq1.cutoff(O, gap))
        tasks.append((O, gap, H, w[w.index <= O], RD.as_of(ind, rq1.cutoff(O, gap)), fin, cal.min_seasonal))
    workers = int(P.get("workers", 4))
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(origin_task, tasks))
    t_stat = time.perf_counter() - t0
    stat_fc = pd.concat([r[0] for r in res], ignore_index=True)
    audit = [a for r in res for a in r[1]]
    # 2. selection stability: refit lgbm realtime + placebos with gain logging; must equal the recorded forecasts
    only = ["realtime"] + [f"placebo{k}" for k in range(int(P.get("placebo_draws", 10)))]
    gtasks = rebuild_rq1_tasks(resolved, P, tvint, ind, origins, gap, H, only)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        gres = list(ex.map(gain_task, gtasks))
    t_gain = time.perf_counter() - t0 - t_stat
    refit = pd.concat([r[1] for r in gres], ignore_index=True)
    key = ["series", "origin", "horizon", "method"]
    chk = rec[rec.method.isin(refit.method.unique())][key + ["yhat"]].merge(refit, on=key, how="left", suffixes=("_rec", "_refit"))
    identical = bool(len(chk) and chk.yhat_refit.notna().all() and (chk.yhat_rec.to_numpy() == chk.yhat_refit.to_numpy()).all())
    replication = {"points_compared": int(len(chk)), "identical": identical,
                   "max_abs_diff": _f(float(np.nanmax(np.abs(chk.yhat_rec - chk.yhat_refit)))) if len(chk) else None,
                   "methods": sorted(refit.method.unique())}
    if not identical:
        raise SystemExit(f"refused: the gain-logging refit does not reproduce the recorded forecasts: {replication}")
    gains = pd.DataFrame([g for r in gres for g in r[3]])
    chosen = pd.DataFrame([c for r in gres for c in r[2]])
    rec_chosen = pd.DataFrame(__import__("json").loads((rec_dir / "results.json").read_text())["chosen"])
    mchk = chosen.merge(rec_chosen[["variant", "origin", "horizon", "params"]], on=["variant", "origin", "horizon"], suffixes=("", "_rec"))
    replication["chosen_params_identical"] = bool(len(mchk) == len(chosen) and (mchk.params == mchk.params_rec).all())
    # 3. assemble the like-for-like population: recorded rows (snaive, lgbm:*, arx:*) + the new methods
    sm = rec[["series", "origin", "horizon", "ds", "y", "s_m", "regime"]].drop_duplicates(["series", "origin", "horizon"])
    new = stat_fc.merge(sm, on=["series", "origin", "horizon"], how="inner")
    new["ds"] = pd.to_datetime(new["ds"])
    old = rec.assign(ds=pd.to_datetime(rec.ds))[["series", "origin", "horizon", "ds", "method", "y", "yhat", "s_m", "regime"]]
    fc = pd.concat([old, new[old.columns]], ignore_index=True)
    fc = fc[np.isfinite(fc.yhat)]
    cnt = fc.groupby(["series", "origin", "horizon"]).method.nunique()
    full = cnt[cnt == fc.method.nunique()].index
    fc = fc.set_index(["series", "origin", "horizon"]).loc[lambda x: x.index.isin(full)].reset_index()
    fc["ae_s"] = (fc.y - fc.yhat).abs() / fc.s_m
    fc["e_s"] = (fc.yhat - fc.y) / fc.s_m
    metrics = rq1._metrics(fc)
    # 4. tests
    spacing, nb, seed = int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"])
    fr = fc.assign(regime_f="all")
    mk = lambda pairs: [{"filter": {"horizon": h, "regime_f": "all"}, "a": a, "b": b, "loss": "ae_s", "h": h} for h in H for a, b in pairs]
    c1 = run_family(mk([("dr:realtime", "dr:history")]), fr, spacing, nb, seed + 7000).assign(family="secondary pre-specified (Holm over 4 horizons)")
    c1["verdict_holm"] = [verdict(r.ci_lo, r.ci_hi, bool(r.dm_p_holm <= 0.05), r.a, r.b) for r in c1.itertuples()]
    expl = [("dr:oracle", "dr:history"), ("dr:oracle", "dr:realtime"), ("arima", "dr:history"), ("naive", "snaive"),
            ("ets", "snaive"), ("arima", "snaive"), ("dr:realtime", "lgbm:realtime"), ("dr:history", "lgbm:history")]
    c2 = run_family(mk(expl), fr, spacing, nb, seed + 7500).assign(family="exploratory (BH over this family)", verdict_holm="")
    comps = pd.concat([c1, c2], ignore_index=True).rename(columns={"regime_f": "regime"})
    # 5. selection stability tables
    ext_feats = sorted(f for f in gains.feature.unique() if "|" in f)
    st_rows, st_sum = [], []
    for v, g in gains.groupby("variant"):
        tab, summ = stability(g, ext_feats)
        st_rows.append(tab.assign(variant=v))
        st_sum.append({"variant": v, **{k: v2 for k, v2 in summ.items() if k != "jaccard_by_horizon"},
                       **{f"jaccard_h{h}": j for h, j in summ["jaccard_by_horizon"].items()}})
    st_tab = pd.concat(st_rows, ignore_index=True)
    st_sum = pd.DataFrame(st_sum)
    pfreq = chosen.groupby(["variant", "params"]).size().rename("n").reset_index()
    pfreq["share"] = pfreq.n / pfreq.groupby("variant").n.transform("sum")
    st_tab.to_csv(out / "selection_topk.csv", index=False, float_format="%.10g", lineterminator="\n")
    st_sum.to_csv(out / "selection_summary.csv", index=False, float_format="%.10g", lineterminator="\n")
    pfreq.to_csv(out / "selection_params.csv", index=False, float_format="%.10g", lineterminator="\n")
    gains.to_csv(out / "gains.csv", index=False, float_format="%.10g", lineterminator="\n")
    # 6. write
    ev = pd.DataFrame(audit)
    fb = {"fallback_inadmissible_by_variant": {m: int(ev.event.astype(str).eq(f"fallback_fit {m}: Inadmissible").sum()) for m in DR} if len(ev) else {},
          "fallback_fit_by_variant": {m: int(ev.event.astype(str).str.startswith(f"fallback_fit {m}:").sum()) for m in DR} if len(ev) else {},
          "fallback_order_search_series_origins": int(ev.event.astype(str).str.startswith("fallback_order_search").sum()) if len(ev) else 0,
          "fallback_order_search_events": sorted({e for e in ev.event if str(e).startswith("fallback_order_search")}) if len(ev) else [],
          "fallback_no_regressor_sample_cells": int((ev.event == "fallback_no_regressor_sample").sum()) if len(ev) else 0,
          "fallback_fit_cells": int(ev.event.astype(str).str.startswith("fallback_fit").sum()) if len(ev) else 0,
          "ets_failed": int(ev.event.astype(str).str.startswith("ets failed").sum()) if len(ev) else 0,
          "skipped": int(ev.event.astype(str).str.startswith("skipped").sum()) if len(ev) else 0}
    fits = ev[ev.event == "fit"] if len(ev) else ev
    orders = fits.drop_duplicates(["series", "origin"])["order"].map(lambda o: f"({o['order']}){o['seasonal_order']}_{o['season_length']}"
                                                                     f"{'+c' if o['include_mean'] else ''}{'+drift' if o['include_drift'] else ''}") if len(fits) else pd.Series(dtype=str)
    fx = fc.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), ds=lambda x: x.ds.dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "series", "origin", "horizon", "ds", "method", "y", "yhat", "s_m", "regime"]].sort_values(["method", "series", "origin", "horizon"], kind="mergesort")
    results = {"kind": resolved["kind"], "reused_run": P["reuse_run"], "reused_methods": sorted(old.method.unique()),
               "new_methods": list(STAT + DR), "statsforecast_models": "Naive, AutoETS, AutoARIMA, ARIMA(order reused, X = regressors)",
               "fallbacks": fb, "orders_top": orders.value_counts().head(15).to_dict(),
               "rows_dropped_for_lags_max": int(fits.rows_dropped_for_lags.max()) if len(fits) else None,
               "regressor_lags_realtime_by_horizon": {int(h): sorted({json_lags(r) for r in g.lags_realtime}) for h, g in fits.groupby("horizon")} if len(fits) else {},
               "replication_of_recorded_lgbm": replication,
               "selection_summary": [{k: _f(v) for k, v in r.items()} for r in st_sum.to_dict("records")],
               "headline": [{k: _f(v) for k, v in r.items()} for r in metrics[(metrics.horizon == "all") & (metrics.regime == "all")].to_dict("records")],
               "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")]}
    _write(out, resolved, fx, metrics, comps, results, [a for a in audit if a.get("event") != "fit"])
    pop = {"points_per_method": int(len(fc) // fc.method.nunique()), "methods": int(fc.method.nunique()), "series": int(fc.series.nunique())}
    extra_out = ["selection_topk.csv", "selection_summary.csv", "selection_params.csv", "gains.csv"]
    return OUT + extra_out, pop, {"timing_seconds": {"stat_and_dr": round(t_stat, 1), "gain_refit": round(t_gain, 1),
                                                     "total_kind": round(time.perf_counter() - t0, 1)}, "workers": workers, "_inputs": inputs}


def json_lags(d: dict) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items()))


KINDS = {"rq1_t1_monthly": run_t1_monthly}
