"""P12 (PROTOCOL.md section 17): leading indicators the published way on German manufacturing. Kind `rq1_de_leading`.

A corrected method after section 13 and T1: many candidates from each division's own branch and its customers'
markets, a LASSO that chooses indicator and lead, only values published at the forecast date (Sagaert et al. 2018).

Timing (section 13.1, gap 1): at outer origin O the forecast is issued at C(O) = O + 2 months (`rq1.cutoff`); horizon
h targets T = O + 1 + h; z = log y(T) - log y(O). A training row is a pseudo-origin t (from train_start) whose label
month t + 1 + h is <= O and published by C(O); every feature of row t uses only rows with available_at <= C(t)
(`rq1_data.as_of`), restricted to periods <= t + gap as rq1.

One LASSO per division, horizon, origin and variant; expanding window.
  L        12 monthly log changes up to t (log y(t-k+1) - log y(t-k), k = 1..12), the two seasonal analogues of
           section 13 (`rq1.with_seasonal`), 11 target-month dummies.
  L+I_tied L + the division's own survey series (DE and EA), its main industrial grouping and the industry total
           (balance levels), and sets 3 and 4 (12-month log changes), each at the 12 most recent published months
           p*, p*-1, ..., p*-11 (p* = latest month published by C(t)).
  L+I_all  L + every candidate of sets 1-4 in the same form.
  controls 2 placebo sets for the tied set (random walks with each indicator's step size, on its release dates,
           seeds 1-2; additive for balances, in logs for positive series) and the tied set moved back 24 months
           (value of p-24 published on p's release date).
All columns standardised on the training rows; lambda by 10-fold cross-validation (contiguous folds, unshuffled) with
the one-standard-error rule on a 30-value log grid from lambda_max down to 1e-3 lambda_max; cyclic coordinate descent,
tolerance 1e-3, iteration cap from the config (PROTOCOL 17.3.1 point 1). Controls: placebo seeds 1 and 2 and the
24-month shift (17.3.1 point 2).
References on the same points: seasonal naive (computed here), ETS and seasonal ARIMA (read from the T1 run after
`harness.verify` and a point-by-point check of y and the scale).
"""
from __future__ import annotations

import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import datasets as D
from . import de_leading_data as DL
from . import rq1
from . import rq1_data as RD
from .rq2 import _f, _write, run_family
from .significance import verdict

NL = 12
LCOLS = [f"d{k}" for k in range(1, 13)] + ["sa1", "sa2"] + [f"m{k}" for k in range(2, 13)]
OUTS = ["resolved_config.json", "forecasts.parquet", "metrics.csv", "comparisons.csv", "results.json", "skipped.json",
        "selection.csv.gz", "selection_summary.csv", "division_table.csv"]


def _m(ts, k: int) -> pd.Timestamp:
    return pd.Timestamp(ts) + pd.DateOffset(months=int(k))


def _months(a, b) -> int:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return (b.year - a.year) * 12 + b.month - a.month


# ------------------------------------------------------------------------------------------- indicator columns
def _one(rows: pd.DataFrame, ts: list, gap: int, form: str, nl: int = NL) -> tuple[np.ndarray, np.ndarray]:
    """rows: one indicator (period, value, available_at), sorted by period then available_at. Returns (values
    len(ts) x nl, p* as month index per t or -1). Column j = the value (level) or 12-month log change (logchange) at
    the j-th most recent published month p* - j, all from the view at C(t)."""
    per = rows["period"].to_numpy("datetime64[ns]")
    val = rows["value"].to_numpy(float)
    av = rows["available_at"].to_numpy("datetime64[ns]") if rows["available_at"].dt.tz is None else \
        rows["available_at"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]")
    mi = (pd.DatetimeIndex(per).year * 12 + pd.DatetimeIndex(per).month - 1).to_numpy()
    revised = len(np.unique(mi)) != len(mi)
    out = np.full((len(ts), nl), np.nan)
    pst = np.full(len(ts), -1)
    for i, t in enumerate(ts):
        c = np.datetime64(rq1.cutoff(t, gap).tz_localize(None))
        lim = pd.Timestamp(t).year * 12 + pd.Timestamp(t).month - 1 + gap
        ok = (av <= c) & (mi <= lim)
        if not ok.any():
            continue
        m_ok, v_ok = mi[ok], val[ok]
        if revised:          # latest published row per month (rows are sorted by period then available_at)
            last = np.r_[m_ok[1:] != m_ok[:-1], True]
            m_ok, v_ok = m_ok[last], v_ok[last]
        lookup = dict(zip(m_ok.tolist(), v_ok.tolist()))
        p = int(m_ok.max())
        pst[i] = p
        for j in range(nl):
            a = lookup.get(p - j)
            if form == "level":
                out[i, j] = a if a is not None else np.nan
            else:
                b = lookup.get(p - j - 12)
                out[i, j] = math.log(a / b) if (a is not None and b is not None and a > 0 and b > 0) else np.nan
    return out, pst


def ind_table(vint: pd.DataFrame, cat: pd.DataFrame, ts: list, gap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide table (one row per t, columns '<id>|j<j>') and p* per (t, id) as a month index."""
    vint = vint.sort_values(["indicator_id", "period", "available_at"], kind="mergesort")
    groups = dict(tuple(vint.groupby("indicator_id", sort=False)))
    cols, pcols = {}, {}
    for r in cat.itertuples():
        vals, pst = _one(groups[r.indicator_id], ts, gap, r.form)
        for j in range(NL):
            cols[f"{r.indicator_id}|j{j}"] = vals[:, j]
        pcols[r.indicator_id] = pst
    idx = pd.DatetimeIndex([pd.Timestamp(t) for t in ts], name="t")
    return pd.DataFrame(cols, index=idx), pd.DataFrame(pcols, index=idx)


def control_vintages(vint: pd.DataFrame, cat: pd.DataFrame, how: str, seed: int = 0, shift: int = 24) -> pd.DataFrame:
    """One row per (indicator, period) on the real first-release date. how="placebo": random walk from the first
    final value whose step s.d. is the s.d. of the real final monthly steps (additive for 'level' forms, in logs for
    'logchange' forms); indicators drawn in catalogue order from one generator seeded `seed`. how="shift": the final
    value of period p - `shift` months published on p's first-release date (periods without a value p - shift
    are dropped)."""
    rng = np.random.default_rng(seed)
    fr, fin = RD.first_release(vint), RD.latest(vint)
    parts = []
    for r in cat.itertuples():
        f = fin[fin.indicator_id == r.indicator_id].sort_values("period")
        a = fr[fr.indicator_id == r.indicator_id].set_index("period")["available_at"].reindex(f["period"]).to_numpy()
        if how == "placebo":
            x = f["value"].to_numpy(float)
            if r.form == "logchange":
                lv = np.log(x)
                d = np.diff(lv)
                val = np.exp(lv[0] + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, float(np.std(d, ddof=1)), len(d)))]))
            else:
                d = np.diff(x)
                val = x[0] + np.concatenate([[0.0], np.cumsum(rng.normal(0.0, float(np.std(d, ddof=1)), len(d)))])
            parts.append(pd.DataFrame({"indicator_id": r.indicator_id, "period": f["period"].to_numpy(), "value": val, "available_at": a}))
        else:
            s = f.set_index("period")["value"]
            src = [_m(p, -shift) for p in f["period"]]
            val = np.array([s.get(q, np.nan) for q in src])
            keep = np.isfinite(val)
            parts.append(pd.DataFrame({"indicator_id": r.indicator_id, "period": f["period"].to_numpy()[keep], "value": val[keep],
                                       "available_at": a[keep]}))
    return pd.concat(parts, ignore_index=True)


def tied_ids(cat: pd.DataFrame, div: str) -> list[str]:
    """The division's own survey series (DE, EA), its main industrial grouping and the industry total (industry
    survey only), and every series of sets 3 and 4."""
    mig = DL.MIG_OF.get(div)
    own = cat[(cat["set"] == 1) & (cat["group"] == div)]
    grp = cat[(cat["set"] == 2) & cat["group"].isin([g for g in ("TOT", mig) if g]) & cat["indicator_id"].str.startswith("ecfin:INDU.")]
    ext = cat[cat["set"].isin([3, 4])]
    return list(own.indicator_id) + list(grp.indicator_id) + list(ext.indicator_id)


# ---------------------------------------------------------------------------------------------- the LASSO
def lasso_1se(X: np.ndarray, y: np.ndarray, folds: int = 10, n_alphas: int = 30, eps: float = 1e-3, tol: float = 1e-3,
              max_iter: int = 1000) -> dict:
    """Standardise X on these rows; lambda by `folds`-fold contiguous CV with the one-standard-error rule."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import lasso_path
    from sklearn.model_selection import KFold
    n = len(y)
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 0
    Xs = (X[:, keep] - mu[keep]) / sd[keep]
    ym = float(y.mean())
    yc = y - ym
    beta = np.zeros(X.shape[1])
    amax = float(np.abs(Xs.T @ yc).max() / n) if Xs.shape[1] else 0.0
    res = {"mu": mu, "sd": np.where(keep, sd, 1.0), "ym": ym, "alpha": math.nan, "conv_warnings": 0, "beta": beta}
    if amax <= 0:
        return res
    alphas = np.geomspace(amax, amax * eps, n_alphas)
    mse = np.zeros((folds, n_alphas))
    nw = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        for k, (tr, va) in enumerate(KFold(folds, shuffle=False).split(Xs)):
            mt, yt = Xs[tr].mean(0), yc[tr].mean()
            _, coefs, _ = lasso_path(Xs[tr] - mt, yc[tr] - yt, alphas=alphas, tol=tol, max_iter=max_iter)
            pred = (Xs[va] - mt) @ coefs + yt
            mse[k] = ((yc[va][:, None] - pred) ** 2).mean(0)
        m, se = mse.mean(0), mse.std(0, ddof=1) / math.sqrt(folds)
        i_min = int(np.argmin(m))
        i = int(np.nonzero(m <= m[i_min] + se[i_min])[0].min())          # largest lambda within one s.e. of the minimum
        _, coefs, _ = lasso_path(Xs, yc, alphas=alphas[: i + 1], tol=tol, max_iter=max_iter)
        nw = sum(1 for x in w if issubclass(x.category, ConvergenceWarning))
    b = np.zeros(X.shape[1])
    b[keep] = coefs[:, -1]
    res.update(alpha=float(alphas[i]), beta=b, conv_warnings=nw, i_alpha=i)
    return res


def lasso_predict(fit: dict, X: np.ndarray) -> np.ndarray:
    return fit["ym"] + ((X - fit["mu"]) / fit["sd"]) @ fit["beta"]


def l_frame(frame: pd.DataFrame, gap: int, h: int) -> pd.DataFrame:
    """L columns from rq1 lag columns (lag_k = log y(t-k) - log y(t)) and the target month."""
    f = rq1.with_seasonal(frame, gap, h)
    lag = lambda k: f[f"lag{k}"] if k > 0 else 0.0
    new = {f"d{k}": lag(k - 1) - lag(k) for k in range(1, 13)}
    for k in range(2, 13):
        new[f"m{k}"] = (f["tmonth"] == k).astype(float)
    return f.assign(**new)


def _task(args):
    """One division x one variant: every origin x horizon."""
    div, name, base_s, labels_s, feat, ind_cols, origins, H, gap, P, pstar = args
    rows, sel, fits = [], [], []
    cols = LCOLS + ind_cols
    for O in origins:
        for h in H:
            tr = labels_s.get((O, h))
            te = base_s[base_s.t == O]
            if tr is None or tr.empty or te.empty:
                continue
            tr = l_frame(tr, gap, h).merge(feat, left_on="t", right_index=True, how="left")
            te = l_frame(te.assign(tmonth=_m(O, gap + h).month), gap, h).merge(feat, left_on="t", right_index=True, how="left")
            Xtr, Xte = tr[cols].to_numpy(float), te[cols].to_numpy(float)
            if not (np.isfinite(Xtr).all() and np.isfinite(Xte).all()):
                raise SystemExit(f"{div} {name} {O.date()} h{h}: a missing feature reached the fit")
            t0 = time.perf_counter()
            fit = lasso_1se(Xtr, tr["z"].to_numpy(float), int(P.get("cv_folds", 10)), int(P.get("n_alphas", 30)),
                            tol=float(P.get("tol", 1e-3)), max_iter=int(P.get("max_iter", 1000)))
            z = float(lasso_predict(fit, Xte)[0])
            nz = np.nonzero(fit["beta"])[0]
            T = _m(O, gap + h)
            fits.append({"series": div, "variant": name, "origin": str(O.date()), "horizon": h, "train_rows": int(len(tr)),
                         "columns": len(cols), "nonzero": int(len(nz)), "nonzero_indicator": int(sum(1 for i in nz if i >= len(LCOLS))),
                         "alpha": fit["alpha"], "conv_warnings": fit["conv_warnings"], "seconds": round(time.perf_counter() - t0, 3)})
            for i in nz:
                c = cols[i]
                rec = {"series": div, "variant": name, "origin": str(O.date()), "horizon": h, "feature": c, "coef": float(fit["beta"][i])}
                if i >= len(LCOLS):
                    ind, j = c.rsplit("|j", 1)
                    p = int(pstar.loc[O, ind]) if ind in pstar.columns else -1
                    rec.update(indicator=ind, j=int(j), lead=(T.year * 12 + T.month - 1) - (p - int(j)) if p >= 0 else None)
                sel.append(rec)
            rows.append({"series": div, "origin": O, "horizon": h, "method": name, "yhat": float(te["y_t"].iloc[0] * math.exp(z))})
    return rows, sel, fits


# ----------------------------------------------------------------------------------------------- timing probe
def timing_probe(vint: pd.DataFrame, cat: pd.DataFrame, O, gap: int) -> dict:
    """Change every value published after C(O) (x1000 + 1000; periods and release dates unchanged) and rebuild the
    indicator columns for the 37 pseudo-origins t = O-36 .. O: they must be identical to the unchanged build."""
    c = rq1.cutoff(O, gap)
    late = vint["available_at"] > c
    moved = vint.copy()
    moved.loc[late, "value"] = moved.loc[late, "value"] * 1000.0 + 1000.0
    ts = list(pd.date_range(_m(O, -36), O, freq="MS"))
    a, _ = ind_table(vint, cat, ts, gap)
    b, _ = ind_table(moved, cat, ts, gap)
    same = bool(np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True))
    return {"origin": str(pd.Timestamp(O).date()), "cutoff": str(c), "late_rows_moved": int(late.sum()), "columns": int(a.shape[1]),
            "rows": int(a.shape[0]), "identical": same}


# ------------------------------------------------------------------------------------------------- the kind
def _verify_reference(run_name: str) -> tuple[pd.DataFrame, dict]:
    from .harness import verify
    d = D.data_dir() / "runs" / run_name
    probs = verify(d)
    if probs:
        raise SystemExit(f"reference run {run_name} does not verify: {probs[:3]}")
    f = pd.read_parquet(d / "forecasts.parquet")
    return f, {str(d / "forecasts.parquet"): D.sha256(d / "forecasts.parquet"), str(d / "manifest.json"): D.sha256(d / "manifest.json")}


def run_de_leading(resolved, spec, cal, panel, nodes, origins, out):
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    t0 = time.perf_counter()
    reserved = pd.Timestamp(spec.reserved_start)
    if bool((nodes["ds"] >= reserved).any()):
        raise SystemExit("rq1_de_leading is development only (no --final)")
    series = sorted(nodes["unique_id"].unique())
    if P.get("divisions"):
        series = [s for s in series if s.split("_C")[-1] in P["divisions"]]
    if P.get("origin_subset"):
        idx = np.unique(np.round(np.linspace(0, len(origins) - 1, int(P["origin_subset"]))).astype(int))
        origins = [origins[i] for i in idx]
    tvint, _ = rq1._target_vintages(P, panel, nodes)
    tvint = tvint[tvint.period < reserved]
    tvint = tvint[tvint.indicator_id.isin(series)]
    vint, cat, inputs, report = DL.load_all(P)
    vint = vint[vint.period < reserved]
    vint, cat, dropped = DL.coverage_filter(vint, cat, P["coverage_start"], origins[-1])
    report["dropped_coverage"] = dropped
    first_t = pd.Timestamp(P["train_start"])
    ts = list(pd.date_range(first_t, origins[-1], freq="MS"))
    lags = rq1.lag_features(tvint, ts, gap, series)
    divs = sorted({s.split("_C")[-1] for s in series})
    tied_union = sorted({i for d in divs for i in tied_ids(cat, d)})
    tcat = cat[cat.indicator_id.isin(tied_union)]
    real, pstar = ind_table(vint, cat, ts, gap)
    ctrl = {}
    for sd in P.get("placebo_seeds", [1, 2]):
        ctrl[f"placebo{sd}"] = ind_table(control_vintages(vint[vint.indicator_id.isin(tied_union)], tcat, "placebo", int(sd)), tcat, ts, gap)[0]
    ctrl["shift24"] = ind_table(control_vintages(vint[vint.indicator_id.isin(tied_union)], tcat, "shift", shift=int(P.get("shift_months", 24))), tcat, ts, gap)[0]
    t_feat = time.perf_counter() - t0
    # like-for-like rows: target lags and every column of every variant exist
    base = lags.dropna(subset=["y_t"] + [f"lag{k}" for k in range(1, 25)])
    ok = real.notna().all(axis=1)
    for v in ctrl.values():
        ok &= v.notna().all(axis=1)
    bad_t = [str(t.date()) for t in ok.index[~ok.to_numpy()]]
    base = base[base.t.isin(set(ok.index[ok.to_numpy()]))].reset_index(drop=True)
    labels = {}
    for O in origins:
        w = rq1.target_view(tvint, rq1.cutoff(O, gap))
        long = w.stack().rename("yL").reset_index().rename(columns={"period": "L", "indicator_id": "series"})
        for h in H:
            b = base[base.t <= _m(O, -(gap + h))].assign(L=lambda x: x.t.map(lambda t: _m(t, gap + h)))
            b = b.merge(long, on=["series", "L"], how="inner")
            b = b[(b.yL > 0) & (b.y_t > 0)]
            labels[(O, h)] = b.assign(z=np.log(b.yL / b.y_t), tmonth=b.L.dt.month)
    probe = timing_probe(vint, cat, origins[len(origins) // 2], gap) if P.get("timing_probe", True) else None
    tasks, colcount = [], {}
    for s in series:
        d = s.split("_C")[-1]
        bs = base[base.series == s]
        ls = {k: v[v.series == s] for k, v in labels.items()}
        tid = tied_ids(cat, d)
        tcols = [f"{i}|j{j}" for i in tid for j in range(NL)]
        acols = [f"{i}|j{j}" for i in cat.indicator_id for j in range(NL)]
        empty = pd.DataFrame(index=real.index)
        var = {"L": (empty, []), "L+I_tied": (real[tcols], tcols), "L+I_all": (real[acols], acols)}
        for k, v in ctrl.items():
            var[f"L+I_tied:{k}"] = (v[tcols], tcols)
        for name, (feat, cols) in var.items():
            colcount.setdefault(name, {})[s] = len(LCOLS) + len(cols)
            tasks.append((s, name, bs, ls, feat, cols, origins, H, gap, P, pstar))
    workers = int(P.get("workers", 4))
    if workers > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_task, tasks))
    else:
        results = [_task(t) for t in tasks]
    t_fit = time.perf_counter() - t0 - t_feat
    fc = pd.DataFrame([r for res in results for r in res[0]])
    sel = pd.DataFrame([r for res in results for r in res[1]])
    fits = pd.DataFrame([r for res in results for r in res[2]])
    # seasonal naive + scale as rq1 (as known at C(O)); final values for scoring
    final = RD.latest(tvint).rename(columns={"indicator_id": "series", "period": "ds", "value": "y"})[["series", "ds", "y"]]
    sn, scales = [], []
    for O in origins:
        w = rq1.target_view(tvint, rq1.cutoff(O, gap))
        w = w[w.index <= O]
        for s in series:
            col = w[s].dropna()
            v = col.to_numpy(float)
            s_m = float(np.mean(np.abs(v[12:] - v[:-12]))) if len(v) > 12 else math.nan
            scales.append({"series": s, "origin": O, "s_m": s_m if s_m > 0 else math.nan})
            for h in H:
                k = math.ceil((gap + h) / 12)
                sn.append({"series": s, "origin": O, "horizon": h, "method": "snaive", "yhat": col.get(_m(O, gap + h - 12 * k), math.nan)})
    fc = pd.concat([fc, pd.DataFrame(sn)], ignore_index=True)
    # references from the T1 run (verified; points matched on series, origin, horizon, y and scale)
    ref, rinp = _verify_reference(P["reference_run"])
    inputs.update(rinp)
    ref = ref[ref.method.isin(["ets", "arima", "snaive"])].assign(origin=lambda x: pd.to_datetime(x.origin))
    fc["ds"] = [_m(o, gap + h) for o, h in zip(fc.origin, fc.horizon)]
    fc = fc.merge(final, on=["series", "ds"], how="left").merge(pd.DataFrame(scales), on=["series", "origin"], how="left")
    key = ["series", "origin", "horizon"]
    chk = fc[fc.method == "snaive"].merge(ref[ref.method == "snaive"][key + ["y", "yhat", "s_m"]], on=key, how="left", suffixes=("", "_ref"))
    ref_check = {"points": int(len(chk)), "matched": int(chk.y_ref.notna().sum()),
                 "max_abs_diff_y": _f(float((chk.y - chk.y_ref).abs().max())), "max_abs_diff_s_m": _f(float((chk.s_m - chk.s_m_ref).abs().max())),
                 "max_abs_diff_snaive": _f(float((chk.yhat - chk.yhat_ref).abs().max()))}
    if ref_check["matched"] != ref_check["points"] or not (ref_check["max_abs_diff_y"] or 0) < 1e-9 or not (ref_check["max_abs_diff_s_m"] or 0) < 1e-9:
        raise SystemExit(f"reference points do not match (would need refitting, not implemented): {ref_check}")
    rr = ref[ref.method.isin(["ets", "arima"])][key + ["method", "yhat"]]
    rr = rr[rr.set_index(key).index.isin(fc[fc.method == "snaive"].set_index(key).index)]
    rr = rr.assign(method=rr.method.map({"ets": "ets", "arima": "sarima"}), ds=[_m(o, gap + h) for o, h in zip(rr.origin, rr.horizon)])
    rr = rr.merge(final, on=["series", "ds"], how="left").merge(pd.DataFrame(scales), on=["series", "origin"], how="left")
    fc = pd.concat([fc, rr], ignore_index=True)
    fc = fc[fc.y.notna() & np.isfinite(fc.s_m) & np.isfinite(fc.yhat)]
    cnt = fc.groupby(key).method.nunique()
    full = cnt[cnt == fc.method.nunique()].index
    fc = fc.set_index(key).loc[lambda x: x.index.isin(full)].reset_index()
    fc["ae_s"] = (fc.y - fc.yhat).abs() / fc.s_m
    fc["e_s"] = (fc.yhat - fc.y) / fc.s_m
    a, b = (pd.Timestamp(x) for x in P["shock_window"])
    e1, e2 = (pd.Timestamp(x) for x in P["energy_window"])
    fc["regime"] = np.where((fc.ds >= a) & (fc.ds <= b), "shock", "other")
    fc["energy"] = (fc.ds >= e1) & (fc.ds <= e2)
    metrics = _metrics(fc)
    comps = _comparisons(fc, resolved, P)
    gain = _gain_check(metrics, comps, H, float(P["gain_rule"]["min_gain_pct"]))
    divtab = _division_table(fc, H)
    selsum = _selection_summary(sel, fits, P.get("named_divisions", []))
    fx = fc.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), ds=lambda x: x.ds.dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "series", "origin", "horizon", "ds", "method", "y", "yhat", "s_m", "regime", "energy"]].sort_values(
        ["method", "series", "origin", "horizon"], kind="mergesort")
    fit_stats = fits.groupby("variant").agg(fits=("nonzero", "size"), columns_min=("columns", "min"), columns_max=("columns", "max"),
                                            nonzero_mean=("nonzero", "mean"), nonzero_ind_mean=("nonzero_indicator", "mean"),
                                            share_nonzero=("nonzero", lambda x: float((x / fits.loc[x.index, "columns"]).mean())),
                                            conv_warnings=("conv_warnings", "sum"), seconds_mean=("seconds", "mean"),
                                            seconds_sum=("seconds", "sum")).reset_index()
    results = {"kind": "rq1_de_leading", "protocol": P.get("protocol"), "series": series, "origins": [str(o.date()) for o in origins],
               "candidates": {"by_set": {str(k): int(v) for k, v in cat.groupby("set").size().items()}, "total": int(len(cat)),
                              "catalogue": cat.to_dict("records")},
               "data_report": report, "divisions_without_own_survey": sorted(set(divs) - set(cat[cat["set"] == 1].group)),
               "divisions_without_own_de_survey": sorted(set(divs) - set(cat[(cat["set"] == 1) & (cat.geo == "DE")].group)),
               "mig_of": DL.MIG_OF, "columns_per_variant": colcount, "pseudo_origins_dropped_missing_feature": bad_t,
               "pseudo_origins_used": [str(base.t.min().date()), str(base.t.max().date()), int(base.t.nunique())],
               "timing_probe": probe, "reference_check": ref_check, "fit_stats": [{k: _f(v) for k, v in r.items()} for r in fit_stats.to_dict("records")],
               "gain_check": gain, "timing_seconds": {"features": round(t_feat, 1), "fits": round(t_fit, 1)},
               "headline": [{k: _f(v) for k, v in r.items()} for r in metrics[(metrics.regime == "all")].to_dict("records")]}
    _write(out, resolved, fx, metrics, comps, results, [])
    sel.to_csv(out / "selection.csv.gz", index=False, float_format="%.8g", lineterminator="\n", compression={"method": "gzip", "mtime": 0})
    selsum.to_csv(out / "selection_summary.csv", index=False, float_format="%.6g", lineterminator="\n")
    divtab.to_csv(out / "division_table.csv", index=False, float_format="%.6g", lineterminator="\n")
    fits.to_csv(out / "fits.csv", index=False, float_format="%.6g", lineterminator="\n")
    pop = {"points_per_method": int(len(fc) // fc.method.nunique()), "methods": int(fc.method.nunique()), "series": len(series)}
    return OUTS + ["fits.csv"], pop, {"timing_seconds": {"features": round(t_feat, 1), "fits": round(t_fit, 1)}, "workers": workers, "_inputs": inputs}


REGIMES = {"all": lambda f: f, "shock": lambda f: f[f.regime == "shock"], "outside_shock": lambda f: f[f.regime != "shock"],
           "energy_2022_2023": lambda f: f[f.energy]}


def _metrics(fc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rg, sel in REGIMES.items():
        part = sel(fc)
        for (me, hz), g in list(part.groupby(["method", "horizon"])) + [((me, "all"), g) for me, g in part.groupby("method")]:
            rows.append({"regime": rg, "method": me, "horizon": str(hz), "n": len(g), "series": g.series.nunique(), "origins": g.origin.nunique(),
                         "mase": g.ae_s.mean(), "scaled_bias": g.e_s.mean()})
    return pd.DataFrame(rows).sort_values(["regime", "method", "horizon"], kind="mergesort").reset_index(drop=True)


def _frame(fc, rg, h):
    g = REGIMES[rg](fc)
    if h == "all":
        return g.assign(series=g.series + "|h" + g.horizon.astype(str))
    return g[g.horizon == h]


def _family(fc, pairs, regimes, H, spacing, nb, seed, label):
    rows = []
    i = 0
    for rg in regimes:
        for h in list(H) + ["all"]:
            g = _frame(fc, rg, h)
            from . import significance as SG
            lags = SG.overlap_lags(max(H) if h == "all" else h, spacing)
            for a, b in pairs:
                r = SG.compare(g, a, b, "ae_s", lags=lags, block=lags + 1, n_boot=nb, seed=seed + i)
                i += 1
                rows.append({"family": label, "regime": rg, "horizon": str(h), **r})
    c = pd.DataFrame(rows)
    from . import significance as SG
    rej, adj = SG.benjamini_hochberg(c["dm_p"].to_numpy(float), 0.05)
    hrej, hadj = SG.holm(c["dm_p"].to_numpy(float), 0.05)
    c["dm_p_bh"], c["bh_reject"], c["dm_p_holm"], c["holm_reject"] = adj, rej, hadj, hrej
    c["pct"] = 100 * c.mean_diff / c.mean_b
    c["pct_lo"] = 100 * c.ci_lo / c.mean_b
    c["pct_hi"] = 100 * c.ci_hi / c.mean_b
    return c


def _comparisons(fc, resolved, P):
    H, spacing, nb, seed = resolved["horizons"], int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"])
    # strict reading: L+I_tied vs L, DM-HLN, Holm over the 4 horizons
    rows = []
    from . import significance as SG
    for i, h in enumerate(H):
        g = _frame(fc, "all", h)
        lags = SG.overlap_lags(h, spacing)
        rows.append({"family": "strict (Holm over 4 horizons)", "regime": "all", "horizon": str(h),
                     **SG.compare(g, "L+I_tied", "L", "ae_s", lags=lags, block=lags + 1, n_boot=nb, seed=seed + i)})
    strict = pd.DataFrame(rows)
    hrej, hadj = SG.holm(strict["dm_p"].to_numpy(float), 0.05)
    strict["dm_p_holm"], strict["holm_reject"] = hadj, hrej
    strict["verdict"] = [verdict(r.ci_lo, r.ci_hi, bool(x), r.a, r.b) for r, x in zip(strict.itertuples(), hrej)]
    strict["pct"], strict["pct_lo"], strict["pct_hi"] = 100 * strict.mean_diff / strict.mean_b, 100 * strict.ci_lo / strict.mean_b, 100 * strict.ci_hi / strict.mean_b
    ctrls = sorted(m for m in fc.method.unique() if m.startswith("L+I_tied:"))
    main = [(a, b) for a in ("L+I_tied", "L+I_all") for b in ("L", "ets", "sarima", "snaive")] + [("L", "ets"), ("L", "sarima")]
    main += [("L+I_tied", c) for c in ctrls] + [(c, "L") for c in ctrls]
    ex = _family(fc, main, ["all"], H, spacing, nb, seed + 100, "reading (BH over this family)")
    rg = _family(fc, [("L+I_tied", "L"), ("L+I_all", "L")], ["shock", "outside_shock", "energy_2022_2023"], H, spacing, nb, seed + 900,
                 "regimes (BH over this family)")
    return pd.concat([strict, ex, rg], ignore_index=True)


def _gain_check(metrics, comps, H, min_gain):
    out = []
    m = metrics[metrics.regime == "all"].set_index(["method", "horizon"]).mase
    ctrls = sorted(x for x in m.index.get_level_values(0).unique() if x.startswith("L+I_tied:"))
    for h in [str(x) for x in H] + ["all"]:
        r = comps[(comps.family.str.startswith("reading")) & (comps.horizon == h) & (comps.a == "L+I_tied") & (comps.b == "L")].iloc[0]
        tied, L, ets = m[("L+I_tied", h)], m[("L", h)], m[("ets", h)]
        cmin = min(m[(c, h)] for c in ctrls)
        parts = {"gain_at_least_pct": bool(-r.pct >= min_gain), "interval_below_zero": bool(r.ci_hi < 0),
                 "below_every_control": bool(tied < cmin), "not_above_ets": bool(tied <= ets)}
        out.append({"horizon": h, "mase_L": _f(L), "mase_tied": _f(tied), "mase_ets": _f(ets), "mase_controls_min": _f(cmin),
                    "pct_vs_L": _f(r.pct), "pct_lo": _f(r.pct_lo), "pct_hi": _f(r.pct_hi), **parts, "gain_found": all(parts.values())})
    return out


def _division_table(fc, H):
    rows = []
    for s, g in fc.groupby("series"):
        for h in list(H) + ["all"]:
            x = g if h == "all" else g[g.horizon == h]
            mm = x.groupby("method").ae_s.mean()
            rows.append({"series": s, "horizon": str(h), "mase_L": mm["L"], "mase_tied": mm["L+I_tied"], "mase_all": mm["L+I_all"], "mase_ets": mm["ets"],
                         "pct_tied_vs_L": 100 * (mm["L+I_tied"] / mm["L"] - 1), "pct_all_vs_L": 100 * (mm["L+I_all"] / mm["L"] - 1)})
    return pd.DataFrame(rows)


def _selection_summary(sel, fits, named):
    """Per variant x horizon x scope (all divisions, or one named division): for each indicator, the share of fits
    with any non-zero lag of it, and its most frequent lead (months from the indicator month to the target)."""
    if sel.empty or "indicator" not in sel:
        return pd.DataFrame()
    s = sel[sel.indicator.notna() & sel.variant.isin(["L+I_tied", "L+I_all"])]
    nfit = fits.groupby(["variant", "horizon"]).size()
    nfit_d = fits.groupby(["variant", "horizon", "series"]).size()
    rows = []
    for (v, h), g in s.groupby(["variant", "horizon"]):
        scopes = [("all", g, nfit[(v, h)])] + [(f"DE_{d}", g[g.series == f"DE_{d}"], nfit_d.get((v, h, f"DE_{d}"), 0)) for d in named]
        for scope, x, n in scopes:
            if not n:
                continue
            per = x.groupby(["indicator", "series", "origin"]).size().reset_index().groupby("indicator").size()
            for ind, k in per.sort_values(ascending=False).items():
                xi = x[x.indicator == ind]
                rows.append({"variant": v, "horizon": h, "scope": scope, "indicator": ind, "fits_with_indicator": int(k), "fits": int(n),
                             "share": k / n, "top_lead": int(xi.lead.mode().iloc[0]) if xi.lead.notna().any() else None,
                             "top_j": int(xi.j.mode().iloc[0])})
    return pd.DataFrame(rows).sort_values(["variant", "horizon", "scope", "share", "indicator"], ascending=[True, True, True, False, True], kind="mergesort")


KINDS = {"rq1_de_leading": run_de_leading}
