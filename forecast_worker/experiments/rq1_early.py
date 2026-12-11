"""P10: early signals tied to the target (PROTOCOL.md section 15). Kind `rq1_early`.

    python -m forecast_worker.experiments.rq1_early run forecast_worker/experiments/configs/rq1_early.json [--out DIR]

Timing (section 15.2). Target month T, k = 0..3. Issue date I(T, k) = day `issue_day` (US 8, DE 15) of month T + 1 - k,
00:00 UTC. A signal value is usable only if available_at <= I. For every row (each training row t has its own issue
date I(t, k)) the signal is read with rq1_data.as_of(signal, I(t, k)). The target history of a forecast is the target
vintage known at the forecast's issue date, V = as_of(target, I(T, k)); all training rows of that forecast are built
from V. L(I) is the latest target month whose first release is on or before I (first release from the target vintages;
US months whose first stored row is ALFRED's first vintage get an assumed release, month end + 16 days).

Models (section 15.3), per pair, k and target month T:
  M0     OLS  log y(t) = a + b1 log y(L(t)) + b2 log y(t-12) + b3 log y(L(t)-12), training t = 2006-01 .. L(I(T, k))
  M1     M0 + per signal series: f1 = log s* - log(mean of the signal in month L(t)), f2 = log s* - log(signal twelve
         months before the period of s*). s* = month t's value (monthly mean for weekly data) when all of month t is
         available at I(t, k), else the latest value available. Training rows whose signal features are undefined at
         their own issue date are not used by M1 (and the controls).
  snaive y(T-12) from V;  ets  AutoETS(season 12) on V, 2005-01 .. L, h = T - L months
  placebo1..10, shift7..29   M1 with the control signal;  ceiling  M1 with the signal's final values for month t.
Metric: |y_final(T) - yhat| / s_m, s_m = mean |y_t - y_(t-12)| over V, 2005-01 .. L; APE in percent.
Pair C only (units_to_latest_vintage): BBKRT production is re-based between vintages, so every forecast and s_m are
multiplied by r = mean(final) / mean(V) over the 12 months to L before scoring (a deviation, see RESULTS_RQ1_EARLY.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import rq1_data as RD
from . import rq1_early_data as E
from . import significance as SG
from .rq1 import placebo_vintages

MS = pd.offsets.MonthBegin(1)


def _m(ts, k: int) -> pd.Timestamp:
    return pd.Timestamp(ts) + pd.DateOffset(months=int(k))


def months_between(a, b) -> int:
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    return (b.year - a.year) * 12 + b.month - a.month


def issue_date(T, k: int, day: int) -> pd.Timestamp:
    m = _m(pd.Timestamp(T), 1 - k)
    return pd.Timestamp(year=m.year, month=m.month, day=day, tz="UTC")


# ------------------------------------------------------------------------------------------------ target
def release_calendar(tvint: pd.DataFrame, assume_backhistory: bool) -> pd.Series:
    """First availability of every target period. With assume_backhistory, periods whose first stored row is the
    series' first vintage (ALFRED back-history) get the assumed release month end + 16 days."""
    fr = RD.first_release(tvint).set_index("period")["available_at"].sort_index()
    if assume_backhistory:
        first = fr.min()
        bh = fr.index[fr == first]
        fr.loc[bh] = [(p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=16)).tz_localize("UTC") for p in bh]
    return fr


def latest_month(cal: pd.Series, I) -> pd.Timestamp | None:
    ok = cal.index[(cal <= pd.Timestamp(I)).to_numpy()]
    return ok.max() if len(ok) else None


def target_view(tvint: pd.DataFrame, I) -> pd.Series:
    v = RD.as_of(tvint, I)
    return v.set_index("period")["value"].sort_index()


# ------------------------------------------------------------------------------------------------ signal
def _single(view: pd.DataFrame, ind: str) -> pd.DataFrame:
    return view[view.indicator_id == ind].set_index("period")[["value", "available_at"]].sort_index()


def _month_weeks(periods: pd.DatetimeIndex) -> dict:
    out: dict = {}
    for p in periods:
        out.setdefault(pd.Timestamp(p.year, p.month, 1), []).append(p)
    return out


def signal_features(s: pd.DataFrame, t, L, weekly: bool, weeks: dict | None) -> dict:
    """s: one signal's rows usable at the issue date (index period; value, available_at). Returns f1, f2 and the
    period / availability of s*. Undefined parts give NaN."""
    t, L = pd.Timestamp(t), pd.Timestamp(L)
    nan = {"f1": math.nan, "f2": math.nan, "s_period": None, "s_available": None}
    if s.empty:
        return nan
    lg = lambda v: math.log(v) if v > 0 else math.nan

    def month_mean(m):
        if not weekly:
            return (float(s.at[m, "value"]), s.at[m, "available_at"]) if m in s.index else (math.nan, None)
        ws = weeks.get(pd.Timestamp(m))
        if not ws or not all(w in s.index for w in ws):
            return math.nan, None
        return float(s.loc[ws, "value"].mean()), s.loc[ws, "available_at"].max()

    vt, at = month_mean(t)
    if math.isfinite(vt):                                   # all of month t is available
        sstar, sp, base = vt, t, month_mean(_m(t, -12))[0]
    else:
        cand = s[s.index < (_m(t, 1) if not weekly else _m(t, 1))]
        if cand.empty:
            return nan
        sp = cand.index.max()
        sstar, at = float(cand.at[sp, "value"]), cand.at[sp, "available_at"]
        if weekly:
            back = s[s.index <= pd.Timestamp(sp) - pd.DateOffset(months=12)]
            base = float(back["value"].iloc[-1]) if len(back) and (pd.Timestamp(sp) - pd.DateOffset(months=12) - back.index.max()).days < 7 else math.nan
        else:
            base = float(s.at[_m(sp, -12), "value"]) if _m(sp, -12) in s.index else math.nan
    mL = month_mean(L)[0]
    return {"f1": lg(sstar) - lg(mL) if math.isfinite(mL) else math.nan,
            "f2": lg(sstar) - lg(base) if math.isfinite(base) else math.nan,
            "s_period": str(pd.Timestamp(sp).date()), "s_available": str(at) if at is not None else None}


def shifted_vintages(vint: pd.DataFrame, months: int, weekly: bool) -> pd.DataFrame:
    """The real signal moved back `months`: the value at period p is the final value of period p - months (weekly: of
    the latest week on or before that date, if within 7 days), published on p's real first-release date."""
    fin, fr = RD.latest(vint), RD.first_release(vint)
    parts = []
    for ind in sorted(vint.indicator_id.unique()):
        f = fin[fin.indicator_id == ind].set_index("period")["value"].sort_index()
        a = fr[fr.indicator_id == ind].set_index("period")["available_at"]
        src = f.index - pd.DateOffset(months=months)
        if weekly:
            pos = f.index.searchsorted(src, side="right") - 1
            ok = (pos >= 0)
            vals = np.full(len(f), np.nan)
            vals[ok] = f.to_numpy()[pos[ok]]
            gapd = np.full(len(f), 999)
            gapd[ok] = (src[ok] - f.index[pos[ok]]).days
            vals[gapd >= 7] = np.nan
        else:
            vals = f.reindex(src).to_numpy()
        df = pd.DataFrame({"indicator_id": ind, "period": f.index, "value": vals, "available_at": a.reindex(f.index).to_numpy()})
        parts.append(df[np.isfinite(df.value)])
    return pd.concat(parts, ignore_index=True)


def control_vintages(sig: pd.DataFrame, variant: str, weekly: bool) -> pd.DataFrame | None:
    """None = the real signal; 'ceiling' handled by the caller."""
    if variant.startswith("placebo"):
        return placebo_vintages(sig, int(variant[len("placebo"):]), "placebo")
    if variant.startswith("shift"):
        return shifted_vintages(sig, int(variant[len("shift"):]), weekly)
    return sig


def feature_table(sig: pd.DataFrame, months: list, k: int, day: int, cal: pd.Series, weekly: bool,
                  final: bool = False) -> pd.DataFrame:
    """Signal features per month t at issue date I(t, k) (final=True: the signal's final values, no timing)."""
    ids = sorted(sig.indicator_id.unique())
    weeks = _month_weeks(pd.DatetimeIndex(sorted(sig.period.unique()))) if weekly else None
    fin = RD.latest(sig) if final else None
    rows = []
    for t in months:
        I = issue_date(t, k, day)
        L = latest_month(cal, I)
        view = fin if final else RD.as_of(sig, I)
        r = {"t": pd.Timestamp(t), "issue": I, "L": L}
        for j, ind in enumerate(ids):
            f = signal_features(_single(view, ind), t, L, weekly, weeks) if L is not None else {"f1": math.nan, "f2": math.nan, "s_period": None, "s_available": None}
            r[f"f1_{j}"], r[f"f2_{j}"] = f["f1"], f["f2"]
            if j == 0:
                r["s_period"], r["s_available"] = f["s_period"], f["s_available"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("t")


# ------------------------------------------------------------------------------------------------ models
def _ols(X, y, x):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(x @ beta)


def hist_design(y: pd.Series, ts: list, Ls: list) -> np.ndarray:
    lv = lambda p: math.log(y[p]) if (p in y.index and y[p] > 0) else math.nan
    return np.array([[1.0, lv(L), lv(_m(t, -12)), lv(_m(L, -12))] for t, L in zip(ts, Ls)])


def ets_forecast(hist: np.ndarray, h: int) -> float:
    from statsforecast.models import AutoETS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(AutoETS(season_length=12).fit(hist).predict(h)["mean"][h - 1])


def forecasts_for_pair(pair: str, spec: dict, P: dict, tvint: pd.DataFrame, sig: pd.DataFrame, months: list,
                       ets_cache: dict) -> list[dict]:
    """Every model for every target month in `months` and every k."""
    day, weekly = int(spec["issue_day"]), bool(spec["weekly"])
    cal = release_calendar(tvint, spec["target_source"] == "us_retail_alfred")
    final_y = RD.latest(tvint).set_index("period")["value"]
    t0, h0 = pd.Timestamp(P["train_start"]), pd.Timestamp(P["history_start"])
    all_t = list(pd.date_range(t0, max(months), freq="MS"))
    variants = ["M1"] + [f"placebo{s}" for s in P["placebo_seeds"]] + [f"shift{s}" for s in P["shifts_months"]]
    out = []
    for k in P["k"]:
        ftab = {v: feature_table(control_vintages(sig, "real" if v == "M1" else v, weekly), all_t, k, day, cal, weekly) for v in variants}
        ftab["ceiling"] = feature_table(sig, all_t, k, day, cal, weekly, final=True)
        fcols = [c for c in ftab["M1"].columns if c.startswith("f")]
        Lt = ftab["M1"]["L"]
        for T in months:
            T = pd.Timestamp(T)
            I = issue_date(T, k, day)
            V = target_view(tvint, I)
            L = latest_month(cal, I)
            base = {"pair": pair, "target": spec["target"], "target_month": str(T.date()), "k": k, "issue_date": str(I.date()),
                    "L": str(L.date()) if L is not None else None, "actual": float(final_y.get(T, math.nan))}
            if L is None:
                continue
            hist = V[(V.index >= h0) & (V.index <= L)]
            idx = pd.date_range(h0, L, freq="MS")
            hv = hist.reindex(idx).to_numpy(float)
            s_m = float(np.mean(np.abs(hv[12:] - hv[:-12]))) if len(hv) > 12 and np.isfinite(hv).all() else math.nan
            # units: an index re-based between vintages (BBKRT production: 2005, 2010, 2015, 2021 = 100) is put on the
            # latest vintage's base by r = mean(final) / mean(V) over the 12 months to L; same r for every model.
            r = 1.0
            if spec.get("units_to_latest_vintage"):
                w = pd.date_range(_m(L, -11), L, freq="MS")
                r = float(final_y.reindex(w).mean() / V.reindex(w).mean())
            base["s_m"], base["units_ratio"] = s_m * r, r
            tr = [t for t in all_t if t <= L and Lt.get(t) is not None and not pd.isna(Lt.get(t))]
            Xh = hist_design(V, tr, [Lt[t] for t in tr])
            yt = np.array([math.log(V[t]) if t in V.index and V[t] > 0 else math.nan for t in tr])
            xh = hist_design(V, [T], [L])[0]
            ok0 = np.isfinite(Xh).all(axis=1) & np.isfinite(yt)
            res = {}
            if np.isfinite(xh).all() and ok0.sum() > Xh.shape[1]:
                res["M0"] = (math.exp(_ols(Xh[ok0], yt[ok0], xh)), int(ok0.sum()), None, None)
            for v, tab in ftab.items():
                F = tab.loc[tr, fcols].to_numpy(float)
                fT = tab.loc[T, fcols].to_numpy(float) if T in tab.index else np.full(len(fcols), np.nan)
                X, x = np.hstack([Xh, F]), np.concatenate([xh, fT])
                ok = ok0 & np.isfinite(F).all(axis=1)
                if np.isfinite(x).all() and ok.sum() > X.shape[1]:
                    res[v] = (math.exp(_ols(X[ok], yt[ok], x)), int(ok.sum()), tab.at[T, "s_period"], tab.at[T, "s_available"])
            res["snaive"] = (float(V.get(_m(T, -12), math.nan)), None, None, None)
            key = (spec["target"], str(I.date()), str(T.date()))
            if key not in ets_cache:
                try:
                    ets_cache[key] = ets_forecast(hv, months_between(L, T)) if np.isfinite(hv).all() else math.nan
                except Exception:
                    ets_cache[key] = math.nan
            res["ets"] = (ets_cache[key], None, None, None)
            for model, (f, n, sp, sa) in res.items():
                out.append({**base, "model": model, "forecast": f * r, "n_train": n, "signal_period": sp, "signal_available_at": sa})
    return out


# ------------------------------------------------------------------------------------------------ scoring
def score(rows: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, dict]:
    df = rows.copy()
    df["scaled_error"] = (df.actual - df.forecast).abs() / df.s_m
    df["ape"] = 100 * (df.actual - df.forecast).abs() / df.actual.abs()
    df = df[np.isfinite(df.scaled_error)]
    cnt = df.groupby(["pair", "k", "target_month"]).model.nunique()
    full = cnt[cnt == len(models)].index
    dropped = {f"{p}|{k}": int(n) for (p, k), n in (cnt[cnt != len(models)].groupby(level=[0, 1]).size()).items()}
    df = df.set_index(["pair", "k", "target_month"]).loc[lambda x: x.index.isin(full)].reset_index()
    return df, dropped


def metrics(df: pd.DataFrame, shock) -> pd.DataFrame:
    a, b = (str(pd.Timestamp(x).date()) for x in shock)
    parts = [("all", df), ("without_shock", df[(df.target_month < a) | (df.target_month > b)]), ("shock", df[(df.target_month >= a) & (df.target_month <= b)])]
    rows = []
    for reg, g in parts:
        for (p, k, m), x in g.groupby(["pair", "k", "model"]):
            rows.append({"regime": reg, "pair": p, "k": int(k), "model": m, "n": len(x), "mean_scaled_error": float(x.scaled_error.mean()),
                         "mape": float(x.ape.mean())})
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, pair: str, k: int, a: str, b: str, boot: dict) -> dict:
    g = df[(df.pair == pair) & (df.k == k)]
    w = g.pivot(index="target_month", columns="model", values="scaled_error").sort_index()[[a, b]].dropna()
    d = (w[a] - w[b]).to_numpy(float)
    dm = SG.dm_hln(d, lags=k + 1)
    ci = SG.block_bootstrap_ci(d, int(boot["block"]), int(boot["n_boot"]), int(boot["seed"]))
    return {"pair": pair, "k": k, "a": a, "b": b, "n": len(d), "mean_a": float(w[a].mean()), "mean_b": float(w[b].mean()),
            "mean_diff": float(d.mean()), "dm_stat": dm["stat"], "dm_p": dm["p"], "dm_variance": dm["variance"], "lags": k + 1,
            "ci_lo": ci["lo"], "ci_hi": ci["hi"], "block": ci["block"]}


def decide(conf: pd.DataFrame, met: pd.DataFrame, P: dict) -> pd.DataFrame:
    alpha = float(P["alpha"])
    rej, adj = SG.holm(conf.dm_p.to_numpy(float), alpha)
    conf = conf.assign(dm_p_holm=adj, holm_reject=rej)
    m = met[met.regime == "all"].set_index(["pair", "k", "model"]).mean_scaled_error
    ctrls = [f"placebo{s}" for s in P["placebo_seeds"]] + [f"shift{s}" for s in P["shifts_months"]]
    out = []
    for r in conf.itertuples():
        m1 = m[(r.pair, r.k, "M1")]
        c1 = bool(r.holm_reject and r.mean_diff < 0 and r.ci_hi < 0)
        cvals = [m[(r.pair, r.k, c)] for c in ctrls]
        c2 = bool(m1 < min(cvals))
        c3 = bool(m1 < min(m[(r.pair, r.k, x)] for x in ("M0", "snaive", "ets")))
        failed = [n for n, c in (("1", c1), ("2", c2), ("3", c3)) if not c]
        out.append({**r._asdict(), "cond1": c1, "cond2": c2, "cond3": c3, "verdict": "PASS" if not failed else "NOT PASS",
                    "failed": ",".join(failed)})
    return pd.DataFrame(out).drop(columns=["Index"])


# ------------------------------------------------------------------------------------------------ run
def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str)


def load_inputs(P: dict) -> tuple[dict, dict, dict]:
    from . import rq1_sources as S
    tv, sg, inputs = {}, {}, {}
    for src in sorted({s["target_source"] for s in P["pairs"].values()}):
        v, inp = S.load({"name": src})
        tv[src] = v
        inputs.update(inp)
    obtained = {}
    for pair, s in P["pairs"].items():
        try:
            v, inp = E.load_signal(s["signal"])
        except SystemExit as e:
            obtained[pair] = f"not obtained: {e}"
            continue
        sg[pair] = v
        inputs.update(inp)
        obtained[pair] = "obtained"
    return tv, sg, {"inputs": inputs, "obtained": obtained}


def run(cfg: dict, out: Path | None = None) -> Path:
    from .iowa_ops import write_manifest
    t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    P = cfg["params"]
    resolved = {"name": cfg["name"], "kind": cfg["kind"], "protocol": cfg["protocol"], "seed": cfg["seed"], "params": P}
    out = Path(out) if out else (E.D.data_dir() / "runs" / f"{cfg['name']}-{hashlib.sha256(_canon(resolved).encode()).hexdigest()[:12]}")
    out.mkdir(parents=True, exist_ok=True)
    tv, sg, info = load_inputs(P)
    models = ["M0", "M1", "snaive", "ets", "ceiling"] + [f"placebo{s}" for s in P["placebo_seeds"]] + [f"shift{s}" for s in P["shifts_months"]]
    ets_cache: dict = {}
    rows = {"dev": [], "second": []}
    for pair, spec in P["pairs"].items():
        if pair not in sg:
            continue
        tvint = tv[spec["target_source"]]
        tvint = tvint[tvint.indicator_id == spec["target"]].reset_index(drop=True)
        a, b = P["dev_months"][P["region"][pair]]
        for setname, (lo, hi) in (("dev", (a, b)), ("second", tuple(P["second_reading"]))):
            ms = list(pd.date_range(lo, hi, freq="MS"))
            rows[setname] += forecasts_for_pair(pair, spec, P, tvint, sg[pair], ms, ets_cache)
        print(f"{pair} done {time.perf_counter() - t0:.0f}s", flush=True)
    res = {}
    for setname in ("dev", "second"):
        df, dropped = score(pd.DataFrame(rows[setname]), models)
        df = df.sort_values(["pair", "k", "target_month", "model"], kind="mergesort").reset_index(drop=True)
        met = metrics(df, P["shock_window"])
        res[setname] = (df, met, dropped)
    df, met, dropped = res["dev"]
    pairs_run = sorted(df.pair.unique())
    conf = pd.DataFrame([paired(df, p, k, "M1", "M0", P["bootstrap"]) for p in pairs_run for k in P["k"]])
    dec = decide(conf, met, P)
    expl = []
    for p in pairs_run:
        for k in P["k"]:
            expl.append({**paired(df, p, k, "M1", "ets", P["bootstrap"]), "family": "exploratory: M1 vs ETS"})
            for reg, sub in (("without_shock", df[(df.target_month < "2020-03-01") | (df.target_month > "2021-06-01")]),
                             ("shock", df[(df.target_month >= "2020-03-01") & (df.target_month <= "2021-06-01")])):
                expl.append({**paired(sub, p, k, "M1", "M0", P["bootstrap"]), "family": f"exploratory: M1 vs M0 {reg}"})
    expl = pd.DataFrame(expl)
    rej, adj = SG.benjamini_hochberg(expl.dm_p.to_numpy(float), 0.05)
    expl = expl.assign(dm_p_bh=adj, bh_reject=rej)
    sdf, smet, sdrop = res["second"]
    second_cmp = pd.DataFrame([{"pair": p, "k": k, **{x: v for x, v in paired(sdf, p, k, "M1", "M0", P["bootstrap"]).items() if x in ("n", "mean_a", "mean_b", "mean_diff")}}
                               for p in sorted(sdf.pair.unique()) for k in P["k"]])
    # outputs
    cols = ["pair", "target", "target_month", "k", "model", "forecast", "actual", "scaled_error", "ape", "s_m", "units_ratio", "issue_date", "L",
            "n_train", "signal_period", "signal_available_at"]
    df[cols].to_csv(out / "forecasts_dev.csv", index=False)
    sdf[cols].to_csv(out / "forecasts_second_reading.csv", index=False)
    met.to_csv(out / "metrics_dev.csv", index=False)
    smet.to_csv(out / "metrics_second_reading.csv", index=False)
    dec.to_csv(out / "confirmatory.csv", index=False)
    expl.to_csv(out / "exploratory.csv", index=False)
    second_cmp.to_csv(out / "second_reading_m1_vs_m0.csv", index=False)
    counts = {f"{p}|{k}": int(n) for (p, k), n in df[df.model == "M0"].groupby(["pair", "k"]).size().items()}
    sample = df[df.model == "M1"].iloc[[0, len(df[df.model == "M1"]) // 2, -1]][["pair", "target_month", "k", "issue_date", "L", "signal_period", "signal_available_at"]]
    summary = {"signals": info["obtained"], "scored_months_dev": counts, "dropped_months_dev": dropped,
               "scored_months_second": {f"{p}|{k}": int(n) for (p, k), n in sdf[sdf.model == "M0"].groupby(["pair", "k"]).size().items()},
               "dropped_months_second": sdrop, "timing_sample": sample.to_dict("records"),
               "m1_train_rows_first_last": {f"{p}|{k}": [int(g.n_train.iloc[0]), int(g.n_train.iloc[-1])]
                                            for (p, k), g in df[df.model == "M1"].groupby(["pair", "k"])},
               "m0_train_rows_first_last": {f"{p}|{k}": [int(g.n_train.iloc[0]), int(g.n_train.iloc[-1])]
                                            for (p, k), g in df[df.model == "M0"].groupby(["pair", "k"])}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
    outputs = ["forecasts_dev.csv", "forecasts_second_reading.csv", "metrics_dev.csv", "metrics_second_reading.csv", "confirmatory.csv",
               "exploratory.csv", "second_reading_m1_vs_m0.csv", "summary.json"]
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    write_manifest(out, cfg["name"], resolved, [Path(p) for p in info["inputs"]], outputs + ["resolved_config.json"], started, t0,
                   {"signals": info["obtained"]})
    print(json.dumps(summary["timing_sample"], indent=1, default=str))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.rq1_early")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config", type=Path)
    r.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    out = run(cfg, a.out)
    print(f"output {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
