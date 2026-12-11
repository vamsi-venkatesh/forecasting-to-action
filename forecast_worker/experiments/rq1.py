"""RQ1 experiment kinds (package P2): does external information help once publication delay and revisions are respected?

Kinds: `rq1_indicators` (history vs + real-time indicators vs + leaky oracle, with placebo and shuffled controls) and
`rq1_text` (history vs + indicators vs + indicators + GDELT text). Protocol: docs/forecast/thesis/PROTOCOL.md §13.

Timing (the harness convention): at outer origin O the last target month is O and the forecast is issued at the
information cutoff C(O) = O + (gap + 1) months (= baseline.training_at's cutoff). Horizon h targets O + gap + h.
Every external row carries `available_at`; a feature for pseudo-origin t uses only rows with available_at <= C(t)
(`rq1_data.as_of`). The leaky oracle instead uses the final vintage of month t + gap with no delay.

Model = direct, pooled over series, one model per horizon. Target z = log y_{t+gap+h} - log y_t, where y_t is the value
as seen at C(t). Features: target log ratios to y_t at lags 1..12, the target month's seasonal analogues
(L - 12k and L - 12k - 12, k = ceil((gap+h)/12)) as log ratios to y_t (all as seen at C(t)), the target calendar month,
and the variant's external features. Training rows at outer origin O: pseudo-origins t whose label month is
<= O and whose label was published by C(O) (for US targets: the label as known at C(O), from ALFRED). Every variant
trains on the same rows (rows where every variant's features exist). Models: LightGBM with its parameter set chosen
per (origin, horizon, variant) by time-ordered inner validation inside the training rows (the last `inner_months`
label months held out; same 4 parameter sets as rq2_inner_validation), and a ridge ARX reference (fixed alpha).
"""
from __future__ import annotations

import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import rq1_data as RD
from .rq2 import OUT, _f, _write, run_family

LAGS = tuple(range(1, 13))
SA = ("sa1", "sa2")          # the horizon's seasonal analogue months L-12k and L-12k-12, as log ratios to y_t
MONTH = pd.offsets.MonthBegin(1)


def _m(ts, k: int) -> pd.Timestamp:
    return pd.Timestamp(ts) + pd.DateOffset(months=int(k))


def cutoff(t, gap: int) -> pd.Timestamp:
    return pd.Timestamp(_m(t, gap + 1), tz="UTC")


# --------------------------------------------------------------------------------------------- features
def ext_features(vint: pd.DataFrame, ts: list, gap: int, mode: str, prefix: str = "") -> pd.DataFrame:
    """External features per pseudo-origin t (one row per t; same for every series).
    mode "realtime": rows published by C(t); the latest available month p* of each indicator, its log changes over
                     1, 3 and 12 months in that vintage, and its age t - p* (months).
    mode "oracle":   final values, p* = t + gap (no publication delay, no revisions).
    A feature whose months are missing is NaN (the row is then not used)."""
    ids = sorted(vint["indicator_id"].unique())
    fin = RD.latest(vint) if mode == "oracle" else None
    out = []
    for t in ts:
        t = pd.Timestamp(t)
        view = fin if mode == "oracle" else RD.as_of(vint, cutoff(t, gap))
        row = {"t": t}
        for ind in ids:
            s = view[view["indicator_id"] == ind].set_index("period")["value"]
            if mode == "oracle":
                p = _m(t, gap)
            else:
                s = s[s.index <= _m(t, gap)]
                p = s.index.max() if len(s) else None
            name = prefix + ind
            def lv(q):
                return math.log(s[q]) if (p is not None and q in s.index and s[q] > 0) else math.nan
            if p is None or p not in s.index:
                row.update({f"{name}|d1": math.nan, f"{name}|d3": math.nan, f"{name}|d12": math.nan, f"{name}|age": math.nan})
                continue
            v0 = lv(p)
            row.update({f"{name}|d1": v0 - lv(_m(p, -1)), f"{name}|d3": v0 - lv(_m(p, -3)), f"{name}|d12": v0 - lv(_m(p, -12)),
                        f"{name}|age": float((t.year - p.year) * 12 + t.month - p.month)})
        out.append(row)
    return pd.DataFrame(out)


def text_features(vint: pd.DataFrame, ts: list, gap: int, prefix: str = "txt:") -> pd.DataFrame:
    """GDELT per theme, as published by C(t): volume = log share at p* minus the mean log share of the 12 months
    before p*; tone at p*; tone change over 1 month. vint ids are '<theme>:vol' / '<theme>:tone'; a theme part that
    was not obtained produces no column (rather than a column of NaN that would remove every row)."""
    ids = set(vint["indicator_id"].unique())
    themes = sorted({i.rsplit(":", 1)[0] for i in ids})
    out = []
    for t in ts:
        t = pd.Timestamp(t)
        view = RD.as_of(vint, cutoff(t, gap))
        view = view[view["period"] <= _m(t, gap)]
        row = {"t": t}
        for th in themes:
            if th + ":vol" in ids:
                vol = view[view.indicator_id == th + ":vol"].set_index("period")["value"]
                p = vol.index.max() if len(vol) else None
                prev = [_m(p, -k) for k in range(1, 13)] if p is not None else []
                ok = p is not None and all(q in vol.index and vol[q] > 0 for q in prev + [p])
                row[f"{prefix}{th}|vol"] = (math.log(vol[p]) - float(np.mean([math.log(vol[q]) for q in prev]))) if ok else math.nan
            if th + ":tone" in ids:
                tone = view[view.indicator_id == th + ":tone"].set_index("period")["value"]
                p = tone.index.max() if len(tone) else None
                okt = p is not None and _m(p, -1) in tone.index
                row[f"{prefix}{th}|tone"] = float(tone[p]) if okt else math.nan
                row[f"{prefix}{th}|dtone"] = float(tone[p] - tone[_m(p, -1)]) if okt else math.nan
        out.append(row)
    return pd.DataFrame(out)


def target_view(target: pd.DataFrame, c) -> pd.DataFrame:
    """Target history as known at cutoff c: wide (period x series). `target` is a vintage table
    (indicator_id = series)."""
    v = RD.as_of(target, c)
    return v.pivot(index="period", columns="indicator_id", values="value").sort_index()


def lag_features(target: pd.DataFrame, ts: list, gap: int, series: list[str]) -> pd.DataFrame:
    """Per (series, t): y_t and log(y_{t-k}/y_t), all as seen at C(t)."""
    rows = []
    for t in ts:
        t = pd.Timestamp(t)
        w = target_view(target, cutoff(t, gap))
        w = w[w.index <= t]
        for s in series:
            col = w[s] if s in w else pd.Series(dtype=float)
            yt = col.get(t, math.nan)
            r = {"series": s, "t": t, "y_t": yt}
            for k in range(1, 37):
                yk = col.get(_m(t, -k), math.nan)
                r[f"lag{k}"] = math.log(yk / yt) if (yt > 0 and yk > 0) else math.nan
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- controls
def placebo_vintages(vint: pd.DataFrame, seed: int, how: str) -> pd.DataFrame:
    """Negative controls with the SAME publication pattern as the real indicator (each month published on its real
    first-release date; no revisions). how="placebo": Gaussian random walk in logs whose step s.d. equals the s.d.
    of the real final monthly log changes. how="shuffled": the real final monthly log changes in a random order."""
    rng = np.random.default_rng(seed)
    fr, fin = RD.first_release(vint), RD.latest(vint)
    parts = []
    for ind in sorted(vint["indicator_id"].unique()):
        f = fin[fin.indicator_id == ind].sort_values("period")
        lv = np.log(f["value"].to_numpy(float))
        d = np.diff(lv)
        steps = rng.normal(0.0, float(np.std(d, ddof=1)), len(d)) if how == "placebo" else rng.permutation(d)
        val = np.exp(lv[0] + np.concatenate([[0.0], np.cumsum(steps)]))
        a = fr[fr.indicator_id == ind].set_index("period")["available_at"].reindex(f["period"])
        parts.append(pd.DataFrame({"indicator_id": ind, "period": f["period"].to_numpy(), "value": val, "available_at": a.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------- models
def _lgbm(params):
    import lightgbm as lgb
    return lgb.LGBMRegressor(**{**params, "deterministic": True, "force_row_wise": True, "num_threads": 1})


def _fit_lgbm(X, y, params):
    m = _lgbm(params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, y)
    return m


def _ridge_fit_predict(Xtr, ytr, Xte, alpha):
    from sklearn.linear_model import Ridge
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    m = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
    return m.predict((Xte - mu) / sd)


def design(frame: pd.DataFrame, feats: list[str], onehot_month: bool) -> np.ndarray:
    X = frame[feats].to_numpy(float)
    if onehot_month:
        M = np.zeros((len(frame), 11))
        mm = frame["tmonth"].to_numpy(int)
        for k in range(2, 13):
            M[:, k - 2] = mm == k
        return np.hstack([X, M])
    return np.hstack([X, frame[["tmonth"]].to_numpy(float)])


def with_seasonal(frame: pd.DataFrame, gap: int, h: int) -> pd.DataFrame:
    """sa1/sa2 for horizon h: the log ratio to y_t of the months 12k and 12k+12 before the target month."""
    k = math.ceil((gap + h) / 12)
    j1, j2 = 12 * k - gap - h, 12 * k + 12 - gap - h            # lags (months before t) of the two analogues
    return frame.assign(sa1=frame[f"lag{j1}"] if j1 > 0 else 0.0, sa2=frame[f"lag{j2}"])


def _task(args):
    """One variant: every outer origin x horizon. Returns (forecast rows, chosen-parameter rows)."""
    name, base, ext_cols, labels, origins, horizons, gap, grid, inner_months, alpha = args
    feats = [f"lag{k}" for k in LAGS] + list(SA) + ext_cols
    rows, chosen = [], []
    for O in origins:
        for h in horizons:
            tr = with_seasonal(labels[(O, h)], gap, h)
            te = with_seasonal(base[(base.t == O)].assign(tmonth=_m(O, gap + h).month), gap, h)
            if tr.empty or te.empty:
                continue
            Xtr_l, Xte_l = design(tr, feats, False), design(te, feats, False)
            Xtr_r, Xte_r = design(tr, feats, True), design(te, feats, True)
            z = tr["z"].to_numpy(float)
            # inner validation: hold out the last `inner_months` label months of the training rows
            split = _m(O, -inner_months)
            fit_in, val = (tr["L"] <= split).to_numpy(), (tr["L"] > split).to_numpy()
            scores = []
            for pn, params in grid:
                if fit_in.sum() < 50 or val.sum() == 0:
                    scores.append(math.nan)
                    continue
                m = _fit_lgbm(Xtr_l[fit_in], z[fit_in], params)
                scores.append(float(np.mean(np.abs(m.predict(Xtr_l[val]) - z[val]))))
            best = int(np.nanargmin(scores)) if np.isfinite(scores).any() else 0
            m = _fit_lgbm(Xtr_l, z, grid[best][1])
            zl = m.predict(Xte_l)
            zr = _ridge_fit_predict(Xtr_r, z, Xte_r, alpha)
            chosen.append({"variant": name, "origin": str(O.date()), "horizon": h, "params": grid[best][0], "train_rows": int(len(tr)),
                           "inner_scores": {grid[i][0]: _f(s) for i, s in enumerate(scores)}})
            for model, zz in (("lgbm", zl), ("arx", zr)):
                rows.append(pd.DataFrame({"series": te["series"].to_numpy(), "origin": O, "horizon": h, "method": f"{model}:{name}",
                                          "yhat": te["y_t"].to_numpy(float) * np.exp(zz)}))
    return name, (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), chosen


# ----------------------------------------------------------------------------------------- the kind
def _load_ext(P: dict, which: str):
    from . import rq1_sources as S
    return S.load(P[which])


def _target_vintages(P, panel, nodes):
    """US: ALFRED target vintages (inputs as published). DE: no target vintages; the latest values with the dataset's
    available_at (= the harness view)."""
    if P.get("target_vintages"):
        vint, inputs = _load_ext(P, "target_vintages")
        return vint, inputs
    v = nodes.rename(columns={"unique_id": "indicator_id", "ds": "period", "y": "value"})[["indicator_id", "period", "value", "available_at"]]
    return v.reset_index(drop=True), {}


def run_rq1(resolved, spec, cal, panel, nodes, origins, out):
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    t0 = time.perf_counter()
    reserved = pd.Timestamp(spec.reserved_start)
    series = sorted(nodes["unique_id"].unique())
    tvint, inputs = _target_vintages(P, panel, nodes)
    # The harness removes the reserved block from `nodes` unless an explicit --final run opened it (it wrote the
    # opening record before loading). Features, labels and seasonal naive always use target rows before the reserved
    # block only; a --final run additionally needs the reserved months' values to SCORE its forecasts (P6 fix: the
    # unconditional filter below removed them, so a final run could never score a reserved target).
    final_open = bool((nodes["ds"] >= reserved).any())
    if final_open and max(origins) >= reserved:
        raise SystemExit("refused: rq1 builds features from target rows before the reserved block only, so every outer "
                         f"origin must precede it ({reserved.date()}); last origin {max(origins).date()}")
    tvint_scoring = tvint
    tvint = tvint[tvint.period < reserved]
    ind, inp = _load_ext(P, "indicators")
    inputs.update(inp)
    ind = ind[(ind.period < reserved) & ind.indicator_id.isin(P["indicators"]["ids"])]
    text = None
    if resolved["kind"] == "rq1_text":
        text, inp = _load_ext(P, "text")
        inputs.update(inp)
        text = text[(text.period < reserved) & text.indicator_id.str.rsplit(":", n=1).str[0].isin(P["text"]["themes"])]
        if text.empty:
            raise SystemExit("none of the configured text themes has any cached GDELT data")
    first_t, last_O = pd.Timestamp(P["train_start"]), origins[-1]
    ts = list(pd.date_range(first_t, last_O, freq="MS"))
    lags = lag_features(tvint, ts, gap, series)
    # variant -> external feature table per t
    ext = {"history": pd.DataFrame({"t": ts})}
    ext["realtime"] = ext_features(ind, ts, gap, "realtime")
    if resolved["kind"] == "rq1_indicators":
        ext["oracle"] = ext_features(ind, ts, gap, "oracle")
        for k in range(int(P.get("placebo_draws", 10))):
            ext[f"placebo{k}"] = ext_features(placebo_vintages(ind, int(resolved["seed"]) + k, "placebo"), ts, gap, "realtime")
        for k in range(int(P.get("shuffled_draws", 5))):
            ext[f"shuffled{k}"] = ext_features(placebo_vintages(ind, int(resolved["seed"]) + 1000 + k, "shuffled"), ts, gap, "realtime")
    else:
        tx = text_features(text, ts, gap)
        ext["realtime_text"] = ext["realtime"].merge(tx, on="t")
        for k in range(int(P.get("text_shuffled_draws", 5))):
            rng = np.random.default_rng(int(resolved["seed"]) + 2000 + k)
            sh = tx.copy()
            cols = [c for c in tx.columns if c != "t"]
            ok = sh[cols].notna().all(axis=1).to_numpy()
            sh.loc[ok, cols] = sh.loc[ok, cols].to_numpy()[rng.permutation(int(ok.sum()))]   # whole months shuffled in time
            ext[f"text_shuffled{k}"] = ext["realtime"].merge(sh, on="t")
    t_feat = time.perf_counter() - t0
    # like-for-like rows: every variant's features exist
    base = lags.dropna(subset=["y_t"] + [f"lag{k}" for k in range(1, 25)])
    ok_t = set(base.t)
    for v in ext.values():
        cols = [c for c in v.columns if c != "t"]
        ok_t &= set(v.loc[v[cols].notna().all(axis=1), "t"]) if cols else set(v.t)
    base = base[base.t.isin(ok_t)].reset_index(drop=True)
    if base.empty:
        empty = {k: [c for c in v.columns if c != "t" and v[c].isna().all()] for k, v in ext.items()}
        raise SystemExit("refused: no pseudo-origin has every variant's features; features undefined at every month: "
                         + json.dumps({k: v for k, v in empty.items() if v}, sort_keys=True))
    # labels per (O, h): the label month's value as known at C(O); base y_t as seen at C(t)
    labels_of = {}
    for O in origins:
        w = target_view(tvint, cutoff(O, gap))
        long = w.stack().rename("yL").reset_index().rename(columns={"period": "L", "indicator_id": "series"})
        for h in H:
            b = base[base.t <= _m(O, -(gap + h))].assign(L=lambda x: x.t.map(lambda t: _m(t, gap + h)))
            b = b.merge(long, on=["series", "L"], how="inner")
            b = b[(b.yL > 0) & (b.y_t > 0)]
            labels_of[(O, h)] = b.assign(z=np.log(b.yL / b.y_t), tmonth=b.L.dt.month)
    grid = sorted((pn, {**_lgbm_base(), **over}) for pn, over in P["param_sets"].items())
    tasks = []
    for name, v in ext.items():
        cols = [c for c in v.columns if c != "t"]
        bv = base.merge(v, on="t", how="left")
        lab = {k: x.merge(v, on="t", how="left") for k, x in labels_of.items()}
        tasks.append((name, bv, cols, lab, origins, H, gap, grid, int(P.get("inner_months", 12)), float(P.get("ridge_alpha", 1.0))))
    workers = int(P.get("workers", 4))
    results = []
    if workers > 1:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(_task, tasks))
    else:
        results = [_task(t) for t in tasks]
    t_fit = time.perf_counter() - t0 - t_feat
    fc = pd.concat([r[1] for r in results], ignore_index=True)
    chosen = sorted([c for r in results for c in r[2]], key=lambda c: (c["variant"], c["origin"], c["horizon"]))
    # seasonal naive (as known at C(O)) and the scoring values (final vintage)
    final = RD.latest(tvint_scoring if final_open else tvint).rename(columns={"indicator_id": "series", "period": "ds", "value": "y"})[["series", "ds", "y"]]
    sn, scales = [], []
    for O in origins:
        w = target_view(tvint, cutoff(O, gap))
        w = w[w.index <= O]
        for s in series:
            col = w[s].dropna() if s in w else pd.Series(dtype=float)
            v = col.to_numpy(float)
            s_m = float(np.mean(np.abs(v[12:] - v[:-12]))) if len(v) > 12 else math.nan
            scales.append({"series": s, "origin": O, "s_m": s_m if s_m > 0 else math.nan})
            for h in H:
                k = math.ceil((gap + h) / 12)
                sn.append({"series": s, "origin": O, "horizon": h, "method": "snaive", "yhat": col.get(_m(O, gap + h - 12 * k), math.nan)})
    fc = pd.concat([fc, pd.DataFrame(sn)], ignore_index=True)
    fc["ds"] = [_m(o, gap + h) for o, h in zip(fc.origin, fc.horizon)]
    fc = fc.merge(final, on=["series", "ds"], how="left").merge(pd.DataFrame(scales), on=["series", "origin"], how="left")
    fc = fc[fc.y.notna() & np.isfinite(fc.s_m) & np.isfinite(fc.yhat)]
    key = ["series", "origin", "horizon"]
    cnt = fc.groupby(key).method.nunique()
    full = cnt[cnt == fc.method.nunique()].index
    fc = fc.set_index(key).loc[lambda x: x.index.isin(full)].reset_index()
    fc["ae_s"] = (fc.y - fc.yhat).abs() / fc.s_m
    fc["e_s"] = (fc.yhat - fc.y) / fc.s_m
    a, b = (pd.Timestamp(x) for x in P.get("shock_window", ["2020-03-01", "2021-06-01"]))
    fc["regime"] = np.where((fc.ds >= a) & (fc.ds <= b), "shock", "other")
    metrics = _metrics(fc)
    comps, placebo = _comparisons(fc, resolved, P)
    fx = fc.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), ds=lambda x: x.ds.dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "series", "origin", "horizon", "ds", "method", "y", "yhat", "s_m", "regime"]].sort_values(["method", "series", "origin", "horizon"], kind="mergesort")
    pcount = pd.DataFrame(chosen).groupby(["variant", "params"]).size().rename("n").reset_index()
    results_doc = {"kind": resolved["kind"], "variants": sorted(ext), "external_features": {k: [c for c in v.columns if c != "t"] for k, v in sorted(ext.items())},
                   "lag_features": [f"lag{k}" for k in LAGS] + list(SA), "pseudo_origins_used": [str(base.t.min().date()), str(base.t.max().date()), int(base.t.nunique())],
                   "train_rows_per_origin_h": {f"{c['origin']}|{c['horizon']}": c["train_rows"] for c in chosen if c["variant"] == "history"},
                   "chosen_param_counts": pcount.to_dict("records"), "placebo_summary": placebo,
                   "text_parts_used": sorted(text.indicator_id.unique()) if text is not None else [],
                   "text_parts_missing": sorted({f"{t}:{k}" for t in P["text"]["themes"] for k in ("vol", "tone")} - set(text.indicator_id.unique())) if text is not None else [],
                   "external_rows_used": {"indicators": int(len(ind)), "text": int(len(text)) if text is not None else 0,
                                          "target_vintage_rows": int(len(tvint))},
                   "headline": [{k: _f(v) for k, v in r.items()} for r in metrics[(metrics.horizon == "all") & (metrics.regime == "all")].to_dict("records")],
                   "comparisons": [{k: _f(v) for k, v in r.items()} for r in comps.to_dict("records")],
                   "chosen": chosen}
    _write(out, resolved, fx, metrics, comps, results_doc, [])
    pop = {"points_per_method": int(len(fc) // fc.method.nunique()), "methods": int(fc.method.nunique()), "series": len(series)}
    return OUT, pop, {"timing_seconds": {"features": round(t_feat, 1), "fits": round(t_fit, 1)}, "workers": workers, "_inputs": inputs}


def _lgbm_base():
    from ..evaluate import LGBM_PARAMS
    return dict(LGBM_PARAMS)


def _metrics(fc: pd.DataFrame) -> pd.DataFrame:
    ref = fc[fc.method == "snaive"].set_index(["series", "origin", "horizon"])["ae_s"]
    rows = []
    for regime, part in (("all", fc), ("shock", fc[fc.regime == "shock"])):
        for (me, hz), g in list(part.groupby(["method", "horizon"])) + [((me, "all"), g) for me, g in part.groupby("method")]:
            r = ref.loc[g.set_index(["series", "origin", "horizon"]).index]
            rows.append({"regime": regime, "method": me, "horizon": str(hz), "n": len(g), "series": g.series.nunique(),
                         "origins": g.origin.nunique(), "mase": g.ae_s.mean(), "scaled_bias": g.e_s.mean(),
                         "skill_mase_vs_snaive": 1 - g.ae_s.mean() / r.mean()})
    return pd.DataFrame(rows).sort_values(["regime", "method", "horizon"], kind="mergesort").reset_index(drop=True)


def _comparisons(fc, resolved, P):
    H, spacing, nb, seed = resolved["horizons"], int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"])
    kind = resolved["kind"]
    methods = set(fc.method)
    fr = pd.concat([fc.assign(regime_f="all"), fc[fc.regime == "shock"].assign(regime_f="shock")], ignore_index=True)
    if kind == "rq1_indicators":
        conf = [("lgbm:realtime", "lgbm:history")]
        expl = [("arx:realtime", "arx:history"), ("lgbm:oracle", "lgbm:realtime"), ("lgbm:oracle", "lgbm:history"),
                ("arx:oracle", "arx:realtime"), ("arx:oracle", "arx:history")]
        draws = sorted(m.split(":", 1)[1] for m in methods if m.startswith("lgbm:placebo") or m.startswith("lgbm:shuffled"))
        expl += [(f"{mo}:realtime", f"{mo}:{d}") for mo in ("lgbm", "arx") for d in draws]
        expl += [(f"{mo}:{d}", f"{mo}:history") for mo in ("lgbm", "arx") for d in draws]
        shock = [("lgbm:realtime", "lgbm:history"), ("lgbm:oracle", "lgbm:history"), ("arx:realtime", "arx:history"), ("arx:oracle", "arx:history")]
    else:
        conf = [("lgbm:realtime_text", "lgbm:realtime")]
        draws = sorted(m.split(":", 1)[1] for m in methods if m.startswith("lgbm:text_shuffled"))
        expl = [("arx:realtime_text", "arx:realtime"), ("lgbm:realtime", "lgbm:history"), ("arx:realtime", "arx:history"),
                ("lgbm:realtime_text", "lgbm:history")]
        expl += [(f"{mo}:realtime_text", f"{mo}:{d}") for mo in ("lgbm", "arx") for d in draws]
        shock = [("lgbm:realtime_text", "lgbm:realtime"), ("lgbm:realtime", "lgbm:history")]
    mk = lambda pairs, rg: [{"filter": {"horizon": h, "regime_f": rg}, "a": a, "b": b, "loss": "ae_s", "h": h}
                            for h in H for a, b in pairs if a in methods and b in methods]
    c1 = run_family(mk(conf, "all"), fr, spacing, nb, seed).assign(family="confirmatory (Holm over this family)")
    c2 = run_family(mk(expl, "all") + mk(shock, "shock"), fr, spacing, nb, seed + 500).assign(family="exploratory (BH over this family)")
    comps = pd.concat([c1, c2], ignore_index=True).rename(columns={"regime_f": "regime"})
    # confirmatory verdict: Holm-rejected (alpha 0.05 over the confirmatory family) AND the bootstrap interval excludes 0
    from .significance import verdict
    comps["verdict_holm"] = ""
    comps.loc[comps.family.str.startswith("confirmatory"), "verdict_holm"] = [
        verdict(r.ci_lo, r.ci_hi, bool(r.dm_p_holm <= 0.05), r.a, r.b) for r in c1.itertuples()]
    # placebo summary: per model and horizon, MASE of real-time vs every control draw and vs history
    summ = []
    allp = fc
    for mo in ("lgbm", "arx"):
        real = "realtime" if kind == "rq1_indicators" else "realtime_text"
        hist = "history" if kind == "rq1_indicators" else "realtime"
        pref = ("placebo", "shuffled") if kind == "rq1_indicators" else ("text_shuffled",)
        for h in list(H) + ["all"]:
            g = allp if h == "all" else allp[allp.horizon == h]
            mase = g.groupby("method").ae_s.mean()
            for pf in pref:
                ds = sorted(m for m in mase.index if m.startswith(f"{mo}:{pf}"))
                if not ds:
                    continue
                vals = mase[ds].to_numpy()
                summ.append({"model": mo, "control": pf, "horizon": str(h), "draws": len(ds), "real": real,
                             "mase_real": _f(mase[f"{mo}:{real}"]), "mase_baseline": _f(mase[f"{mo}:{hist}"]),
                             "mase_controls_min": _f(vals.min()), "mase_controls_median": _f(float(np.median(vals))), "mase_controls_max": _f(vals.max()),
                             "controls_beating_baseline": int((vals < mase[f"{mo}:{hist}"]).sum()),
                             "controls_beating_real": int((vals <= mase[f"{mo}:{real}"]).sum()),
                             "empirical_p_real_vs_controls": _f((1 + (vals <= mase[f"{mo}:{real}"]).sum()) / (len(vals) + 1))})
    return comps, summ


KINDS = {"rq1_indicators": run_rq1, "rq1_text": run_rq1}
