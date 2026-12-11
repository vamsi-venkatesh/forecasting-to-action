"""Addition D11 of PROTOCOL_IOWA_OPS.md (commit 16c7b87), Part B: monthly planning forecast with leading indicators
chosen by LASSO (after Sagaert et al. 2018). Post hoc, exploratory, second attempt.

    python -m forecast_worker.experiments.iowa_leading run --set main|f7 [--workers 4]   one D11 Part B run (hashed folder)
    python -m forecast_worker.experiments.iowa_leading results <run dir>     the tables of RESULTS_IOWA_FACTORS_D11.md
    python -m forecast_worker.experiments verify <run dir>

Fixed by D11 Part B (not changed here):
  * targets: monthly revenue of the state total and of the 9 category groups of the monthly study (sums of the
    iowa_monthly bottom panel, the exact series of `iowa_monthly`);
  * indicators: the cached series of the monthly study (iowa_sources.FACTORS); D11.1: main run F2 to F6 on the full
    history (pass rule), descriptive run F2 to F7 on the rows where F7 exists; as known at the
    forecast date (rows with available_at <= the cut), as year-on-year change; weather (F6) as the deviation from the
    mean of the same calendar month in the earlier years;
  * model: one LASSO per target and horizon h in 1, 2, 3, 4, 5, 6, 9, 12 on z(L) = log y(L) - log y(L - 12); inputs,
    standardised on the training months: 11 month dummies of the target month, 12 lags of z available at the origin,
    every indicator at leads h to 12; penalty by 5-fold forward-chaining validation inside the training months with
    the one-standard-error rule; refitted at every origin;
  * L+I against L (the same LASSO without indicator columns); both against AutoETS and seasonal naive;
  * controls: ten placebo sets, every indicator a random walk with the step size and the availability dates of the
    real series (rq1_iowa.placebo, seeds 1 to 10), same pipeline;
  * evaluation: the last 36 development months 2022-11 .. 2025-10, then the 12 check months 2025-11 .. 2026-10
    ("seen in total elsewhere"), nothing changed.

Implementation readings (D11 does not fix these; they are stated in the results file):
  * origin t = the forecast date on which month t's sales are published (iowa_available_at: month end + 10 days);
    horizon h targets L = t + h; the 36 (12) months are TARGET months, so per horizon the origins are L - h;
  * indicator lead k of target L = the indicator's period L - k (k >= h, so the period is <= t); its value is the
    year-on-year change of that period in the vintage known at the cut of t; a period not yet published at the cut
    carries the latest published period's value (the value known at the origin), never a later row;
  * every variant (L, L+I, the placebo sets) of a (target, horizon) trains on the same rows: the months where every
    input of every variant of the run is defined (in the f7 run GDELT, from 2017-01, makes rows start in 2018-12 for
    h = 1);
  * standardisation inside each validation fold on that fold's training rows, and on all training rows for the fit.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import datasets as D
from . import iowa_ops as O
from . import iowa_sources as IS
from . import rq1_data as RD
from ..scale import leading as LG
from ..scale.leading import (ALPHA_EPS, FOLDS, MAX_ITER, N_ALPHAS, NLAG, NSLOT, columns, kinds, lasso_fit,  # noqa: F401
                             one_se, yoy, zseries, _std)

PROTOCOL = "PROTOCOL_IOWA_OPS.md addition D11 Part B (commit 16c7b87)"
CONFIG = Path(__file__).resolve().parent / "configs" / "iowa_leading.json"
HORIZONS = (1, 2, 3, 4, 5, 6, 9, 12)
TEST_H = (1, 2, 3, 4, 5, 6)
MAIN = pd.date_range("2022-11-01", "2025-10-01", freq="MS")
CHECK = pd.date_range("2025-11-01", "2026-10-01", freq="MS")
MONTHS = pd.date_range("2012-01-01", "2026-10-01", freq="MS")
SEEDS = tuple(range(1, 11))
# ALPHA_EPS 0.01: 0.001 was 7 times slower and chose the same penalty in 16 of 16 test fits, 2026-11-18 (D11)
PH = "post hoc, exploratory, second attempt"
# D11.1 point 1: the main run (the pass rule reads it) uses F2 to F6 on the full history; a second, descriptive run
# uses F2 to F7 on the months from which the news series (F7, from 2017-01) exist.
SETS = {"main": ("F2", "F3", "F4", "F5", "F6"), "f7": ("F2", "F3", "F4", "F5", "F6", "F7")}


# ------------------------------------------------------------------------------------------------ data
def targets() -> tuple[pd.DataFrame, dict]:
    """Wide table months x series ('total' and the 9 groups) of revenue, from the checked iowa_monthly panel."""
    spec = D.DATASETS["iowa_monthly"]
    p, inputs = spec.loader(None, {"target": "revenue"})
    g = p.groupby(["ds", "group"]).y.sum().unstack("group")
    g.insert(0, "total", g.sum(axis=1))
    g = g.reindex(MONTHS)
    if g.isna().any().any() or (g <= 0).any().any():
        raise SystemExit("a target month is missing or not positive")
    return g, inputs


def cut(t) -> pd.Timestamp:
    """The information cut of origin t: the moment month t's sales are published (month end + 10 days, UTC)."""
    return D.iowa_available_at(pd.Series([pd.Timestamp(t)])).iloc[0]


def indicator_slots(vint: pd.DataFrame, t, ids: list[str], kd: dict[str, str]) -> tuple[np.ndarray, pd.Timestamp]:
    """scale/leading.indicator_slots at this case's cut (month t's publication)."""
    return LG.indicator_slots(vint, t, ids, kd, cut(t))


def slot_tensor(vint: pd.DataFrame, ts, ids, kd) -> tuple[np.ndarray, list]:
    """(T x n_ind x 12) for the origins ts; also the latest available_at read per origin."""
    arr, seen = [], []
    for t in ts:
        a, s = indicator_slots(vint, t, ids, kd)
        arr.append(a)
        seen.append(s)
    return np.stack(arr), seen


def placebo_set(vint: pd.DataFrame, seed: int) -> pd.DataFrame:
    """rq1_iowa.placebo (random walks with the real step size and first-release dates, no revisions)."""
    from .rq1_iowa import placebo
    return placebo(vint[["indicator_id", "period", "value", "available_at"]], int(seed))


# ------------------------------------------------------------------------------------------------ design
def design(ix: np.ndarray, h: int, z: np.ndarray, slots: np.ndarray | None) -> np.ndarray:
    """scale/leading.design on MONTHS (which starts in January)."""
    return LG.design(ix, h, z, slots, 1)


# ------------------------------------------------------------------------------------------------ one task
def _task(args):
    """One (variant, series): every horizon and origin. Returns forecast rows and, for L+I, kept indicator leads."""
    variant, series, y, slots, ids, mask_by_h, origins_by_h = args
    z = zseries(y)
    rows, kept = [], []
    for h in HORIZONS:
        valid = mask_by_h[h] & np.isfinite(np.r_[z[h:], np.full(h, np.nan)])   # row t' needs z(t' + h)
        cols = columns(h, ids if slots is not None else None)
        for t in origins_by_h[h]:
            if not mask_by_h[h][t]:
                raise SystemExit(f"origin {MONTHS[t].date()} h={h}: an input is undefined")
            tr = np.flatnonzero(valid[: t - h + 1])                          # labels t' + h <= t
            Xtr = design(tr, h, z, slots)
            pred, coef, alpha, info = lasso_fit(Xtr, z[tr + h])
            zt = float(pred(design(np.array([t]), h, z, slots))[0])
            rows.append({"method": variant, "series": series, "horizon": h, "origin": str(MONTHS[t].date()),
                         "target": str(MONTHS[t + h].date()), "yhat": float(y[t + h - 12] * math.exp(zt)), "alpha": alpha,
                         "train_rows": int(len(tr)), "train_first": str(MONTHS[tr[0]].date()), "nonzero": int((coef != 0).sum()),
                         "nonzero_indicator": int((coef[23:] != 0).sum()) if slots is not None else 0})
            if variant == "L+I":
                for c in np.flatnonzero(coef[23:] != 0):
                    ind, lead = cols[23 + c].rsplit("|lead", 1)
                    kept.append({"series": series, "horizon": h, "origin": str(MONTHS[t].date()), "target": str(MONTHS[t + h].date()),
                                 "indicator": ind, "lead": int(lead), "coef_std": float(coef[23 + c])})
    return rows, kept


def _ets(args):
    series, y, origins = args
    from statsforecast.models import AutoETS
    out = []
    for t in origins:
        f = AutoETS(season_length=12).forecast(y=y[: t + 1].astype(float), h=max(HORIZONS))["mean"]
        for h in HORIZONS:
            if t + h < len(MONTHS):
                out.append({"method": "AutoETS", "series": series, "horizon": h, "origin": str(MONTHS[t].date()),
                            "target": str(MONTHS[t + h].date()), "yhat": float(f[h - 1])})
    return out, []


def _run_task(a):
    from .rq1_iowa import _NoNetwork
    with _NoNetwork():
        return _ets(a[1:]) if a[0] == "ets" else _task(a[1:])


# ------------------------------------------------------------------------------------------------ the run
def origins_for(h: int) -> list[int]:
    """Origin positions on MONTHS for horizon h: L - h for every main and check target month L."""
    return [MONTHS.get_loc(L) - h for L in list(MAIN) + list(CHECK)]


def resolved(cfg: dict, iset: str = "main") -> dict:
    return {"stage": "iowa_leading", "protocol": PROTOCOL, "amendment": "D11.1 (commit 6a06293)", "indicator_set": iset,
            "indicator_groups": list(SETS[iset]),
            "role": "pass rule" if iset == "main" else "descriptive, F7 rows only", "config": cfg, "horizons": list(HORIZONS), "test_horizons": list(TEST_H),
            "main_targets": [str(MAIN[0].date()), str(MAIN[-1].date())], "check_targets": [str(CHECK[0].date()), str(CHECK[-1].date())],
            "seeds": list(SEEDS), "lags": NLAG, "slots": NSLOT, "max_iter": MAX_ITER, "n_alphas": N_ALPHAS, "alpha_eps": ALPHA_EPS, "folds": FOLDS, "readings": "module docstring, implementation readings"}


def select_set(vint: pd.DataFrame, iset: str) -> pd.DataFrame:
    """The vintages of the indicator set's groups (SETS)."""
    gid = {f["id"]: f["group"] for f in IS.FACTORS}
    return vint[vint.indicator_id.map(gid).isin(SETS[iset])].reset_index(drop=True)


def run(workers: int = 4, cfg_path: Path = CONFIG, iset: str = "main") -> Path:
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg = json.loads(Path(cfg_path).read_text())
    res = resolved(cfg, iset)
    out = O.run_dir(f"iowa_leading_{iset}", res)
    if (out / "manifest.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    from .rq1_iowa import _NoNetwork
    with _NoNetwork():
        Y, inp_t = targets()
        vint, inp_f = IS.load_vintages()
    vint = vint[["indicator_id", "period", "value", "available_at"]]
    gid = {f["id"]: f["group"] for f in IS.FACTORS}
    ids = sorted(vint.indicator_id.unique())
    if sorted(gid) != ids or set(gid.values()) != {"F2", "F3", "F4", "F5", "F6", "F7"}:
        raise SystemExit("the factor table does not hold exactly the 22 series of groups F2 to F7")
    vint = select_set(vint, iset)
    ids = sorted(vint.indicator_id.unique())
    kd = kinds(vint)
    sets = {"L+I": vint, **{f"L+I~placebo{s}": placebo_set(vint, s) for s in SEEDS}}
    ts = list(MONTHS[:-1])
    tens, timing = {}, {}
    violations = 0
    for name, v in sets.items():
        a, seen = slot_tensor(v, ts, ids, kd)
        tens[name] = np.concatenate([a, np.full((1, len(ids), NSLOT), np.nan)])       # last month never an origin
        violations += sum(1 for t, s in zip(ts, seen) if pd.notna(s) and s > cut(t))
    if violations:
        raise SystemExit(f"{violations} origins read a row after their cut")
    timing["features_seconds"] = round(time.perf_counter() - t0, 1)
    # the common rows: every input of every variant defined (target lags checked per series inside the task)
    mask_by_h = {}
    for h in HORIZONS:
        m = np.ones(len(MONTHS), bool)
        for a in tens.values():
            m &= np.isfinite(a[:, :, : 13 - h]).all(axis=(1, 2))
        lag_ok = np.arange(len(MONTHS)) >= 12 + NLAG - 1
        mask_by_h[h] = m & lag_ok
    org = {h: origins_for(h) for h in HORIZONS}
    tasks = []
    for s in Y.columns:
        y = Y[s].to_numpy(float)
        tasks.append(("lasso", "L", s, y, None, ids, mask_by_h, org))
        for name, a in tens.items():
            tasks.append(("lasso", name, s, y, a, ids, mask_by_h, org))
        tasks.append(("ets", s, y, sorted({t for h in HORIZONS for t in org[h]})))
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    floor = float(cfg.get("min_free_mb", 300))
    def _free_mb() -> float:
        import shutil
        return shutil.disk_usage(out).free / 1e6
    if _free_mb() < floor:
        raise SystemExit(f"stopped before the fits: {_free_mb():.0f} MB free, below {floor:.0f} MB")
    from concurrent.futures import as_completed
    results = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_run_task, t): i for i, t in enumerate(tasks)}
        for k, f in enumerate(as_completed(futs)):
            results[futs[f]] = f.result()
            fm = _free_mb()
            print(f"task {k + 1}/{len(tasks)} done, {fm:.0f} MB free", flush=True)
            if fm < floor:
                for g in futs:
                    g.cancel()
                raise SystemExit(f"stopped: {fm:.0f} MB free, below {floor:.0f} MB")
    timing["fits_seconds"] = round(time.perf_counter() - t0 - timing["features_seconds"], 1)
    fc = pd.DataFrame([r for rr, _ in results for r in rr])
    kept = pd.DataFrame([k for _, kk in results for k in kk])
    fc = score(fc, Y)
    tabs = tables(fc, kept, ids, gid, cfg)
    names = []
    fx = fc.sort_values(["method", "series", "horizon", "origin"], kind="mergesort").reset_index(drop=True)
    names.append(O._write(out, "points.csv", fx[["period", "level", "series", "method", "horizon", "origin", "target", "y", "yhat",
                                                   "scale", "ae_s", "alpha", "train_rows", "train_first", "nonzero", "nonzero_indicator"]]))
    for k, df in tabs.items():
        names.append(O._write(out, f"{k}.csv" if isinstance(df, pd.DataFrame) else f"{k}.json", df))
    info = {"indicators": {i: {"group": gid[i], "transform": kd[i]} for i in ids},
            "rows_first_origin_by_horizon": {h: str(MONTHS[int(np.argmax(mask_by_h[h]))].date()) for h in HORIZONS},
            "series": list(Y.columns), "timing": timing, "origins_per_horizon": {h: len(org[h]) for h in HORIZONS}}
    names.append(O._write(out, "run_info.json", info))
    inputs = [Path(p) for p in sorted({**inp_t, **inp_f})] + [Path(cfg_path)]
    O.write_manifest(out, f"iowa_leading_{iset}", res, inputs, names, started, t0, {"timing": timing, "workers": workers, "tasks": len(tasks)})
    return out


def score(fc: pd.DataFrame, Y: pd.DataFrame) -> pd.DataFrame:
    """Add seasonal naive, actuals and the MASE scale (mean |y(q) - y(q - 12)| over the months q <= origin)."""
    sn = fc[fc.method == "L"][["series", "horizon", "origin", "target"]].copy()
    sn["method"] = "seasonal naive"
    sn["yhat"] = [float(Y.loc[pd.Timestamp(L) - pd.DateOffset(months=12), s]) for s, L in zip(sn.series, sn.target)]
    fc = pd.concat([fc, sn], ignore_index=True)
    fc["y"] = [float(Y.loc[pd.Timestamp(L), s]) for s, L in zip(fc.series, fc.target)]
    sc = {}
    for s in Y.columns:
        v = Y[s].to_numpy(float)
        d = np.abs(v[12:] - v[:-12])
        cs = np.concatenate([[0.0] * 12, np.cumsum(d)])
        for i, m in enumerate(MONTHS):
            if i >= 13:
                sc[(s, str(m.date()))] = cs[i] / (i - 11)
    fc["scale"] = [sc[(s, o)] for s, o in zip(fc.series, fc.origin)]
    fc["ae_s"] = (fc.y - fc.yhat).abs() / fc.scale
    fc["period"] = np.where(pd.to_datetime(fc.target) <= MAIN[-1], "main", "check")
    fc["level"] = np.where(fc.series == "total", "total", "group")
    return fc


# ------------------------------------------------------------------------------------------------ tables
def tables(fc: pd.DataFrame, kept: pd.DataFrame, ids, gid, cfg) -> dict:
    from .rq2 import run_family
    nb, seed = int(cfg["n_boot"]), int(cfg["seed"])
    pl = [f"L+I~placebo{s}" for s in SEEDS]
    meth = ["L+I", "L", "AutoETS", "seasonal naive"] + pl
    key = ["period", "series", "horizon", "origin"]
    w = fc.pivot_table(index=key, columns="method", values="ae_s", aggfunc="first")
    common = w[meth].dropna()
    long = common.reset_index().melt(id_vars=key, var_name="method", value_name="ae_s")
    # MASE per period, horizon, level
    rows = []
    for (p, lv), g in long.assign(level=np.where(long.series == "total", "total", "group")).groupby(["period", "level"]):
        for (m, h), x in g.groupby(["method", "horizon"]):
            rows.append({"period": p, "level": lv, "method": m, "horizon": str(h), "mase": x.ae_s.mean(), "points": len(x)})
    for p, g in long.groupby("period"):
        for lvname, gg in (("total+groups", g), ("total", g[g.series == "total"]), ("group", g[g.series != "total"])):
            for m, x in gg.groupby("method"):
                rows.append({"period": p, "level": lvname, "method": m, "horizon": "1-6",
                             "mase": x[x.horizon.isin(TEST_H)].ae_s.mean(), "points": int(x.horizon.isin(TEST_H).sum())})
                rows.append({"period": p, "level": lvname, "method": m, "horizon": "all", "mase": x.ae_s.mean(), "points": len(x)})
        for m, x in g.groupby(["method", "horizon"]):
            rows.append({"period": p, "level": "total+groups", "method": m[0], "horizon": str(m[1]), "mase": x.ae_s.mean(), "points": len(x)})
    mase = pd.DataFrame(rows).sort_values(["period", "level", "method", "horizon"], kind="mergesort").reset_index(drop=True)
    # the test: L+I vs L, main, horizons 1..6, Holm over the six
    test = run_family([{"filter": {"period": "main", "horizon": h}, "a": "L+I", "b": "L", "loss": "ae_s", "h": h} for h in TEST_H],
                      long, 1, nb, seed)
    test.insert(0, "family", "pass rule (a): Holm over horizons 1 to 6")
    ex = []
    for p in ("main", "check"):
        specs = [{"filter": {"period": p, "horizon": h}, "a": a, "b": b, "loss": "ae_s", "h": h}
                 for h in HORIZONS for a, b in (("L+I", "L"), ("L+I", "AutoETS"), ("L+I", "seasonal naive"), ("L", "AutoETS"), ("L", "seasonal naive"))
                 if not (p == "main" and a == "L+I" and b == "L" and h in TEST_H)]
        r = run_family(specs, long, 1, nb, seed + (100 if p == "main" else 200))
        ex.append(r.assign(family=f"descriptive ({p}; BH over this family)"))
    comps = pd.concat([test] + ex, ignore_index=True)
    # placebos
    pr = []
    for p, g in long.groupby("period"):
        for hz in [str(h) for h in HORIZONS] + ["1-6"]:
            x = g[g.horizon.isin(TEST_H)] if hz == "1-6" else g[g.horizon == int(hz)]
            mm = x.groupby("method").ae_s.mean()
            arr = np.array([mm[m] for m in pl])
            pr.append({"period": p, "horizon": hz, "mase_LI": mm["L+I"], "mase_L": mm["L"], "placebo_min": arr.min(), "placebo_median": float(np.median(arr)),
                       "placebo_max": arr.max(), "placebos_below_LI": int((arr < mm["L+I"]).sum()), "placebos_below_L": int((arr < mm["L"]).sum()),
                       **{m: mm[m] for m in pl}})
    plac = pd.DataFrame(pr)
    # kept indicators and leads
    k = kept.assign(period=np.where(pd.to_datetime(kept.target) <= MAIN[-1], "main", "check")) if len(kept) else kept
    fits = fc[fc.method == "L+I"].assign(period=lambda x: x.period)
    nfits = fits.groupby("period").size().to_dict()
    kc = []
    for p, g in k.groupby("period"):
        for ind, x in g.groupby("indicator"):
            leads = x.groupby("lead").size()
            kc.append({"period": p, "indicator": ind, "group": gid[ind], "fits_kept": int(x[["series", "horizon", "origin"]].drop_duplicates().shape[0]),
                       "fits_total": int(nfits[p]), "share_of_fits": x[["series", "horizon", "origin"]].drop_duplicates().shape[0] / nfits[p],
                       "kept_slots": int(len(x)), "top_leads": "; ".join(f"{int(l)}:{int(n)}" for l, n in leads.sort_values(ascending=False).head(4).items()),
                       "median_lead": float(x.lead.median()), "mean_coef_std": float(x.coef_std.mean())})
    keptc = pd.DataFrame(kc).sort_values(["period", "fits_kept"], ascending=[True, False], kind="mergesort").reset_index(drop=True) if kc else pd.DataFrame()
    keph = (k.groupby(["period", "horizon"]).apply(lambda x: x[["series", "origin"]].drop_duplicates().shape[0], include_groups=False)
            .rename("fits_with_an_indicator").reset_index()) if len(k) else pd.DataFrame()
    lasso_sum = fc[fc.method.isin(["L", "L+I"] + pl)].groupby(["period", "method"]).agg(
        fits=("alpha", "size"), mean_nonzero=("nonzero", "mean"), mean_nonzero_indicator=("nonzero_indicator", "mean"),
        share_fits_no_indicator=("nonzero_indicator", lambda s: float((s == 0).mean())), train_rows_min=("train_rows", "min"),
        train_rows_max=("train_rows", "max")).reset_index()
    # pass rule
    mm = mase[(mase.period == "main") & (mase.level == "total+groups") & (mase.horizon == "1-6")].set_index("method").mase
    a_pooled = bool(mm["L+I"] < mm["L"])
    a_by_h = {int(r.horizon): bool(r.dm_p_holm < 0.05 and r.ci_hi < 0) for r in test.itertuples()}
    b_by = {m: bool(mm["L+I"] < mm[m]) for m in pl}
    verdict = {"pooled_mase_h1_6": {"L+I": float(mm["L+I"]), "L": float(mm["L"]), "AutoETS": float(mm["AutoETS"]),
                                    "seasonal naive": float(mm["seasonal naive"]), **{m: float(mm[m]) for m in pl}},
               "a_pooled_lower": a_pooled, "a_holm_and_interval_by_horizon": a_by_h,
               "condition_a_any_horizon": a_pooled and any(a_by_h.values()), "condition_a_all_horizons": a_pooled and all(a_by_h.values()),
               "condition_b_by_placebo": b_by, "condition_b": all(b_by.values()),
               "passed": a_pooled and any(a_by_h.values()) and all(b_by.values()),
               "reading": "D11 Part B pass rule as read with D9's reading of (a): pooled MASE over horizons 1-6 of L+I below L, and at one or "
                          "more of the six horizons the Holm p < 0.05 with the bootstrap interval of (L+I - L) entirely below zero; (b) the "
                          "pooled MASE of L+I below each of the ten placebo sets. The stricter all-horizons reading is shown too.",
               "label": PH}
    return {"mase": mase, "comparisons": comps, "placebos": plac, "kept_indicators": keptc, "kept_by_horizon": keph,
            "lasso_summary": lasso_sum, "verdict": verdict}


def results(d: Path) -> str:
    """Markdown tables for the results file, from a verified run folder."""
    from .harness import verify
    d = Path(d)
    if verify(d):
        raise SystemExit(f"{d} does not verify")
    v = json.loads((d / "verdict.json").read_text())
    mase, comp, plac = pd.read_csv(d / "mase.csv"), pd.read_csv(d / "comparisons.csv"), pd.read_csv(d / "placebos.csv")
    kept = pd.read_csv(d / "kept_indicators.csv")
    L = []
    for p in ("main", "check"):
        L += ["", f"MASE per horizon, {p} target months, total and 9 groups pooled ({PH}; file `mase.csv`):", "",
              "| method | " + " | ".join(f"h{h}" for h in HORIZONS) + " | h1-6 | all |", "|---|" + "---:|" * (len(HORIZONS) + 2)]
        g = mase[(mase.period == p) & (mase.level == "total+groups")]
        for m in ["L+I", "L", "AutoETS", "seasonal naive"]:
            x = g[g.method == m].set_index("horizon").mase
            L.append(f"| {m} | " + " | ".join(f"{x[str(h)]:.4f}" for h in HORIZONS) + f" | {x['1-6']:.4f} | {x['all']:.4f} |")
        L += ["", f"MASE h1-6 by level, {p}:", "", "| method | total | groups (9 pooled) |", "|---|---:|---:|"]
        for m in ["L+I", "L", "AutoETS", "seasonal naive"]:
            t = mase[(mase.period == p) & (mase.method == m) & (mase.horizon == "1-6")].set_index("level").mase
            L.append(f"| {m} | {t['total']:.4f} | {t['group']:.4f} |")
    L += ["", "Paired differences (DM-HLN with h-1 overlap lags, block bootstrap, file `comparisons.csv`):", "",
          "| family | A vs B | horizon | mean A - B | 95 % interval | DM p | Holm p | BH p |", "|---|---|---:|---:|---|---:|---:|---:|"]
    for r in comp.itertuples():
        L.append(f"| {r.family} | {r.a} vs {r.b} | {int(r.horizon)} | {r.mean_diff:+.4f} | {r.ci_lo:+.4f} to {r.ci_hi:+.4f} | {r.dm_p:.3g} | {r.dm_p_holm:.3g} | {r.dm_p_bh:.3g} |")
    L += ["", "Placebo sets (file `placebos.csv`):", "", "| period | horizon | L+I | L | placebo min | median | max | placebos below L+I |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in plac.itertuples():
        L.append(f"| {r.period} | {r.horizon} | {r.mase_LI:.4f} | {r.mase_L:.4f} | {r.placebo_min:.4f} | {r.placebo_median:.4f} | {r.placebo_max:.4f} | {r.placebos_below_LI} of 10 |")
    for p in ("main", "check"):
        k = kept[kept.period == p].head(12)
        L += ["", f"Indicators kept by the L+I LASSO, {p} (fits with at least one lead of the indicator kept; top leads as lead:count; "
              "file `kept_indicators.csv`):", "", "| indicator | group | fits kept | of fits | share | top leads |", "|---|---|---:|---:|---:|---|"]
        for r in k.itertuples():
            L.append(f"| {r.indicator} | {r.group} | {r.fits_kept} | {r.fits_total} | {r.share_of_fits:.3f} | {r.top_leads} |")
    L += ["", "Pass rule (file `verdict.json`): " + json.dumps({k: v[k] for k in ("a_pooled_lower", "a_holm_and_interval_by_horizon",
                                                                               "condition_a_any_horizon", "condition_a_all_horizons", "condition_b", "passed")})]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.iowa_leading")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--set", choices=sorted(SETS), default="main")
    s = sub.add_parser("results")
    s.add_argument("dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        print(run(a.workers, iset=a.set))
    else:
        print(results(a.dir), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
