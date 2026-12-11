"""P11 Part B, second run: decision reading with the corrected order level of PROTOCOL.md section 16.6.

    python -m forecast_worker.experiments.rq1_dominicks_cost2 run forecast_worker/experiments/configs/rq1_dominicks_cost2.json

The first Part B run (rq1_dominicks_cost.py, run rq1_dominicks_cost-0b3c2a1d2845) used the order level of 15.8
(forecast x exp of a pooled log-error quantile); 16.6 records it as a fault of the author's rule. That module is left
unchanged so the first run stays reproducible. This module changes ONLY the order level:

  H, H+P, H+Pchain  the same LightGBM, features, training rows and parameter set (the one chosen at horizon 2 per
                    category, variant and window in run rq1_dominicks_robust-4fd8b43a7c43, read from its results.json)
                    as the point model at horizon 2, trained with objective = quantile, alpha = tau; the order-up-to
                    level for week t = that model's forecast issued at t - 2 (features at the issue week, the model of
                    the latest window origin O_k <= t - 2), times the item's training mean (the target is scaled by
                    it, as in Part A), not below 0. The point model is refitted too, only to check that the rows,
                    features and parameters reproduce the robustness run's weekly h = 2 forecasts.
  ETS, seasonal naive  point forecast (as the first run: ETS refitted at every issue week on 156 .. t - 2; seasonal
                    naive = filled sales of t - 52) plus the tau-quantile (inverted cdf) of the item's own additive
                    errors y - yhat on the training weeks 156 .. 325, not below 0. ETS: the one-step in-sample
                    residuals of AutoETS (season 1) fitted on 156 .. 325 (filled series), at weeks with a valid row.
                    Seasonal naive: y_m - y_(m-52) (filled), m = 208 .. 325 with a valid row. No pool across items.

Everything else as the first run (rq1_dominicks_cost.py): simulator (simulate.py, unchanged), 1,800 item-stores,
weekly review, lead time 1, lost sales, holding 1, shortage 10 (2, 5, 20 as sensitivity, each at its own critical
fractile r / (r + 1)), starting stock, simulated weeks 328 .. 373 with period 0 served from the starting stock, reading
weeks 329 .. 373, moving-block bootstrap over weeks. STATED SIMULATION INPUTS, NOT DATA; the data record sales, not
demand.

Check before reading (16.6): no source's mean stock per item may exceed 20 times its mean weekly sales
(stock_check.json); the run states the result and the rows that fail.

Sources and pairs come from the config (PROTOCOL 19.5, run rq1_dominicks_cost3 adds H+D = H plus the deal codes, no
price): the LightGBM sources are the config's sources other than ets and seasonal_naive_52, each with its own chosen
parameter set of the robustness run; `pairs` (optional) lists the cost comparisons, default PAIRS. The config of the
cost2 run gives the same sources and pairs as before. Progress: one line per finished task to
THESIS_DATA_DIR/logs/<run dir name>.log; each finished task is saved under <run dir>/_partial/ and a restarted run
skips it; _partial is removed after the manifest is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import dominicks_data as DD
from . import rq1_dominicks as R
from . import rq1_dominicks_cost as C

CAVEAT = C.CAVEAT
LGBM_SOURCES = C.LGBM_SOURCES
PAIRS = C.PAIRS
H2 = 2
ADDITIVE_SOURCES = ("ets", "seasonal_naive_52")


def lgbm_sources(P: dict) -> tuple:
    """The LightGBM sources of a config, in config order (cost2: H, H+P, H+Pchain = rq1_dominicks_cost.LGBM_SOURCES)."""
    return tuple(s for s in P["sources"] if s not in ADDITIVE_SOURCES)


def pairs(P: dict) -> list:
    return [tuple(x) for x in P.get("pairs", PAIRS)]


# ------------------------------------------------------------------------------------------------ resumable tasks
class Progress:
    def __init__(self, path: Path, total: int):
        self.path, self.total, self.done, self.new, self.t0 = path, total, 0, 0, time.perf_counter()
        path.parent.mkdir(parents=True, exist_ok=True)

    def line(self, text: str) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {text}\n")
            fh.flush()
            os.fsync(fh.fileno())

    def tick(self, key: str, seconds: float, cached: bool = False) -> None:
        self.done += 1
        if cached:
            self.line(f"done {self.done}/{self.total} {key} (saved earlier, not refitted)")
            return
        self.new += 1
        el = time.perf_counter() - self.t0
        eta = el / self.new * (self.total - self.done)
        self.line(f"done {self.done}/{self.total} {key} task_s={seconds:.1f} elapsed_min={el / 60:.1f} eta_min={eta / 60:.1f}")


def _timed(item):
    key, fn, args = item
    t = time.perf_counter()
    value = fn(args)
    return key, {"value": value, "seconds": time.perf_counter() - t}


def _part(pdir: Path, key: str) -> Path:
    return pdir / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".pkl")


# The _partial pickles are written by this run itself (same run directory, same config hash) and read back only by a
# restart of that run; they are never taken from outside.
def run_tasks(items: list, pdir: Path, prog: Progress, workers: int) -> list:
    """items = [(key, fn, args)]; returns fn(args) in the order of items. Saved tasks are read back, the rest run in a
    spawn pool (at most 2 x workers in flight); each result is pickled (temp name, then rename) before its log line."""
    import multiprocessing as mp
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for key, _, _ in items:
        p = _part(pdir, key)
        if p.exists():
            res[key] = pickle.loads(p.read_bytes())
            prog.tick(key, 0.0, cached=True)
    todo = [it for it in items if it[0] not in res]

    def save(f):
        key, r = f.result()
        p = _part(pdir, key)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(r))
        tmp.replace(p)
        res[key] = r
        prog.tick(key, float(r["seconds"]))

    if todo:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            running = set()
            for it in todo:
                running.add(ex.submit(_timed, it))
                if len(running) >= 2 * workers:
                    fin, running = wait(running, return_when=FIRST_COMPLETED)
                    for f in fin:
                        save(f)
            while running:
                fin, running = wait(running, return_when=FIRST_COMPLETED)
                for f in fin:
                    save(f)
    return [res[key]["value"] for key, _, _ in items]


def tau_label(t: float) -> str:
    for r in (2, 5, 10, 20):
        if abs(t - r / (r + 1)) < 1e-12:
            return f"{r}/{r + 1}"
    return f"{t:g}"


# ------------------------------------------------------------------------------------------------ order levels
def quantile_task(args):
    """One category x LightGBM variant: per window k, the h = 2 rows of Part A, the chosen param set, one quantile
    model per tau and the point model; each issues at the weekly origins O_k .. O_k + 7 (features at the issue week).
    Returns a frame (series, issue_week, week, model, yhat) with yhat in units (quantiles floored at 0)."""
    cat, variant, panel, mu, oi, chosen, param_sets, taus = args
    import lightgbm as lgb
    from ..evaluate import LGBM_PARAMS
    W = panel["Y"].shape[1]
    out = []
    for k, O in enumerate(oi):
        X, y, _, _ = R._rows(panel, mu, H2, variant, {}, 0, O - H2, O)
        ps = param_sets[chosen[(cat, variant, k)]]
        iss = np.array([o for o in range(O, O + 8) if o + H2 < W])
        Xf = R.features(panel, mu, iss, H2, variant, {})
        scale = np.tile(mu, len(iss))
        base = {"series": np.tile(panel["ids"], len(iss)), "window": k,
                "issue_week": np.repeat(panel["weeks"][iss], len(mu)).astype(int),
                "week": np.repeat(panel["weeks"][iss + H2], len(mu)).astype(int)}
        mdl = lgb.LGBMRegressor(**{**LGBM_PARAMS, **ps}).fit(X, y)
        out.append(pd.DataFrame({**base, "model": "point", "yhat": mdl.predict(Xf) * scale}))
        for t in taus:
            mdl = lgb.LGBMRegressor(**{**LGBM_PARAMS, **ps, "objective": "quantile", "alpha": float(t)}).fit(X, y)
            out.append(pd.DataFrame({**base, "model": f"tau={tau_label(t)}", "yhat": np.maximum(mdl.predict(Xf) * scale, 0.0)}))
    return cat, variant, pd.concat(out, ignore_index=True)


def additive_levels(F: np.ndarray, E: list[np.ndarray], tau: float) -> tuple[np.ndarray, np.ndarray]:
    """F (n, K) point forecasts; E[i] = item i's own training-week errors y - yhat. Level = max(F + q_i, 0), q_i the
    tau-quantile (inverted cdf) of E[i]. Returns levels and q."""
    q = np.array([np.quantile(e, tau, method="inverted_cdf") if len(e) else np.nan for e in E])
    if np.isnan(q).any():
        raise SystemExit(f"{int(np.isnan(q).sum())} items without training errors")
    return np.maximum(F + q[:, None], 0.0), q


def snaive_errors(Y: np.ndarray, Yf: np.ndarray, last: int, season: int = 52) -> list[np.ndarray]:
    """Item's own errors of the seasonal naive on the training columns season .. last: y_m - filled y_(m - season),
    rows with a valid y_m only."""
    out = []
    for i in range(Y.shape[0]):
        y, f = Y[i, season: last + 1], Yf[i, : last + 1 - season]
        m = np.isfinite(y) & np.isfinite(f)
        out.append(y[m] - f[m])
    return out


def _ets_resid_task(args):
    """AutoETS (season 1) fitted on the filled training series (columns 0 .. last); one-step in-sample residuals at
    columns with a valid recorded row."""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    cat, ids, Y, Yf, starts, last = args
    rows = []
    for i, sid in enumerate(ids):
        v = Yf[i, : last + 1]
        m = np.isfinite(v)
        rows.append(pd.DataFrame({"unique_id": sid, "ds": starts[: last + 1][m], "y": v[m]}))
    sf = StatsForecast(models=[AutoETS(season_length=1)], freq="W-THU", n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf.forecast(h=1, df=pd.concat(rows, ignore_index=True), fitted=True)
        fv = sf.forecast_fitted_values()
    pos = {d: j for j, d in enumerate(starts[: last + 1])}
    E = []
    for i, sid in enumerate(ids):
        g = fv[fv.unique_id == sid]
        fit = np.full(last + 1, np.nan)
        fit[[pos[pd.Timestamp(d)] for d in g.ds]] = g.AutoETS.to_numpy(float)
        y = Y[i, : last + 1]
        m = np.isfinite(y) & np.isfinite(fit)
        E.append(y[m] - fit[m])
    return cat, E


# ------------------------------------------------------------------------------------------------ checks
def stock_check(met: pd.DataFrame, limit: float = 20.0) -> pd.DataFrame:
    """PROTOCOL 16.6: per (ratio, source, target) row of the metrics, mean stock per item against mean weekly sales
    per item (recorded units over the reading weeks / (items x weeks)); fails if the stock exceeds `limit` times."""
    m = met.copy()
    m["mean_weekly_sales"] = m.demand_units / (m["items"] * m.weeks)
    m["stock_to_sales"] = m.mean_on_hand / m.mean_weekly_sales
    m["limit"] = limit
    m["fails"] = m.stock_to_sales > limit
    return m[["ratio", "source", "target", "mean_on_hand", "mean_weekly_sales", "stock_to_sales", "limit", "fails"]]


def ordered_share(levels: dict[float, np.ndarray], valid: np.ndarray | None = None) -> dict:
    """Quantile ordering: with taus sorted, the share of rows (item x week) where every higher tau gives a level at
    least as high as every lower one, and per adjacent pair. Crossings are counted, never repaired."""
    ts = sorted(levels)
    st = np.stack([levels[t] for t in ts], axis=0)
    m = np.ones(st.shape[1:], bool) if valid is None else valid
    ok = np.all(np.diff(st, axis=0) >= -1e-12, axis=0)
    pairs = {f"{tau_label(a)}<={tau_label(b)}": float((levels[b] >= levels[a] - 1e-12)[m].mean()) for a, b in zip(ts, ts[1:])}
    return {"taus": [tau_label(t) for t in ts], "rows": int(m.sum()), "all_ordered_share": float(ok[m].mean()), "pairs": pairs}


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


# ------------------------------------------------------------------------------------------------ inputs
def build(P: dict, rdir: Path, pdir: Path, log: Path) -> dict:
    w0 = DD.first_week_starting_in(*P["train_start"])
    t_first = DD.first_week_starting_in(*P["first_target"])
    hmax, nwin = int(P["horizon"]), int(P["windows"])
    origins_w = [t_first - 1 + hmax * k for k in range(nwin)]
    w_end = origins_w[-1] + hmax
    tw = np.arange(origins_w[0] + H2, w_end + 1)                    # targets with an h = 2 issue: 327 .. 373
    taus = sorted({float(t) for t in P["targets"]} | {r / (r + 1) for r in [P["shortage_to_holding"]] + list(P["sensitivity"])})
    res = json.loads((rdir / "results.json").read_text())
    chosen = {(c["cat"], c["variant"], int(c["window"])): c["params"] for c in res["chosen"] if int(c["horizon"]) == H2}
    ids, cats, Ys, Yfs, inputs, qtasks, etasks, rtasks, snE = [], [], [], [], {}, [], [], [], []
    for cat in P["categories"]:
        mv, _, _, inp = DD.load_category(cat)
        inputs.update(inp)
        keep = R.select_series(mv, w0, origins_w[0], int(P["n_series"]), float(P["min_valid_share"]))
        panel = R.build_panel(mv, keep, cat, w0, w_end, int(P["regular_price_weeks"]))
        del mv
        oi = [int(np.flatnonzero(panel["weeks"] == o)[0]) for o in origins_w]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu = np.nanmean(panel["Y"][:, : oi[0] + 1], axis=1)
        Y = panel["Y"]
        Yf = pd.DataFrame(Y).T.ffill().T.to_numpy()
        starts = pd.DatetimeIndex(DD.week_start(panel["weeks"]))
        for v in lgbm_sources(P):
            qtasks.append((f"quantile|{cat}|{v}", quantile_task, (cat, v, panel, mu, oi, chosen, P["param_sets"], taus)))
        for u in tw - H2:
            etasks.append((f"ets|{cat}|{int(u)}", C._ets_task, (cat, panel["ids"], Yf, starts, int(np.flatnonzero(panel["weeks"] == u)[0]))))
        rtasks.append((f"ets_resid|{cat}", _ets_resid_task, (cat, panel["ids"], Y, Yf, starts, oi[0])))
        snE += snaive_errors(Y, Yf, oi[0])
        ids += panel["ids"]
        cats += [cat] * len(panel["ids"])
        Ys.append(Y)
        Yfs.append(Yf)
        weeks = panel["weeks"]
        print(f"{cat} loaded", flush=True)
    Y, Yf = np.vstack(Ys), np.vstack(Yfs)
    col = {int(w): int(np.flatnonzero(weeks == w)[0]) for w in tw}
    pos = {s: i for i, s in enumerate(ids)}
    prog = Progress(log, len(qtasks) + len(etasks) + len(rtasks))
    prog.line(f"start: {prog.total} tasks ({len(qtasks)} quantile, {len(etasks)} ets, {len(rtasks)} ets_resid)")
    qres = run_tasks(qtasks, pdir, prog, int(P["workers"]))
    eres = run_tasks(etasks, pdir, prog, int(P["workers"]))
    rres = run_tasks(rtasks, pdir, prog, int(P["workers"]))
    prog.line("all tasks done; simulating and reading")
    Q = {v: {} for v in lgbm_sources(P)}
    lab2tau = {tau_label(t): t for t in taus}
    point = {}
    qframes = []
    for cat, v, fr in qres:
        qframes.append(fr.assign(cat=cat, source=v))
    qf = pd.concat(qframes, ignore_index=True)
    qf = qf[qf.week.isin(tw)]
    if qf.duplicated(["source", "model", "series", "week"]).any():
        raise SystemExit("more than one issue per source, model, series and week")
    for (v, mdl), g in qf.groupby(["source", "model"], sort=True):
        M = np.full((len(ids), len(tw)), np.nan)
        M[g.series.map(pos).to_numpy(), g.week.to_numpy() - tw[0]] = g.yhat.to_numpy()
        if np.isnan(M).any():
            raise SystemExit(f"{v} {mdl}: missing issues")
        if mdl == "point":
            point[v] = M
        else:
            Q[v][lab2tau[mdl.removeprefix("tau=")]] = M
    ets = np.full((len(ids), len(tw)), np.nan)
    for cat, u_idx, vals in eres:
        rows = [pos[s] for s in ids if s.startswith(cat + "_")]
        ets[rows, int(weeks[u_idx]) + H2 - tw[0]] = vals
    etsE = {}
    for cat, E in rres:
        etsE[cat] = E
    etsE = [e for cat in P["categories"] for e in etsE[cat]]
    sn = np.stack([Yf[:, col[w] - 52] for w in tw], axis=1)
    return {"ids": ids, "cats": np.array(cats), "weeks": weeks, "tw": tw, "col": col, "Y": Y, "Q": Q, "point": point,
            "F_add": {"ets": ets, "seasonal_naive_52": sn}, "E_add": {"ets": etsE, "seasonal_naive_52": snE},
            "inputs": inputs, "origins": origins_w, "taus": taus, "qframe": qf}


# ------------------------------------------------------------------------------------------------ run
def _weekly_by_cat(sim, Ys, lvs, sim_weeks, cats, **tag):
    fr = [C.weekly_frame(sim, Ys, lvs, sim_weeks, cat="pooled", **tag)]
    for c in pd.unique(cats):
        m = cats == c
        s = {k: v[m] for k, v in sim.items() if isinstance(v, np.ndarray) and v.ndim == 2}
        fr.append(C.weekly_frame(s, Ys[m], None if lvs is None else lvs[m], sim_weeks, cat=c, **tag))
    return fr


def run(cfg: dict, out: Path | None = None) -> Path:
    from .datasets import data_dir
    from .iowa_ops import _canon, write_manifest
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    P = cfg["params"]
    resolved = {"name": cfg["name"], "kind": cfg["kind"], "protocol": cfg["protocol"], "seed": cfg["seed"], "params": P}
    out = Path(out) if out else data_dir() / "runs" / f"{cfg['name']}-{hashlib.sha256(_canon(resolved).encode()).hexdigest()[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    rdir = data_dir() / P["robust_run"]
    wfile = rdir / "forecasts_h2_weekly.parquet"
    if hashlib.sha256(wfile.read_bytes()).hexdigest() != P["weekly_file_sha256"]:
        raise SystemExit("forecasts_h2_weekly.parquet changed")
    pdir = out / "_partial"
    log = data_dir() / "logs" / f"{out.name}.log"
    D = build(P, rdir, pdir, log)
    tw, Y, cats, ids = D["tw"], D["Y"], D["cats"], D["ids"]
    Yt = np.stack([Y[:, D["col"][w]] for w in tw], axis=1)            # recorded sales of target weeks 327 .. 373
    # check: the refitted point model reproduces the robustness run's weekly h = 2 forecasts
    wk = pd.read_parquet(wfile)
    pos = {s: i for i, s in enumerate(ids)}
    repro = {}
    for v in lgbm_sources(P):
        g = wk[(wk.method == f"lgbm:{v}") & wk.week.isin(tw) & wk.series.isin(pos)]       # all series unless a subset config
        b = D["point"][v][g.series.map(pos).to_numpy(), g.week.to_numpy() - tw[0]]
        repro[v] = {"points": int(len(g)), "max_abs_diff": float(np.max(np.abs(g.yhat.to_numpy() - b)))}
    # levels per source and tau; column j = target week tw[j]
    sources = list(P["sources"])
    taus = D["taus"]
    L, qadd = {s: {} for s in sources}, {}
    for s in sources:
        for t in taus:
            if s in lgbm_sources(P):
                L[s][t] = D["Q"][s][t]
            else:
                L[s][t], qadd[(s, t)] = additive_levels(D["F_add"][s], D["E_add"][s], t)
    first_level = 2                                                   # column of week 329
    sim_weeks = tw[1:]
    Ys = Yt[:, 1:]
    demand = np.nan_to_num(Ys)
    on0 = C.start_stock(Y, D["col"][int(sim_weeks[0])], int(P["start_stock_trail"]), 1)
    rd = slice(first_level, None)                                     # reading weeks 329 .. 373 in target columns
    valid = np.isfinite(Yt[:, rd])
    # quantile ordering and pinball loss (reading weeks, valid rows)
    main_taus = sorted(float(t) for t in P["targets"]) + [P["shortage_to_holding"] / (P["shortage_to_holding"] + 1)]
    main_taus = sorted(main_taus)
    order = {s: {"main": ordered_share({t: L[s][t][:, rd] for t in main_taus}, valid),
                 "all": ordered_share({t: L[s][t][:, rd] for t in taus}, valid)} for s in sources}
    pin = []
    for s in sources:
        for t in taus:
            pl = pinball(Yt[:, rd], L[s][t][:, rd], t)
            cv = (Yt[:, rd] <= L[s][t][:, rd])
            for c in ["pooled"] + list(P["categories"]):
                m = valid & ((cats == c)[:, None] if c != "pooled" else True)
                pin.append({"source": s, "tau": t, "target": tau_label(t), "cat": c, "rows": int(m.sum()),
                            "pinball": float(pl[m].mean()), "coverage": float(cv[m].mean()),
                            "mean_level": float(L[s][t][:, rd][m].mean())})
    pin = pd.DataFrame(pin)
    ratios = [float(P["shortage_to_holding"])] + [float(r) for r in P["sensitivity"]]
    frames, cons, items = [], [], []
    cat_names = list(P["categories"])
    cat_codes = np.array([cat_names.index(c) for c in cats])
    for s in sources:
        for t in taus:
            if not np.isfinite(L[s][t][:, 1:]).all():
                raise SystemExit(f"{s} tau {t}: level not finite")

    def keep_rows(sim, lvs, ratio, src, lab, tau):
        n, T = demand.shape
        items.append(pd.DataFrame({"item": pd.Categorical.from_codes(np.repeat(np.arange(n), T), categories=ids),
                                   "category": pd.Categorical.from_codes(np.repeat(cat_codes, T), categories=cat_names),
                                   "week": np.tile(sim_weeks, n),
                                   "ratio": ratio, "source": src, "target": lab, "tau": tau,
                                   "order_level": (np.full(n * T, np.nan) if lvs is None else lvs.ravel()),
                                   "demand": demand.ravel(), "sales_valid": np.isfinite(Ys).ravel(),
                                   "on_hand": sim["on_hand"].ravel(), "lost": sim["lost"].ravel(),
                                   "holding": sim["holding"].ravel(), "shortage": sim["shortage"].ravel(),
                                   "total": sim["total"].ravel()}))

    for ratio in ratios:
        prm = C.params(P, ratio)
        sim = C.simulate_one(demand, None, prm, on0, oracle=True)
        cons.append(sim["conservation_error"])
        frames += _weekly_by_cat(sim, Ys, None, sim_weeks, cats, ratio=ratio, source="perfect_foresight", target="-", tau=math.nan)
        keep_rows(sim, None, ratio, "perfect_foresight", "-", math.nan)
        tl = [ratio / (ratio + 1)]
        if ratio == float(P["shortage_to_holding"]):
            tl = sorted(set(main_taus))
        for tau in tl:
            lab = tau_label(tau)
            for s in sources:
                lvs = L[s][tau][:, 1:]                                # column p = level for period p (column 0 unused)
                lvs = np.concatenate([np.full((lvs.shape[0], 1), np.nan), lvs[:, 1:]], axis=1)
                sim = C.simulate_one(demand, lvs, prm, on0)
                cons.append(sim["conservation_error"])
                frames += _weekly_by_cat(sim, Ys, lvs, sim_weeks, cats, ratio=ratio, source=s, target=lab, tau=tau)
                keep_rows(sim, lvs, ratio, s, lab, tau)
    wf = pd.concat(frames, ignore_index=True)
    met = pd.concat([C.summarise(g).assign(cat=c) for c, g in wf.groupby("cat", sort=False)], ignore_index=True)
    med = wf.groupby(["cat", "ratio", "source", "target"]).mean_total.median().rename("median_weekly_total_cost").reset_index()
    met = met.merge(med, on=["cat", "ratio", "source", "target"], how="left")
    base = float(P["shortage_to_holding"])
    pooled = met[met.cat == "pooled"]
    sc = stock_check(pooled, float(P["stock_check_limit"]))
    comps = []
    for ratio in ratios:
        lab = tau_label(ratio / (ratio + 1))
        for c in ["pooled"] + (list(P["categories"]) if ratio == base else []):
            g = wf[(wf.ratio == ratio) & (wf.target.isin([lab, "-"])) & (wf.cat == c)]
            for a, b in pairs(P):
                comps.append({"ratio": ratio, "target": lab, "cat": c, **C.compare_cost(g, a, b, P["bootstrap"])})
    comps = pd.DataFrame(comps)
    matched = pd.concat([C.matched_stock(pooled[pooled.ratio == base], float(f)) for f in P["matched_fill_rates"]], ignore_index=True)
    a0 = pooled[pooled.ratio == base]
    pf = {r: float(pooled[(pooled.ratio == r) & (pooled.source == "perfect_foresight")].mean_total_cost.iloc[0]) for r in ratios}
    checks = {"stock_check_passes": bool(not sc.fails.any()), "stock_check_max_ratio": float(sc.stock_to_sales.max()),
              "perfect_foresight_lowest": {str(r): bool(pf[r] < pooled[(pooled.ratio == r) & (pooled.source != "perfect_foresight")].mean_total_cost.min())
                                           for r in ratios},
              "costs_non_negative": bool((wf[["mean_holding", "mean_shortage", "mean_total"]].to_numpy() >= -1e-9).all()),
              "stock_non_decreasing_in_tau": {s: bool(np.all(np.diff(g.sort_values("tau").mean_on_hand) >= 0))
                                              for s, g in a0[a0.source != "perfect_foresight"].groupby("source")},
              "fill_non_decreasing_in_tau": {s: bool(np.all(np.diff(g.sort_values("tau").fill_rate) >= 0))
                                             for s, g in a0[a0.source != "perfect_foresight"].groupby("source")},
              "quantile_ordering": order, "point_model_reproduces_robust_weekly": repro,
              "max_conservation_error_units": float(max(cons))}
    summary = {"caveat": CAVEAT, "items": int(len(ids)), "items_per_category": {c: int((cats == c).sum()) for c in P["categories"]},
               "simulated_weeks": [int(sim_weeks[0]), int(sim_weeks[-1]), len(sim_weeks)],
               "reading_weeks": [int(sim_weeks[1]), int(sim_weeks[-1]), len(sim_weeks) - 1],
               "forecast_target_weeks": [int(tw[0]), int(tw[-1]), len(tw)], "taus": [tau_label(t) for t in taus],
               "starting_stock_total": float(on0.sum()), "starting_stock_mean": float(on0.mean()),
               "missing_sales_item_weeks_in_reading": int((~np.isfinite(Ys[:, 1:])).sum()),
               "zero_sales_item_weeks_in_reading": int((Ys[:, 1:] == 0).sum()),
               "additive_error_counts": {s: {"min": int(min(map(len, D["E_add"][s]))), "median": float(np.median(list(map(len, D["E_add"][s]))))}
                                         for s in D["E_add"]},
               "additive_q_mean": {f"{s}@{tau_label(t)}": float(np.mean(q)) for (s, t), q in qadd.items()},
               "window_origins": D["origins"], "checks": checks, "robust_run": str(rdir),
               "weekly_file_sha256": P["weekly_file_sha256"]}
    it = pd.concat(items, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(it, preserve_index=False), out / "item_weekly.parquet", compression="zstd")
    levels = D["qframe"].sort_values(["source", "model", "series", "week"], kind="mergesort").reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(levels, preserve_index=False), out / "lgbm_h2_quantiles_weekly.parquet", compression="zstd")
    sc.to_csv(out / "stock_check.csv", index=False, float_format="%.10g", lineterminator="\n")
    wf.to_csv(out / "weekly.csv", index=False, float_format="%.10g", lineterminator="\n")
    met.to_csv(out / "metrics.csv", index=False, float_format="%.10g", lineterminator="\n")
    pin.to_csv(out / "pinball.csv", index=False, float_format="%.10g", lineterminator="\n")
    comps.to_csv(out / "comparisons.csv", index=False, float_format="%.10g", lineterminator="\n")
    matched.to_csv(out / "matched_fill.csv", index=False, float_format="%.10g", lineterminator="\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    outputs = ["item_weekly.parquet", "lgbm_h2_quantiles_weekly.parquet", "stock_check.csv", "weekly.csv", "metrics.csv",
               "pinball.csv", "comparisons.csv", "matched_fill.csv", "summary.json", "resolved_config.json"]
    ins = [Path(p) for p in D["inputs"]] + [wfile, rdir / "results.json", rdir / "manifest.json"]
    write_manifest(out, cfg["name"], resolved, ins, outputs, started, t0, {"caveat": CAVEAT})
    shutil.rmtree(pdir, ignore_errors=True)
    print(f"stock check passes: {checks['stock_check_passes']} (max stock / weekly sales {checks['stock_check_max_ratio']:.3f})")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.rq1_dominicks_cost2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config", type=Path)
    r.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    print(f"output {run(json.loads(a.config.read_text()), a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
