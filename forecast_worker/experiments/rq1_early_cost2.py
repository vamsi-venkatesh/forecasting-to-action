"""P10 follow-up to the decision leg (PROTOCOL.md section 15.8, EXPLORATORY). Kind `rq1_early_cost2`.

    python -m forecast_worker.experiments.rq1_early_cost2 run forecast_worker/experiments/configs/rq1_early_cost2.json [--out DIR]

STATED SIMULATION INPUTS, NOT DATA: as section 15.7 (rq1_early_cost.py): holding cost 1, shortage cost 10, order cost
0, lead time 1, review every month, pack 1, no minimum, lost sales, starting stock by rq3.py's rule. Demand = the
latest vintage of RSGASSN standing in for one fuel retailer's monthly demand. No pass or fail verdict is computed.

Unchanged from section 15.7: simulator (simulate.py), demand, L = 1, the order for month M + 1 placed on day 8 of
month M with the k = 2 forecast of M + 1, simulated months 2016-01 .. 2025-09, starting stock, sources.

Order level S (order-up-to; order = max(S - position, 0)) for target month M + 1, per target tau:
  band      section 15.7 as run: forecast + each of the last 24 own log errors known at I, tau-quantile
            (simulate.QuantilePolicy with tau, unchanged).
  adaptive  S = f * exp(q), q = the alpha-quantile (inverted cdf, as simulate.window_quantile) of ALL of the source's
            own past log errors known at I (rq1_early_cost.build_records with an unbounded pool; at least 12).
            alpha starts at tau; the outcome of an earlier order level (target month m) updates alpha only at the
            first order date I with m published on or before I (release calendar of rq1_early), in target order:
            alpha <- clip(alpha + gamma (tau - c), 0.5, 0.999), c = 1 if the demand of m, AS KNOWN AT I (the target
            vintage at I), is at or below m's order level. One-sided form of conformal.calibrate's update (gamma 0.05).
  qr        M0 and M1 only: the section 15.3 regressions (rq1_early.hist_design / feature_table, the same rows and
            timing as rq1_early.forecasts_for_pair at k = 2) fitted for the tau-quantile with statsmodels QuantReg;
            S = exp(x_T' beta_tau). The OLS fit on the same rows is checked against the issued M0/M1 forecasts.
Perfect foresight (simulate.Oracle) is run once as the reference.
Diagnostic (reported, not part of any method): coverage against the demand as first known at an order date
(`demand_first_known`), and the revision log(latest / first known) per year.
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
from . import rq1_early as R
from . import rq1_early_cost as C
from . import simulate as S

CAVEAT = C.CAVEAT + " Section 15.8 follow-up: exploratory, sizes and intervals only, no pass or fail verdict."
GAMMA_DEFAULT = 0.05


def taus_of(P: dict) -> list[tuple[str, float]]:
    """(label, tau): the listed targets and the critical ratio p/(p+h) of the stated shortage cost."""
    out = [(f"{t:g}", float(t)) for t in P["targets"]]
    r = float(P["shortage_to_holding"])
    out.append((f"{int(r)}/{int(r) + 1}", r / (r + 1.0)))
    return out


# ------------------------------------------------------------------------------------------------ adaptive calibration
def alpha_step(alpha: float, tau: float, covered: bool, gamma: float, bounds) -> float:
    return float(min(max(alpha + gamma * (tau - (1.0 if covered else 0.0)), bounds[0]), bounds[1]))


def level_from_errors(f: float, log_errors: np.ndarray, alpha: float) -> tuple[float, float]:
    q = float(np.quantile(np.asarray(log_errors, float), alpha, method="inverted_cdf"))
    return f * math.exp(q), q


def adaptive_levels(items: list, known, tau: float, gamma: float, bounds, min_errors: int) -> tuple[dict, list]:
    """items: per decision t in order, None (no order) or {t, issue, target, forecast, log_errors}.
    known(target_month, I) -> the demand of target_month as known at I, or None if not published by I.
    Returns {t: {level, alpha, q, n_errors}} and the update log."""
    alpha, pending, out, log = float(tau), [], {}, []
    for it in items:
        if it is None:
            continue
        I = it["issue"]
        still = []
        for tg, lvl, t0 in sorted(pending, key=lambda x: x[0]):
            v = known(tg, I)
            if v is None:
                still.append((tg, lvl, t0))
                continue
            c = bool(v <= lvl)
            new = alpha_step(alpha, tau, c, gamma, bounds)
            log.append({"applied_at_t": it["t"], "applied_on": str(pd.Timestamp(I).date()), "target_month": str(pd.Timestamp(tg).date()),
                        "order_level": lvl, "demand_known": float(v), "covered_known": c, "alpha_before": alpha, "alpha_after": new})
            alpha = new
        pending = still
        e = np.asarray(it["log_errors"], float).ravel()
        if len(e) < min_errors:
            raise SystemExit(f"t={it['t']}: {len(e)} past errors, fewer than {min_errors}")
        lvl, q = level_from_errors(float(it["forecast"]), e, alpha)
        out[it["t"]] = {"level": lvl, "alpha": alpha, "q": q, "n_errors": len(e)}
        pending.append((pd.Timestamp(it["target"]), lvl, it["t"]))
    return out, log


def items_from_records(recs: dict, months: list, issue_day: int) -> list:
    items = []
    for t, M in enumerate(months):
        r = recs.get(t)
        if r is None:
            items.append(None)
            continue
        items.append({"t": t, "issue": pd.Timestamp(year=M.year, month=M.month, day=issue_day, tz="UTC"),
                      "target": M + pd.DateOffset(months=1), "forecast": float(r["path"][0, 0]),
                      "log_errors": r["log_errors"][:, 0]})
    return items


def known_fn(tvint: pd.DataFrame, cal: pd.Series):
    """Demand of a target month as known at I: published (first release <= I) and read from the vintage at I."""
    cache: dict = {}

    def known(tg, I):
        tg = pd.Timestamp(tg)
        if tg not in cal.index or cal[tg] > I:
            return None
        if I not in cache:
            cache[I] = R.target_view(tvint, I)
        return float(cache[I][tg])
    return known


# ------------------------------------------------------------------------------------------------ quantile regression
def qr_levels(tvint: pd.DataFrame, sig: pd.DataFrame, cal: pd.Series, targets: list, taus: list, k: int, issue_day: int,
              weekly: bool, train_start, models=("M0", "M1"), max_iter: int = 5000) -> tuple[dict, pd.DataFrame]:
    """{(model, tau_label): {target_month: level}} and a per-target table with the OLS refit (for the check against
    the issued forecasts), training-row counts and QuantReg warnings. Same rows and timing as rq1_early at k."""
    from statsmodels.regression.quantile_regression import QuantReg
    t0 = pd.Timestamp(train_start)
    all_t = list(pd.date_range(t0, max(targets), freq="MS"))
    ftab = R.feature_table(sig, all_t, k, issue_day, cal, weekly)
    fcols = [c for c in ftab.columns if c.startswith("f")]
    Lt = ftab["L"]
    levels = {(m, lab): {} for m in models for lab, _ in taus}
    rows = []
    for T in targets:
        T = pd.Timestamp(T)
        I = R.issue_date(T, k, issue_day)
        V = R.target_view(tvint, I)
        L = R.latest_month(cal, I)
        tr = [t for t in all_t if t <= L and Lt.get(t) is not None and not pd.isna(Lt.get(t))]
        Xh = R.hist_design(V, tr, [Lt[t] for t in tr])
        yt = np.array([math.log(V[t]) if t in V.index and V[t] > 0 else math.nan for t in tr])
        xh = R.hist_design(V, [T], [L])[0]
        ok0 = np.isfinite(Xh).all(axis=1) & np.isfinite(yt)
        F = ftab.loc[tr, fcols].to_numpy(float)
        fT = ftab.loc[T, fcols].to_numpy(float)
        design = {"M0": (Xh, xh, ok0), "M1": (np.hstack([Xh, F]), np.concatenate([xh, fT]), ok0 & np.isfinite(F).all(axis=1))}
        for m in models:
            X, x, ok = design[m]
            if not (np.isfinite(x).all() and ok.sum() > X.shape[1]):
                raise SystemExit(f"{m} target {T.date()}: design undefined")
            row = {"target_month": str(T.date()), "issue_date": str(I.date()), "L": str(L.date()), "model": m,
                   "n_train": int(ok.sum()), "ols_refit": math.exp(R._ols(X[ok], yt[ok], x))}
            for lab, tau in taus:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    beta = QuantReg(yt[ok], X[ok]).fit(q=tau, max_iter=max_iter).params
                lv = math.exp(float(x @ beta))
                levels[(m, lab)][T] = lv
                row[f"level_{lab}"] = lv
                row[f"warnings_{lab}"] = len(w)
            rows.append(row)
    return levels, pd.DataFrame(rows)


def first_known_demand(months: list, known, issue_day: int) -> dict:
    """Diagnostic: the demand of each order-level month as known at the first order date on or after its publication
    (the value the adaptive update uses); months not published by the last order date are left out."""
    dates = [pd.Timestamp(year=M.year, month=M.month, day=issue_day, tz="UTC") for M in months[:-1]]
    out = {}
    for m in months[1:]:
        for I in dates:
            v = known(m, I)
            if v is not None:
                out[m] = v
                break
    return out


# ------------------------------------------------------------------------------------------------ simulation
class LevelPolicy:
    """Order up to a level fixed in advance from information at the order date (info['forecast']['level'])."""
    name = "level"

    def decide(self, state, info):
        return S.Orders(np.maximum(np.array([info["forecast"]["level"]]) - state.position(), 0.0))


def level_recs(levels_by_target: dict, months: list) -> dict:
    """{t: record} for the decision at t (order for months[t + 1]); None for the last month (arrives after the horizon)."""
    out = {}
    for t in range(len(months)):
        tg = months[t + 1] if t + 1 < len(months) else None
        out[t] = None if tg is None else {"level": float(levels_by_target[tg]), "history": None}
    return out


def _rows(rows: pd.DataFrame, months: list, levels_by_target: dict, alpha_by_target: dict | None, **tag) -> pd.DataFrame:
    lv = [levels_by_target.get(m, math.nan) for m in months]
    out = rows.assign(**tag, order_level=lv,
                      alpha=[(alpha_by_target or {}).get(m, math.nan) for m in months])
    out["covered"] = np.where(np.isfinite(out.order_level), (out.demand <= out.order_level).map({True: "yes", False: "no"}), "")
    return out


def simulate_all(P: dict, fc: pd.DataFrame, tvint: pd.DataFrame, final_y: pd.Series, months: list,
                 qr: dict | None) -> dict:
    cal = R.release_calendar(tvint, True)
    models = list(P["sources"])
    issue_day, k = int(P["issue_day"]), int(P["k"])
    demand = final_y.reindex(months).to_numpy(float)
    if not np.isfinite(demand).all():
        raise SystemExit("demand missing inside the simulated months")
    band, aud_band = C.build_records(fc, tvint, cal, months, 1, [k], int(P["band_pool"]), issue_day, models)
    full, aud_full = C.build_records(fc, tvint, cal, months, 1, [k], 10 ** 9, issue_day, models)
    prm = S.Params(holding_cost=float(P["holding_cost"]), shortage_cost=float(P["holding_cost"]) * float(P["shortage_to_holding"]),
                   order_cost=float(P["order_cost"]), lead_time=1, review_period=int(P["review_period"]),
                   pack_size=int(P["pack_size"]), min_order=int(P["min_order"]), backlog=bool(P["backlog"]))
    on0 = C.start_stock(final_y, months[0], int(P["start_stock_trail"]), prm.window)
    known = known_fn(tvint, cal)
    A = P["adaptive"]
    monthly, alog, cons = [], [], []
    tg_of = {t: months[t + 1] for t in range(len(months) - 1)}
    first_known = first_known_demand(months, known, issue_day)

    def keep(res, rows, lv, al, **tag):
        cons.append(float(abs(on0 + res.received[0] - res.filled[0] - res.on_hand_end[0])))
        r = _rows(rows, months, lv, al, **tag)
        r["demand_first_known"] = [first_known.get(m, math.nan) for m in months]
        ok = np.isfinite(r.order_level) & np.isfinite(r.demand_first_known)
        r["covered_first_known"] = np.where(ok, np.where(r.demand_first_known <= r.order_level, "yes", "no"), "")
        monthly.append(r)

    future = np.concatenate([demand, np.zeros(prm.window + 1)])[None, :]
    res, rows = C.run_one(demand, None, S.Oracle(prm, future), prm, on0, months)
    keep(res, rows, {}, None, source="perfect_foresight", method="perfect_foresight", target="-", tau=math.nan)
    for lab, tau in taus_of(P):
        for m in models:
            # band (section 15.7 as run)
            res, rows = C.run_one(demand, band[m], S.QuantilePolicy(prm, tau), prm, on0, months)
            lv = {tg_of[t]: float(S.window_quantile(r, 1, tau)[0]) for t, r in band[m].items() if r is not None}
            keep(res, rows, lv, None, source=m, method="band", target=lab, tau=tau)
            # adaptive calibration
            ad, log = adaptive_levels(items_from_records(full[m], months, issue_day), known, tau, float(A["gamma"]),
                                      tuple(A["alpha_bounds"]), int(A["min_errors"]))
            lv = {tg_of[t]: v["level"] for t, v in ad.items()}
            al = {tg_of[t]: v["alpha"] for t, v in ad.items()}
            res, rows = C.run_one(demand, level_recs(lv, months), LevelPolicy(), prm, on0, months)
            keep(res, rows, lv, al, source=m, method="adaptive", target=lab, tau=tau)
            alog += [{**x, "source": m, "target": lab} for x in log]
            # direct quantile regression
            if qr is not None and (m, lab) in qr:
                lv = {tg: qr[(m, lab)][tg] for tg in tg_of.values()}
                res, rows = C.run_one(demand, level_recs(lv, months), LevelPolicy(), prm, on0, months)
                keep(res, rows, lv, None, source=m, method="qr", target=lab, tau=tau)
    pool = {"band": [int(aud_band[aud_band.status == "order"].pool.iloc[i]) for i in (0, -1)],
            "adaptive_all_errors": [int(aud_full[aud_full.status == "order"].pool.iloc[i]) for i in (0, -1)]}
    return {"monthly": pd.concat(monthly, ignore_index=True), "alpha_log": pd.DataFrame(alog), "start_stock": on0,
            "max_conservation_error": max(cons), "pool_first_last": pool}


# ------------------------------------------------------------------------------------------------ readings
def metrics(monthly: pd.DataFrame, shock) -> pd.DataFrame:
    rows = []
    for reg, g in C.regimes(monthly, shock):
        for (src, meth, lab), x in g.groupby(["source", "method", "target"], sort=True):
            d = float(x.demand.sum())
            cov = x[x.covered != ""]
            rows.append({"regime": reg, "source": src, "method": meth, "target": lab, "tau": float(x.tau.iloc[0]),
                         "months": len(x), "coverage_months": len(cov),
                         "coverage": float((cov.covered == "yes").mean()) if len(cov) else math.nan,
                         "coverage_first_known_months": int((x.covered_first_known != "").sum()),
                         "coverage_first_known": float((x.covered_first_known[x.covered_first_known != ""] == "yes").mean())
                         if (x.covered_first_known != "").any() else math.nan,
                         "fill_rate": float((x.demand - x.lost_units).sum() / d) if d else math.nan,
                         "mean_on_hand": float(x.on_hand.mean()), "lost_units": float(x.lost_units.sum()),
                         "mean_holding_cost": float(x.holding_cost.mean()), "mean_shortage_cost": float(x.shortage_cost.mean()),
                         "mean_total_cost": float(x.total_cost.mean()), "months_with_shortage": int((x.lost_units > 1e-9).sum()),
                         "mean_alpha": float(x.alpha.mean()) if x.alpha.notna().any() else math.nan})
    return pd.DataFrame(rows)


def matched_stock(met: pd.DataFrame, fill: float) -> pd.DataFrame:
    """Mean on-hand at fill rate `fill` by linear interpolation between neighbouring targets (sorted by tau), first
    crossing; 'not reached' when `fill` lies outside the source's range over the targets."""
    rows = []
    g0 = met[(met.regime == "all") & (met.method != "perfect_foresight")]
    for (src, meth), g in g0.groupby(["source", "method"], sort=True):
        g = g.sort_values("tau")
        fr, st = g.fill_rate.to_numpy(float), g.mean_on_hand.to_numpy(float)
        mono = bool(np.all(np.diff(fr) >= 0) and np.all(np.diff(st) >= 0))
        val, seg = math.nan, None
        for i in range(len(fr) - 1):
            a, b = fr[i], fr[i + 1]
            if min(a, b) <= fill <= max(a, b) and a != b:
                val = float(st[i] + (fill - a) / (b - a) * (st[i + 1] - st[i]))
                seg = f"{g.target.iloc[i]}..{g.target.iloc[i + 1]}"
                break
            if a == b == fill:
                val, seg = float(st[i]), g.target.iloc[i]
                break
        rows.append({"source": src, "method": meth, "fill_target": fill, "stock_at_fill": val,
                     "status": "interpolated" if seg else "not reached", "segment": seg, "fill_min": float(fr.min()),
                     "fill_max": float(fr.max()), "monotone_in_tau": mono})
    return pd.DataFrame(rows)


def comparisons(monthly: pd.DataFrame, P: dict, label: str) -> pd.DataFrame:
    """At the target `label`: M1 against ETS and against M0, per method, in percent with the bootstrap interval of the
    mean difference divided by the comparator's mean. For qr, ETS has no quantile regression: its comparator is ETS
    under adaptive calibration."""
    shock, boot, lags = P["shock_window"], P["bootstrap"], int(P["dm_lags"])
    g = monthly[monthly.target == label]
    plans = [("adaptive", ("M1", "adaptive"), ("ets", "adaptive")), ("adaptive", ("M1", "adaptive"), ("M0", "adaptive")),
             ("qr", ("M1", "qr"), ("ets", "adaptive")), ("qr", ("M1", "qr"), ("M0", "qr")),
             ("band", ("M1", "band"), ("ets", "band")), ("band", ("M1", "band"), ("M0", "band"))]
    rows = []
    for reg, sub in C.regimes(g, shock):
        for meth, a, b in plans:
            x = pd.concat([sub[(sub.source == a[0]) & (sub.method == a[1])].assign(source="A_"),
                           sub[(sub.source == b[0]) & (sub.method == b[1])].assign(source="B_")])
            if x.empty:
                continue
            c = C.compare(x, "A_", "B_", lags, boot)
            rows.append({"target": label, "regime": reg, "method": meth, "a": f"{a[0]}/{a[1]}", "b": f"{b[0]}/{b[1]}",
                         **{k: v for k, v in c.items() if k not in ("a", "b")},
                         "pct_ci_lo": 100.0 * c["ci_lo"] / c["mean_b"], "pct_ci_hi": 100.0 * c["ci_hi"] / c["mean_b"]})
    return pd.DataFrame(rows)


def checks(met: pd.DataFrame, P: dict, ref: pd.DataFrame, label: str) -> dict:
    a = met[met.regime == "all"]
    out = {}
    band = a[(a.method == "band") & (a.target == label)].set_index("source").mean_total_cost
    r = ref[(ref.policy == "quantile") & (ref.lead_time == 1) & (ref.shortage_to_holding == float(P["shortage_to_holding"]))
            & (ref.regime == "all")].set_index("source").mean_total_cost
    out["reproduce_15_7"] = {s: {"this_run": float(band[s]), "run_15_7": float(r[s]), "equal": bool(band[s] == r[s])} for s in band.index}
    out["reproduce_15_7"]["perfect_foresight"] = {"this_run": float(a[a.method == "perfect_foresight"].mean_total_cost.iloc[0]),
                                                  "run_15_7": float(r["perfect_foresight"])}
    pf = float(a[a.method == "perfect_foresight"].mean_total_cost.iloc[0])
    out["perfect_foresight_lowest"] = bool(pf < a[a.method != "perfect_foresight"].mean_total_cost.min())
    ad = a[a.method == "adaptive"]
    out["adaptive_coverage_minus_tau"] = {f"{s}|{t}": float(x.coverage.iloc[0] - x.tau.iloc[0]) for (s, t), x in ad.groupby(["source", "target"])}
    out["adaptive_max_abs_coverage_gap"] = float(max(abs(v) for v in out["adaptive_coverage_minus_tau"].values()))
    mono = {}
    for (s, m), g in a[a.method != "perfect_foresight"].groupby(["source", "method"]):
        g = g.sort_values("tau")
        mono[f"{s}|{m}"] = {"stock_non_decreasing": bool(np.all(np.diff(g.mean_on_hand) >= 0)),
                            "fill_non_decreasing": bool(np.all(np.diff(g.fill_rate) >= 0)),
                            "equal_neighbours": [f"{g.target.iloc[i]}={g.target.iloc[i + 1]}" for i in range(len(g) - 1)
                                                 if g.mean_on_hand.iloc[i] == g.mean_on_hand.iloc[i + 1]]}
    out["monotone_in_tau"] = mono
    return out


# ------------------------------------------------------------------------------------------------ run
def run(cfg: dict, out: Path | None = None) -> Path:
    from . import rq1_early_data as E
    from . import rq1_sources as SRC
    from .datasets import data_dir
    from .iowa_ops import write_manifest
    t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    P = cfg["params"]
    resolved = {"name": cfg["name"], "kind": cfg["kind"], "protocol": cfg["protocol"], "seed": cfg["seed"], "params": P}
    root = data_dir()
    out = Path(out) if out else root / "runs" / f"{cfg['name']}-{hashlib.sha256(C._canon(resolved).encode()).hexdigest()[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    run_dir = root / P["forecast_run"]
    fc = C.load_issued(run_dir, P["forecast_file_sha256"], P["pair"])
    tv, inputs = SRC.load({"name": P["target_source"]})
    tvint = tv[tv.indicator_id == P["target"]].reset_index(drop=True)
    final_y = RD.latest(tvint).set_index("period")["value"].sort_index()
    chk = fc.drop_duplicates("target_month").set_index("target_month")["actual"]
    if not np.allclose(chk.to_numpy(float), final_y.reindex(chk.index).to_numpy(float)):
        raise SystemExit("forecasts_dev.csv `actual` is not the latest target vintage")
    sig, sig_inputs = E.load_signal(P["qr"]["signal"])
    months = list(pd.date_range(*P["sim_months"], freq="MS"))
    cal = R.release_calendar(tvint, True)
    taus = taus_of(P)
    qr, qr_tab = qr_levels(tvint, sig, cal, months[1:], taus, int(P["k"]), int(P["issue_day"]), bool(P["qr"]["weekly"]),
                           P["qr"]["train_start"], tuple(P["qr"]["models"]), int(P["qr"]["max_iter"]))
    iss = fc[fc.k == int(P["k"])].set_index(["model", "target_month"]).forecast
    qr_tab["issued_forecast"] = [float(iss[(r.model, pd.Timestamp(r.target_month))]) for r in qr_tab.itertuples()]
    qr_tab["ols_refit_rel_diff"] = (qr_tab.ols_refit / qr_tab.issued_forecast - 1.0).abs()
    G = simulate_all(P, fc, tvint, final_y, months, qr)
    mon = G["monthly"]
    met = metrics(mon, P["shock_window"])
    label = taus_of(P)[-1][0]
    matched = matched_stock(met, float(P["matched_fill_rate"]))
    comp = comparisons(mon, P, label)
    ref_dir = root / P["reference_cost_run"]
    ref = pd.read_csv(ref_dir / "metrics.csv")
    chks = checks(met, P, ref, label)
    cols = ["month", "source", "method", "target", "tau", "order_level", "demand", "covered", "alpha", "order", "received",
            "on_hand", "lost_units", "holding_cost", "shortage_cost", "total_cost", "demand_first_known", "covered_first_known"]
    pf = mon[mon.method == "perfect_foresight"]
    rv = pf[np.isfinite(pf.demand_first_known)].assign(year=lambda d: d.month.str[:4],
                                                      log_rev=lambda d: np.log(d.demand / d.demand_first_known))
    rev = rv.groupby("year").log_rev.agg(["count", "mean", "min", "max"]).reset_index()
    rev = pd.concat([rev, pd.DataFrame([{"year": "all", "count": len(rv), "mean": rv.log_rev.mean(), "min": rv.log_rev.min(),
                                         "max": rv.log_rev.max()}])], ignore_index=True)
    rev.to_csv(out / "revision_by_year.csv", index=False)
    mon[cols].sort_values(["method", "source", "tau", "month"], kind="mergesort").to_csv(out / "monthly.csv", index=False)
    met.to_csv(out / "metrics.csv", index=False)
    matched.to_csv(out / "matched_fill.csv", index=False)
    comp.to_csv(out / "comparison_10_11.csv", index=False)
    G["alpha_log"].to_csv(out / "alpha_updates.csv", index=False)
    qr_tab.to_csv(out / "qr_fits.csv", index=False)
    wcols = [c for c in qr_tab.columns if c.startswith("warnings_")]
    summary = {"caveat": CAVEAT, "status": "exploratory follow-up (PROTOCOL 15.8); no pass or fail verdict; the 15.7 verdict stands",
               "simulated_months": [str(months[0].date()), str(months[-1].date()), len(months)],
               "order_level_months": [str(months[1].date()), str(months[-1].date()), len(months) - 1],
               "targets": {lab: tau for lab, tau in taus}, "starting_stock": G["start_stock"],
               "max_conservation_error_units": G["max_conservation_error"], "error_pool_first_last": G["pool_first_last"],
               "qr_solver": "statsmodels QuantReg (IRLS), max_iter %d" % int(P["qr"]["max_iter"]),
               "qr_warnings_total": int(qr_tab[wcols].to_numpy().sum()),
               "qr_ols_refit_max_rel_diff_vs_issued": float(qr_tab.ols_refit_rel_diff.max()),
               "qr_train_rows_first_last": {m: [int(g.n_train.iloc[0]), int(g.n_train.iloc[-1])] for m, g in qr_tab.groupby("model")},
               "alpha_updates": int(len(G["alpha_log"])), "checks": chks,
               "forecast_run": str(run_dir), "forecast_file_sha256": P["forecast_file_sha256"], "reference_cost_run": str(ref_dir)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    outputs = ["monthly.csv", "metrics.csv", "matched_fill.csv", "comparison_10_11.csv", "alpha_updates.csv", "qr_fits.csv",
               "revision_by_year.csv",
               "summary.json", "resolved_config.json"]
    ins = [Path(p) for p in inputs] + [Path(p) for p in sig_inputs] \
        + [run_dir / "forecasts_dev.csv", run_dir / "manifest.json", ref_dir / "metrics.csv", ref_dir / "manifest.json"]
    write_manifest(out, cfg["name"], resolved, ins, outputs, started, t0, {"status": summary["status"]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.rq1_early_cost2")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config", type=Path)
    r.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = run(json.loads(a.config.read_text()), a.out)
    print(f"output {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
