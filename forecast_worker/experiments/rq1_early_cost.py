"""P10 decision leg for pair A (PROTOCOL.md section 15.7). Kind `rq1_early_cost`.

    python -m forecast_worker.experiments.rq1_early_cost run forecast_worker/experiments/configs/rq1_early_cost.json [--out DIR]

STATED SIMULATION INPUTS, NOT DATA: holding cost 1, shortage cost = ratio x holding, order cost 0, lead time, review
every month, pack 1, no minimum, lost sales and the starting stock are assumptions. Demand = the latest vintage of
`RSGASSN` (US gasoline stations, $ million per month), standing in for one fuel retailer's monthly demand.

Forecasts: read as issued from the section 15 run (`forecasts_dev.csv` of `rq1_early-a5fc20b6e0c6`), after
`harness.verify` of that run directory and a check of the file's sha256 against the config. No refit, no new model.

Timing (section 15.7). Simulation period t = month M (t = 0 is the first simulated month). The simulator's decision
at the end of period t is the order placed on the issue date I = day 8 of month M; it arrives at the start of M + L.
  L = 1: the window is month M + 1; forecast = the k = 2 forecast of M + 1 (issued on I).
  L = 2: the window is M + 1, M + 2; forecast path = (k = 2 forecast of M + 1, k = 3 forecast of M + 2), both issued on I.
Uncertainty: the forecast path plus each of the last `pool` own error paths (in logs) whose targets were all first
released by I (target <= L(I), the release calendar of rq1_early), each error measured against the target vintage
known at I: e = log V_I(target) - log forecast. For L = 2 an error path is the pair of errors of one earlier issue date.
A log error e on today's forecast f is the sample f * exp(e); it is handed to the unchanged simulator as the level error
f * (exp(e) - 1), so `window_quantile` sums the joint path and then takes the quantile.
The point policy's trailing standard deviation uses the target vintage known at I, months up to L(I).
A decision whose arrival falls after the last simulated month orders nothing (it cannot affect simulated cost).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import rq1_data as RD
from . import rq1_early as R
from . import significance as SG
from . import simulate as S

CAVEAT = ("STATED INPUTS, NOT DATA: costs, lead times and the starting stock are assumptions; the national series "
          "RSGASSN (latest vintage, US $ million per month) stands in for a fuel retailer's monthly demand.")


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=str)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _month(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return pd.Timestamp(t.year, t.month, 1)


# ------------------------------------------------------------------------------------------------ inputs
def load_issued(run_dir: Path, sha: str, pair: str) -> pd.DataFrame:
    """The section 15 forecasts as issued, after re-hashing the run directory against its manifest."""
    from .harness import verify
    problems = verify(run_dir)
    if problems:
        raise SystemExit(f"forecast run {run_dir} does not verify: {problems}")
    f = Path(run_dir) / "forecasts_dev.csv"
    if _sha(f) != sha:
        raise SystemExit(f"{f}: sha256 {_sha(f)} is not the configured {sha}")
    df = pd.read_csv(f)
    df = df[df.pair == pair].copy()
    df["target_month"] = pd.to_datetime(df.target_month)
    df["issue_date"] = pd.to_datetime(df.issue_date).dt.tz_localize("UTC")
    df["L"] = pd.to_datetime(df.L)
    return df


def lookup(fc: pd.DataFrame) -> dict:
    """(model, k, target_month) -> (forecast, issue_date)."""
    return {(r.model, int(r.k), r.target_month): (float(r.forecast), r.issue_date) for r in fc.itertuples()}


# ------------------------------------------------------------------------------------------------ records
def build_records(fc: pd.DataFrame, tvint: pd.DataFrame, cal: pd.Series, months: list, lead: int, ks: list, pool: int,
                  issue_day: int, models: list) -> tuple[dict, pd.DataFrame]:
    """Per model {t: {"path": (1, W), "errors": (n_err, 1, W)}} for every decision period t, plus an audit table.
    Uses only forecasts issued on I(t) for the path, and only forecasts issued on or before I(t) whose targets were
    first released by I(t) for the errors, measured against the vintage known at I(t)."""
    look = lookup(fc)
    T = len(months)
    recs = {m: {} for m in models}
    audit = []
    for t, M in enumerate(months):
        I = pd.Timestamp(year=M.year, month=M.month, day=issue_day, tz="UTC")
        targets = [M + pd.DateOffset(months=j + 1) for j in range(lead)]
        if t + lead >= T:                                   # arrives after the last simulated month: no order
            for m in models:
                recs[m][t] = None
            audit.append({"t": t, "month": str(M.date()), "issue_date": str(I.date()), "status": "arrives after horizon"})
            continue
        LI = R.latest_month(cal, I)
        V = R.target_view(tvint, I)
        for m in models:
            path = []
            for j, (k, Tg) in enumerate(zip(ks, targets)):
                f, iss = look[(m, k, Tg)]
                if iss != I:
                    raise SystemExit(f"{m} k={k} target {Tg.date()}: issued {iss}, expected {I}")
                path.append(f)
            # error paths: earlier issue dates I' (day `issue_day` of M'), targets M'+1.. all released by I
            errs, used = [], []
            Mp = M - pd.DateOffset(months=1)
            while len(errs) < pool:
                tg = [Mp + pd.DateOffset(months=j + 1) for j in range(lead)]
                if max(tg) > LI:
                    Mp -= pd.DateOffset(months=1)
                    continue
                keys = [(m, k, x) for k, x in zip(ks, tg)]
                if not all(key in look for key in keys):
                    break
                e = []
                for key in keys:
                    f0, iss0 = look[key]
                    if iss0 > I:
                        raise SystemExit(f"error forecast {key} issued after {I}")
                    e.append(math.log(float(V[key[2]])) - math.log(f0))
                errs.append(e)
                used.append(tg[-1])
                Mp -= pd.DateOffset(months=1)
            errs = np.array(errs[::-1], float)                 # oldest first
            p = np.array(path, float)
            lvl = p[None, :] * (np.exp(errs) - 1.0)            # (n_err, W) level errors on today's path
            recs[m][t] = {"path": p[None, :], "errors": lvl[:, None, :], "log_errors": errs,
                          "history": V[V.index <= LI].sort_index().to_numpy(float)[None, :]}
            if m == models[0]:
                audit.append({"t": t, "month": str(M.date()), "issue_date": str(I.date()), "L_at_issue": str(LI.date()),
                              "targets": ";".join(str(x.date()) for x in targets), "status": "order",
                              "pool": len(errs), "first_error_target": str(min(used).date()) if used else None,
                              "last_error_target": str(max(used).date()) if used else None})
    return recs, pd.DataFrame(audit)


class Info:
    """info_at(t) for the simulator: the record issued at period t only (forecast, error pool, vintage history)."""

    def __init__(self, recs: dict | None):
        self.recs = recs or {}

    def at(self, t: int) -> dict:
        r = self.recs.get(t)
        if r is None:
            return {"t": t, "forecast": None, "history": None}
        return {"t": t, "forecast": r, "history": r["history"]}


class Recorder:
    """Wraps a policy; R = 1 so decide runs every period: records end-of-period on-hand and cumulative costs, and
    orders nothing when the record says the arrival is after the horizon."""

    def __init__(self, base, T: int, lead: int):
        self.base, self.name, self.rows, self.T, self.lead = base, getattr(base, "name", "policy"), [], int(T), int(lead)

    def decide(self, state, info):
        self.rows.append((state.t, float(state.on_hand[0]), float(state.costs["holding"][0]), float(state.costs["shortage"][0])))
        if state.t + self.lead >= self.T:                    # arrives after the last simulated month
            return S.Orders(np.zeros(state.on_hand.shape))
        return self.base.decide(state, info)


def make_policy(name: str, prm: S.Params, P: dict, future=None):
    if name == "quantile":
        return S.QuantilePolicy(prm)
    if name == "point":
        return S.PointPolicy(prm, k=float(P["safety_k"]), trail=int(P["trail"]))
    if name == "oracle":
        return S.Oracle(prm, future)
    raise SystemExit(f"unknown policy {name}")


def run_one(demand: np.ndarray, recs: dict | None, policy, prm: S.Params, on0: float, months: list) -> tuple[S.Result, pd.DataFrame]:
    """One simulation; per-month rows (order placed in the month, received, on hand at the end, demand, lost units,
    holding, shortage, total cost)."""
    rec = Recorder(policy, len(months), prm.lead_time)
    res = S.simulate(np.asarray(demand, float)[None, :], rec, Info(recs).at, prm, np.array([float(on0)]))
    T = len(months)
    oh = np.array([r[1] for r in rec.rows])
    hold = np.diff(np.concatenate([[0.0], [r[2] for r in rec.rows]]))
    short = np.diff(np.concatenate([[0.0], [r[3] for r in rec.rows]]))
    order = np.zeros(T)
    for t, q in res.decisions:
        order[t] = float(q[0])
    recv = np.zeros(T)
    for t in range(T):
        if t - prm.lead_time >= 0:
            recv[t] = order[t - prm.lead_time]
    lost = short / prm.shortage_cost
    rows = pd.DataFrame({"month": [str(m.date()) for m in months], "order": order, "received": recv, "on_hand": oh,
                         "demand": demand, "lost_units": lost, "holding_cost": hold, "shortage_cost": short,
                         "total_cost": res.cycle_costs[:, 0]})
    if not np.allclose(rows.holding_cost + rows.shortage_cost, rows.total_cost, rtol=0, atol=1e-6):
        raise SystemExit("per-month holding + shortage != simulator cycle cost")
    return res, rows


def start_stock(final_y: pd.Series, first: pd.Timestamp, trail: int, W: int) -> float:
    """rq3.py's rule: ceil(mean of the `trail` periods ending at the first simulated period x window)."""
    idx = pd.date_range(first - pd.DateOffset(months=trail - 1), first, freq="MS")
    return float(math.ceil(float(final_y.reindex(idx).mean()) * W))


# ------------------------------------------------------------------------------------------------ comparisons
def compare(monthly: pd.DataFrame, a: str, b: str, lags: int, boot: dict) -> dict:
    w = monthly.pivot(index="month", columns="source", values="total_cost").sort_index()[[a, b]].dropna()
    d = (w[a] - w[b]).to_numpy(float)
    dm = SG.dm_hln(d, lags=lags)
    ci = SG.block_bootstrap_ci(d, int(boot["block"]), int(boot["n_boot"]), int(boot["seed"]))
    ma, mb = float(w[a].mean()), float(w[b].mean())
    return {"a": a, "b": b, "n": len(d), "mean_a": ma, "mean_b": mb, "mean_diff": float(d.mean()),
            "pct_diff": 100.0 * (ma - mb) / mb if mb else math.nan, "dm_stat": dm["stat"], "dm_p": dm["p"],
            "dm_variance": dm["variance"], "lags": lags, "ci_lo": ci["lo"], "ci_hi": ci["hi"], "block": ci["block"]}


def regimes(monthly: pd.DataFrame, shock) -> list:
    a, b = (str(pd.Timestamp(x).date()) for x in shock)
    return [("all", monthly), ("without_shock", monthly[(monthly.month < a) | (monthly.month > b)]),
            ("shock", monthly[(monthly.month >= a) & (monthly.month <= b)])]


def summarise(monthly: pd.DataFrame, tag: dict, shock) -> list:
    rows = []
    for reg, g in regimes(monthly, shock):
        for src, x in g.groupby("source", sort=True):
            d = float(x.demand.sum())
            rows.append({**tag, "regime": reg, "source": src, "months": len(x), "mean_total_cost": float(x.total_cost.mean()),
                         "mean_holding_cost": float(x.holding_cost.mean()), "mean_shortage_cost": float(x.shortage_cost.mean()),
                         "fill_rate": float((x.demand - x.lost_units).sum() / d) if d else math.nan,
                         "months_with_shortage": int((x.lost_units > 1e-9).sum()), "mean_on_hand": float(x.on_hand.mean()),
                         "lost_units": float(x.lost_units.sum()), "demand_units": d})
    return rows


# ------------------------------------------------------------------------------------------------ run
def simulate_grid(P: dict, fc: pd.DataFrame, tvint: pd.DataFrame, final_y: pd.Series, months: list) -> dict:
    cal = R.release_calendar(tvint, True)
    models = list(P["sources"])
    T = len(months)
    demand = final_y.reindex(months).to_numpy(float)
    if not np.isfinite(demand).all():
        raise SystemExit("demand missing inside the simulated months")
    recs, audits = {}, {}
    for L in sorted({int(x) for x in P["grid"]["lead_time"]}):
        recs[L], audits[L] = build_records(fc, tvint, cal, months, L, [int(k) for k in P["k_for_lead"][str(L)]],
                                           int(P["pool"]), int(P["issue_day"]), models)
    monthly, stocks, cons = [], {}, []
    for L in sorted(recs):
        for ratio in P["grid"]["shortage_to_holding"]:
            prm = S.Params(holding_cost=float(P["holding_cost"]), shortage_cost=float(P["holding_cost"]) * float(ratio),
                           order_cost=float(P["order_cost"]), lead_time=L, review_period=int(P["review_period"]),
                           pack_size=int(P["pack_size"]), min_order=int(P["min_order"]), backlog=bool(P["backlog"]))
            on0 = start_stock(final_y, months[0], int(P["start_stock_trail"]), prm.window)
            stocks[L] = on0
            future = np.concatenate([demand, np.zeros(prm.window + 1)])[None, :]   # never read: no order after the horizon
            runs = [("oracle", "oracle", None)] + [(pol, m, recs[L][m]) for pol in P["grid"]["policy"] for m in models]
            for pol, src, rc in runs:
                policy = make_policy(pol, prm, P, future)
                res, rows = run_one(demand, rc, policy, prm, on0, months)
                cons.append(float(abs(on0 + res.received[0] - res.filled[0] - res.on_hand_end[0])))
                setting = f"L{L}_r{ratio:g}"
                for p_tag in (P["grid"]["policy"] if pol == "oracle" else [pol]):
                    monthly.append(rows.assign(source="perfect_foresight" if pol == "oracle" else src, policy=pol if pol != "oracle" else p_tag,
                                               oracle=pol == "oracle", lead_time=L, shortage_to_holding=float(ratio), setting=setting))
    monthly = pd.concat(monthly, ignore_index=True)
    return {"monthly": monthly, "audits": audits, "stocks": stocks, "max_conservation_error": max(cons), "recs": recs}


def analyse(monthly: pd.DataFrame, P: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shock, boot, lags = P["shock_window"], P["bootstrap"], int(P["dm_lags"])
    base = P["base"]
    met, conf, expl = [], [], []
    for (pol, L, r), g in monthly.groupby(["policy", "lead_time", "shortage_to_holding"], sort=True):
        tag = {"policy": pol, "lead_time": int(L), "shortage_to_holding": float(r)}
        met += summarise(g, tag, shock)
        is_base = (pol, int(L), float(r)) == (base["policy"], int(base["lead_time"]), float(base["shortage_to_holding"]))
        for reg, sub in regimes(g, shock):
            for b in ("ets", "M0"):
                row = {**tag, "regime": reg, **compare(sub, "M1", b, lags, boot)}
                (conf if is_base and reg == "all" else expl).append(row)
    conf, expl = pd.DataFrame(conf), pd.DataFrame(expl)
    rej, adj = SG.holm(conf.dm_p.to_numpy(float), float(P["alpha"]))
    conf = conf.assign(dm_p_holm=adj, holm_reject=rej)
    conf["m1_lower_this_pair"] = conf.holm_reject & (conf.mean_diff < 0) & (conf.ci_hi < 0)
    verdict = "M1 lowers cost" if bool(conf.m1_lower_this_pair.all()) else "not shown that M1 lowers cost"
    conf["verdict_family"] = verdict
    rej, adj = SG.benjamini_hochberg(expl.dm_p.to_numpy(float), 0.05)
    expl = expl.assign(dm_p_bh=adj, bh_reject_exploratory=rej)
    return pd.DataFrame(met), conf, expl


def accuracy(fc: pd.DataFrame, months: list, P: dict) -> pd.DataFrame:
    """Forecast error of each source at the k used by the decision, on the target months the orders cover."""
    rows = []
    for L, ks in P["k_for_lead"].items():
        for j, k in enumerate(ks):
            g = fc[(fc.k == int(k)) & fc.model.isin(list(P["sources"]))]
            # decisions at t = 0 .. T-1-L; position j of the path targets month t + 1 + j
            tg = months[1 + j: len(months) - int(L) + 1 + j]
            g = g[g.target_month.isin(tg)]
            for m, x in g.groupby("model", sort=True):
                le = np.log(x.forecast) - np.log(x.actual)
                rows.append({"lead_time": int(L), "k": int(k), "source": m, "n": len(x), "mean_scaled_error": float(x.scaled_error.mean()),
                             "mape": float(x.ape.mean()), "mean_log_error": float(le.mean()), "sd_log_error": float(le.std(ddof=1))})
    return pd.DataFrame(rows)


def quantile_accuracy(recs: dict, demand: np.ndarray, P: dict) -> pd.DataFrame:
    """Diagnostic (as rq3.build_forecasts' accuracy_window): the order-up-to quantile of window demand at tau = p/(p+h)
    against the realised window demand, per lead time, ratio and source, over the decisions that place an order."""
    rows = []
    for L, R_ in recs.items():
        for ratio in P["grid"]["shortage_to_holding"]:
            tau = float(ratio) / (float(ratio) + 1.0)
            for m, rc in R_.items():
                q, y = [], []
                for t, r in sorted(rc.items()):
                    if r is None:
                        continue
                    q.append(float(S.window_quantile(r, L, tau)[0]))
                    y.append(float(demand[t + 1: t + 1 + L].sum()))
                q, y = np.array(q), np.array(y)
                pin = np.where(y >= q, tau * (y - q), (1 - tau) * (q - y))
                rows.append({"lead_time": int(L), "shortage_to_holding": float(ratio), "tau": tau, "source": m, "n": len(q),
                             "share_demand_le_quantile": float((y <= q).mean()), "mean_pinball_tau": float(pin.mean()),
                             "mean_quantile_minus_demand": float((q - y).mean())})
    return pd.DataFrame(rows)


def run(cfg: dict, out: Path | None = None) -> Path:
    from . import rq1_sources as SRC
    from .iowa_ops import write_manifest
    t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    P = cfg["params"]
    resolved = {"name": cfg["name"], "kind": cfg["kind"], "protocol": cfg["protocol"], "seed": cfg["seed"], "params": P}
    from .datasets import data_dir
    root = data_dir()
    out = Path(out) if out else root / "runs" / f"{cfg['name']}-{hashlib.sha256(_canon(resolved).encode()).hexdigest()[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    run_dir = root / P["forecast_run"]
    fc = load_issued(run_dir, P["forecast_file_sha256"], P["pair"])
    tv, inputs = SRC.load({"name": P["target_source"]})
    tvint = tv[tv.indicator_id == P["target"]].reset_index(drop=True)
    final_y = RD.latest(tvint).set_index("period")["value"].sort_index()
    # the issued file's `actual` must be the latest vintage
    chk = fc.drop_duplicates("target_month").set_index("target_month")["actual"]
    if not np.allclose(chk.to_numpy(float), final_y.reindex(chk.index).to_numpy(float)):
        raise SystemExit("forecasts_dev.csv `actual` is not the latest target vintage")
    months = list(pd.date_range(*P["sim_months"], freq="MS"))
    G = simulate_grid(P, fc, tvint, final_y, months)
    met, conf, expl = analyse(G["monthly"], P)
    acc = accuracy(fc, months, P)
    cols = ["setting", "policy", "lead_time", "shortage_to_holding", "source", "oracle", "month", "order", "received",
            "on_hand", "demand", "lost_units", "holding_cost", "shortage_cost", "total_cost"]
    G["monthly"][cols].sort_values(["policy", "lead_time", "shortage_to_holding", "source", "month"], kind="mergesort").to_csv(out / "monthly.csv", index=False)
    met.to_csv(out / "metrics.csv", index=False)
    conf.to_csv(out / "confirmatory.csv", index=False)
    expl.to_csv(out / "exploratory.csv", index=False)
    acc.to_csv(out / "accuracy.csv", index=False)
    quantile_accuracy(G["recs"], final_y.reindex(months).to_numpy(float), P).to_csv(out / "quantile_accuracy.csv", index=False)
    aud = pd.concat([a.assign(lead_time=L) for L, a in G["audits"].items()], ignore_index=True)
    aud.to_csv(out / "decision_audit.csv", index=False)
    summary = {"caveat": CAVEAT, "simulated_months": [str(months[0].date()), str(months[-1].date()), len(months)],
               "starting_stock": {f"L{L}": v for L, v in G["stocks"].items()},
               "starting_stock_rule": f"rq3.py: ceil(mean of the latest-vintage demand of the {P['start_stock_trail']} months ending at the first simulated month {months[0].date()} x window W = L), the same for every source",
               "max_conservation_error_units": G["max_conservation_error"],
               "orders_from_forecasts": {f"L{L}": int((a.status == "order").sum()) for L, a in G["audits"].items()},
               "pool_size_first_last": {f"L{L}": [int(a[a.status == "order"].pool.iloc[0]), int(a[a.status == "order"].pool.iloc[-1])] for L, a in G["audits"].items()},
               "verdict": conf.verdict_family.iloc[0],
               "forecast_run": str(run_dir), "forecast_file_sha256": P["forecast_file_sha256"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str) + "\n")
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    outputs = ["monthly.csv", "metrics.csv", "confirmatory.csv", "exploratory.csv", "accuracy.csv", "quantile_accuracy.csv", "decision_audit.csv",
               "summary.json", "resolved_config.json"]
    ins = [Path(p) for p in inputs] + [run_dir / "forecasts_dev.csv", run_dir / "manifest.json"]
    write_manifest(out, cfg["name"], resolved, ins, outputs, started, t0, {"verdict": summary["verdict"]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.rq1_early_cost")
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
