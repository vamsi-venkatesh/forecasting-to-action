"""The monthly leading-indicator test of the outside-factors step (PROTOCOL_IOWA_OPS.md addition D12 point 2).

Report only: it changes no forecast. It runs when the installation's factor folder holds monthly tables. The customer's
weekly file is summed to calendar months by the week's start date (the whole file, and each top-level group when the
file has one: the group column of the value columns); a month counts when the file has a later week, and it is known
when the last of its weeks is published. A series needs at least MIN_MONTHS months.

Method (D11 Part B, bounded): one LASSO per series and horizon h in 1, 3, 6 (scale/leading.py) on the year-on-year log
change, with ("L+I") and without ("L") the indicators of every monthly table at leads h to 12, refitted at each origin;
the last 12 complete months are the targets (origin = target - h; the forecast is made when month t is known, and reads
indicator rows available by then). Controls: 3 placebo sets (every indicator a random walk with the step size and the
availability dates of the real series, scale/factors.monthly_placebo, seeds 1 to 3). Loss: absolute error divided by the
mean absolute 12-month change up to the origin (MASE). Verdict per series: "leading indicators found" when (a) L+I has a
lower pooled error than L and at one horizon or more its paired difference has a Holm-adjusted DM-HLN p below 0.05 with a
block-bootstrap interval below zero, and (b) L+I is below every placebo set; else "tested, none found". "no data" (no
monthly table, or too few months) and "not tested: time limit" as in D10. No causal statement.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd

from . import leading as LG

HORIZONS = (1, 3, 6)
TARGETS = 12
PLACEBO_SEEDS = (1, 2, 3)
MIN_MONTHS = 60
FOUND, NONE, NO_DATA, TIME_LIMIT = "leading indicators found", "tested, none found", "no data", "not tested: time limit"
VERDICTS = (FOUND, NONE, NO_DATA, TIME_LIMIT)
SENTENCE = ("The monthly test compares the forecast error of monthly sums with and without the published leading "
            "indicators on the last 12 months. It changes no forecast and makes no causal statement.")


def monthly_series(frame: pd.DataFrame, groups: dict | None) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """frame: unique_id, ds (week start), y, available_at (published, not imputed rows). Returns per series name
    ('all' and 'group:<g>') the monthly sums and, per month, the moment it is known (latest available_at of its weeks).
    The last month of the file is left out (a later week shows that a month is complete)."""
    f = frame.dropna(subset=["y", "available_at"]).copy()
    f["m"] = pd.to_datetime(f.ds).dt.to_period("M").dt.to_timestamp()
    last = f.m.max()
    f = f[f.m < last]
    out, known = {}, {}
    parts = [("all", f)]
    if groups:
        g = f.unique_id.map(groups)
        parts += [(f"group:{k}", f[g == k]) for k in sorted(set(g.dropna()))]
    for name, x in parts:
        if x.empty:
            continue
        s = x.groupby("m").y.sum()
        idx = pd.date_range(s.index.min(), s.index.max(), freq="MS")
        out[name] = s.reindex(idx).fillna(0.0)
        known[name] = pd.to_datetime(x.groupby("m").available_at.max(), utc=True).reindex(idx)
    return out, known


def _slots(vint, months, known, ids, kd) -> np.ndarray:
    a = np.full((len(months), len(ids), LG.NSLOT), np.nan)
    for i, (t, c) in enumerate(zip(months, known)):
        if pd.notna(c):
            a[i] = LG.indicator_slots(vint, t, ids, kd, c)[0]
    return a


def test_series(y: pd.Series, known: pd.Series, sets: dict[str, pd.DataFrame], ids: list[str], kd: dict) -> dict:
    """One series: forecasts of every variant at the last TARGETS months and horizons, losses and the verdict."""
    from .factors import ALPHA, N_BOOT, SEED, holm, overlap_lags, paired
    months = pd.DatetimeIndex(y.index)
    v = y.to_numpy(float)
    z = LG.zseries(np.where(v > 0, v, np.nan))
    tens = {k: _slots(t, months, known, ids, kd) for k, t in sets.items()}
    n = len(months)
    targets = list(range(n - TARGETS, n))
    rows, kept = [], []
    for h in HORIZONS:
        m = np.ones(n, bool)
        for a in tens.values():
            m &= np.isfinite(a[:, :, : 13 - h]).all(axis=(1, 2))
        m &= np.arange(n) >= 12 + LG.NLAG - 1
        lag_ok = np.array([i >= LG.NLAG - 1 and np.isfinite(z[i - LG.NLAG + 1: i + 1]).all() for i in range(n)])
        m &= lag_ok                                      # a month with zero sales has no year-on-year change
        valid = m & np.isfinite(np.r_[z[h:], np.full(h, np.nan)])
        for L in targets:
            t = L - h
            if t < 0 or not m[t]:
                continue
            tr = np.flatnonzero(valid[: t - h + 1])
            if len(tr) < 2 * LG.FOLDS:
                continue
            if not np.isfinite(v[L - 12]) or v[L - 12] <= 0:
                continue
            d12 = np.abs(v[12: t + 1] - v[: t + 1 - 12])
            scale = float(d12.mean()) if len(d12) else math.nan
            for name in ["L"] + list(tens):
                sl = None if name == "L" else tens[name]
                pred, coef, alpha, _ = LG.lasso_fit(LG.design(tr, h, z, sl, months[0].month), z[tr + h])
                zt = float(pred(LG.design(np.array([t]), h, z, sl, months[0].month))[0])
                yhat = float(v[L - 12] * math.exp(zt))
                rows.append({"variant": name, "horizon": h, "origin": str(months[t].date()), "target": str(months[L].date()),
                             "y": float(v[L]), "yhat": yhat, "loss": abs(yhat - v[L]) / scale if scale > 0 else math.nan})
                if name == "L+I":
                    cols = LG.columns(h, ids)
                    for c in np.flatnonzero(coef[23:] != 0):
                        ind, lead = cols[23 + c].rsplit("|lead", 1)
                        kept.append((ind, int(lead)))
    f = pd.DataFrame(rows)
    if f.empty:
        return {"verdict": NO_DATA, "problem": "no target month with enough history and indicator rows"}
    w = f.pivot_table(index=["origin", "horizon"], columns="variant", values="loss", aggfunc="first").dropna().reset_index()
    if w.empty or "L+I" not in w:
        return {"verdict": NO_DATA, "problem": "no common points"}
    w["series"] = "s"
    pe = {c: float(w[c].mean()) for c in w.columns if c not in ("origin", "horizon", "series")}
    by = [paired(w, "L+I", "L", h, overlap_lags(h, 1), N_BOOT, SEED + i) for i, h in enumerate(HORIZONS) if (w.horizon == h).any()]
    hp = holm([r["dm_p"] for r in by])
    for r, p in zip(by, hp):
        r["holm_p"] = None if not math.isfinite(p) else float(p)
        r["condition_a"] = bool(math.isfinite(p) and p < ALPHA and math.isfinite(r["ci_hi"]) and r["ci_hi"] < 0)
        r.update({k: (None if isinstance(x, float) and not math.isfinite(x) else x) for k, x in r.items()})
    pl = {k: pe[k] for k in pe if k.startswith("placebo")}
    ca = pe["L+I"] < pe["L"] and any(r["condition_a"] for r in by)
    cb = all(pe["L+I"] < x for x in pl.values())
    kc = pd.Series([f"{i}|{l}" for i, l in kept]).value_counts() if kept else pd.Series(dtype=int)
    fits = int((f.variant == "L+I").sum())
    inds = {}
    for key, cnt in kc.items():
        ind, lead = key.rsplit("|", 1)
        inds.setdefault(ind, {"fits": 0, "leads": {}})
        inds[ind]["leads"][lead] = int(cnt)
    for ind in inds:
        inds[ind]["fits"] = int(sum(inds[ind]["leads"].values()))
    return {"verdict": FOUND if ca and cb else NONE, "error_with": pe["L+I"], "error_without": pe["L"], "placebos": pl,
            "condition_a": bool(ca), "condition_b": bool(cb), "by_horizon": by, "points": int(len(w)), "fits_with_indicators": fits,
            "indicators_kept": dict(sorted(inds.items(), key=lambda kv: -kv[1]["fits"])) if ca and cb else {},
            "indicators_kept_any": dict(sorted(inds.items(), key=lambda kv: -kv[1]["fits"])[:10])}


def run(frame: pd.DataFrame, groups: dict | None, tables: list[dict], seconds_left: float) -> dict:
    """The block of the record. `tables`: the folder entries with frequency monthly and a usable table."""
    from .factors import monthly_placebo
    t0 = time.perf_counter()
    base = {"method": "LASSO with and without leading indicators (D11 Part B, bounded: horizons 1, 3, 6; last 12 months; "
                      "3 placebo sets; at least 60 months)", "horizons": list(HORIZONS), "targets": TARGETS,
            "placebo_seeds": list(PLACEBO_SEEDS), "min_months": MIN_MONTHS, "sentence": SENTENCE, "changes_forecast": False}
    if not tables:
        return {**base, "status": "no monthly table", "series": [], "tables": [], "seconds": 0.0}
    vint = pd.concat([e["table"].assign(indicator_id=e["id"] + ":" + e["table"].indicator_id) for e in tables], ignore_index=True)
    vint = vint[["indicator_id", "period", "value", "available_at"]]
    ids = sorted(vint.indicator_id.unique())
    kd = LG.kinds(vint)
    sets = {"L+I": vint, **{f"placebo{s}": monthly_placebo(vint, s) for s in PLACEBO_SEEDS}}
    ys, known = monthly_series(frame, groups)
    out, longest, stopped = [], 0.0, False
    for name in ys:
        y = ys[name]
        rec = {"series": name, "months": int(len(y)), "first_month": str(y.index.min().date()), "last_month": str(y.index.max().date())}
        if len(y) < MIN_MONTHS:
            out.append({**rec, "verdict": NO_DATA, "problem": f"fewer than {MIN_MONTHS} complete months"})
            continue
        used = time.perf_counter() - t0
        if stopped or used + longest > seconds_left:
            stopped = True
            out.append({**rec, "verdict": TIME_LIMIT})
            continue
        t1 = time.perf_counter()
        out.append({**rec, **test_series(y, known[name], sets, ids, kd), "seconds": round(time.perf_counter() - t1, 2)})
        longest = max(longest, time.perf_counter() - t1)
    return {**base, "status": "time limit reached" if stopped else "done", "tables": [e["id"] for e in tables],
            "indicators": len(ids), "series": out, "seconds": round(time.perf_counter() - t0, 2),
            "found": [s["series"] for s in out if s["verdict"] == FOUND]}
