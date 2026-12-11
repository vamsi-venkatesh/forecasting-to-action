#!/usr/bin/env python3
"""P6 final evaluation: the analyses FINAL_PLAN.md fixes in advance, computed from finished run directories only.

It never runs a model and never opens a reserved period: it reads the `comparisons.csv` / `forecasts.parquet` of a
development run and of its final run and writes small tables.

    python docs/forecast/thesis/final_analysis.py direction <dev run dir> <final run dir> <out.csv>
        Every comparison row of the final run joined to the same row (same pair, loss, horizon, level, regime, family,
        setting) of the development run: mean difference, interval, raw/BH/Holm p and verdict side by side, and
        `same_sign` (the sign of the mean difference A - B is the same in both; FINAL_PLAN.md section 6 rules use it).
    python docs/forecast/thesis/final_analysis.py series <final run dir> <A> <B> <out.csv>
        Exploratory (FINAL_PLAN.md section 5.1): per horizon, d_i = ae_s(A) - ae_s(B) per series at the run's origins
        (one origin in the RQ1 final runs, so one d per series); mean d, number of series with d < 0 / > 0, the
        two-sided Wilcoxon signed-rank p over series (zero differences dropped, scipy's exact / normal choice), and
        Benjamini-Hochberg over the run's horizons. Series share the same months, so these p-values ignore
        cross-sectional dependence and are optimistic; they are never a confirmatory result.
    python docs/forecast/thesis/final_analysis.py reference <dev run dir> <final run dir> <A> <B> <out.csv>
        FINAL_PLAN.md section 5.1 (the RQ1 decision rule): the development run's single-origin mean differences per
        horizon (5% / 50% / 95% quantiles, share > 0) and where the final run's mean difference falls among them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["model", "level", "horizon", "regime", "variant", "family", "shortage_to_holding", "lead_time", "a", "b", "loss"]
STATS = ["n", "origins", "series", "mean_a", "mean_b", "mean_diff", "ci_lo", "ci_hi", "dm_p", "dm_p_bh", "dm_p_holm",
         "verdict", "verdict_bh", "verdict_holm", "total_diff"]


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    m = int(ok.sum())
    if m:
        pv = p[ok]
        o = np.argsort(pv, kind="mergesort")
        r = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        a = np.empty(m)
        a[o] = np.minimum(r, 1.0)
        out[ok] = a
    return out


def direction(dev: Path, fin: Path) -> pd.DataFrame:
    d, f = pd.read_csv(Path(dev) / "comparisons.csv"), pd.read_csv(Path(fin) / "comparisons.csv")
    keys = [k for k in KEYS if k in f.columns and k in d.columns]
    for x in (d, f):
        for k in keys:
            x[k] = x[k].astype(str)
    stats = [s for s in STATS if s in f.columns]
    m = f[keys + stats].merge(d[keys + [s for s in stats if s in d.columns]], on=keys, how="left", suffixes=("_final", "_dev"))
    m["same_sign"] = np.where(m["mean_diff_dev"].notna() & m["mean_diff_final"].notna(),
                              np.sign(m["mean_diff_dev"]) == np.sign(m["mean_diff_final"]), np.nan)
    return m


def series(fin: Path, a: str, b: str) -> pd.DataFrame:
    from scipy import stats
    fc = pd.read_parquet(Path(fin) / "forecasts.parquet")
    fc = fc[fc.method.isin([a, b])].assign(ae_s=lambda x: (x.y - x.yhat).abs() / x.s_m)
    w = fc.pivot_table(index=["horizon", "series", "origin"], columns="method", values="ae_s", aggfunc="first").dropna()
    rows = []
    for h, g in w.groupby(level="horizon"):
        dd = (g[a] - g[b]).groupby(level="series").mean().to_numpy()
        nz = dd[dd != 0]
        p = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 6 else float("nan")
        rows.append({"horizon": int(h), "a": a, "b": b, "series": len(dd), "origins": int(g.index.get_level_values("origin").nunique()),
                     "mean_d": float(dd.mean()), "median_d": float(np.median(dd)), "series_a_lower": int((dd < 0).sum()),
                     "series_b_lower": int((dd > 0).sum()), "wilcoxon_p": p})
    out = pd.DataFrame(rows)
    out["wilcoxon_p_bh"] = _bh(out.wilcoxon_p.to_numpy())
    out["exploratory_reading"] = np.where(out.wilcoxon_p_bh <= 0.05, np.where(out.mean_d < 0, f"{a} lower", f"{b} lower"),
                                          "not distinguishable")
    return out


def _per_origin(run: Path, a: str, b: str) -> pd.DataFrame:
    fc = pd.read_parquet(Path(run) / "forecasts.parquet")
    fc = fc[fc.method.isin([a, b])].assign(ae_s=lambda x: (x.y - x.yhat).abs() / x.s_m)
    w = fc.pivot_table(index=["horizon", "origin", "series"], columns="method", values="ae_s", aggfunc="first").dropna()
    return (w[a] - w[b]).groupby(level=["horizon", "origin"]).mean().rename("d").reset_index()


def reference(dev: Path, fin: Path, a: str, b: str) -> pd.DataFrame:
    """FINAL_PLAN.md section 5.1: where the final run's single-origin mean difference falls among the development
    run's single-origin mean differences (each development origin's cross-series mean of d, same pair and horizon)."""
    d, f = _per_origin(dev, a, b), _per_origin(fin, a, b)
    rows = []
    for h, g in d.groupby("horizon"):
        v = g.d.to_numpy()
        fv = f[f.horizon == h].d.to_numpy()
        fm = float(fv.mean()) if len(fv) else float("nan")
        q05, q50, q95 = np.quantile(v, [0.05, 0.5, 0.95])
        rows.append({"horizon": int(h), "a": a, "b": b, "dev_origins": len(v), "dev_pooled_mean_d": float(v.mean()),
                     "dev_single_origin_q05": float(q05), "dev_single_origin_median": float(q50), "dev_single_origin_q95": float(q95),
                     "dev_share_origins_d_gt_0": float((v > 0).mean()), "final_origins": len(fv), "final_mean_d": fm,
                     "final_percentile_among_dev_origins": float((v <= fm).mean()) if len(fv) else float("nan"),
                     "final_inside_dev_5_95": bool(q05 <= fm <= q95) if len(fv) else False})
    return pd.DataFrame(rows)


def main(argv: list[str]) -> int:
    if len(argv) >= 6 and argv[0] == "reference":
        reference(Path(argv[1]), Path(argv[2]), argv[3], argv[4]).to_csv(argv[5], index=False, float_format="%.6g", lineterminator="\n")
    elif len(argv) >= 4 and argv[0] == "direction":
        direction(Path(argv[1]), Path(argv[2])).to_csv(argv[3], index=False, float_format="%.6g", lineterminator="\n")
    elif len(argv) >= 5 and argv[0] == "series":
        series(Path(argv[1]), argv[2], argv[3]).to_csv(argv[4], index=False, float_format="%.6g", lineterminator="\n")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
