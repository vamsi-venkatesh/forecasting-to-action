"""Paired comparisons for the thesis (PROTOCOL.md §6): Diebold-Mariano with the Harvey-Leybourne-Newbold correction,
a moving-block bootstrap of the mean paired loss difference, and Benjamini-Hochberg / Holm control.

Convention everywhere: d = loss(A) - loss(B); a NEGATIVE mean means A has the lower loss.

Rule used for every "A is better than B" sentence in the P1 results (`verdict`):
  "A better" / "B better" only when the moving-block bootstrap 95% interval of the mean difference excludes 0 AND
  the pooled DM-HLN test is rejected after Benjamini-Hochberg control (q = 0.05) across the comparison family;
  otherwise "not distinguishable".
Pooled test = DM-HLN on the cross-sectional mean d_t over series at each origin t, so dependence between series at
the same origin (shared conditions) is absorbed into d_t, and overlap between origins (h-step errors from origins
closer than h apart) is handled by the HAC variance with `lags` autocovariances.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def overlap_lags(h: int, spacing: int = 1) -> int:
    """Number of autocovariances to keep: errors from origins `spacing` apart at horizon h share ceil(h/spacing)-1
    neighbours (MA(h-1) for spacing 1)."""
    return max(int(math.ceil(h / max(spacing, 1))) - 1, 0)


def dm_hln(d, lags: int) -> dict:
    """Diebold & Mariano (1995) on a time-ordered loss-difference series d_1..d_T, long-run variance
    gamma_0 + 2 sum_{k=1..lags} gamma_k (rectangular kernel, as DM's h-1 truncation), Harvey, Leybourne & Newbold (1997)
    small-sample factor sqrt((T + 1 - 2h + h(h-1)/T) / T) with h = lags + 1, p-value from Student t with T-1 df.
    When the rectangular-kernel variance is not positive, gamma_0 alone is used and `variance` says so."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 3:
        return {"T": T, "mean": float(d.mean()) if T else math.nan, "stat": math.nan, "p": math.nan, "variance": "too few"}
    dbar = float(d.mean())
    c = d - dbar
    gam = [float(np.dot(c[k:], c[:T - k]) / T) for k in range(0, min(lags, T - 1) + 1)]
    v = gam[0] + 2.0 * sum(gam[1:])
    how = "hac"
    if not v > 0:
        v, how = gam[0], "gamma0 (hac not positive)"
    if not v > 0:
        return {"T": T, "mean": dbar, "stat": math.nan, "p": math.nan, "variance": "zero"}
    dm = dbar / math.sqrt(v / T)
    h = lags + 1
    k = (T + 1 - 2 * h + h * (h - 1) / T) / T
    stat = dm * math.sqrt(k) if k > 0 else math.nan
    p = float(2 * stats.t.sf(abs(stat), df=T - 1)) if math.isfinite(stat) else math.nan
    return {"T": T, "mean": dbar, "stat": stat, "p": p, "variance": how}


def block_bootstrap_ci(D, block: int, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Moving-block bootstrap (Kunsch 1989) of the mean paired difference. D: array (T origins x N series), NaN for
    missing points. Rows (origins) are resampled in overlapping blocks of `block` consecutive origins; all series of
    a resampled origin move together (cross-sectional dependence kept). Percentile interval of the resampled means;
    `p_boot` = two-sided share of resampled means on the other side of 0 (reported, not used by `verdict`)."""
    D = np.asarray(D, dtype=float)
    if D.ndim == 1:
        D = D[:, None]
    T = D.shape[0]
    est = float(np.nanmean(D))
    if T < 2:
        return {"mean": est, "lo": math.nan, "hi": math.nan, "p_boot": math.nan, "T": T, "block": block}
    b = int(min(max(block, 1), T))
    starts = np.arange(T - b + 1)
    n_blocks = int(math.ceil(T / b))
    rng = np.random.default_rng(seed)
    sums = np.nan_to_num(D).sum(axis=1)
    counts = np.isfinite(D).sum(axis=1)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = (rng.choice(starts, size=n_blocks)[:, None] + np.arange(b)[None, :]).ravel()[:T]
        n = counts[idx].sum()
        means[i] = sums[idx].sum() / n if n else np.nan
    a = (1 - level) / 2
    lo, hi = np.nanquantile(means, [a, 1 - a])
    p = 2 * min(np.mean(means <= 0), np.mean(means >= 0))
    return {"mean": est, "lo": float(lo), "hi": float(hi), "p_boot": float(min(p, 1.0)), "T": T, "block": b}


def benjamini_hochberg(p, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Step-up BH (1995). Returns (reject, adjusted p). NaN p-values are never rejected and do not count in m."""
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    adj = np.full(p.shape, np.nan)
    rej = np.zeros(p.shape, dtype=bool)
    m = int(ok.sum())
    if m == 0:
        return rej, adj
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    a = np.empty(m)
    a[order] = np.minimum(ranked, 1.0)
    adj[ok] = a
    rej[ok] = a <= q
    return rej, adj


def holm(p, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm (1979) step-down; the protocol's confirmatory-family control. Returns (reject, adjusted p)."""
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    adj = np.full(p.shape, np.nan)
    m = int(ok.sum())
    if m:
        pv = p[ok]
        order = np.argsort(pv, kind="mergesort")
        s = np.maximum.accumulate(pv[order] * (m - np.arange(m)))
        a = np.empty(m)
        a[order] = np.minimum(s, 1.0)
        adj[ok] = a
    return np.where(ok, adj <= alpha, False), adj


def verdict(ci_lo: float, ci_hi: float, bh_reject: bool, a: str = "A", b: str = "B") -> str:
    if bh_reject and math.isfinite(ci_hi) and ci_hi < 0:
        return f"{a} better"
    if bh_reject and math.isfinite(ci_lo) and ci_lo > 0:
        return f"{b} better"
    return "not distinguishable"


def compare(frame, a: str, b: str, loss: str, key_t: str = "origin", key_i: str = "series",
            lags: int = 0, block: int = 1, n_boot: int = 2000, seed: int = 0) -> dict:
    """One paired comparison on a long frame with columns [method, key_t, key_i, loss]: points both methods have.
    Returns the pooled DM-HLN and the block-bootstrap interval (p-values are BH-adjusted by the caller over the family)."""
    import pandas as pd
    wide = frame[frame["method"].isin([a, b])].pivot_table(index=[key_t, key_i], columns="method", values=loss, aggfunc="first")
    wide = wide.dropna()
    if wide.empty or a not in wide or b not in wide:
        return {"a": a, "b": b, "loss": loss, "n": 0}
    d = (wide[a] - wide[b]).rename("d").reset_index()
    D = d.pivot(index=key_t, columns=key_i, values="d").sort_index()
    pooled = dm_hln(D.mean(axis=1, skipna=True).to_numpy(), lags)
    ci = block_bootstrap_ci(D.to_numpy(), block, n_boot, seed)
    return {"a": a, "b": b, "loss": loss, "n": int(len(d)), "origins": int(D.shape[0]), "series": int(D.shape[1]),
            "mean_a": float(wide[a].mean()), "mean_b": float(wide[b].mean()), "mean_diff": ci["mean"],
            "ci_lo": ci["lo"], "ci_hi": ci["hi"], "p_boot": ci["p_boot"], "dm_stat": pooled["stat"], "dm_p": pooled["p"],
            "dm_variance": pooled["variance"], "lags": lags, "block": ci["block"]}


def per_series_dm(frame, a: str, b: str, loss: str, lags: int, q: float = 0.05) -> dict:
    """Exploratory per-series DM-HLN across origins, BH-controlled over series. Returns counts only."""
    wide = frame[frame["method"].isin([a, b])].pivot_table(index=["series", "origin"], columns="method", values=loss, aggfunc="first").dropna()
    if wide.empty or a not in wide or b not in wide:
        return {"series_tested": 0}
    res = [(s, dm_hln((g[a] - g[b]).sort_index(level="origin").to_numpy(), lags)) for s, g in wide.groupby(level="series")]
    res = [(s, r) for s, r in res if r["T"] >= 10 and math.isfinite(r["p"])]
    if not res:
        return {"series_tested": 0, "note": "fewer than 10 origins per series: per-series DM not reported"}
    rej, _ = benjamini_hochberg([r["p"] for _, r in res], q)
    means = np.array([r["mean"] for _, r in res])
    return {"series_tested": len(res), "bh_rejected": int(rej.sum()),
            "a_better": int((rej & (means < 0)).sum()), "b_better": int((rej & (means > 0)).sum())}
