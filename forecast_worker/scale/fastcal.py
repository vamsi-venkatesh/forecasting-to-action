"""Vectorised copies of calibration.prequential_v9 and calibration.issue_calibration_v9 for the scale path (SCALE_RESEARCH
§5.1 change 8). calibration.py is not changed: the default path keeps calling its own functions.

Same arithmetic, batched: the per-series recency-weighted conformal radius (calibration._recency_levels ->
weighted_conformal_q) is computed for every series of one (horizon, origin) at once, grouping series by their number of
scores so that each row of a [series, n] matrix goes through the very same numpy operations as the 1-D original
(stable mergesort per row, power, row sum, sequential cumsum, the same 1e-12 threshold). Equality with the original is
proved bit for bit by forecast_worker/tests/test_scale_parallel.py and on the benchmark panels (tools/scale_bench.py
`calcheck`), not assumed. Rows whose weights are not all finite and positive fall back to the original scalar function.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pandas as pd

from .. import calibration as C


def _levels_matrix(A: np.ndarray, ages: np.ndarray, P: dict) -> list:
    """Rows of A (absolute errors, original row order) with their ages -> one levels dict (or None) per row."""
    k, n = A.shape
    if n < P["minimum_series_scores"]:
        return [None] * k
    W = 0.5 ** (ages.astype(float) / P["recency_half_life"])
    good = np.isfinite(A).all(axis=1) & np.isfinite(W).all(axis=1) & (W > 0).all(axis=1)
    order = np.argsort(A, axis=1, kind="mergesort")
    S = np.take_along_axis(A, order, axis=1)
    Ws = np.take_along_axis(W, order, axis=1)
    cum = np.cumsum(Ws, axis=1) / (Ws.sum(axis=1) + 1.0)[:, None]
    out = [dict() for _ in range(k)]
    prev = np.full(k, -math.inf)
    for L in C.LEVELS_V8:
        hit = cum >= L / 100 - 1e-12
        idx = np.where(hit.any(axis=1), hit.argmax(axis=1), n - 1)
        q = np.maximum(S[np.arange(k), idx], prev)
        for i in range(k):
            out[i][str(L)] = float(q[i])
        prev = q
    for i in np.nonzero(~good)[0]:                        # exact original for anything unusual
        out[i] = C._recency_levels(A[i], ages[i], P)
    return out


def _grouped_levels(codes: np.ndarray, ae: np.ndarray, age: np.ndarray, P: dict) -> dict:
    """{series code: levels or None} with each series' scores in their original row order."""
    o = np.argsort(codes, kind="mergesort")
    c, a, g = codes[o], ae[o], age[o]
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    lens = np.diff(np.r_[starts, len(c)])
    res = {}
    for n in np.unique(lens):
        sel = starts[lens == n]
        ix = sel[:, None] + np.arange(n)
        for code, lv in zip(c[sel], _levels_matrix(a[ix], g[ix], P)):
            res[int(code)] = lv
    return res


def _latest_pool_of(fm: pd.DataFrame, origins, window: int) -> pd.DataFrame:
    """calibration._latest_pool with the origins to choose from given (instead of taken from fm's own rows)."""
    keep = sorted(origins)[-window:]
    pool = fm[fm.origin.isin(keep)]
    ages = {o: i for i, o in enumerate(sorted(keep, reverse=True))}
    return pool.assign(age=pool.origin.map(ages))


def prequential_v9(rows: pd.DataFrame, cutoff_of, policy: dict | None = None, frequency: str = "monthly", keep=None) -> pd.DataFrame:
    """calibration.prequential_v9, batched over series (same output frame, same row order).

    keep (blocks.py): None = the original. Otherwise keep(horizon, origin) gives the origins of the WHOLE run's past rows
    at that horizon and origin (origin < o, published by cutoff_of(o)): the calibration window is chosen from those, as
    the unblocked call chooses it from all series' rows, so a block of series gets exactly its rows of the unblocked
    result (every radius is per series; only the window's origins are shared)."""
    P = policy or C.POLICY_V9
    window = C._window(P, frequency)
    r = C._rows(rows); out = []
    codes_all, uniq = pd.factorize(r.unique_id)
    r = r.assign(_code=codes_all)
    for step, fm in r.groupby("horizon"):
        origins = sorted(fm.origin.unique())
        for o in origins:
            past = fm[(fm.origin < o) & (fm.available_at <= cutoff_of(o))]
            if past.empty:
                continue
            pool = C._latest_pool(past, window) if keep is None else _latest_pool_of(past, keep(int(step), o), window)
            lv = _grouped_levels(pool._code.to_numpy(), pool.ae.to_numpy(float), pool.age.to_numpy(), P)
            cur = fm[fm.origin == o].copy()
            levels = [lv.get(int(x)) for x in cur._code.to_numpy()]
            for L in C.LEVELS_V8:
                rad = np.array([np.nan if v is None else v[str(L)] for v in levels], dtype=float)
                cur[f"lo_{L}"], cur[f"hi_{L}"] = cur.yhat - rad, cur.yhat + rad
            out.append(cur.dropna(subset=["lo_80", "hi_80"]))
    cols = ["unique_id", "origin", "horizon", "ds", "y", "yhat"] + [f"{s}_{L}" for L in C.LEVELS_V8 for s in ("lo", "hi")]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


# ------------------------------------------------------------------ scale calibration v2 (SCALE_PATH.md §9)
# v1 = the functions above (calibration v9 arithmetic, unchanged). v2 changes only how the bounds are built from the same
# out-of-sample errors: per (group, horizon, origin) ONE pool of the group's series' errors over the same origins v1 uses
# for each series, each error divided by its series' history scale sigma, and two one-sided unweighted split-conformal
# quantiles of the SIGNED error at (1 - L) / 2 and (1 + L) / 2 (rank ceil((N + 1) p), integer arithmetic). A row gets a v2
# range exactly when it gets a v1 range (same eligibility); it keeps its v1 range (labelled fallback) when its sigma is
# not finite and > 0 or its pool is too small for the 95 % rank (N < 19).
CALIBRATIONS = ("v1", "v2", "v3")
V2 = {"id": "scale-calibration-v2", "levels": list(C.LEVELS_V8),
      "score": "signed error (y - yhat) / sigma, sigma = mean |y_t - y_(t-1)| of the series' published history up to the "
               "first backtest origin (the history its demand class is taken from)",
      "pool": "per demand class (rule 1: all series), horizon and origin o: every error of the class's series with origin < o "
              "whose target is published by o + gap + 1 periods, latest calibration_windows origins (the origins v1 uses), "
              "unweighted",
      "bounds": "lo = yhat - sigma * d_lo, hi = yhat + sigma * d_hi; d_hi = the ceil((N + 1) p)-th smallest of the pooled "
                "scores, d_lo = the same of the negated scores, p = (1 + L / 100) / 2; nested over 50 / 80 / 90 by running "
                "max; lower bounds clipped at 0 for non-negative series afterwards (as v1)",
      "eligibility": "a row is ranged exactly when v1 ranges it (the series has >= minimum_series_scores own errors)",
      "fallback": "the v1 per-series recency radius when sigma is not finite and > 0 or the pool has fewer than 19 scores",
      "evidence": "docs/forecast/SCALE_PATH.md §9"}
MIN_POOL = 19                # the smallest N with ceil((N + 1) * 0.95) <= N
# v3 (SCALE_PATH §10, the author's rule 5d): exactly v2, except that for the slow demand classes below the lower bound is 0 at
# every level (pooled and fallback rows, evaluation and issue); their upper bound is v2's (fallback: v1's).
ZERO_LOWER_V3 = ("intermittent", "lumpy")
V3 = {**V2, "id": "scale-calibration-v3",
      "zero_lower": "intermittent and lumpy series: lower bound = 0 at every level (pooled and fallback rows); upper bound = "
                    "v2's (the pooled one-sided quantile at (1 + L / 100) / 2, fallback v1's); smooth, erratic and every other "
                    "class exactly v2",
      "zero_lower_classes": list(ZERO_LOWER_V3), "evidence": "docs/forecast/SCALE_PATH.md §10"}


def spec_of(calib: str) -> tuple[dict, tuple]:
    """(contract text, classes whose lower bound is 0) of a pooled calibration (v2 / v3)."""
    return (V3, ZERO_LOWER_V3) if calib == "v3" else (V2, ())


DEFAULT_CALIBRATION = "v3"   # SCALE_PATH §10.4: v3 passed all three pre-registered fresh panels; rule 1 keeps v1 (no classes)


def calibration_of(params: dict) -> str:
    v = params.get("scale_calibration") or ("v1" if params.get("scale_rule") == "scale-rule-1" else DEFAULT_CALIBRATION)
    if v not in CALIBRATIONS:
        raise SystemExit(f"scale path: scale_calibration must be one of {CALIBRATIONS}")
    return v


def _rank(n: int, L: int) -> int:
    """ceil((n + 1) * (100 + L) / 200), exact."""
    return -(-((n + 1) * (100 + L)) // 200)


def _pooled(z: np.ndarray) -> dict | None:
    """{L: (d_lo, d_hi)} nested over LEVELS_V8 from one pool of scaled signed errors, or None if the pool is too small."""
    z = z[np.isfinite(z)]
    n = len(z)
    if n < MIN_POOL:
        return None
    up, dn = np.sort(z, kind="mergesort"), np.sort(-z, kind="mergesort")
    out, plo, phi = {}, -math.inf, -math.inf
    for L in C.LEVELS_V8:
        k = _rank(n, L)
        plo, phi = max(float(dn[k - 1]), plo), max(float(up[k - 1]), phi)
        out[L] = (plo, phi)
    return out


def _group_pools(codes: np.ndarray, z: np.ndarray, group: np.ndarray) -> dict:
    """{group: pooled levels or None} over the pool rows (codes = series code per row, group per series code)."""
    g = group[codes]
    return {k: _pooled(z[g == k]) for k in sorted(set(g.tolist()))}


def prequential_v2(rows: pd.DataFrame, cutoff_of, sigma: pd.Series, group_of: pd.Series, policy: dict | None = None,
                   frequency: str = "monthly", zero_lower=(), keep=None, pools=None) -> pd.DataFrame:
    """Same output frame and row order as prequential_v9; bounds by the v2 rule (module comment above).

    zero_lower: groups whose lower bound is 0 at every level (v3; empty = v2). keep / pools (blocks.py): None = the
    original. Otherwise keep(horizon, origin) gives the whole run's past origins (as prequential_v9's keep) and
    pools(horizon, origin) the {group: pooled levels or None} of the WHOLE run's pool at that horizon and origin, so a
    block of series gets exactly its rows of the unblocked result (the pooled quantile depends on the pool's multiset only)."""
    P = policy or C.POLICY_V9
    window = C._window(P, frequency)
    r = C._rows(rows); out = []
    codes_all, uniq = pd.factorize(r.unique_id)
    r = r.assign(_code=codes_all, _z=(r.y - r.yhat).to_numpy(float) / pd.Series(uniq).map(sigma).to_numpy(float)[codes_all])
    sig_u = pd.Series(uniq).map(sigma).to_numpy(float)
    grp_u = pd.Series(uniq).map(group_of).fillna("").astype(str).to_numpy(object)
    for step, fm in r.groupby("horizon"):
        for o in sorted(fm.origin.unique()):
            past = fm[(fm.origin < o) & (fm.available_at <= cutoff_of(o))]
            if past.empty:
                continue
            pool = C._latest_pool(past, window) if keep is None else _latest_pool_of(past, keep(int(step), o), window)
            pc = pool._code.to_numpy()
            lv = _grouped_levels(pc, pool.ae.to_numpy(float), pool.age.to_numpy(), P)
            gp = _group_pools(pc, pool._z.to_numpy(float), grp_u) if pools is None else pools(int(step), o)
            cur = fm[fm.origin == o].copy()
            cc = cur._code.to_numpy()
            levels = [lv.get(int(x)) for x in cc]
            yh = cur.yhat.to_numpy(float)
            for L in C.LEVELS_V8:
                lo = np.full(len(cur), np.nan); hi = np.full(len(cur), np.nan)
                for i, (c, v) in enumerate(zip(cc, levels)):
                    if v is None:
                        continue
                    s, q = sig_u[c], gp.get(grp_u[c])
                    if q is not None and math.isfinite(s) and s > 0:
                        lo[i], hi[i] = yh[i] - s * q[L][0], yh[i] + s * q[L][1]
                    else:
                        lo[i], hi[i] = yh[i] - v[str(L)], yh[i] + v[str(L)]
                    if zero_lower and grp_u[c] in zero_lower:
                        lo[i] = 0.0
                cur[f"lo_{L}"], cur[f"hi_{L}"] = lo, hi
            out.append(cur.dropna(subset=["lo_80", "hi_80"]))
    cols = ["unique_id", "origin", "horizon", "ds", "y", "yhat"] + [f"{s}_{L}" for L in C.LEVELS_V8 for s in ("lo", "hi")]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def _v2_entries(pool: pd.DataFrame, frozen: dict, sigma: pd.Series, group_of: pd.Series, P: dict, step, gp, zero_lower) -> list:
    """issue_calibration_v2's leaf entries for one horizon's pool (gp None = the pool's own group pools)."""
    codes, uniq = pd.factorize(pool.unique_id)
    sig_u = pd.Series(uniq).map(sigma).to_numpy(float)
    grp_u = pd.Series(uniq).map(group_of).fillna("").astype(str).to_numpy(object)
    lv = _grouped_levels(codes, pool.ae.to_numpy(float), pool.age.to_numpy(), P)
    if gp is None:
        z = (pool.y - pool.yhat).to_numpy(float) / sig_u[codes]
        gp = _group_pools(codes, z, grp_u)
    g = pool.assign(_code=codes).groupby("_code")
    n_scores, last_ds = g.size(), g.ds.max()
    radii = []
    for code in np.argsort(np.asarray(uniq, dtype=object), kind="mergesort"):
        sid = uniq[code]
        if sid not in frozen["series"]:
            continue
        levels = lv[int(code)]
        if levels is None:
            continue
        base = {"node": sid, "horizon": int(step), "kind": "leaf", "scores": int(n_scores[code]),
                "calibrated_through": str(pd.Timestamp(last_ds[code]).date())}
        zl = {"lower_zero": True} if zero_lower and grp_u[code] in zero_lower else {}
        s, q = float(sig_u[code]), gp.get(grp_u[code])
        if q is not None and math.isfinite(s) and s > 0:
            lower = {str(L): s * q[L][0] for L in C.LEVELS_V8}; upper = {str(L): s * q[L][1] for L in C.LEVELS_V8}
            radii.append({**base, "form": "additive_two_sided", "radius": upper["80"], "lower_levels": lower,
                          "upper_levels": upper, "radius_levels": None, "method": "pooled_scaled_conformal",
                          "group": grp_u[code], "sigma": s, **zl})
        else:
            radii.append({**base, "form": "additive", "radius": levels["80"], "radius_levels": levels,
                          "method": "recency_conformal", "v2_fallback": "sigma not usable" if not (math.isfinite(s) and s > 0)
                          else f"pool of group {grp_u[code]!r} below {MIN_POOL} scores", **zl})
    return radii


def issue_calibration_v2(rows: pd.DataFrame, frozen: dict, issue_cutoff, sigma: pd.Series, group_of: pd.Series,
                         zero_lower=(), calib_id: str = V2["id"]) -> dict:
    """issue_calibration_v9's dict and sha256 rule; each leaf entry carries lower_levels / upper_levels (v2 pools at the
    issue cutoff) or, as fallback, v1's symmetric radius_levels. zero_lower (v3): those groups' entries carry
    lower_zero = True (issued lower bound 0)."""
    P = frozen["policy"]; window = C._window(P, frozen["frequency"])
    r = C._rows(rows); r = r[r.available_at <= pd.Timestamp(issue_cutoff)]
    frozen_entries = {(x["node"], x["horizon"]): x for x in frozen["radii"]}
    radii, through, used = [], {}, {}
    for step, fm in r.groupby("horizon"):
        pool = C._latest_pool(fm, window); through[str(int(step))] = str(pool.ds.max().date())
        used[str(int(step))] = [str(pd.Timestamp(o).date()) for o in sorted(pool.origin.unique())]
        radii += _v2_entries(pool, frozen, sigma, group_of, P, step, None, zero_lower)
    have = {(x["node"], x["horizon"]) for x in radii}
    for key, e in sorted(frozen_entries.items()):
        if key not in have:
            radii.append({**e, **({"issue_fallback": "radius frozen before the holdout (too few later errors)"} if e.get("kind") == "leaf" else {})})
    radii = sorted(radii, key=lambda x: (x["node"], x["horizon"]))
    body = {"frozen_sha256": frozen["sha256"], "issue_cutoff": str(pd.Timestamp(issue_cutoff)), "radii": radii,
            "calibrated_through": through, "origins": used, "calibration": calib_id}
    return {**body, "sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def issue_calibration_v2_blocks(blocks, frozen: dict, issue_cutoff, keep: dict, through: dict, sigma: pd.Series,
                                group_of: pd.Series, pools: dict, zero_lower=(), calib_id: str = V2["id"]) -> dict:
    """issue_calibration_v2 over the run's rows given block by block (as issue_calibration_v9_blocks); pools
    {horizon: {group: pooled levels or None}} of the WHOLE run's issue pool. Same dict and sha256 (tested)."""
    P = frozen["policy"]; window = C._window(P, frozen["frequency"])
    if frozen["radii"]:
        raise ValueError("issue_calibration_v2_blocks: frozen radii are not used by the scale path")
    radii = []
    for rows in blocks:
        r = C._rows(rows); r = r[r.available_at <= pd.Timestamp(issue_cutoff)]
        for step, fm in r.groupby("horizon"):
            pool = _latest_pool_of(fm, keep[int(step)], window)
            radii += _v2_entries(pool, frozen, sigma, group_of, P, step, pools[int(step)], zero_lower)
    used = {str(k): [str(pd.Timestamp(o).date()) for o in sorted(sorted(v)[-window:])] for k, v in sorted(keep.items())}
    thr = {str(k): str(pd.Timestamp(v).date()) for k, v in sorted(through.items())}
    radii = sorted(radii, key=lambda x: (x["node"], x["horizon"]))
    body = {"frozen_sha256": frozen["sha256"], "issue_cutoff": str(pd.Timestamp(issue_cutoff)), "radii": radii,
            "calibrated_through": thr, "origins": used, "calibration": calib_id}
    return {**body, "sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def issue_calibration_v9(rows: pd.DataFrame, frozen: dict, issue_cutoff) -> dict:
    """calibration.issue_calibration_v9, batched over series (same dict, same sha256)."""
    P = frozen["policy"]; window = C._window(P, frozen["frequency"])
    r = C._rows(rows); r = r[r.available_at <= pd.Timestamp(issue_cutoff)]
    frozen_entries = {(x["node"], x["horizon"]): x for x in frozen["radii"]}
    radii, through, used = [], {}, {}
    for step, fm in r.groupby("horizon"):
        pool = C._latest_pool(fm, window); through[str(int(step))] = str(pool.ds.max().date())
        used[str(int(step))] = [str(pd.Timestamp(o).date()) for o in sorted(pool.origin.unique())]
        codes, uniq = pd.factorize(pool.unique_id)
        lv = _grouped_levels(codes, pool.ae.to_numpy(float), pool.age.to_numpy(), P)
        g = pool.assign(_code=codes).groupby("_code")
        n_scores, last_ds = g.size(), g.ds.max()
        for code in np.argsort(np.asarray(uniq, dtype=object), kind="mergesort"):   # groupby order: sorted ids
            sid = uniq[code]
            if sid not in frozen["series"]:
                continue
            levels = lv[int(code)]
            if levels is not None:
                radii.append({"node": sid, "horizon": int(step), "kind": "leaf", "form": "additive", "radius": levels["80"],
                              "radius_levels": levels, "method": "recency_conformal", "scores": int(n_scores[code]),
                              "calibrated_through": str(pd.Timestamp(last_ds[code]).date())})
    have = {(x["node"], x["horizon"]) for x in radii}
    for key, e in sorted(frozen_entries.items()):
        if key not in have:
            radii.append({**e, **({"issue_fallback": "radius frozen before the holdout (too few later errors)"} if e.get("kind") == "leaf" else {})})
    radii = sorted(radii, key=lambda x: (x["node"], x["horizon"]))
    body = {"frozen_sha256": frozen["sha256"], "issue_cutoff": str(pd.Timestamp(issue_cutoff)), "radii": radii,
            "calibrated_through": through, "origins": used}
    return {**body, "sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def issue_calibration_v9_blocks(blocks, frozen: dict, issue_cutoff, keep: dict, through: dict) -> dict:
    """issue_calibration_v9 over the run's rows given block by block (blocks.py): `blocks` yields frames of whole series.
    keep {horizon: the origins of the whole run's rows at that horizon published by issue_cutoff} and through
    {horizon: their latest target date}, both from all blocks, are the two values the unblocked call takes across
    series; every radius is per series. Same dict and sha256 as issue_calibration_v9 on all rows at once (tested)."""
    P = frozen["policy"]; window = C._window(P, frozen["frequency"])
    radii = []
    for rows in blocks:
        r = C._rows(rows); r = r[r.available_at <= pd.Timestamp(issue_cutoff)]
        for step, fm in r.groupby("horizon"):
            pool = _latest_pool_of(fm, keep[int(step)], window)
            codes, uniq = pd.factorize(pool.unique_id)
            lv = _grouped_levels(codes, pool.ae.to_numpy(float), pool.age.to_numpy(), P)
            g = pool.assign(_code=codes).groupby("_code")
            n_scores, last_ds = g.size(), g.ds.max()
            for code in np.argsort(np.asarray(uniq, dtype=object), kind="mergesort"):
                sid = uniq[code]
                if sid not in frozen["series"]:
                    continue
                levels = lv[int(code)]
                if levels is not None:
                    radii.append({"node": sid, "horizon": int(step), "kind": "leaf", "form": "additive", "radius": levels["80"],
                                  "radius_levels": levels, "method": "recency_conformal", "scores": int(n_scores[code]),
                                  "calibrated_through": str(pd.Timestamp(last_ds[code]).date())})
    if frozen["radii"]:
        raise ValueError("issue_calibration_v9_blocks: frozen radii are not used by the scale path")
    used = {str(k): [str(pd.Timestamp(o).date()) for o in sorted(sorted(v)[-window:])] for k, v in sorted(keep.items())}
    thr = {str(k): str(pd.Timestamp(v).date()) for k, v in sorted(through.items())}
    radii = sorted(radii, key=lambda x: (x["node"], x["horizon"]))
    body = {"frozen_sha256": frozen["sha256"], "issue_cutoff": str(pd.Timestamp(issue_cutoff)), "radii": radii,
            "calibrated_through": thr, "origins": used}
    return {**body, "sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}
