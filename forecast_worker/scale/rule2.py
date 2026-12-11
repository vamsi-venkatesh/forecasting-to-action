"""Scale path step 3a: demand classes, intermittent candidates, a global LightGBM and the selection rule scale-rule-2
(one choice per demand-class segment on RMSSE). docs/forecast/SCALE_PATH.md §7 holds the rule text; it was committed
before any benchmark holdout of this step was computed.

Same timeline as scale-rule-1 (pipeline.py docstring) with these differences:
  classes    every series gets its Syntetos-Boylan class from the history at the FIRST backtest origin (classify.py)
  backtest   every candidate that applies to the series' class; the intermittent models and the slow baseline only for
             the slow classes (scale_intermittent_classes); lgbm_global = one model over all series (globalml.py)
  select     per segment (demand class), RMSSE, 5 % margin over the segment's baseline; frozen before anything later
  tail       EVERY candidate rolled forward (no new estimation), so every candidate gets out-of-sample ranges
  ranges     calibration.prequential_v9 (batched copy fastcal, unchanged arithmetic) per candidate; lower bounds clipped at
             0 for series whose history is non-negative; the record (record_v9) and issue radii on the selected rows
  holdout    per class: RMSSE, MASE, bias, 80/90 % coverage, scaled interval score for every candidate, for the rule-1
             choice (computed by scale-rule-1's own function from the same backtest) and the rule-2 choice
  issue      per segment, its selected model re-estimated on all published data
Since step 3b scale-rule-3 is the scale path's default (SCALE_PATH §8.3 decision D); rule 2 (measured worse on every 3a
benchmark) runs only with params scale_rule = "scale-rule-2". Its frozen text is unchanged.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import calibration as C
from ..calendar import Calendar
from . import candidates as K
from . import classify as CL
from . import fastcal as FC
from .globalml import NAME as LGBM, THREADS as LGBM_THREADS, GlobalLGBM, exog_of, objective
from .panel import Panel
from .pool import SeriesPool
from .roll import frame

RULE2 = {"id": "scale-rule-2", "version": "scale-2", "metric": "rmsse", "population": "like_for_like per segment",
         "segments": "demand class per series (Syntetos-Boylan 2005: ADI >= 1.32 and/or CV2 >= 0.49 -> smooth / erratic / "
                     "intermittent / lumpy; no_demand = no non-zero period), from the history at the first backtest origin",
         "select": "per segment: lowest RMSSE among the segment's candidates that beat the segment baseline's RMSSE by >= 5% "
                   "on the segment's like-for-like backtest population",
         "baseline": "smooth, erratic: seasonal naive; intermittent, lumpy, no_demand: moving average (weekly 13, daily 28, "
                     "monthly 12 periods); if the baseline has no valid RMSSE in the segment, naive; if neither, the "
                     "segment keeps its baseline without comparison",
         "candidates": "smooth, erratic: every fitted candidate except the slow-only ones (intermittent models, moving "
                       "average); intermittent, lumpy, no_demand: every fitted candidate",
         "otherwise": "keep the segment baseline", "min_improvement": 0.05,
         "rmsse": "mean over series of sqrt(mean squared error / mean squared lag-1 difference of the series' published "
                  "history before the holdout); series with a zero scale are left out of the mean",
         "reported_not_selected": "MASE (every segment, for continuity; never used to select), bias = mean error / mean "
                                  "actual, holdout 80/90 % coverage and the 80 % interval score scaled by the series' mean "
                                  "|lag-1 difference|; ranges do not exist on the backtest at selection time, so no "
                                  "range score enters the selection",
         "ranges": "every candidate: calibration v9 recency conformal on its own out-of-sample backtest + tail errors; lower "
                   "bounds clipped at 0 for series whose history is non-negative",
         "derived_from": "scale-rule-1's margin logic per segment; NOT the frozen product rule v2 and not comparable with it",
         "holdout": "tail forecasts after the frozen choice; evaluated once"}
SCHEMA = "scale-path-2"
LGBM_FIRST_FROM = 20_000     # series from which the global LightGBM runs before the workers start (execution only, SCALE_PATH §8.6)
SLOW_BASE = {"intermittent", "lumpy", "no_demand"}


def baseline_of(seg: str, cal: Calendar) -> str:
    return K.moving_average(cal) if seg in SLOW_BASE else cal.seasonal_model


def _valid(v: dict, key="rmsse") -> bool:
    x = v.get(key)
    return isinstance(x, (int, float)) and math.isfinite(x) and x >= 0


def select_segment(comparable: dict, seg: str, cal: Calendar) -> dict:
    """scale-rule-2 for one segment (comparable: {model: metrics} on the segment's like-for-like population)."""
    base = baseline_of(seg, cal)
    b = base if _valid(comparable.get(base, {})) else ("naive" if _valid(comparable.get("naive", {})) else None)
    if b is None:
        return {"selected": base, "baseline": base, "reason": f"no valid baseline RMSSE in segment {seg}: {base} kept without comparison"}
    bm = comparable[b]["rmsse"]
    win = {k: v for k, v in comparable.items() if k != b and _valid(v) and bm > 0 and v["rmsse"] <= bm * (1 - RULE2["min_improvement"])}
    if win:
        c = min(sorted(win), key=lambda k: win[k]["rmsse"])
        return {"selected": c, "baseline": b, "reason": f"RMSSE {win[c]['rmsse']} vs {b} {bm} ({(1 - win[c]['rmsse'] / bm) * 100:.1f}% better)"}
    return {"selected": b, "baseline": b, "reason": f"no candidate beat {b} (RMSSE {bm}) by {RULE2['min_improvement'] * 100:.0f}%: the baseline stays"}


def applies_to(m: str, seg: str, cal: Calendar, slow: set) -> bool:
    return seg in slow if m in K.slow_only(cal) else True


def _r(v, n=4):
    return None if v is None or not math.isfinite(float(v)) else round(float(v), n)


def holdout_metrics(df: pd.DataFrame, sc: pd.DataFrame) -> dict:
    """RMSSE, MASE, bias (mean error / mean actual), 80/90 % coverage and scaled 80 % interval score on these points."""
    if df.empty:
        return {"n": 0, "series": 0}
    err = (df.yhat - df.y).to_numpy(float)
    s = sc.reindex(df.unique_id)
    per = pd.DataFrame({"u": df.unique_id.to_numpy(), "q": err * err}).groupby("u").q.mean()
    rmsse = np.sqrt(per / sc.rmsse_scale.reindex(per.index))
    mase = np.abs(err) / s.mase_scale.to_numpy()
    out = {"n": int(len(df)), "series": int(df.unique_id.nunique()),
           "rmsse": _r(np.nanmean(rmsse)) if np.isfinite(rmsse).any() else None,
           "mase": _r(np.nanmean(mase)) if np.isfinite(mase).any() else None,
           "bias_rel": _r(err.mean() / df.y.mean()) if df.y.mean() else None, "mae": _r(np.abs(err).mean())}
    for L in (80, 90):
        g = df.dropna(subset=[f"lo_{L}", f"hi_{L}"]) if f"lo_{L}" in df else df.iloc[0:0]
        out[f"coverage_{L}"] = _r(((g.y >= g[f"lo_{L}"]) & (g.y <= g[f"hi_{L}"])).mean()) if len(g) else None
        out[f"ranged_{L}"] = int(len(g))
        if L == 80 and len(g):
            a = 0.2
            lo, hi, y = g.lo_80.to_numpy(float), g.hi_80.to_numpy(float), g.y.to_numpy(float)
            iscore = (hi - lo) + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
            sis = iscore / sc.mase_scale.reindex(g.unique_id).to_numpy()
            out["sis_80"] = _r(np.nanmean(sis)) if np.isfinite(sis).any() else None
            out["width_80"] = _r((hi - lo).mean())
            out["lower_80_at_zero_share"] = _r((lo == 0).mean())
    return out


def like_for_like_h(d: pd.DataFrame, sc: pd.DataFrame) -> tuple[dict, dict]:
    keys = ["unique_id", "origin", "ds"]
    n = d.model.nunique()
    common = d[d.groupby(keys, sort=False).model.transform("nunique") == n]
    pts = common[keys].drop_duplicates()
    return {"points": int(len(pts)), "series": int(pts.unique_id.nunique())}, \
        {m: holdout_metrics(g, sc) for m, g in common.groupby("model", sort=True)}


def evaluate2(out, params, panel: Panel, fr, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, T, t0, spec=None):
    """spec None = scale-rule-2 (unchanged). spec = rule3.spec(...): the same flow with scale-rule-3's selection, point
    clipping of its combinations, the rule-1 and rule-2 choices as shadows and a wider all-series holdout table."""
    from . import pipeline as P
    clock = time.perf_counter
    t = clock()
    slow = set(params.get("scale_intermittent_classes") or CL.SLOW)
    if not slow <= set(CL.CLASSES):
        raise SystemExit(f"scale path: scale_intermittent_classes must be among {CL.CLASSES}")
    first_cut = pd.Timestamp(bt[0] + cal.periods(gap + 1), tz="UTC").value
    calib = FC.calibration_of(params)
    cl = CL.classify(panel, bt[0], first_cut)
    panel.segment = cl.demand_class.to_numpy(object)
    seg_of = pd.Series(panel.segment, index=panel.ids)
    nonneg = set(cl.unique_id[cl.nonnegative])
    use_lgbm = LGBM in models
    obj = objective(panel, bt[0], first_cut) if use_lgbm else None
    T["classify"] = clock() - t
    blocked = params.get("scale_blocks", True)                  # every calibration (v1 / v2 / v3: SCALE_PATH §8.6, §10)
    pre = None
    if blocked and use_lgbm and params.get("scale_lgbm_first", len(panel.ids) >= LGBM_FIRST_FROM):
        # SCALE_PATH §8.6: the global LightGBM's three calls (backtest, tail, issue), made here, in this order, on one
        # model object, before any worker starts, so its training memory never adds to the workers'. Same calls and
        # arguments as during the run, so the same arrays; the issue call is used only if a selected model needs it.
        # Default from LGBM_FIRST_FROM series (below it LightGBM overlaps the workers' fits: faster, measured §8.6).
        from .blocks import LGBMFirst
        t = clock()
        pre = LGBMFirst(GlobalLGBM(panel, cal, gap, h, LGBM_THREADS, obj, s.get("lgbm_scale", "season"), exog_of(s)), cal, bt, s, tail, panel.last())
        T["lgbm_first"] = clock() - t
    t = clock()
    s["chunk_size"] = P.chunk_size_for(len(panel.ids), s, params)
    from .roll import chunks
    pool = SeriesPool(panel, chunks(len(panel.ids), s["chunk_size"]), cal, gap, h, opts, s["workers"], s["start_method"])
    T["pool_start"] = clock() - t
    try:
        if blocked:                    # SCALE_PATH §8.6: blocks of series, same bytes, less memory;
            # scale_blocks = False runs the former in-memory flow below (kept as the tests' reference)
            from .blocks import run as run_blocks
            return run_blocks(out, params, panel, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0,
                              cl, seg_of, nonneg, slow, obj, use_lgbm, spec, pre, calib)
        return _run(out, params, panel, fr, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0,
                    cl, seg_of, nonneg, slow, obj, use_lgbm, spec, calib)
    finally:
        pool.close()


def _roll(pool, glob, models, origins, refit_at, sec, panel, applies):
    """Statistical candidates in the pool, the global LightGBM (one thread) in this process. With worker processes the
    pool's request is sent first and LightGBM runs while the workers fit; results are merged in the same order either way."""
    stat = [m for m in models if m != LGBM]
    pending = pool.roll_start(stat, origins, refit_at, applies) if stat else None
    g = None
    if glob is not None and LGBM in models:
        g = glob.roll(origins, refit_at, sec)
    parts, skipped, fits = pool.roll_finish(pending, sec) if stat else ([], [], 0)
    if g is not None:
        parts = parts + [g[0]]; skipped += g[1]; fits += g[2]
    return frame(parts, panel, origins), skipped, fits


def _ok(d: pd.DataFrame) -> np.ndarray:
    """Rows whose error may be scored: actual published, not imputed, not a stock-out."""
    return (d.y.notna() & ~d.imputed.astype(bool) & ~d.stockout.astype(bool) & d.available_at.notna()).to_numpy()


def _clip(scored: pd.DataFrame, nonneg: set) -> pd.DataFrame:
    m = scored.unique_id.isin(nonneg).to_numpy()
    for L in C.LEVELS_V8:
        c = f"lo_{L}"
        scored.loc[m, c] = np.maximum(scored.loc[m, c].to_numpy(float), 0.0)
    return scored


def _run(out, params, panel, fr, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0,
         cl, seg_of, nonneg, slow, obj, use_lgbm, spec=None, calib="v1"):
    from . import pipeline as P
    v2 = calib in ("v2", "v3")         # SCALE_PATH §9 / §10 (pooled); v1 = calibration v9 arithmetic, bytes unchanged
    cspec, zl = FC.spec_of(calib)      # v3 = v2 with lower bound 0 for the intermittent and lumpy classes
    RULE, SCH = (spec["rule"], spec["schema"]) if spec else (RULE2, SCHEMA)
    post = (lambda d: spec["clip"](d, nonneg)) if spec else (lambda d: d)
    clock = time.perf_counter
    now = pd.Timestamp(panel.now, tz="UTC")
    actual = fr[fr.available_at.notna() & (fr.available_at <= now)][["unique_id", "ds", "y", "imputed", "stockout", "available_at"]]
    applies = {m: slow for m in K.slow_only(cal)}
    glob = GlobalLGBM(panel, cal, gap, h, LGBM_THREADS, obj, s.get("lgbm_scale", "season"), exog_of(s)) if use_lgbm else None
    # ---- backtest
    t = clock(); bt_sec = {}
    refit_at = {j for j in range(len(bt)) if j % s["refit"] == 0}
    cands = K.parts(models)
    cv, skipped, fits_bt = _roll(pool, glob, cands, bt, refit_at, bt_sec, panel, applies)
    T["backtest"] = {m: v for m, v in sorted(bt_sec.items())}; T["backtest_total"] = clock() - t
    P._progress(params, T)
    # ---- select per segment and freeze
    t = clock()
    cv = post(P.combine(cv, models)).merge(actual, on=["unique_id", "ds"], how="left")
    decision_cutoff = pd.Timestamp(cut_end + cal.periods(gap + 1), tz="UTC")
    cv = cv[cv.y.notna() & ~cv.imputed.astype(bool) & (cv.available_at <= decision_cutoff)]
    sc = P.scales(fr, cut_end, decision_cutoff)
    normal = cv[~cv.stockout.astype(bool)].assign(segment=lambda d: d.unique_id.map(seg_of).to_numpy())
    segments, shadow2 = {}, {}
    for seg in CL.CLASSES:
        n_series = int((cl.demand_class == seg).sum())
        if not n_series:
            continue
        ok = [m for m in models if applies_to(m, seg, cal, slow)]
        g = normal[(normal.segment == seg) & normal.model.isin(ok)]
        if g.empty:
            d = {"selected": baseline_of(seg, cal), "baseline": baseline_of(seg, cal), "reason": "no backtest points in this segment: baseline kept"}
            pop, comp = {"points": 0, "series": 0}, {}
        else:
            pop, comp = P.like_for_like(g, sc)
            d = spec["select"](g, comp, seg, cal, sc) if spec else select_segment(comp, seg, cal)
        if spec:                       # scale-rule-2's own choice on its own candidates, same backtest (a shadow)
            ok2 = [m for m in ok if m in spec["rule2_models"]]
            g2 = g[g.model.isin(ok2)] if len(g) else g
            shadow2[seg] = select_segment(P.like_for_like(g2, sc)[1], seg, cal)["selected"] if len(g2) else baseline_of(seg, cal)
        segments[seg] = {"series": n_series, "candidates": ok, **d, "comparable_population": pop, "cv_comparable": comp}
    r1_models = [m for m in K.default_models(cal) if m in models]
    shadow = None
    if K.baselines(cal) & set(r1_models):
        pop1, comp1 = P.like_for_like(normal[normal.model.isin(r1_models)], sc)
        shadow = {"rule": P.RULE["id"], "models": r1_models, **P.select(comp1, cal), "comparable_population": pop1}
    sel_by_seg = {k: v["selected"] for k, v in segments.items()}
    model_of = seg_of.map(sel_by_seg)
    classes_csv = cl.copy()
    for c in ("adi", "cv2", "zero_share"):
        classes_csv[c] = classes_csv[c].map(lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 6))
    classes_csv.to_csv(out / "demand_classes.csv", index=False)
    model_settings = {k: v for k, v in s.items() if k not in P.EXECUTION}
    model_settings["intermittent_classes"] = sorted(slow)
    frozen = {"schema": SCH, "rule": RULE, "segments": segments, "selected_by_segment": sel_by_seg,
              "demand_classes": CL.summary(cl), "demand_classes_sha256": P._sha(classes_csv.to_dict("list")),
              "rule1_shadow": shadow, "settings": model_settings, "models": models, "lgbm_objective": obj,
              "calendar": {"frequency": cal.name, "season": cal.season, "horizon": h, "gap": gap},
              "origins": [str(o.date()) for o in bt], "refit_at": sorted(refit_at), "uncertainty_policy": C.POLICY_V9["version"]}
    if spec:
        frozen["rule2_shadow"] = {"rule": RULE2["id"], "selected_by_segment": shadow2}
        frozen["accuracy_tier"] = spec["tier"]
    if v2:
        frozen["calibration"] = cspec["id"]
    frozen_sha = P._sha(frozen)
    (out / "selection_frozen.json").write_text(json.dumps({**frozen, "sha256": frozen_sha}, indent=1, default=str) + "\n")
    normal = g = None                 # memory: the per-segment copies of the backtest are not needed after the freeze
    T["selection"] = clock() - t
    # ---- tail: every candidate rolled forward, no new estimation
    t = clock(); tail_sec = {}
    tl, sk, fits_tail = _roll(pool, glob, cands, tail, set(), tail_sec, panel, applies)
    skipped += sk
    tl = post(P.combine(tl, models)).merge(actual, on=["unique_id", "ds"], how="left")
    T["tail"] = {m: v for m, v in sorted(tail_sec.items())}; T["tail_total"] = clock() - t
    P._progress(params, T)
    # ---- ranges for every candidate (out-of-sample errors only)
    t = clock()
    cutoff_of = lambda o: pd.Timestamp(pd.Timestamp(o) + cal.periods(gap + 1), tz="UTC")
    pick = lambda d: d[d.unique_id.map(model_of).to_numpy() == d.model.to_numpy()]
    if v2:                             # sigma: mean |lag-1 diff| of the history the demand class is taken from
        sigma = P.scales(fr, bt[0], pd.Timestamp(bt[0] + cal.periods(gap + 1), tz="UTC")).mase_scale
        score = lambda d: FC.prequential_v2(d, cutoff_of, sigma, seg_of, C.POLICY_V9, cal.name, zero_lower=zl)
    else:
        score = lambda d: FC.prequential_v9(d, cutoff_of, C.POLICY_V9, cal.name)
    # Memory (SCALE_PATH 8.4): no concatenated copy of every backtest + tail row. Each model's rows are the ok cv rows then
    # the ok tail rows of that model, in their order: exactly its group of the former concat([cv, tl]) -> groupby(model).
    ok_cv, ok_tl = _ok(cv), _ok(tl)
    mcv, mtl = cv.model.to_numpy(), tl.model.to_numpy()
    sel_parts, ranges = [], []
    for m in sorted(set(mcv[ok_cv]) | set(mtl[ok_tl])):
        g = pd.concat([cv[ok_cv & (mcv == m)], tl[ok_tl & (mtl == m)]], ignore_index=True)
        sm = score(g)
        c = _clip(sm[["unique_id", "origin", "horizon"] + [f"{a}_{L}" for L in C.LEVELS_V8 for a in ("lo", "hi")]].copy(), nonneg)
        ranges.append((c if v2 else c.drop(columns=["lo_50", "hi_50"])).assign(model=m))   # v1: 50 % used by no later table or file
        sel_parts.append(pick(sm.assign(model=m)))
        del sm, c, g
    ranges = pd.concat(ranges, ignore_index=True) if ranges else pd.DataFrame(columns=["model", "unique_id", "origin", "horizon"])
    is_sel = lambda d: d.unique_id.map(model_of).to_numpy() == d.model.to_numpy()
    sel_rows = pd.concat([cv[ok_cv & is_sel(cv)], tl[ok_tl & is_sel(tl)]], ignore_index=True)
    del ok_cv, ok_tl, mcv, mtl
    scored_sel = pd.concat(sel_parts, ignore_index=True).drop(columns="model") if sel_parts else pd.DataFrame()
    del sel_parts
    scored_sel = scored_sel.sort_values(["horizon", "origin", "unique_id"], kind="mergesort").reset_index(drop=True) if len(scored_sel) else scored_sel
    record = C.record_v9(scored_sel, C.POLICY_V9, h)
    issue_cut = sel_rows.available_at.max() if len(sel_rows) else decision_cutoff
    frozen_lite = {"policy": C.POLICY_V9, "frequency": cal.name, "radii": [], "series": set(panel.ids), "sha256": frozen_sha}
    issue_cal = FC.issue_calibration_v2(sel_rows, frozen_lite, issue_cut, sigma, seg_of, zl, cspec["id"]) if v2 else \
        FC.issue_calibration_v9(sel_rows, frozen_lite, issue_cut)
    T["calibration"] = clock() - t
    P._progress(params, T)
    # ---- holdout per class: every candidate, the rule-1 choice and the rule-2 choice
    t = clock()
    hold = tl[tl.origin.isin([o.to_datetime64() for o in ho]) & (tl.ds > cut_end) & tl.y.notna() & ~tl.imputed.astype(bool)
              & ~tl.stockout.astype(bool)]
    hold = hold.merge(ranges, on=["model", "unique_id", "origin", "horizon"], how="left")
    hold = hold.assign(segment=hold.unique_id.map(seg_of).to_numpy())
    own = spec["selection_name"] if spec else "rule2_selection"
    ch = [pick(hold).assign(model=own)]
    if shadow:
        ch.append(hold[hold.model == shadow["selected"]].assign(model="rule1_selection"))
    if spec:
        m2 = seg_of.map(shadow2)
        ch.append(hold[hold.unique_id.map(m2).to_numpy() == hold.model.to_numpy()].assign(model="rule2_selection"))
    hold2 = pd.concat([hold] + ch, ignore_index=True)
    per_class = {}
    for seg in segments:
        ok = [m for m in models if applies_to(m, seg, cal, slow)] + ["rule1_selection", "rule2_selection"] + ([own] if spec else [])
        g = hold2[(hold2.segment == seg) & hold2.model.isin(ok)]
        pop, comp = like_for_like_h(g, sc) if len(g) else ({"points": 0, "series": 0}, {})
        per_class[seg] = {"population": pop, "comparable": comp}
    overall_models = ["rule1_selection", "rule2_selection", cal.seasonal_model] + [m for m in ("ets_theta", LGBM) if m in models]
    if spec:                           # every candidate that exists for every class (not the slow-only ones)
        overall_models = [own] + overall_models + [m for m in models if m not in overall_models and m not in K.slow_only(cal)
                                                   and not set(K.COMBINATIONS.get(m, ())) & K.slow_only(cal)]
    overall = like_for_like_h(hold2[hold2.model.isin(overall_models)], sc)
    del hold, hold2, ch
    T["holdout"] = clock() - t
    # ---- the two large CSVs, before the issue, so the frames behind them are freed first (memory; same bytes)
    t = clock()
    keep = set(sel_by_seg.values()) | {cal.seasonal_model, K.moving_average(cal)} | ({shadow["selected"]} if shadow else set()) \
        | (set(shadow2.values()) if spec else set())
    cv_write, keep, file_note = forecast_file_models(params, sel_by_seg, cal, keep)       # D5.3
    write_forecasts(out / "evaluation_forecasts.csv", cv if cv_write is None else cv[cv.model.isin(cv_write)],
                    tl[tl.model.isin(keep)], ranges, seg_of, FORECAST_COLS_V2 if v2 else FORECAST_COLS)
    del cv, tl, ranges
    pr = scored_sel
    for c in ("origin", "ds"):
        if c in pr:
            pr[c] = P._day(pr[c])
    pr.to_csv(out / "prequential_ranges.csv", index=False, float_format="%.6f")
    del pr, scored_sel, sel_rows
    T["write_forecasts"] = clock() - t
    pool.keep(K.parts(set(sel_by_seg.values())))       # the issue needs only the selected models' fitted state
    # ---- issue: each segment's model
    t = clock()
    contract = {"schema": SCH, "rule": RULE["id"], "selected_by_segment": sel_by_seg, "selection_sha256": frozen_sha,
                "segments": {k: v for k, v in seg_of.items()}, "nonnegative": sorted(nonneg), "lgbm_objective": obj,
                "issue_calibration": issue_cal,
                "record_by_horizon": [{k: x.get(k) for k in ("horizon", "status", "coverage_pct", "n")} for x in record["by_horizon"]],
                "series_flags": record["series_flags"], "settings": model_settings, "frequency": cal.name, "horizon": h, "gap": gap}
    if spec:
        contract["clip_point_nonnegative"] = sorted(spec["clipped"])
    if v2:
        contract["calibration"] = cspec
    contract["sha256"] = P._sha(contract)
    (out / "scale_issue_calibration.json").write_text(json.dumps(contract, indent=1, default=str) + "\n")
    issued, isk, fits_issue = issue_forecast2(panel, pool, glob, contract, cal, s)
    T["issue"] = clock() - t
    P._progress(params, T)
    # ---- write
    t = clock()
    uncertainty = {**record, "issue_calibration": {k: v for k, v in issue_cal.items() if k != "radii"},
                   "issue_radii": len(issue_cal["radii"]), "policy": C.POLICY_V9,
                   "holdout_coverage_by_class": {seg: {m: {k: v.get(k) for k in ("coverage_80", "ranged_80", "coverage_90", "ranged_90")}
                                                       for m, v in x["comparable"].items()} for seg, x in per_class.items()},
                   "scope": "Prequential record (calibration.prequential_v9 / record_v9, unchanged arithmetic) on each "
                            "series' SELECTED model (its segment's choice), backtest + tail origins. Lower bounds clipped at 0 "
                            "for non-negative series after scoring (coverage of non-negative actuals unchanged). Coverage per "
                            "class is the holdout coverage, reported, not a validation verdict."}
    if v2:
        uncertainty["calibration"] = cspec
        uncertainty["scope"] = scope_v2(calib)
    report = {"schema": SCH, "engine": "scale",
              "population": {"backtest_origins": [str(o.date()) for o in bt], "tail_origins": [str(o.date()) for o in tail],
                             "holdout_from": str((cut_end + cal.step).date()), "holdout_origins": [str(o.date()) for o in ho],
                             "series": len(panel.ids), "horizon": h, "gap": gap, "frequency": cal.name, **panel.info, **lag},
              "settings": model_settings, "rule": RULE, "demand_classes": CL.summary(cl), "lgbm_objective": obj,
              "selection": {"selected_by_segment": sel_by_seg, "segments": {k: {kk: v[kk] for kk in ("series", "selected", "baseline", "reason")}
                                                                             for k, v in segments.items()},
                            "frozen_sha256": frozen_sha, "rule": RULE, "rule1_shadow": shadow,
                            **({"rule2_shadow": frozen["rule2_shadow"], "accuracy_tier": spec["tier"]} if spec else {})},
              "cross_validation": {seg: {"comparable_population": v["comparable_population"], "comparable": v["cv_comparable"]}
                                   for seg, v in segments.items()},
              "uncertainty": uncertainty, "holdout": {"by_class": per_class, "overall": {"population": overall[0], "comparable": overall[1]}},
              "fits": {"backtest": fits_bt, "tail": fits_tail, "issue": fits_issue},
              "skipped": {"count": len(skipped) + len(isk), "by_reason": P._count(skipped + isk)}}
    if file_note:
        report["forecast_file"] = file_note
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    (out / "uncertainty_report.json").write_text(json.dumps(uncertainty, indent=1, default=str) + "\n")
    issued.to_csv(out / "issued_forecast.csv", index=False, float_format="%.6f")
    T["write"] = clock() - t
    exe = pool.stats()
    T["total"] = clock() - t0
    timing = {"seconds": P._round(T), "series": len(panel.ids), "execution": {**exe, "chunk_size": s["chunk_size"], "lgbm_threads": LGBM_THREADS if use_lgbm else None},
              "note": "wall-clock seconds and execution of this run; the only output that differs between runs of the same "
                      "input with different worker counts or chunk sizes"}
    (out / "scale_timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    outputs = ["evaluation_report.json", "selection_frozen.json", "demand_classes.csv", "evaluation_forecasts.csv",
               "uncertainty_report.json", "prequential_ranges.csv", "scale_issue_calibration.json", "issued_forecast.csv", "scale_timing.json"]
    return {"outputs": outputs, "timing": timing,
            "summary": {"engine": "scale", "frequency": cal.name, "horizon": h, "gap": gap, "selected": sel_by_seg,
                        "selected_by_segment": sel_by_seg, "frozen_sha256": frozen_sha, "rule": RULE["id"],
                        "demand_classes": CL.summary(cl)["share"], "rule1_shadow": shadow and shadow["selected"],
                        "origins": len(bt), "uncertainty_status": record["status"], "seconds": round(T["total"], 2)}}


def scope_v2(calib: str) -> str:
    """uncertainty_report scope text of a pooled calibration run (v2 text unchanged)."""
    s = ("Prequential record (record_v9, unchanged) on each series' SELECTED model, backtest + tail origins, "
                                "ranges by scale calibration v2 (SCALE_PATH §9: pooled per demand class and horizon, scaled signed "
                                "errors, two one-sided split-conformal quantiles). Lower bounds clipped at 0 for non-negative "
                                "series after scoring. Coverage per class is the holdout coverage, reported, not a validation verdict.")
    if calib == "v3":
        s += (" Scale calibration v3 (SCALE_PATH §10): for the intermittent and lumpy classes the lower bound is 0 at every "
              "level and only the upper quantile is used; every other class exactly v2.")
    return s


FORECAST_COLS = ["split", "model", "origin", "unique_id", "demand_class", "ds", "horizon", "yhat", "lo_80", "hi_80", "lo_90", "hi_90",
                 "y", "imputed", "stockout"]
FORECAST_COLS_V2 = FORECAST_COLS[:FORECAST_COLS.index("y")] + ["lo_50", "hi_50"] + FORECAST_COLS[FORECAST_COLS.index("y"):]   # v2 also writes 50 %


WRITE_ROWS = 250_000


FORECAST_ROWS = ("all", "used")   # params["scale_forecast_rows"]; "all" (the default) keeps the case's file byte for byte


def forecast_file_models(params: dict, sel_by_seg: dict, cal, keep: set) -> tuple[set | None, set, dict | None]:
    """D5.3: which models' rows evaluation_forecasts.csv holds. "all": every model's cross-validation rows and the tail rows
    of `keep` (unchanged). "used" (the product's evaluation): only the models a screen or a later job reads, i.e. each
    demand class's selected model, the seasonal baseline and the moving average, in both blocks. Every row written is the
    same line as in "all"; the report says which models were left out. Returns (cv models or None = all, tail models, note)."""
    rows = params.get("scale_forecast_rows", "all")
    if rows not in FORECAST_ROWS:
        raise SystemExit(f"scale_forecast_rows must be one of {', '.join(FORECAST_ROWS)}")
    if rows == "all":
        return None, set(keep), None
    used = set(sel_by_seg.values()) | {cal.seasonal_model, K.moving_average(cal)}
    return used, set(keep) & used, {"rows": "used", "models": sorted(used),
                                    "note": "evaluation_forecasts.csv holds the rows of these models only (the selected model "
                                            "of each demand class, the seasonal baseline and the moving average); the other "
                                            "candidates' rows were scored in this run and are summarised in this report, not stored"}


def write_forecasts(path: Path, cv: pd.DataFrame, tl_kept: pd.DataFrame, ranges: pd.DataFrame, seg_of: pd.Series,
                    cols: list = FORECAST_COLS) -> None:
    """evaluation_forecasts.csv: the cv block, then the tail block (with its ranges), each sorted by model, series, origin,
    period. Written block by block instead of concatenating both first: "cv" < "tail", so this is the order of one stable
    sort by (split, model, unique_id, origin, ds), and the bytes are the same (sha256-checked, SCALE_PATH 8.4 Memory)."""
    def block(d: pd.DataFrame, split: str, path_mode: str) -> None:
        d = d.reindex(columns=[c for c in cols if c not in ("split", "demand_class")])   # one copy, then in place
        d.insert(0, "split", split)
        d.insert(cols.index("demand_class"), "demand_class", d.unique_id.map(seg_of).to_numpy())
        d["origin"], d["ds"] = P_day(d.origin), P_day(d.ds)
        d.index = pd.RangeIndex(len(d))
        keys = ["model", "unique_id", "origin", "ds"]
        order = d[keys].sort_values(keys, kind="mergesort").index.to_numpy()       # the same stable sort, on the keys only
        for i in range(0, max(len(order), 1), WRITE_ROWS):                         # written in slices: no sorted full copy
            d.take(order[i:i + WRITE_ROWS]).to_csv(path, index=False, header=path_mode == "w" and i == 0,
                                                   mode=path_mode if i == 0 else "a", float_format="%.6f")
    block(cv, "cv", "w")
    block(tl_kept.merge(ranges, on=["model", "unique_id", "origin", "horizon"], how="left"), "tail", "a")


def P_day(col):
    from .pipeline import _day
    return _day(col)


def issue_forecast2(panel: Panel, pool: SeriesPool, glob, contract: dict, cal: Calendar, s: dict) -> tuple[pd.DataFrame, list, int]:
    """Each series: its segment's model from the last period (re-estimated when issue_refit), ranges from the issue radii
    (additive radius levels, as pipeline.issue_forecast), lower bounds clipped at 0 for non-negative series."""
    h, gap = int(contract["horizon"]), int(contract["gap"])
    seg_of = pd.Series(contract["segments"])
    sel = contract["selected_by_segment"]
    model_of = seg_of.map(sel)
    need, applies = set(), {}
    for seg, m in sel.items():
        for p in K.parts([m]):
            need.add(p); applies.setdefault(p, set()).add(seg)
    refit = {0} if s["issue_refit"] else set()
    sec = {}
    fc, skipped, fits = _roll(pool, glob, sorted(need), [panel.last()], refit, sec, panel, applies)
    fc = P_combine(fc, sorted(set(sel.values())))
    clip = set(contract.get("clip_point_nonnegative") or [])      # scale-rule-3 combinations (absent for rule 2)
    if clip:
        m = fc.model.isin(clip).to_numpy() & fc.unique_id.isin(set(contract["nonnegative"])).to_numpy()
        fc.loc[m, "yhat"] = np.maximum(fc.loc[m, "yhat"].to_numpy(float), 0.0)
    fc = fc[fc.unique_id.map(model_of).to_numpy() == fc.model.to_numpy()]
    cid = contract.get("calibration", {}).get("id")
    two = cid in (FC.V2["id"], FC.V3["id"])                   # v2 / v3 entries: lower_levels / upper_levels
    three = cid == FC.V3["id"]                                # v3: lower_zero entries issue a lower bound of 0
    lv = lambda x, k: x.get(k) or x["radius_levels"]
    rad = pd.DataFrame([{"unique_id": x["node"], "horizon": int(x["horizon"]), **{f"r{L}": lv(x, "upper_levels")[str(L)] for L in (50, 80, 90)},
                         **({f"d{L}": lv(x, "lower_levels")[str(L)] for L in (50, 80, 90)} if two else {}),
                         **({"z0": bool(x.get("lower_zero"))} if three else {}),
                         "method": x["method"], "scores": x.get("scores")} for x in contract["issue_calibration"]["radii"]
                        if x.get("kind") == "leaf" and (x.get("radius_levels") or x.get("upper_levels"))],
                       columns=["unique_id", "horizon", "r50", "r80", "r90"] + (["d50", "d80", "d90"] if two else []) + (["z0"] if three else [])
                       + ["method", "scores"])
    fc = fc.merge(rad, on=["unique_id", "horizon"], how="left")
    rec = {int(x["horizon"]): x for x in contract["record_by_horizon"]}
    flagged = set(contract["series_flags"])
    nonneg = fc.unique_id.isin(set(contract["nonnegative"])).to_numpy()
    out = pd.DataFrame({"unique_id": fc.unique_id, "demand_class": fc.unique_id.map(seg_of).to_numpy(),
                        "origin": pd.to_datetime(fc.origin).dt.date.astype(str), "period": pd.to_datetime(fc.ds).dt.date.astype(str),
                        "horizon": fc.horizon, "model": fc.model, "forecast": fc.yhat})
    for L, col in ((50, "50"), (80, None), (90, "90")):
        lo, hi = (fc.yhat - fc[f"d{L}" if two else f"r{L}"]).to_numpy(float), (fc.yhat + fc[f"r{L}"]).to_numpy(float)
        lo = np.where(nonneg & np.isfinite(lo), np.maximum(lo, 0.0), lo)
        if three:
            lo = np.where(fc.z0.fillna(False).to_numpy(bool) & np.isfinite(lo), 0.0, lo)
        out[f"lo_{col}" if col else "lo"], out[f"hi_{col}" if col else "hi"] = lo, hi
    out["level"] = 80
    out["method"] = fc.method.fillna("range not available").to_numpy()
    passed = fc.horizon.map(lambda k: rec.get(int(k), {}).get("status") == "passed held-out coverage")
    out["validation_scope"] = np.where(passed & ~fc.unique_id.isin(flagged) & fc.r80.notna(), "pooled leaf", "not validated")
    out["record_coverage_pct"] = fc.horizon.map(lambda k: rec.get(int(k), {}).get("coverage_pct")).to_numpy()
    out["record_n"] = fc.horizon.map(lambda k: rec.get(int(k), {}).get("n")).to_numpy()
    out["calibration_sha256"] = contract["sha256"]
    return out.sort_values(["unique_id", "horizon"], kind="mergesort").reset_index(drop=True), skipped, fits


def P_combine(fc, models):
    from .pipeline import combine
    return combine(fc, models)


def issue2(data: Path, out: Path, params: dict, contract: dict) -> dict:
    """Standalone issue for a scale-rule-2 contract (hash checked by pipeline.issue)."""
    from . import pipeline as P
    from .panel import load
    from .roll import chunks
    from ..calendar import of
    cal = of(params)
    s = {**contract["settings"], "chunk_size": int(params["scale_chunk_size"]) if params.get("scale_chunk_size") else None,
         "workers": P.workers(params)}
    P.local_exog(s, data)
    panel = load(data, params.get("answers") or {}, cal, pd.Timestamp(params["issued_at"]) if params.get("issued_at") else None)
    seg = pd.Series(contract["segments"])
    unknown = sorted(set(panel.ids) - set(seg.index))
    panel.segment = seg.reindex(panel.ids).fillna("unclassified").to_numpy(object)
    s["chunk_size"] = P.chunk_size_for(len(panel.ids), s, params)
    opts = {"ets_search": s["ets_search"], "context": s["context"]}
    pool = SeriesPool(panel, chunks(len(panel.ids), s["chunk_size"]), cal, int(contract["gap"]), int(contract["horizon"]), opts,
                      s["workers"], params.get("scale_start_method"))
    glob = GlobalLGBM(panel, cal, int(contract["gap"]), int(contract["horizon"]), LGBM_THREADS, contract["lgbm_objective"],
                      s.get("lgbm_scale", "season"), exog_of(s)) \
        if LGBM in set(K.parts(set(contract["selected_by_segment"].values()))) else None
    try:
        issued, skipped, _ = issue_forecast2(panel, pool, glob, contract, cal, s)
    finally:
        pool.close()
    issued.to_csv(out / "issued_forecast.csv", index=False, float_format="%.6f")
    return {"outputs": ["issued_forecast.csv"], "summary": {"engine": "scale", "rule": contract["rule"], "selected_by_segment": contract["selected_by_segment"],
                                                          "rows": int(len(issued)), "skipped": len(skipped), "unclassified_series": len(unknown),
                                                          "calibration_sha256": contract["sha256"]}}
