"""Scale path evaluate + issue (SCALE_RESEARCH_2026-11-14 §5.3 step 1: changes 1, 2 and 6).

Timeline (periods of the run's Calendar; h = horizon, g = gap, H = holdout, B = origins, s = spacing):
  backtest   B origins o_1 .. o_B, s apart, the last one's final target is the last period before the holdout;
             every candidate forecasts at each; parameters re-estimated at o_1, o_(1+k), ... (k = refit) and rolled
             forward in between. The selection rule is scored on these forecasts and frozen (sha256) before anything
             later is forecast.
  tail       every origin after o_B (s apart, plus the holdout origins of the default path) whose 1-step target is
             published, for the selected model and the baselines only, rolled forward from the backtest fits: no new
             estimation. Its targets inside the holdout are the holdout comparison.
  ranges     calibration.prequential_v9 / record_v9 / issue_calibration_v9, called unchanged, on the selected model's
             backtest + tail errors: at each origin the range uses only errors whose targets were already published.
             With fewer origins than the default path (36 + later) there are fewer scores per series and horizon; the
             verdict is reported with its n and is usually "not validated" on short runs. That is stated, not hidden.
  issue      the selected model re-estimated on all published data at the last period, ranges from the issue-time
             radii.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import calibration as C
from . import fastcal as FC
from ..baseline import check_gap, enough_history
from ..calendar import Calendar, horizon, of
from . import candidates as K
from .panel import Panel, load
from .pool import MAX_WORKERS, SeriesPool
from .roll import chunks, frame

# Defaults per calendar: origins B, refit every k origins, spacing between origins, AutoETS search, context cap (periods
# of history a model sees; None = all). Weekly measured in docs/forecast/scale-bench/sweep.json (1,000 synthetic series):
# restricted ETS 15 % less time at equal backtest MASE; refit 8 (one fit per backtest) 32 % less time than refit 4 at equal
# accuracy, refit 1 no better; a 156-week context cap was faster but 1.6 % worse on holdout MASE, so no cap. Daily and
# monthly values are NOT measured yet (same shape, refit kept at about half the origins).
DEFAULTS = {"weekly": {"origins": 8, "refit": 8, "spacing": 1, "ets_search": "restricted", "context": None},
            "daily": {"origins": 8, "refit": 4, "spacing": 5, "ets_search": "restricted", "context": None},
            "monthly": {"origins": 6, "refit": 3, "spacing": 1, "ets_search": "restricted", "context": None},
            "chunk_size": 1000, "chunks_per_worker": 4, "issue_refit": True, "workers": 1}
RULE = {"id": "scale-rule-1", "version": "scale-1", "metric": "mase", "population": "like_for_like",
        "select": "lowest MASE among candidates that beat the best valid simple baseline by >= 5%",
        "otherwise": "keep the best baseline", "min_improvement": 0.05,
        "derived_from": "evaluate.RULE version 2 (same logic, copied); NOT the frozen product rule v2: scored on the scale "
                        "path's backtest (fewer origins, refit schedule, no AutoCES), so results are not comparable with v2",
        "holdout": "tail forecasts after the frozen choice; evaluated once"}
SCHEMA = "scale-path-1"
RULES = ("scale-rule-1", "scale-rule-2", "scale-rule-3")      # params["scale_rule"]
DEFAULT_RULE = "scale-rule-3"   # SCALE_PATH §8.3 decision D, measured on fresh panels (§8.4): scale-rule-3 (tier standard, no CES). Rules 1 and 2 stay runnable by params["scale_rule"]


def rule_of(params: dict) -> str:
    r = params.get("scale_rule", DEFAULT_RULE)
    if r not in RULES:
        raise SystemExit(f"scale path: scale_rule must be one of {RULES}")
    return r


def settings(params: dict, cal: Calendar) -> dict:
    d = DEFAULTS[cal.name]
    s = {k: params.get(f"scale_{k}", d[k]) for k in ("origins", "refit", "spacing", "ets_search", "context")}
    s["chunk_size"] = int(params["scale_chunk_size"]) if params.get("scale_chunk_size") else None   # None: chunk_size_for
    s["issue_refit"] = bool(params.get("scale_issue_refit", DEFAULTS["issue_refit"]))
    s["workers"] = workers(params)
    s["start_method"] = params.get("scale_start_method")
    s["origins"], s["refit"], s["spacing"] = int(s["origins"]), int(s["refit"]), int(s["spacing"])
    s["context"] = None if s["context"] in (None, 0, "none") else int(s["context"])
    if params.get("scale_lgbm_scale", "season") != "season":     # D6: only when asked, so the default settings (and every
        s["lgbm_scale"] = params["scale_lgbm_scale"]               # pinned hash of a default run) stay as they were
        from .globalml import SCALES
        if s["lgbm_scale"] not in SCALES:
            raise SystemExit(f"scale path: scale_lgbm_scale must be one of {', '.join(SCALES)}")
    if params.get("scale_lgbm_exog"):                             # D9: added columns, only when asked (default path unchanged)
        e = params["scale_lgbm_exog"]
        s["lgbm_exog"] = {"path": str(e["path"]), "sha256": str(e["sha256"]), "known": sorted(e.get("known") or [])}
        if e.get("price"):                                        # D12: the price group was used (rebuilt at each issue)
            s["lgbm_exog"]["price"] = e["price"]
    if s["origins"] < 1 or s["refit"] < 1 or s["spacing"] < 1 or s["ets_search"] not in K.ETS_MODELS:
        raise SystemExit("scale path: origins, refit and spacing must be >= 1; ets_search full or restricted")
    return s


EXECUTION = ("chunk_size", "workers", "start_method", "chunks_per_worker")     # how a run is executed, never part of a result file


def workers(params: dict) -> int:
    """params["workers"] (or scale_workers): worker processes for the statistical fits; 1 = in-process (step 1)."""
    w = params.get("workers", params.get("scale_workers", DEFAULTS["workers"]))
    w = int(w)
    if not 1 <= w <= MAX_WORKERS:
        raise SystemExit(f"scale path: workers must be 1..{MAX_WORKERS}")
    return w


def chunk_size_for(n_series: int, s: dict, params: dict) -> int:
    """Series per chunk. One worker: 1,000 (step 1). W workers: n / (W x chunks_per_worker), so every worker owns several
    chunks and the static chunk -> worker assignment stays balanced (measured: docs/forecast/SCALE_PATH.md §6)."""
    if s.get("chunk_size"):
        return int(s["chunk_size"])
    if s["workers"] == 1:
        return DEFAULTS["chunk_size"]
    cpw = int(params.get("scale_chunks_per_worker", DEFAULTS["chunks_per_worker"]))
    return max(1, min(DEFAULTS["chunk_size"], math.ceil(n_series / (s["workers"] * max(1, cpw)))))


def _r(v, n=6):
    return None if v is None or not math.isfinite(float(v)) else round(float(v), n)


def scales(fr: pd.DataFrame, end, cutoff) -> pd.DataFrame:
    """Per series in-sample scales on published history up to `end`: MASE (mean |lag-1 diff|) and RMSSE (mean sq)."""
    g = fr[(fr.ds <= end) & fr.available_at.notna() & (fr.available_at <= cutoff)]
    d = g.groupby("unique_id")["y"].diff()
    t = pd.DataFrame({"unique_id": g.unique_id, "a": d.abs(), "q": d * d}).dropna()
    s = t.groupby("unique_id").agg(mase_scale=("a", "mean"), rmsse_scale=("q", "mean"))
    return s.where(s > 0)


def metrics(df: pd.DataFrame, sc: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0, "mae": None, "bias": None, "mase": None, "rmsse": None, "coverage": None, "mean_width": None}
    err = df.yhat - df.y
    s = sc.reindex(df.unique_id)
    mase = (err.abs().to_numpy() / s.mase_scale.to_numpy())
    per = pd.DataFrame({"u": df.unique_id.to_numpy(), "q": (err * err).to_numpy()}).groupby("u").q.mean()
    rmsse = np.sqrt(per / sc.rmsse_scale.reindex(per.index))
    ranged = df.dropna(subset=["lo", "hi"]) if "lo" in df else df.iloc[0:0]
    return {"n": int(len(df)), "mae": _r(err.abs().mean(), 4), "bias": _r(err.mean(), 4),
            "mase": _r(np.nanmean(mase), 4) if np.isfinite(mase).any() else None,
            "rmsse": _r(np.nanmean(rmsse), 4) if np.isfinite(rmsse).any() else None,
            "coverage": _r(((ranged.y >= ranged.lo) & (ranged.y <= ranged.hi)).mean(), 4) if len(ranged) else None,
            "mean_width": _r((ranged.hi - ranged.lo).mean(), 4) if len(ranged) else None}


def like_for_like(scored: pd.DataFrame, sc: pd.DataFrame) -> tuple[dict, dict]:
    keys = ["unique_id", "origin", "ds"]
    n_models = scored.model.nunique()
    counts = scored.groupby(keys, sort=False).model.transform("nunique")
    common = scored[counts == n_models]
    pts = common[keys].drop_duplicates()
    pop = {"points": int(len(pts)), "series": int(pts.unique_id.nunique())}
    return pop, {m: metrics(g, sc) for m, g in common.groupby("model", sort=True)}


def select(comparable: dict, cal: Calendar) -> dict:
    """evaluate.select's logic (copied, unchanged arithmetic) under RULE scale-rule-1."""
    valid = lambda v: isinstance(v.get("mase"), (int, float)) and math.isfinite(v["mase"]) and v["mase"] >= 0
    base = {k: v for k, v in comparable.items() if k in K.baselines(cal) and valid(v)}
    if not base:
        raise SystemExit("no valid baseline MASE on the comparable population; a model cannot be selected")
    best = min(sorted(base), key=lambda k: base[k]["mase"]); bm = base[best]["mase"]
    win = {k: v for k, v in comparable.items() if k not in K.baselines(cal) and valid(v) and bm > 0
           and v["mase"] <= bm * (1 - RULE["min_improvement"])}
    if win:
        c = min(sorted(win), key=lambda k: win[k]["mase"])
        return {"selected": c, "reason": f"MASE {win[c]['mase']} vs {best} {bm} ({(1 - win[c]['mase'] / bm) * 100:.1f}% better)"}
    return {"selected": best, "reason": f"no candidate beat {best} (MASE {bm}) by {RULE['min_improvement'] * 100:.0f}%: the baseline stays"}


def combine(fc: pd.DataFrame, models) -> pd.DataFrame:
    """Add each requested combination as the equal-weight mean of its parts where every part forecast the point."""
    add = []
    for name in sorted(set(models) & set(K.COMBINATIONS)):
        parts = K.COMBINATIONS[name]
        p = fc[fc.model.isin(parts)]
        g = p.groupby(["unique_id", "origin", "ds", "horizon"], sort=True).agg(yhat=("yhat", "mean"), n=("model", "nunique")).reset_index()
        add.append(g[g.n == len(parts)].drop(columns="n").assign(model=name))
    keep = fc[fc.model.isin(set(models))]
    out = pd.concat([keep] + add, ignore_index=True) if add else keep
    return out.sort_values(["model", "unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)


def _roll_all(pool: SeriesPool, models, origins, refit_at, seconds, panel) -> tuple[pd.DataFrame, list, int]:
    parts, skipped, fits = pool.roll(models, origins, refit_at, seconds)
    return frame(parts, panel, origins), skipped, fits


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def evaluate(data: Path | None, out: Path, params: dict, panel: Panel | None = None, now=None) -> dict:
    if "factors" in params:          # D10: the outside-factors step (scale/factors.py), only when the engine asks
        from .factors import settings as factor_settings, step
        if factor_settings(params):
            return step(data, out, params, panel, now, evaluate)
        params = {k: v for k, v in params.items() if k != "factors"}
    T = {}; t0 = time.perf_counter(); clock = time.perf_counter
    cal = of(params)
    s = settings(params, cal)
    h, gap, holdout, _ = horizon(params, cal)
    steps = h + gap
    if panel is None:
        panel = load(data, params.get("answers") or {}, cal, now)
    fr = panel.frame()
    T["load"] = clock() - t0
    rule_id = rule_of(params)
    rule2 = rule_id != RULE["id"]                 # scale-rule-2 or scale-rule-3: the class-segment flow (rule2.py)
    if FC.calibration_of(params) != "v1" and not rule2:     # SCALE_PATH §9: v2 pools per demand class
        raise SystemExit("scale path: scale_calibration v2 / v3 needs the demand-class flow (scale-rule-2 or scale-rule-3)")
    tier = None
    if rule_id == "scale-rule-3":
        from .rule3 import tier_of
        tier = tier_of(params)
    defaults = K.default_models_rule3(cal, tier) if tier else (K.default_models_rule2(cal) if rule2 else K.default_models(cal))
    models = list(params.get("models") or defaults)
    known = set(K.registry(cal)) | set(K.COMBINATIONS) | (set(K.GLOBAL) if rule2 else set())
    unknown = set(models) - known
    if unknown:
        raise SystemExit(f"scale path: unknown models {sorted(unknown)}; available {sorted(known)}")
    if not rule2 and not K.baselines(cal) & set(models):
        raise SystemExit("scale path: the rule needs at least one baseline (naive or seasonal naive) among the models")
    if rule2 and not {cal.seasonal_model, K.moving_average(cal), "naive"} & set(models):
        raise SystemExit(f"scale path: {rule_id} needs its segment baselines (seasonal naive, moving average) or naive among the models")
    last = panel.last(); cut_end = last - cal.periods(holdout)
    o_b = cut_end - cal.periods(steps)
    bt = [o_b - cal.periods((s["origins"] - 1 - j) * s["spacing"]) for j in range(s["origins"])]
    enough_history(fr, bt[0], cal, h=h, gap=gap, holdout=holdout, n_origins=s["origins"])
    lag = check_gap(fr, gap, cal, before=bt[0])
    ho = [cut_end - cal.periods(gap) + cal.periods(h * k) for k in range(holdout // h)]
    tail, m = [], 1
    while o_b + cal.periods(m * s["spacing"]) <= last - cal.periods(gap + 1):
        tail.append(o_b + cal.periods(m * s["spacing"])); m += 1
    tail = sorted(set(tail) | {o for o in ho if o <= last - cal.periods(gap + 1)})
    opts = {"ets_search": s["ets_search"], "context": s["context"]}
    if rule2:                         # step 3a: classes first (the pool's workers need them), scale/rule2.py
        from .rule2 import evaluate2
        sp = None
        if tier:
            from .rule3 import spec
            sp = spec(tier, models)
        if params.get("scale_blocks", True):
            fr = None                 # memory (SCALE_PATH §8.6): the blocked flow never reads the long panel frame
        return evaluate2(out, params, panel, fr, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, T, t0, sp)
    t = clock()
    s["chunk_size"] = chunk_size_for(len(panel.ids), s, params)
    pool = SeriesPool(panel, chunks(len(panel.ids), s["chunk_size"]), cal, gap, h, opts, s["workers"], s["start_method"])
    T["pool_start"] = clock() - t
    _progress(params, T)
    try:
        return _evaluate(out, params, panel, fr, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0)
    finally:
        pool.close()


def _evaluate(out, params, panel, fr, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0):
    clock = time.perf_counter
    now = pd.Timestamp(panel.now, tz="UTC")
    actual = fr[fr.available_at.notna() & (fr.available_at <= now)][["unique_id", "ds", "y", "imputed", "stockout", "available_at"]]
    # ---- backtest: every candidate, refit every k origins
    t = clock(); bt_sec = {}
    refit_at = {j for j in range(len(bt)) if j % s["refit"] == 0}
    cands = K.parts(models)
    cv, skipped, fits_bt = _roll_all(pool, cands, bt, refit_at, bt_sec, panel)
    T["backtest"] = {m: v for m, v in sorted(bt_sec.items())}; T["backtest_total"] = clock() - t
    _progress(params, T)
    # ---- score and freeze the choice before any later forecast exists
    t = clock()
    cv = combine(cv, models).merge(actual, on=["unique_id", "ds"], how="left")
    decision_cutoff = pd.Timestamp(cut_end + cal.periods(gap + 1), tz="UTC")
    cv = cv[cv.y.notna() & ~cv.imputed.astype(bool) & (cv.available_at <= decision_cutoff)]
    sc = scales(fr, cut_end, decision_cutoff)
    normal = cv[~cv.stockout.astype(bool)]
    pop, comparable = like_for_like(normal, sc)
    decision = select(comparable, cal)
    by_h = {m: {int(k): metrics(v, sc) for k, v in g.groupby("horizon")} for m, g in normal.groupby("model", sort=True)}
    zeros = fr[~fr.imputed.astype(bool)].assign(z=lambda x: x.y == 0).groupby("unique_id").z.mean()
    model_settings = {k: v for k, v in s.items() if k not in EXECUTION}   # execution, never a result
    frozen = {"schema": SCHEMA, "rule": RULE, "cv_comparable": comparable, "decision": decision, "settings": model_settings,
              "models": models, "calendar": {"frequency": cal.name, "season": cal.season, "horizon": h, "gap": gap},
              "origins": [str(o.date()) for o in bt], "refit_at": sorted(refit_at), "uncertainty_policy": C.POLICY_V9["version"]}
    frozen_sha = _sha(frozen)
    (out / "selection_frozen.json").write_text(json.dumps({**frozen, "sha256": frozen_sha}, indent=1, default=str) + "\n")
    T["selection"] = clock() - t
    # ---- tail: the selected model and the baselines, rolled forward (no new estimation)
    t = clock(); tail_sec = {}
    later = sorted({decision["selected"]} | (K.baselines(cal) & set(models)))
    need = K.parts(later)
    pool.keep(need)
    tl, sk, fits_tail = _roll_all(pool, need, tail, set(), tail_sec, panel)
    skipped += sk
    tl = combine(tl, later).merge(actual, on=["unique_id", "ds"], how="left")
    T["tail"] = {m: v for m, v in sorted(tail_sec.items())}; T["tail_total"] = clock() - t
    _progress(params, T)
    # ---- ranges: the unchanged v9 scorer on out-of-sample errors only
    t = clock()
    sel = decision["selected"]
    rows = pd.concat([cv[cv.model == sel], tl[tl.model == sel]], ignore_index=True)
    rows = rows[rows.y.notna() & ~rows.imputed.astype(bool) & ~rows.stockout.astype(bool) & rows.available_at.notna()]
    cutoff_of = lambda o: pd.Timestamp(pd.Timestamp(o) + cal.periods(gap + 1), tz="UTC")
    scored = FC.prequential_v9(rows, cutoff_of, C.POLICY_V9, cal.name)     # = C.prequential_v9, batched (tested)
    T["calibration_prequential"] = clock() - t; t2 = clock()
    record = C.record_v9(scored, C.POLICY_V9, h)
    issue_cut = rows.available_at.max() if len(rows) else decision_cutoff
    frozen_lite = {"policy": C.POLICY_V9, "frequency": cal.name, "radii": [], "series": set(panel.ids), "sha256": frozen_sha}
    issue_cal = FC.issue_calibration_v9(rows, frozen_lite, issue_cut)     # = C.issue_calibration_v9, batched (tested)
    T["calibration_record_issue"] = clock() - t2; T["calibration"] = clock() - t
    _progress(params, T)
    # ---- holdout: targets after the cut, from the default path's holdout origins
    t = clock()
    hold = tl[tl.origin.isin([o.to_datetime64() for o in ho]) & (tl.ds > cut_end) & tl.y.notna() & ~tl.imputed.astype(bool)]
    if len(scored):
        rng = scored[["unique_id", "origin", "horizon", "lo_80", "hi_80"]].rename(columns={"lo_80": "lo", "hi_80": "hi"}).assign(model=sel)
        hold = hold.merge(rng, on=["model", "unique_id", "origin", "horizon"], how="left")
    else:
        hold = hold.assign(lo=np.nan, hi=np.nan)
    ho_pop, ho_comp = like_for_like(hold[~hold.stockout.astype(bool)], sc)
    T["holdout"] = clock() - t
    # ---- issue with ranges
    t = clock()
    contract = {"schema": SCHEMA, "model": sel, "selection_sha256": frozen_sha, "issue_calibration": issue_cal,
                "record_by_horizon": [{k: x.get(k) for k in ("horizon", "status", "coverage_pct", "n")} for x in record["by_horizon"]],
                "series_flags": record["series_flags"], "settings": model_settings, "frequency": cal.name, "horizon": h, "gap": gap}
    contract["sha256"] = _sha(contract)
    (out / "scale_issue_calibration.json").write_text(json.dumps(contract, indent=1, default=str) + "\n")
    issued, isk, fits_issue = issue_forecast(panel, pool, contract, cal, opts, s)
    T["issue"] = clock() - t
    _progress(params, T)
    # ---- write
    t = clock()
    uncertainty = {**record, "issue_calibration": {k: v for k, v in issue_cal.items() if k != "radii"},
                   "issue_radii": len(issue_cal["radii"]), "policy": C.POLICY_V9,
                   "scope": "Prequential record on the scale path's backtest + tail origins of the selected model (scorer "
                            "calibration.prequential_v9 / record_v9, unchanged). Fewer origins than the default path: n per "
                            "horizon is shown; a series needs minimum_series_scores errors of its own before it gets a range."}
    report = {"schema": SCHEMA, "engine": "scale",
              "population": {"backtest_origins": [str(o.date()) for o in bt], "tail_origins": [str(o.date()) for o in tail],
                             "holdout_from": str((cut_end + cal.step).date()), "holdout_origins": [str(o.date()) for o in ho],
                             "series": len(panel.ids), "horizon": h, "gap": gap, "frequency": cal.name, **panel.info, **lag},
              "settings": model_settings, "rule": RULE,
              "cross_validation": {"comparable_population": pop, "comparable": comparable, "by_horizon": by_h},
              "selection": {**decision, "frozen_sha256": frozen_sha, "rule": RULE},
              "uncertainty": uncertainty, "holdout": {"population": ho_pop, "comparable": ho_comp},
              "fits": {"backtest": fits_bt, "tail": fits_tail, "issue": fits_issue},
              "series_profile": {"zero_share": {k: _r(v, 4) for k, v in zeros.items()},
                                 "series_with_zero_share_ge_0_3": int((zeros >= 0.3).sum())},
              "skipped": {"count": len(skipped) + len(isk), "by_reason": _count(skipped + isk)}}
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    (out / "uncertainty_report.json").write_text(json.dumps(uncertainty, indent=1, default=str) + "\n")
    cols = ["split", "model", "origin", "unique_id", "ds", "horizon", "yhat", "lo", "hi", "y", "imputed", "stockout"]
    tlh = tl.merge(hold[["model", "unique_id", "origin", "horizon", "lo", "hi"]], on=["model", "unique_id", "origin", "horizon"], how="left") \
        if "lo" in hold else tl.assign(lo=np.nan, hi=np.nan)
    fo = pd.concat([cv.assign(split="cv", lo=np.nan, hi=np.nan), tlh.assign(split="tail")], ignore_index=True)[cols]
    fo["origin"], fo["ds"] = _day(fo.origin), _day(fo.ds)
    fo.sort_values(["split", "model", "unique_id", "origin", "ds"], kind="mergesort").to_csv(out / "evaluation_forecasts.csv", index=False, float_format="%.6f")
    pr = scored.copy()
    for c in ("origin", "ds"):
        pr[c] = _day(pr[c])
    pr.sort_values(["unique_id", "horizon", "origin"], kind="mergesort").to_csv(out / "prequential_ranges.csv", index=False, float_format="%.6f")
    issued.to_csv(out / "issued_forecast.csv", index=False, float_format="%.6f")
    T["write"] = clock() - t
    exe = pool.stats()
    T["total"] = clock() - t0
    timing = {"seconds": _round(T), "series": len(panel.ids), "execution": {**exe, "chunk_size": s["chunk_size"]},
              "note": "wall-clock seconds and execution (workers, chunks, memory) of this run; the only output that "
                      "differs between runs of the same input with different worker counts or chunk sizes"}
    (out / "scale_timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    outputs = ["evaluation_report.json", "selection_frozen.json", "evaluation_forecasts.csv", "uncertainty_report.json",
               "prequential_ranges.csv", "scale_issue_calibration.json", "issued_forecast.csv", "scale_timing.json"]
    return {"outputs": outputs, "timing": timing,
            "summary": {"engine": "scale", "frequency": cal.name, "horizon": h, "gap": gap, "selected": sel, "reason": decision["reason"],
                        "frozen_sha256": frozen_sha, "rule": RULE["id"], "cv_comparable": comparable, "holdout_comparable": ho_comp,
                        "origins": len(bt), "uncertainty_status": record["status"], "seconds": round(T["total"], 2)}}


def issue_forecast(panel: Panel, pool: SeriesPool, contract: dict, cal: Calendar, opts: dict, s: dict) -> tuple[pd.DataFrame, list, int]:
    """Point forecast of the contract's model from the last period, ranges from the issue-time radii (as bounds_v8 for
    the additive radius_levels form, vectorised). issue_refit (default) re-estimates on all published data, in the pool
    workers that own the series; scale_issue_refit = False rolls the backtest fit forward instead (an explicit option that
    changes the issued numbers: docs/forecast/SCALE_PATH.md §6)."""
    model, h, gap = contract["model"], int(contract["horizon"]), int(contract["gap"])
    fr_last = panel.last()
    sec = {}
    fc, skipped, fits = _roll_all(pool, K.parts([model]), [fr_last], {0} if s["issue_refit"] else set(), sec, panel)
    fc = combine(fc, [model])
    rad = pd.DataFrame([{"unique_id": x["node"], "horizon": int(x["horizon"]), **{f"r{L}": x["radius_levels"][str(L)] for L in (50, 80, 90)},
                         "method": x["method"], "scores": x.get("scores")} for x in contract["issue_calibration"]["radii"]
                        if x.get("kind") == "leaf" and x.get("radius_levels")],
                       columns=["unique_id", "horizon", "r50", "r80", "r90", "method", "scores"])
    fc = fc.merge(rad, on=["unique_id", "horizon"], how="left")
    rec = {int(x["horizon"]): x for x in contract["record_by_horizon"]}
    flagged = set(contract["series_flags"])
    out = pd.DataFrame({"unique_id": fc.unique_id, "origin": pd.to_datetime(fc.origin).dt.date.astype(str),
                        "period": pd.to_datetime(fc.ds).dt.date.astype(str), "horizon": fc.horizon, "model": model,
                        "forecast": fc.yhat})
    for L, col in ((50, "50"), (80, None), (90, "90")):
        lo, hi = fc.yhat - fc[f"r{L}"], fc.yhat + fc[f"r{L}"]
        out[f"lo_{col}" if col else "lo"], out[f"hi_{col}" if col else "hi"] = lo, hi
    out["level"] = 80
    out["method"] = fc.method.fillna("range not available")
    passed = fc.horizon.map(lambda k: rec.get(int(k), {}).get("status") == "passed held-out coverage")
    out["validation_scope"] = np.where(passed & ~fc.unique_id.isin(flagged) & fc.r80.notna(), "pooled leaf", "not validated")
    out["record_coverage_pct"] = fc.horizon.map(lambda k: rec.get(int(k), {}).get("coverage_pct"))
    out["record_n"] = fc.horizon.map(lambda k: rec.get(int(k), {}).get("n"))
    out["calibration_sha256"] = contract["sha256"]
    return out.sort_values(["unique_id", "horizon"], kind="mergesort").reset_index(drop=True), skipped, fits


def issue(data: Path, out: Path, params: dict) -> dict:
    """Standalone issue: the approved scale evaluation's scale_issue_calibration.json must be among the inputs."""
    path = data / "scale_issue_calibration.json"
    if not path.exists():
        raise SystemExit("scale issue needs the approved evaluation's scale_issue_calibration.json")
    contract = json.loads(path.read_text())
    body = {k: v for k, v in contract.items() if k != "sha256"}
    if _sha(body) != contract.get("sha256"):
        raise SystemExit("scale_issue_calibration.json differs from the approved evaluation")
    if contract.get("rule") in ("scale-rule-2", "scale-rule-3"):
        from .rule2 import issue2
        return issue2(data, out, params, contract)
    if params.get("model") and params["model"] != contract["model"]:
        raise SystemExit(f"approved model {params['model']!r} differs from the evaluation's {contract['model']!r}")
    cal = of(params)
    s = {**contract["settings"], "chunk_size": int(params["scale_chunk_size"]) if params.get("scale_chunk_size") else None,
         "workers": workers(params)}
    local_exog(s, data)
    panel = load(data, params.get("answers") or {}, cal, pd.Timestamp(params["issued_at"]) if params.get("issued_at") else None)
    s["chunk_size"] = chunk_size_for(len(panel.ids), s, params)
    opts = {"ets_search": s["ets_search"], "context": s["context"]}
    pool = SeriesPool(panel, chunks(len(panel.ids), s["chunk_size"]), cal, int(contract["gap"]), int(contract["horizon"]), opts,
                      s["workers"], params.get("scale_start_method"))
    try:
        issued, skipped, _ = issue_forecast(panel, pool, contract, cal, opts, s)
    finally:
        pool.close()
    issued.to_csv(out / "issued_forecast.csv", index=False, float_format="%.6f")
    return {"outputs": ["issued_forecast.csv"], "summary": {"engine": "scale", "model": contract["model"], "rows": int(len(issued)),
                                                          "skipped": len(skipped), "calibration_sha256": contract["sha256"]}}


def local_exog(s: dict, data: Path) -> None:
    """D10: an issue reads the evaluation's added-column table from its own inputs (staged under the same name); the
    sha256 recorded in the approved settings is checked when the table is read (globalml.exog_of)."""
    e = s.get("lgbm_exog")
    if e and (Path(data) / Path(e["path"]).name).exists():
        s["lgbm_exog"] = {**e, "path": str(Path(data) / Path(e["path"]).name)}
    e = s.get("lgbm_exog")
    if e and e.get("price"):                                      # D12: price rows from the issue's own data
        from .price import rebuild
        new = rebuild(e, data)
        if new:
            s["lgbm_exog"] = new


def _count(skipped: list[dict]) -> dict:
    out: dict[str, int] = {}
    for x in skipped:
        key = f"{x['model']}: {x['reason']}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _day(col) -> pd.Series:
    """Dates as YYYY-MM-DD strings (same text as .dt.date.astype(str), vectorised)."""
    v = pd.to_datetime(col).to_numpy("datetime64[ns]").astype("datetime64[D]")
    return pd.Series(np.datetime_as_string(v, unit="D"), index=col.index, dtype=object)


def _progress(params: dict, T: dict) -> None:
    """Optional: seconds so far to params["scale_progress_file"] (outside the output folder), so a benchmark stopped at
    its time limit still reports which steps finished. Never read back; not an output of the run."""
    if params.get("scale_progress_file"):
        Path(params["scale_progress_file"]).write_text(json.dumps(_round(T), indent=1) + "\n")


def _round(T):
    return {k: (_round(v) if isinstance(v, dict) else round(float(v), 3)) for k, v in T.items()}
