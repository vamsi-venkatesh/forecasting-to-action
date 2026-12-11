"""Scale path, demand-class flow (scale-rule-2 / scale-rule-3) with calibration v1, v2 or v3, run in blocks of series so the parent's
memory grows slowly with the number of series (SCALE_PATH §8.6). Same files, byte for byte, as rule2._run (sha256 at 2,000
and 10,000 series, 1 and 6 workers; tests: several blocks = one block).

What the parent holds, instead of long pandas frames of every candidate x origin x horizon row:
  cubes      per model, one float64 array [series, origin, horizon] of point forecasts (NaN = no forecast) and a bool
             presence array; the actuals once per [series, origin, horizon] (y, imputed, stock-out, published at). A row
             of the old frames is one cell; the old frames' row order (model, series, origin, horizon) is the cubes' C
             order, so every mean below is taken over the very same array in the very same order as before.
  blocks     consecutive pool chunks. Per block the pool rolls only that block's chunks (the next block is sent before
             this one is processed, so the workers keep fitting), the block's long frame is built exactly as before
             (roll.frame, pipeline.combine, the rule's clip) and scattered into the cubes; the per-series steps (the range
             scorer, the issue calibration) run per block. Each series' result depends only on its own rows; the two
             values those steps take across series (the calibration window's origins, the latest target) are computed
             from all blocks first and passed in (fastcal keep / issue_calibration_v9_blocks). Calibrations v2 / v3
             (SCALE_PATH §9, §10) pool errors ACROSS series per demand class: their pooled quantiles are computed from the
             cubes of every series first (pools below), then each block's rows get their bounds from them.
  disk       each candidate's tail ranges [4 bounds, series, origin, horizon] go to an .npy file in the run's work folder
             (params scale_work_dir, else a temporary folder; removed at the end) and are read back for the forecasts CSV.
Global numbers (selection RMSSE / MASE per segment, the holdout tables, the prequential record) are computed by the
unchanged functions (pipeline.metrics, rule2.holdout_metrics, calibration.record_v9) on frames rebuilt from the cubes with
the same values in the same order. The global LightGBM trains on every series exactly as before (globalml unchanged).
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import calibration as C
from . import candidates as K
from . import classify as CL
from . import fastcal as FC
from . import rule2 as R2
from .globalml import NAME as LGBM, THREADS as LGBM_THREADS, GlobalLGBM, exog_of
from .panel import NEVER
from .roll import chunks, frame, origin_grid

BLOCK_SERIES = 5_000           # series per block (execution setting, params scale_block_series; never changes a result)
BOUNDS = ("lo_80", "hi_80", "lo_90", "hi_90")      # v1 ranges kept per candidate (50 % is used by no later table or file)
SBOUNDS = tuple(f"{a}_{L}" for L in C.LEVELS_V8 for a in ("lo", "hi"))


class LGBMFirst:
    """The global LightGBM's backtest, tail and issue calls made at once, in the run's order, on one GlobalLGBM (so the
    tail rolls the backtest fit forward and the issue re-estimates, or not, exactly as during the run). roll() then hands
    each stored result to the call with the same origins and refit set, as GlobalLGBM.roll would have returned it."""

    def __init__(self, glob: GlobalLGBM, cal, bt, s: dict, tail, last):
        self.res = {}
        calls = ((bt, {j for j in range(len(bt)) if j % s["refit"] == 0}), (tail, set()), ([last], {0} if s["issue_refit"] else set()))
        for origins, refit in calls:
            sec = {}
            out, sk, fits = glob.roll(origins, refit, sec)
            self.res[self._key(origins, refit)] = (out, sk, fits, sec.get(LGBM, 0.0))

    @staticmethod
    def _key(origins, refit):
        return tuple(pd.Timestamp(o) for o in origins), frozenset(refit)

    def roll(self, origins, refit_at, seconds: dict, only=None):
        if only is not None:
            raise ValueError("LGBMFirst: every series only")
        out, sk, fits, sec = self.res.pop(self._key(origins, refit_at))
        seconds[LGBM] = seconds.get(LGBM, 0.0) + sec
        return out, sk, fits


def blocks_of(n_series: int, chunk_size: int, params: dict) -> list[list[int]]:
    """Consecutive chunk indices per block, about params scale_block_series series each (at least one chunk)."""
    n_chunks = len(chunks(n_series, chunk_size))
    per = max(1, math.ceil(int(params.get("scale_block_series") or BLOCK_SERIES) / max(1, chunk_size)))
    return [list(range(i, min(n_chunks, i + per))) for i in range(0, n_chunks, per)]


class Keys:
    """The actuals at every (series, origin, horizon) target, as the old merge with `actual` gave them."""

    def __init__(self, panel, cal, origins, gap, h):
        o64, cuts, tg = origin_grid(cal, origins, gap, h)
        self.o64, self.tg, n = o64, tg, len(panel.ids)
        J = len(origins)
        self.y = np.full((n, J, h), np.nan); self.imp = np.zeros((n, J, h), bool); self.sto = np.zeros((n, J, h), bool)
        self.av = np.full((n, J, h), NEVER, dtype=np.int64); self.act = np.zeros((n, J, h), bool)
        flat = tg.reshape(-1)
        now = int(panel.now)
        for r in range(n):
            a, b = int(panel.indptr[r]), int(panel.indptr[r + 1])
            ds = panel.ds[a:b]
            pos = np.searchsorted(ds, flat)
            hit = pos < len(ds)
            hit[hit] = ds[pos[hit]] == flat[hit]
            p = a + pos[hit]
            av = panel.avail[p]
            pub = (av != NEVER) & (av <= now)          # actual = rows with available_at known and <= now
            idx = np.flatnonzero(hit)[pub]
            p = p[pub]
            jj, kk = np.divmod(idx, h)
            self.y[r, jj, kk] = panel.y[p]; self.imp[r, jj, kk] = panel.imputed[p]; self.sto[r, jj, kk] = panel.stockout[p]
            self.av[r, jj, kk] = panel.avail[p]; self.act[r, jj, kk] = True

    def avail_ts(self, sel) -> pd.Series:
        return pd.Series(pd.to_datetime(self.av[sel], utc=True))


class Cube:
    """Point forecasts per model: yhat [series, origin, horizon] and presence."""

    def __init__(self, n, J, h):
        self.shape, self.yhat, self.has = (n, J, h), {}, {}

    def add(self, d: pd.DataFrame, uid_index: pd.Index, o_index: pd.Index) -> None:
        if not len(d):
            return
        r = uid_index.get_indexer(d.unique_id)
        j = o_index.get_indexer(pd.to_datetime(d.origin).to_numpy("datetime64[ns]"))
        k = d.horizon.to_numpy(int) - 1
        if (r < 0).any() or (j < 0).any():
            raise RuntimeError("blocks: forecast row outside the run's series or origins")
        codes, uniq = pd.factorize(d.model.to_numpy(object))
        y = d.yhat.to_numpy(float)
        for c, m in enumerate(uniq):
            sel = codes == c
            if m not in self.yhat:
                self.yhat[m] = np.full(self.shape, np.nan); self.has[m] = np.zeros(self.shape, bool)
            self.yhat[m][r[sel], j[sel], k[sel]] = y[sel]; self.has[m][r[sel], j[sel], k[sel]] = True

    def models(self):
        return sorted(self.yhat)


def _lgbm_part(g: dict | None, lo: int, hi: int) -> list[dict]:
    if g is None or not len(g["yhat"]):
        return []
    sel = (g["row"] >= lo) & (g["row"] < hi)
    return [{k: v[sel] for k, v in g.items()}] if sel.any() else []


def _roll_blocks(pool, glob, models, origins, refit_at, sec, panel, applies, blks, crange, on_block):
    """Statistical candidates block by block in the pool (the next block is sent before this one is processed), the
    global LightGBM once over every series in this process while the workers fit block 0. on_block(frame of the
    block's rows, exactly roll.frame's) is called per block in order. Returns (skipped, fits)."""
    stat = [m for m in models if m != LGBM]
    skipped, fits = [], 0
    pend = pool.roll_start(stat, origins, refit_at, applies, chunks=blks[0]) if stat else None
    g = None
    if glob is not None and LGBM in models:
        g, gsk, gf = glob.roll(origins, refit_at, sec)
        skipped += gsk; fits += gf
    for b, blk in enumerate(blks):
        parts, sk, f = pool.roll_finish(pend, sec) if stat else ([], [], 0)
        skipped += sk; fits += f
        if stat and b + 1 < len(blks):
            pend = pool.roll_start(stat, origins, refit_at, applies, chunks=blks[b + 1])
        lo, hi = crange(blk)
        on_block(frame(parts + _lgbm_part(g, lo, hi), panel, origins))
        del parts
    return skipped, fits


def _rows_of(mask: np.ndarray):
    """C-order cells of a [series, origin, horizon] mask: (r, j, k)."""
    return np.nonzero(mask)


def run(out, params, panel, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0,
        cl, seg_of, nonneg, slow, obj, use_lgbm, spec=None, pre=None, calib="v1"):
    from . import pipeline as P
    work = Path(params["scale_work_dir"]) if params.get("scale_work_dir") else Path(tempfile.mkdtemp(prefix="scale-blocks-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        return _run(out, params, panel, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0,
                    cl, seg_of, nonneg, slow, obj, use_lgbm, spec, work, pre, calib)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run(out, params, panel, cal, s, h, gap, holdout, models, last, cut_end, bt, lag, ho, tail, opts, pool, T, t0,
         cl, seg_of, nonneg, slow, obj, use_lgbm, spec, work, pre=None, calib="v1"):
    from . import pipeline as P
    pooled = calib in ("v2", "v3")                 # SCALE_PATH §9 / §10; v1 = calibration v9 arithmetic
    cspec, zl = FC.spec_of(calib)
    RB = BOUNDS + (("lo_50", "hi_50") if pooled else ())      # tail bounds kept per candidate (pooled runs also write 50 %)
    RULE, SCH = (spec["rule"], spec["schema"]) if spec else (R2.RULE2, R2.SCHEMA)
    post = (lambda d: spec["clip"](d, nonneg)) if spec else (lambda d: d)
    clock = time.perf_counter
    n = len(panel.ids)
    ids = np.array(panel.ids, dtype=object)
    uid_index = pd.Index(panel.ids)
    seg = np.asarray(panel.segment, dtype=object)
    ch = chunks(n, s["chunk_size"])
    blks = blocks_of(n, s["chunk_size"], params)
    crange = lambda blk: (ch[blk[0]].start, ch[blk[-1]].stop)
    applies = {m: slow for m in K.slow_only(cal)}
    glob = (pre or GlobalLGBM(panel, cal, gap, h, LGBM_THREADS, obj, s.get("lgbm_scale", "season"), exog_of(s))) if use_lgbm else None
    exe = {"blocks": len(blks), "block_series": int(params.get("scale_block_series") or BLOCK_SERIES)}
    # ---- backtest
    t = clock(); bt_sec = {}
    refit_at = {j for j in range(len(bt)) if j % s["refit"] == 0}
    cands = K.parts(models)
    KB = Keys(panel, cal, bt, gap, h)
    cvc = Cube(n, len(bt), h)
    bt_index = pd.Index(KB.o64)
    skipped, fits_bt = _roll_blocks(pool, glob, cands, bt, refit_at, bt_sec, panel, applies, blks, crange,
                                    lambda d: cvc.add(post(P.combine(d, models)), uid_index, bt_index))
    T["backtest"] = {m: v for m, v in sorted(bt_sec.items())}; T["backtest_total"] = clock() - t
    P._progress(params, T)
    # ---- select per segment and freeze
    t = clock()
    decision_cutoff = pd.Timestamp(cut_end + cal.periods(gap + 1), tz="UTC")
    cv_key = ~np.isnan(KB.y) & ~KB.imp & KB.act & (KB.av <= decision_cutoff.value)    # the old cv filter
    norm_key = cv_key & ~KB.sto                                                        # ... and not a stock-out
    sc = _scales(panel, blks, ch, cut_end, decision_cutoff)

    def lfl(ms, smask):
        """pipeline.like_for_like on the normal backtest rows of models ms and series smask."""
        return _lfl([(m, [(m, smask)]) for m in sorted(set(ms)) if m in cvc.has], cvc, KB, norm_key, ids, sc,
                    lambda df: P.metrics(df, sc), extra=False)

    def present(ms, smask):
        return {m for m in ms if m in cvc.has and (cvc.has[m] & norm_key)[smask].any()}

    segments, shadow2 = {}, {}
    for sg in CL.CLASSES:
        n_series = int((cl.demand_class == sg).sum())
        if not n_series:
            continue
        ok = [m for m in models if R2.applies_to(m, sg, cal, slow)]
        smask = seg == sg
        pres = present(ok, smask)
        if not pres:
            d = {"selected": R2.baseline_of(sg, cal), "baseline": R2.baseline_of(sg, cal), "reason": "no backtest points in this segment: baseline kept"}
            pop, comp = {"points": 0, "series": 0}, {}
        else:
            pop, comp = lfl(ok, smask)
            if spec:
                d = spec["choose"](pres, lambda ms, smask=smask: lfl(ms, smask) if present(ms, smask) else ({}, {}), sg, cal)
            else:
                d = R2.select_segment(comp, sg, cal)
        if spec:
            ok2 = [m for m in ok if m in spec["rule2_models"]]
            shadow2[sg] = R2.select_segment(lfl(ok2, smask)[1], sg, cal)["selected"] if present(ok2, smask) else R2.baseline_of(sg, cal)
        segments[sg] = {"series": n_series, "candidates": ok, **d, "comparable_population": pop, "cv_comparable": comp}
    r1_models = [m for m in K.default_models(cal) if m in models]
    shadow = None
    allm = np.ones(n, bool)
    if K.baselines(cal) & set(r1_models):
        pop1, comp1 = lfl(r1_models, allm) if present(r1_models, allm) else ({"points": 0, "series": 0}, {})
        shadow = {"rule": P.RULE["id"], "models": r1_models, **P.select(comp1, cal), "comparable_population": pop1}
    sel_by_seg = {k: v["selected"] for k, v in segments.items()}
    model_of = seg_of.map(sel_by_seg)
    mo = model_of.reindex(panel.ids).to_numpy(object)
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
        frozen["rule2_shadow"] = {"rule": R2.RULE2["id"], "selected_by_segment": shadow2}
        frozen["accuracy_tier"] = spec["tier"]
    if pooled:
        frozen["calibration"] = cspec["id"]
    frozen_sha = P._sha(frozen)
    (out / "selection_frozen.json").write_text(json.dumps({**frozen, "sha256": frozen_sha}, indent=1, default=str) + "\n")
    del classes_csv
    T["selection"] = clock() - t
    # ---- tail: every candidate rolled forward, no new estimation
    t = clock(); tail_sec = {}
    KT = Keys(panel, cal, tail, gap, h)
    tlc = Cube(n, len(tail), h)
    tl_index = pd.Index(KT.o64)
    sk, fits_tail = _roll_blocks(pool, glob, cands, tail, set(), tail_sec, panel, applies, blks, crange,
                                 lambda d: tlc.add(post(P.combine(d, models)), uid_index, tl_index))
    skipped += sk
    T["tail"] = {m: v for m, v in sorted(tail_sec.items())}; T["tail_total"] = clock() - t
    P._progress(params, T)
    # ---- ranges for every candidate (out-of-sample errors only)
    t = clock()
    cutoff_of = lambda o: pd.Timestamp(pd.Timestamp(o) + cal.periods(gap + 1), tz="UTC")
    ok_cv = norm_key                                              # cv rows already passed the cv filter; + not a stock-out
    ok_tl = ~np.isnan(KT.y) & ~KT.imp & ~KT.sto & KT.act
    o_all = np.concatenate([KB.o64, KT.o64])                       # backtest then tail origins, ascending
    Jb, Jt = len(bt), len(tail)
    ho_j = [j for j, o in enumerate(KT.o64) if o in set(np.array([x.to_datetime64() for x in ho], dtype="datetime64[ns]"))]
    sel_cv = np.zeros((n, Jb, h), bool); sel_tl = np.zeros((n, Jt, h), bool)
    for m in set(mo):
        rows = mo == m
        if m in cvc.has:
            sel_cv[rows] = (cvc.has[m] & ok_cv)[rows]
        if m in tlc.has:
            sel_tl[rows] = (tlc.has[m] & ok_tl)[rows]
    SC = {c: np.full((n, Jb + Jt, h), np.nan) for c in ("yhat",) + SBOUNDS}
    sc_has = np.zeros((n, Jb + Jt, h), bool)
    rng_ho, rng_files = {}, {}
    keep_tl = set(sel_by_seg.values()) | {cal.seasonal_model, K.moving_average(cal)} | ({shadow["selected"]} if shadow else set()) \
        | (set(shadow2.values()) if spec else set())
    scored_models = sorted(set(m for m in cvc.models() if (cvc.has[m] & ok_cv).any()) | set(m for m in tlc.models() if (tlc.has[m] & ok_tl).any()))
    window = C._window(C.POLICY_V9, cal.name)
    if pooled:                         # sigma: mean |lag-1 diff| of the history the demand class is taken from (as rule2._run)
        sigma = _scales(panel, blks, ch, bt[0], pd.Timestamp(bt[0] + cal.periods(gap + 1), tz="UTC")).mase_scale
        sig = pd.Series(panel.ids).map(sigma).to_numpy(float)
        grp = pd.Series(panel.ids).map(seg_of).fillna("").astype(str).to_numpy(object)
    for m in scored_models:
        mc = cvc.has[m] & ok_cv if m in cvc.has else np.zeros((n, Jb, h), bool)
        mt = tlc.has[m] & ok_tl if m in tlc.has else np.zeros((n, Jt, h), bool)
        minav = np.concatenate([np.where(mc, KB.av, NEVER).min(axis=0), np.where(mt, KT.av, NEVER).min(axis=0)])   # [origin, horizon]
        past_of = {}

        def keep(step, o, minav=minav, past_of=past_of):
            key = (step, o)
            if key not in past_of:
                o = np.datetime64(pd.Timestamp(o).to_datetime64(), "ns")
                ok = (o_all < o) & (minav[:, step - 1] <= cutoff_of(o).value)
                past_of[key] = o_all[ok]
            return past_of[key]

        if pooled:
            Z = (np.concatenate([KB.y - cvc.yhat[m] if m in cvc.has else np.full((n, Jb, h), np.nan),
                                 KT.y - tlc.yhat[m] if m in tlc.has else np.full((n, Jt, h), np.nan)], axis=1) / sig[:, None, None])
            pools = _Pools(Z, np.concatenate([mc, mt], axis=1), np.concatenate([KB.av, KT.av], axis=1), grp, o_all, keep,
                           cutoff_of, window)
        R = np.full((len(RB), n, Jt, h), np.nan)
        for blk in blks:
            lo, hi = crange(blk)
            g = _frame_rows(m, lo, hi, mc, mt, cvc, tlc, KB, KT, ids)
            if not len(g):
                continue
            if pooled:
                sm = FC.prequential_v2(g, cutoff_of, sigma, seg_of, C.POLICY_V9, cal.name, zero_lower=zl, keep=keep, pools=pools)
            else:
                sm = FC.prequential_v9(g, cutoff_of, C.POLICY_V9, cal.name, keep=keep)
            del g
            if not len(sm):
                continue
            c = R2._clip(sm[["unique_id", "origin", "horizon"] + list(SBOUNDS)].copy(), nonneg)
            r = uid_index.get_indexer(sm.unique_id)
            jo = pd.Index(o_all).get_indexer(sm.origin.to_numpy("datetime64[ns]"))
            k = sm.horizon.to_numpy(int) - 1
            tsel = jo >= Jb
            for i, b in enumerate(RB):
                R[i, r[tsel], jo[tsel] - Jb, k[tsel]] = c[b].to_numpy(float)[tsel]
            pk = mo[r] == m                                         # rule2 pick: the series' own selected model
            SC["yhat"][r[pk], jo[pk], k[pk]] = sm.yhat.to_numpy(float)[pk]
            for b in SBOUNDS:
                SC[b][r[pk], jo[pk], k[pk]] = sm[b].to_numpy(float)[pk]
            sc_has[r[pk], jo[pk], k[pk]] = True
            del sm, c
        rng_ho[m] = R[:, :, ho_j, :].copy()
        if m in keep_tl:
            rng_files[m] = work / f"ranges_{len(rng_files)}.npy"
            np.save(rng_files[m], R)
        del R
        if pooled:
            del Z, pools
    del past_of
    any_scored = bool(scored_models)
    # prequential record on the selected rows (old scored_sel: sorted by horizon, origin, series)
    Y_all = np.concatenate([KB.y, KT.y], axis=1)
    if any_scored:
        kk, jj, rr = np.nonzero(sc_has.transpose(2, 1, 0))
        tg_all = np.concatenate([KB.tg, KT.tg])
        scored_sel = pd.DataFrame({"unique_id": ids[rr], "origin": o_all[jj], "horizon": (kk + 1).astype(np.int64), "ds": tg_all[jj, kk],
                                   "y": Y_all[rr, jj, kk], "yhat": SC["yhat"][rr, jj, kk],
                                   **{b: SC[b][rr, jj, kk] for b in SBOUNDS}})
        del kk, jj, rr
    else:
        scored_sel = pd.DataFrame()
    del SC, sc_has, Y_all
    record = C.record_v9(scored_sel, C.POLICY_V9, h)
    # issue calibration on the selected rows, per block, with the window chosen across all series
    av_sel = np.concatenate([np.where(sel_cv, KB.av, NEVER).reshape(-1), np.where(sel_tl, KT.av, NEVER).reshape(-1)])
    has_sel = sel_cv.any() or sel_tl.any()
    issue_cut = pd.Timestamp(int(av_sel[av_sel != NEVER].max()), tz="UTC") if has_sel else decision_cutoff
    del av_sel
    frozen_lite = {"policy": C.POLICY_V9, "frequency": cal.name, "radii": [], "series": set(panel.ids), "sha256": frozen_sha}
    icv, itl = sel_cv & (KB.av <= issue_cut.value), sel_tl & (KT.av <= issue_cut.value)
    keep_i, through = {}, {}
    for k in range(h):
        js = [j for j in range(Jb) if icv[:, j, k].any()] + [Jb + j for j in range(Jt) if itl[:, j, k].any()]
        if js:
            keep_i[k + 1] = o_all[js]
            last_js = sorted(js, key=lambda j: o_all[j])[-window:]
            tg_all = np.concatenate([KB.tg, KT.tg])
            through[k + 1] = max(tg_all[j, k] for j in last_js)
    sel_blocks = (_sel_frame(lo, hi, sel_cv, sel_tl, mo, cvc, tlc, KB, KT, ids) for lo, hi in (crange(b) for b in blks))
    if pooled:                         # the issue pools per horizon, from every series' selected rows
        YS = np.full((n, Jb + Jt, h), np.nan)
        for m in set(mo):
            rows = mo == m
            if m in cvc.yhat:
                YS[rows, :Jb] = cvc.yhat[m][rows]
            if m in tlc.yhat:
                YS[rows, Jb:] = tlc.yhat[m][rows]
        Zi = (np.concatenate([KB.y, KT.y], axis=1) - YS) / sig[:, None, None]
        del YS
        isel = np.concatenate([icv, itl], axis=1)
        pools_i = {}
        for step, orig in keep_i.items():
            W = set(sorted(orig)[-window:])
            js = [j for j in range(Jb + Jt) if o_all[j] in W]
            cell = isel[:, js, step - 1]
            pools_i[step] = _group_pools(Zi[:, js, step - 1][cell], np.broadcast_to(grp[:, None], cell.shape)[cell])
        del Zi, isel
        issue_cal = FC.issue_calibration_v2_blocks(sel_blocks, frozen_lite, issue_cut, keep_i, through, sigma, seg_of, pools_i,
                                                   zl, cspec["id"])
    else:
        issue_cal = FC.issue_calibration_v9_blocks(sel_blocks, frozen_lite, issue_cut, keep_i, through)
    del icv, itl, sel_cv, sel_tl
    T["calibration"] = clock() - t
    P._progress(params, T)
    # ---- holdout per class: every candidate, the rule-1 choice and the rule-2 choice
    t = clock()
    own = spec["selection_name"] if spec else "rule2_selection"
    hold_key = (~np.isnan(KT.y) & ~KT.imp & ~KT.sto & KT.act)[:, ho_j, :] & (KT.tg[ho_j] > np.datetime64(cut_end.to_datetime64(), "ns"))[None]
    HC = _Sub(tlc, ho_j, hold_key)
    HY = KT.y[:, ho_j, :]
    # each holdout "model": [(underlying candidate, series)] in the old frame's row order (candidate name, then series)
    hmods = {m: [(m, allm)] for m in models if m in tlc.has}

    def by_model(choice: np.ndarray):
        return [(um, choice == um) for um in sorted(set(x for x in choice if isinstance(x, str)))]

    hmods[own] = by_model(mo)
    if shadow:
        hmods["rule1_selection"] = [(shadow["selected"], allm)]
    if spec:
        hmods["rule2_selection"] = by_model(seg_of.map(shadow2).reindex(panel.ids).to_numpy(object))
    hfun = lambda df: R2.holdout_metrics(df, sc)

    def lfl_h(names, smask):
        groups = [(nm, [(um, sm & smask) for um, sm in hmods[nm]]) for nm in sorted(set(names)) if nm in hmods]
        groups = [(nm, pp) for nm, pp in groups if any((HC.has(um) & sm[:, None, None]).any() for um, sm in pp)]
        if not groups:
            return None
        return _lfl(groups, HC, None, None, ids, sc, hfun, extra=True, Y=HY, rng=rng_ho, o64=KT.o64[ho_j], tg=KT.tg[ho_j])

    per_class = {}
    for sg in segments:
        ok = [m for m in models if R2.applies_to(m, sg, cal, slow)] + ["rule1_selection", "rule2_selection"] + ([own] if spec else [])
        res = lfl_h(ok, seg == sg)
        pop, comp = res if res else ({"points": 0, "series": 0}, {})
        per_class[sg] = {"population": pop, "comparable": comp}
    overall_models = ["rule1_selection", "rule2_selection", cal.seasonal_model] + [m for m in ("ets_theta", LGBM) if m in models]
    if spec:
        overall_models = [own] + overall_models + [m for m in models if m not in overall_models and m not in K.slow_only(cal)
                                                   and not set(K.COMBINATIONS.get(m, ())) & K.slow_only(cal)]
    overall = lfl_h(overall_models, allm) or ({"points": 0, "series": 0}, {})
    del HC, HY, rng_ho
    T["holdout"] = clock() - t
    # ---- the two large CSVs, before the issue (same bytes as rule2.write_forecasts)
    t = clock()
    cols = R2.FORECAST_COLS_V2 if pooled else R2.FORECAST_COLS
    cv_write, tl_write, file_note = R2.forecast_file_models(params, sel_by_seg, cal, keep_tl)
    _write_forecasts(out / "evaluation_forecasts.csv", cvc, cv_key, KB, tlc, KT, tl_write, rng_files, ids, seg_of, cols, RB,
                     cv_models=cv_write)
    del cvc, tlc
    pr = scored_sel
    for c in ("origin", "ds"):
        if c in pr:
            pr[c] = P._day(pr[c])
    pr.to_csv(out / "prequential_ranges.csv", index=False, float_format="%.6f")
    del pr, scored_sel
    T["write_forecasts"] = clock() - t
    exe["work_dir_mb"] = round(sum(f.stat().st_size for f in work.glob("*") if f.is_file()) / 2**20, 1)
    for f in rng_files.values():
        f.unlink(missing_ok=True)
    del KB, KT
    pool.keep(K.parts(set(sel_by_seg.values())))
    # ---- issue: each segment's model
    t = clock()
    contract = {"schema": SCH, "rule": RULE["id"], "selected_by_segment": sel_by_seg, "selection_sha256": frozen_sha,
                "segments": {k: v for k, v in seg_of.items()}, "nonnegative": sorted(nonneg), "lgbm_objective": obj,
                "issue_calibration": issue_cal,
                "record_by_horizon": [{k: x.get(k) for k in ("horizon", "status", "coverage_pct", "n")} for x in record["by_horizon"]],
                "series_flags": record["series_flags"], "settings": model_settings, "frequency": cal.name, "horizon": h, "gap": gap}
    if spec:
        contract["clip_point_nonnegative"] = sorted(spec["clipped"])
    if pooled:
        contract["calibration"] = cspec
    contract["sha256"] = P._sha(contract)
    (out / "scale_issue_calibration.json").write_text(json.dumps(contract, indent=1, default=str) + "\n")
    issued, isk, fits_issue = R2.issue_forecast2(panel, pool, glob, contract, cal, s)
    T["issue"] = clock() - t
    P._progress(params, T)
    # ---- write
    t = clock()
    uncertainty = {**record, "issue_calibration": {k: v for k, v in issue_cal.items() if k != "radii"},
                   "issue_radii": len(issue_cal["radii"]), "policy": C.POLICY_V9,
                   "holdout_coverage_by_class": {sg: {m: {k: v.get(k) for k in ("coverage_80", "ranged_80", "coverage_90", "ranged_90")}
                                                      for m, v in x["comparable"].items()} for sg, x in per_class.items()},
                   "scope": "Prequential record (calibration.prequential_v9 / record_v9, unchanged arithmetic) on each "
                            "series' SELECTED model (its segment's choice), backtest + tail origins. Lower bounds clipped at 0 "
                            "for non-negative series after scoring (coverage of non-negative actuals unchanged). Coverage per "
                            "class is the holdout coverage, reported, not a validation verdict."}
    if pooled:
        uncertainty["calibration"] = cspec
        uncertainty["scope"] = R2.scope_v2(calib)
    report = {"schema": SCH, "engine": "scale",
              "population": {"backtest_origins": [str(o.date()) for o in bt], "tail_origins": [str(o.date()) for o in tail],
                             "holdout_from": str((cut_end + cal.step).date()), "holdout_origins": [str(o.date()) for o in ho],
                             "series": len(panel.ids), "horizon": h, "gap": gap, "frequency": cal.name, **panel.info, **lag},
              "settings": model_settings, "rule": RULE, "demand_classes": CL.summary(cl), "lgbm_objective": obj,
              "selection": {"selected_by_segment": sel_by_seg, "segments": {k: {kk: v[kk] for kk in ("series", "selected", "baseline", "reason")}
                                                                             for k, v in segments.items()},
                            "frozen_sha256": frozen_sha, "rule": RULE, "rule1_shadow": shadow,
                            **({"rule2_shadow": frozen["rule2_shadow"], "accuracy_tier": spec["tier"]} if spec else {})},
              "cross_validation": {sg: {"comparable_population": v["comparable_population"], "comparable": v["cv_comparable"]}
                                   for sg, v in segments.items()},
              "uncertainty": uncertainty, "holdout": {"by_class": per_class, "overall": {"population": overall[0], "comparable": overall[1]}},
              "fits": {"backtest": fits_bt, "tail": fits_tail, "issue": fits_issue},
              "skipped": {"count": len(skipped) + len(isk), "by_reason": P._count(skipped + isk)}}
    if file_note:
        report["forecast_file"] = file_note
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    (out / "uncertainty_report.json").write_text(json.dumps(uncertainty, indent=1, default=str) + "\n")
    issued.to_csv(out / "issued_forecast.csv", index=False, float_format="%.6f")
    T["write"] = clock() - t
    T["total"] = clock() - t0
    timing = {"seconds": P._round(T), "series": len(panel.ids),
              "execution": {**pool.stats(), "chunk_size": s["chunk_size"], "lgbm_threads": LGBM_THREADS if use_lgbm else None, **exe},
              "note": "wall-clock seconds and execution of this run; the only output that differs between runs of the same "
                      "input with different worker counts, chunk sizes or block sizes"}
    (out / "scale_timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    outputs = ["evaluation_report.json", "selection_frozen.json", "demand_classes.csv", "evaluation_forecasts.csv",
               "uncertainty_report.json", "prequential_ranges.csv", "scale_issue_calibration.json", "issued_forecast.csv", "scale_timing.json"]
    return {"outputs": outputs, "timing": timing,
            "summary": {"engine": "scale", "frequency": cal.name, "horizon": h, "gap": gap, "selected": sel_by_seg,
                        "selected_by_segment": sel_by_seg, "frozen_sha256": frozen_sha, "rule": RULE["id"],
                        "demand_classes": CL.summary(cl)["share"], "rule1_shadow": shadow and shadow["selected"],
                        "origins": len(bt), "uncertainty_status": record["status"], "seconds": round(T["total"], 2)}}


def _group_pools(z: np.ndarray, g: np.ndarray) -> dict:
    """fastcal._group_pools on cells: {group: pooled levels or None} (the k-th smallest depends on the multiset only)."""
    return {k: FC._pooled(z[g == k]) for k in sorted(set(g.tolist()))}


class _Pools:
    """pools(horizon, origin) for fastcal.prequential_v2: the whole run's pool of one candidate at that horizon and origin
    (cells with origin among the latest `window` of keep(horizon, origin), published by cutoff_of(origin)), per group."""

    def __init__(self, Z, mask, av, grp, o_all, keep, cutoff_of, window):
        self.Z, self.mask, self.av, self.grp, self.o_all = Z, mask, av, grp, o_all
        self.keep, self.cutoff_of, self.window, self.cache = keep, cutoff_of, window, {}

    def __call__(self, step: int, o) -> dict:
        key = (int(step), pd.Timestamp(o).value)
        if key not in self.cache:
            W = set(sorted(self.keep(step, o))[-self.window:])
            js = [j for j in range(len(self.o_all)) if self.o_all[j] in W]
            k = int(step) - 1
            cell = self.mask[:, js, k] & (self.av[:, js, k] <= self.cutoff_of(o).value)
            self.cache[key] = _group_pools(self.Z[:, js, k][cell], np.broadcast_to(self.grp[:, None], cell.shape)[cell])
        return self.cache[key]


def _scales(panel, blks, ch, cut_end, cutoff) -> pd.DataFrame:
    """pipeline.scales, one block of series at a time (every value is per series: same frame)."""
    from . import pipeline as P
    parts = []
    for blk in blks:
        rows = range(ch[blk[0]].start, ch[blk[-1]].stop)
        parts.append(P.scales(panel.subset(rows).frame(), cut_end, cutoff))
    return pd.concat(parts) if len(parts) > 1 else parts[0]


class _Sub:
    """A cube restricted to some origins (the holdout ones) and to a key mask."""

    def __init__(self, cube: Cube, js, key):
        self.c, self.js, self.key = cube, js, key
        self._has = {}

    def has(self, m):
        if m not in self._has:
            self._has[m] = self.c.has[m][:, self.js, :] & self.key if m in self.c.has else np.zeros(self.key.shape, bool)
        return self._has[m]

    def yhat(self, m):
        return self.c.yhat[m][:, self.js, :]


def _lfl(groups, cube, KB, key, ids, sc, fun, extra: bool, Y=None, rng=None, o64=None, tg=None):
    """like_for_like (pipeline) / like_for_like_h (rule2) from cubes. groups: [(name, [(candidate, series mask)])], each
    name's rows are its parts in order, C order within a part (the old frame's order). Only names with a row count
    (n_models = the old frame's model.nunique()); a key is common when every name has it."""
    if not extra:
        has = lambda m: cube.has[m] & key
        yh = lambda m: cube.yhat[m]
        Y = KB.y
    else:
        has, yh = cube.has, cube.yhat
    pres = []
    for nm, pp in groups:
        mk = [(um, has(um) & sm[:, None, None]) for um, sm in pp if um in (cube.has if not extra else cube.c.has)]
        mk = [(um, x) for um, x in mk if x.any()]
        if mk:
            pres.append((nm, mk))
    if not pres:
        return {"points": 0, "series": 0}, {}
    any_of = []
    for nm, mk in pres:
        a = mk[0][1].copy()
        for _, x in mk[1:]:
            a |= x
        any_of.append(a)
    count = np.zeros(any_of[0].shape, np.int32)
    for a in any_of:
        count += a
    common = count == len(pres)
    pop = {"points": int(common.sum()), "series": int(common.any(axis=(1, 2)).sum())}
    comp = {}
    for nm, mk in pres:
        cols = {"unique_id": [], "yhat": [], "y": []} | ({b: [] for b in BOUNDS} if extra else {})
        for um, x in mk:
            r, j, k = np.nonzero(x & common)
            cols["unique_id"].append(ids[r]); cols["yhat"].append(yh(um)[r, j, k]); cols["y"].append(Y[r, j, k])
            if extra:
                for i, b in enumerate(BOUNDS):
                    cols[b].append(rng[um][i][r, j, k] if um in rng else np.full(len(r), np.nan))
        df = pd.DataFrame({c: np.concatenate(v) for c, v in cols.items()})
        if len(df):
            comp[nm] = fun(df)
    return pop, comp


def _frame_rows(m, lo, hi, mc, mt, cvc, tlc, KB, KT, ids) -> pd.DataFrame:
    """One candidate's ok backtest rows then its ok tail rows for series lo..hi (the old per-model frame, one block)."""
    parts = []
    for mask, cube, Kx in ((mc, cvc, KB), (mt, tlc, KT)):
        x = mask[lo:hi]
        if not x.any():
            continue
        r, j, k = np.nonzero(x)
        r = r + lo
        parts.append(pd.DataFrame({"unique_id": ids[r], "origin": Kx.o64[j], "horizon": (k + 1).astype(np.int64), "ds": Kx.tg[j, k],
                                   "y": Kx.y[r, j, k], "yhat": cube.yhat[m][r, j, k],
                                   "available_at": pd.to_datetime(Kx.av[r, j, k], utc=True)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _sel_frame(lo, hi, sel_cv, sel_tl, mo, cvc, tlc, KB, KT, ids) -> pd.DataFrame:
    """The selected rows (each series' own model) of series lo..hi: backtest rows then tail rows."""
    parts = []
    for mask, cube, Kx in ((sel_cv, cvc, KB), (sel_tl, tlc, KT)):
        x = mask[lo:hi]
        if not x.any():
            continue
        r, j, k = np.nonzero(x)
        r = r + lo
        yh = np.empty(len(r))
        for m in set(mo[r]):
            s = mo[r] == m
            yh[s] = cube.yhat[m][r[s], j[s], k[s]]
        parts.append(pd.DataFrame({"unique_id": ids[r], "origin": Kx.o64[j], "horizon": (k + 1).astype(np.int64), "ds": Kx.tg[j, k],
                                   "y": Kx.y[r, j, k], "yhat": yh, "available_at": pd.to_datetime(Kx.av[r, j, k], utc=True)}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["unique_id", "origin", "horizon", "ds", "y", "yhat", "available_at"])


WRITE_ROWS = R2.WRITE_ROWS


def _write_forecasts(path: Path, cvc: Cube, cv_key, KB: Keys, tlc: Cube, KT: Keys, keep: set, rng_files: dict, ids, seg_of, cols,
                     RB=BOUNDS, cv_models: set | None = None) -> None:
    """evaluation_forecasts.csv as rule2.write_forecasts: the cv rows (every model), then the tail rows of the kept models
    with their ranges, each sorted by model, series, origin, period: one model after another, C order inside."""
    from .pipeline import _day
    seg = seg_of.reindex(list(ids)).to_numpy(object)
    pd.DataFrame(columns=cols).to_csv(path, index=False)              # the header (rule2 writes it with the first slice)

    def emit(split, m, cube, Kx, mask, R):
        r, j, k = np.nonzero(mask)
        for i in range(0, len(r), WRITE_ROWS):
            rr, jj, kk = r[i:i + WRITE_ROWS], j[i:i + WRITE_ROWS], k[i:i + WRITE_ROWS]
            act = Kx.act[rr, jj, kk]
            d = {"split": split, "model": m, "origin": _day(pd.Series(Kx.o64[jj])).to_numpy(object), "unique_id": ids[rr],
                 "demand_class": seg[rr], "ds": _day(pd.Series(Kx.tg[jj, kk])).to_numpy(object), "horizon": (kk + 1).astype(np.int64),
                 "yhat": cube.yhat[m][rr, jj, kk]}
            for b_i, b in enumerate(RB):
                d[b] = R[b_i][rr, jj, kk] if R is not None else np.full(len(rr), np.nan)
            d["y"] = Kx.y[rr, jj, kk]
            if act.all():
                d["imputed"], d["stockout"] = Kx.imp[rr, jj, kk], Kx.sto[rr, jj, kk]
            else:                                                       # unmatched rows: empty, as the old merge's NaN
                d["imputed"] = np.where(act, Kx.imp[rr, jj, kk], None).astype(object)
                d["stockout"] = np.where(act, Kx.sto[rr, jj, kk], None).astype(object)
            pd.DataFrame(d, columns=cols).to_csv(path, index=False, header=False, mode="a", float_format="%.6f")

    for m in cvc.models():
        if cv_models is None or m in cv_models:       # D5.3: "used" rows only (rule2.forecast_file_models)
            emit("cv", m, cvc, KB, cvc.has[m] & cv_key, None)
    for m in tlc.models():
        if m in keep:
            R = np.load(rng_files[m], mmap_mode="r") if m in rng_files else None
            emit("tail", m, tlc, KT, tlc.has[m], R)
            del R
