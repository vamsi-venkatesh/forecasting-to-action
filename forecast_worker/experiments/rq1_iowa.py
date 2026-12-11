"""Iowa case study, package C2: RQ1 on the Iowa monthly data. Do the fixed external factors (PROTOCOL_IOWA.md section 4,
the 22-series list C1.6, F1 calendar) improve a 12-month monthly forecast once publication delay is respected?

Kind `rq1_iowa`. Everything that is not Iowa-specific is rq1's (PROTOCOL.md section 13): the timing convention (outer
origin O, cutoff C(O) = O + gap + 1 months, horizon h targets O + gap + h, a factor row is usable at pseudo-origin t only
when available_at <= C(t)), the target z = log(y_L / y_t), the history features (log ratios at lags 1..12 and the two
seasonal analogues, the target calendar month), the indicator features (`rq1.ext_features`: 1-, 3-, 12-month log
change at the latest published month and its age), the text features (`rq1.text_features`), the random-walk placebo
(`rq1.placebo_vintages`), the pooled direct LightGBM with its 4 parameter sets chosen by time-ordered inner validation
on the last `inner_months` label months, the ridge reference, seasonal naive, the paired tests (`rq2.run_family`).

Iowa-specific (fixed in PROTOCOL_IOWA.md, decisions E1 to E3, before this code ran):
  * levels: total (1), category group (9), category = the 44 eligible categories, each from its first positive month,
    plus one remainder series per group (E1), county = the exact county totals of monthly_county.parquet (E2);
    one pooled model per level;
  * variants (all trained on the same rows of their row set):
      main row set:  H, F1, F1+F2 ... F1+F6, and the controls F1~holshift6 (holiday columns shifted by 6 months),
                     F1+Fk~placebo0..9 and F1+Fk~shift12 for k = 2..6;
      F7 row set:    H@F7, F1@F7, F1+F7, F1+all and F1+F7~placebo0..9, F1+F7~shift12, on the rows where the GDELT (F7)
                     features exist (GDELT starts 2017-01; "all" contains F7 so it can only exist there);
  * F1 (E3): the 10 calendar columns of the TARGET month L and of the origin month t (calendar values are known in
    advance);
  * F6 weather and GDELT tone take values <= 0, where rq1's log construction is undefined. Fixed once, before any
    run (RESULTS_IOWA_RQ1_DEV.md, method): weather uses rq1's indicator features with arithmetic instead of log changes
    (`diff_features`); placebos of weather and of series with a value <= 0 are random walks in levels with the step s.d.
    of the real monthly differences (`level_walk`); the rest use rq1.placebo_vintages unchanged;
  * shifted control: the group's vintages moved 12 months later (period and available_at + 12 months): year-old
    information with the same publication pattern, never future information.
Confirmatory claim (one, revenue only): lgbm F1 vs lgbm H at the 44 eligible categories, horizons 1, 3, 6, 12, Holm over
those 4; verdict needs Holm rejection and a block-bootstrap interval excluding 0. Everything else is exploratory.
"""
from __future__ import annotations

import json
import math
import socket
import time
from collections.abc import Mapping

import numpy as np
import pandas as pd

from . import datasets as D
from . import iowa_monthly as IM
from . import iowa_sources as IS
from . import rq1
from . import rq1_data as RD
from .rq2 import OUT, _f, _write, run_family

COUNTY_FILE = ("derived/monthly/monthly_county.parquet", "2e4fae1777e39ff3ceb981d11abdf8c35c09d7d5b2736d83d9163007d97aaf00")
CAL_COLS = ["holidays", "thanksgiving", "christmas", "new_year", "independence_day", "labor_day", "memorial_day",
            "weekdays", "month_of_year", "lockdown"]
HOLIDAY_COLS = CAL_COLS[:7]
GROUPS = ("F2", "F3", "F4", "F5", "F6")          # main row set; F7 has its own row set
LEVELS = ("total", "group", "category", "county")
REMAINDER = "REMAINDER "


# ------------------------------------------------------------------------------------------------- network guard
class _NoNetwork:
    """A run reads cached files only: any socket connection inside the run is refused."""
    def __enter__(self):
        self._c = socket.socket.connect
        def refuse(*a, **k):
            raise SystemExit("refused: rq1_iowa never touches the network (cached files only)")
        socket.socket.connect = refuse
        return self

    def __exit__(self, *exc):
        socket.socket.connect = self._c
        return False


# ------------------------------------------------------------------------------------------------------ levels
def category_level(cat: pd.DataFrame, cat_group: dict[str, str]) -> pd.DataFrame:
    """cat: category, ds, y (zero-filled grid, development rows decide eligibility). Returns series, ds, y, eligible:
    the eligible categories each from its first positive month (E1), and one remainder series per group = the sum of
    that group's ineligible categories (from its first positive month)."""
    e = IM.eligibility(cat.rename(columns={"ds": "month", "y": "revenue"}), ["category"])
    ok = set(e.loc[e["eligible"], "category"])
    c = cat.assign(group=cat["category"].map(cat_group))
    el = c[c["category"].isin(ok)].assign(series="category/" + c["category"], eligible=True)
    rem = c[~c["category"].isin(ok)].groupby(["group", "ds"], as_index=False)["y"].sum()
    rem = rem.assign(series="category/" + REMAINDER + rem["group"], eligible=False)
    out = pd.concat([el[["series", "ds", "y", "eligible"]], rem[["series", "ds", "y", "eligible"]]], ignore_index=True)
    return from_first_positive(out)


def from_first_positive(df: pd.DataFrame) -> pd.DataFrame:
    """Drop each series' months before its first positive value (a series starts when it starts)."""
    df = df.sort_values(["series", "ds"], ignore_index=True)
    pos = df["y"] > 0
    first = df[pos].groupby("series")["ds"].min()
    return df[df["ds"] >= df["series"].map(first)].reset_index(drop=True)


def build_levels(nodes: pd.DataFrame, panel: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict]:
    """Long table level, series, ds, y, eligible from the harness nodes (reserved rows already removed unless --final)
    plus the exact county totals (E2), cut to the same months as the nodes."""
    last = nodes["ds"].max()
    tot = nodes[nodes.level == "total"].assign(series="total/total", eligible=True)
    grp = nodes[nodes.level == "group"].assign(series=lambda x: x.unique_id, eligible=True)
    cg = panel.drop_duplicates("category").set_index("category")["group"].to_dict()
    cat = nodes[nodes.level == "category"].assign(category=lambda x: x.unique_id.str.slice(len("category/")))
    cat = category_level(cat[["category", "ds", "y"]], cg)
    path = IM.iowa_dir() / COUNTY_FILE[0]
    inputs = {str(path): D.checked(path, COUNTY_FILE[1])}
    cty = pd.read_parquet(path)
    cty = cty[pd.to_datetime(cty["month"]) <= last]                    # never past what the harness loaded
    cty = pd.DataFrame({"series": "county/" + cty["county"], "ds": pd.to_datetime(cty["month"]), "y": cty[target].astype(float), "eligible": True})
    parts = [tot[["series", "ds", "y", "eligible"]].assign(level="total"), grp[["series", "ds", "y", "eligible"]].assign(level="group"),
             cat.assign(level="category"), cty.assign(level="county")]
    return pd.concat(parts, ignore_index=True)[["level", "series", "ds", "y", "eligible"]], inputs


def vintages_of(series: pd.DataFrame) -> pd.DataFrame:
    """Iowa targets have no revisions: one row per month, available month end + 10 days (dataset rule)."""
    return pd.DataFrame({"indicator_id": series["series"].to_numpy(), "period": series["ds"].to_numpy(), "value": series["y"].to_numpy(float),
                         "available_at": D.iowa_available_at(series["ds"]).to_numpy()})


# --------------------------------------------------------------------------------------------------- F1 calendar
def calendar_frames(start="2010-01-01", end="2026-10-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """(real, holiday-shifted) F1 tables indexed by month. The control moves the 7 holiday columns 6 months later
    (month m carries the holiday columns of month m - 6); weekdays, month of year and lockdown stay."""
    cal = IS.calendar_table(start, end).set_index("ds")
    sh = cal.copy()
    sh[HOLIDAY_COLS] = cal[HOLIDAY_COLS].shift(6)
    return cal, sh.dropna()


def add_calendar(frame: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """F1 columns of the target month L (known in advance, E3) and of the origin month t."""
    L = cal.reindex(pd.DatetimeIndex(frame["L"])).to_numpy(float)
    T = cal.reindex(pd.DatetimeIndex(frame["t"])).to_numpy(float)
    extra = pd.DataFrame(np.hstack([L, T]), columns=[f"calL:{c}" for c in cal.columns] + [f"calT:{c}" for c in cal.columns], index=frame.index)
    return pd.concat([frame, extra], axis=1)


CAL_FEATS = [f"calL:{c}" for c in CAL_COLS] + [f"calT:{c}" for c in CAL_COLS]


# ---------------------------------------------------------------------------------------------- F2..F7 features
def diff_features(vint: pd.DataFrame, ts: list, gap: int, prefix: str) -> pd.DataFrame:
    """rq1.ext_features with arithmetic instead of log changes (F6 weather: temperatures below 0 deg F, zero
    precipitation): per indicator the latest month p* published by C(t) (p* <= t + gap), x(p*) - x(p* - k) for
    k = 1, 3, 12, and the age t - p* in months. Fixed before any run (RESULTS_IOWA_RQ1_DEV.md, method)."""
    ids = sorted(vint["indicator_id"].unique())
    out = []
    for t in ts:
        t = pd.Timestamp(t)
        view = RD.as_of(vint, rq1.cutoff(t, gap))
        row = {"t": t}
        for ind in ids:
            x = view[view["indicator_id"] == ind].set_index("period")["value"]
            x = x[x.index <= rq1._m(t, gap)]
            p = x.index.max() if len(x) else None
            name = prefix + ind
            g = lambda q: float(x[q]) if q in x.index else math.nan
            if p is None:
                row.update({f"{name}|d1": math.nan, f"{name}|d3": math.nan, f"{name}|d12": math.nan, f"{name}|age": math.nan})
                continue
            row.update({f"{name}|d1": g(p) - g(rq1._m(p, -1)), f"{name}|d3": g(p) - g(rq1._m(p, -3)), f"{name}|d12": g(p) - g(rq1._m(p, -12)),
                        f"{name}|age": float((t.year - p.year) * 12 + t.month - p.month)})
        out.append(row)
    return pd.DataFrame(out)


def group_features(vint: pd.DataFrame, group: str, ts: list, gap: int) -> pd.DataFrame:
    """Per pseudo-origin t, the features of one factor group from values published by C(t). F2-F5: rq1.ext_features;
    F6 weather: `diff_features` (the same with arithmetic changes); F7 GDELT: rq1.text_features."""
    pre = group + ":"
    if group == "F7":
        return rq1.text_features(vint, ts, gap, prefix=pre)
    if group == "F6":
        return diff_features(vint, ts, gap, pre)
    return rq1.ext_features(vint, ts, gap, "realtime", prefix=pre)


def level_walk(vint: pd.DataFrame, seed: int) -> pd.DataFrame:
    """rq1.placebo_vintages(how="placebo") in levels instead of logs, for series with values <= 0 or weather: a
    Gaussian random walk from the first final value with the step s.d. of the real final monthly differences, each
    month published on the real first-release date, no revisions."""
    rng = np.random.default_rng(seed)
    fr, fin = RD.first_release(vint), RD.latest(vint)
    parts = []
    for ind in sorted(vint["indicator_id"].unique()):
        f = fin[fin.indicator_id == ind].sort_values("period")
        x = f["value"].to_numpy(float)
        steps = rng.normal(0.0, float(np.std(np.diff(x), ddof=1)), len(x) - 1)
        val = x[0] + np.concatenate([[0.0], np.cumsum(steps)])
        a = fr[fr.indicator_id == ind].set_index("period")["available_at"].reindex(f["period"])
        parts.append(pd.DataFrame({"indicator_id": ind, "period": f["period"].to_numpy(), "value": val, "available_at": a.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def placebo(vint: pd.DataFrame, seed: int) -> pd.DataFrame:
    """rq1's Gaussian random walk in logs with the real publication dates; series with a value <= 0 (GDELT tone) and the
    weather series walk in levels (`level_walk`)."""
    parts = []
    for i, ind in enumerate(sorted(vint["indicator_id"].unique())):
        v = vint[vint.indicator_id == ind][["indicator_id", "period", "value", "available_at"]]
        lin = bool((v["value"] <= 0).any()) or ind.startswith("noaa.")
        parts.append(level_walk(v, seed * 100 + i) if lin else rq1.placebo_vintages(v, seed * 100 + i, "placebo"))
    return pd.concat(parts, ignore_index=True)


def shifted(vint: pd.DataFrame, months: int = 12) -> pd.DataFrame:
    """The same vintages moved `months` later: period p carries the real value of p - months, published `months` later
    than that value really was (year-old information, same publication pattern, never a future value)."""
    off = pd.DateOffset(months=months)
    return vint.assign(period=vint["period"] + off, available_at=vint["available_at"] + off)


# ---------------------------------------------------------------------------------------------- labels and task
class Labels(Mapping):
    """labels[(O, h)] built on access (rq1 precomputes them; with 100 county series that would hold every frame in
    memory). Training rows of (O, h): pseudo-origins t with label month L = t + gap + h <= O; Iowa targets are not
    revised, so the label known at C(O) is the final value."""
    def __init__(self, base, ylong, origins, H, gap):
        self.by_h = {}
        for h in H:
            b = base.assign(L=base.t.map(lambda t: rq1._m(t, gap + h)))
            b = b.merge(ylong, on=["series", "L"], how="inner")
            b = b[(b.yL > 0) & (b.y_t > 0)]
            self.by_h[h] = b.assign(z=np.log(b.yL / b.y_t), tmonth=b.L.dt.month)
        self.keys_ = [(O, h) for O in origins for h in H]

    def __getitem__(self, k):
        O, h = k
        b = self.by_h[h]
        return b[b.L <= O]

    def __iter__(self):
        return iter(self.keys_)

    def __len__(self):
        return len(self.keys_)


def _task(args):
    """One (level, variant): every outer origin x horizon, as rq1._task, plus the F1 columns of the target month."""
    (level, name, base, ext_cols, cal, ylong, origins, H, gap, grid, inner_months, alpha) = args
    labels = Labels(base, ylong, origins, H, gap)
    feats = [f"lag{k}" for k in rq1.LAGS] + list(rq1.SA) + ext_cols + (CAL_FEATS if cal is not None else [])
    rows, chosen = [], []
    for O in origins:
        te0 = base[base.t == O]
        for h in H:
            tr = rq1.with_seasonal(labels[(O, h)], gap, h)
            te = rq1.with_seasonal(te0.assign(tmonth=rq1._m(O, gap + h).month, L=rq1._m(O, gap + h)), gap, h)
            if tr.empty or te.empty:
                continue
            if cal is not None:
                tr, te = add_calendar(tr, cal), add_calendar(te, cal)
            Xtr_l, Xte_l = rq1.design(tr, feats, False), rq1.design(te, feats, False)
            Xtr_r, Xte_r = rq1.design(tr, feats, True), rq1.design(te, feats, True)
            z = tr["z"].to_numpy(float)
            split = rq1._m(O, -inner_months)
            fit_in, val = (tr["L"] <= split).to_numpy(), (tr["L"] > split).to_numpy()
            scores = []
            for pn, params in grid:
                if fit_in.sum() < 50 or val.sum() == 0:
                    scores.append(math.nan)
                    continue
                m = rq1._fit_lgbm(Xtr_l[fit_in], z[fit_in], params)
                scores.append(float(np.mean(np.abs(m.predict(Xtr_l[val]) - z[val]))))
            best = int(np.nanargmin(scores)) if np.isfinite(scores).any() else 0
            zl = rq1._fit_lgbm(Xtr_l, z, grid[best][1]).predict(Xte_l)
            zr = rq1._ridge_fit_predict(Xtr_r, z, Xte_r, alpha)
            chosen.append({"level": level, "variant": name, "origin": str(O.date()), "horizon": h, "params": grid[best][0],
                           "train_rows": int(len(tr)), "train_t_first": str(tr.t.min().date())})
            for model, zz in (("lgbm", zl), ("arx", zr)):
                rows.append(pd.DataFrame({"level": level, "series": te["series"].to_numpy(), "origin": O, "horizon": h,
                                          "method": f"{model}:{name}", "yhat": te["y_t"].to_numpy(float) * np.exp(zz)}))
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), chosen


def _ets_task(args):
    level, nodes_l, origins, H, gap = args
    from ..calendar import CALENDARS
    from ..evaluate import _forecast_at
    cal = CALENDARS["monthly"]
    out = []
    for O in origins:
        fc, _ = _forecast_at(nodes_l, O, max(H), gap, {"ets"}, cal, "point")
        fc = fc[fc.horizon.isin(H)]
        out.append(pd.DataFrame({"level": level, "series": fc.unique_id.to_numpy(), "origin": O, "horizon": fc.horizon.to_numpy(),
                                 "method": "ets", "yhat": fc.yhat.to_numpy(float)}))
    return pd.concat(out, ignore_index=True), []


def _run_task(args):
    with _NoNetwork():
        return (_ets_task if args[0] == "ets" else _task)(args[1:])


# ------------------------------------------------------------------------------------------------------ variants
def variants(ext: dict, cal_real, cal_shift) -> list[tuple[str, str, list[str], object]]:
    """(row set, name, external feature tables, calendar) for every variant."""
    out = [("main", "H", [], None), ("main", "F1", [], cal_real), ("main", "F1~holshift6", [], cal_shift)]
    for g in GROUPS:
        out.append(("main", f"F1+{g}", [g], cal_real))
        out += [("main", f"F1+{g}~placebo{k}", [f"{g}~placebo{k}"], cal_real) for k in range(10)]
        out.append(("main", f"F1+{g}~shift12", [f"{g}~shift12"], cal_real))
    out += [("f7", "H@F7", [], None), ("f7", "F1@F7", [], cal_real), ("f7", "F1+F7", ["F7"], cal_real),
            ("f7", "F1+all", list(GROUPS) + ["F7"], cal_real)]
    out += [("f7", f"F1+F7~placebo{k}", [f"F7~placebo{k}"], cal_real) for k in range(10)]
    out.append(("f7", "F1+F7~shift12", ["F7~shift12"], cal_real))
    return [v for v in out if all(t in ext for t in v[2])]


def row_sets(vlist, ext: dict, ts: list) -> dict[str, set]:
    """Pseudo-origins of each row set: those where every feature table used by any variant of the set is defined
    (so every variant of a set trains on the same rows; the F7 set is limited to where GDELT features exist)."""
    ok = {}
    for rs in ("main", "f7"):
        s = set(ts)
        for _, _, tabs, _ in [v for v in vlist if v[0] == rs]:
            for tname in tabs:
                tb = ext[tname]
                cols = [c for c in tb.columns if c != "t"]
                s &= set(tb.loc[tb[cols].notna().all(axis=1), "t"])
        ok[rs] = s
    return ok


# ------------------------------------------------------------------------------------------------------ the kind
def run_rq1_iowa(resolved, spec, cal, panel, nodes, origins, out):
    with _NoNetwork():
        return _run(resolved, spec, cal, panel, nodes, origins, out)


def _run(resolved, spec, cal, panel, nodes, origins, out):
    P, gap, H = resolved["params"], resolved["gap"], resolved["horizons"]
    t0 = time.perf_counter()
    reserved = pd.Timestamp(spec.reserved_start)
    if spec.id != "iowa_monthly":
        raise SystemExit("rq1_iowa runs on the iowa_monthly dataset only")
    if max(origins) >= reserved:
        raise SystemExit(f"refused: every outer origin must precede the reserved block ({reserved.date()})")
    target = resolved["dataset"]["subset"].get("target", "revenue")
    levels, inputs = build_levels(nodes, panel, target)
    final_open = bool((levels.ds >= reserved).any())
    feat_levels = levels[levels.ds < reserved]                       # features, labels, scales: development rows only
    vint_all, inp = IS.load({"name": "iowa_factors"})
    inputs.update(inp)
    vint_all = vint_all[vint_all.period < reserved][["indicator_id", "period", "value", "available_at"]]
    gid = {f["id"]: f["group"] for f in IS.FACTORS}
    if sorted(vint_all.indicator_id.unique()) != sorted(gid):
        raise SystemExit("the factor table does not hold exactly the fixed 22-series list")
    cal_real, cal_shift = calendar_frames()
    ts = list(pd.date_range(pd.Timestamp(P["train_start"]), origins[-1], freq="MS"))
    seeds = P["placebo_seeds"]
    ext = {}
    for g in list(GROUPS) + ["F7"]:
        v = vint_all[vint_all.indicator_id.map(gid) == g]
        ext[g] = group_features(v, g, ts, gap)
        for k, s in enumerate(seeds[g]):
            ext[f"{g}~placebo{k}"] = group_features(placebo(v, int(s)), g, ts, gap).rename(columns=lambda c: c.replace(f"{g}:", f"{g}~p:"))
        ext[f"{g}~shift12"] = group_features(shifted(v, 12), g, ts, gap).rename(columns=lambda c: c.replace(f"{g}:", f"{g}~s:"))
    t_feat_ext = time.perf_counter() - t0
    vlist = variants(ext, cal_real, cal_shift)
    # rows of each row set: pseudo-origins where every table its variants use is defined
    ok_t = row_sets(vlist, ext, ts)
    grid = sorted((pn, {**rq1._lgbm_base(), **over}) for pn, over in P["param_sets"].items())
    tasks, lag_info = [], {}
    for lv in LEVELS:
        L = feat_levels[feat_levels.level == lv]
        names = sorted(L.series.unique())
        lags = rq1.lag_features(vintages_of(L), ts, gap, names)
        base0 = lags.dropna(subset=["y_t"] + [f"lag{k}" for k in range(1, 25)])
        base0 = base0[base0.y_t > 0]
        ylong = L.rename(columns={"ds": "L", "y": "yL"})[["series", "L", "yL"]]
        for rs in ("main", "f7"):
            b = base0[base0.t.isin(ok_t[rs])].reset_index(drop=True)
            lag_info[f"{lv}|{rs}"] = {"pseudo_origins": [str(b.t.min().date()), str(b.t.max().date()), int(b.t.nunique())] if len(b) else None,
                                      "rows": int(len(b)), "series": int(b.series.nunique())}
            for vrs, name, tabs, c in vlist:
                if vrs != rs:
                    continue
                bv, cols = b, []
                for tname in tabs:
                    tb = ext[tname]
                    cols += [x for x in tb.columns if x != "t"]
                    bv = bv.merge(tb, on="t", how="left")
                tasks.append(("lgbm", lv, name, bv, cols, c, ylong, origins, H, gap, grid, int(P.get("inner_months", 12)), float(P.get("ridge_alpha", 1.0))))
        nl = L.rename(columns={"series": "unique_id"})[["unique_id", "ds", "y"]].assign(available_at=lambda x: D.iowa_available_at(x.ds))
        tasks.append(("ets", lv, nl, origins, H, gap))
    t_prep = time.perf_counter() - t0
    workers = int(P.get("workers", 4))
    if workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        order = sorted(range(len(tasks)), key=lambda i: -len(tasks[i][3]) if tasks[i][0] == "lgbm" else -1e9)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            res = dict(zip(order, ex.map(_run_task, [tasks[i] for i in order], chunksize=1)))
        results = [res[i] for i in range(len(tasks))]
    else:
        results = [_run_task(t) for t in tasks]
    t_fit = time.perf_counter() - t0 - t_prep
    fc = pd.concat([r[0] for r in results if len(r[0])], ignore_index=True)
    chosen = sorted([c for r in results for c in r[1]], key=lambda c: (c["level"], c["variant"], c["origin"], c["horizon"]))
    fc, sn = _score_frame(fc, levels, feat_levels, origins, H, gap)
    rowset_of = {n: rs for rs, n, _, _ in vlist}
    pts = _like_for_like(fc, rowset_of)
    metrics = _metrics(pts)
    comps = _comparisons(pts, resolved, P)
    placebo_tab = _placebo_table(pts, H)
    profile = _month_profile(pts)
    elig = levels[(levels.level == "category")].drop_duplicates("series")
    fx = pts.assign(dataset=spec.id, origin=lambda x: x.origin.dt.strftime("%Y-%m-%d"), ds=lambda x: x.ds.dt.strftime("%Y-%m-%d"))
    fx = fx[["dataset", "rowset", "level", "scope", "series", "origin", "horizon", "ds", "method", "y", "yhat", "s_m", "s2"]].sort_values(
        ["rowset", "method", "series", "origin", "horizon"], kind="mergesort")
    pcount = pd.DataFrame(chosen).groupby(["level", "variant", "params"]).size().rename("n").reset_index()
    doc = {"kind": resolved["kind"], "target": target, "variants": [{"rowset": rs, "name": n, "tables": t, "calendar": c is not None} for rs, n, t, c in vlist],
           "external_features": {k: [c for c in v.columns if c != "t"] for k, v in sorted(ext.items()) if "~" not in k},
           "history_features": [f"lag{k}" for k in rq1.LAGS] + list(rq1.SA) + ["tmonth"], "calendar_features": CAL_FEATS,
           "rows": lag_info, "row_set_pseudo_origins": {rs: [str(min(s).date()), str(max(s).date()), len(s)] if s else None for rs, s in ok_t.items()},
           "category_series": {"eligible": sorted(elig.loc[elig.eligible, "series"]), "remainder": sorted(elig.loc[~elig.eligible, "series"])},
           "series_per_level": {lv: int(levels[levels.level == lv].series.nunique()) for lv in LEVELS},
           "scored_series": pts.groupby(["rowset", "scope"]).series.nunique().rename("n").reset_index().to_dict("records"),
           "factor_ids": {g: sorted(i for i, gg in gid.items() if gg == g) for g in sorted(set(gid.values()))},
           "placebo_seeds": seeds, "chosen_param_counts": pcount.to_dict("records"),
           "placebo_summary": placebo_tab, "month_profile_total": profile,
           "confirmatory": [{k: _f(v) for k, v in r.items()} for r in comps[comps.family.str.startswith("confirmatory")].to_dict("records")],
           "snaive_points": int(len(sn)), "final_open": final_open}
    _write(out, resolved, fx, metrics, comps, _clean(doc), [])
    pop = {"points": int(len(pts)), "methods": int(pts.method.nunique()), "series_nodes": int(levels.series.nunique())}
    return OUT, pop, {"timing_seconds": {"external_features": round(t_feat_ext, 1), "prepare": round(t_prep, 1), "fits": round(t_fit, 1)},
                      "workers": workers, "tasks": len(tasks), "_inputs": inputs}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _f(float(o))
    return o


# ------------------------------------------------------------------------------------------------------ scoring
def _score_frame(fc, levels, feat_levels, origins, H, gap):
    """Seasonal naive, the MASE scale s_m (seasonal, m = 12) and the RMSSE scale s2 (squared first differences) of the
    history known at C(O); actuals from the loaded rows."""
    sn, scales = [], []
    for (lv, s), g in feat_levels.groupby(["level", "series"]):
        col = g.set_index("ds")["y"].sort_index()
        for O in origins:
            v = col[col.index <= O].to_numpy(float)                   # month O is published by C(O); nothing later
            s_m = float(np.mean(np.abs(v[12:] - v[:-12]))) if len(v) > 12 else math.nan
            s2 = float(np.mean(np.diff(v) ** 2)) if len(v) > 1 else math.nan
            scales.append({"level": lv, "series": s, "origin": O, "s_m": s_m if s_m > 0 else math.nan, "s2": s2 if s2 > 0 else math.nan})
            for h in H:
                k = math.ceil((gap + h) / 12)
                sn.append({"level": lv, "series": s, "origin": O, "horizon": h, "method": "snaive", "yhat": col.get(rq1._m(O, gap + h - 12 * k), math.nan)})
    sn = pd.DataFrame(sn)
    fc = pd.concat([fc, sn], ignore_index=True)
    fc["ds"] = [rq1._m(o, gap + h) for o, h in zip(fc.origin, fc.horizon)]
    act = levels.rename(columns={"y": "y"})[["level", "series", "ds", "y", "eligible"]]
    fc = fc.merge(act, on=["level", "series", "ds"], how="left").merge(pd.DataFrame(scales), on=["level", "series", "origin"], how="left")
    fc["scope"] = np.where(fc.level != "category", fc.level, np.where(fc.eligible.fillna(False).astype(bool), "category44", "category_remainder"))
    return fc, sn


def _like_for_like(fc, rowset_of):
    """Per row set: points every method of that row set and both references forecast, with defined scales."""
    fc = fc[fc.y.notna() & np.isfinite(fc.s_m) & np.isfinite(fc.s2) & np.isfinite(fc.yhat)]
    parts = []
    key = ["level", "series", "origin", "horizon"]
    for rs in ("main", "f7"):
        ms = {m for m in fc.method.unique() if m in ("snaive", "ets") or rowset_of.get(m.split(":", 1)[1]) == rs}
        g = fc[fc.method.isin(ms)]
        cnt = g.groupby(key).method.nunique()
        full = cnt[cnt == len(ms)].index
        parts.append(g.set_index(key).loc[lambda x: x.index.isin(full)].reset_index().assign(rowset=rs))
    p = pd.concat(parts, ignore_index=True)
    p["ae_s"] = (p.y - p.yhat).abs() / p.s_m
    p["e_s"] = (p.yhat - p.y) / p.s_m
    p["se2"] = (p.y - p.yhat) ** 2 / p.s2
    p["ae"] = (p.y - p.yhat).abs()
    return p


def _metrics(p):
    rows = []
    for (rs, sc), part in p.groupby(["rowset", "scope"]):
        ref = part[part.method == "snaive"].set_index(["series", "origin", "horizon"])["ae_s"]
        for (me, hz), g in list(part.groupby(["method", "horizon"])) + [((me, "all"), g) for me, g in part.groupby("method")]:
            r = ref.loc[g.set_index(["series", "origin", "horizon"]).index]
            rows.append({"rowset": rs, "scope": sc, "method": me, "horizon": str(hz), "n": len(g), "series": g.series.nunique(),
                         "origins": g.origin.nunique(), "mase": g.ae_s.mean(), "rmsse": g.groupby("series").se2.mean().pow(0.5).mean(),
                         "scaled_bias": g.e_s.mean(), "wape": g.ae.sum() / g.y.abs().sum(), "skill_mase_vs_snaive": 1 - g.ae_s.mean() / r.mean()})
    return pd.DataFrame(rows).sort_values(["rowset", "scope", "method", "horizon"], kind="mergesort").reset_index(drop=True)


def _comparisons(p, resolved, P):
    H, spacing, nb, seed = resolved["horizons"], int(resolved["origins"]["spacing"]), int(P.get("n_boot", 2000)), int(resolved["seed"])
    methods_rs = {rs: set(p[p.rowset == rs].method) for rs in ("main", "f7")}
    spec = lambda pairs, rs, sc: [{"filter": {"rowset": rs, "scope": sc, "horizon": h}, "a": a, "b": b, "loss": "ae_s", "h": h}
                                  for h in H for a, b in pairs if a in methods_rs[rs] and b in methods_rs[rs]]
    conf_pairs = [("lgbm:F1", "lgbm:H")]
    fams = []
    if P.get("confirmatory", False):
        c1 = run_family(spec(conf_pairs, "main", "category44"), p, spacing, nb, seed)
        from .significance import verdict
        c1["verdict_holm"] = [verdict(r.ci_lo, r.ci_hi, bool(r.dm_p_holm <= 0.05), r.a, r.b) for r in c1.itertuples()]
        fams.append(c1.assign(family="confirmatory (Holm over this family)"))
    main = [("lgbm:F1~holshift6", "lgbm:F1"), ("arx:F1", "arx:H")] + [(f"lgbm:F1+{g}", "lgbm:F1") for g in GROUPS] + \
           [(f"lgbm:F1+{g}", f"lgbm:F1+{g}~shift12") for g in GROUPS]
    f7 = [("lgbm:F1@F7", "lgbm:H@F7"), ("lgbm:F1+F7", "lgbm:F1@F7"), ("lgbm:F1+all", "lgbm:F1@F7"), ("lgbm:F1+F7", "lgbm:F1+F7~shift12")]
    ex = []
    for sc in ("total", "group", "category44", "county"):
        extra = [] if (sc == "category44" and P.get("confirmatory", False)) else conf_pairs
        ex += spec(extra + main, "main", sc) + spec(f7, "f7", sc)
    c2 = run_family(ex, p, spacing, nb, seed + 500).assign(family="exploratory (BH over this family)")
    c2["verdict_holm"] = ""
    fams.append(c2)
    return pd.concat(fams, ignore_index=True)


def _placebo_table(p, H):
    """Per row set, scope, group and horizon: pooled MASE of the real group vs its 10 placebos and its 12-month shifted
    copy; placebo rank = how many of the placebos have a HIGHER MASE than the real group (the real group beats them)."""
    out = []
    for (rs, sc), part in p[p.method.str.startswith("lgbm:")].groupby(["rowset", "scope"]):
        for h in list(H) + ["all"]:
            g = part if h == "all" else part[part.horizon == h]
            mase = g.groupby("method").ae_s.mean()
            for grp in list(GROUPS) + ["F7"]:
                real = f"lgbm:F1+{grp}"
                if real not in mase:
                    continue
                pl = np.array([mase[m] for m in mase.index if m.startswith(f"{real}~placebo")])
                base = "lgbm:F1" if rs == "main" else "lgbm:F1@F7"
                out.append({"rowset": rs, "scope": sc, "group": grp, "horizon": str(h), "mase_real": _f(mase[real]), "mase_F1": _f(mase.get(base)),
                            "mase_shift12": _f(mase.get(f"{real}~shift12")), "placebos": int(len(pl)),
                            "placebo_min": _f(pl.min()) if len(pl) else None, "placebo_median": _f(float(np.median(pl))) if len(pl) else None,
                            "placebo_max": _f(pl.max()) if len(pl) else None, "placebos_beaten": int((pl > mase[real]).sum()),
                            "placebos_beating_F1": int((pl < mase.get(base, np.nan)).sum())})
    return out


def _month_profile(p):
    """Descriptive: total level, main row set, mean scaled absolute error by target month of year (all horizons pooled
    and per horizon) for H, F1 and seasonal naive."""
    g = p[(p.scope == "total") & (p.rowset == "main") & p.method.isin(["lgbm:H", "lgbm:F1", "snaive"])].assign(moy=lambda x: x.ds.dt.month)
    out = []
    for hz, part in [("all", g)] + [(str(h), x) for h, x in g.groupby("horizon")]:
        t = part.groupby(["moy", "method"]).agg(mase=("ae_s", "mean"), n=("ae_s", "size"), bias=("e_s", "mean")).reset_index()
        out += [{"horizon": hz, "month": int(r.moy), "method": r.method, "mase": _f(r.mase), "bias": _f(r.bias), "n": int(r.n)} for r in t.itertuples()]
    return out


KINDS = {"rq1_iowa": run_rq1_iowa}
