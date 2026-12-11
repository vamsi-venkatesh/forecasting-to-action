"""Addition D9 of PROTOCOL_IOWA_OPS.md (commit 125b7ed): outside factors in the weekly Iowa ordering case, experiment part.

    python -m forecast_worker.experiments.iowa_factors tables                     build and check the factor tables (no model)
    python -m forecast_worker.experiments.iowa_factors time   [--variant H+W1+W3]  one block, one variant, timed (scratch)
    python -m forecast_worker.experiments.iowa_factors select [--shard i/n] [--workers 4]   stage factors_select
    python -m forecast_worker.experiments.iowa_factors run    [--shard i/n] [--workers 4]   stage factors_run
    python -m forecast_worker.experiments.iowa_factors seal2                       second sealed forecast (driver)
    python -m forecast_worker.experiments verify <run dir>

Factor groups (D9, fixed): W1 calendar (known in advance), W2 Des Moines weather (NOAA GHCN-Daily, station
USW00014933 "DES MOINES INTL AP"), W3 the monthly economy and price series of the monthly study (groups F2 to F5 of
iowa_sources.FACTORS), W4 the cached GDELT phrase counts (F7). The model is the product's weekly global LightGBM inside
the scale path (scale-rule-3: it is a member of the r3 combinations); a variant differs from H only by the added
columns (params["scale_lgbm_exog"], scale/globalml.Exog). Every variant trains on the same panel rows as the recorded
forecasts (`iowa_ops.forecasts`: the 2,238 items of the union, blocks of 8 origins).

Timing (D9, tested). A forecast made at the end of week t (origin t) may use a factor row only when its available_at is
not later than the end of the Sunday of week t, i.e. available_at <= Monday(t + 1) 00:00 UTC, the moment the week's
sales row is published (iowa_ops.PUBLISH_DAYS). Every factor table is indexed by the target week d and its row d is
built from rows with available_at <= d 00:00 UTC only (the cut of origin d - 1). The model's training row (series, d)
reads row d; a forecast from origin o reads, for an as-of column, row o + 1 for every target week, and for a W1 column
the row of the target week itself (scale/globalml.Exog).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import iowa_ops as O
from ..scale import factors as FX

# ------------------------------------------------------------------------------------------------ NOAA daily (W2)
NOAA_DIR = "iowa_noaa_daily"
STATION = {"id": "USW00014933", "name": "DES MOINES INTL AP", "state": "IA", "lat": 41.5339, "lon": -93.6531, "elev_m": 286.2,
           "checked_in": "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt",
           "station_list_sha256": "437ee87f0343bcad408a492cf7a02163fb69255364c541b4006d5d76055d0dc3",
           "station_list_line": "USW00014933  41.5339  -93.6531  286.2 IA DES MOINES INTL AP             GSN     72546"}
NOAA_URL = ("https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=USW00014933&startDate=2011-01-01"
            "&endDate=2026-10-25&dataTypes=TMAX,TMIN,PRCP,SNOW&format=csv&units=standard&includeAttributes=false")
NOAA_FILES = {"raw/USW00014933_2011-01-01_2026-10-25.csv": "6f8aab229e7d9e548789104e66557500c902eeb3431fc433e4da438bf0062acb"}
NOAA_RETRIEVED = "2026-11-18T01:32Z (generic client string 'thesis-research-client/1.0', no personal data)"
NOAA_LICENCE = "NOAA NCEI GHCN-Daily: US government work, public domain"
WEATHER_END = pd.Timestamp("2026-10-25")

# ------------------------------------------------------------------------------------------------ axis and settings
AXIS = pd.date_range(O.FIRST_WEEK, "2027-03-01", freq="7D")      # target weeks of every table (W1 needs the live weeks)
SEEDS = (1, 2, 3, 4, 5)
SHIFT_W1 = 26
SHIFT = 52
GROUPS = ("W1", "W2", "W3", "W4")
W3_GROUPS = ("F2", "F3", "F4", "F5")
EVENTS = ("new_years_eve", "super_bowl", "st_patricks", "easter", "halloween", "thanksgiving", "christmas", "federal_other")
SEL_EVERY = 4                     # selection origins: every fourth week of the tuning year
SEL_H = (1, 2)
SEL_END = pd.Timestamp("2024-11-04")


def _sha(path: Path) -> str:
    return O._sha(path)


def cut_of(target_week) -> pd.Timestamp:
    """The latest available_at a row may carry to enter table row `target_week` (origin = target_week - 1 week)."""
    return FX.cut_of(target_week)


# ------------------------------------------------------------------------------------------------ W1 calendar
# D10: the calendar is a product function now (forecast_worker/scale/factors.py); these names stay for the D9 code.
easter, super_bowl, event_dates, observed = FX.easter, FX.super_bowl, FX.event_dates, FX.observed


def calendar_weekly(weeks: pd.DatetimeIndex = AXIS, shift_events: int = 0) -> pd.DataFrame:
    """W1 per target week (scale/factors.calendar_weekly, the D9 definition moved there unchanged)."""
    return FX.calendar_weekly(weeks, shift_events)


# ------------------------------------------------------------------------------------------------ W2 weather
def load_noaa_daily() -> tuple[pd.DataFrame, dict]:
    from .datasets import checked, data_dir
    root = data_dir() / NOAA_DIR
    inputs = {str(root / rel): checked(root / rel, d) for rel, d in NOAA_FILES.items()}
    d = pd.read_csv(root / next(iter(NOAA_FILES)), dtype={"STATION": str})
    if set(d.STATION) != {STATION["id"]}:
        raise SystemExit("NOAA file holds another station")
    d["date"] = pd.to_datetime(d.DATE)
    if d.date.max() > WEATHER_END:
        raise SystemExit("NOAA file has a day after 2026-10-25")
    return d[["date", "TMAX", "TMIN", "PRCP", "SNOW"]].rename(columns=str.lower), inputs


def weather_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Long weekly table (indicator_id, period = Monday, value, available_at, days): means of TMAX and TMIN, sums of
    PRCP and SNOW over the days with a value (Monday to Sunday). A week is available when it has ended: Monday after it,
    00:00 UTC. Only complete weeks up to the week ending 2026-10-25."""
    d = daily.copy()
    d["week"] = d.date - pd.to_timedelta(d.date.dt.weekday, unit="D")
    rows = []
    for col, how in (("tmax", "mean"), ("tmin", "mean"), ("prcp", "sum"), ("snow", "sum")):
        g = d.groupby("week")[col]
        v = g.mean() if how == "mean" else g.sum(min_count=1)
        n = g.count()
        rows.append(pd.DataFrame({"indicator_id": f"{col}_{how}", "period": v.index, "value": v.to_numpy(float), "days": n.to_numpy()}))
    w = pd.concat(rows, ignore_index=True)
    w = w[(w.period + pd.Timedelta(days=6)) <= WEATHER_END]
    w["available_at"] = (w.period + pd.Timedelta(days=7)).dt.tz_localize("UTC")
    return w.sort_values(["indicator_id", "period"], ignore_index=True)


with_deviation = FX.with_deviation              # D10: product functions (scale/factors.py), moved unchanged
weather_placebo = FX.weekly_placebo


def weather_features(w: pd.DataFrame, weeks: pd.DatetimeIndex = AXIS, prefix: str = "w2:") -> pd.DataFrame:
    """Row d: per weekly indicator (values and |dev) the value of the latest week with available_at <= cut_of(d)."""
    return FX.weekly_features(w, weeks, prefix)


# ------------------------------------------------------------------------------------------------ W3 / W4 monthly
def monthly_features(vint: pd.DataFrame, weeks: pd.DatetimeIndex = AXIS, prefix: str = "") -> tuple[pd.DataFrame, pd.Series]:
    """scale/factors.monthly_features (the D9 definition moved there unchanged)."""
    return FX.monthly_features(vint, weeks, prefix)


def load_monthly() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(W3 vintages = F2..F5, W4 vintages = F7, input checksums) from the cached files of the monthly study (iowa_sources;
    checksums verified, no network)."""
    from . import iowa_sources as IS
    v, inputs = IS.load_vintages()
    grp = {f["id"]: f["group"] for f in IS.FACTORS}
    v = v.assign(group=v.indicator_id.map(grp))
    cols = ["indicator_id", "period", "value", "available_at"]
    return v[v.group.isin(W3_GROUPS)][cols].reset_index(drop=True), v[v.group == "F7"][cols].reset_index(drop=True), inputs


def monthly_placebo(v: pd.DataFrame, seed: int) -> pd.DataFrame:
    """rq1_iowa.placebo's rule, as the product function scale/factors.monthly_placebo (tested equal)."""
    return FX.monthly_placebo(v, seed)


shifted = FX.shifted


def factor_tables(cut: pd.Timestamp | None = None) -> tuple[dict[str, pd.DataFrame], dict, dict]:
    """Every group table D9 needs: W1, W1~shift26, and for W2, W3, W4 the real table, ~placebo1..5 and ~shift52.
    cut: drop every source row with available_at after it first (the second seal: 2026-10-26 00:00 UTC).
    Returns (tables, input checksums, info)."""
    tabs, info = {}, {}
    tabs["W1"] = calendar_weekly()
    tabs["W1~shift26"] = calendar_weekly(shift_events=SHIFT_W1)
    daily, inp = load_noaa_daily()
    w = weather_weekly(daily)
    w3, w4, inp2 = load_monthly()
    inputs = {**inp, **inp2}
    if cut is not None:
        w, w3, w4 = (x[x.available_at <= cut] for x in (w, w3, w4))
    info["W2"] = {"weeks": int(w.period.nunique()), "first_week": str(w.period.min().date()), "last_week": str(w.period.max().date()),
                  "days_missing": {k: int((7 - g.days).clip(lower=0).sum()) for k, g in w.groupby("indicator_id")}}
    tabs["W2"] = weather_features(with_deviation(w))
    for s in SEEDS:
        tabs[f"W2~placebo{s}"] = weather_features(with_deviation(weather_placebo(w, s)))
    tabs["W2~shift52"] = shifted(tabs["W2"], SHIFT)
    for g, v in (("W3", w3), ("W4", w4)):
        t, seen = monthly_features(v, prefix=g.lower() + ":")
        tabs[g] = t
        info[g] = {"series": sorted(v.indicator_id.unique()), "columns": t.shape[1],
                   "timing_violations": int((seen > pd.DatetimeIndex([cut_of(d) for d in AXIS])).sum())}
        for s in SEEDS:
            tabs[f"{g}~placebo{s}"] = monthly_features(monthly_placebo(v, s), prefix=g.lower() + ":")[0]
        tabs[f"{g}~shift52"] = shifted(t, SHIFT)
    return tabs, inputs, info


def variants() -> list[tuple[str, list[str]]]:
    """The 24 D9 variants per origin: name, group tables it adds."""
    v = [("H", []), ("H+W1", ["W1"]), ("H+W1+W2", ["W1", "W2"]), ("H+W1+W3", ["W1", "W3"]), ("H+W1+W4", ["W1", "W4"]),
         ("H+W1~shift26", ["W1~shift26"])]
    for g in ("W2", "W3", "W4"):
        v += [(f"H+W1+{g}~placebo{s}", ["W1", f"{g}~placebo{s}"]) for s in SEEDS] + [(f"H+W1+{g}~shift52", ["W1", f"{g}~shift52"])]
    return v


def variant_table(tabs: dict, parts: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """The added-column table of one variant (columns renamed per part so a control never shares a name with the real
    group) and its known-in-advance columns (W1 and its control)."""
    cols, known = [], []
    for p in parts:
        t = tabs[p].copy()
        t.columns = [c if "~" not in p else c.replace(":", "~" + p.split("~")[1] + ":", 1) for c in t.columns]
        if p.startswith("W1"):
            known += list(t.columns)
        cols.append(t)
    t = pd.concat(cols, axis=1).astype(np.float32)
    t.index.name = "ds"
    return t, known


def write_variant(tabs: dict, parts: list[str], path: Path) -> dict:
    """Writes the table as parquet (ds + columns) and returns params["scale_lgbm_exog"] for it."""
    t, known = variant_table(tabs, parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    t.reset_index().to_parquet(path, index=False)
    return {"path": str(path), "sha256": _sha(path), "known": sorted(known)}


# ------------------------------------------------------------------------------------------------ selection frame
def selection_origins(weeks: pd.DatetimeIndex) -> list[int]:
    """13 origins: every fourth week of the tuning year, from its first week (absolute week indices)."""
    a = weeks.get_loc(pd.Timestamp(O.YEARS["tuning"][0]))
    o = [a + SEL_EVERY * k for k in range(13)]
    assert weeks[o[-1]] + pd.Timedelta(weeks=max(SEL_H)) < SEL_END
    return o


def selection_blocks(weeks: pd.DatetimeIndex) -> list[tuple[int, list[int]]]:
    """(block index of iowa_ops.block_origins, the selection origins in it)."""
    sel = set(selection_origins(weeks))
    return [(b, [o for o in org if o in sel]) for b, org in enumerate(O.block_origins(weeks)) if sel & set(org)]


def scaled_errors(fc: pd.DataFrame, items: list[str], weeks: pd.DatetimeIndex, Y: np.ndarray, keep: np.ndarray, start: int) -> pd.DataFrame:
    """|forecast - demand| / scale per item (RESULTS_IOWA_OPS.md section 6: mean |lag-1 difference| of the weeks before
    the year; items with zero scale left out), for the items in `keep`."""
    ix = pd.Index(items)
    scale = np.abs(np.diff(Y[:, :start], axis=1)).mean(axis=1)
    i = ix.get_indexer(fc.unique_id.astype(str))
    o = weeks.get_indexer(pd.to_datetime(fc.origin))
    t = o + fc.horizon.to_numpy(int)
    ok = (i >= 0) & keep[np.maximum(i, 0)] & (scale[np.maximum(i, 0)] > 0)
    f = fc[ok]
    i, t = i[ok], t[ok]
    return pd.DataFrame({"series": f.unique_id.astype(str).to_numpy(), "origin": f.origin.astype(str).to_numpy(), "horizon": f.horizon.to_numpy(int),
                         "loss": np.abs(f.yhat.to_numpy(float) - Y[i, t]) / scale[i]})


# ------------------------------------------------------------------------------------------------ scale runs
def run_params(workers: int, exog: dict | None, issue_refit: bool = True) -> dict:
    """The recorded forecasts' job parameters (iowa_ops.forecasts) plus the variant's added columns."""
    p = O.scale_params(O.FC_HORIZON, O.FC_HOLDOUT, workers)
    if exog:
        p["scale_lgbm_exog"] = exog
    if not issue_refit:
        p["scale_issue_refit"] = False
    return p


def block_run(work: Path, ids, weeks, Yu, org: list[int], params: dict, keep_origins: set[str]) -> tuple[pd.DataFrame, dict]:
    """One scale-path evaluation of an iowa_ops.forecasts block (panel to the week after its last origin), its
    selected tail rows at `keep_origins`."""
    import shutil
    last = min(org[-1] + 1, len(weeks) - 1)
    panel = work / "panel" / "sales_weekly.csv"
    if not panel.exists():
        O.write_panel(panel, ids, weeks, Yu, last)
    sc = work / "scale"
    if sc.exists():
        shutil.rmtree(sc)
    r = O.run_scale(work / "panel", sc, params)
    t, sel = O._selected_tail(sc, keep_origins)
    tm = json.loads((sc / "scale_timing.json").read_text())
    shutil.rmtree(sc)
    return t, {"seconds": r["seconds"], **sel, "parent_peak_rss_mb": tm["execution"].get("parent_peak_rss_mb"),
               "lgbm_seconds": {k: tm["seconds"].get(k, {}).get("lgbm_global") for k in ("backtest", "tail")}}


def _shard(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 0, 1
    a, b = spec.split("/")
    return int(a), int(b)


def _ctx_arrays():
    items, weeks, Y, D = O.demand_matrix()
    u = O.union_items(Y, weeks)
    return items, weeks, Y, D, u, [items[i] for i in np.flatnonzero(u)]


SELECT_CFG = Path(__file__).resolve().parent / "configs" / "iowa_factors.json"
SELECTED = Path(__file__).resolve().parent / "configs" / "iowa_factors_selected.json"


def _resolved_select(cfg: dict) -> dict:
    return {"stage": "factors_select", "protocol": "PROTOCOL_IOWA_OPS.md addition D9 (commit 125b7ed)", "config": cfg,
            "variants": [v for v, _ in variants()], "seeds": list(SEEDS), "shift_w1": SHIFT_W1, "shift": SHIFT,
            "noaa": NOAA_FILES, "system": {k: v for k, v in run_params(1, None, False).items() if k != "workers"}}


def select(workers: int = 4, shard: str | None = None, cfg_path: Path = SELECT_CFG) -> Path:
    """Stage factors_select. Resumable; with --shard i/n only jobs j with j % n == i are run (parts kept); the stage
    finishes (tables, manifest) in the call that finds every part present."""
    from .harness import verify
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg = json.loads(Path(cfg_path).read_text())
    resolved = _resolved_select(cfg)
    out = O.run_dir("iowa_factors_select", resolved)
    if (out / "manifest.json").exists():
        return out
    from .datasets import data_dir
    rec = data_dir() / "runs" / cfg["forecasts_run"]
    if verify(rec):
        raise SystemExit("recorded forecasts do not verify")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    items, weeks, Y, D, u, ids = _ctx_arrays()
    tabs, inputs, info = factor_tables()
    if any(info[g]["timing_violations"] for g in ("W3", "W4")):
        raise SystemExit(f"timing violation in a factor table: {info}")
    blocks = selection_blocks(weeks)
    jobs = [(b, org, v, parts) for b, org in blocks for v, parts in variants()]
    i0, n = _shard(shard)
    recf = pd.read_parquet(rec / "system_forecasts.parquet")
    allorg = O.block_origins(weeks)
    for j, (b, sorg, v, parts) in enumerate(jobs):
        stem = f"b{b:02d}_{v.replace('+', '_').replace('~', '-')}"
        if (out / "parts" / f"{stem}.parquet").exists() or j % n != i0:
            continue
        work = out / f"work_{b:02d}_{i0}"
        exog = write_variant(tabs, parts, work / "exog" / f"{stem}.parquet") if parts else None
        keep = {str(weeks[o].date()) for o in allorg[b]} if v == "H" else {str(weeks[o].date()) for o in sorg}
        t, meta = block_run(work, ids, weeks, Y[u], allorg[b], run_params(workers, exog, False), keep)
        if v == "H":                                      # the recorded path: every origin of the block must be equal
            r = recf[recf.origin.isin(keep)].sort_values(["unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
            s_ = t.sort_values(["unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
            cols = ["unique_id", "origin", "horizon", "yhat", "lo_80", "hi_80", "model"]
            same = len(r) == len(s_) and r[cols].equals(s_[cols])
            meta["equals_recorded"] = bool(same)
            meta["recorded_rows_compared"] = int(len(r))
            if not same:
                raise SystemExit(f"H does not reproduce the recorded forecasts in block {b}")
        t = t[t.origin.isin({str(weeks[o].date()) for o in sorg}) & t.horizon.isin(SEL_H)]
        t[["unique_id", "origin", "horizon", "yhat", "model", "demand_class"]].to_parquet(out / "parts" / f"{stem}.parquet", index=False)
        (out / "parts" / f"{stem}.json").write_text(json.dumps({"block": b, "variant": v, "columns": 0 if not exog else
                                                               int(pd.read_parquet(exog["path"]).shape[1] - 1), **meta}, indent=1) + "\n")
        print(f"{stem} {meta['seconds']} s", flush=True)
        import shutil
        shutil.rmtree(work / "exog", ignore_errors=True)
    import shutil
    for w in out.glob(f"work_*_{i0}"):
        shutil.rmtree(w, ignore_errors=True)
    stems = [f"b{b:02d}_{v.replace('+', '_').replace('~', '-')}" for b, _, v, _ in jobs]
    if not all((out / "parts" / f"{s}.parquet").exists() for s in stems):
        print(f"parts present {sum((out / 'parts' / f'{s}.parquet').exists() for s in stems)} of {len(stems)}")
        return out
    # ---- every part present: the selection
    fc = pd.concat([pd.read_parquet(out / "parts" / f"{s}.parquet").assign(method=v) for s, (_, _, v, _) in zip(stems, jobs)], ignore_index=True)
    meta = [json.loads((out / "parts" / f"{s}.json").read_text()) for s in stems]
    start = weeks.get_loc(pd.Timestamp(O.YEARS["tuning"][0]))
    E = O.eligible(Y, start)
    err = pd.concat([scaled_errors(g, items, weeks, Y, E, start).assign(method=v) for v, g in fc.groupby("method", sort=False)], ignore_index=True)
    tabs_out = selection_tables(err, cfg)
    names = []
    for k, df in tabs_out.items():
        if isinstance(df, pd.DataFrame):
            names.append(O._write(out, f"{k}.csv", df))
    sel = tabs_out["selected"]
    sel.update({"eligible_items_tuning": int(E.sum()), "origins": sorted(fc.origin.unique().tolist()), "horizons": list(SEL_H)})
    names.append(O._write(out, "selected.json", sel))
    names.append(O._write(out, "factor_info.json", info))
    names.append(O._write(out, "run_parts.json", meta))
    import shutil
    shutil.rmtree(out / "parts")
    write_manifest_inputs = [O.WEEKLY, O.WAREHOUSE, O.ITEMS, rec / "manifest.json", Path(cfg_path)] + [Path(p) for p in sorted(inputs)]
    O.write_manifest(out, "iowa_factors_select", resolved, write_manifest_inputs, names, started, t0,
                     {"wall_seconds_parts_sum": round(sum(m["seconds"] for m in meta), 1)})
    return out


GROUP_TESTS = {"W1": ("H+W1", "H", ["H+W1~shift26"]),
               "W2": ("H+W1+W2", "H+W1", [f"H+W1+W2~placebo{s}" for s in SEEDS] + ["H+W1+W2~shift52"]),
               "W3": ("H+W1+W3", "H+W1", [f"H+W1+W3~placebo{s}" for s in SEEDS] + ["H+W1+W3~shift52"]),
               "W4": ("H+W1+W4", "H+W1", [f"H+W1+W4~placebo{s}" for s in SEEDS] + ["H+W1+W4~shift52"])}


def selection_tables(err: pd.DataFrame, cfg: dict) -> dict:
    """Pooled error of every variant on the points every variant has; per group the paired test (rq2.run_family: DM-HLN
    with the overlap lags of spacing 4, block bootstrap, Holm over the two horizons) against its baseline, and the
    comparison of its pooled error with each control. A group passes when (a) at one or more horizons the Holm p is
    below 0.05 and the bootstrap interval of (variant - baseline) lies below zero, and (b) its pooled error over both
    horizons is below that of every control."""
    from .rq2 import run_family
    w = err.pivot_table(index=["origin", "series", "horizon"], columns="method", values="loss", aggfunc="first")
    allv = [v for v, _ in variants()]
    common = w[allv].dropna()
    pooled = pd.DataFrame([{"variant": v, "pooled_error": float(common[v].mean()),
                            **{f"error_h{h}": float(common[v].xs(h, level="horizon").mean()) for h in SEL_H},
                            "points": int(len(common)), "points_of_variant": int(w[v].notna().sum())} for v in allv])
    long = common.reset_index().melt(id_vars=["origin", "series", "horizon"], var_name="method", value_name="loss")
    tests, groups = [], {}
    for g, (a, b, ctrl) in GROUP_TESTS.items():
        specs = [{"filter": {"horizon": h}, "a": a, "b": b, "loss": "loss", "h": h} for h in SEL_H]
        r = run_family(specs, long, SEL_EVERY, int(cfg["n_boot"]), int(cfg["seed"]))
        r.insert(0, "group", g)
        tests.append(r)
        pa = {int(x.horizon): bool(x.dm_p_holm < 0.05 and x.ci_hi < 0) for x in r.itertuples()}
        pe = pooled.set_index("variant").pooled_error
        cond_b = {c: bool(pe[a] < pe[c]) for c in ctrl}
        groups[g] = {"variant": a, "baseline": b, "pooled_error": float(pe[a]), "baseline_pooled_error": float(pe[b]),
                     "a_by_horizon": pa, "condition_a": any(pa.values()), "controls": {c: float(pe[c]) for c in ctrl},
                     "condition_b_by_control": cond_b, "condition_b": all(cond_b.values()),
                     "passed": any(pa.values()) and all(cond_b.values())}
    passed = [g for g in GROUP_TESTS if groups[g]["passed"]]
    driver = "H" + "".join(f"+{g}" for g in passed)
    sel = {"groups": groups, "passed": passed, "driver": driver,
           "result": ("no group passed; driver forecast = H" if not passed else f"driver forecast = {driver}"),
           "reading_of_condition_a": "D9 (a): a Holm-adjusted p below 0.05 over the two horizons with a block-bootstrap interval "
                                     "that excludes zero. Read as: at one or more of the two horizons the Holm p < 0.05 and the "
                                     "interval of (variant - baseline) is entirely below zero. Both horizons are shown."}
    return {"pooled": pooled, "tests": pd.concat(tests, ignore_index=True), "selected": sel}


# ------------------------------------------------------------------------------------------------ timing probe
def time_one(variant: str = "H+W1+W3", workers: int = 6) -> dict:
    """One block, one variant, into a scratch folder (deleted); the time of one origin's evaluation for the report."""
    import shutil
    import tempfile
    items, weeks, Y, D, u, ids = _ctx_arrays()
    t1 = time.perf_counter()
    tabs, _, info = factor_tables()
    t_tabs = time.perf_counter() - t1
    parts = dict(variants())[variant]
    b, sorg = selection_blocks(weeks)[1]
    work = Path(tempfile.mkdtemp(prefix="iowa_factors_time_"))
    try:
        exog = write_variant(tabs, parts, work / "exog" / "x.parquet") if parts else None
        t, meta = block_run(work, ids, weeks, Y[u], O.block_origins(weeks)[b], run_params(workers, exog, False),
                            {str(weeks[o].date()) for o in sorg})
    finally:
        shutil.rmtree(work)
    return {"variant": variant, "block": b, "seconds_block_evaluation": meta["seconds"], "seconds_factor_tables": round(t_tabs, 1),
            "rows": int(len(t)), "parent_peak_rss_mb": meta["parent_peak_rss_mb"], "lgbm_seconds": meta["lgbm_seconds"], "info": info}


# ------------------------------------------------------------------------------------------------ stage factors_run
DRV = "driver"
DRIVER_LIVE = Path(__file__).resolve().parent / "configs" / "iowa_factors_live_chosen.json"
SEAL2 = Path(__file__).resolve().parent / "configs" / "iowa_factors_seal2.json"
PH = "post hoc, exploratory"


def driver_parts(sel: dict) -> list[str]:
    """The added-column tables of the driver forecast: the groups that passed, nothing else (W1 only if it passed)."""
    return [g for g in GROUPS if g in sel["passed"]]


def _selected() -> dict:
    if not SELECTED.exists():
        raise SystemExit(f"{SELECTED} is missing: the selection must be committed before stage factors_run")
    return json.loads(SELECTED.read_text())


def _resolved_run(cfg: dict, sel: dict) -> dict:
    return {"stage": "factors_run", "protocol": "PROTOCOL_IOWA_OPS.md addition D9 (commit 125b7ed)", "config": cfg,
            "selected": {k: sel[k] for k in ("passed", "driver", "selection_run")}, "selected_sha256": _sha(SELECTED),
            "system": {k: v for k, v in run_params(1, None).items() if k != "workers"}, "block": O.BLOCK, "warmup": O.WARMUP}


def with_forecasts(ctx, fc: pd.DataFrame):
    """A shallow copy of iowa_ops.Ctx whose system forecasts are `fc` (the driver forecast)."""
    import copy
    on = copy.copy(ctx)
    on.F = O.forecast_tensor(fc, ctx.items, ctx.weeks)
    on.LO = O.forecast_tensor(fc, ctx.items, ctx.weeks, 2, "lo_80")
    on.HI = O.forecast_tensor(fc, ctx.items, ctx.weeks, 2, "hi_80")
    return on


def run(workers: int = 4, shard: str | None = None, cfg_path: Path = SELECT_CFG) -> Path:
    """Stage factors_run: the driver forecast for every block of iowa_ops.forecasts (same origins, same refit pattern,
    same panel), then accuracy, ordering simulation and paired differences (all post hoc, exploratory)."""
    from .datasets import data_dir
    from .harness import verify
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    cfg, sel = json.loads(Path(cfg_path).read_text()), _selected()
    if not sel["passed"]:
        raise SystemExit("no group passed; driver forecast = H (D9): stage factors_run is not run")
    resolved = _resolved_run(cfg, sel)
    out = O.run_dir("iowa_factors_run", resolved)
    if (out / "manifest.json").exists():
        return out
    runs = data_dir() / "runs"
    fc_dir = runs / cfg["forecasts_run"]
    pc = json.loads(O.POSTHOC.read_text())
    rec = {k: runs / v for k, v in pc["recorded_runs"].items()}
    for d in [fc_dir, runs / sel["selection_run"], *rec.values()]:
        if verify(d):
            raise SystemExit(f"{d} does not verify")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    items, weeks, Y, D, u, ids = _ctx_arrays()
    tabs, inputs, info = factor_tables()
    blocks = O.block_origins(weeks)
    i0, n = _shard(shard)
    for b, org in enumerate(blocks):
        part = out / "parts" / f"block_{b:02d}.parquet"
        if part.exists() or b % n != i0:
            continue
        work = out / f"work_{i0}"
        import shutil
        shutil.rmtree(work, ignore_errors=True)
        exog = write_variant(tabs, driver_parts(sel), work / "exog.parquet")
        t, meta = block_run(work, ids, weeks, Y[u], org, run_params(workers, exog), {str(weeks[o].date()) for o in org})
        t.to_parquet(part, index=False, compression="zstd")
        (out / "parts" / f"block_{b:02d}.json").write_text(json.dumps({"block": b, **meta}, indent=1) + "\n")
        shutil.rmtree(work, ignore_errors=True)
        print(f"block {b} {meta['seconds']} s", flush=True)
    if not all((out / "parts" / f"block_{b:02d}.parquet").exists() for b in range(len(blocks))):
        print("parts present", sum((out / "parts" / f"block_{b:02d}.parquet").exists() for b in range(len(blocks))), "of", len(blocks))
        return out
    fc = pd.concat([pd.read_parquet(out / "parts" / f"block_{b:02d}.parquet") for b in range(len(blocks))], ignore_index=True)
    fc = fc.sort_values(["unique_id", "origin", "horizon"], kind="mergesort").reset_index(drop=True)
    fc.to_parquet(out / "driver_forecasts.parquet", index=False, compression="zstd")
    meta = [json.loads((out / "parts" / f"block_{b:02d}.json").read_text()) for b in range(len(blocks))]
    names = ["driver_forecasts.parquet", O._write(out, "blocks.json", meta)]
    names += evaluate_driver(out, fc, fc_dir, rec, pc, cfg)
    import shutil
    shutil.rmtree(out / "parts")
    O.write_manifest(out, "iowa_factors_run", resolved,
                     [O.WEEKLY, O.WAREHOUSE, O.ITEMS, O.COSTS, fc_dir / "system_forecasts.parquet", Path(cfg_path), SELECTED, O.POSTHOC, O.CHOSEN]
                     + [rec[k] / "manifest.json" for k in rec] + [Path(p) for p in sorted(inputs)], names, started, t0,
                     {"scale_seconds_sum": round(sum(m["seconds"] for m in meta), 1)})
    return out


def evaluate_driver(out: Path, fc: pd.DataFrame, fc_dir: Path, rec: dict, pc: dict, cfg_f: dict) -> list[str]:
    """Settings of the driver on the tuning year (fill-0.95 rule of section 4, lowest-cost rule of D3), then tuning
    year, year 1 and year 2 at those settings next to the recorded system, spreadsheet and fixed rule; paired
    differences (section 5 test, Holm over the three per period and selection); accuracy rows (section 6). The
    recorded rows are recomputed and must equal the recorded curve.csv rows. Then the driver's D3 live setting
    (lowest year-2 total cost on the D3 grid)."""
    cfg = json.loads(O.CONFIG.read_text())
    ctx = O.Ctx(fc_dir)
    drv = with_forecasts(ctx, fc)
    W, lead, taus = int(cfg["lead_time"]) + 1, int(cfg["lead_time"]), list(cfg["grids"]["system_tau"])
    bs = pc["baseline_settings"]
    yt = O.year_frame(ctx, "tuning")
    ct, _, _ = O.run_settings(drv, yt, W, lead, {"system": taus}, set())
    sel = {"fill": O.choose([(r.setting, r.fill_rate) for r in ct.itertuples()], cfg["target_fill"]),
           "lowest_cost": O.lowest_cost(ct, {"system": taus})["system"]["setting"]}
    if sel["fill"] is None:
        raise SystemExit("no tau reaches the fill target with the driver")
    rec_sys = {"fill": json.loads(O.CHOSEN.read_text())["chosen"]["system"],
               "lowest_cost": float(pd.read_csv(rec["tuning"] / "curve.csv").query("method == 'system'").set_index("setting").total.idxmin())}
    rows, comps, accs, checks = [], [], [], {}
    for yr in ("tuning", "year1", "year2"):
        yf = O.year_frame(ctx, yr)
        g_off = {"system": sorted({rec_sys["fill"], rec_sys["lowest_cost"]}), "spreadsheet": sorted({bs[x]["spreadsheet"] for x in bs}),
                 "fixed": sorted({bs[x]["fixed"] for x in bs})}
        keep_off = {(k, v) for k, vs in g_off.items() for v in vs}
        off, kept_off, _ = O.run_settings(ctx, yf, W, lead, g_off, keep_off)
        rc = pd.read_csv(rec[yr] / "curve.csv")
        m = off.merge(rc, on=["method", "setting", "hold_rate", "lead_time"], suffixes=("", "_rec"))
        checks[f"{yr}_recorded_rows_equal"] = bool(len(m) == len(off) and np.allclose(m.total, m.total_rec, rtol=1e-10) and np.allclose(m.fill_rate, m.fill_rate_rec, rtol=1e-10))
        on, kept_on, info_on = O.run_settings(drv, yf, W, lead, {"system": sorted(set(sel.values()))}, {("system", v) for v in sel.values()})
        kept = {**kept_off, **{(DRV, t): v for (_, t), v in kept_on.items()}}
        for x in ("fill", "lowest_cost"):
            for lab, mth, st, frame in [("driver forecast", DRV, sel[x], on.assign(method=DRV)), ("recorded system", "system", rec_sys[x], off),
                                        ("recorded", "spreadsheet", bs[x]["spreadsheet"], off), ("recorded", "fixed", bs[x]["fixed"], off)]:
                r = frame[(frame.method == mth) & (frame.setting == st)].iloc[0]
                rows.append({"period": yr, "selection": x, "method": mth, "setting": st, "version": lab,
                             **{c: r[c] for c in ("avg_stock_usd", "holding", "lost_margin", "total", "fill_rate", "weeks_without_stockout", "bottles_lost", "bottles_demanded")}})
            c = O.confirm(kept, [((DRV, sel[x]), ("system", rec_sys[x])), ((DRV, sel[x]), ("spreadsheet", bs[x]["spreadsheet"])),
                                 ((DRV, sel[x]), ("fixed", bs[x]["fixed"]))], lags=W - 1, n_boot=int(cfg["n_boot"]), seed=int(cfg["seed"]))
            c.insert(0, "role", f"{PH}; not a test of a pre-specified claim")
            comps.append(c.assign(period=yr, selection=x))
        if yr != "tuning":
            a = O.accuracy(drv, yf)
            a = a[a.method == "system"].assign(method=DRV)
            r0 = pd.read_csv(rec[yr] / "accuracy.csv")
            r0 = r0[r0.method == "system"].assign(method="system (recorded)")
            accs.append(pd.concat([a, r0], ignore_index=True).assign(period=yr))
    if not all(checks.values()):
        raise SystemExit(f"recorded rows not reproduced: {checks}")
    # D3 live setting of the driver: lowest year-2 total cost on the D3 tau grid (base costs, lead time 1)
    y2 = O.year_frame(ctx, "year2")
    cl, _, _ = O.run_settings(drv, y2, 2, 1, {"system": O.D3_GRIDS["system"]}, set())
    live = O.lowest_cost(cl, {"system": O.D3_GRIDS["system"]})["system"]
    tied = sorted(float(v) for v in cl[np.isclose(cl.total, live["total"], rtol=0, atol=1e-6)].setting)
    live_doc = {"chosen": {DRV: live["setting"]}, "year2_at_chosen": {**live, "settings_with_the_same_total": tied},
                "rule": "PROTOCOL_IOWA_OPS.md D3 rule applied to the D9 driver forecast: lowest total cost in year 2 on the D3 tau grid "
                        "(base costs, lead time 1)", "existing_settings_untouched": str(O.LIVE_CHOSEN.name)}
    return [O._write(out, "rows.csv", pd.DataFrame(rows)), O._write(out, "comparisons.csv", pd.concat(comps, ignore_index=True)),
            O._write(out, "accuracy.csv", pd.concat(accs, ignore_index=True)), O._write(out, "tuning_curve_driver.csv", ct),
            O._write(out, "selection.json", {"driver": sel, "recorded_system": rec_sys, "baselines": bs}),
            O._write(out, "recorded_rows_check.json", checks), O._write(out, "year2_curve_driver_d3_grid.csv", cl),
            O._write(out, "live_chosen_driver.json", live_doc)]


# ------------------------------------------------------------------------------------------------ live test preparation
SEAL_CUT = pd.Timestamp("2026-10-26", tz="UTC")        # factor rows available by the end of 25 October 2026


def seal2(workers: int = 6) -> Path:
    """The second sealed forecast (D9 live test): the driver forecast with data to the week of 2026-10-19 for the weeks
    2026-10-26 .. 2026-12-28, items and category totals as the first seal; factor rows cut at available_at <=
    2026-10-26 00:00 UTC. The first seal is not read or changed."""
    import shutil
    t0, started = time.perf_counter(), pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    sel = _selected()
    if not sel["passed"]:
        raise SystemExit("no group passed: no second seal")
    H = len(pd.date_range(*O.LIVE, freq="7D"))
    resolved = {"name": "iowa_factors_seal2", "protocol": "PROTOCOL_IOWA_OPS.md addition D9, live test", "data_end": str(O.DATA_END.date()),
                "weeks": list(O.LIVE), "horizon": H, "driver": sel["driver"], "selected_sha256": _sha(SELECTED),
                "factor_cut": str(SEAL_CUT), "system": {k: v for k, v in O.scale_params(H, H, 1).items() if k != "workers"}}
    out = O.run_dir("iowa_factors_seal2", resolved)
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} already sealed")
    out.mkdir(parents=True, exist_ok=True)
    items, weeks, Y, _ = O.demand_matrix()
    e = O.eligible(Y, len(weeks))
    ids = [items[i] for i in np.flatnonzero(e)]
    Ye, cat = Y[e], O.categories(items)[e]
    cats = sorted(set(cat))
    Yc = np.stack([Ye[cat == k].sum(axis=0) for k in cats])
    tabs, inputs, info = factor_tables(SEAL_CUT)
    work = out / "work"
    exog = write_variant(tabs, driver_parts(sel), work / "exog.parquet")
    shutil.copy(work / "exog.parquet", out / "factor_table.parquet")
    exog = {**exog, "path": str(out / "factor_table.parquet")}
    params = {**O.scale_params(H, H, workers), "scale_lgbm_exog": exog}
    O.write_panel(work / "items" / "sales_weekly.csv", ids, weeks, Ye, len(weeks) - 1)
    O.write_panel(work / "categories" / "sales_weekly.csv", ["cat_" + k for k in cats], weeks, Yc, len(weeks) - 1)
    runs = {"items": O.run_scale(work / "items", out / "scale_items", params),
            "categories": O.run_scale(work / "categories", out / "scale_categories", params)}
    f = pd.concat([O._issued(out / "scale_items", "item"), O._issued(out / "scale_categories", "category")], ignore_index=True)
    f["method"] = DRV
    f = f.sort_values(["level", "series", "horizon"], kind="mergesort").reset_index(drop=True)
    fw = [str(d.date()) for d in pd.date_range(*O.LIVE, freq="7D")]
    if sorted(set(f.week)) != fw:
        raise SystemExit("second seal: weeks differ from the live weeks")
    f.to_parquet(out / "sealed_forecast_driver.parquet", index=False, compression="zstd")
    tab = pd.read_parquet(out / "factor_table.parquet")
    summary = {"items": len(ids), "categories": len(cats), "weeks": fw, "driver": sel["driver"], "factor_cut": str(SEAL_CUT),
               "factor_table_columns": int(tab.shape[1] - 1), "factor_info": info,
               "rows": {lv: int((f.level == lv).sum()) for lv in ("item", "category")}, "points_missing": int(f.forecast.isna().sum()),
               "sealed_forecast_driver_sha256": _sha(out / "sealed_forecast_driver.parquet"),
               "scale_runs": {k: {kk: v[kk] for kk in ("seconds", "rule", "calibration", "selected")} for k, v in runs.items()},
               "first_seal_untouched": "iowa_ops_seal-b89b64284d5f (sha256 2a955950c7deac87b88a7407891c815a783c509e83561c4b018d11714199336f)"}
    (out / "seal_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    shutil.rmtree(work)
    keep = ["sealed_forecast_driver.parquet", "seal_summary.json", "factor_table.parquet"]
    for sub in ("scale_items", "scale_categories"):
        for nm in ("issued_forecast.csv", "selection_frozen.json", "scale_issue_calibration.json", "evaluation_report.json", "scale_timing.json"):
            if (out / sub / nm).exists():
                keep.append(f"{sub}/{nm}")
        for nm in ("evaluation_forecasts.csv", "prequential_ranges.csv", "demand_classes.csv", "uncertainty_report.json"):
            (out / sub / nm).unlink(missing_ok=True)
    O.write_manifest(out, "iowa_factors_seal2", resolved, [O.WEEKLY, O.WAREHOUSE, O.ITEMS, SELECTED] + [Path(p) for p in sorted(inputs)],
                     keep, started, t0)
    return out

# ------------------------------------------------------------------------------------------------ D10 factor folder
def export_factor_folder(folder: Path) -> dict:
    """D10: the D9 tables W2, W3 and W4 as files of a product factor folder (scale/factors.read_folder): one sub-folder
    per group with table.csv (indicator_id, period, value, available_at) and meta.json. Read from the checksummed cached
    files only (no network). W1 is not a file: the product computes it."""
    from . import iowa_sources as IS
    folder = Path(folder)
    daily, inp = load_noaa_daily()
    w = weather_weekly(daily)[["indicator_id", "period", "value", "available_at"]]
    w3, w4, inp2 = load_monthly()
    src = {"W2": (w, {"name": "Weather, Des Moines (NOAA GHCN-Daily station USW00014933)", "frequency": "weekly", "deviation": True,
                      "source": f"NOAA NCEI GHCN-Daily, station {STATION['id']} {STATION['name']}; daily TMAX, TMIN, PRCP, SNOW as weekly "
                                f"means and sums; a week is available on the Monday after it", "licence": NOAA_LICENCE}),
           "W3": (w3, {"name": "Economy and prices (14 monthly series of the monthly study, groups F2 to F5)", "frequency": "monthly",
                       "source": "cached vintages of the monthly Iowa study (iowa_sources.FACTORS groups F2-F5; checksums in its manifest)",
                       "licence": "public series read through FRED/ALFRED (Federal Reserve Bank of St. Louis) and BLS; each series keeps its publisher's terms"}),
           "W4": (w4, {"name": "News counts (GDELT phrase counts of the monthly study, group F7)", "frequency": "monthly",
                       "source": "cached GDELT phrase counts of the monthly Iowa study (iowa_sources.FACTORS group F7)",
                       "licence": "GDELT Project data: free to use with a citation of the GDELT Project"})}
    out = {}
    for gid, (t, meta) in src.items():
        d = folder / gid
        d.mkdir(parents=True, exist_ok=True)
        t = t.sort_values(["indicator_id", "period", "available_at"], kind="mergesort").reset_index(drop=True)
        t.assign(period=pd.to_datetime(t.period).dt.strftime("%Y-%m-%d"),
                 available_at=pd.to_datetime(t.available_at, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")).to_csv(d / "table.csv", index=False, float_format="%.17g")
        (d / "meta.json").write_text(json.dumps({"id": gid, **meta, "projects": "all"}, indent=1) + "\n")
        out[gid] = {"rows": int(len(t)), "series": int(t.indicator_id.nunique()), "table_sha256": _sha(d / "table.csv")}
    out["inputs"] = {**inp, **inp2}
    return out


# ------------------------------------------------------------------------------------------------ results tables
def _u(x):
    return f"{x:,.0f}"


def tables(select_dir: Path, run_dir: Path | None = None) -> str:
    """The tables of RESULTS_IOWA_FACTORS.md, read only from the run folders (each must verify)."""
    from .harness import verify
    for d in [select_dir] + ([run_dir] if run_dir else []):
        if verify(Path(d)):
            raise SystemExit(f"{d} does not verify")
    sd = Path(select_dir)
    pooled, tests = pd.read_csv(sd / "pooled.csv"), pd.read_csv(sd / "tests.csv")
    sel = json.loads((sd / "selected.json").read_text())
    L = [f"Pooled scaled absolute error per variant (tuning year, {len(sel['origins'])} origins, horizons 1 and 2, "
         f"{int(pooled.points.iloc[0]):,} item-origin-horizon points common to every variant; file `pooled.csv`):", "",
         "| variant | pooled error | horizon 1 | horizon 2 | points of the variant |", "|---|---:|---:|---:|---:|"]
    for r in pooled.itertuples():
        L.append(f"| {r.variant} | {r.pooled_error:.5f} | {r.error_h1:.5f} | {r.error_h2:.5f} | {r.points_of_variant:,} |")
    L += ["", "Condition (a), paired difference variant minus baseline per horizon (DM-HLN, lags 0 at origin spacing 4; "
          "bootstrap over origins, block 1; Holm over the two horizons; file `tests.csv`):", "",
          "| group | variant | baseline | horizon | mean difference | 95 % interval | DM-HLN p | Holm p | (a) at this horizon |",
          "|---|---|---|---:|---:|---|---:|---:|---|"]
    for r in tests.itertuples():
        ok = sel["groups"][r.group]["a_by_horizon"][str(int(r.horizon))]
        L.append(f"| {r.group} | {r.a} | {r.b} | {int(r.horizon)} | {r.mean_diff:+.5f} | {r.ci_lo:+.5f} to {r.ci_hi:+.5f} | {r.dm_p:.3g} | {r.dm_p_holm:.3g} | {'yes' if ok else 'no'} |")
    L += ["", "Pass or fail per group (file `selected.json`):", "",
          "| group | pooled error | baseline pooled error | (a) | lowest control pooled error (which) | (b) | passed |", "|---|---:|---:|---|---|---|---|"]
    for g, x in sel["groups"].items():
        c = min(x["controls"], key=x["controls"].get)
        L.append(f"| {g} | {x['pooled_error']:.5f} | {x['baseline_pooled_error']:.5f} | {'yes' if x['condition_a'] else 'no'} | "
                 f"{x['controls'][c]:.5f} ({c}) | {'yes' if x['condition_b'] else 'no'} | {'yes' if x['passed'] else 'no'} |")
    L += ["", f"Result: {sel['result']}.", ""]
    if run_dir:
        rd = Path(run_dir)
        rows, comp, acc = pd.read_csv(rd / "rows.csv"), pd.read_csv(rd / "comparisons.csv"), pd.read_csv(rd / "accuracy.csv")
        ch = json.loads((rd / "selection.json").read_text())
        L += [f"Settings chosen on the tuning year, {PH} (file `selection.json`):", "", "| rule | driver τ | recorded system τ | spreadsheet z | fixed k |", "|---|---:|---:|---:|---:|"]
        for x in ("fill", "lowest_cost"):
            L.append(f"| {x} | {ch['driver'][x]} | {ch['recorded_system'][x]} | {ch['baselines'][x]['spreadsheet']} | {ch['baselines'][x]['fixed']} |")
        L += ["", f"Forecast accuracy, {PH} (file `accuracy.csv`; recorded rows copied from the recorded year runs):", "",
              "| period | method | weeks ahead | points | WAPE | MASE | bias | 80 % coverage (n) |", "|---|---|---:|---:|---:|---:|---:|---|"]
        for r in acc.itertuples():
            L.append(f"| {r.period} | {r.method} | {r.horizon} | {r.points:,} | {r.wape:.4f} | {r.mase:.4f} | {r.bias_rel:+.4f} | {r.coverage_80:.4f} ({r.coverage_points:,}) |")
        for x in ("fill", "lowest_cost"):
            L += ["", f"Stock and cost at the {x} settings, {PH} (file `rows.csv`):", "",
                  "| period | method | setting | avg stock USD | lost bottles | lost margin USD | total cost USD | fill rate |", "|---|---|---:|---:|---:|---:|---:|---:|"]
            for r in rows[rows.selection == x].itertuples():
                L.append(f"| {r.period} | {r.version if r.method != 'system' else 'system (recorded)'} | {r.setting} | {_u(r.avg_stock_usd)} | {_u(r.bottles_lost)} | {_u(r.lost_margin)} | {_u(r.total)} | {r.fill_rate:.4f} |")
            L += ["", f"Paired difference, driver minus the other method, section 5 test (DM-HLN lags 1, block bootstrap block 2, Holm over the three per period); {PH} (file `comparisons.csv`):", "",
                  "| period | comparison | total A USD | total B USD | A - B USD | % of B | 95 % interval of A - B, USD | DM-HLN p | Holm p |", "|---|---|---:|---:|---:|---:|---|---:|---:|"]
            for r in comp[comp.selection == x].itertuples():
                L.append(f"| {r.period} | {r.a} vs {r.b} | {_u(r.total_a)} | {_u(r.total_b)} | {_u(r.total_diff)} | {r.diff_pct_of_b:.2f} | {_u(r.ci_total_lo)} to {_u(r.ci_total_hi)} | {r.dm_p:.3g} | {r.dm_p_holm:.3g} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m forecast_worker.experiments.iowa_factors")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables")
    tm = sub.add_parser("time")
    tm.add_argument("--variant", default="H+W1+W3")
    tm.add_argument("--workers", type=int, default=6)
    se = sub.add_parser("select")
    se.add_argument("--workers", type=int, default=4)
    se.add_argument("--shard", default=None)
    rn = sub.add_parser("run")
    rn.add_argument("--workers", type=int, default=4)
    rn.add_argument("--shard", default=None)
    s2 = sub.add_parser("seal2")
    s2.add_argument("--workers", type=int, default=6)
    ex = sub.add_parser("export-factors")
    ex.add_argument("folder", type=Path)
    tb = sub.add_parser("results")
    tb.add_argument("select_dir", type=Path)
    tb.add_argument("--run", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "results":
        print(tables(a.select_dir, a.run), end="")
        return 0
    if a.cmd == "export-factors":
        print(json.dumps(export_factor_folder(a.folder), indent=1, default=str))
        return 0
    if a.cmd == "run":
        print(run(a.workers, a.shard))
    if a.cmd == "seal2":
        print(seal2(a.workers))
    if a.cmd == "tables":
        tabs, inputs, info = factor_tables()
        print(json.dumps({"tables": {k: list(v.shape) for k, v in tabs.items()}, "info": info, "inputs": len(inputs)}, indent=1, default=str))
    if a.cmd == "time":
        print(json.dumps(time_one(a.variant, a.workers), indent=1, default=str))
    if a.cmd == "select":
        print(select(a.workers, a.shard))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
