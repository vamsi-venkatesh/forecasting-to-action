"""The outside-factors step of the scale path's weekly evaluation (PROTOCOL_IOWA_OPS.md addition D10).

Runs inside the evaluation job before the evaluation itself, only when the engine asks (params["factors"]["on"]) and only
for weekly data. It makes no network call: the calendar is computed and every other group is a file in the
installation's factor folder.

Groups
  W1  the calendar, computed: US federal holidays (observed day), New Year's Eve, Super Bowl Sunday, St Patrick's Day,
      Easter, Halloween, Thanksgiving and Christmas, each in the target week, the week after and two weeks after (stores
      order before an event); the warehouse's working days (Monday to Friday without observed federal holidays) and the
      week of the month. The country is a setting with the value "US" only (D10 point 1).
  <id> every table of the factor folder present for the project: <dir>/<id>/meta.json (name, frequency weekly or
      monthly, source, licence, projects "all" or a list of project ids, deviation for weekly tables) and
      <dir>/<id>/table.csv (indicator_id, period, value, available_at in UTC). Weekly: per indicator the value of the
      latest week available at the cut (and, with deviation, its difference to the mean of the same calendar week in
      earlier years). Monthly: per indicator the latest published month's value, its change over 1, 3 and 12 months and
      its age. A table without a usable row is "no data" and is not tested.

Timing (D9, unchanged). Row d of every table (target week d, a Monday) is built from rows with available_at <= d 00:00
UTC only, the end of the Sunday before d. The global model's training row (series, d) reads row d; a forecast from
origin o reads, for an as-of column, row o + 1 for every target week, and for a calendar column the row of the target
week (scale/globalml.Exog).

Test (D10 point 2), bounded. The evaluation's own held-out origins (at most MAX_ORIGINS, evenly spread over the held-out
period), the issued horizons. The model is the product's weekly global LightGBM of the scale path with the
evaluation's settings (scale, objective rule, one thread), estimated once at the first test origin and rolled forward
to the later ones (as the scale path's backtest estimates once). Variants differ only in added columns:
  W1:     H+W1 against H; control: the calendar with every event moved by 26 weeks (working days kept). Run first.
  <id>:   <base>+<id> against <base>, the forecast in force (PROTOCOL_IOWA_OPS.md D12.1): <base> = H+W1 when the calendar
          passed, else H; controls: the table moved by 52 weeks and two placebo sets (random walks with the step size and
          availability dates of the real series, seeds 1 and 2). (D10 used H+W1 for every table, also when the calendar
          was not used; D12.1 corrected that.)
Loss: absolute error divided by the series' mean absolute week-to-week change up to the first test origin, on the
points every variant has (published, not imputed, not a stock-out week). A group passes when (a) at one horizon or more
the paired difference to its baseline has a Holm-adjusted DM-HLN p below 0.05 (Holm over the horizons) and a moving-
block bootstrap 95 % interval entirely below zero, and (b) its pooled error is below that of every control (D9 rule).
Time limit: a variant is started only when the time used plus the longest variant so far fits the limit; a group whose
variants were not all run is "not tested: time limit".

Price group P (PROTOCOL_IOWA_OPS.md addition D12 point 1; scale/price.py). When the mapped file has a revenue column
and a quantity column (the engine's confirmed value columns, else suggested by column name), the job writes the item-week
revenue and quantity before the mapping step (price.write_input) and the step builds the six price columns per item from
the file itself, nothing after the origin week. Tested like a table: <base>+P against <base> (D12.1); controls: each item gets the
columns of another item of its group (the file's category column, else all items), seeds 1 and 2. Without both columns:
"no data". When P is used, the added-column table has one row per item and week (globalml.Exog per-series form) and
carries the price spec, so a later issue rebuilds the price rows from its own data (pipeline.local_exog).

Monthly leading indicators (D12 point 2; scale/leading.py): report only, run after the weekly variants inside the same
time limit; it changes no forecast.

Use (point 3): the issued forecast uses the groups that passed and no other (scale_lgbm_exog of the evaluation). With
none passed the evaluation runs with its parameters unchanged, so every output equals the run without the step.
Record (point 4): outside_factors.json, an output of the evaluation.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "outside-factors-1"
PROTOCOL = "PROTOCOL_IOWA_OPS.md addition D10"
VERDICTS = ("used", "tested, not used", "no data", "not tested: time limit")
USED, NOT_USED, NO_DATA, TIME_LIMIT = VERDICTS
MAX_ORIGINS = 8
SHIFT_W1 = 26
SHIFT = 52
PLACEBO_SEEDS = (1, 2)
N_BOOT = 2000
SEED = 20261117
ALPHA = 0.05
DEFAULT_TIME_LIMIT_MINUTES = 30
COUNTRIES = ("US",)
TABLE_FILE, META_FILE = "table.csv", "meta.json"
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
CAL_NAME = "Calendar: US holidays and events, warehouse working days"
PRICE_SEEDS = (1, 2)
PRICE_NAME = "Own price (from the file: revenue / quantity)"
SENTENCES = {
    "power": "This test uses at most 8 forecast origins, so it has little power: a group marked \"tested, not used\" "
             "may still carry information that a test on so few origins cannot show.",
    "causal": "The test compares forecast errors only. It makes no causal statement about what drives demand."}
OUTPUTS = ("outside_factors.json", "outside_factors_table.parquet")


# ------------------------------------------------------------------------------------------------ W1 calendar
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    first = pd.Timestamp(year=year, month=month, day=1)
    return first + pd.Timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    last = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last - pd.Timedelta(days=(last.weekday() - weekday) % 7)


def federal_holidays(year: int) -> dict[str, pd.Timestamp]:
    """US federal holidays (5 U.S.C. 6103) on their legal date. Juneteenth exists from 2021. (The same dates as
    experiments.iowa_sources.federal_holidays, tested.)"""
    h = {"new_year": pd.Timestamp(year=year, month=1, day=1), "mlk_day": _nth_weekday(year, 1, 0, 3),
         "presidents_day": _nth_weekday(year, 2, 0, 3), "memorial_day": _last_weekday(year, 5, 0),
         "independence_day": pd.Timestamp(year=year, month=7, day=4), "labor_day": _nth_weekday(year, 9, 0, 1),
         "columbus_day": _nth_weekday(year, 10, 0, 2), "veterans_day": pd.Timestamp(year=year, month=11, day=11),
         "thanksgiving": _nth_weekday(year, 11, 3, 4), "christmas": pd.Timestamp(year=year, month=12, day=25)}
    if year >= 2021:
        h["juneteenth"] = pd.Timestamp(year=year, month=6, day=19)
    return h


EVENTS = ("new_years_eve", "super_bowl", "st_patricks", "easter", "halloween", "thanksgiving", "christmas", "federal_other")


def easter(year: int) -> pd.Timestamp:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm, Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


def super_bowl(year: int) -> pd.Timestamp:
    """Super Bowl Sunday: the first Sunday of February through the game of 2021, the second Sunday from 2022."""
    return _nth_weekday(year, 2, 6, 1 if year <= 2021 else 2)


def event_dates(year: int) -> dict[str, list[pd.Timestamp]]:
    fed = federal_holidays(year)
    return {"new_years_eve": [pd.Timestamp(year=year, month=12, day=31)], "super_bowl": [super_bowl(year)],
            "st_patricks": [pd.Timestamp(year=year, month=3, day=17)], "easter": [easter(year)],
            "halloween": [pd.Timestamp(year=year, month=10, day=31)], "thanksgiving": [fed["thanksgiving"]],
            "christmas": [fed["christmas"]], "federal_other": [v for k, v in fed.items() if k not in ("thanksgiving", "christmas")]}


def observed(d: pd.Timestamp) -> pd.Timestamp:
    """5 U.S.C. 6103(b): a holiday on a Saturday is observed on the Friday before, on a Sunday on the Monday after."""
    return d - pd.Timedelta(days=1) if d.weekday() == 5 else (d + pd.Timedelta(days=1) if d.weekday() == 6 else d)


def calendar_weekly(weeks: pd.DatetimeIndex, shift_events: int = 0) -> pd.DataFrame:
    """W1 per target week d (Monday): for each event the count of its dates in week d (|h0), in week d + 1 (|h1) and in
    week d + 2 (|h2); the warehouse's working days (Monday to Friday without observed federal holidays); the week of
    the month of the Monday (1..5). shift_events moves every event column by that many weeks (the control); working
    days and week of the month are kept."""
    weeks = pd.DatetimeIndex(weeks)
    years = range(weeks[0].year - 1, weeks[-1].year + 2)
    cnt = {ev: pd.Series(0.0, index=weeks) for ev in EVENTS}
    wk = lambda d: d - pd.Timedelta(days=d.weekday())
    for y in years:
        for ev, ds in event_dates(y).items():
            for d in ds:
                w = wk(d)
                if w in cnt[ev].index:
                    cnt[ev][w] += 1.0
    off = {pd.Timestamp(observed(d)) for y in years for d in federal_holidays(y).values()}
    out = {}
    for ev in EVENTS:
        s = cnt[ev].shift(shift_events, fill_value=0.0) if shift_events else cnt[ev]
        for k in (0, 1, 2):
            out[f"w1:{ev}|h{k}"] = s.shift(-k, fill_value=0.0).to_numpy()
    out["w1:workdays"] = np.array([sum(1 for i in range(5) if (w + pd.Timedelta(days=i)) not in off) for w in weeks], float)
    out["w1:week_of_month"] = np.array([(w.day - 1) // 7 + 1 for w in weeks], float)
    return pd.DataFrame(out, index=weeks)


# ------------------------------------------------------------------------------------------------ table features
def cut_of(target_week) -> pd.Timestamp:
    """The latest available_at a row may carry to enter table row `target_week` (origin = target_week - 1 week)."""
    t = pd.Timestamp(target_week)
    return t.tz_localize("UTC") if t.tzinfo is None else t


def with_deviation(w: pd.DataFrame) -> pd.DataFrame:
    """Adds `<id>|dev` rows: the value minus the mean of the same ISO calendar week in all earlier years of the table
    (NaN when there is none). Same availability as the value."""
    parts = [w]
    for ind, g in w.groupby("indicator_id"):
        g = g.sort_values("period").copy()
        iso = g.period.dt.isocalendar()
        g["wk"], g["yr"] = iso.week.to_numpy(), iso.year.to_numpy()
        dev = np.full(len(g), np.nan)
        for _, h in g.groupby("wk"):
            h = h.sort_values("yr")
            v = h.value.to_numpy(float)
            okc = np.concatenate([[0], np.cumsum(np.isfinite(v))[:-1]])
            prior = np.where(okc > 0, np.concatenate([[0.0], np.cumsum(np.nan_to_num(v))[:-1]]) / np.maximum(okc, 1), np.nan)
            dev[g.index.get_indexer(h.index)] = v - prior
        parts.append(g.assign(indicator_id=ind + "|dev", value=dev)[w.columns])
    return pd.concat(parts, ignore_index=True)


def weekly_placebo(w: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Placebo of a weekly table: per series a Gaussian random walk from its first value with the step s.d. of its real
    weekly differences, on the real periods and availability dates (seed * 100 + series index)."""
    parts = []
    for i, ind in enumerate(sorted(w.indicator_id.unique())):
        g = w[w.indicator_id == ind].sort_values("period")
        x = g.value.to_numpy(float)
        rng = np.random.default_rng(seed * 100 + i)
        steps = rng.normal(0.0, float(np.nanstd(np.diff(x), ddof=1)), len(x) - 1)
        x0 = x[np.isfinite(x)][0]
        parts.append(g.assign(value=x0 + np.concatenate([[0.0], np.cumsum(steps)])))
    return pd.concat(parts, ignore_index=True)


def weekly_features(w: pd.DataFrame, weeks: pd.DatetimeIndex, prefix: str) -> pd.DataFrame:
    """Row d: per weekly indicator the value of the latest week with available_at <= cut_of(d)."""
    out = {}
    cuts = pd.DatetimeIndex([cut_of(d) for d in weeks])
    for ind, g in w.groupby("indicator_id"):
        g = g.sort_values("available_at")
        av = g.available_at.to_numpy()
        pos = np.searchsorted(av, cuts.to_numpy(), side="right") - 1
        v = g.value.to_numpy(float)
        out[prefix + ind] = np.where(pos >= 0, v[np.maximum(pos, 0)], np.nan)
    return pd.DataFrame(out, index=weeks)


def monthly_features(vint: pd.DataFrame, weeks: pd.DatetimeIndex, prefix: str = "") -> tuple[pd.DataFrame, pd.Series]:
    """Row d, per monthly indicator, from the rows with available_at <= cut_of(d) only (latest vintage per month):
    the latest published month p*, its value, its change over 1, 3 and 12 months (log change; arithmetic for a series
    with any value <= 0) and its age in weeks (cut minus the end of month p*, in days / 7). Also returns, per row, the
    latest available_at that was read (the timing test)."""
    out, seen = {}, pd.Series(pd.NaT, index=weeks, dtype="datetime64[ns, UTC]")
    cuts = [cut_of(d) for d in weeks]
    for ind, g in vint.groupby("indicator_id"):
        g = g.sort_values(["available_at", "period"], kind="mergesort")
        av = pd.to_datetime(g.available_at, utc=True).dt.tz_localize(None).to_numpy("datetime64[ns]")
        per, val = pd.to_datetime(g.period).to_numpy("datetime64[ns]"), g.value.to_numpy(float)
        lin = bool((val <= 0).any())
        cur: dict = {}
        k = 0
        cols = {c: np.full(len(weeks), np.nan) for c in ("level", "d1", "d3", "d12", "age")}
        last_read = []
        for j, c in enumerate(cuts):
            c64 = c.tz_localize(None).to_datetime64()
            while k < len(av) and av[k] <= c64:
                cur[per[k]] = val[k]
                k += 1
            last_read.append(av[k - 1] if k else np.datetime64("NaT"))
            if not cur:
                continue
            p = max(cur)
            x = cur[p]
            pt = pd.Timestamp(p)

            def ch(m):
                q = np.datetime64(pt - pd.DateOffset(months=m), "ns")
                if q not in cur:
                    return math.nan
                if lin:
                    return x - cur[q]
                return math.log(x) - math.log(cur[q]) if x > 0 and cur[q] > 0 else math.nan
            cols["level"][j], cols["d1"][j], cols["d3"][j], cols["d12"][j] = x, ch(1), ch(3), ch(12)
            cols["age"][j] = ((c.tz_localize(None) - (pt + pd.offsets.MonthEnd(0))).days) / 7.0
        for cc, v in cols.items():
            out[f"{prefix}{ind}|{cc}"] = v
        lr = pd.to_datetime(pd.Series(np.array(last_read, dtype="datetime64[ns]"), index=weeks)).dt.tz_localize("UTC")
        seen = pd.concat([seen, lr], axis=1).max(axis=1)
    return pd.DataFrame(out, index=weeks), seen


def _first_release(v: pd.DataFrame) -> pd.DataFrame:
    return v.sort_values(["indicator_id", "period", "available_at"]).drop_duplicates(["indicator_id", "period"], keep="first")


def _latest(v: pd.DataFrame) -> pd.DataFrame:
    return v.sort_values(["indicator_id", "period", "available_at"]).drop_duplicates(["indicator_id", "period"], keep="last")


def _walk(v: pd.DataFrame, seed: int, logs: bool) -> pd.DataFrame:
    """One series: a Gaussian random walk (in logs or levels) from the first final value with the step s.d. of the real
    final monthly changes, each month published on its real first-release date, no revisions."""
    rng = np.random.default_rng(seed)
    fr, fin = _first_release(v), _latest(v)
    parts = []
    for ind in sorted(v["indicator_id"].unique()):
        f = fin[fin.indicator_id == ind].sort_values("period")
        x = f["value"].to_numpy(float)
        if logs:
            lv = np.log(x)
            steps = rng.normal(0.0, float(np.std(np.diff(lv), ddof=1)), len(lv) - 1)
            val = np.exp(lv[0] + np.concatenate([[0.0], np.cumsum(steps)]))
        else:
            steps = rng.normal(0.0, float(np.std(np.diff(x), ddof=1)), len(x) - 1)
            val = x[0] + np.concatenate([[0.0], np.cumsum(steps)])
        a = fr[fr.indicator_id == ind].set_index("period")["available_at"].reindex(f["period"])
        parts.append(pd.DataFrame({"indicator_id": ind, "period": f["period"].to_numpy(), "value": val, "available_at": a.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def monthly_placebo(vint: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Placebo of a monthly table (the monthly study's rule, experiments.rq1_iowa.placebo, tested equal): per series a
    random walk in logs, or in levels for a series with a value <= 0 or a weather series (id "noaa.*"), seed
    seed * 100 + series index."""
    parts = []
    for i, ind in enumerate(sorted(vint["indicator_id"].unique())):
        v = vint[vint.indicator_id == ind][["indicator_id", "period", "value", "available_at"]]
        lin = bool((v["value"] <= 0).any()) or ind.startswith("noaa.")
        parts.append(_walk(v, seed * 100 + i, logs=not lin))
    return pd.concat(parts, ignore_index=True)


def shifted(t: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Row d carries the real row d - weeks (year-old information for 52; never a later value)."""
    return t.shift(weeks)


# ------------------------------------------------------------------------------------------------ paired test
def overlap_lags(h: int, spacing: int = 1) -> int:
    return max(int(math.ceil(h / max(spacing, 1))) - 1, 0)


def dm_hln(d, lags: int) -> dict:
    """Diebold-Mariano with the Harvey-Leybourne-Newbold factor on a time-ordered loss-difference series (a copy of
    experiments.significance.dm_hln, tested equal)."""
    from scipy import stats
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


def block_bootstrap_ci(D, block: int, n_boot: int = N_BOOT, seed: int = 0, level: float = 0.95) -> dict:
    """Moving-block bootstrap over origins of the mean paired difference (a copy of
    experiments.significance.block_bootstrap_ci, tested equal)."""
    D = np.asarray(D, dtype=float)
    if D.ndim == 1:
        D = D[:, None]
    T = D.shape[0]
    est = float(np.nanmean(D))
    if T < 2:
        return {"mean": est, "lo": math.nan, "hi": math.nan, "T": T, "block": block}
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
    return {"mean": est, "lo": float(lo), "hi": float(hi), "T": T, "block": b}


def holm(p) -> np.ndarray:
    """Holm (1979) adjusted p-values (NaN stays NaN)."""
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
    return adj


def paired(loss: pd.DataFrame, a: str, b: str, h: int, lags: int, n_boot: int, seed: int) -> dict:
    """loss: columns origin, series, horizon and one column per variant. Variant a minus b at horizon h: DM-HLN on the
    per-origin mean difference and the block-bootstrap interval (experiments.significance.compare's arithmetic)."""
    g = loss[loss.horizon == h]
    d = (g[a] - g[b]).to_numpy(float)
    D = pd.DataFrame({"o": g.origin.to_numpy(), "s": g.series.to_numpy(), "d": d}).pivot(index="o", columns="s", values="d").sort_index()
    pooled = dm_hln(D.mean(axis=1, skipna=True).to_numpy(), lags)
    ci = block_bootstrap_ci(D.to_numpy(), lags + 1, n_boot, seed)
    return {"horizon": int(h), "points": int(np.isfinite(d).sum()), "origins": int(D.shape[0]), "mean_diff": ci["mean"],
            "ci_lo": ci["lo"], "ci_hi": ci["hi"], "dm_p": pooled["p"], "dm_variance": pooled["variance"], "lags": lags}


# ------------------------------------------------------------------------------------------------ factor folder
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_folder(folder: str | Path | None, project_id: str | None) -> tuple[list[dict], list[str]]:
    """The tables of the factor folder present for the project, sorted by id: [{id, meta, table (long frame), sha256,
    rows, series}], and the problems found (a table with a problem is listed as "no data" with its reason)."""
    if not folder:
        return [], []
    root = Path(folder)
    if not root.is_dir():
        return [], ["the factor folder set for this installation does not exist"]
    found, problems = [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (d / META_FILE).exists():
            continue
        try:
            meta = json.loads((d / META_FILE).read_text())
        except ValueError:
            problems.append(f"{d.name}: meta.json is not JSON")
            continue
        gid = str(meta.get("id") or d.name)
        scope = meta.get("projects", "all")
        if scope != "all" and project_id not in (scope or []):
            continue
        entry = {"id": gid, "meta": {k: meta.get(k) for k in ("name", "frequency", "source", "licence", "deviation")},
                 "table": None, "sha256": None, "rows": 0, "series": [], "problem": None}
        found.append(entry)
        if not ID_RE.match(gid) or gid.upper() == "W1":
            entry["problem"] = "the id must be 1 to 32 letters, digits, - or _, and not W1 (the calendar)"
            continue
        if meta.get("frequency") not in ("weekly", "monthly"):
            entry["problem"] = "frequency must be weekly or monthly"
            continue
        if not meta.get("source") or not meta.get("licence"):
            entry["problem"] = "meta.json needs a source and a licence"
            continue
        tf = d / TABLE_FILE
        if not tf.exists():
            entry["problem"] = "table.csv is missing"
            continue
        t = pd.read_csv(tf, dtype={"indicator_id": str}, float_precision="round_trip")
        if not {"indicator_id", "period", "value", "available_at"} <= set(t.columns):
            entry["problem"] = "table.csv needs the columns indicator_id, period, value, available_at"
            continue
        t = t[["indicator_id", "period", "value", "available_at"]].copy()
        t["period"] = pd.to_datetime(t.period, errors="coerce")
        t["available_at"] = pd.to_datetime(t.available_at, utc=True, errors="coerce")
        t["value"] = pd.to_numeric(t.value, errors="coerce")
        t = t.dropna(subset=["period", "available_at", "value"]).reset_index(drop=True)
        entry.update(sha256=_sha(tf), rows=int(len(t)), series=sorted(t.indicator_id.unique().tolist()))
        if t.empty:
            entry["problem"] = "no row with a period, a value and an available_at"
            continue
        entry["table"] = t
    return found, problems


def group_tables(entry: dict, weeks: pd.DatetimeIndex, cut: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """The real table and its three controls (shift 52, placebo 1 and 2) of one folder table, as per-week columns. Rows
    available after `cut` (the data's own `now`) are dropped first."""
    t = entry["table"]
    t = t[t.available_at <= cut]
    if t.empty:
        return {}
    pre = entry["id"].lower() + ":"
    if entry["meta"]["frequency"] == "weekly":
        dev = bool(entry["meta"].get("deviation"))
        feat = lambda x: weekly_features(with_deviation(x) if dev else x, weeks, pre)
        real = feat(t)
        out = {"real": real, f"shift{SHIFT}": shifted(real, SHIFT)}
        for s in PLACEBO_SEEDS:
            out[f"placebo{s}"] = feat(weekly_placebo(t, s))
    else:
        real = monthly_features(t, weeks, pre)[0]
        out = {"real": real, f"shift{SHIFT}": shifted(real, SHIFT)}
        for s in PLACEBO_SEEDS:
            out[f"placebo{s}"] = monthly_features(monthly_placebo(t, s), weeks, pre)[0]
    return out


def write_table(parts: list[pd.DataFrame], known: list[str], path: Path) -> dict:
    """params["scale_lgbm_exog"] for the columns of `parts` (one row per week)."""
    t = pd.concat(parts, axis=1).astype(np.float32)
    t.index.name = "ds"
    path.parent.mkdir(parents=True, exist_ok=True)
    t.reset_index().to_parquet(path, index=False)
    return {"path": str(path), "sha256": _sha(path), "known": sorted(known)}


# ------------------------------------------------------------------------------------------------ the step
def settings(params: dict) -> dict | None:
    """The step's settings from params["factors"] (None: the step is off)."""
    f = params.get("factors")
    if not f or not f.get("on"):
        return None
    tl = float(f.get("time_limit_minutes", DEFAULT_TIME_LIMIT_MINUTES))
    if not 0 < tl <= 240:
        raise SystemExit("outside factors: time_limit_minutes must be above 0 and at most 240")
    country = f.get("country", "US")
    if country not in COUNTRIES:
        raise SystemExit(f"outside factors: country must be one of {', '.join(COUNTRIES)}")
    return {"on": True, "time_limit_minutes": tl, "country": country, "folder": f.get("folder"), "project_id": f.get("project_id")}


def test_origins(cal, last: pd.Timestamp, h: int, gap: int, holdout: int) -> list[pd.Timestamp]:
    """The evaluation's held-out origins (pipeline.evaluate's rule) whose targets are all in the data, at most
    MAX_ORIGINS of them, evenly spread (first and last kept)."""
    cut_end = last - cal.periods(holdout)
    ho = [cut_end - cal.periods(gap) + cal.periods(h * k) for k in range(holdout // h)]
    ho = [o for o in ho if o + cal.periods(gap + h) <= last]
    if len(ho) <= MAX_ORIGINS:
        return ho
    idx = np.unique(np.round(np.linspace(0, len(ho) - 1, MAX_ORIGINS)).astype(int))
    return [ho[i] for i in idx]


CAL_VARIANTS = (("H", "W1", []), ("H+W1", "W1", [("W1", "real")]), (f"H+W1~shift{SHIFT_W1}", "W1", [("W1", f"shift{SHIFT_W1}")]))


def _variants(groups: list[dict], price: bool = False, calendar_used: bool = True) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """(variant, group it belongs to, [(group id, table key)]) of the price group (D12) and the folder's tables, on the
    forecast in force (D12.1): H+W1 when the calendar passed, else H. The calendar's own variants are CAL_VARIANTS."""
    bn, bp = ("H+W1", [("W1", "real")]) if calendar_used else ("H", [])
    v = []
    if price:
        v.append((f"{bn}+P", "P", bp + [("P", "real")]))
        v += [(f"{bn}+P~perm{s}", "P", bp + [("P", f"perm{s}")]) for s in PRICE_SEEDS]
    for g in groups:
        gid = g["id"]
        v.append((f"{bn}+{gid}", gid, bp + [(gid, "real")]))
        v.append((f"{bn}+{gid}~shift{SHIFT}", gid, bp + [(gid, f"shift{SHIFT}")]))
        v += [(f"{bn}+{gid}~placebo{s}", gid, bp + [(gid, f"placebo{s}")]) for s in PLACEBO_SEEDS]
    return v


def tests_of(groups: list[dict], price: bool, calendar_used: bool) -> dict[str, tuple[str, str, list[str]]]:
    """group id -> (variant, baseline, controls). The calendar against H; every other group against the forecast in
    force, H+W1 when the calendar passed, else H (D12.1)."""
    bn = "H+W1" if calendar_used else "H"
    out = {"W1": ("H+W1", "H", [f"H+W1~shift{SHIFT_W1}"])}
    if price:
        out["P"] = (f"{bn}+P", bn, [f"{bn}+P~perm{s}" for s in PRICE_SEEDS])
    for g in groups:
        gid = g["id"]
        out[gid] = (f"{bn}+{gid}", bn, [f"{bn}+{gid}~shift{SHIFT}"] + [f"{bn}+{gid}~placebo{s}" for s in PLACEBO_SEEDS])
    return out


def group_test(loss: pd.DataFrame, a: str, b: str, ctrl: list[str], horizons: list[int], spacing: int) -> dict:
    """The D9 rule for one group on the loss frame (origin, series, horizon, one column per variant): (a) at one horizon
    or more the Holm-adjusted DM-HLN p of (a - b) below 0.05 and the bootstrap interval below zero; (b) the pooled error
    of a below every control."""
    need = [a, b] + ctrl
    pe = {v: float(loss[v].mean()) for v in need}
    rows = [paired(loss, a, b, k, overlap_lags(k, spacing), N_BOOT, SEED + i) for i, k in enumerate(horizons)]
    hp = holm([r["dm_p"] for r in rows])
    for r, p in zip(rows, hp):
        r["holm_p"] = None if not math.isfinite(p) else float(p)
        r["condition_a"] = bool(math.isfinite(p) and p < ALPHA and math.isfinite(r["ci_hi"]) and r["ci_hi"] < 0)
    ca = any(r["condition_a"] for r in rows)
    cb = {c: bool(pe[a] < pe[c]) for c in ctrl}
    passed = ca and all(cb.values())
    return {"tested": True, "verdict": USED if passed else NOT_USED, "error_with": pe[a], "error_without": pe[b],
            "controls": {c: pe[c] for c in ctrl}, "condition_b_by_control": cb, "by_horizon": _clean(rows),
            "condition_a": ca, "condition_b": all(cb.values()), "origins": int(loss.origin.nunique()), "points": int(len(loss))}


def _loss_frame(losses: dict, names: list[str]) -> pd.DataFrame:
    sub = {k: losses[k] for k in names if k in losses}
    W = pd.concat(sub, axis=1).dropna() if sub else pd.DataFrame()
    return W.reset_index().rename(columns={"unique_id": "series"}) if len(W) else pd.DataFrame()


def _exog(tabs: dict, parts: list[tuple[str, str]], path: Path, known_groups: set[str]) -> dict:
    """params["scale_lgbm_exog"] for the parts of one variant: a per-week table (as D10), or, when the price group is
    among the parts, a per-series table (the price rows, every per-week column repeated for every item)."""
    week_parts = [tabs[g][k] for g, k in parts if g != "P"]
    known = [c for g, k in parts if g in known_groups for c in tabs[g][k].columns]
    pk = [k for g, k in parts if g == "P"]
    if not pk:
        return write_table(week_parts, known, path)
    t = tabs["P"][pk[0]].copy()
    if week_parts:
        w = pd.concat(week_parts, axis=1)
        t = pd.concat([t.reset_index(drop=True), w.reindex(pd.DatetimeIndex(t.ds)).reset_index(drop=True)], axis=1)
    cols = [c for c in t.columns if c not in ("unique_id", "ds")]
    t[cols] = t[cols].astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(path, index=False)
    return {"path": str(path), "sha256": _sha(path), "known": sorted(known)}


def run(panel, cal, params: dict, out: Path, h: int, gap: int, holdout: int, data: Path | None = None) -> tuple[dict, dict | None]:
    """The test and the record. Returns (record, scale_lgbm_exog of the groups that passed, or None)."""
    from . import pipeline as P
    from . import price as PR
    from .globalml import THREADS, Exog, GlobalLGBM, objective
    st = settings(params)
    t0 = time.perf_counter()
    limit = st["time_limit_minutes"] * 60.0
    last = panel.last()
    origins = test_origins(cal, last, h, gap, holdout)
    weeks = pd.date_range(pd.Timestamp(panel.ds.min()), last + cal.periods(SHIFT + h + 1), freq=cal.freq)
    now = pd.Timestamp(panel.now, tz="UTC")
    folder, problems = read_folder(st["folder"], st["project_id"])
    tabs = {"W1": {"real": calendar_weekly(weeks), f"shift{SHIFT_W1}": calendar_weekly(weeks, SHIFT_W1)}}
    testable = []
    for e in folder:
        if e["table"] is not None:
            g = group_tables(e, weeks, now)
            if g:
                tabs[e["id"]] = g
                testable.append(e)
            else:
                e["problem"] = "no row available by the data's last publication time"
    # D12: the price group from the file itself (written by the job before the mapping step)
    pin = PR.read_input(data)
    price_info = json.loads((Path(data) / "price_input.json").read_text()) if data and (Path(data) / "price_input.json").exists() else None
    if pin is not None:
        wk = pd.date_range(pd.Timestamp(panel.ds.min()), last, freq=cal.freq)
        ids = list(panel.ids)
        tabs["P"] = {"real": PR.table(pin, ids, wk)}
        for s_ in PRICE_SEEDS:
            tabs["P"][f"perm{s_}"] = PR.table(pin, ids, wk, s_, f"p~perm{s_}:")
        testable_p = True
    else:
        testable_p = False
    t_tables = time.perf_counter() - t0
    known = list(tabs["W1"]["real"].columns)
    lgbm_scale = params.get("scale_lgbm_scale", "season")
    first_cut = pd.Timestamp(origins[0] + cal.periods(gap + 1), tz="UTC").value if origins else None
    obj = objective(panel, origins[0], first_cut) if origins else None
    fr = panel.frame()
    pub = fr[fr.available_at.notna() & (fr.available_at <= now) & ~fr.imputed.astype(bool)]
    monthly_frame = pub[["unique_id", "ds", "y", "available_at"]].copy()           # D12 point 2 (imputed weeks left out)
    actual = pub[~pub.stockout.astype(bool)][["unique_id", "ds", "y"]]
    del pub
    sc = P.scales(fr, origins[0], pd.Timestamp(first_cut, tz="UTC")).mase_scale if origins else pd.Series(dtype=float)
    del fr
    scratch = Path(tempfile.mkdtemp(prefix="factors-", dir=str(out)))
    losses, seconds, ran = {}, {}, []
    stopped = None
    spacing = int(min((cal.distance(a, b) for a, b in zip(origins, origins[1:])), default=1))
    horizons = list(range(1, h + 1))
    w1_test = None

    def run_all(vlist) -> bool:
        nonlocal stopped
        for name, grp, parts in vlist:
            longest = max(seconds.values(), default=0.0)
            used = time.perf_counter() - t0
            if used + longest > limit:
                stopped = {"at_variant": name, "seconds_used": round(used, 1), "longest_variant_seconds": round(longest, 1)}
                return False
            t1 = time.perf_counter()
            exog = None
            if parts:
                spec = _exog(tabs, parts, scratch / f"{len(ran)}.parquet", {"W1"})
                exog = Exog(pd.read_parquet(spec["path"]).set_index("ds"), spec["known"])
            m = GlobalLGBM(panel, cal, gap, h, THREADS, obj, lgbm_scale, exog)
            res, _, _ = m.roll(origins, {0}, {})
            del m, exog
            if len(res["row"]):
                f = pd.DataFrame({"unique_id": np.asarray(panel.ids, dtype=object)[res["row"].astype(int)],
                                  "origin": np.asarray(origins, dtype="datetime64[ns]")[res["origin"].astype(int)],
                                  "horizon": res["horizon"].astype(int), "ds": res["ds"], "yhat": res["yhat"].astype(float)})
                f = f.merge(actual, on=["unique_id", "ds"], how="inner")
                s = sc.reindex(f.unique_id).to_numpy(float)
                f["loss"] = np.abs(f.yhat - f.y) / s
                f = f[np.isfinite(f.loss)]
                losses[name] = f.set_index(["origin", "unique_id", "horizon"]).loss
            else:
                losses[name] = pd.Series(dtype=float)
            seconds[name] = time.perf_counter() - t1
            ran.append(name)
            (scratch / f"{len(ran) - 1}.parquet").unlink(missing_ok=True)
        return True

    try:
        # D12.1: the calendar first, against H; then every other group against the forecast in force
        if origins and run_all(CAL_VARIANTS):
            lf = _loss_frame(losses, [v for v, _, _ in CAL_VARIANTS])
            if len(lf):
                w1_test = group_test(lf, "H+W1", "H", [f"H+W1~shift{SHIFT_W1}"], horizons, spacing)
        calendar_used = bool(w1_test and w1_test["verdict"] == USED)
        if origins and w1_test is not None:
            run_all(_variants(testable, testable_p, calendar_used))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    # ---- the comparison on the points every variant run has (the calendar: on the points of its three variants)
    loss = _loss_frame(losses, ran)
    groups = []
    gid_ok = tests_of(testable, testable_p, calendar_used)
    entries = [{"id": "W1", "name": CAL_NAME, "kind": "calendar", "source": "computed by the product (no file)",
                "licence": "not applicable", "country": st["country"], "columns": len(known), "series": [], "sha256": None}]
    for e in folder:
        entries.append({"id": e["id"], "name": e["meta"].get("name") or e["id"], "kind": f"table ({e['meta'].get('frequency')})",
                        "source": e["meta"].get("source"), "licence": e["meta"].get("licence"), "sha256": e["sha256"],
                        "rows": e["rows"], "series": e["series"], "problem": e["problem"],
                        "columns": int(tabs[e["id"]]["real"].shape[1]) if e["id"] in tabs else 0})
    entries.insert(1, {"id": "P", "name": PRICE_NAME, "kind": "price (from the file)",
                    "source": (f"the file's own columns: revenue {price_info['revenue']!r} / the confirmed quantity; group "
                               f"{price_info.get('group') or 'all items'!r} ({price_info.get('source')})") if price_info else "the file's own columns",
                    "licence": "the customer's own data", "sha256": None, "rows": int(len(pin)) if pin is not None else 0, "series": [],
                    "problem": None if pin is not None else "the mapped file has no revenue column (value columns)",
                    "columns": len(PR.P_COLS) if pin is not None else 0})
    for ent in entries:
        gid = ent["id"]
        base = {**ent, "tested": False, "verdict": None, "variant": None, "baseline": None, "error_with": None, "error_without": None,
                "controls": {}, "by_horizon": [], "condition_a": None, "condition_b": None, "origins": 0, "points": 0}
        if gid not in gid_ok:
            groups.append({**base, "verdict": NO_DATA})
            continue
        a, b, ctrl = gid_ok[gid]
        base.update(variant=a, baseline=b)
        if gid == "W1":
            groups.append({**base, **w1_test} if w1_test else {**base, "verdict": TIME_LIMIT if origins else NO_DATA})
            continue
        if not all(v in ran for v in [a, b] + ctrl) or not len(loss):
            groups.append({**base, "verdict": TIME_LIMIT if origins else NO_DATA})
            continue
        groups.append({**base, **group_test(loss, a, b, ctrl, horizons, spacing)})
    # D12 point 2: the monthly leading-indicator test, report only, in the time that is left
    from . import leading_test as LT
    mtabs = [{**e, "table": e["table"][e["table"].available_at <= now]} for e in folder
             if e["table"] is not None and e["meta"].get("frequency") == "monthly"]
    mtabs = [e for e in mtabs if len(e["table"])]
    grp_map = None
    if pin is not None and price_info and price_info.get("group"):
        grp_map = pin.drop_duplicates("item").set_index("item")["group"].astype(str).to_dict()
    monthly = LT.run(monthly_frame, grp_map, mtabs, max(limit - (time.perf_counter() - t0), 0.0))
    del monthly_frame
    used = [g["id"] for g in groups if g["verdict"] == USED]
    exog_spec = None
    if used:
        exog_spec = _exog(tabs, [(g, "real") for g in used], out / OUTPUTS[1], {"W1"} if "W1" in used else set())   # base + used
        exog_spec["path"] = str(out / OUTPUTS[1])
        if "P" in used:                 # D12: an issue rebuilds the price rows from its own data (pipeline.local_exog)
            exog_spec["price"] = {"value_columns": {k: v for k, v in {"revenue": (price_info or {}).get("revenue"),
                                                                       "category": (price_info or {}).get("group")}.items() if v},
                                  "weeks": PR.PRICE_WEEKS, "columns": list(PR.P_COLS)}
    total = time.perf_counter() - t0
    record = {
        "schema": SCHEMA, "protocol": PROTOCOL,
        "status": "time limit reached" if stopped else ("no test origin" if not origins else "done"),
        "settings": {"time_limit_minutes": st["time_limit_minutes"], "country": st["country"], "max_origins": MAX_ORIGINS,
                     "placebo_seeds": list(PLACEBO_SEEDS), "price_permutation_seeds": list(PRICE_SEEDS),
                     "shift_weeks_calendar": SHIFT_W1, "shift_weeks_tables": SHIFT,
                     "n_boot": N_BOOT, "seed": SEED, "alpha": ALPHA, "lgbm_scale": lgbm_scale, "threads": THREADS,
                     "objective": (obj or {}).get("objective"),
                     "factor_folder": "set" if st["folder"] else "not set", "factor_folder_problems": problems},
        "model": "the scale path's weekly global LightGBM (scale/globalml.py), settings of this evaluation; estimated once at "
                 "the first test origin and rolled forward to the later ones; variants differ only in added columns",
        "rule": "a group is used when (a) at one horizon or more its paired difference to its baseline has a Holm-adjusted "
                "DM-HLN p below 0.05 (Holm over the horizons) and a block-bootstrap 95 % interval below zero, and (b) its "
                "pooled error is below that of every control; the calendar is tested first against H, every other group "
                "against the forecast in force: H+W1 when the calendar passed, else H (PROTOCOL_IOWA_OPS.md D12.1)",
        "base_in_force": "H+W1" if calendar_used else "H",
        "loss": "absolute error divided by the series' mean absolute week-to-week change up to the first test origin, on the "
                "points every variant has (published, not imputed, not a stock-out week)",
        "origins": [str(pd.Timestamp(o).date()) for o in origins], "origins_spacing_periods": spacing, "horizons": horizons,
        "points": int(len(loss)), "series": int(loss.series.nunique()) if len(loss) else 0,
        "groups": groups, "used": used, "monthly": monthly,
        "issued_forecast": ("history forecast: no group passed, the evaluation ran with its parameters unchanged" if not used
                            else "history forecast with the added columns of " + ", ".join(used)),
        "variants_run": ran, "stopped": stopped,
        "seconds": {"total": round(total, 2), "tables": round(t_tables, 2), "variants": {k: round(v, 2) for k, v in seconds.items()},
                    "monthly": monthly.get("seconds", 0.0)},
        "sentences": SENTENCES,
        "notes": ["The test origins are the evaluation's held-out origins. When a group is used, the evaluation's held-out "
                  "comparison is no longer independent of that choice.",
                  "A weekly cycle issues with the table stored with the approved evaluation; rows added to the factor folder "
                  "later are used only after a new evaluation."]}
    return record, exog_spec


def _clean(rows: list[dict]) -> list[dict]:
    return [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()} for r in rows]


def step(data: Path | None, out: Path, params: dict, panel, now, evaluate) -> dict:
    """The evaluation with the step: test, record, then the evaluation (with the passed groups' columns, or with its
    parameters unchanged when none passed). Weekly data only; for other frequencies the evaluation runs unchanged."""
    from ..calendar import horizon, of
    from .panel import load
    rest = {k: v for k, v in params.items() if k != "factors"}
    cal = of(params)
    if cal.name != "weekly":
        return evaluate(data, out, rest, panel=panel, now=now)
    h, gap, holdout, _ = horizon(params, cal)
    if panel is None:
        panel = load(data, params.get("answers") or {}, cal, now)
    record, exog = run(panel, cal, params, out, h, gap, holdout, data)
    if exog:
        rest["scale_lgbm_exog"] = exog
    res = evaluate(data, out, rest, panel=panel, now=now)
    (out / OUTPUTS[0]).write_text(json.dumps(record, indent=1, default=str, allow_nan=False) + "\n")
    res["outputs"] = list(res["outputs"]) + [OUTPUTS[0]] + ([OUTPUTS[1]] if exog else [])
    res.setdefault("summary", {})["outside_factors"] = {"used": record["used"], "seconds": record["seconds"]["total"],
                                                       "verdicts": {g["id"]: g["verdict"] for g in record["groups"]},
                                                       "monthly": {x["series"]: x["verdict"] for x in record["monthly"]["series"]}}
    return res
