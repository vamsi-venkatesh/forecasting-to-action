"""Inactive items and the plausibility check on every issued forecast (PROTOCOL_IOWA_OPS.md D6.2 and D6.3).

Product functions, used only when a job's params carry `guards` (the product sets them; the case's runs and every
default worker run never do, so their outputs are unchanged).

- Inactive (D6.2): an item with no sales (quantity > 0) in the `inactive_weeks` weeks up to and including the origin
  week (weeks without a row count as zero) is inactive at that origin: its forecast is 0 for every horizon, it gets no
  order proposal, and the report lists it with its last week of sales. A sale reactivates it: the rule is evaluated
  again at every origin from the data known then.
- Plausibility (D6.3): for every other item and origin, the forecast summed over horizons 1..k is compared with the
  item's largest recorded sum over k consecutive weeks up to the origin ("its largest recorded value at that horizon
  length"; k = 1 is the largest single week). If it is above `plausibility_factor` times that for any k, the item is
  flagged at that origin and every horizon's forecast is replaced by the seasonal-naive value (the recorded quantity
  52 weeks before the target week, 0 before the item's first week). The proposal says so.

Guarded rows lose their range (NaN: "range not available"), keep the model's number in `model_forecast`, and carry
`guard` = "inactive" or "plausibility" ("" when the forecast passed). A row that already carries a guard (a forecast
issued by a guarded issue job) keeps it; the check is idempotent on rows that passed.
"""
from __future__ import annotations

import math

DEFAULTS = {"inactive_weeks": 26, "plausibility_factor": 3.0}
SEASON = 52
INACTIVE, FLAGGED = "inactive", "plausibility"


def settings(given) -> dict | None:
    """None (off) or the validated settings, defaults filled in."""
    if given is None or given is False:
        return None
    if given is True:
        given = {}
    if not isinstance(given, dict) or set(given) - set(DEFAULTS):
        raise SystemExit(f"guards must be an object with {', '.join(DEFAULTS)}")
    g = {**DEFAULTS, **given}
    w, f = g["inactive_weeks"], g["plausibility_factor"]
    if isinstance(w, bool) or not isinstance(w, int) or not 1 <= w <= 520:
        raise SystemExit("guards.inactive_weeks must be a whole number of weeks, 1-520")
    if isinstance(f, bool) or not isinstance(f, (int, float)) or not math.isfinite(f) or not 1 <= f <= 1000:
        raise SystemExit("guards.plausibility_factor must be a number from 1 to 1000")
    return {"inactive_weeks": int(w), "plausibility_factor": float(f)}


def matrix(item: pd.Series, week: pd.Series, qty: pd.Series) -> tuple[np.ndarray, list[str], pd.DatetimeIndex]:
    """Y[item, week] (zeros where no row; negative quantities as 0), the sorted items and the weekly axis."""
    import numpy as np
    import pandas as pd
    f = pd.DataFrame({"item": item.astype(str).to_numpy(), "week": pd.to_datetime(week).to_numpy(), "q": pd.to_numeric(qty, errors="coerce").to_numpy(float)})
    f = f.dropna()
    g = f.groupby(["item", "week"], sort=True).q.sum().reset_index()
    weeks = pd.date_range(g.week.min(), g.week.max(), freq="7D")
    items = sorted(g["item"].unique())
    Y = np.zeros((len(items), len(weeks)))
    Y[pd.Index(items).get_indexer(g["item"]), weeks.get_indexer(g.week)] = np.clip(g.q.to_numpy(float), 0.0, None)
    return Y, items, weeks


def apply(fc: pd.DataFrame, Y: np.ndarray, items: list[str], weeks: pd.DatetimeIndex, g: dict,
          ranges: tuple[str, ...] = ()) -> tuple[pd.DataFrame, dict]:
    """fc: item, origin, horizon, yhat (+ the `ranges` columns, + optional guard). Returns a copy with yhat replaced
    where guarded, ranges NaN there, and the columns guard, model_forecast, last_sale_week; and counts."""
    import numpy as np
    import pandas as pd
    out = fc.copy().reset_index(drop=True)
    if "guard" not in out:
        out["guard"] = ""
    out["guard"] = out["guard"].fillna("").astype(str)
    if "model_forecast" not in out:
        out["model_forecast"] = out["yhat"].to_numpy(float)
    out["model_forecast"] = pd.to_numeric(out["model_forecast"], errors="coerce").fillna(pd.to_numeric(out["yhat"], errors="coerce"))
    n_w = int(g["inactive_weeks"]); factor = float(g["plausibility_factor"])
    ii = pd.Index(items).get_indexer(out["item"].astype(str))
    oi = weeks.get_indexer(pd.to_datetime(out["origin"]))
    h = out["horizon"].to_numpy(int)
    ok = (ii >= 0) & (oi >= 0) & (out["guard"].to_numpy() == "")
    n, T = Y.shape
    sold = Y > 0
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(sold, axis=1)], axis=1)            # c[:, t+1] = sales weeks in 0..t
    idx = np.where(sold, np.arange(T)[None, :], -1)
    last_sale = np.maximum.accumulate(idx, axis=1)                                     # last week index with a sale <= t
    i_, o_ = np.where(ok, ii, 0), np.where(ok, oi, 0)
    recent = c[i_, o_ + 1] - c[i_, np.maximum(o_ + 1 - n_w, 0)]
    inactive = ok & (recent == 0)
    ls = last_sale[i_, o_]
    if "last_sale_week" not in out:
        out["last_sale_week"] = None
    out["last_sale_week"] = out["last_sale_week"].astype(object)
    out.loc[ok, "last_sale_week"] = [str(weeks[x].date()) if x >= 0 else None for x in ls[ok]]
    # plausibility on the items that are not inactive: cumulative forecast vs largest k-week recorded sum
    flag = np.zeros(len(out), bool)
    cand = ok & ~inactive
    if cand.any():
        H = int(h[cand].max())
        cs = np.concatenate([np.zeros((n, 1)), np.cumsum(Y, axis=1)], axis=1)
        key = pd.DataFrame({"r": np.flatnonzero(cand), "g": ii[cand].astype(np.int64) * (T + 1) + oi[cand], "h": h[cand],
                            "y": out["yhat"].to_numpy(float)[cand]}).sort_values(["g", "h"], kind="mergesort")
        key["cum"] = key.groupby("g").y.cumsum()
        maxk = {}
        for k in sorted(set(key.h)):
            k = int(k)
            if k < 1 or k > T:
                continue
            win = cs[:, k:] - cs[:, :-k]                                                 # sums of weeks t-k+1..t, t = k-1..T-1
            run = np.maximum.accumulate(win, axis=1)
            maxk[k] = np.concatenate([np.full((n, k - 1), np.nan), run], axis=1) if k > 1 else run
        gi, go = (key.g // (T + 1)).to_numpy(), (key.g % (T + 1)).to_numpy()
        mx = np.array([maxk[int(k)][a, b] if int(k) in maxk else np.nan for k, a, b in zip(key.h, gi, go)])
        key["bad"] = np.isfinite(mx) & (key.cum.to_numpy() > factor * mx)       # k longer than the history: not checked
        key["mx"] = mx
        bad_g = set(key.g[key.bad])
        flag[key.r[key.g.isin(bad_g)].to_numpy()] = True
        worst = key[key.bad].assign(ratio=lambda d: d.cum / d.mx).sort_values("ratio", ascending=False).drop_duplicates("g")
        detail = [{"item": items[int(a // (T + 1))], "origin": str(weeks[int(a % (T + 1))].date()), "horizons": int(k),
                   "model_forecast": round(float(cu), 3), "largest_recorded": round(float(m), 3)}
                  for a, k, cu, m in zip(worst.g, worst.h, worst.cum, worst.mx)]
    else:
        detail = []
    yh = out["yhat"].to_numpy(float).copy()
    yh[inactive] = 0.0
    tgt = oi + h - SEASON
    sn = np.where((tgt >= 0) & (tgt < T), Y[np.where(ok, ii, 0), np.clip(tgt, 0, T - 1)], 0.0)
    yh[flag] = sn[flag]
    out["yhat"] = yh
    out.loc[inactive, "guard"] = INACTIVE
    out.loc[flag, "guard"] = FLAGGED
    guarded = out["guard"].to_numpy() != ""
    for col in ranges:
        if col in out:
            out.loc[guarded, col] = np.nan
    info = {"settings": dict(g), "rows": int(len(out)), "rows_inactive": int((out.guard == INACTIVE).sum()),
            "rows_flagged": int((out.guard == FLAGGED).sum()),
            "item_origins_inactive": int(out[out.guard == INACTIVE][["item", "origin"]].drop_duplicates().shape[0]),
            "item_origins_flagged": int(out[out.guard == FLAGGED][["item", "origin"]].drop_duplicates().shape[0]),
            "inactive_rows_model_forecast_above_0": int(((out.guard == INACTIVE) & (out.model_forecast > 0)).sum())}
    info["flagged"] = detail[:200]
    return out, info


def status(fc: pd.DataFrame, items: list[str], weeks: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(inactive, flagged) as bool matrices [item, origin week] from a guarded forecast table."""
    import numpy as np
    import pandas as pd
    n, T = len(items), len(weeks)
    A, B = np.zeros((n, T), bool), np.zeros((n, T), bool)
    if fc is None or not len(fc) or "guard" not in fc:
        return A, B
    ii = pd.Index(items).get_indexer(fc["item"].astype(str)); oi = weeks.get_indexer(pd.to_datetime(fc["origin"]))
    m = (ii >= 0) & (oi >= 0)
    gd = fc["guard"].fillna("").astype(str).to_numpy()
    A[ii[m & (gd == INACTIVE)], oi[m & (gd == INACTIVE)]] = True
    B[ii[m & (gd == FLAGGED)], oi[m & (gd == FLAGGED)]] = True
    return A, B


RANGE_COLS = ("lo_50", "hi_50", "lo", "hi", "lo_90", "hi_90")
METHOD = {INACTIVE: "inactive item: no forecast above zero (D6.2)",
          FLAGGED: "plausibility check: the model's forecast replaced by the seasonal-naive value (D6.3)"}


def issue_file(data, out, params: dict, g: dict, result: dict) -> dict:
    """The scale path's issued_forecast.csv (in `out`), guarded in place; issue_guards.json lists the inactive items
    (with their last week of sales) and the flagged ones. History: the job's own data as the issue read it."""
    import json
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from .calendar import of
    from .scale.panel import load
    cal = of(params)
    if cal.name != "weekly":
        raise SystemExit("guards (inactive items, plausibility check) are defined for weekly data")
    panel = load(Path(data), params.get("answers") or {}, cal, pd.Timestamp(params["issued_at"]) if params.get("issued_at") else None)
    fr = panel.frame()
    fr = fr[~fr.imputed.astype(bool) & fr.available_at.notna() & (fr.available_at <= pd.Timestamp(panel.now, tz="UTC"))]
    Y, items, weeks = matrix(fr.unique_id, fr.ds, fr.y)
    p = Path(out) / "issued_forecast.csv"
    f = pd.read_csv(p, dtype={"unique_id": str})
    fc = pd.DataFrame({"item": f.unique_id, "origin": pd.to_datetime(f.origin), "horizon": f.horizon.astype(int), "yhat": f.forecast,
                       **{c: f[c] for c in RANGE_COLS if c in f}})
    got, info = apply(fc, Y, items, weeks, g, RANGE_COLS)
    f["forecast"] = got.yhat.to_numpy()
    for c in RANGE_COLS:
        if c in f:
            f[c] = got[c].to_numpy()
    gd = got.guard.to_numpy()
    if "method" in f:
        f["method"] = np.where(gd != "", pd.Series(gd).map(METHOD).fillna("").to_numpy(), f["method"].to_numpy())
    if "validation_scope" in f:
        f.loc[gd != "", "validation_scope"] = "not validated"
    f["guard"], f["model_forecast"], f["last_sale_week"] = gd, got.model_forecast.to_numpy(), got.last_sale_week.to_numpy()
    f.to_csv(p, index=False, float_format="%.6f")
    ina = got[got.guard == INACTIVE].drop_duplicates("item")
    doc = {"rule": {"inactive": f"no sales in the {g['inactive_weeks']} weeks up to and including the origin week: forecast 0, no proposal",
                    "plausibility": f"forecast summed over horizons 1..k above {g['plausibility_factor']:g} x the item's largest recorded "
                                    "k-week sum up to the origin: replaced by the seasonal-naive value"},
           "settings": g, "origin": str(pd.to_datetime(fc.origin).max().date()) if len(fc) else None,
           "inactive_items": int(len(ina)), "flagged_items": int(got[got.guard == FLAGGED].item.nunique()),
           "inactive": [{"item": r.item, "last_sale_week": r.last_sale_week, "model_forecast_total": round(float(got[got.item == r.item].model_forecast.sum()), 3)}
                        for r in ina.itertuples()],
           "flagged": info["flagged"]}
    (Path(out) / "issue_guards.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    result = dict(result)
    result["outputs"] = list(result.get("outputs") or []) + ["issue_guards.json"]
    result["summary"] = {**(result.get("summary") or {}), "inactive_items": doc["inactive_items"], "flagged_items": doc["flagged_items"],
                         "guards": g}
    return result
