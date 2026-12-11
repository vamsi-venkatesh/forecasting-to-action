#!/usr/bin/env python
"""Iowa Liquor Sales: profile the weekly store x item table (step I2). NO forecasting, no model, no accuracy number.

For each of the two windows fixed in docs/forecast/IOWA_BENCHMARK.md it counts store x item pairs, applies the
eligibility rule and the repo's own demand classifier thresholds (forecast_worker/scale/classify.py: ADI 1.32, CV2 0.49)
and reports volume bands and series-shape statistics.

Leak rule: every eligibility and class statistic is computed from rows dated BEFORE the holdout start. Rows inside the
holdout (and up to the window's last week) are only ever counted as "exists"; rows after the window's last week are not
read in that window at all.

A "week with an order" = a week with at least one line in the weekly table (plan: "a week with no order line is a week
with no order"). Negative weekly totals are set to 0 for every value statistic (plan), so ADI/CV2 see positive weeks
only. A sensitivity count with "positive weekly total" as the definition of an order week is reported next to it.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:  # the repo's own thresholds; the vectorised rule below is checked against its of_values() on a sample
    from forecast_worker.scale import classify as _classify
    ADI_CUT, CV2_CUT = _classify.ADI_CUT, _classify.CV2_CUT
except Exception:  # noqa: BLE001  (profile run from outside the repo)
    _classify = None
    ADI_CUT, CV2_CUT = 1.32, 0.49

from tools.iowa_ingest import EPOCH_MONDAY_DAYS, WEEKLY_NAME, date_to_days, days_to_date, sha256_file

CLASSES = ("smooth", "erratic", "intermittent", "lumpy", "no_demand")
BANDS = ("low", "mid", "high")
STEPS = (100, 1_000, 10_000, 100_000)
MIN_FIRST_WEEKS, MIN_ORDER_WEEKS_52, LAST_WEEKS = 104, 4, 26


@dataclass(frozen=True)
class Window:
    name: str
    last_week: str            # Monday of the last week used
    holdout_start: str        # Monday of the first holdout week
    plan_last_sunday: str     # as written in the plan
    plan_holdout_first_day: str
    n_holdout: int = 8


WINDOWS = (Window("development", "2025-10-20", "2025-09-01", "2025-10-26", "2025-09-01"),
           Window("final", "2026-10-19", "2026-08-31", "2026-10-25", "2026-08-31"))


def week_of(date_str: str) -> int:
    d = date_to_days(date_str)
    if d % 7 != EPOCH_MONDAY_DAYS:
        raise ValueError(f"{date_str} is not a Monday")
    return (d - EPOCH_MONDAY_DAYS) // 7


def check_window(w: Window) -> dict:
    """Monday dates against the plan's Sunday dates; says what does not line up."""
    L, H = week_of(w.last_week), week_of(w.holdout_start)
    last_sunday = days_to_date(date_to_days(w.last_week) + 6)
    notes = []
    if last_sunday != w.plan_last_sunday:
        notes.append(f"last week ends {last_sunday}, plan says {w.plan_last_sunday}")
    if w.plan_holdout_first_day != w.holdout_start:
        notes.append(f"plan holdout starts {w.plan_holdout_first_day}, Monday used {w.holdout_start}")
    if L - H + 1 != w.n_holdout:
        notes.append(f"holdout is {L - H + 1} weeks, plan says {w.n_holdout}")
    return {"last_week_monday": w.last_week, "last_week_sunday": last_sunday, "plan_last_sunday": w.plan_last_sunday,
            "holdout_first_monday": w.holdout_start, "plan_holdout_first_day": w.plan_holdout_first_day,
            "holdout_weeks": L - H + 1, "lines_up": not notes, "notes": notes}


# ---------------------------------------------------------------------------------------------------------- loading
@dataclass
class Prepared:
    week: np.ndarray       # int32 week number (Monday-based), sorted within each pair
    store: np.ndarray      # int32 code
    item: np.ndarray       # int32 code
    bottles: np.ndarray
    store_names: list
    item_names: list


def prepare(table) -> Prepared:
    """pyarrow Table with week (date32), store_no, item_no, bottles, lines -> numpy columns, ids dictionary-coded."""
    import pyarrow as pa
    import pyarrow.compute as pc

    wk = pc.cast(table["week"], pa.int32()).to_numpy().astype(np.int64)
    wk = ((wk - EPOCH_MONDAY_DAYS) // 7).astype(np.int32)
    st = table["store_no"].combine_chunks().dictionary_encode()
    it = table["item_no"].combine_chunks().dictionary_encode()
    P = Prepared(week=wk, store=st.indices.to_numpy().astype(np.int32),
                 item=it.indices.to_numpy().astype(np.int32),
                 bottles=table["bottles"].to_numpy().astype(np.float64),
                 store_names=st.dictionary.to_pylist(), item_names=it.dictionary.to_pylist())
    n = len(P.week)
    if n:
        new = np.r_[True, (P.store[1:] != P.store[:-1]) | (P.item[1:] != P.item[:-1])]
        same = ~new[1:]
        if (P.week[1:][same] <= P.week[:-1][same]).any():
            raise ValueError("weekly table is not sorted by week within a store x item pair")
        if int(new.sum()) != len(np.unique(P.store.astype(np.int64) * (len(P.item_names) + 1) + P.item)):
            raise ValueError("weekly table: a store x item pair is not contiguous")
    return P


def load(path: Path) -> Prepared:
    import pyarrow.parquet as pq
    return prepare(pq.read_table(path, columns=["week", "store_no", "item_no", "bottles"]))


# --------------------------------------------------------------------------------------------------------- helpers
def _q(a: np.ndarray, qs=(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)) -> dict:
    if len(a) == 0:
        return {}
    v = np.quantile(a, qs)
    return {f"p{int(round(q * 100))}": float(x) for q, x in zip(qs, v)}


def _share(a: float, b: float):
    return round(float(a) / float(b), 6) if b else None


def classify_vec(n_weeks: np.ndarray, n_nz: np.ndarray, s1: np.ndarray, ss: np.ndarray) -> np.ndarray:
    """Class code 0..4 (CLASSES order) with the SBC rule of forecast_worker/scale/classify.py::of_values."""
    with np.errstate(divide="ignore", invalid="ignore"):
        adi = n_weeks / n_nz
        mean = s1 / n_nz
        cv2 = (ss / n_nz) / (mean ** 2)
    cv2 = np.where(mean != 0, cv2, 0.0)
    cls = np.where(adi < ADI_CUT, np.where(cv2 < CV2_CUT, 0, 1), np.where(cv2 < CV2_CUT, 2, 3))
    return np.where(n_nz == 0, 4, cls)


# ----------------------------------------------------------------------------------------------------------- window
def profile_window(P: Prepared, win: Window, check_sample: int = 3000, detail: dict | None = None) -> tuple[dict, np.ndarray]:
    """Returns (report dict, packed keys of the eligible pairs). If `detail` is a dict it is filled with the eligible
    pairs' store_no, item_no, class and volume band (same arrays the report counts; used by tools/iowa_bench.py)."""
    H, L = week_of(win.holdout_start), week_of(win.last_week)
    rep: dict = {"window": win.name, "calendar_check": check_window(win), "history_last_week": days_to_date(H * 7 + EPOCH_MONDAY_DAYS - 7),
                 "holdout_weeks": [days_to_date(w * 7 + EPOCH_MONDAY_DAYS) for w in range(H, L + 1)]}
    inwin = P.week <= L                    # nothing after the window's last week is read
    NI = len(P.item_names) + 1
    # ---- existence counts that may touch holdout rows (counts only, never values)
    hold = inwin & (P.week >= H)
    w_in, s_in, i_in = P.week[inwin], P.store[inwin], P.item[inwin]
    new_in = np.r_[True, (s_in[1:] != s_in[:-1]) | (i_in[1:] != i_in[:-1])] if len(w_in) else np.zeros(0, bool)
    pairs_ever = int(new_in.sum())
    del w_in, s_in, i_in, new_in
    hold_keys = np.unique(P.store[hold].astype(np.int64) * NI + P.item[hold])

    # ---- everything below: rows before the holdout only
    pre = inwin & (P.week < H)
    w, s, i, b = P.week[pre], P.store[pre], P.item[pre], P.bottles[pre]
    n_rows = len(w)
    new = np.r_[True, (s[1:] != s[:-1]) | (i[1:] != i[:-1])]
    pid = (np.cumsum(new) - 1).astype(np.int32)
    n_pairs = int(pid[-1]) + 1 if n_rows else 0
    first_w = w[new]
    last_w = w[np.r_[new[1:], True]]
    pair_store, pair_item = s[new], i[new]
    pair_key = pair_store.astype(np.int64) * NI + pair_item
    rows_per_pair = np.bincount(pid, minlength=n_pairs)
    bc = np.maximum(b, 0.0)                 # negative weekly totals are set to 0 (plan)
    pos = b > 0
    n_pos = np.bincount(pid, weights=pos, minlength=n_pairs)
    m52, m26 = w >= H - 52, w >= H - LAST_WEEKS
    c52, c26 = np.bincount(pid[m52], minlength=n_pairs), np.bincount(pid[m26], minlength=n_pairs)
    c52p, c26p = np.bincount(pid[m52 & pos], minlength=n_pairs), np.bincount(pid[m26 & pos], minlength=n_pairs)
    bot52 = np.bincount(pid, weights=bc * m52, minlength=n_pairs)
    s1 = np.bincount(pid, weights=bc, minlength=n_pairs)

    ok_first = first_w <= H - MIN_FIRST_WEEKS
    ok_52 = c52 >= MIN_ORDER_WEEKS_52
    ok_26 = c26 >= 1
    elig = ok_first & ok_52 & ok_26
    n_el = int(elig.sum())
    in_hold = np.isin(pair_key, hold_keys)
    rep["pairs"] = {
        "distinct_pairs_ever_up_to_window_last_week": pairs_ever,
        "pairs_with_any_order_before_holdout": n_pairs,
        "pairs_first_seen_in_holdout_or_later_in_window": pairs_ever - n_pairs,
        "pairs_with_pre_holdout_orders_that_also_exist_in_holdout": int(in_hold.sum()),
        "rows_before_holdout": int(n_rows)}
    fails = {"first_order_less_than_104_weeks_before_holdout": int((~ok_first).sum()),
             "fewer_than_4_order_weeks_in_last_52": int((~ok_52).sum()),
             "no_order_in_last_26": int((~ok_26).sum())}
    only = {"only_first_order_too_recent": int((~ok_first & ok_52 & ok_26).sum()),
            "only_fewer_than_4_in_last_52": int((ok_first & ~ok_52 & ok_26).sum()),
            "only_no_order_in_last_26": int((ok_first & ok_52 & ~ok_26).sum())}
    tot52 = float(bot52.sum())
    rep["eligibility"] = {
        "rule": "first order <= holdout start - 104 weeks; >= 4 order weeks in the last 52 before holdout start; >= 1 in the last 26",
        "eligible": n_el, "eligible_share_of_pairs_with_pre_orders": _share(n_el, n_pairs),
        "not_eligible": n_pairs - n_el, "fail_counts_each_condition_independent": fails, "fail_only_that_condition": only,
        "bottles_last_52_weeks_before_holdout": {
            "all_pairs": tot52, "eligible": float(bot52[elig].sum()),
            "eligible_share": _share(bot52[elig].sum(), tot52),
            "not_eligible_share": _share(bot52[~elig].sum(), tot52)},
        "eligible_pairs_that_exist_in_holdout_count_only": int((in_hold & elig).sum()),
        "sensitivity_order_week_means_positive_weekly_total": {
            "eligible": int((ok_first & (c52p >= MIN_ORDER_WEEKS_52) & (c26p >= 1)).sum()),
            "note": "same rule, but a week counts as an order week only if its weekly bottles total is > 0; "
                    "first-order week unchanged (earliest line); reported, not used"}}

    # ---- demand class (history = first order week .. week before holdout, zeros filled, negatives -> 0)
    n_weeks = (H - first_w).astype(np.float64)
    nz = np.maximum(n_pos, 0)
    mean_nz = np.divide(s1, nz, out=np.zeros_like(s1), where=nz > 0)
    ss = np.bincount(pid, weights=pos * (bc - mean_nz[pid]) ** 2, minlength=n_pairs)
    cls = classify_vec(n_weeks, nz, s1, ss)
    mean_week = s1 / n_weeks
    e = np.flatnonzero(elig)
    ce, me, be, ne = cls[e], mean_week[e], bot52[e], n_weeks[e]
    q1, q2 = (np.quantile(me, [1 / 3, 2 / 3]) if len(me) else (0.0, 0.0))
    band = np.where(me <= q1, 0, np.where(me <= q2, 1, 2))
    tot_el52 = float(be.sum())
    rep["demand_class_of_eligible"] = {
        "thresholds": {"adi": ADI_CUT, "cv2": CV2_CUT, "source": "forecast_worker/scale/classify.py"},
        "count": {c: int((ce == k).sum()) for k, c in enumerate(CLASSES)},
        "share_of_series": {c: _share((ce == k).sum(), n_el) for k, c in enumerate(CLASSES)},
        "share_of_eligible_bottles_last_52": {c: _share(be[ce == k].sum(), tot_el52) for k, c in enumerate(CLASSES)},
        "mean_adi_by_class_note": "ADI = weeks in history / weeks with positive demand; CV2 over positive weekly sizes (population std)"}
    rep["volume_bands"] = {
        "definition": "thirds of mean weekly bottles over the history (first order .. holdout start, zeros filled) among eligible series",
        "cut_mean_weekly_bottles": {"low_le": float(q1), "mid_le": float(q2)},
        "count": {bn: int((band == k).sum()) for k, bn in enumerate(BANDS)},
        "share_of_eligible_bottles_last_52": {bn: _share(be[band == k].sum(), tot_el52) for k, bn in enumerate(BANDS)},
        "class_x_band_count": {c: {bn: int(((ce == kc) & (band == kb)).sum()) for kb, bn in enumerate(BANDS)}
                               for kc, c in enumerate(CLASSES)}}

    # ---- shape of the eligible set and of all pre-holdout pairs
    zero_share = 1 - np.minimum(nz[e], ne) / ne if len(e) else np.zeros(0)
    neg_rows = b < 0
    el_rows = elig[pid]
    rep["shape"] = {
        "series_length_weeks_eligible": _q(ne), "series_length_weeks_all_pairs_with_pre_orders": _q(n_weeks),
        "zero_week_share_eligible": {"overall": _share((ne - np.minimum(nz[e], ne)).sum(), ne.sum()), "per_series": _q(zero_share)},
        "order_weeks_per_series_eligible": _q(rows_per_pair[e].astype(float)),
        "negative_weekly_total_rows_before_holdout": int(neg_rows.sum()),
        "negative_weekly_total_rows_in_eligible_series": int((neg_rows & el_rows).sum()),
        "pairs_with_a_negative_week": int(len(np.unique(pid[neg_rows]))),
        "zero_weekly_total_rows_before_holdout": int((b == 0).sum()),
        "negative_bottles_set_to_zero_total_bottles": float(-b[neg_rows].sum())}

    # ---- stores and items (pre-holdout only)
    Sx = np.unique(s)
    last_by_store = _group_max(s, w, len(P.store_names))
    stopped = [(k, v) for k, v in enumerate(last_by_store) if v >= 0 and v < H - LAST_WEEKS]
    yr = lambda wk: int(np.datetime64(int(wk) * 7 + EPOCH_MONDAY_DAYS, "D").astype("datetime64[Y]").astype(int) + 1970)
    stop_years: dict[int, int] = {}
    for _, v in stopped:
        stop_years[yr(v)] = stop_years.get(yr(v), 0) + 1
    first_by_item = _group_min(i, w, len(P.item_names))
    last_by_item = _group_max(i, w, len(P.item_names))
    seen = last_by_item >= 0
    rep["stores_items"] = {
        "distinct_stores_before_holdout": int(len(Sx)), "distinct_items_before_holdout": int(seen.sum()),
        "stores_with_no_order_in_last_26_before_holdout": len(stopped),
        "stores_stopped_by_last_order_year": dict(sorted(stop_years.items())),
        "stores_with_an_order_in_last_26": int(len(Sx)) - len(stopped),
        "eligible_stores": int(len(np.unique(pair_store[elig]))), "eligible_items": int(len(np.unique(pair_item[elig]))),
        "items_first_seen_by_year": _year_hist(first_by_item[seen], yr),
        "items_last_seen_by_year": _year_hist(last_by_item[seen], yr),
        "items_with_no_order_in_last_26_before_holdout": int((last_by_item[seen] < H - LAST_WEEKS).sum()),
        "note": "item numbers that appear only before / only after some date may be renumbered products; counts only, no matching attempted"}

    # ---- the classifier checked against the repo's own function on a fixed sample (not a benchmark sample)
    chk = {"checked": 0, "mismatches": 0, "source": "forecast_worker.scale.classify.of_values"}
    if _classify is not None and len(e):
        rng = np.random.default_rng(0)
        pick = rng.choice(e, size=min(check_sample, len(e)), replace=False)
        starts = np.flatnonzero(new)
        for p in pick:
            a0 = starts[p]
            a1 = a0 + rows_per_pair[p]
            vec = np.zeros(int(H - first_w[p]))
            vec[(w[a0:a1] - first_w[p])] = bc[a0:a1]
            _, _, c = _classify.of_values(vec)
            chk["checked"] += 1
            chk["mismatches"] += int(c != CLASSES[int(cls[p])])
    rep["classifier_check"] = chk

    # ---- step sizes
    rep["sample_sizes"] = {"eligible": n_el, "steps": list(STEPS),
                           "reaches_100000": n_el >= 100_000,
                           "largest_step_not_above_eligible": max([s_ for s_ in STEPS if s_ <= n_el], default=None),
                           "plan_rule": "if fewer than 100,000 are eligible, the largest step is 'all eligible' and says so"}
    if detail is not None:
        detail.update({"store_no": np.array(P.store_names, dtype=object)[pair_store[e]],
                       "item_no": np.array(P.item_names, dtype=object)[pair_item[e]],
                       "demand_class": np.array(CLASSES, dtype=object)[ce], "volume_band": np.array(BANDS, dtype=object)[band],
                       "first_week": first_w[e], "mean_weekly_bottles": me})
    return rep, pair_key[elig]


def _group_max(codes: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    import pandas as pd
    g = pd.Series(vals).groupby(codes).max()
    out = np.full(n, -1, dtype=np.int64)
    out[g.index.to_numpy()] = g.to_numpy()
    return out


def _group_min(codes: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    import pandas as pd
    g = pd.Series(vals).groupby(codes).min()
    out = np.full(n, -1, dtype=np.int64)
    out[g.index.to_numpy()] = g.to_numpy()
    return out


def _year_hist(weeks: np.ndarray, yr) -> dict:
    ys = (weeks * 7 + EPOCH_MONDAY_DAYS).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    u, c = np.unique(ys, return_counts=True)
    return {str(a): int(b) for a, b in zip(u, c)}


# ------------------------------------------------------------------------------------------------------------ driver
def profile(path: Path, out_dir: Path) -> dict:
    P = load(path)
    reps, keys = [], []
    for w in WINDOWS:
        r, k = profile_window(P, w)
        reps.append(r)
        keys.append(k)
    both = int(len(np.intersect1d(keys[0], keys[1])))
    report = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tool": "tools/iowa_profile.py",
              "input": {"file": str(path), "sha256": sha256_file(path), "rows": int(len(P.week))},
              "windows": {r["window"]: r for r in reps},
              "eligible_in_both_windows": both,
              "no_forecast_run": True}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profile_report.json").write_text(json.dumps(report, indent=2, default=_json_default) + "\n")
    (out_dir / "profile_report.md").write_text(render_md(report))
    return report


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.2f} %"


def render_md(rep: dict) -> str:
    L = ["# Iowa Liquor Sales: I2 profile (measured, no forecast run)", "",
         f"Generated {rep['generated_utc']} by `tools/iowa_profile.py` from `{Path(rep['input']['file']).name}` "
         f"({rep['input']['rows']:,} weekly rows, sha256 `{rep['input']['sha256']}`).",
         "Every eligibility and class figure uses rows before the holdout start only; holdout rows are counted as existing, never read for values.", ""]
    for name, r in rep["windows"].items():
        cc, p, el = r["calendar_check"], r["pairs"], r["eligibility"]
        L += [f"## {name} window", "",
              f"- Last week used: Monday {cc['last_week_monday']} (Sunday {cc['last_week_sunday']}; plan {cc['plan_last_sunday']}); "
              f"holdout {cc['holdout_weeks']} weeks from Monday {cc['holdout_first_monday']}. Lines up with the plan: **{cc['lines_up']}**"
              + (f" ({'; '.join(cc['notes'])})" if cc["notes"] else ""),
              f"- Distinct store x item pairs ever (to the last week): **{p['distinct_pairs_ever_up_to_window_last_week']:,}**; "
              f"with an order before the holdout: **{p['pairs_with_any_order_before_holdout']:,}**; "
              f"first seen in the holdout: {p['pairs_first_seen_in_holdout_or_later_in_window']:,}.",
              f"- **Eligible: {el['eligible']:,}** ({_pct(el['eligible_share_of_pairs_with_pre_orders'])} of pairs with pre-holdout orders); "
              f"not eligible {el['not_eligible']:,}.",
              f"- Fail counts (independent, overlap): first order too recent {el['fail_counts_each_condition_independent']['first_order_less_than_104_weeks_before_holdout']:,}; "
              f"fewer than 4 order weeks in last 52 {el['fail_counts_each_condition_independent']['fewer_than_4_order_weeks_in_last_52']:,}; "
              f"no order in last 26 {el['fail_counts_each_condition_independent']['no_order_in_last_26']:,}. "
              f"Failing only one: {el['fail_only_that_condition']}.",
              f"- Bottles in the last 52 weeks before the holdout carried by eligible series: **{_pct(el['bottles_last_52_weeks_before_holdout']['eligible_share'])}** "
              f"(not eligible {_pct(el['bottles_last_52_weeks_before_holdout']['not_eligible_share'])}).",
              f"- Sensitivity (order week = positive weekly total): eligible {el['sensitivity_order_week_means_positive_weekly_total']['eligible']:,}.",
              f"- 100,000 eligible series exist: **{r['sample_sizes']['reaches_100000']}**; largest step not above eligible: {r['sample_sizes']['largest_step_not_above_eligible']}.",
              f"- Classifier check against `classify.of_values`: {r['classifier_check']['checked']} series checked, {r['classifier_check']['mismatches']} mismatches.", "",
              "| Class | Series | Share of series | Share of eligible bottles (last 52) |", "|---|---:|---:|---:|"]
        d = r["demand_class_of_eligible"]
        for c in CLASSES:
            L.append(f"| {c} | {d['count'][c]:,} | {_pct(d['share_of_series'][c])} | {_pct(d['share_of_eligible_bottles_last_52'][c])} |")
        vb = r["volume_bands"]
        L += ["", f"Volume bands (mean weekly bottles): low <= {vb['cut_mean_weekly_bottles']['low_le']:.4g}, mid <= {vb['cut_mean_weekly_bottles']['mid_le']:.4g}, high above.",
              "", "| Class | low | mid | high |", "|---|---:|---:|---:|"]
        for c in CLASSES:
            x = vb["class_x_band_count"][c]
            L.append(f"| {c} | {x['low']:,} | {x['mid']:,} | {x['high']:,} |")
        sh, si = r["shape"], r["stores_items"]
        L += ["", f"- Series length in weeks (eligible): {sh['series_length_weeks_eligible']}",
              f"- Zero-week share (eligible): overall {_pct(sh['zero_week_share_eligible']['overall'])}; per series {sh['zero_week_share_eligible']['per_series']}",
              f"- Negative weekly totals before the holdout: {sh['negative_weekly_total_rows_before_holdout']:,} rows "
              f"({sh['negative_weekly_total_rows_in_eligible_series']:,} in eligible series; {sh['pairs_with_a_negative_week']:,} pairs); "
              f"zero totals {sh['zero_weekly_total_rows_before_holdout']:,}.",
              f"- Stores before the holdout: {si['distinct_stores_before_holdout']:,}; with no order in the last 26 weeks: {si['stores_with_no_order_in_last_26_before_holdout']:,} "
              f"(by last-order year {si['stores_stopped_by_last_order_year']}). Items: {si['distinct_items_before_holdout']:,}; "
              f"no order in the last 26 weeks: {si['items_with_no_order_in_last_26_before_holdout']:,}.",
              f"- Items first seen by year: {si['items_first_seen_by_year']}", f"- Items last seen by year: {si['items_last_seen_by_year']}", ""]
    L += [f"Eligible in both windows: **{rep['eligible_in_both_windows']:,}** pairs.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    base = Path("data/iowa-liquor/derived")
    ap.add_argument("--table", default=str(base / WEEKLY_NAME))
    ap.add_argument("--out-dir", default=str(base))
    a = ap.parse_args(argv)
    profile(Path(a.table), Path(a.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
