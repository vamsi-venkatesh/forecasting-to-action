"""Calibrated level-shift alert (PROTOCOL_IOWA_OPS.md addition D5.2; product function, any weekly item file).

The older check (monitoring.drift_signal on the group totals: WAPE of the last 3 weeks >= 1.5 x the 3 before and >= 1
point higher) has one fixed threshold for every group; on the Iowa file it flagged a category in 52 of 52 weeks of
both years. It stays available and is reported beside this one.

This check, per group (the file's group column, e.g. category; the total when the file has none):
  total      G[t] = the group's demand in week t (sum over its items).
  reference  f[t] = the spreadsheet rule on the group total, made at the end of week t-1: mean of the 8 weeks before
             x the seasonal index of week t (value.seasonal_index). It needs only the history, so the threshold can be
             set on weeks before any stored forecast exists, and a test copy of the data gets its own reference.
  signal     s[t] = sum over weeks t-3..t of (G - f) / sum of f over the same weeks (the relative level gap of the
             last 4 weeks; positive = demand above the reference).
  threshold  set on the group's own weeks BEFORE the evaluation window only (the `calibration_weeks` weeks before it,
             i.e. the selection window and the year before it by default): the smallest value such that |s| > value
             in at most 1 of 26 of those weeks (floor(n / 26) of n weeks). Nothing of the evaluation window enters it.
  alert      |s| > threshold in two consecutive weeks.
A group with fewer than 26 calibration weeks is not checked (reported as such).

detection_test() puts a known shift into a COPY of the demand (one group's level x (1 + size) from a stated week on)
and reports whether the check alerts within four weeks. It is synthetic and every output says so.
Deterministic; no AI call.
"""
from __future__ import annotations

import numpy as np

from .value import seasonal_index

RULE = "calibrated level shift v1"
CAL_WEEKS = 104
RATE = 26                     # at most 1 of RATE calibration weeks above the threshold
WINDOW = 4                    # weeks in the signal
CONSECUTIVE = 2
MIN_CAL = 26
FIRST = 60 + WINDOW - 1       # first week with a full signal (seasonal index needs 60 weeks before the target)


def group_totals(Y: np.ndarray, groups: np.ndarray | None) -> tuple[list[str], np.ndarray]:
    g = np.array(["all"] * Y.shape[0]) if groups is None else np.asarray(groups).astype(str)
    names = sorted(set(g.tolist()))
    return names, np.stack([Y[g == n].sum(axis=0) for n in names]) if names else np.zeros((0, Y.shape[1]))


def reference(G: np.ndarray) -> np.ndarray:
    """f[:, t] = forecast of week t made at the end of week t-1 (NaN where it cannot be made)."""
    f = np.full(G.shape, np.nan)
    for t in range(60, G.shape[1]):
        h = G[:, :t]
        f[:, t] = h[:, -8:].mean(axis=1) * seasonal_index(h, [1])
    return f


def signal(G: np.ndarray, f: np.ndarray | None = None) -> np.ndarray:
    f = reference(G) if f is None else f
    s = np.full(G.shape, np.nan)
    for t in range(WINDOW - 1, G.shape[1]):
        ff, gg = f[:, t - WINDOW + 1: t + 1], G[:, t - WINDOW + 1: t + 1]
        den = ff.sum(axis=1)
        ok = np.isfinite(ff).all(axis=1) & (den > 0)
        s[ok, t] = (gg - ff).sum(axis=1)[ok] / den[ok]
    return s


def calibrate(s: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """Per group: (threshold, calibration weeks used) from weeks lo..hi (inclusive). NaN threshold = not checked."""
    thr, n_used = np.full(s.shape[0], np.nan), np.zeros(s.shape[0], int)
    for g in range(s.shape[0]):
        v = np.abs(s[g, max(lo, 0): hi + 1])
        v = np.sort(v[np.isfinite(v)])[::-1]
        n_used[g] = len(v)
        if len(v) >= MIN_CAL:
            thr[g] = v[len(v) // RATE]
    return thr, n_used


def fired(s: np.ndarray, thr: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.isfinite(thr)[:, None] & np.isfinite(s) & (np.abs(s) > thr[:, None])


def alerts(s: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """A[g, t]: the signal above the group's threshold in week t and in week t-1."""
    F = fired(s, thr)
    A = np.zeros_like(F)
    A[:, CONSECUTIVE - 1:] = F[:, CONSECUTIVE - 1:] & F[:, :-(CONSECUTIVE - 1)]
    return A


def check(Y: np.ndarray, groups: np.ndarray | None, start: int, end: int, calibration_weeks: int = CAL_WEEKS) -> dict:
    """The calibrated check for the weeks start..end (the evaluation window), thresholds from the weeks before start."""
    names, G = group_totals(Y, groups)
    s = signal(G)
    lo, hi = max(start - int(calibration_weeks), FIRST), start - 1
    thr, n_used = calibrate(s, lo, hi)
    F, A = fired(s, thr), alerts(s, thr)
    weeks = range(start, end + 1)
    return {"rule": RULE, "names": names, "signal": s, "threshold": thr, "fired": F, "alerts": A,
            "calibration": {"from_index": lo, "to_index": hi, "weeks_used": n_used.tolist(),
                            "fired_weeks": [int(F[g, lo: hi + 1].sum()) for g in range(len(names))],
                            "alert_weeks": [int(A[g, lo: hi + 1].sum()) for g in range(len(names))]},
            "flagged_per_week": [int(A[:, t].sum()) for t in weeks],
            "groups_per_week": [[names[g] for g in np.flatnonzero(A[:, t])] for t in weeks]}


def describe(chk: dict, week_label) -> dict:
    """JSON part of the report: settings, per-group thresholds, calibration counts (week_label(index) -> 'YYYY-MM-DD')."""
    c = chk["calibration"]
    return {"rule": chk["rule"], "signal": f"relative gap of the last {WINDOW} weeks between the group total and its "
                                            "seasonal reference (8-week mean x seasonal index), two-sided",
            "threshold_rule": f"per group, set on the {c['to_index'] - c['from_index'] + 1} weeks before the evaluation window "
                              f"({week_label(c['from_index'])} to {week_label(c['to_index'])}) so that the signal is above it in "
                              f"at most 1 of {RATE} of them; nothing of the evaluation window enters it",
            "alert_rule": f"signal above the threshold in {CONSECUTIVE} consecutive weeks",
            "calibration_from": week_label(c["from_index"]), "calibration_to": week_label(c["to_index"]),
            "groups": [{"group": n, "threshold": None if not np.isfinite(t) else round(float(t), 6), "calibration_weeks": int(u),
                        "calibration_weeks_above": int(fw), "calibration_alert_weeks": int(aw),
                        "checked": bool(np.isfinite(t))}
                       for n, t, u, fw, aw in zip(chk["names"], chk["threshold"], c["weeks_used"], c["fired_weeks"], c["alert_weeks"])]}


def detection_test(Y: np.ndarray, groups: np.ndarray | None, start: int, end: int, shift_at: int, n_groups: int = 5,
                   sizes=(0.30, -0.30), seed: int = 20261117, within: int = 4,
                   calibration_weeks: int = CAL_WEEKS) -> dict:
    """SYNTHETIC. For each of `n_groups` groups drawn with `seed` and each size: a copy of Y with that group's demand
    x (1 + size) from week `shift_at` on; detected = an alert in that group in weeks shift_at .. shift_at + within - 1;
    delay = first alert week - shift_at. False alerts = alerts in the other (untouched) groups in start..end."""
    names, _ = group_totals(Y, groups)
    g = np.array(["all"] * Y.shape[0]) if groups is None else np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(names), size=min(n_groups, len(names)), replace=False).tolist())
    trials = []
    for gi in pick:
        for size in sizes:
            Yc = Y.copy()
            Yc[g == names[gi], shift_at:] *= (1.0 + size)
            chk = check(Yc, g, start, end, calibration_weeks)
            A = chk["alerts"]
            hit = np.flatnonzero(A[gi, shift_at: shift_at + within])
            after = np.flatnonzero(A[gi, shift_at: end + 1])
            others = [k for k in range(len(names)) if k != gi]
            trials.append({"group": names[gi], "size": size, "checked": bool(np.isfinite(chk["threshold"][gi])),
                           "detected_within": bool(len(hit)), "delay_weeks": int(hit[0]) if len(hit) else None,
                           "first_alert_after_shift_weeks": int(after[0]) if len(after) else None,
                           "alerts_before_shift_in_group": int(A[gi, start: shift_at].sum()),
                           "false_alerts_untouched_groups": int(A[others, start: end + 1].sum()),
                           "untouched_group_weeks": int(len(others) * (end - start + 1))})
    det = [t for t in trials if t["detected_within"]]
    return {"synthetic": True, "label": "SYNTHETIC detection test: a known shift was put into a copy of the data",
            "seed": seed, "groups": [names[i] for i in pick], "sizes": list(sizes), "within_weeks": within,
            "trials": trials, "detected_share": len(det) / len(trials) if trials else None,
            "median_delay_weeks": float(np.median([t["delay_weeks"] for t in det])) if det else None,
            "false_alerts_untouched_groups_total": int(sum(t["false_alerts_untouched_groups"] for t in trials)),
            "untouched_group_weeks_total": int(sum(t["untouched_group_weeks"] for t in trials))}
