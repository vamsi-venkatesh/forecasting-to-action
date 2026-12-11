"""Scale path step 3b: scale-rule-3 = a FIXED equal-weight combination per demand class, no winner-picking, and a guard
against the class baseline instead of a margin test. docs/forecast/SCALE_PATH.md §8.2 holds the frozen rule text; it
was committed before any fresh benchmark panel of step 3b was run.

The flow is scale-rule-2's (rule2.evaluate2 with spec = spec(tier)): same classes, backtest, tail, ranges, holdout
tables and issue. What differs:
  candidates  every rule-2 candidate (so the rule-1 and rule-2 choices are computed in the same run on the same points,
              as shadows) plus the combinations r3_fast (ETS + Theta + global LightGBM), r3_slow (TSB + IMAPA + global
              LightGBM) and, under accuracy_tier "ces", AutoCES and r3_fast_ces (ETS + Theta + CES + global LightGBM)
  combine     arithmetic mean of the members' point forecasts where every member forecast the point; the combination's
              point is clipped at 0 for series whose history is non-negative (members are not clipped)
  select      per class the fixed combination, unless the guard fails (guard())
  ranges      unchanged: calibration v9 recency conformal on the combination's OWN out-of-sample backtest + tail errors
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..calendar import Calendar
from . import candidates as K
from .rule2 import _valid, baseline_of

GUARD = 0.02                 # the combination is replaced by the baseline only if its backtest RMSSE is > 2 % WORSE
TIERS = ("standard", "ces")
COMBO_OF = {"standard": {"smooth": "r3_fast", "erratic": "r3_fast", "intermittent": "r3_slow", "lumpy": "r3_slow"},
            "ces": {"smooth": "r3_fast_ces", "erratic": "r3_fast_ces", "intermittent": "r3_slow", "lumpy": "r3_slow"}}

RULE3 = {"id": "scale-rule-3", "version": "scale-3", "metric": "rmsse (guard only; nothing is ranked)",
         "segments": "demand class per series, as scale-rule-2 (Syntetos-Boylan 2005 from the history at the first "
                     "backtest origin)",
         "combinations": {"smooth, erratic": "r3_fast = mean(ets, theta, lgbm_global)",
                          "intermittent, lumpy": "r3_slow = mean(tsb, imapa, lgbm_global)",
                          "no_demand": "no combination: the segment baseline (moving average)",
                          "accuracy_tier ces (option, default standard)": "smooth, erratic use r3_fast_ces = mean(ets, theta, ces, lgbm_global)"},
         "combine": "equal-weight arithmetic mean of the members' point forecasts at a point, only where every member "
                    "forecast that point; no learned weights; the combined point is clipped at 0 for series whose history "
                    "is non-negative",
         "guard": "per segment the combination is used unless its RMSSE on the segment's like-for-like (combination, "
                  "baseline) backtest points is more than 2 % above the baseline's (rmsse_comb > 1.02 x rmsse_base); then "
                  "the baseline is kept. Combination without a valid RMSSE: baseline. No valid baseline RMSSE (nor naive): "
                  "the combination, recorded as 'guard not evaluable'",
         "guard_max_worse": GUARD,
         "baseline": "as scale-rule-2: smooth, erratic seasonal naive; intermittent, lumpy, no_demand moving average "
                     "(weekly 13, daily 28, monthly 12); naive if the baseline has no valid RMSSE",
         "excluded": "CrostonSBA (biased about 30 % low on M5 in 3a), ADIDA (IMAPA already aggregates over levels), "
                     "ETS + Theta in the slow classes (3a: no better than TSB / IMAPA there), CES by default (point-only "
                     "AutoCES about 58 series/s)",
         "rmsse": "as scale-rule-2: mean over series of sqrt(mean squared error / mean squared lag-1 difference of the "
                  "series' published history before the holdout)",
         "ranges": "calibration v9 recency conformal on the combination's own out-of-sample backtest + tail errors (batched "
                   "fastcal, unchanged arithmetic); lower bounds clipped at 0 for non-negative series",
         "shadows": "scale-rule-1 and scale-rule-2 choices computed by their own functions on their own candidates in the "
                    "same run (same backtest, same holdout points)",
         "holdout": "tail forecasts after the frozen choice; evaluated once",
         "derived_from": "SCALE_RESEARCH §3.3 / §3.5 (combination over selection), the 3a measurements (SCALE_PATH §7.5) "
                         "and the 3b diagnosis (§8.1); NOT the frozen product rule v2"}
SCHEMA = "scale-path-3"


def tier_of(params: dict) -> str:
    t = params.get("scale_accuracy_tier", "standard")
    if t not in TIERS:
        raise SystemExit(f"scale path: scale_accuracy_tier must be one of {TIERS}")
    return t


def guard(comb: dict | None, base: dict | None, base_name: str, comb_name: str) -> dict:
    """The rule-3 decision for one segment from the two models' backtest metrics on their common points."""
    if not comb or not _valid(comb):
        return {"selected": base_name, "reason": f"{comb_name} has no valid backtest RMSSE: the baseline is kept"}
    if not base or not _valid(base) or base["rmsse"] <= 0:
        return {"selected": comb_name, "reason": f"guard not evaluable (no valid baseline RMSSE): {comb_name} used"}
    ratio = comb["rmsse"] / base["rmsse"]
    if ratio > 1 + GUARD:
        return {"selected": base_name, "reason": f"{comb_name} RMSSE {comb['rmsse']} is {(ratio - 1) * 100:.1f}% worse than "
                                                 f"{base_name} {base['rmsse']} (guard {GUARD * 100:.0f}%): the baseline is kept"}
    return {"selected": comb_name, "reason": f"{comb_name} RMSSE {comb['rmsse']} vs {base_name} {base['rmsse']} "
                                             f"({(ratio - 1) * 100:+.1f}%, guard +{GUARD * 100:.0f}%): combination used"}


def spec(tier: str, models: list[str]) -> dict:
    from . import pipeline as P
    combo_of = COMBO_OF[tier]
    rule = {**RULE3, "accuracy_tier": tier}

    def choose(present: set, lfl, seg: str, cal: Calendar) -> dict:
        """present: the models with a backtest point in the segment; lfl(models) = P.like_for_like on the segment's
        points of those models, ({}, {}) when there is none (blocks.py computes it from its compact store)."""
        base = baseline_of(seg, cal)
        comb = combo_of.get(seg)
        if comb is None or comb not in models:
            return {"selected": base, "baseline": base, "combination": None, "reason": f"no combination for {seg}: baseline"}
        b = base if base in present else ("naive" if "naive" in present else None)
        _, pm = lfl([comb] + ([b] if b else []))
        if b and not _valid(pm.get(b, {})) and b != "naive" and "naive" in present:
            b = "naive"
            _, pm = lfl([comb, b])
        d = guard(pm.get(comb), pm.get(b) if b else None, b or base, comb)
        return {**d, "baseline": b or base, "combination": comb, "guard_comparable": pm}

    def select(g: pd.DataFrame, comp: dict, seg: str, cal: Calendar, sc: pd.DataFrame) -> dict:
        def lfl(ms):
            pair = g[g.model.isin(ms)]
            return P.like_for_like(pair, sc) if len(pair) else ({}, {})
        return choose(set(g.model), lfl, seg, cal)

    def clip(df: pd.DataFrame, nonneg: set) -> pd.DataFrame:
        if df.empty:
            return df
        m = df.model.isin(set(K.RULE3_COMBINATIONS)).to_numpy() & df.unique_id.isin(nonneg).to_numpy()
        if m.any():
            df = df.copy()
            df.loc[m, "yhat"] = np.maximum(df.loc[m, "yhat"].to_numpy(float), 0.0)
        return df

    return {"rule": rule, "schema": SCHEMA, "tier": tier, "select": select, "choose": choose, "clip": clip,
            "clipped": [m for m in K.RULE3_COMBINATIONS if m in models], "selection_name": "rule3_selection",
            "rule2_models": [m for m in models if m not in K.RULE3_COMBINATIONS and m not in ("ces", "ets_theta_ces")]}


def mean_of(parts: list[np.ndarray]) -> np.ndarray:
    """The combination arithmetic (for the hand-checked test): equal-weight mean, NaN where any member is missing."""
    a = np.vstack([np.asarray(p, dtype=float) for p in parts])
    return a.mean(axis=0)
