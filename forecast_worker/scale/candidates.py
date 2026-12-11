"""Candidate registry of the scale path. A candidate maps (calendar, history length at the origin, options) to a
StatsForecast model with a stable spec key, or to None with the reason it is skipped. Steps 2-3 add intermittent models
and a global LightGBM here; combinations of fitted candidates are listed in COMBINATIONS.

Differences from the default path (evaluate._forecast_at) are deliberate and recorded in docs/forecast/SCALE_PATH.md:
no AutoCES (13-58 series/s even point only, SCALE_RESEARCH §3.1), the combination is ETS + Theta under its own name
(never the thesis `combo`), and the AutoETS search can be restricted (option ets_search).
"""
from __future__ import annotations

from typing import Callable

from ..calendar import Calendar

# ets_search: "full" = AutoETS default search (error, trend, season all chosen by AICc, as the default path);
# "restricted" = additive error only, trend searched (N / A / Ad), season as the default path (scale default, measured
# in docs/forecast/scale-bench/ets_search.json).
ETS_MODELS = {"full": {False: "ZZZ", True: "ZZZ"}, "restricted": {False: "AZN", True: "AZA"}}


def _naive(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import Naive
    return ("naive",), Naive()


def _snaive(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import SeasonalNaive
    if n < cal.min_seasonal:
        return None, f"fewer than {cal.min_seasonal} {cal.unit}s of history at this origin"
    return ("snaive", cal.season), SeasonalNaive(season_length=cal.season)


def _ets(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import AutoETS
    seasonal = cal.name == "monthly" and n >= cal.min_seasonal      # as the default path: weekly/daily ETS non-seasonal
    spec = ETS_MODELS[opts.get("ets_search", "restricted")][seasonal]
    season = cal.season if seasonal else 1
    return ("ets", season, spec), AutoETS(season_length=season, model=spec)


def _theta(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import AutoTheta
    season = cal.season if n >= cal.min_seasonal else 1
    return ("theta", season), AutoTheta(season_length=season)


# ---- step 3a: intermittent-demand candidates (StatsForecast; point forecasts are rates per period). They have no
# `forward` in StatsForecast 2.1.1, so roll.Roller re-estimates them at every origin (about 0.01-0.03 ms per fit).
TSB_ALPHAS = (0.2, 0.2)                 # alpha_d, alpha_p as the StatsForecast intermittent tutorial; not tuned here
MA_WINDOW = {"weekly": 13, "daily": 28, "monthly": 12}   # slow-segment baseline window (a quarter / four weeks / a year)


def _croston_sba(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import CrostonSBA
    return ("croston_sba",), CrostonSBA()


def _tsb(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import TSB
    return ("tsb",) + TSB_ALPHAS, TSB(alpha_d=TSB_ALPHAS[0], alpha_p=TSB_ALPHAS[1])


def _adida(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import ADIDA
    return ("adida",), ADIDA()


def _imapa(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import IMAPA
    return ("imapa",), IMAPA()


def moving_average(cal: Calendar) -> str:
    return f"moving_average_{MA_WINDOW[cal.name]}"


def _ma(cal: Calendar, n: int, opts: dict):
    from statsforecast.models import WindowAverage
    w = MA_WINDOW[cal.name]
    if n < w:
        return None, f"fewer than {w} {cal.unit}s of history at this origin"
    return ("moving_average", w), WindowAverage(window_size=w)


def _ces(cal: Calendar, n: int, opts: dict):
    """AutoCES, point only (step 3b: diagnosis, and scale-rule-3's optional accuracy_tier "ces"). Seasonal as the default
    path's _forecast_at: season length where two full seasons exist, else 1. Slow: about 58 series/s (SCALE_RESEARCH §3.1)."""
    from statsforecast.models import AutoCES
    season = cal.season if n >= cal.min_seasonal else 1
    return ("ces", season), AutoCES(season_length=season)


INTERMITTENT = ("croston_sba", "tsb", "adida", "imapa")
GLOBAL = ("lgbm_global",)               # fitted across all series at once (scale/globalml.py), not per series


def registry(cal: Calendar) -> dict[str, Callable]:
    return {"naive": _naive, cal.seasonal_model: _snaive, "ets": _ets, "theta": _theta,
            "croston_sba": _croston_sba, "tsb": _tsb, "adida": _adida, "imapa": _imapa, moving_average(cal): _ma, "ces": _ces}


def slow_only(cal: Calendar) -> set[str]:
    """Candidates fitted only for the slow classes (scale_intermittent_classes) under scale-rule-2."""
    return set(INTERMITTENT) | {moving_average(cal)}


def default_models_rule2(cal: Calendar) -> list[str]:
    return default_models(cal) + [moving_average(cal), *INTERMITTENT, *GLOBAL]


COMBINATIONS = {"ets_theta": ("ets", "theta"),       # equal-weight mean; NOT the thesis `combo` (ETS + Theta + CES)
                # step 3b, scale-rule-3 (rule3.py): fixed equal-weight combinations per demand class
                "r3_fast": ("ets", "theta", "lgbm_global"),             # smooth, erratic
                "r3_fast_ces": ("ets", "theta", "ces", "lgbm_global"),  # smooth, erratic under accuracy_tier "ces"
                "r3_slow": ("tsb", "imapa", "lgbm_global"),             # intermittent, lumpy
                # diagnosis only (SCALE_PATH §8.1): the scale path's analogue of the default path's `combo`
                "ets_theta_ces": ("ets", "theta", "ces")}
RULE3_COMBINATIONS = ("r3_fast", "r3_fast_ces", "r3_slow")


def default_models_rule3(cal: Calendar, tier: str = "standard") -> list[str]:
    """Every scale-rule-2 candidate (so the rule-1 and rule-2 choices are computed in the same run, on the same points)
    plus rule 3's combinations; accuracy_tier "ces" adds AutoCES and its combination."""
    extra = ["r3_fast", "r3_slow"] + (["ces", "r3_fast_ces"] if tier == "ces" else [])
    return default_models_rule2(cal) + extra


def baselines(cal: Calendar) -> set[str]:          # scale-rule-1
    return {"naive", cal.seasonal_model}


def default_models(cal: Calendar) -> list[str]:
    return ["naive", cal.seasonal_model, "ets", "theta", "ets_theta"]


def parts(models) -> list[str]:
    """Fitted candidates needed for `models` (combinations expanded), in a stable order."""
    need = set()
    for m in models:
        need |= set(COMBINATIONS.get(m, (m,)))
    return sorted(need)
