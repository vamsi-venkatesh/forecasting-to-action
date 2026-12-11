"""P5a item D: LightGBM settings by time-ordered inner validation (thesis RQ2 §3), recorded in the run's evidence,
with a switch to the old fixed settings; the seasonal MASE is an ADDITIONAL field; old runs (no lgbm_settings.json)
still issue with the fixed settings. Runs in the forecasting environment."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("mlforecast")

from forecast_worker import evaluate as E                 # noqa: E402
from forecast_worker.calendar import WEEKLY                # noqa: E402
from forecast_worker.fixtures.nordwerk import build        # noqa: E402

ANSWERS = {"quantity_columns": {"qty": "net_units", "quantity": "net_units"}, "missing_weeks": "missing"}


def _panel(n_series=3, n=160, seed=0):
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2022-01-03", periods=n, freq="W-MON")
    rows = []
    for i in range(n_series):
        y = 50 + 10 * np.sin(np.arange(n) * 2 * np.pi / 52) + rng.normal(0, 2, n) + i * 5
        rows += [{"unique_id": f"s{i}", "ds": d, "y": float(v), "available_at": pd.Timestamp(d, tz="UTC")} for d, v in zip(ds, y)]
    return pd.DataFrame(rows)


def test_inner_validation_sees_only_data_up_to_its_origin_and_records_every_score():
    p = _panel()
    origin = p.ds.sort_values().unique()[120]
    r = E.tune_lgbm(p, pd.Timestamp(origin), 4, 0, WEEKLY, {"lgbm_tuning_budget_seconds": 600})
    assert r["method"] == "inner_validation" and r["evaluated"] == r["grid_size"] == len(E._grid(WEEKLY, False))
    assert pd.Timestamp(r["audit"]["max_validation_ds"]) <= pd.Timestamp(origin)       # no fold beyond the origin
    scored = [s for s in r["inner_scores"] if s["inner_mase"] is not None]
    best = min(scored, key=lambda s: s["inner_mase"])
    assert (r["chosen"]["transform"], r["chosen"]["params"]) == (best["transform"], best["params"])
    assert r["inner_scores"][0]["transform"] == "none" and r["inner_scores"][0]["params"] == "product"   # fixed first


def test_the_time_budget_stops_the_grid_but_the_fixed_setting_is_always_scored():
    p = _panel()
    ticks = iter(range(0, 10_000, 100))                     # every clock read advances 100 s
    r = E.tune_lgbm(p, pd.Timestamp(p.ds.sort_values().unique()[120]), 4, 0, WEEKLY,
                    {"lgbm_tuning_budget_seconds": 1}, clock=lambda: next(ticks))
    assert r["evaluated"] == 1 and r["settings"] is None and "time budget" in r["reason"]


def test_fixed_switch_and_too_short_history_keep_the_old_settings():
    p = _panel(n=20)
    f = E.tune_lgbm(p, pd.Timestamp(p.ds.max()), 4, 0, WEEKLY, {"lgbm_tuning": "fixed"})
    assert f["method"] == "fixed" and f["settings"] is None and f["lgbm_params"] == E.LGBM_PARAMS
    short = E.tune_lgbm(p, pd.Timestamp(p.ds.max()), 4, 0, WEEKLY, {})
    assert short["method"] == "fixed" and "inner validation needs" in short["reason"]
    with pytest.raises(SystemExit):
        E.tune_lgbm(p, pd.Timestamp(p.ds.max()), 4, 0, WEEKLY, {"lgbm_tuning": "grid"})


def test_seasonal_mase_is_an_additional_field_with_a_scale_per_origin():
    df = pd.DataFrame({"unique_id": ["a", "a"], "y": [10.0, 12.0], "yhat": [11.0, 10.0], "lo": np.nan, "hi": np.nan,
                       "s_m": [2.0, 4.0]})
    m = E._metrics(df, {"a": 1.0})
    assert m["mase"] == 1.5 and m["mase_seasonal"] == round((1 / 2 + 2 / 4) / 2, 4)
    assert "mase_seasonal" not in E._metrics(df.drop(columns="s_m"), {"a": 1.0})     # old frames: old fields only
    p = _panel(n_series=1, n=120)
    o = pd.Timestamp(p.ds.sort_values().unique()[110])
    sc = E.origin_scales(p, pd.DataFrame({"unique_id": ["s0"], "origin": [o]}), WEEKLY, 0)
    y = p[p.ds <= o].y.to_numpy()
    assert math.isclose(sc.iloc[0], float(np.mean(np.abs(y[52:] - y[:-52]))))


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    d = tmp_path_factory.mktemp("nw")
    build(d)
    out = tmp_path_factory.mktemp("ev")
    return d, out, E.evaluate(d, out, {"answers": ANSWERS, "lgbm_tuning_budget_seconds": 30})


def test_the_run_records_the_chosen_settings_and_the_inner_scores(evaluated):
    d, out, res = evaluated
    receipt = json.loads((out / "lgbm_settings.json").read_text())
    assert "lgbm_settings.json" in res["outputs"] and receipt["receipt"]["method"] in ("inner_validation", "fixed")
    frozen = json.loads((out / "selection_frozen.json").read_text())
    assert frozen["lgbm_tuning"]["chosen"] == receipt["receipt"]["chosen"] and "seconds" not in frozen["lgbm_tuning"]
    assert frozen["lgbm_params"] == receipt["receipt"]["lgbm_params"]
    rep = json.loads((out / "evaluation_report.json").read_text())
    assert rep["selection"]["lgbm_tuning"]["inner_scores"] == receipt["receipt"]["inner_scores"]
    for m in rep["cross_validation"]["comparable"].values():
        assert "mase" in m and "mase_seasonal" in m                                   # old field kept, new one added
    assert res["summary"]["lgbm_tuning"]["method"] == receipt["receipt"]["method"]
