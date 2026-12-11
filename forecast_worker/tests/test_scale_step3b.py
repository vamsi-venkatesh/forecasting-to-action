"""Scale path step 3b: scale-rule-3 (fixed combinations per demand class, guard), default-rule selection, CES refit."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from forecast_worker import scale
from forecast_worker.calendar import WEEKLY
from forecast_worker.scale import candidates as K
from forecast_worker.scale import pipeline as P
from forecast_worker.scale import rule3 as R3
from forecast_worker.scale.roll import NO_FORWARD, Roller

from .test_scale_path import ANSWERS, NOW
from .test_scale_step3a import END, _hashes, _mix_frame, _panel, _write

PARAMS3 = {"frequency": "weekly", "answers": ANSWERS, "scale_rule": "scale-rule-3"}


def _with_zero_series(df: pd.DataFrame) -> pd.DataFrame:
    z = df[df.series_id == "S000"].copy()
    z["series_id"], z["qty"] = "Z999", 0.0
    return pd.concat([df, z], ignore_index=True)


@pytest.fixture(scope="module")
def run3(tmp_path_factory):
    base = tmp_path_factory.mktemp("r3")
    data = _write(base / "in", _with_zero_series(_mix_frame()))
    out = base / "out"; out.mkdir()
    res = scale.evaluate(data, out, PARAMS3, now=NOW)
    return data, out, res


# ---------------------------------------------------------------- arithmetic
def test_combination_is_the_equal_weight_mean_where_every_member_forecast():
    row = lambda m, u, k, v: {"model": m, "unique_id": u, "origin": pd.Timestamp("2026-01-05"), "ds": pd.Timestamp("2026-01-12") + pd.Timedelta(weeks=k),
                              "horizon": k + 1, "yhat": v}
    fc = pd.DataFrame([row("ets", "A", 0, 1.0), row("theta", "A", 0, 2.0), row("lgbm_global", "A", 0, 6.0),
                       row("ets", "A", 1, 4.0), row("theta", "A", 1, 5.0),                       # lgbm missing at h2
                       row("tsb", "B", 0, 0.5), row("imapa", "B", 0, 0.25), row("lgbm_global", "B", 0, 0.75)])
    out = P.combine(fc, ["r3_fast", "r3_slow"])
    fast, slow = out[out.model == "r3_fast"], out[out.model == "r3_slow"]
    assert fast.yhat.tolist() == [3.0] and fast.horizon.tolist() == [1]       # (1 + 2 + 6) / 3; no point without every member
    assert slow.yhat.tolist() == [0.5]                                       # (0.5 + 0.25 + 0.75) / 3
    assert R3.mean_of([[1, 4], [2, 5], [6, 9]]).tolist() == [3.0, 6.0]
    assert K.COMBINATIONS["r3_fast"] == ("ets", "theta", "lgbm_global") and K.COMBINATIONS["r3_slow"] == ("tsb", "imapa", "lgbm_global")


def test_combination_point_is_clipped_at_zero_for_non_negative_series_only():
    sp = R3.spec("standard", K.default_models_rule3(WEEKLY))
    df = pd.DataFrame({"model": ["r3_fast", "r3_fast", "ets", "r3_slow"], "unique_id": ["A", "N", "A", "A"], "yhat": [-1.0, -1.0, -2.0, -0.5]})
    c = sp["clip"](df, {"A"})
    assert c.yhat.tolist() == [0.0, -1.0, -2.0, 0.0]                         # members and series with negatives untouched


# ---------------------------------------------------------------- guard
def test_guard_keeps_the_combination_unless_it_is_more_than_2_percent_worse():
    b = {"rmsse": 1.0}
    assert R3.GUARD == 0.02
    assert R3.guard({"rmsse": 1.019}, b, "base", "comb")["selected"] == "comb"
    assert R3.guard({"rmsse": 1.02}, b, "base", "comb")["selected"] == "comb"      # exactly at the guard: combination
    assert R3.guard({"rmsse": 1.021}, b, "base", "comb")["selected"] == "base"
    assert R3.guard({"rmsse": 0.5}, b, "base", "comb")["selected"] == "comb"
    assert R3.guard({"rmsse": None}, b, "base", "comb")["selected"] == "base"
    assert R3.guard({"rmsse": 0.9}, {"rmsse": None}, "base", "comb")["selected"] == "comb"
    # the 3a backtest numbers (development evidence, docs/forecast/scale-bench/results_3b.json guard_check_3a): the best
    # slow-class members sat at -4.38 % .. +0.64 % of the moving average; none of them would be blocked by the guard
    for pct in (-4.38, -2.94, 0.33, 0.64):
        assert R3.guard({"rmsse": 1 + pct / 100}, b, "base", "comb")["selected"] == "comb"


# ---------------------------------------------------------------- routing, frozen record, issue
def test_class_routing_and_shadows(run3):
    data, out, res = run3
    frozen = json.loads((out / "selection_frozen.json").read_text())
    assert frozen["rule"]["id"] == "scale-rule-3" and frozen["accuracy_tier"] == "standard"
    seg = frozen["segments"]
    for s, v in seg.items():
        if s in ("smooth", "erratic"):
            assert v["combination"] == "r3_fast"
        elif s in ("intermittent", "lumpy"):
            assert v["combination"] == "r3_slow"
        else:
            assert v["combination"] is None and v["selected"] == "moving_average_13"
        assert v["selected"] in (v["combination"], v["baseline"])
    assert "no_demand" in seg and seg["no_demand"]["series"] == 1
    assert frozen["rule1_shadow"]["rule"] == "scale-rule-1" and frozen["rule2_shadow"]["rule"] == "scale-rule-2"
    iss = pd.read_csv(out / "issued_forecast.csv")
    assert (iss.model == iss.demand_class.map(frozen["selected_by_segment"])).all()
    rep = json.loads((out / "evaluation_report.json").read_text())
    overall = rep["holdout"]["overall"]["comparable"]
    assert {"rule1_selection", "rule2_selection", "rule3_selection", "ets", "theta", "lgbm_global", "r3_fast"} <= set(overall)


def test_rule3_forecasts_and_ranges_are_non_negative(run3):
    data, out, res = run3
    iss = pd.read_csv(out / "issued_forecast.csv")
    assert (iss.forecast >= 0).all()
    for c in ("lo", "lo_50", "lo_90"):
        assert (iss[c].dropna() >= 0).all()
    fc = pd.read_csv(out / "evaluation_forecasts.csv")
    r3 = fc[fc.model.isin(K.RULE3_COMBINATIONS)]
    assert len(r3) and (r3.yhat >= 0).all() and (r3.lo_80.dropna() >= 0).all()


def test_rule2_shadow_equals_a_rule2_run(run3, tmp_path):
    data, out, res = run3
    o2 = tmp_path / "r2"; o2.mkdir()
    scale.evaluate(data, o2, {**PARAMS3, "scale_rule": "scale-rule-2"}, now=NOW)
    f2 = json.loads((o2 / "selection_frozen.json").read_text())
    f3 = json.loads((out / "selection_frozen.json").read_text())
    assert f3["rule2_shadow"]["selected_by_segment"] == f2["selected_by_segment"]
    assert f3["rule1_shadow"]["selected"] == f2["rule1_shadow"]["selected"]


def test_rule3_bytes_do_not_depend_on_workers_and_standalone_issue_reproduces(run3, tmp_path):
    data, out, res = run3
    o2 = tmp_path / "w3"; o2.mkdir()
    scale.evaluate(data, o2, {**PARAMS3, "workers": 3}, now=NOW)
    assert _hashes(o2) == _hashes(out)
    d2 = tmp_path / "issue_in"; d2.mkdir()
    (d2 / "sales_weekly.csv").write_bytes((data / "sales_weekly.csv").read_bytes())
    (d2 / "scale_issue_calibration.json").write_bytes((out / "scale_issue_calibration.json").read_bytes())
    o3 = tmp_path / "issue_out"; o3.mkdir()
    r = scale.issue(d2, o3, {**PARAMS3, "issued_at": NOW.isoformat()})
    assert r["summary"]["rule"] == "scale-rule-3"
    assert (o3 / "issued_forecast.csv").read_bytes() == (out / "issued_forecast.csv").read_bytes()


def test_global_lightgbm_trains_with_one_thread_whatever_the_worker_count(run3, tmp_path, monkeypatch):
    """Regression (SCALE_PATH 8.4, worker-count identity): LightGBM is reproducible only for a FIXED thread count. The
    scale path used n_jobs = workers, and at 10,000 series (from 4,000 up) 1 vs 6 threads changed 1,005 of 320,000
    backtest forecasts in the last bits (max relative 4.0e-16), which moved 19 of 40,000 issue radii. Too small a panel
    to show the bits here, so this checks the cause directly: every LightGBM model of a 2-worker run gets n_jobs = 1,
    and the run's files are the 1-worker run's bytes."""
    import lightgbm as lgb
    seen = []

    class Spy(lgb.LGBMRegressor):
        def __init__(self, **kw):
            seen.append(kw.get("n_jobs"))
            super().__init__(**kw)

    monkeypatch.setattr(lgb, "LGBMRegressor", Spy)
    data, out, _ = run3
    o2 = tmp_path / "w2"; o2.mkdir()
    scale.evaluate(data, o2, {**PARAMS3, "workers": 2}, now=NOW)
    assert seen and set(seen) == {1}
    assert json.loads((o2 / "scale_timing.json").read_text())["execution"]["lgbm_threads"] == 1
    assert _hashes(o2) == _hashes(out)


def test_default_rule_files_are_bit_identical_for_1_vs_4_workers_with_several_chunks_per_worker(tmp_path):
    """Every result file (all but scale_timing.json, the run metadata) of the DEFAULT rule, byte for byte: 1 worker with
    the default chunk size (one chunk) against 4 workers with chunks of 3 series (14 chunks, 3-4 per worker), and
    1 worker with the same small chunks. Full-precision files included (scale_issue_calibration.json, issued_forecast.csv).
    Measured status at scale: SCALE_PATH.md 8.4 (a 1 vs 6 worker pair at 10,000 series differed at issue calibration in the
    last bits: LightGBM's thread count, fixed at 1 since; see the test above)."""
    data = _write(tmp_path / "in", _with_zero_series(_mix_frame(n=40)))
    plain = {"frequency": "weekly", "answers": ANSWERS}                       # default rule
    outs = {}
    for name, extra in {"w1": {}, "w1c3": {"scale_chunk_size": 3}, "w4c3": {"workers": 4, "scale_chunk_size": 3}}.items():
        outs[name] = tmp_path / name; outs[name].mkdir()
        res = scale.evaluate(data, outs[name], {**plain, **extra}, now=NOW)
        assert res["summary"]["rule"] == P.DEFAULT_RULE
    ex = json.loads((outs["w4c3"] / "scale_timing.json").read_text())["execution"]
    assert ex["workers"] == 4 and ex["chunks"] == 14
    ref = _hashes(outs["w1"])
    assert set(ref) >= {"scale_issue_calibration.json", "issued_forecast.csv", "evaluation_forecasts.csv", "prequential_ranges.csv"}
    assert _hashes(outs["w1c3"]) == ref and _hashes(outs["w4c3"]) == ref


# ---------------------------------------------------------------- defaults and options
def test_default_rule_is_rule3_and_tier_is_validated(tmp_path):
    assert P.rule_of({}) == "scale-rule-3" == P.DEFAULT_RULE and P.rule_of({"scale_rule": "scale-rule-1"}) == "scale-rule-1"
    assert R3.tier_of({}) == "standard"
    data = _write(tmp_path / "in")
    with pytest.raises(SystemExit):
        scale.evaluate(data, tmp_path, {**PARAMS3, "scale_accuracy_tier": "gold"}, now=NOW)
    assert "ces" not in K.default_models_rule3(WEEKLY) and {"ces", "r3_fast_ces"} <= set(K.default_models_rule3(WEEKLY, "ces"))


def test_ces_is_re_estimated_at_every_origin():
    assert "ces" in NO_FORWARD
    p = _panel(_mix_frame(n=2, weeks=130))
    p.segment = np.array(["smooth", "smooth"], dtype=object)
    ro = Roller(p, range(2), WEEKLY, 1, 4, {"ets_search": "restricted", "context": None})
    origins = [pd.Timestamp(END - pd.Timedelta(weeks=12 - k)) for k in range(3)]
    out, sk = ro.roll(["ces"], origins, {0}, {})
    assert ro.fits == 2 * 3 and len(out["yhat"]) == 2 * 3 * 4 and not sk
