"""P14 (PROTOCOL.md §19) tests: the permuted SNAP control, category and store of a node, the regressor check, the
LightGBM frames and date features, the capacity cost (C = y costs nothing, capacity never negative, quantiles from
earlier windows only), the timing assertions, the resumable runner and the configs' origins."""
import json

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import datasets as D, harness, rq1_m5_snap_cost as S
from forecast_worker.tests.test_rq1_m5_levels import toy_calendar
from forecast_worker.experiments import rq1_m5_levels as L


def test_permuted_snap_keeps_each_months_count_and_moves_days():
    F = L.day_features(toy_calendar())
    P = S.permute_snap(F, 7)
    m = F.index.to_period("M")
    for st in S.STATES:
        assert (F.groupby(m)[f"snap_{st}"].sum() == P.groupby(m)[f"snap_{st}"].sum()).all()
        assert (F[f"snap_{st}"] != P[f"snap_{st}"]).any()
    assert (P.snap_n == P[["snap_CA", "snap_TX", "snap_WI"]].sum(axis=1)).all()
    assert (P.ev == F.ev).all()                                       # events untouched
    assert (S.permute_snap(F, 7) == P).all().all() and not (S.permute_snap(F, 8) == P).all().all()


def test_regressor_check_against_the_raw_calendar():
    cal = toy_calendar()
    F = {"real": L.day_features(cal)}
    F["perm"] = S.permute_snap(F["real"], 1)
    assert S.check_regressors(cal, F)["ok"]
    bad = cal.copy()
    bad.loc[bad.index[5], "snap_CA"] = 1 - bad.loc[bad.index[5], "snap_CA"]
    assert not S.check_regressors(bad, F)["ok"]


def test_category_and_store_of_a_node():
    assert S.category_of("store_department/CA_1/FOODS_3") == "FOODS"
    assert S.category_of("department/HOUSEHOLD_1") == "HOUSEHOLD"
    assert S.category_of("category/HOBBIES") == "HOBBIES" and S.category_of("state_category/TX/FOODS") == "FOODS"
    assert S.category_of("store/CA_1") is None
    assert S.store_of("store_category/WI_2/FOODS") == "WI_2" and S.store_of("state_category/TX/FOODS") is None


def test_lgbm_frames_carry_only_the_variants_columns():
    F = L.day_features(toy_calendar())
    P = S.permute_snap(F, 3)
    fr = pd.DataFrame({"unique_id": "store/CA_1", "ds": pd.date_range("2015-06-01", periods=20)})
    assert list(S.lgbm_frame(fr, F, F, False, False).columns) == ["unique_id", "ds"]
    s = S.lgbm_frame(fr, F, F, False, True)
    assert list(s.columns) == ["unique_id", "ds", "snap"] and (s.snap.to_numpy() == F.loc[fr.ds, "snap_CA"].to_numpy()).all()
    p = S.lgbm_frame(fr, F, P, False, True)
    assert (p.snap.to_numpy() == P.loc[fr.ds, "snap_CA"].to_numpy()).all()
    e = S.lgbm_frame(fr, F, F, True, False)
    assert "snap" not in e and set(L.TB.E_COLS) <= set(e.columns)
    assert S.DATE_FEATURES["d"] == ["dayofweek", "day", "month"] and "day" not in S.DATE_FEATURES[""]
    assert {k for k, v in S.LGBM_VARIANTS.items() if v[3] == "perm"} == {"Hd+S~perm"}


def _toy_fc(origins, h=28, methods=("m",), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for o in origins:
        for k in range(1, h + 1):
            y = 100 + rng.normal(0, 10)
            for me in methods:
                rows.append({"series": "store/CA_1", "level": "store", "category": None, "origin": o, "horizon": k,
                             "ds": o + pd.Timedelta(days=k), "method": me, "y": y, "yhat": 100.0})
    return pd.DataFrame(rows)


def test_capacity_cost_rules():
    origins = [pd.Timestamp("2015-01-04") + pd.Timedelta(days=28 * i) for i in range(6)]
    fc = _toy_fc(origins)
    C, chk = S.capacity_cost(fc, origins, 4, 28)
    assert chk["capacity_never_negative"] and chk["cost_of_C_equals_y_is_zero"]
    assert chk["min_errors_in_a_quantile_pool"] >= 4 * 7 and chk["points_without_quantile"] == 0
    assert sorted(C.origin.unique()) == origins[4:] and set(C.ratio) == set(S.COST_RATIOS)
    assert np.all(S.excess_cost([5, 5], [5, 5], 3.0) == 0)
    assert S.excess_cost([10.0], [4.0], 3.0)[0] == 6 and S.excess_cost([4.0], [10.0], 3.0)[0] == 18
    # the quantile at origin k does not change when the actuals of origin k and later are poisoned
    poisoned = fc.copy()
    poisoned.loc[poisoned.origin >= origins[4], "y"] = 1e9
    Cp, _ = S.capacity_cost(poisoned, origins, 4, 28)
    q4 = C[(C.origin == origins[4]) & (C.ratio == 1.0)]
    qp = Cp[(Cp.origin == origins[4]) & (Cp.ratio == 1.0)]
    assert q4.n_days.iloc[0] == 28 and qp.coverage.iloc[0] == 0.0       # same capacity, the poisoned y lies above it
    # coverage near the target for the median capacity on stationary errors
    assert 0.2 < C[C.ratio == 1.0].coverage.mean() < 0.8
    # a negative forecast gives capacity 0, never below
    neg = fc.copy()
    neg.loc[(neg.origin == origins[5]) & (neg.horizon == 1), "yhat"] = -5.0
    Cn, chk_n = S.capacity_cost(neg, origins, 4, 28)
    assert chk_n["capacity_never_negative"]


def test_capacity_refuses_overlapping_windows():
    origins = [pd.Timestamp("2015-01-04") + pd.Timedelta(days=14 * i) for i in range(6)]    # windows overlap the next origin
    with pytest.raises(SystemExit, match="timing"):
        S.capacity_cost(_toy_fc(origins), origins, 4, 28)


def test_timing_assertions_refuse_sales_after_the_origin():
    o = pd.Timestamp("2016-01-31")
    with pytest.raises(SystemExit, match="timing"):
        S.stat_task(("store/CA_1", o, o + pd.Timedelta(days=1), np.arange(100.0), {}, 28))
    train = pd.DataFrame({"unique_id": "a", "ds": pd.date_range(end=o + pd.Timedelta(days=1), periods=50), "y": 1.0})
    with pytest.raises(SystemExit, match="timing"):
        S.lgbm_task(("store", o, "H", train, train.iloc[:0], [], {"hmax": 28, "lgbm_grid": {"inner_windows": 3, "inner_step": 7}},
                     None, S.DATE_FEATURES[""]))


def _double(x):
    return {"value": 2 * x, "seconds": 0.0}


def test_runner_saves_each_task_and_resumes_without_refitting(tmp_path):
    keys = [f"k{i}" for i in range(5)]
    log = tmp_path / "logs" / "x.log"
    prog = S.Progress(log, 5, 0)
    res = S.run_tasks(((k, _double, i) for i, k in enumerate(keys)), keys, tmp_path / "p", prog, 2)
    assert [res[k]["value"] for k in keys] == [0, 2, 4, 6, 8]
    lines = log.read_text().splitlines()
    assert sum(" done " in ln for ln in lines) == 5
    calls = []

    def gen():
        for i, k in enumerate(keys + ["k5"]):
            calls.append(k)
            yield k, _double, i
    prog2 = S.Progress(log, 6, 5)
    res2 = S.run_tasks(gen(), keys + ["k5"], tmp_path / "p", prog2, 2)
    assert res2["k5"]["value"] == 10 and prog2.new == 1                # only the new task was run
    assert "already saved (resumed)" in log.read_text()


def test_the_configs_origins():
    from forecast_worker.calendar import CALENDARS
    spec = D.resolve("m5_levels")
    for name, n in (("rq1_m5_snap_cost.json", 17), ("rq1_m5_snap_cost_small.json", 6)):
        r = harness.resolve_config(harness.load_config(D.REPO / "forecast_worker/experiments/configs" / name))
        cal = CALENDARS[r["frequency"]]
        o = harness.place_origins(r, cal, pd.Timestamp(spec.reserved_start) - cal.step)
        assert len(o) == n and str((o[-1] + pd.Timedelta(days=28)).date()) == "2016-05-22"
        assert all((b - a).days == 28 for a, b in zip(o, o[1:])) and r["params"]["n_warmup"] == 4
    full = json.loads((D.REPO / "forecast_worker/experiments/configs/rq1_m5_snap_cost.json").read_text())
    assert full["params"]["levels"] == S.LEVELS and "stores" not in full["params"]


def test_verdict_needs_interval_holm_and_control():
    base = {"reading": "A", "set": "all_scored", "a": "arimax_s", "b": "arima", "level": "store_category", "category": "FOODS",
            "ratio": float("nan"), "weighting": "unweighted", "pct": -0.1, "ci_lo": -0.15, "ci_hi": -0.05, "dm_p_holm": 0.01,
            "control": "arimax_s~perm", "control_pct": 0.0}
    v = S.verdicts(pd.DataFrame([base, {**base, "dm_p_holm": 0.2}, {**base, "control_pct": -0.2}, {**base, "ci_hi": 0.01},
                                 {**base, "control": None, "control_pct": float("nan")}]))
    assert [x["gain"] for x in v] == [True, False, False, False, None]
