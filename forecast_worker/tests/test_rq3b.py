"""P3b kinds: window placement, one item set, stated-input rules by hand, no information from after a window,
determinism of the window simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecast_worker.calendar import CALENDARS
from forecast_worker.experiments import rq3, rq3b
from forecast_worker.experiments import simulate as S


def test_windows_do_not_overlap_and_the_last_is_the_harness_origins():
    o = list(pd.date_range("2016-02-15", periods=12, freq="7D"))
    w = rq3b.dev_windows(o, 4, 105, 7, 20)
    assert w[-1] == o and len(w) == 4 and all(len(x) == 12 for x in w)
    # each window: simulated days [first origin, last origin + R - 1], look-ahead targets up to last origin + Hmax;
    # the next window's first simulated day comes after all of them, and weekdays are kept
    for a, b in zip(w, w[1:]):
        assert a[-1] + pd.Timedelta(days=20) < b[0] and (b[0] - a[0]).days == 105 and b[0].dayofweek == a[0].dayofweek
    with pytest.raises(SystemExit, match="overlap"):
        rq3b.dev_windows(o, 2, 98, 7, 20)                    # 98 < 84 + 20
    with pytest.raises(SystemExit, match="multiple"):
        rq3b.dev_windows(o, 2, 106, 7, 20)


def test_one_item_set_drawn_for_the_earliest_window():
    days = pd.date_range("2014-01-01", "2016-06-01", freq="D")
    rows = []
    for i, first in enumerate(["2014-01-01", "2014-01-01", "2015-01-01", "2014-02-01", "2014-03-01"]):
        d = days[days >= first]
        rows.append(pd.DataFrame({"unique_id": f"s{i}", "ds": d, "y": 1.0}))
    nodes = pd.concat(rows)
    o = list(pd.date_range("2016-02-15", periods=2, freq="7D"))
    w = rq3b.dev_windows(o, 2, 105, 7, 20)
    P = {"pool": 5, "train_days": 600, "n_series": 10}
    ids, n_el = rq3b.common_ids(nodes, w, P, 20, 1)
    # earliest start = 2015-11-02 - 24 - 600 days = 2014-02-16: s0, s1, s3 sell before it; s2 (2015) and s4 (March) do not
    assert rq3b.train_start(w[0][0], 20, 5, 600) == pd.Timestamp("2014-02-16")
    assert ids == ["s0", "s1", "s3"] and n_el == 3


def _F(seed=0, n=3, T_all=200, off=120, T=28, hmax=20):
    rng = np.random.default_rng(seed)
    Y = rng.poisson(4.0, size=(n, T_all)).astype(float)
    fc = {"src": {off + t: {"path": rng.uniform(2, 6, size=(n, hmax)), "errors": rng.normal(0, 2, size=(15, n, hmax))}
                  for t in range(0, T, 7)}}
    return {"Y": Y, "off": off, "T": T, "hmax": hmax, "lag": 1, "sources": ["src"], "fc_records": fc}


P_SIM = {"holding_cost": 1.0, "order_cost": 5.0, "review_period": 7, "safety_k": 1.0, "n_boot": 50}


def test_capacity_rule_by_hand():
    F = _F()
    F["Y"][:, F["off"] - 27: F["off"] + 1] = np.array([[1.0], [2.0], [3.5]])        # 28-day means 1, 2, 3.5 -> D = 6.5
    lv = rq3b.capacity_levels(F, {"levels": [2.0, 1.25], "overtime_fraction": 0.5, "overtime_cost": 2.0})
    assert [(x["D_units_per_day"], x["receive_capacity"], x["overtime_capacity"]) for x in lv] == [(6.5, 13.0, 6.0), (6.5, 8.0, 4.0)]


def test_constraint_rule_by_hand():
    F = _F()
    F["Y"][:, F["off"] - 27: F["off"] + 1] = np.array([[0.1], [1.0], [2.6]])        # packs max(1, round(3 mu)) = 1, 3, 8
    ref = S.Result(params={}, costs={}, cycle_costs=np.zeros((1, 3)), demand=np.zeros(3), filled=None, short=None, lost=None,
                   received=None, ordered=None, on_hand_end=None, backlog_end=None, pipeline_end=None, avg_inventory=None,
                   cycle_service=None, violations={}, cuts={},
                   decisions=[(0, np.array([1.0, 2, 3])), (7, np.array([0.0, 0, 0])), (14, np.array([5.0, 5, 5])), (21, np.array([2.0, 2, 3]))],
                   review_gross=np.array([40.0, 10.0, 30.0, 20.0]))
    v = rq3b.constraint_values(F, {"fixed_rule": ref}, P_SIM, {"pack_days": 3, "moq_packs": 2, "budget_quantile": 0.5,
                                                                "storage_quantile": 0.5, "expedite_lead_time": 2, "expedite_premium": 2.0})
    # order totals 6, 0, 15, 7 -> inverted-cdf median 6; gross 40, 10, 30, 20 -> 20
    assert v["pack_size"] == (1, 3, 8) and v["min_order"] == (2, 6, 16)
    assert v["budget_per_review"] == 6.0 and v["storage_capacity"] == 20.0 and v["expedite_lead_time"] == 2


def test_window_simulation_is_deterministic_and_reads_nothing_after_its_look_ahead():
    F = _F(1)
    prm = rq3b.params(P_SIM, 10, 7)
    a = rq3b.run_window(F, prm, P_SIM)
    b = rq3b.run_window(F, prm, P_SIM)
    for k in a:
        assert a[k].total().tobytes() == b[k].total().tobytes() and a[k].cycle_costs.tobytes() == b[k].cycle_costs.tobytes()
    # demand after the window's last look-ahead target (off + T + Hmax) changes nothing, for any policy
    G = dict(F, Y=F["Y"].copy())
    G["Y"][:, F["off"] + F["T"] + F["hmax"]:] += 1000.0
    c = rq3b.run_window(G, prm, P_SIM)
    assert all(np.array_equal(a[k].total(), c[k].total()) for k in a)
    # demand after the simulated days but inside the look-ahead: only the oracle (which reads the future) may change
    H = dict(F, Y=F["Y"].copy())
    H["Y"][:, F["off"] + F["T"]: F["off"] + F["T"] + F["hmax"]] += 1000.0
    d = rq3b.run_window(H, prm, P_SIM)
    # (its last order arrives after the simulated days, so its orders change, not necessarily its cost)
    assert not np.array_equal(a["oracle_perfect_foresight"].ordered, d["oracle_perfect_foresight"].ordered)
    assert all(np.array_equal(a[k].total(), d[k].total()) and np.array_equal(a[k].ordered, d[k].ordered)
               for k in a if k != "oracle_perfect_foresight")
    assert max(r.conservation_error for r in a.values()) == 0.0


def test_expediting_is_applied_to_every_deployable_policy_but_never_the_oracle():
    F = _F(2)
    prm = rq3b.params(P_SIM, 10, 7, expedite_lead_time=2, expedite_premium=2.0)
    runs = rq3b.run_window(F, prm, P_SIM, expedite=True)
    assert all(r.cuts["expedited"] >= 0 for r in runs.values()) and runs["oracle_perfect_foresight"].cuts["expedited"] == 0
    assert sum(r.cuts["expedited"] for k, r in runs.items() if k != "oracle_perfect_foresight") > 0


def test_pooled_comparison_stacks_windows_and_totals_match():
    F1, F2 = _F(3), _F(4)
    prm = rq3b.params(P_SIM, 10, 7)
    w = [rq3b.run_window(F1, prm, P_SIM), rq3b.run_window(F2, prm, P_SIM)]
    c = rq3b.pooled_comparisons(w, [("point|src", "fixed_rule")], P_SIM, 0, {"family": "t"})
    want = sum(r["point|src"].total().sum() - r["fixed_rule"].total().sum() for r in w)
    assert c.total_diff.iloc[0] == pytest.approx(want) and c.origins.iloc[0] == 8 and c.series.iloc[0] == 3
    assert c.mean_diff.iloc[0] * c.n.iloc[0] == pytest.approx(want)


def test_build_forecasts_reads_no_data_after_the_window():
    """Window-level no-future check: every forecast and error path of a window is identical whether or not the data
    after its last target (last origin + Hmax) exist."""
    rng = np.random.default_rng(8)
    days = pd.date_range("2015-01-01", "2015-12-31", freq="D")
    nodes = pd.concat([pd.DataFrame({"unique_id": f"s{i}", "ds": days, "y": rng.poisson(3 + i, len(days)).astype(float)}) for i in range(3)])
    P = {"review_period": 7, "pool": 5, "data_lag_periods": 1, "train_days": 120, "n_series": 3, "n_jobs": 1,
         "base": {"lead_time": 3, "shortage_to_holding": 10},
         "lgbm_grid": {"lag_sets": {"a": [1, 7]}, "transforms": ["none"], "param_sets": {"s": {"num_leaves": 4, "n_estimators": 20}},
                       "inner_windows": 2, "inner_step": 7}}
    resolved = {"params": P, "horizons": [10], "seed": 1}
    origins = list(pd.date_range("2015-08-03", periods=2, freq="7D"))
    end = origins[-1] + pd.Timedelta(days=10)
    cal = CALENDARS["daily"]
    a = rq3.build_forecasts(resolved, P, cal, nodes, origins, ids=["s0", "s1", "s2"])
    b = rq3.build_forecasts(resolved, P, cal, nodes[nodes.ds <= end], origins, ids=["s0", "s1", "s2"])
    for s in a["sources"]:
        for o in a["fc_records"][s]:
            np.testing.assert_array_equal(a["fc_records"][s][o]["path"], b["fc_records"][s][o]["path"])
            np.testing.assert_array_equal(a["fc_records"][s][o]["errors"], b["fc_records"][s][o]["errors"])


def test_chronos_source_gets_only_context_up_to_each_cutoff(monkeypatch):
    from forecast_worker.experiments import rq2
    seen = []

    def fake(name, train, ids, steps, context, cal):
        seen.append(train.ds.max())
        last = train.ds.max()
        return pd.concat([pd.DataFrame({"unique_id": s, "ds": pd.date_range(last, periods=steps + 1, freq="D")[1:],
                                        "yhat": float(train[train.unique_id == s].y.iloc[-context:].mean())}) for s in ids])
    monkeypatch.setattr(rq2, "_chronos", fake)
    days = pd.date_range("2015-01-01", "2015-03-31", freq="D")
    df = pd.concat([pd.DataFrame({"unique_id": f"s{i}", "ds": days, "y": np.arange(len(days), dtype=float) + i}) for i in range(2)])
    cuts = list(pd.date_range("2015-02-01", "2015-02-10", freq="D"))
    cv = rq3._cv_chronos(df, cuts, 5, {"chronos_context": 7}, CALENDARS["daily"])
    assert seen == cuts and len(cv) == 10 * 2 * 5
    assert ((cv.ds > cv.cutoff) & (cv.ds <= cv.cutoff + pd.Timedelta(days=5))).all()
    # the mean of the 7 days ending at the cutoff: for s0 at 2015-02-01 (day index 31) = 28
    assert cv[(cv.unique_id == "s0") & (cv.cutoff == cuts[0])].yhat.iloc[0] == 28.0
