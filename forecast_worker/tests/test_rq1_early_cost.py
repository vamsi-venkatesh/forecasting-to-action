"""P10 decision leg (PROTOCOL.md section 15.7): timing of experiments/rq1_early_cost.py, determinism, and one cost
case checked by hand. Synthetic data only."""
import math

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import rq1_early as R
from forecast_worker.experiments import rq1_early_cost as C
from forecast_worker.experiments import simulate as S


def _utc(x):
    return pd.Timestamp(x, tz="UTC")


def synthetic(seed=0):
    """Target: first release day 15 of the next month, revised (x 1.02) 40 days later. Forecasts of model "A" at
    k = 2 and 3, issued day 8 of month T + 1 - k, as rq1_early writes them."""
    rng = np.random.default_rng(seed)
    months = pd.date_range("2011-01-01", "2016-12-01", freq="MS")
    y = 100 + 10 * np.sin(2 * np.pi * months.month / 12) + rng.normal(0, 2, len(months))
    rows = []
    for p, v in zip(months, y):
        first = _utc(p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=15))
        rows += [{"indicator_id": "Y", "period": p, "value": v, "available_at": first},
                 {"indicator_id": "Y", "period": p, "value": v * 1.02, "available_at": first + pd.Timedelta(days=40)}]
    tvint = pd.DataFrame(rows)
    cal = R.release_calendar(tvint, False)
    fc = []
    for k in (2, 3):
        for T, v in zip(months, y):
            if T < pd.Timestamp("2012-01-01"):
                continue
            I = R.issue_date(T, k, 8)
            for m in ("A", "B"):
                fc.append({"model": m, "k": k, "target_month": T, "forecast": v * 1.02 * (1 + rng.normal(0, 0.05)),
                           "issue_date": I, "L": R.latest_month(cal, I), "actual": v * 1.02})
    return tvint, cal, pd.DataFrame(fc)


MONTHS = list(pd.date_range("2014-01-01", "2015-06-01", freq="MS"))


def _recs(fc, tvint, cal, lead=1, ks=(2,), pool=6):
    return C.build_records(fc, tvint, cal, MONTHS, lead, list(ks), pool, 8, ["A", "B"])


@pytest.mark.parametrize("lead,ks", [(1, (2,)), (2, (2, 3))])
def test_errors_only_from_targets_released_by_issue_date(lead, ks):
    tvint, cal, fc = synthetic()
    recs, audit = _recs(fc, tvint, cal, lead, ks)
    a = audit[audit.status == "order"]
    assert len(a) == len(MONTHS) - lead
    assert (pd.to_datetime(a.last_error_target) <= pd.to_datetime(a.L_at_issue)).all()
    assert (a.pool == 6).all()
    # the path is the forecast issued on the decision date itself
    for t, M in enumerate(MONTHS[: len(MONTHS) - lead]):
        I = _utc(f"{M.year}-{M.month:02d}-08")
        for j, k in enumerate(ks):
            row = fc[(fc.model == "A") & (fc.k == k) & (fc.target_month == M + pd.DateOffset(months=j + 1))].iloc[0]
            assert row.issue_date == I
            assert recs["A"][t]["path"][0, j] == row.forecast


def test_value_published_after_issue_date_does_not_change_the_order_information():
    tvint, cal, fc = synthetic()
    t = 10
    M = MONTHS[t]
    I = _utc(f"{M.year}-{M.month:02d}-08")
    base, _ = _recs(fc, tvint, cal)
    # 1) every forecast issued after I changed
    fc2 = fc.copy()
    fc2.loc[fc2.issue_date > I, "forecast"] *= 3.0
    r2, _ = _recs(fc2, tvint, cal)
    # 2) every target vintage row published after I changed (revisions and later first releases)
    tv2 = tvint.copy()
    tv2.loc[tv2.available_at > I, "value"] *= 5.0
    r3, _ = _recs(fc, tv2, cal)
    for r in (r2, r3):
        for key in ("path", "errors", "log_errors", "history"):
            np.testing.assert_array_equal(base["A"][t][key], r["A"][t][key])
    # errors are measured against the vintage known at I: for a target revised after I that is the first release
    LI = R.latest_month(cal, I)
    V = R.target_view(tvint, I)
    f = fc[(fc.model == "A") & (fc.k == 2) & (fc.target_month == LI)].forecast.iloc[0]
    assert base["A"][t]["log_errors"][-1, 0] == pytest.approx(math.log(V[LI]) - math.log(f))
    first = tvint[(tvint.period == LI)].sort_values("available_at").value.iloc[0]
    assert V[LI] == first
    # positive control: the same change to a row published ON or before I does change the errors
    tv3 = tvint.copy()
    tv3.loc[(tv3.period == LI) & (tv3.available_at <= I), "value"] *= 5.0
    r4, _ = _recs(fc, tv3, cal)
    assert not np.array_equal(base["A"][t]["log_errors"], r4["A"][t]["log_errors"])


def test_log_error_becomes_sample_f_times_exp_e():
    tvint, cal, fc = synthetic()
    recs, _ = _recs(fc, tvint, cal)
    r = recs["A"][5]
    f = r["path"][0, 0]
    samples = f + r["errors"][:, 0, 0]
    np.testing.assert_allclose(samples, f * np.exp(r["log_errors"][:, 0]))


def _rec(path, log_err):
    p = np.array([path], float)
    e = np.array([log_err], float).T
    return {"path": p[None, :], "errors": (p[None, :] * (np.exp(e) - 1.0))[:, None, :], "log_errors": e,
            "history": np.array([[1.0, 2.0]])}


def test_hand_computed_cost():
    # h = 1, p = 10, L = 1, R = 1, lost sales, start 10, demand 10 12 5
    # t0: d10 fill10 oh0                       cost 0;   order S = 11 (path 11, error 0)   due t1
    # t1: recv 11, d12 fill11 lost1 oh0        shortage 10; order S = quantile 10/11 of {8, 10, 13} = 13, due t2
    # t2: recv 13, d5 oh8                      holding 8;  order 0 (would arrive after the horizon)
    P = S.Params(holding_cost=1, shortage_cost=10, order_cost=0, lead_time=1, review_period=1)
    months = list(pd.date_range("2020-01-01", periods=3, freq="MS"))
    recs = {0: _rec(11, [0.0]), 1: _rec(10, [math.log(0.8), 0.0, math.log(1.3)]), 2: None}
    res, rows = C.run_one(np.array([10.0, 12.0, 5.0]), recs, S.QuantilePolicy(P), P, 10.0, months)
    np.testing.assert_allclose(rows.order, [11, 13, 0])
    np.testing.assert_allclose(rows.received, [0, 11, 13])
    np.testing.assert_allclose(rows.on_hand, [0, 0, 8])
    np.testing.assert_allclose(rows.lost_units, [0, 1, 0])
    np.testing.assert_allclose(rows.holding_cost, [0, 0, 8])
    np.testing.assert_allclose(rows.shortage_cost, [0, 10, 0])
    np.testing.assert_allclose(rows.total_cost, [0, 10, 8])
    assert float(res.total()[0]) == pytest.approx(18.0)


def _P():
    return {"sources": {"A": "A", "B": "B"}, "k_for_lead": {"1": [2], "2": [2, 3]}, "pool": 6, "issue_day": 8,
            "holding_cost": 1.0, "order_cost": 0.0, "review_period": 1, "pack_size": 1, "min_order": 0, "backlog": False,
            "safety_k": 1.0, "trail": 12, "start_stock_trail": 12,
            "base": {"policy": "quantile", "lead_time": 1, "shortage_to_holding": 10},
            "grid": {"policy": ["quantile", "point"], "lead_time": [1, 2], "shortage_to_holding": [5, 10]},
            "shock_window": ["2014-06-01", "2014-09-01"], "dm_lags": 1, "bootstrap": {"block": 3, "n_boot": 200, "seed": 0},
            "alpha": 0.05}


def _grid():
    tvint, cal, fc = synthetic()
    fc = fc.replace({"model": {"A": "M1", "B": "ets"}})
    P = _P()
    P["sources"] = {"M1": "M1", "ets": "ets", "M0": "M0"}
    fc = pd.concat([fc, fc[fc.model == "ets"].assign(model="M0", forecast=lambda d: d.forecast * 1.01)], ignore_index=True)
    final = R.RD.latest(tvint).set_index("period")["value"].sort_index()
    G = C.simulate_grid(P, fc, tvint, final, MONTHS)
    return G, C.analyse(G["monthly"], P)


def test_same_seed_same_output():
    (G1, (m1, c1, e1)), (G2, (m2, c2, e2)) = _grid(), _grid()
    pd.testing.assert_frame_equal(G1["monthly"], G2["monthly"])
    pd.testing.assert_frame_equal(m1, m2)
    pd.testing.assert_frame_equal(c1, c2)
    pd.testing.assert_frame_equal(e1, e2)
    assert len(c1) == 2 and set(c1.b) == {"ets", "M0"}
    assert G1["max_conservation_error"] < 1e-6
    mon = G1["monthly"]
    assert (mon[["holding_cost", "shortage_cost", "total_cost"]] >= -1e-9).all().all()
