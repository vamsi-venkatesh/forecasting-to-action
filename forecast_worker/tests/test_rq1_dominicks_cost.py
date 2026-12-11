"""P11 Part B (PROTOCOL.md section 16.4): timing of order levels and of the weekly h = 2 issues, determinism, one
hand-computed case of experiments/rq1_dominicks_cost.py. Synthetic data only."""
import math

import numpy as np
import pytest

from forecast_worker.experiments import rq1_dominicks as R
from forecast_worker.experiments import rq1_dominicks_cost as C
from forecast_worker.tests.test_rq1_dominicks import _copy, synthetic_panel

A = dict(gamma=0.05, bounds=(0.5, 0.999), min_errors=12, first_level=2)


def _data(seed=0, n=40, K=30):
    rng = np.random.default_rng(seed)
    F = rng.uniform(5, 30, (n, K))
    Y = rng.poisson(F).astype(float)
    Y[rng.random((n, K)) < 0.05] = np.nan
    groups = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
    return F, Y, groups


@pytest.mark.parametrize("j", [2, 3, 9, 29])
def test_level_uses_only_outcomes_up_to_two_weeks_before(j):
    """The level of target j may use sales of columns <= j - 2 and the forecast of j only: change every later sale
    and every later forecast and no level up to j moves."""
    F, Y, g = _data()
    lv, al, _ = C.adaptive_levels(F, Y, g, 0.9, **A)
    F2, Y2 = F.copy(), Y.copy()
    Y2[:, j - 1:] = 999.0
    F2[:, j + 1:] = 0.123
    lv2, al2, _ = C.adaptive_levels(F2, Y2, g, 0.9, **A)
    np.testing.assert_array_equal(lv[:, : j + 1], lv2[:, : j + 1])
    np.testing.assert_array_equal(al[:, : j + 1], al2[:, : j + 1])
    assert np.isnan(lv[:, :2]).all() and np.isfinite(lv[:, 2:]).all()


def test_pools_are_per_category_and_alpha_per_item():
    F, Y, g = _data()
    lv, _, npool = C.adaptive_levels(F, Y, g, 0.9, **A)
    Y2 = Y.copy()
    Y2[g == "b", :] = Y2[g == "b", :] * 3
    lv2, _, _ = C.adaptive_levels(F, Y2, g, 0.9, **A)
    np.testing.assert_array_equal(lv[g == "a"], lv2[g == "a"])            # the other category's errors never enter
    assert npool[0, 2] == np.isfinite(Y[g == "a", 0]).sum()


def test_hand_computed_levels_and_costs():
    F = np.full((2, 5), 10.0)
    Y = np.array([[5, 10, 4, 1, 1], [20, 10, 6, 1, 1]], float)
    lv, al, _ = C.adaptive_levels(F, Y, np.array(["x", "x"]), 0.5, 0.05, (0.5, 0.999), 1, 2)
    np.testing.assert_allclose(lv[:, 2], [5.0, 5.0])         # pool {log .5, log 2}, alpha .5 -> log .5
    np.testing.assert_allclose(lv[:, 3], [10.0, 10.0])       # pool + {0, 0}: 2nd of 4 sorted -> 0
    np.testing.assert_allclose(al[:, 4], [0.5, 0.525])       # week 2: item 0 covered (4 <= 5): .475 clipped to .5; item 1 not (6 > 5)
    np.testing.assert_allclose(lv[:, 4], [6.0, 10.0])        # 6 sorted errors: ceil(.5 x 6) = 3rd = log .6; ceil(.525 x 6) = 4th = 0
    # one item, demand 3, 4, 6, levels -, 5, 5, start stock 4, holding 1, shortage 10
    prm = C.params({"holding_cost": 1.0, "order_cost": 0.0}, 10)
    s = C.simulate_one(np.array([[3.0, 4.0, 6.0]]), np.array([[math.nan, 5.0, 5.0]]), prm, np.array([4.0]))
    np.testing.assert_allclose(s["on_hand"][0], [1, 1, 0])
    np.testing.assert_allclose(s["lost"][0], [0, 0, 1])
    np.testing.assert_allclose(s["total"][0], [1, 1, 10])
    np.testing.assert_allclose(s["orders"][0], [4, 4, 0])     # no order after the last period
    assert s["conservation_error"] == 0


def test_zero_sales_give_minus_inf_errors_and_a_finite_level():
    F = np.full((1, 16), 5.0)
    Y = np.zeros((1, 16))
    lv, _, _ = C.adaptive_levels(F, Y, np.array(["x"]), 0.9, 0.05, (0.5, 0.999), 1, 2)
    assert (lv[0, 2:] == 0).all()


def test_same_input_same_output_and_oracle_lowest():
    F, Y, g = _data(seed=3)
    a = C.adaptive_levels(F, Y, g, 10 / 11, **A)
    b = C.adaptive_levels(F, Y, g, 10 / 11, **A)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    prm = C.params({"holding_cost": 1.0, "order_cost": 0.0}, 10)
    d = np.nan_to_num(Y[:, 1:])
    on0 = np.ceil(np.nanmean(Y[:, :5], axis=1))
    s1 = C.simulate_one(d, a[0][:, 1:], prm, on0)
    s2 = C.simulate_one(d, a[0][:, 1:], prm, on0)
    for k in ("on_hand", "lost", "total"):
        np.testing.assert_array_equal(s1[k], s2[k])
    o = C.simulate_one(d, None, prm, on0, oracle=True)
    assert o["total"][:, 1:].sum() <= s1["total"][:, 1:].sum()
    assert (s1["total"] >= 0).all()


def test_weekly_issue_uses_only_data_up_to_the_issue_week():
    """A forecast issued at week u by the window's model does not move when sales after u change."""
    p = synthetic_panel(S=8, W=110)
    mu = np.nanmean(p["Y"][:, :60], axis=1)
    ps = {"fast": {"learning_rate": 0.1, "n_estimators": 20, "min_child_samples": 5}}
    _, _, w0 = R.fit_unit(("x", "H+P", p, mu, {}, [90], [2], ps))
    u = 94
    q = _copy(p)
    q["Y"][:, u + 1:] = 777.0
    _, _, w1 = R.fit_unit(("x", "H+P", q, mu, {}, [90], [2], ps))
    keep = w0.issue_week <= p["weeks"][u]
    np.testing.assert_array_equal(w0[keep].yhat.to_numpy(), w1[keep].yhat.to_numpy())
    assert not np.array_equal(w0[~keep].yhat.to_numpy(), w1[~keep].yhat.to_numpy())
    assert sorted(w0.issue_week.unique()) == list(p["weeks"][90:98])
