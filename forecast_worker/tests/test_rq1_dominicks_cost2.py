"""P11 Part B, second run (PROTOCOL.md section 16.6): timing of the quantile order levels, determinism, hand-computed
additive levels, pinball loss and the stock check of experiments/rq1_dominicks_cost2.py. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import rq1_dominicks_cost2 as C2
from forecast_worker.tests.test_rq1_dominicks import _copy, synthetic_panel

PS = {"fast": {"learning_rate": 0.1, "n_estimators": 20, "min_child_samples": 5}}
TAUS = [0.8, 10 / 11]


def _panel():
    p = synthetic_panel(S=8, W=110)
    rng = np.random.default_rng(4)
    p["plan"]["chain_ratio"] = 1 - 0.3 * p["plan"]["deal"] + 0.01 * rng.random(p["Y"].shape)
    mu = np.nanmean(p["Y"][:, :60], axis=1)
    return p, mu


def _task(p, mu, variant):
    chosen = {("x", variant, 0): "fast"}
    return C2.quantile_task(("x", variant, p, mu, [90], chosen, PS, TAUS))[2]


@pytest.mark.parametrize("variant", ["H", "H+P", "H+Pchain", "H+D"])
def test_quantile_issue_uses_only_data_known_at_the_issue_week(variant):
    """A level issued at week u (for target u + 2) does not move when sales after u change, nor when the plan columns
    change at any week other than the target week; for H+P, H+Pchain and H+D the target week's plan is the only future
    value that moves it, for H nothing after u does."""
    p, mu = _panel()
    w0 = _task(p, mu, variant)
    u = 94
    q = _copy(p)
    q["Y"][:, u + 1:] = 777.0
    for M in q["plan"].values():
        keep = M[:, u + 2].copy()
        M[:, u + 1:] = 0.37
        M[:, u + 2] = keep
    w1 = _task(q, mu, variant)
    iw = w0.issue_week.to_numpy()
    # the issue at u - 1 reads its own target week u + 1, whose plan was changed: legitimately excluded for H+P(chain)
    k = (iw == p["weeks"][u]) | (iw <= p["weeks"][u - 2]) | ((iw == p["weeks"][u - 1]) & (variant == "H"))
    np.testing.assert_array_equal(w0[k].yhat.to_numpy(), w1[k].yhat.to_numpy())
    later = iw > p["weeks"][u]
    assert not np.array_equal(w0[later].yhat.to_numpy(), w1[later].yhat.to_numpy())
    r = _copy(p)
    for M in r["plan"].values():
        M[:, u + 2] = M[:, u + 2] + 5.0                      # only the target week's plan of the issue at u
    w2 = _task(r, mu, variant)
    at_u = (w0.issue_week.to_numpy() == p["weeks"][u])
    moved = not np.array_equal(w0[at_u].yhat.to_numpy(), w2[at_u].yhat.to_numpy())
    assert moved == (variant != "H")
    assert sorted(w0.issue_week.unique()) == list(p["weeks"][90:98])
    assert (w0[w0.model != "point"].yhat >= 0).all()


def test_same_seed_same_output():
    p, mu = _panel()
    a, b = _task(p, mu, "H+P"), _task(p, mu, "H+P")
    pd.testing.assert_frame_equal(a, b)
    assert set(a.model) == {"point", "tau=0.8", "tau=10/11"}


def test_point_model_matches_part_a_weekly_issue():
    """The point model refitted here is the Part A h = 2 model: same rows, features and param set give the same
    weekly issues as rq1_dominicks.fit_unit."""
    from forecast_worker.experiments import rq1_dominicks as R
    p, mu = _panel()
    _, _, w_a = R.fit_unit(("x", "H+P", p, mu, {}, [90], [2], PS))
    w = _task(p, mu, "H+P")
    w = w[w.model == "point"]
    np.testing.assert_allclose(w.yhat.to_numpy(), w_a.yhat.to_numpy(), rtol=0, atol=1e-12)


def test_hand_computed_additive_levels_errors_and_pinball():
    Y = np.array([[np.nan, 2, 4, 6, 1, 3]], float)
    Yf = np.array([[np.nan, 2, 4, 6, 1, 3]], float)
    E = C2.snaive_errors(Y, Yf, last=5, season=2)            # m = 2..5: 4-nan(skip), 6-2, 1-4, 3-6
    np.testing.assert_allclose(E[0], [4, -3, -3])
    F = np.array([[10.0, 2.0]])
    lv, q = C2.additive_levels(F, E, 0.5)                    # sorted -3, -3, 4: ceil(.5 x 3) = 2nd = -3
    np.testing.assert_allclose(q, [-3.0])
    np.testing.assert_allclose(lv, [[7.0, 0.0]])             # 2 - 3 floored at 0
    lv, q = C2.additive_levels(F, E, 0.9)                    # 3rd = 4
    np.testing.assert_allclose(lv, [[14.0, 6.0]])
    np.testing.assert_allclose(C2.pinball(np.array([10.0, 2.0]), np.array([7.0, 6.0]), 0.9), [2.7, 0.4])


def test_stock_check():
    met = pd.DataFrame({"ratio": 10.0, "source": ["a", "b"], "target": "10/11", "mean_on_hand": [100.0, 2100.0],
                        "demand_units": [100.0 * 2 * 10, 100.0 * 2 * 10], "items": 2, "weeks": 10})
    sc = C2.stock_check(met, 20.0)
    np.testing.assert_allclose(sc.mean_weekly_sales, [100, 100])
    np.testing.assert_allclose(sc.stock_to_sales, [1, 21])
    assert sc.fails.tolist() == [False, True]
    assert not C2.stock_check(met.iloc[[0]], 20.0).fails.any()


def test_ordered_share_counts_crossings_without_repair():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[2.0, 1.0], [3.0, 5.0]])                    # one crossing in four rows
    r = C2.ordered_share({0.9: b, 0.8: a})
    assert r["all_ordered_share"] == 0.75 and r["rows"] == 4
    assert r["pairs"] == {"0.8<=0.9": 0.75}
    np.testing.assert_array_equal(b, [[2.0, 1.0], [3.0, 5.0]])
    assert C2.tau_label(10 / 11) == "10/11" and C2.tau_label(0.975) == "0.975"


def test_hd_reads_deal_codes_only_not_price():
    """H+D (PROTOCOL 19.5): changing the price columns at every week moves no H+D level; changing the target week's
    deal codes does."""
    p, mu = _panel()
    w0 = _task(p, mu, "H+D")
    q = _copy(p)
    q["plan"]["price_ratio"][:] = 0.11
    q["plan"]["chain_ratio"][:] = 0.13
    pd.testing.assert_frame_equal(w0, _task(q, mu, "H+D"))
    r = _copy(p)
    r["plan"]["deal"][:, 96] = 1 - r["plan"]["deal"][:, 96]
    assert not np.array_equal(w0.yhat.to_numpy(), _task(r, mu, "H+D").yhat.to_numpy())


def test_sources_and_pairs_from_config():
    """The cost2 config gives the cost2 sources and pairs unchanged; the cost3 config adds H+D and its two pairs."""
    import json
    from pathlib import Path
    from forecast_worker.experiments import rq1_dominicks_cost as C
    cfgs = Path(C2.__file__).parent / "configs"
    P2 = json.loads((cfgs / "rq1_dominicks_cost2.json").read_text())["params"]
    assert C2.lgbm_sources(P2) == C.LGBM_SOURCES == ("H", "H+P", "H+Pchain")
    assert C2.pairs(P2) == C.PAIRS
    for name in ("rq1_dominicks_cost3.json", "rq1_dominicks_cost3_small.json"):
        P3 = json.loads((cfgs / name).read_text())["params"]
        assert C2.lgbm_sources(P3) == ("H", "H+P", "H+Pchain", "H+D")
        assert C2.pairs(P3) == C.PAIRS + [("H+D", "H"), ("H+D", "ets")]
        assert {k: v for k, v in P3.items() if k not in ("sources", "pairs", "categories")} == \
            {k: v for k, v in P2.items() if k not in ("sources", "categories")}


def test_run_tasks_keeps_order_and_resumes(tmp_path):
    prog = C2.Progress(tmp_path / "log.txt", 3)
    items = [("a", abs, -3), ("b", abs, -4), ("c", abs, 5)]
    assert C2.run_tasks(items, tmp_path / "_partial", prog, 2) == [3, 4, 5]
    prog2 = C2.Progress(tmp_path / "log.txt", 3)
    again = [("a", float, -3), ("b", float, -4), ("c", float, 5)]       # saved results are read back, not rerun
    assert C2.run_tasks(again, tmp_path / "_partial", prog2, 2) == [3, 4, 5]
    lines = (tmp_path / "log.txt").read_text().splitlines()
    assert sum("done" in x for x in lines) == 6 and sum("saved earlier" in x for x in lines) == 3
