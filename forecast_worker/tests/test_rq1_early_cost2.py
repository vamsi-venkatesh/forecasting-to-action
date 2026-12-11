"""P10 follow-up (PROTOCOL.md section 15.8): timing of experiments/rq1_early_cost2.py (the alpha update and every
quantile use only values known at the order date), determinism, and a hand-computed alpha update and order level.
Synthetic data only."""
import math

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import rq1_early as R
from forecast_worker.experiments import rq1_early_cost as C
from forecast_worker.experiments import rq1_early_cost2 as C2
from forecast_worker.experiments import simulate as S
from forecast_worker.tests.test_rq1_early_cost import MONTHS, synthetic

ERR12 = np.log(1 + np.arange(1, 13) / 100.0)          # log 1.01 .. log 1.12


def test_hand_alpha_step_and_level():
    b = (0.5, 0.999)
    assert C2.alpha_step(0.9, 0.9, False, 0.05, b) == pytest.approx(0.945)      # 0.9 + 0.05 * 0.9
    assert C2.alpha_step(0.945, 0.9, True, 0.05, b) == pytest.approx(0.94)      # 0.945 + 0.05 * (0.9 - 1)
    assert C2.alpha_step(0.998, 0.9, False, 0.05, b) == 0.999                    # clipped
    assert C2.alpha_step(0.5, 0.9, True, 0.05, b) == 0.5
    # inverted cdf over 12 errors: alpha 0.9 -> 11th smallest (ceil 10.8), 0.94 -> 12th (ceil 11.28)
    assert C2.level_from_errors(100.0, ERR12, 0.9)[0] == pytest.approx(111.0)
    assert C2.level_from_errors(100.0, ERR12, 0.94)[0] == pytest.approx(112.0)
    assert C2.level_from_errors(100.0, ERR12, 0.5)[0] == pytest.approx(106.0)


def test_hand_adaptive_sequence_with_publication_delay():
    # decision t issued day 8 of month t+1 (2020), target month t+2; the outcome of target m is known from day 1 of
    # m + 1, so item t's outcome first reaches item t + 2.
    # t0: alpha 0.9, level 111.  t1: nothing published, alpha 0.9, level 111.
    # t2: target of t0 (demand 115 > 111, not covered): alpha 0.945 -> level 112.
    # t3: target of t1 (demand 100 <= 111, covered): alpha 0.94 -> level 112.
    tg = lambda t: pd.Timestamp(2020, t + 2, 1)
    items = [{"t": t, "issue": pd.Timestamp(2020, t + 1, 8, tz="UTC"), "target": tg(t), "forecast": 100.0, "log_errors": ERR12}
             for t in range(4)]
    demand = {tg(0): 115.0, tg(1): 100.0, tg(2): 50.0, tg(3): 50.0}

    def known(m, I):
        return demand[m] if pd.Timestamp(I).tz_localize(None) >= m + pd.DateOffset(months=1) else None
    out, log = C2.adaptive_levels(items, known, 0.9, 0.05, (0.5, 0.999), 12)
    assert [out[t]["alpha"] for t in range(4)] == pytest.approx([0.9, 0.9, 0.945, 0.94])
    assert [out[t]["level"] for t in range(4)] == pytest.approx([111.0, 111.0, 112.0, 112.0])
    assert [(x["applied_at_t"], x["covered_known"]) for x in log] == [(2, False), (3, True)]
    with pytest.raises(SystemExit):
        C2.adaptive_levels([{**items[0], "log_errors": ERR12[:11]}], known, 0.9, 0.05, (0.5, 0.999), 12)


def _adaptive(fc, tvint, cal, tau=0.9):
    recs, _ = C.build_records(fc, tvint, cal, MONTHS, 1, [2], 10 ** 9, 8, ["A", "B"])
    return C2.adaptive_levels(C2.items_from_records(recs["A"], MONTHS, 8), C2.known_fn(tvint, cal), tau, 0.05, (0.5, 0.999), 12)


def test_adaptive_value_published_after_order_date_does_not_change_the_order():
    tvint, cal, fc = synthetic()
    base, log = _adaptive(fc, tvint, cal)
    assert len(log) > 0 and min(v["n_errors"] for v in base.values()) >= 12
    t = 12
    M = MONTHS[t]
    I = pd.Timestamp(year=M.year, month=M.month, day=8, tz="UTC")
    fc2 = fc.copy()
    fc2.loc[fc2.issue_date > I, "forecast"] *= 3.0
    tv2 = tvint.copy()
    tv2.loc[tv2.available_at > I, "value"] *= 5.0
    for f_, tv_ in ((fc2, tvint), (fc, tv2)):
        other, _ = _adaptive(f_, tv_, cal)
        for s in range(t + 1):
            assert other[s] == base[s]
    # every applied update used a target published by its order date
    for x in log:
        assert cal[pd.Timestamp(x["target_month"])] <= pd.Timestamp(x["applied_on"], tz="UTC")
    # positive control: an outcome known before I, changed, moves alpha at t
    first = log[0]
    tv3 = tvint.copy()
    m = pd.Timestamp(first["target_month"])
    tv3.loc[(tv3.period == m), "value"] *= 0.5 if not first["covered_known"] else 2.0
    other, _ = _adaptive(fc, tv3, cal)
    assert other[t]["alpha"] != base[t]["alpha"]


def _signal(seed=1):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2010-01-01", "2016-12-01", freq="MS")
    v = np.exp(np.cumsum(rng.normal(0, 0.03, len(months)))) * 3
    return pd.DataFrame({"indicator_id": "S", "period": months, "value": v,
                         "available_at": [pd.Timestamp(p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=5), tz="UTC") for p in months]})


def test_qr_value_published_after_order_date_does_not_change_the_order():
    tvint, cal, _ = synthetic()
    sig = _signal()
    T = pd.Timestamp("2015-03-01")
    taus = [("0.9", 0.9), ("10/11", 10 / 11)]
    lv, tab = C2.qr_levels(tvint, sig, cal, [T], taus, 2, 8, False, "2011-02-01")
    I = R.issue_date(T, 2, 8)
    assert (pd.to_datetime(tab.L) < T).all() and np.isfinite(tab.ols_refit).all()
    tv2 = tvint.copy()
    tv2.loc[tv2.available_at > I, "value"] *= 5.0
    sg2 = sig.copy()
    sg2.loc[sg2.available_at > I, "value"] *= 5.0
    for a, b in ((tv2, sig), (tvint, sg2)):
        lv2, _ = C2.qr_levels(a, b, cal, [T], taus, 2, 8, False, "2011-02-01")
        for key in lv:
            assert lv2[key][T] == lv[key][T]
    # higher tau, higher level; positive control: a signal value known at I changes M1, not M0
    assert lv[("M1", "10/11")][T] > lv[("M1", "0.9")][T]
    sg3 = sig.copy()
    sg3.loc[sg3.available_at <= I, "value"] *= np.linspace(0.8, 1.2, int((sg3.available_at <= I).sum()))
    lv3, _ = C2.qr_levels(tvint, sg3, cal, [T], taus, 2, 8, False, "2011-02-01")
    assert lv3[("M0", "0.9")][T] == lv[("M0", "0.9")][T] and lv3[("M1", "0.9")][T] != lv[("M1", "0.9")][T]


def _P():
    return {"sources": {"M1": "M1", "ets": "ets", "M0": "M0"}, "issue_day": 8, "k": 2, "band_pool": 6,
            "targets": [0.8, 0.9], "shortage_to_holding": 10, "holding_cost": 1.0, "order_cost": 0.0, "review_period": 1,
            "pack_size": 1, "min_order": 0, "backlog": False, "start_stock_trail": 12,
            "adaptive": {"gamma": 0.05, "alpha_bounds": [0.5, 0.999], "min_errors": 12},
            "matched_fill_rate": 0.99, "shock_window": ["2014-06-01", "2014-09-01"], "dm_lags": 1,
            "bootstrap": {"block": 3, "n_boot": 200, "seed": 0}}


def _grid():
    tvint, cal, fc = synthetic()
    fc = fc.replace({"model": {"A": "M1", "B": "ets"}})
    fc = pd.concat([fc, fc[fc.model == "ets"].assign(model="M0", forecast=lambda d: d.forecast * 1.01)], ignore_index=True)
    final = R.RD.latest(tvint).set_index("period")["value"].sort_index()
    P = _P()
    qr = {(m, lab): {tg: final[tg] * (1.0 + tau / 10) for tg in MONTHS[1:]} for m in ("M0", "M1") for lab, tau in C2.taus_of(P)}
    G = C2.simulate_all(P, fc, tvint, final, MONTHS, qr)
    met = C2.metrics(G["monthly"], P["shock_window"])
    return G, met, C2.matched_stock(met, 0.99), C2.comparisons(G["monthly"], P, "10/11")


def test_same_seed_same_output_and_band_is_15_7():
    (G1, m1, s1, c1), (G2, m2, s2, c2) = _grid(), _grid()
    pd.testing.assert_frame_equal(G1["monthly"], G2["monthly"])
    for a, b in ((m1, m2), (s1, s2), (c1, c2)):
        pd.testing.assert_frame_equal(a, b)
    assert G1["max_conservation_error"] < 1e-6
    # the band at 10/11 is the section 15.7 run (rq1_early_cost.simulate_grid, quantile, L = 1, ratio 10)
    tvint, cal, fc = synthetic()
    fc = fc.replace({"model": {"A": "M1", "B": "ets"}})
    fc = pd.concat([fc, fc[fc.model == "ets"].assign(model="M0", forecast=lambda d: d.forecast * 1.01)], ignore_index=True)
    final = R.RD.latest(tvint).set_index("period")["value"].sort_index()
    P7 = {**_P(), "pool": 6, "k_for_lead": {"1": [2]}, "safety_k": 1.0, "trail": 12,
          "grid": {"policy": ["quantile"], "lead_time": [1], "shortage_to_holding": [10]}}
    old = C.simulate_grid(P7, fc, tvint, final, MONTHS)["monthly"]
    mon = G1["monthly"]
    for src in ("M1", "ets", "M0"):
        a = mon[(mon.source == src) & (mon.method == "band") & (mon.target == "10/11")].total_cost.to_numpy()
        b = old[old.source == src].total_cost.to_numpy()
        np.testing.assert_array_equal(a, b)
    # the order level column is what the policy ordered up to; covered = demand <= level
    x = mon[(mon.method == "adaptive") & (mon.source == "M1") & (mon.target == "0.9")]
    assert x.order_level.isna().sum() == 1 and (x.covered[x.order_level.notna()] ==
                                                 np.where(x.demand <= x.order_level, "yes", "no")[x.order_level.notna()]).all()
    assert set(c1.method) == {"adaptive", "qr", "band"}


def test_level_policy_orders_up_to_level():
    P = S.Params(holding_cost=1, shortage_cost=10, order_cost=0, lead_time=1, review_period=1)
    months = list(pd.date_range("2020-01-01", periods=3, freq="MS"))
    lv = {months[1]: 15.0, months[2]: 4.0}
    res, rows = C.run_one(np.array([10.0, 12.0, 5.0]), C2.level_recs(lv, months), C2.LevelPolicy(), P, 10.0, months)
    # t0: d10, oh 0, order 15; t1: recv 15, d12, oh 3, order 1 (= 4 - 3); t2: 3 + 1 on hand, d5, lost 1, no order
    np.testing.assert_allclose(rows.order, [15, 1, 0])
    np.testing.assert_allclose(rows.on_hand, [0, 3, 0])
    np.testing.assert_allclose(rows.lost_units, [0, 0, 1])
    np.testing.assert_allclose(rows.total_cost, [0, 3, 10])
