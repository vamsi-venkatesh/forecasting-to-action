"""P3a inventory simulator: hand-computed cost accounting and event order, conservation, constraints, determinism,
and the no-future-information rule."""
from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from forecast_worker import planning
from forecast_worker.experiments import rq3
from forecast_worker.experiments import simulate as S


class Const:
    """Orders a constant quantity at every review and records what it saw."""
    name = "const"

    def __init__(self, q):
        self.q, self.seen = q, []

    def decide(self, state, info):
        self.seen.append((info["t"], state.on_hand.copy(), state.position().copy()))
        return S.Orders(np.full(state.on_hand.shape, float(self.q)))


def _none(t):
    return {"t": t}


def test_five_period_one_item_lost_sales_by_hand():
    # h=1, p=5, K=10, L=2, R=2, start 3 on hand, demand 2 4 1 3 2, order 5 at every review (t=0,2,4)
    # t0: recv 0 oh3, d2 fill2 oh1           hold 1              order 5 due t2  K 10
    # t1: recv 0 oh1, d4 fill1 oh0 lost 3    hold 0, short 15
    # t2: recv 5 oh5, d1 fill1 oh4           hold 4              order 5 due t4  K 10
    # t3: recv 0 oh4, d3 fill3 oh1           hold 1
    # t4: recv 5 oh6, d2 fill2 oh4           hold 4              order 5 due t6  K 10 (after the horizon)
    P = S.Params(holding_cost=1, shortage_cost=5, order_cost=10, lead_time=2, review_period=2)
    pol = Const(5)
    r = S.simulate(np.array([[2, 4, 1, 3, 2]]), pol, _none, P, np.array([3.0]))
    assert r.costs["holding"][0] == 10 and r.costs["shortage"][0] == 15 and r.costs["ordering"][0] == 30
    assert r.costs["expedite"][0] == 0 and r.total()[0] == 55
    assert r.filled[0] == 9 and r.lost[0] == 3 and r.received[0] == 10 and r.ordered[0] == 15
    assert r.on_hand_end[0] == 4 and r.pipeline_end[0] == 5
    assert list(r.cycle_costs[:, 0]) == [26, 15, 14]                 # cycles {0,1} {2,3} {4}
    assert r.cycle_service[0] == pytest.approx(2 / 3) and r.avg_inventory[0] == pytest.approx(2.0)
    # event order: the decision at t sees the stock AFTER t's demand was filled (t0: 3 - 2 = 1)
    assert [(t, oh[0]) for t, oh, _ in pol.seen] == [(0, 1.0), (2, 4.0), (4, 4.0)]
    # an order placed at t arrives at the START of t+L, before t+L's demand: t2 receives 5 then sells 1
    assert P.window == 3


def test_five_period_one_item_backlog_by_hand():
    # same, backlog: t1 backlog 3 (short 15); t2 recv5 oh5 serve 1+3 oh1; t3 need 3 fill 1 backlog 2 (short 10);
    # t4 recv 5 oh 5 serve 2+2 oh1. holding 1+0+1+0+1 = 3, shortage 25, ordering 30
    P = S.Params(holding_cost=1, shortage_cost=5, order_cost=10, lead_time=2, review_period=2, backlog=True)
    r = S.simulate(np.array([[2, 4, 1, 3, 2]]), Const(5), _none, P, np.array([3.0]))
    assert (r.costs["holding"][0], r.costs["shortage"][0], r.costs["ordering"][0]) == (3, 25, 30)
    assert r.lost[0] == 0 and r.backlog_end[0] == 0 and r.on_hand_end[0] == 1


def test_conservation_on_a_random_path():
    rng = np.random.default_rng(1)
    d = rng.poisson(3.0, size=(5, 60)).astype(float)
    for backlog in (False, True):
        P = S.Params(lead_time=3, review_period=4, backlog=backlog, pack_size=4, min_order=8)
        r = S.simulate(d, Const(7), _none, P, np.full(5, 6.0))
        on0 = 6.0
        # units in = units out + on hand (+ lost tracked separately); ordered = received + still in the pipeline
        np.testing.assert_allclose(on0 + r.received, r.filled + r.on_hand_end)
        np.testing.assert_allclose(r.ordered, r.received + r.pipeline_end)
        if backlog:
            np.testing.assert_allclose(r.demand, r.filled + r.backlog_end)
        else:
            np.testing.assert_allclose(r.demand, r.filled + r.lost)
        assert r.violations["negative_stock"] == 0
        assert all(q % 4 == 0 and (q == 0 or q >= 8) for _, o in r.decisions for q in o)


def test_rounding_matches_the_product_planner():
    for short, pack, moq in ((7, 5, 12), (1, 1, 0), (10, 4, 0), (3, 6, 6)):
        P = S.Params(pack_size=pack, min_order=moq)
        rule = planning.Rule(Decimal(0), Decimal(pack), Decimal(moq), None)
        pl = planning.plan("x", [date(2026, 1, 5)], [Decimal(short)], usable_on_hand=Decimal(0), commitments=Decimal(0),
                           receipts=[], rule=rule)
        assert S.round_order(short, P) == int(pl.proposed_quantity)


def test_budget_and_storage_are_enforced_by_the_stated_rule():
    P = S.Params(pack_size=3, min_order=3, budget_per_review=6, unit_cost=1.0)
    st = S.State(np.zeros(2), np.zeros((2, 10)), np.zeros(2))
    q, cut = S.allocate(np.array([9.0, 6.0]), P, st)                 # total 15 > 6: factor 0.4 -> 3.6, 2.4 -> 3, 0
    assert list(q) == [3.0, 0.0] and cut["budget_cut"] == 12.0
    # storage: gross position never exceeds capacity over a whole run, even when the policy asks for far more
    rng = np.random.default_rng(2)
    d = rng.poisson(2.0, size=(3, 50)).astype(float)
    P = S.Params(lead_time=2, review_period=3, storage_capacity=20)
    r = S.simulate(d, Const(50), _none, P, np.full(3, 4.0))
    assert r.violations["storage_periods"] == 0 and r.cuts["storage_cut"] > 0
    P = S.Params(lead_time=2, review_period=3, budget_per_review=9, unit_cost=1.0)
    r = S.simulate(d, Const(50), _none, P, np.full(3, 4.0))
    assert r.violations["budget_reviews"] == 0 and r.cuts["budget_cut"] > 0
    assert all(o.sum() <= 9 for _, o in r.decisions)


def test_expedite_costs_and_arrives_early():
    class Exp:
        def decide(self, state, info):
            return S.Orders(np.array([0.0]), np.array([4.0]) if info["t"] == 0 else np.array([0.0]))
    P = S.Params(holding_cost=1, shortage_cost=5, order_cost=2, expedite_premium=3, expedite_lead_time=1, lead_time=3,
                 review_period=5)
    r = S.simulate(np.array([[1, 1, 1]]), Exp(), _none, P, np.array([1.0]))
    # t0 oh1 d1 oh0, expedite 4 due t1 (premium 12, K 2); t1 recv4 d1 oh3; t2 d1 oh2: holding 0+3+2
    assert r.costs["expedite"][0] == 12 and r.costs["ordering"][0] == 2 and r.costs["holding"][0] == 5


def test_two_runs_are_byte_identical():
    rng = np.random.default_rng(3)
    d = rng.poisson(4.0, size=(6, 40)).astype(float)
    fc = {o: {"path": np.full((6, 20), 4.0), "errors": rng.normal(0, 2, size=(30, 6, 20))} for o in range(10, 60, 7)}
    P = S.Params(lead_time=3, review_period=7)
    hist = np.concatenate([rng.poisson(4.0, size=(6, 10)).astype(float), d], axis=1)
    out = []
    for _ in range(2):
        info = S.InfoSource(hist, 1, 10, fc)
        r = S.simulate(d, S.QuantilePolicy(P), info.at, P, np.full(6, 5.0))
        out.append(b"".join(r.costs[c].tobytes() for c in S.COSTS) + r.cycle_costs.tobytes())
    assert out[0] == out[1]


def _setup(seed=4):
    rng = np.random.default_rng(seed)
    n, T_all, off = 4, 120, 60
    Y = rng.poisson(5.0, size=(n, T_all)).astype(float)
    fc = {o: {"path": rng.uniform(3, 7, size=(n, 20)), "errors": rng.normal(0, 2, size=(25, n, 20))} for o in range(off, off + 56, 7)}
    return Y, fc, off


@pytest.mark.parametrize("policy", ["fixed", "point", "quantile"])
def test_a_policy_at_t_cannot_receive_anything_produced_after_t(policy):
    Y, fc, off = _setup()
    P = S.Params(lead_time=7, review_period=7)
    pol = {"fixed": S.FixedRule(P), "point": S.PointPolicy(P), "quantile": S.QuantilePolicy(P)}[policy]
    st = S.State(np.full(4, 10.0), np.zeros((4, 200)), np.zeros(4), t=14)
    for t in (0, 7, 14, 21):
        base = pol.decide(st, S.InfoSource(Y, 1, off, fc).at(t)).regular
        # every demand value published after the decision (period > off+t) and every forecast made after t: changed
        Y2, fc2 = Y.copy(), {o: {k: v + 100.0 for k, v in r.items()} if o > off + t else r for o, r in fc.items()}
        Y2[:, off + t + 1:] += 1000.0
        info = S.InfoSource(Y2, 1, off, fc2).at(t)
        assert info["history"].shape[1] == off + t + 1 and info["forecast_origin"] in (None, max(o for o in fc if o <= off + t))
        np.testing.assert_array_equal(pol.decide(st, info).regular, base)
    # teeth: a change to something that WAS published does change the decision
    Y3, fc3 = Y.copy(), {o: {k: v + 50.0 for k, v in r.items()} for o, r in fc.items()}
    Y3[:, off - 5: off + 1] += 50.0
    changed = pol.decide(st, S.InfoSource(Y3, 1, off, fc3).at(0)).regular
    assert not np.array_equal(changed, pol.decide(st, S.InfoSource(Y, 1, off, fc).at(0)).regular)


def test_a_delayed_record_is_not_seen_and_the_decision_is_unchanged():
    Y, fc, off = _setup(5)
    P = S.Params(lead_time=7, review_period=7)
    pol = S.QuantilePolicy(P)
    st = S.State(np.full(4, 10.0), np.zeros((4, 200)), np.zeros(4), t=7)
    # with lag 1 the forecast made at origin off+7 is available at off+8 = the decision time at t=7
    assert S.InfoSource(Y, 1, off, fc).at(7)["forecast_origin"] == off + 7
    # delay it by one more period (lag 2): the policy must fall back to the previous origin's forecast ...
    delayed = S.InfoSource(Y, 2, off, fc).at(7)
    assert delayed["forecast_origin"] == off and delayed["history"].shape[1] == off + 7
    # ... and then any value of the delayed record leaves the decision unchanged
    fc_bad = dict(fc)
    fc_bad[off + 7] = {k: v * 0 + 999.0 for k, v in fc[off + 7].items()}
    np.testing.assert_array_equal(pol.decide(st, S.InfoSource(Y, 2, off, fc_bad).at(7)).regular,
                                  pol.decide(st, delayed).regular)


def test_error_pool_uses_only_paths_observed_by_the_origin():
    cuts = list(pd.date_range("2015-11-01", "2016-03-01", freq="D"))
    o = pd.Timestamp("2016-03-01")
    pc = rq3.error_pool(cuts, o, 20, 56)
    assert len(pc) == 56 and max(pc) + pd.Timedelta(days=20) <= o and max(pc) == pd.Timestamp("2016-02-10")


def test_window_quantile_is_taken_from_summed_paths_not_summed_quantiles():
    rng = np.random.default_rng(6)
    err = rng.normal(0, 1, size=(2000, 1, 13))                        # independent per-period errors
    fc = {"path": np.full((1, 20), 10.0), "errors": np.concatenate([err, np.zeros((2000, 1, 7))], axis=2)}
    q = S.window_quantile(fc, 13, 0.9)[0]
    added = 130 + 13 * np.quantile(err[:, 0, 0], 0.9)
    assert abs(q - (130 + 1.2816 * np.sqrt(13))) < 0.5 and added - q > 8        # sqrt(13) vs 13 scaling


def test_stockout_rule_flags_long_zero_runs_after_selling_items_only():
    y = np.array([[2.0] * 30 + [0.0] * 8 + [2.0] * 5, [0.0] * 30 + [0.0] * 8 + [2.0] * 5, [2.0] * 30 + [0.0] * 6 + [2.0] * 7])
    f = rq3.stockout_flags(y)
    assert f[0, 30:38].all() and f[0].sum() == 8 and not f[1].any() and not f[2].any()


# ------------------------------------------------------------------------------------------------ P3b capacity
def test_capacity_two_items_by_hand():
    # 2 items, L=1, R=2, dock C=3/period + overtime O=1 at 2/unit, h=1 p=5 K=0, start 0, order 4+4 at t0 and t2
    # t0: nothing arrives; d 1,2 all lost (short 15)                       oh 0,0
    # t1: 8 arrive, process 4 (3 regular + 1 overtime, cost 2): 2,2; defer 2,2; d 1,2 -> oh 1,0   hold 1
    # t2: 4 waiting, process 4 (1 overtime, cost 2), defer 0; oh 3,2; d 1,2 -> oh 2,0               hold 2
    # t3: 8 arrive, process 2,2 (1 overtime), defer 2,2; oh 4,2; d 1,3 -> item 2 short 1 while 2 deferred
    P = S.Params(holding_cost=1, shortage_cost=5, order_cost=0, lead_time=1, review_period=2,
                 receive_capacity=3, overtime_capacity=1, overtime_cost=2)
    r = S.simulate(np.array([[1, 1, 1, 1], [2, 2, 2, 3]]), Const(4), _none, P, np.zeros(2))
    assert list(r.costs["holding"]) == [6, 0] and list(r.costs["shortage"]) == [5, 15]
    assert list(r.costs["overtime"]) == [3, 3] and r.total().sum() == 40
    # deferred units pay holding on the dock: end-of-period deferred 2,2 (t1), 0,0 (t2), 2,2 (t3)
    assert list(r.costs["dock_holding"]) == [4, 4]
    assert list(r.capacity["utilization"]) == [0, 1, 1, 1] and list(r.capacity["overtime_units"]) == [0, 1, 1, 1]
    assert list(r.capacity["deferred_units"]) == [0, 4, 0, 4] and list(r.capacity["capacity_shortage_units"]) == [0, 1]
    assert list(r.arrived) == [8, 8] and list(r.received) == [6, 6] and list(r.deferred_end) == [2, 2]
    assert r.violations["capacity_periods"] == 0


def test_split_capacity_rule_and_deferred_units_count_in_position():
    assert list(S.split_capacity(np.array([3.0, 3.0, 1.0]), 4)) == [2.0, 2.0, 0.0]    # floor 1.71,1.71,0.57 -> 1,1,0 +1,+1
    assert list(S.split_capacity(np.array([5.0, 0.0]), 9)) == [5.0, 0.0]
    st = S.State(np.array([1.0]), np.zeros((1, 5)), np.zeros(1), 0, deferred=np.array([4.0]))
    assert st.position()[0] == 5 and st.gross()[0] == 5


def test_capacity_hard_cap_is_never_violated_and_units_are_conserved():
    rng = np.random.default_rng(7)
    d = rng.poisson(3.0, size=(6, 80)).astype(float)
    for C, O in ((10, 0), (10, 5), (0, 0)):
        P = S.Params(lead_time=3, review_period=4, receive_capacity=C, overtime_capacity=O, overtime_cost=1.5,
                     expedite_lead_time=1, expedite_premium=1)
        pol = S.Expediting(Const(30), P, use_forecast=False)
        info = S.InfoSource(np.concatenate([rng.poisson(3.0, size=(6, 28)), d], axis=1), 1, 28)
        r = S.simulate(d, pol, info.at, P, np.full(6, 5.0))
        processed = r.capacity["utilization"] * C + r.capacity["overtime_units"]
        assert r.violations["capacity_periods"] == 0 and (processed <= C + O + 1e-9).all()
        assert (r.capacity["utilization"] <= 1 + 1e-12).all() and (r.capacity["overtime_units"] <= O + 1e-9).all()
        np.testing.assert_allclose(5.0 + r.received, r.filled + r.on_hand_end)
        np.testing.assert_allclose(r.arrived, r.received + r.deferred_end)
        np.testing.assert_allclose(r.ordered, r.arrived + r.pipeline_end)
        np.testing.assert_allclose(r.demand, r.filled + r.lost)
        assert (r.capacity["capacity_shortage_units"] <= r.lost + 1e-9).all()
        assert r.costs["overtime"].sum() == pytest.approx(1.5 * r.capacity["overtime_units"].sum())
        if C == 0:                                            # a closed dock: nothing ever reaches the shelf
            assert r.received.sum() == 0 and (r.filled <= 5.0).all()


def test_expediting_rule_covers_the_shortfall_until_the_regular_order_arrives():
    P = S.Params(lead_time=3, review_period=7, expedite_lead_time=1, expedite_premium=2)
    st = S.State(np.array([2.0, 10.0]), np.zeros((2, 20)), np.zeros(2), 0)
    st.pipeline[0, 2] = 1.0                                   # 1 unit of item 0 due within t+1..t+3
    info = {"t": 0, "forecast": {"path": np.full((2, 13), 2.0)}, "history": np.ones((2, 28))}
    o = S.Expediting(Const(9), P, use_forecast=True).decide(st, info)
    assert list(o.expedite) == [3.0, 0.0] and list(o.regular) == [6.0, 9.0]      # need 6, have 3 -> expedite 3
    o = S.Expediting(Const(9), P, use_forecast=False).decide(st, info)
    assert list(o.expedite) == [0.0, 0.0]                                          # trailing mean 1 x 3 = 3 <= 3


def test_overtime_is_part_of_the_per_cycle_cost_used_by_the_paired_comparisons():
    # the two-item capacity case above: cycles {0,1} {2,3}; total 32 must equal the sum of the cycle costs
    P = S.Params(holding_cost=1, shortage_cost=5, order_cost=0, lead_time=1, review_period=2,
                 receive_capacity=3, overtime_capacity=1, overtime_cost=2)
    r = S.simulate(np.array([[1, 1, 1, 1], [2, 2, 2, 3]]), Const(4), _none, P, np.zeros(2))
    assert r.cycle_costs.sum() == r.total().sum() == 40
    # cycle 0 (t0, t1): item 1 short 5 (t0) + hold 1 + dock 2 + overtime 1 = 9; item 2 short 10 + 0 + dock 2 + overtime 1 = 13
    assert list(r.cycle_costs[0]) == [9.0, 13.0] and list(r.cycle_costs.sum(axis=0)) == list(r.total())


def test_per_item_pack_and_minimum_order_by_hand():
    P = S.Params(pack_size=(3, 1), min_order=(6, 0))
    assert [S.round_order(4, P, 0), S.round_order(4, P, 1), S.round_order(7, P, 0), S.round_order(0, P, 0)] == [6, 4, 9, 0]
    # budget 5: factor 5/10 -> 3 (one pack of 3, below the minimum 6 -> 0) and 2
    Pb = S.Params(pack_size=(3, 1), min_order=(6, 0), budget_per_review=5, unit_cost=1.0)
    q, cut = S.allocate(np.array([6.0, 4.0]), Pb, S.State(np.zeros(2), np.zeros((2, 5)), np.zeros(2)))
    assert list(q) == [0.0, 2.0] and cut["budget_cut"] == 8.0
    # scalar pack/minimum give exactly the P3a result
    assert S.round_order(7, S.Params(pack_size=5, min_order=12)) == 15


def test_rounding_added_units_binding_reviews_and_review_gross_by_hand():
    # R=1, L=1, two items, policy asks 4 + 4 every period; pack (3,1) minimum (6,0) -> 6 + 4 (2 units added per review)
    # budget 9 per review: 10 > 9 -> factor 0.9: 5.4 -> one pack 3 < 6 -> 0; 3.6 -> 3: cut 7 each review, binding 3/3
    P = S.Params(holding_cost=0, shortage_cost=0, lead_time=1, review_period=1, pack_size=(3, 1), min_order=(6, 0),
                 budget_per_review=9, unit_cost=1.0)
    r = S.simulate(np.zeros((2, 3)), Const(4), _none, P, np.zeros(2))
    assert r.cuts["pack_moq_added"] == 6 and r.cuts["budget_cut"] == 21 and r.cuts["budget_binding_reviews"] == 3
    assert r.cuts["storage_binding_reviews"] == 0 and r.cuts["expedited"] == 0
    # gross after each order: 3, 6, 9 (nothing sold; the t-1 order arrives at t and stays on hand)
    assert list(r.review_gross) == [3.0, 6.0, 9.0]
