"""Iowa operations case (PROTOCOL_IOWA_OPS.md): eligibility, spreadsheet method, the system panel's data cut."""
import numpy as np
import pandas as pd

from forecast_worker.experiments import iowa_ops as O


def test_eligibility_rule():
    Y = np.zeros((4, 120))
    Y[0, 16:120] = 1                      # every week of the 104 before index 120
    Y[1, 16:120] = 1
    Y[1, 112:120] = 0                     # nothing in the last 8 weeks
    Y[2, 16:120:2] = 1                    # 50 % of weeks
    Y[3, 16:120] = 1
    Y[3, 16:37] = 0                       # 83/104 = 0.798 < 0.80
    assert O.eligible(Y, 120).tolist() == [True, False, False, False]
    Y[3, 36] = 1                          # 84/104 = 0.808
    assert O.eligible(Y, 120)[3]


def test_seasonal_index_limits_and_fallback():
    t = 80
    h = np.ones((3, t + 1))
    h[0, t + 1 - 52] = 10                 # year-earlier week h=1 ten times the base -> limited to 2.0
    h[1, t + 1 - 52] = 0.01               # -> limited to 0.5
    h[2, t - 59: t - 51] = 0              # zero base -> 1.0
    idx = O.seasonal_index(h, [1])
    assert idx.tolist() == [2.0, 0.5, 1.0]
    assert O.seasonal_index(np.ones((2, 40)), [1, 2]).tolist() == [1.0, 1.0]   # less than a year of history


def test_spreadsheet_window_formula():
    rng = np.random.default_rng(0)
    h = rng.poisson(5, (2, 120)).astype(float)
    f, sd = O.spreadsheet_window(h, 2)
    t = 119
    idx = np.clip(h[:, [t + 1 - 52, t + 2 - 52]].mean(axis=1) / h[:, t - 59: t - 51].mean(axis=1), 0.5, 2.0)
    assert np.allclose(f, 2 * h[:, -8:].mean(axis=1) * idx)
    assert np.allclose(sd, h[:, -26:].std(axis=1))
    w, lo, hi = O.spreadsheet_weekly(h, 3)
    assert w.shape == (2, 3) and (lo >= 0).all() and np.allclose(hi - w, O.Z80 * sd[:, None])


def test_write_panel_never_writes_after_the_cut(tmp_path):
    weeks = pd.date_range("2020-01-06", periods=30, freq="7D")
    Y = np.arange(60, dtype=float).reshape(2, 30)
    Y[1, :5] = 0
    info = O.write_panel(tmp_path / "s.csv", ["a", "b"], weeks, Y, 19)
    f = pd.read_csv(tmp_path / "s.csv")
    assert f.week_start.max() == str(weeks[19].date()) and info["rows"] == len(f)
    assert f[f.series_id == "b"].week_start.min() == str(weeks[5].date())     # from the first positive week
    av = pd.to_datetime(f.available_at, utc=True).dt.tz_localize(None)
    assert ((av - pd.to_datetime(f.week_start)).dt.days == 7).all()


# ---------------------------------------------------------------------------------------------- simulation (sections 2-5)
def test_case_rounding():
    pack = np.array([6.0, 12.0, 1.0, 6.0])
    assert O.case_round(np.array([0.0, 12.0, 3.2, 6.01]), pack).tolist() == [0.0, 12.0, 4.0, 12.0]
    assert O.case_round(np.array([-3.0, 1e-12, 13.0, 5.0]), pack).tolist() == [0.0, 0.0, 13.0, 6.0]   # 1e-12: noise, as simulate.round_order


def test_no_data_of_week_t_or_later_reaches_a_decision():
    rng = np.random.default_rng(1)
    Y = rng.poisson(4, (5, 200)).astype(float)
    for rule in (O.fixed_rule(3.0), O.spreadsheet(1.5)):
        f = O.policy_levels(rule, Y, 150, 2)
        a = f(10)
        Z = Y.copy()
        Z[:, 161:] = 1e6                  # everything after the decision week (absolute 160) changed
        assert np.array_equal(a, O.policy_levels(rule, Z, 150, 2)(10))
        Z[:, 160] += 5                    # the decision week itself is known at the end of that week
        assert not np.array_equal(a, O.policy_levels(rule, Z, 150, 2)(10))


def test_lost_sales_conservation_and_timing():
    rng = np.random.default_rng(2)
    d = rng.poisson(3, (4, 30)).astype(float)
    pack = np.array([1.0, 6.0, 12.0, 6.0])
    sim = O.simulate_weeks(d, lambda t: np.full(4, 9.0), pack, lead=1)
    assert O.conservation(sim) < 1e-9
    assert np.allclose(sim["filled"] + sim["lost"], d) and (sim["on_hand"] >= 0).all()
    # an order placed at the end of week t is received at the start of week t + 2 (lead 1)
    assert np.allclose(sim["received"][:, 2:], sim["ordered"][:, :-2]) and (sim["received"][:, :2] == 0).all()
    sim2 = O.simulate_weeks(d, lambda t: np.full(4, 9.0), pack, lead=2)
    assert np.allclose(sim2["received"][:, 3:], sim2["ordered"][:, :-3])
    assert np.allclose(sim["start"], O.case_round(np.full(4, 9.0), pack))


def test_equals_the_existing_simulator():
    from forecast_worker.experiments import simulate as S
    rng = np.random.default_rng(3)
    d = rng.poisson(5, (6, 40)).astype(float)
    pack = np.array([1.0, 6.0, 12.0, 6.0, 24.0, 1.0])
    level = rng.uniform(5, 25, 6)
    mine = O.simulate_weeks(d, lambda t: level, pack, lead=1)
    P = S.Params(holding_cost=1.0, shortage_cost=0.0, lead_time=2, review_period=1, pack_size=tuple(int(x) for x in pack))

    class Pol:
        def decide(self, state, info):
            return S.Orders(np.maximum(level - state.position(), 0.0))
    ref = S.simulate(d, Pol(), lambda t: {}, P, mine["start"])
    assert np.allclose(mine["filled"].sum(axis=1), ref.filled) and np.allclose(mine["lost"].sum(axis=1), ref.lost)
    assert np.allclose(mine["on_hand"].mean(axis=1), ref.avg_inventory)
    assert np.allclose(mine["ordered"].sum(axis=1), ref.ordered)


def test_cost_formulas():
    sim = {"on_hand": np.array([[10.0, 0.0]]), "filled": np.array([[5.0, 3.0]]), "lost": np.array([[0.0, 2.0]])}
    d = np.array([[5.0, 5.0]])
    c, p = np.array([[52.0, 52.0]]), np.array([[78.0, 78.0]])
    r = O.costs(sim, d, c, p)
    assert np.isclose(r["holding"], 10 * 0.25 * 52 / 52) and np.isclose(r["lost_margin"], 2 * 26)
    assert np.isclose(r["total"], 2.5 + 52) and np.isclose(r["fill_rate"], 8 / 10)
    assert np.isclose(r["avg_stock_usd"], (520 + 0) / 2) and np.isclose(r["weeks_without_stockout"], 0.5)
    assert np.isclose(O.costs(sim, d, c, p, hold_rate=0.15)["holding"], 1.5)


def test_choice_of_setting():
    assert O.choose([(2.0, 0.90), (2.25, 0.951), (2.5, 0.96)]) == 2.25
    assert O.choose([(0.5, 0.95), (0.6, 0.97)]) == 0.5           # exactly 0.95 qualifies
    assert O.choose([(1.0, 0.97), (0.5, 0.96), (0.25, 0.80)]) == 0.5
    assert O.choose([(1.0, 0.90)]) is None


def test_oracle_reads_the_next_weeks():
    Y = np.arange(20, dtype=float)[None, :]
    assert O.oracle(Y, 10, 2)(0)[0] == 11 + 12 and O.oracle(Y, 10, 2)(-1)[0] == 10 + 11


# ---------------------------------------------------------------------------------------------- deviation D2
def test_price_from_last_8_sales_weeks_before_the_week():
    Y = np.zeros((2, 20))
    D = np.zeros((2, 20))
    Y[0, [1, 3, 5]] = [1, 2, 1]
    D[0, [1, 3, 5]] = [10, 40, 30]
    Y[0, 6:] = 1
    D[0, 6:] = 100                         # a price change from week 6
    P = O.price_from_dollars(Y, D, 5, 8)   # weeks 5..12
    assert np.isclose(P[0, 0], 50 / 3)     # week 5: sales weeks <= 4 are 1, 3
    assert np.isclose(P[0, 1], 80 / 4)     # week 6: weeks 1, 3, 5
    assert np.isclose(P[0, 7], (40 + 30 + 600) / (2 + 1 + 6))   # week 12: last 8 sales weeks <= 11 = 3, 5, 6..11
    assert np.isnan(P[1]).all()            # never sold: excluded by the caller


def test_pool_quantiles_equal_window_quantile():
    from forecast_worker.experiments import simulate as S
    rng = np.random.default_rng(4)
    path = rng.uniform(0, 20, (5, 2))
    errors = rng.normal(0, 4, (52, 5, 2))
    for tau in (0.5, 0.9, 0.99):
        ref = S.window_quantile({"path": path, "errors": errors}, 2, tau)
        mine = O.pool_quantiles(path.sum(axis=1), errors.sum(axis=2), [tau])[0]
        assert np.allclose(mine, ref)
    e = errors.sum(axis=2)
    e[10:, 0] = np.nan                     # an item with only 10 errors: its own pool
    got = O.pool_quantiles(path.sum(axis=1), e, [0.9])[0, 0]
    assert np.isclose(got, np.quantile(np.maximum(path[0].sum() + e[:10, 0], 0), 0.9, method="inverted_cdf"))
    assert np.isclose(O.pool_quantiles(np.array([3.0]), np.full((4, 1), np.nan), [0.9])[0, 0], 3.0)


def test_system_levels_use_only_finished_error_windows():
    rng = np.random.default_rng(5)
    n, Tall = 3, 120
    Y = rng.poisson(6, (n, Tall)).astype(float)
    F = np.full((n, Tall, 3), np.nan)
    F[:, 20:] = 6.0
    S1, info = O.system_levels(F, Y, 100, 10, 2, [0.9])
    Z = Y.copy()
    Z[:, 103:] = 1e6                       # decision t=2 is at absolute week 102: weeks >= 103 must not matter
    S2, _ = O.system_levels(F, Z, 100, 10, 2, [0.9])
    assert np.array_equal(S1[:, :, :4], S2[:, :, :4])          # decisions t = -1..2
    assert not np.array_equal(S1[:, :, 4:], S2[:, :, 4:])
    assert info["min_pool_size"] == 52 and info["forecast_missing_item_decisions"] == 0


# ---------------------------------------------------------------------------------------------- addition D3
def test_lowest_cost_and_edges():
    curve = pd.DataFrame({"method": ["fixed"] * 3 + ["system"] * 3, "setting": [2.0, 2.25, 2.5, 0.5, 0.9, 0.99],
                          "total": [5.0, 3.0, 4.0, 9.0, 8.0, 7.0], "avg_stock_usd": 1.0, "fill_rate": 0.9})
    r = O.lowest_cost(curve, {"fixed": [2.0, 2.25, 2.5], "system": [0.5, 0.9, 0.99]})
    assert r["fixed"]["setting"] == 2.25 and not r["fixed"]["at_edge"]
    assert r["system"]["setting"] == 0.99 and r["system"]["at_edge"] and r["system"]["edge"] == "high"


def test_d3_grids():
    assert O.D3_GRIDS["fixed"][0] == 2.0 and O.D3_GRIDS["fixed"][-1] == 8.0 and len(O.D3_GRIDS["fixed"]) == 25
    assert O.D3_GRIDS["spreadsheet"][-1] == 5.0 and len(O.D3_GRIDS["spreadsheet"]) == 21
    assert O.D3_GRIDS["system"][-2:] == [0.995, 0.999] and O.D3_GRIDS["system"][:10] == O.TAU_GRID


def test_live_test_refuses_without_newer_weeks(tmp_path):
    p = tmp_path / "weekly.parquet"
    pd.DataFrame({"week": pd.to_datetime(["2026-10-12", "2026-10-19"]), "store_no": "1", "item_no": "a",
                  "bottles": 1.0, "dollars": 1.0}).to_parquet(p)
    assert O.newer_weeks(p) == []
    try:
        O.live_test(p)
    except SystemExit as e:
        assert "refused" in str(e)
    else:
        raise AssertionError("live test ran without newer weeks")
    if O.WEEKLY.exists():                        # the real table holds nothing after 2026-10-19
        assert O.newer_weeks(O.WEEKLY) == []
    assert O.last_live_week() == pd.Timestamp("2026-12-07")


def test_live_compare_runs_three_methods_and_holm():
    rng = np.random.default_rng(6)
    n, Tall, T = 8, 200, 7
    Y = rng.poisson(10, (n, Tall)).astype(float)
    D = Y * 15.0
    F = np.full((n, Tall, 3), 10.0)
    res, comp = O.live_compare(Y, D, F, np.full(n, 6.0), Tall - T, T, {"system": 0.95, "spreadsheet": 2.0, "fixed": 3.0}, n_boot=200)
    assert res.method.tolist() == ["system", "spreadsheet", "fixed", "oracle"]
    assert len(comp) == 2 and "dm_p_holm" in comp and (comp.series == n).all() and (comp.origins == T).all()
    assert np.isclose(res.set_index("method").loc["oracle", "fill_rate"], 1.0)


# ---------------------------------------------------------------------------------------------- addition D7 (post hoc)
def test_d7_inactive_mask_equals_the_product_guard():
    from forecast_worker import guards as G
    rng = np.random.default_rng(7)
    n, T = 6, 90
    Y = rng.poisson(3, (n, T)).astype(float)
    Y[0, 30:] = 0                      # stops selling at week 30: inactive from origin 55
    Y[1, 40:70] = 0                    # 30 weeks without a sale, then a sale reactivates it
    Y[2, :] = 0
    weeks = pd.date_range("2020-01-06", periods=T, freq="7D")
    M = O.inactive_mask(Y, 26)
    assert not M[0, 54] and M[0, 55] and M[0, -1]
    assert M[1, 65] and not M[1, 64] and not M[1, 70]
    assert M[2].all()
    items = [f"i{i}" for i in range(n)]
    fc = pd.DataFrame([(it, weeks[o], h, 5.0) for i, it in enumerate(items) for o in range(T) for h in (1, 2)],
                      columns=["item", "origin", "horizon", "yhat"])
    g, _ = G.apply(fc, Y, items, weeks, {"inactive_weeks": 26, "plausibility_factor": 1000.0})
    ina = (g.guard == G.INACTIVE).to_numpy().reshape(n, T, 2)[:, :, 0]
    assert np.array_equal(ina, M)


def test_d7_rule_sets_only_finite_forecasts_and_uses_nothing_after_the_origin():
    Y = np.zeros((2, 60))
    Y[0, :10] = 4.0
    Y[1] = 2.0
    F = np.full((2, 60, 3), 7.0)
    F[0, 50, 1] = np.nan
    M = O.inactive_mask(Y, 26)
    G = O.apply_inactive(F, M)
    assert (G[0, 35:][np.isfinite(G[0, 35:])] == 0).all() and np.isnan(G[0, 50, 1]) and (G[0, :35] == 7.0).all()
    assert (G[1] == 7.0).all() and (F[0, 40] == 7.0).all()          # input not changed
    Z = Y.copy()
    Z[0, 41:] = 9.0                                                  # sales after origin 40 do not change its mask
    assert np.array_equal(O.inactive_mask(Z, 26)[:, :41], M[:, :41])
    L = O.apply_inactive(F, M, np.nan)
    assert np.isnan(L[0, 40]).all()


def test_d7_rule_off_is_the_recorded_path():
    class C:
        pass
    c = C()
    c.Y, c.F, c.LO, c.HI = np.ones((2, 5)), np.ones((2, 5, 3)), np.ones((2, 5, 2)), np.ones((2, 5, 2))
    same, M = O.with_rule(c, None)
    assert same is c and not M.any()
    on, M = O.with_rule(c, 26)
    assert on is not c and on.F is not c.F and on.Y is c.Y and not M.any() and np.array_equal(on.F, c.F)


_REC = {"year1": "iowa_ops_year1-7a649569aca2"}


def _runs():
    import os
    from pathlib import Path
    d = os.environ.get("THESIS_DATA_DIR")
    return Path(d) / "runs" if d else None


import pytest  # noqa: E402


@pytest.mark.skipif(not (_runs() and (_runs() / "iowa_ops_forecasts-c230a810976b" / "system_forecasts.parquet").exists()
                         and (_runs() / _REC["year1"] / "curve.csv").exists() and O.WAREHOUSE.exists()),
                    reason="needs the recorded Iowa forecasts and the year 1 run (THESIS_DATA_DIR)")
def test_d7_rule_switched_off_reproduces_the_recorded_year1_numbers_exactly():
    import json
    runs = _runs()
    ctx = O.Ctx(runs / "iowa_ops_forecasts-c230a810976b")
    off, _ = O.with_rule(ctx, None)
    cfg = json.loads(O.CONFIG.read_text())
    yf = O.year_frame(off, "year1")
    curve, _, _ = O.run_settings(off, yf, 2, 1, {**O._grids(cfg), "oracle": [0]}, set())
    assert O._same_csv(curve, runs / _REC["year1"] / "curve.csv")
    assert O._same_csv(O.accuracy(off, yf), runs / _REC["year1"] / "accuracy.csv")
    on, _ = O.with_rule(ctx, 26)                                     # the rule changes the system rows only
    c2, _, _ = O.run_settings(on, yf, 2, 1, {"system": [0.85], "spreadsheet": [1.25], "fixed": [2.75]}, set())
    rec = curve.set_index(["method", "setting"])
    for r in c2.itertuples():
        if r.method != "system":
            assert r.total == rec.loc[(r.method, r.setting), "total"]


def test_live_score_wape_coverage_and_category_totals():
    """Section 6 scoring: hand-computed WAPE and 80 % coverage; an item absent from the table has demand 0; a category
    total is the sum of the sealed items of that category; rows of weeks not scored are left out."""
    weeks = pd.date_range("2026-10-26", periods=2, freq="7D")
    items = ["a", "b"]                                    # "c" is sealed but has no row in the table
    Y = np.array([[10.0, 20.0], [5.0, 0.0]])
    rows = []
    for sid, f, lo, hi in (("a", [12, 20, 99], [9, 21, 0], [13, 25, 1]), ("b", [5, 2, 99], [0, 0, 0], [4, 1, 1]),
                           ("c", [1, 0, 99], [0, 0, 0], [2, 1, 1])):
        for h, w in enumerate(["2026-10-26", "2026-11-02", "2026-11-09"]):
            rows.append({"level": "item", "series": sid, "method": "system", "week": w, "horizon": h + 1,
                         "forecast": f[h], "lo_80": lo[h], "hi_80": hi[h]})
    for h, w in enumerate(["2026-10-26", "2026-11-02"]):
        rows.append({"level": "category", "series": "cat_X", "method": "system", "week": w, "horizon": h + 1,
                     "forecast": [14, 21][h], "lo_80": [10, 0][h], "hi_80": [20, 19][h]})
    sealed = pd.DataFrame(rows)
    act = O.seal_actuals(sealed, items, weeks, Y, {"a": "X", "b": "X", "c": "Y"})
    assert act[(act.series == "c")].actual.tolist() == [0.0, 0.0]
    assert act[act.series == "cat_X"].actual.tolist() == [15.0, 20.0]
    sc = O.score_sealed(sealed[sealed.week != "2026-11-09"], act).set_index("level")
    # items: |12-10|+|20-20|+|5-5|+|2-0|+|1-0|+|0-0| = 5 over 35; a1 in, a2 below, b1 above, b2 in, c1 in, c2 in
    assert sc.loc["item", "points"] == 6 and abs(sc.loc["item", "wape"] - 5 / 35) < 1e-12
    assert abs(sc.loc["item", "coverage_80"] - 4 / 6) < 1e-12
    assert abs(sc.loc["item", "share_above_80"] - 1 / 6) < 1e-12 and abs(sc.loc["item", "share_below_80"] - 1 / 6) < 1e-12
    # category: |14-15| + |21-20| = 2 over 35; 15 inside [10, 20], 20 above 19
    assert abs(sc.loc["category", "wape"] - 2 / 35) < 1e-12 and sc.loc["category", "coverage_80"] == 0.5
