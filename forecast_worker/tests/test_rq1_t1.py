"""T1 (PROTOCOL_T1.md) tests on small synthetic data: regressor timing of the dynamic regression, ARIMA order reuse,
event / SNAP features of the TARGET day, P_last from the origin price only, the 14-day shift control, the random-date
event control and the reserved-day refusal. Fast; no real data, no network."""
import json
import math
import types

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import harness, rq1, rq1_data as RD, rq1_t1_m5 as TB, rq1_t1_monthly as TA


def vint(ind, start, n, value, delay_days):
    rows = []
    for k in range(n):
        p = pd.Timestamp(start) + pd.DateOffset(months=k)
        rows.append({"indicator_id": ind, "period": p, "value": value(k),
                     "available_at": (p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=delay_days)).strftime("%Y-%m-%dT00:00:00Z")})
    return RD._canonical(rows)


# ------------------------------------------------------------------------------------------ Part A
def test_regressors_use_only_values_published_by_the_cutoff_and_reach_the_target_month_at_its_lag():
    gap, O = 1, pd.Timestamp("2018-06-01")
    v = vint("X", "2010-01-01", 120, lambda k: math.exp(0.01 * k), 45)      # month m published ~ m + 1 month + 15 d
    view = RD.as_of(v, rq1.cutoff(O, gap))                                   # C(O) = 2018-08-01
    logs = TA.indicator_logs(view, O + pd.DateOffset(months=gap))
    pstar = {"X": logs["X"].index.max()}
    assert pstar["X"] == pd.Timestamp("2018-05-01")                          # June is published Aug 14, after C(O)
    for h in (1, 3, 12):
        L = O + pd.DateOffset(months=gap + h)
        months = pd.date_range("2016-01-01", L, freq="MS")
        X, lags = TA.lagged_regressors(logs, pstar, months, L)
        assert lags["X"] == TA._months(pstar["X"], L)
        assert X.loc[L, "X"] == pytest.approx(logs["X"][pstar["X"]])           # the target month sees the latest value
        late = v.copy()
        late.loc[late.available_at > rq1.cutoff(O, gap), "value"] = 1e9      # junk in everything not yet published
        logs2 = TA.indicator_logs(RD.as_of(late, rq1.cutoff(O, gap)), O + pd.DateOffset(months=gap))
        X2, _ = TA.lagged_regressors(logs2, pstar, months, L)
        assert X2.equals(X)


def test_the_latest_published_month_respects_the_publication_delay():
    v = vint("X", "2010-01-01", 120, lambda k: 1.0 + k, 45)
    view = RD.as_of(v, pd.Timestamp("2018-08-01"))
    assert view.period.max() == pd.Timestamp("2018-05-01")                   # June 2018 appears on Aug 15


def test_order_is_chosen_once_on_history_and_reused_by_every_dynamic_regression_variant(monkeypatch):
    rng = np.random.default_rng(1)
    idx = pd.date_range("2005-01-01", "2016-12-01", freq="MS")
    y = 100 + 10 * np.sin(np.arange(len(idx)) * 2 * np.pi / 12) + np.cumsum(rng.normal(size=len(idx)))
    wide = pd.DataFrame({"s1": y}, index=idx)
    ind = vint("X", "2004-01-01", 160, lambda k: math.exp(0.005 * k + 0.01 * math.sin(k)), 20)
    O, gap = pd.Timestamp("2016-12-01"), 1
    calls = []
    real = TA.fit_fixed
    def spy(yy, X, order, steps, Xf):
        calls.append((json.dumps(order, sort_keys=True), None if X is None else X.shape[1], len(yy)))
        return real(yy, X, order, steps, Xf)
    monkeypatch.setattr(TA, "fit_fixed", spy)
    fc, audit = TA.origin_task((O, gap, [1, 3], wide, RD.as_of(ind, rq1.cutoff(O, gap)), RD.latest(ind), 24))
    assert len(calls) == 6                                                    # 2 horizons x 3 variants
    assert len({c[0] for c in calls}) == 1                                    # one order for all
    assert {c[1] for c in calls} == {None, 1}
    for h in (1, 3):                                                          # same rows for the three variants
        assert len({c[2] for c in calls[(h == 3) * 3:(h == 3) * 3 + 3]}) == 1
    assert set(fc.method) == {"naive", "ets", "arima", "dr:history", "dr:realtime", "dr:oracle"}
    assert not [a for a in audit if str(a["event"]).startswith("fallback")]


def test_reused_order_without_regressors_reproduces_the_autoarima_forecast():
    from statsforecast.models import AutoARIMA
    rng = np.random.default_rng(2)
    y = 50 + 5 * np.sin(np.arange(180) * 2 * np.pi / 12) + np.cumsum(rng.normal(size=180))
    am = AutoARIMA(season_length=12).fit(y)
    assert TA.fit_fixed(y, None, TA.order_of(am), 4, None) == pytest.approx(float(am.predict(4)["mean"][-1]), rel=1e-9)


def test_selection_stability_shares_and_jaccard_by_hand():
    rows = []
    for o, top in (("2020-01-01", "abcdefg"), ("2020-04-01", "abcdexy"), ("2020-07-01", "vwxyzab")):
        for r, f in enumerate(top):
            rows.append({"variant": "v", "origin": o, "horizon": 1, "feature": f, "gain": 100.0 - r})
    tab, s = TA.stability(pd.DataFrame(rows), list("abcdefgvwxyz"), k=5)
    sh = tab.set_index("feature").top_share
    assert sh["a"] == pytest.approx(2 / 3) and sh["e"] == pytest.approx(2 / 3) and sh["v"] == pytest.approx(1 / 3) and sh["f"] == 0
    # sets abcde, abcde, vwxyz: pairs 1, 0, 0
    assert s["jaccard_by_horizon"][1] == pytest.approx(1 / 3)


# ------------------------------------------------------------------------------------------ Part B
def small_calendar():
    days = pd.date_range("2015-12-01", "2016-05-22", freq="D")
    cal = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "wm_yr_wk": 11500 + (np.arange(len(days)) // 7),
                        "event_name_1": None, "event_type_1": None, "event_name_2": None, "event_type_2": None,
                        "snap_CA": (days.day <= 10).astype(int), "snap_TX": 0, "snap_WI": 0})
    cal.loc[cal.date == "2015-12-25", ["event_name_1", "event_type_1"]] = ["Christmas", "National"]
    cal.loc[cal.date == "2016-02-07", ["event_name_1", "event_type_1", "event_name_2", "event_type_2"]] = ["SuperBowl", "Sporting", "X2", "Cultural"]
    return cal


def test_reserved_days_never_enter_the_calendar_or_the_prices():
    cal = small_calendar()
    extra = pd.DataFrame({"date": ["2016-05-23", "2016-06-01"], "wm_yr_wk": [99999, 99999], "event_name_1": ["NBAFinalsStart", None],
                          "event_type_1": ["Sporting", None], "event_name_2": None, "event_type_2": None, "snap_CA": 1, "snap_TX": 1, "snap_WI": 1})
    dc = TB.dev_calendar(pd.concat([cal, extra], ignore_index=True), "2016-05-23")
    assert dc.ds.max() == pd.Timestamp("2016-05-22") and "NBAFinalsStart" not in set(dc.event_name_1.dropna())
    prices = pd.DataFrame({"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": [11500, 99999], "sell_price": [1.0, 9.0]})
    dp = TB.daily_prices(prices, dc, ["FOODS_1_001_CA_1"])
    assert dp.ds.max() < pd.Timestamp("2016-05-23") and 9.0 not in set(dp.sell_price)


def test_the_kind_refuses_nodes_that_contain_a_reserved_day():
    nodes = pd.DataFrame({"unique_id": "a", "ds": pd.to_datetime(["2016-05-22", "2016-05-23"]), "y": 1.0})
    spec = types.SimpleNamespace(reserved_start="2016-05-23")
    with pytest.raises(SystemExit, match="development only"):
        TB.run_t1_m5({}, spec, None, nodes, nodes, [], None)


def test_the_harness_refuses_an_m5_config_whose_targets_reach_the_reserved_block(tmp_path):
    cfg = json.load(open(harness.D.REPO / "forecast_worker/experiments/configs/rq1_t1_m5.json"))
    cfg["origins"]["last"] = "2016-04-26"                                    # + 28 days = 2016-05-24
    p = tmp_path / "c.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="RESERVED"):
        harness.run(p, out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_event_and_snap_features_belong_to_the_target_day():
    dc = TB.dev_calendar(small_calendar(), "2016-05-23")
    E = TB.event_features(dc).set_index("ds")
    assert E.loc["2015-12-25", "ev_any"] == 1 and E.loc["2015-12-25", "ev_type_National"] == 1
    assert E.loc["2015-12-24", "ev_any"] == 0 and E.loc["2015-12-26", "ev_any"] == 0
    assert E.loc["2016-02-07", "ev_type_Sporting"] == 1 and E.loc["2016-02-07", "ev_type_Cultural"] == 1 and E.loc["2016-02-07", "ev_name2"] > 0
    feats = {"E": {"real": TB.event_features(dc)}, "S": {"real": TB.snap_features(dc)}}
    fr = pd.DataFrame({"unique_id": "FOODS_1_001_CA_1", "ds": pd.to_datetime(["2015-12-25", "2016-01-11", "2016-01-05"]), "state_id": "CA"})
    out = TB.exog_for({"E": "real", "S": "real", "P": False}, fr, feats).set_index("ds")
    assert out.loc["2015-12-25", "ev_any"] == 1 and out.loc["2016-01-11", "ev_any"] == 0
    assert out.loc["2016-01-05", "snap"] == 1 and out.loc["2016-01-11", "snap"] == 0      # CA SNAP days 1-10


def test_the_shift_control_moves_events_and_snap_14_days_later():
    dc = TB.dev_calendar(small_calendar(), "2016-05-23")
    E = TB.event_features(dc)
    sh = TB.shift_later(E, TB.E_COLS, 14).set_index("ds")
    assert sh.loc["2016-01-08", "ev_any"] == 1 and sh.loc["2015-12-25", "ev_any"] == 0
    assert sh.loc["2015-12-01", "ev_any"] == 0                               # before the calendar: 0
    S = TB.shift_later(TB.snap_features(dc), TB.S_COLS, 14).set_index(["ds", "state_id"]).snap
    assert S.loc[(pd.Timestamp("2016-01-15"), "CA")] == 1 and S.loc[(pd.Timestamp("2016-01-25"), "CA")] == 0


def test_random_event_dates_keep_each_years_count_and_change_with_the_seed():
    dc = TB.dev_calendar(small_calendar(), "2016-05-23")
    a, b = TB.random_event_calendar(dc, 1), TB.random_event_calendar(dc, 2)
    for r in (a, b):
        assert r.groupby(r.ds.dt.year).event_name_1.count().to_dict() == dc.groupby(dc.ds.dt.year).event_name_1.count().to_dict()
        assert (r.snap_CA == dc.snap_CA).all()
    assert a.event_name_1.isna().equals(TB.random_event_calendar(dc, 1).event_name_1.isna())          # fixed seed
    assert not a.event_name_1.isna().equals(b.event_name_1.isna())


def test_p_last_uses_only_the_price_observed_at_the_origin():
    dc = TB.dev_calendar(small_calendar(), "2016-05-23")
    wk = dc.set_index("ds").wm_yr_wk
    o = pd.Timestamp("2016-03-01")
    prices = pd.DataFrame({"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": sorted(wk.unique())})
    prices["sell_price"] = np.where(prices.wm_yr_wk <= wk[o], 2.0, 3.0)
    prices.loc[prices.wm_yr_wk == wk[o] - 3, "sell_price"] = 2.5             # the training max
    pdaily = TB.daily_prices(prices, dc, ["FOODS_1_001_CA_1"])
    days = pd.date_range(o + pd.Timedelta(days=1), periods=28)
    last = TB.price_norm(pdaily, o, days, "last")
    assert np.allclose(last.price_norm, 2.0 / 2.5)
    real = TB.price_norm(pdaily, o, days, "own").set_index("ds").price_norm
    assert real.max() == pytest.approx(3.0 / 2.5)
    p2 = prices.copy()
    p2.loc[p2.wm_yr_wk > wk[o], "sell_price"] = 99.0                          # any future price
    assert TB.price_norm(TB.daily_prices(p2, dc, ["FOODS_1_001_CA_1"]), o, days, "last").equals(last)


def test_admissibility_is_the_autoarima_search_rule():
    ok = {"model": {"phi": np.array([0.5, 0.2]), "theta": np.array([0.3])}, "var_coef": np.eye(3)}
    assert TA.admissible(ok)
    diverged = {"model": {"phi": np.array([-2.0, -1.0]), "theta": np.array([])}, "var_coef": np.eye(2)}   # root modulus 1
    assert not TA.admissible(diverged)
    non_invertible = {"model": {"phi": np.array([]), "theta": np.array([-1.0 / 1.005])}, "var_coef": np.eye(1)}
    assert not TA.admissible(non_invertible)
    nan_var = {"model": {"phi": np.array([0.5]), "theta": np.array([])}, "var_coef": np.array([[-1.0]])}
    assert not TA.admissible(nan_var)
