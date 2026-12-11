"""P13 (PROTOCOL.md §18) tests: level aggregation equals the harness's, regressor alignment to the target day, the
14-day shift and random-date controls, the timing assertion (no sales value after an origin enters any fit), the
percent-change interval and the refusals. Synthetic data except the aggregation check (skipped without M5 files)."""
import json
import types

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import datasets as D, harness, rq1_m5_levels as L, rq1_t1_m5 as TB


T1_ORIGINS = ["2015-10-11", "2015-11-08", "2015-12-06", "2016-01-03", "2016-01-31", "2016-02-28", "2016-03-27", "2016-04-24"]   # run rq1_t1_m5-e647ea176a8d


def toy_calendar(start="2014-01-01", end="2016-05-22"):
    ds = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame({"ds": ds, "event_name_1": None, "event_type_1": None, "event_name_2": None, "event_type_2": None})
    for d, n, t in (("2014-12-25", "Christmas", "National"), ("2015-12-25", "Christmas", "National"),
                    ("2015-02-01", "SuperBowl", "Sporting"), ("2016-02-07", "SuperBowl", "Sporting"),
                    ("2015-04-05", "Easter", "Cultural")):
        cal.loc[cal.ds == pd.Timestamp(d), ["event_name_1", "event_type_1"]] = [n, t]
    cal.loc[cal.ds == pd.Timestamp("2015-04-05"), ["event_name_2", "event_type_2"]] = ["OrthodoxEaster", "Religious"]
    dom = cal.ds.dt.day
    cal["snap_CA"] = (dom <= 10).astype(int)
    cal["snap_TX"] = dom.isin([1, 3, 5, 6, 7, 9, 11, 12, 13, 15]).astype(int)
    cal["snap_WI"] = dom.between(2, 15).astype(int)
    return cal


def test_event_and_snap_regressors_belong_to_the_target_day():
    F = L.day_features(toy_calendar())
    assert F.loc["2015-12-25", "ev"] == 1 and F.loc["2015-12-24", "ev"] == 0 and F.loc["2015-12-26", "ev"] == 0
    assert F.loc["2015-04-05", "ev_type_Cultural"] == 1 and F.loc["2015-04-05", "ev_type_Religious"] == 1
    d = pd.Timestamp("2015-06-05")                  # CA yes, TX yes, WI yes
    assert F.loc[d, "snap_n"] == 3
    assert F.loc["2015-06-14", "snap_n"] == 1        # WI only
    days = pd.DatetimeIndex(["2015-12-25", "2015-06-14"])
    X = L.arima_X(F, "total/total", days, "pub")
    assert X.tolist() == [[F.loc["2015-12-25", "snap_n"], 1.0], [1.0, 0.0]]
    X2 = L.arima_X(F, "store_department/TX_2/FOODS_1", days, "a2")
    assert X2[:, 0].tolist() == [F.loc["2015-12-25", "snap_TX"], 0.0]       # own state, not the count
    assert X2[0, 1:].tolist() == [0, 1, 0, 0]                               # National
    assert L.arima_X(F, "category/FOODS", days, "a2")[:, 0].tolist() == X[:, 0].tolist()   # spans 3 states: snap_n
    assert L.arima_X(F, "total/total", days, "s").tolist() == X[:, [0]].tolist()            # §18.5.1 SNAP only
    assert L.arima_X(F, "total/total", days, "e").tolist() == X[:, [1]].tolist()            # §18.5.1 event only


def test_state_of_each_level():
    assert L.state_of("total/total") is None and L.state_of("department/FOODS_1") is None and L.state_of("category/HOBBIES") is None
    assert L.state_of("state/WI") == "WI" and L.state_of("store/CA_3") == "CA"
    assert L.state_of("state_department/TX/HOUSEHOLD_2") == "TX" and L.state_of("store_category/WI_1/FOODS") == "WI"


def test_the_shift_control_moves_both_regressors_14_days_later():
    F = L.day_features(toy_calendar())
    S = L.shift_days(F, 14)
    assert S.loc["2016-01-08", "ev"] == 1 and S.loc["2015-12-25", "ev"] == F.loc["2015-12-11", "ev"]
    assert (S.loc["2015-07-15":, "snap_n"].to_numpy() == F.loc["2015-07-01":"2016-05-08", "snap_n"].to_numpy()).all()
    assert (S.iloc[:14] == 0).all().all()


def test_random_dates_keep_each_years_count_and_real_snap():
    cal = toy_calendar()
    V = L.calendar_variants(cal, [1])
    assert set(V) == {"real", "shift14", "rand0"}                            # §18.5.1: one random draw
    real = V["real"]
    for k in ("rand0",):
        r = V[k]
        assert (r.groupby(r.index.year).ev.sum() == real.groupby(real.index.year).ev.sum()).all()
        assert (r[["snap_CA", "snap_TX", "snap_WI", "snap_n"]] == real[["snap_CA", "snap_TX", "snap_WI", "snap_n"]]).all().all()
    assert not (V["rand0"].ev == real.ev).all()
    assert not (L.calendar_variants(cal, [2])["rand0"].ev == V["rand0"].ev).all()


def test_the_timing_assertion_refuses_a_sales_value_after_the_origin():
    o = pd.Timestamp("2016-01-31")
    with pytest.raises(SystemExit, match="timing"):
        L.assert_history(o + pd.Timedelta(days=1), o, "fit")
    L.assert_history(o, o, "fit")
    y = np.arange(100.0)
    with pytest.raises(SystemExit, match="timing"):
        L.stat_task(("total/total", o, o + pd.Timedelta(days=1), y, {}, 28))
    train = pd.DataFrame({"unique_id": "a", "ds": pd.date_range(end=o + pd.Timedelta(days=1), periods=50), "y": 1.0})
    with pytest.raises(SystemExit, match="timing"):
        L.lgbm_task(("total", o, "H", train, train.iloc[:0], [], {"hmax": 28, "lgbm_grid": {"inner_windows": 3, "inner_step": 7}}, None))


def test_sales_after_the_origin_never_change_a_forecast():
    rng = np.random.default_rng(0)
    ds = pd.date_range("2015-01-01", "2016-03-31", freq="D")
    y = 100 + 10 * np.sin(np.arange(len(ds)) * 2 * np.pi / 7) + rng.normal(0, 2, len(ds))
    s = pd.DataFrame({"ds": ds, "y": y})
    o = pd.Timestamp("2016-02-29")
    poisoned = s.assign(y=np.where(s.ds > o, 1e9, s.y))
    F = L.day_features(toy_calendar("2014-01-01", "2016-03-31"))
    days = pd.date_range(o + pd.Timedelta(days=1), periods=28)
    outs = []
    for frame in (s, poisoned):
        h = L.history_at(frame, o)
        assert h.ds.max() == o
        X = {m: (L.arima_X(F, "total/total", pd.DatetimeIndex(h.ds), f), L.arima_X(F, "total/total", days, f))
             for m, f in (("arimax", "pub"), ("arimax_s", "s"), ("arimax_e", "e"))}
        outs.append(L.stat_task(("total/total", o, h.ds.max(), h.y.to_numpy(), X, 28))[2])
    for m in outs[0]:
        np.testing.assert_array_equal(outs[0][m], outs[1][m])
    assert set(outs[0]) == {"seasonal_naive_7", "ets", "arima", "arimax", "arimax_s", "arimax_e"}


def test_seasonal_naive_repeats_the_last_week():
    y = np.arange(1.0, 22.0)
    assert L.seasonal_naive(y, 9).tolist() == [15, 16, 17, 18, 19, 20, 21, 15, 16]


def test_percent_change_and_its_interval():
    A = np.full((3, 8), 0.9)
    B = np.full((3, 8), 1.0)
    W = np.ones((3, 8))
    est, lo, hi = L.pct_interval(A, B, W, 200, 0, False)
    assert est == pytest.approx(-0.1) and lo == pytest.approx(-0.1) and hi == pytest.approx(-0.1)
    rng = np.random.default_rng(1)
    B = 1 + rng.random((1, 8))                       # one series: only origins are resampled
    A = B * 0.8
    est, lo, hi = L.pct_interval(A, B, np.ones((1, 8)), 500, 0, False)
    assert est == pytest.approx(-0.2) and lo == pytest.approx(-0.2) and hi == pytest.approx(-0.2)
    A = np.array([[1.0] * 8, [3.0] * 8]); B = np.ones((2, 8)); W = np.array([[3.0] * 8, [1.0] * 8])
    assert L.pct_interval(A, B, W, 10, 0, True)[0] == pytest.approx((0.75 * 1 + 0.25 * 3) - 1)
    assert L.pct_interval(A, B, W, 10, 0, False)[0] == pytest.approx(1.0)


def test_the_kind_refuses_a_reserved_day_in_a_development_run_and_a_wrong_replication_origin():
    spec = D.resolve("m5_levels")
    nodes = pd.DataFrame({"unique_id": "total/total", "ds": pd.date_range("2016-05-01", "2016-05-23"), "y": 1.0})
    resolved = {"params": {}, "horizons": list(range(1, 29)), "gap": 0, "seed": 0, "kind": "rq1_m5_levels"}
    with pytest.raises(SystemExit, match="reserved"):
        L.run_m5_levels(resolved, spec, None, None, nodes, [pd.Timestamp("2016-04-24")], None)
    resolved["params"] = {"replication": True}
    with pytest.raises(SystemExit, match="replication"):
        L.run_m5_levels(resolved, spec, None, None, nodes, [pd.Timestamp("2016-04-24")], None)


def test_the_development_configs_stay_before_the_reserved_block(tmp_path):
    from forecast_worker.calendar import CALENDARS
    spec = D.resolve("m5_levels")
    for name in ("rq1_m5_levels.json", "rq1_m5_levels_small.json"):
        cfg = harness.load_config(D.REPO / "forecast_worker/experiments/configs" / name)
        r = harness.resolve_config(cfg)
        cal = CALENDARS[r["frequency"]]
        o = harness.place_origins(r, cal, pd.Timestamp(spec.reserved_start) - cal.step)
        assert str(o[-1].date()) == "2016-04-24" and len(o) == 8 and [str(x.date()) for x in o] == T1_ORIGINS
        assert o[-1] + cal.periods(28) < pd.Timestamp(spec.reserved_start)
    bad = json.loads((D.REPO / "forecast_worker/experiments/configs/rq1_m5_levels.json").read_text())
    bad["origins"]["last"] = "2016-05-22"
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="RESERVED"):
        harness.run(p, out=tmp_path / "out")


@pytest.mark.skipif(not (D.data_dir() / "m5/extracted/sales_train_evaluation.csv").exists(), reason="M5 files not on disk")
def test_level_nodes_equal_the_harness_aggregation_on_the_subset():
    sub = {"n_items": 100, "seed": 20261112}
    lv, _ = D.load_m5_levels(D.data_dir(), sub)
    panel, _ = D.load_m5(D.data_dir(), sub)
    spec = D.resolve("m5")
    agg = harness.aggregate(panel, spec)
    agg = agg[agg.level.isin(L.LEVELS)]
    a = agg[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"], ignore_index=True)
    b = lv[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"], ignore_index=True)
    assert sorted(a.unique_id.unique()) == sorted(b.unique_id.unique()) and a.unique_id.nunique() == 154
    m = a.merge(b, on=["unique_id", "ds"], how="outer", suffixes=("_h", "_l"))
    # the harness sums items from their first sale; the level loader drops a node's leading zero days: same values
    assert (m.y_h.fillna(0) == m.y_l.fillna(0)).all()
