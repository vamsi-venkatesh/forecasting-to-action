"""D11 Part A (iowa_factors2): price features use no week after the origin, the permutation stays in the category and is
fixed by its seed, per-series added columns in the global model (same training rows; as-of for every target week)."""
import numpy as np
import pandas as pd

from forecast_worker.experiments import iowa_factors2 as F2


def _yd(n=6, T=120, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.poisson(5, (n, T)).astype(float)
    Y[:, :10] = 0
    price = np.repeat(rng.uniform(10, 30, (n, 1)), T, axis=1)
    price[:, 60:] *= 1.05                                      # a list-price change in week 60
    return Y, Y * price


def test_no_price_value_after_the_origin_week_enters_a_feature():
    Y, D = _yd()
    cats = np.array(["a", "a", "b", "b", "b", "c"])
    f = F2.price_features(Y, D, cats)
    for d in (30, 61, 75, 119):
        Y2, D2 = Y.copy(), D.copy()
        Y2[:, d:] = 999.0                                      # weeks >= d (after origin d - 1) changed
        D2[:, d:] = 999.0 * 77.0
        g = F2.price_features(Y2, D2, cats)
        assert np.array_equal(f[:, :, : d + 1], g[:, :, : d + 1], equal_nan=True)
    # the change of week 60 is seen from row 61 (origin 60) on, not in row 60
    assert np.isnan(f[5, 0, 60]) or f[5, 5, 61] == 0.0
    assert f[5, 5, 62] == 1.0


def test_permutation_stays_in_the_category_and_is_fixed_by_seed():
    cats = np.array(list("aabbbbccd"))
    for s in F2.PERM_SEEDS:
        p = F2.permutation(cats, s)
        assert sorted(p) == list(range(len(cats)))
        assert (cats[p] == cats).all()
        assert np.array_equal(p, F2.permutation(cats, s))
    assert not np.array_equal(F2.permutation(cats, 1), F2.permutation(cats, 2))


def test_variants_and_tests():
    names = [v for v, _ in F2.variants()]
    assert names[:4] == ["H", "H+P", "H+W1", "H+W1+P"] and len(names) == 11
    for g, (a, b, ctrl) in F2.GROUP_TESTS.items():
        assert a in names and b in names and all(c in names for c in ctrl)


def test_selection_origins_every_second_week_of_the_tuning_year():
    from forecast_worker.experiments import iowa_ops as O
    weeks = O.weeks_axis()
    o = F2.selection_origins(weeks)
    assert len(o) == 26 and str(weeks[o[0]].date()) == "2023-11-06" and set(np.diff(o)) == {2}
    assert weeks[o[-1]] < pd.Timestamp("2024-11-04") and str(weeks[o[-1]].date()) == "2024-10-21"


def test_per_series_exog_rows_and_future():
    from forecast_worker.scale.globalml import Exog
    ds = pd.date_range("2024-01-01", periods=6, freq="7D")
    t = pd.DataFrame({"ds": np.tile(ds, 2), "unique_id": np.repeat(["x", "y"], 6),
                      "p": np.r_[np.arange(6), 10 + np.arange(6)].astype(float), "cal": np.tile(np.arange(6) * 100.0, 2)})
    e = Exog(t.set_index("ds"), known=["cal"])
    assert e.per_series
    r = e.rows(np.array([ds[2], ds[3]]), np.array(["y", "x"]))
    assert r.p.tolist() == [12.0, 3.0]
    X = e.future(np.array([0, 1]), ds[1].to_datetime64(), pd.Timedelta(weeks=1), 2, np.array(["x", "y"]))
    # as-of column p: the row of origin + 1 for both target weeks; known column cal: its own target week
    assert X.p.tolist() == [2.0, 2.0, 12.0, 12.0]
    assert X.cal.tolist() == [200.0, 300.0, 200.0, 300.0]
    # a per-period table is read as before
    e2 = Exog(pd.DataFrame({"cal": np.arange(6.0)}, index=ds), known=["cal"])
    assert not e2.per_series and e2.rows(np.array([ds[4]])).cal.tolist() == [4.0]


def test_same_training_rows_across_variants():
    """The global model's training frame has the same (series, ds, y) rows with and without per-series columns, and
    row (series, ds) carries the table's value of (series, ds)."""
    from forecast_worker.calendar import WEEKLY
    from forecast_worker.scale.globalml import Exog, GlobalLGBM
    from forecast_worker.scale.panel import from_frame
    rng = np.random.default_rng(3)
    ds = pd.date_range("2020-01-06", periods=140, freq="7D")
    ids = np.repeat(["a", "b", "c"], len(ds))
    f = pd.DataFrame({"unique_id": ids, "ds": np.tile(ds, 3), "y": rng.poisson(4, 3 * len(ds)).astype(float),
                      "available_at": pd.to_datetime(np.tile(ds + pd.Timedelta(days=7), 3), utc=True)})
    p = from_frame(f, now=pd.Timestamp("2030-01-01", tz="UTC"))
    o = ds[120].to_datetime64()
    cut = pd.Timestamp(ds[121], tz="UTC").value
    obj = {"objective": "regression"}
    t = pd.DataFrame({"ds": np.tile(ds, 3), "unique_id": ids, "p": np.arange(3 * len(ds), dtype=float)})
    d0, _, _, _ = GlobalLGBM(p, WEEKLY, 0, 2, 1, obj)._frame(o, cut, None)
    d1, _, _, _ = GlobalLGBM(p, WEEKLY, 0, 2, 1, obj, exog=Exog(t.set_index("ds")))._frame(o, cut, None)
    assert len(d0) > 0 and d0[["unique_id", "ds", "y"]].equals(d1[["unique_id", "ds", "y"]])
    want = t.set_index(["unique_id", "ds"]).p
    names = np.asarray(p.ids, dtype=object)[d1.unique_id.to_numpy()]
    assert np.array_equal(d1.p.to_numpy(), want.reindex(pd.MultiIndex.from_arrays([names, d1.ds])).to_numpy(np.float32))


def test_target_in_year1_is_left_out():
    err = pd.DataFrame({"origin": ["2024-10-07", "2024-10-07", "2024-10-21", "2024-10-21"], "horizon": [1, 2, 1, 2],
                        "series": "x", "loss": 1.0})
    out = F2.tuning_targets_only(err)
    assert out[["origin", "horizon"]].values.tolist() == [["2024-10-07", 1], ["2024-10-07", 2], ["2024-10-21", 1]]


def test_driver_spec():
    assert F2.driver_spec("H+P") == {"p": "real"}
    assert F2.driver_spec("H+W1") == {"w1": "real"}
    assert F2.driver_spec("H+W1+P") == {"w1": "real", "p": "real"}
    import pytest
    with pytest.raises(SystemExit):
        F2.driver_spec("H")
