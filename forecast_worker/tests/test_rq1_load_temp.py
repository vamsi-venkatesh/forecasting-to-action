"""P16 (PROTOCOL.md §21) tests on synthetic data: (a) timing of the day-ahead features and forecasts, (b) the permuted
temperature control, (c) same seed -> same output, (d) one hand-computed capacity cost, (e) the error pool of the
capacity quantile uses only earlier days; plus the holiday reader, the bootstrap and the configs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_worker.evaluate import LGBM_PARAMS
from forecast_worker.experiments import harness, load_temp_data as LT, rq1_load_temp as R
from forecast_worker.calendar import CALENDARS

CONFIGS = Path(__file__).resolve().parents[1] / "experiments" / "configs"


def toy(seed=0, n_days=430):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2004-01-01", periods=n_days, freq="D")
    t = np.arange(n_days * 24)
    T = (55 + 20 * np.sin(2 * np.pi * t / 8760 - 1.8) + 8 * np.sin(2 * np.pi * t / 24 - 2) + rng.normal(0, 3, len(t))).reshape(n_days, 24)
    Y = 1000 + 15 * np.maximum(T - 65, 0) ** 1.2 + 10 * np.maximum(50 - T, 0) + 80 * np.sin(2 * np.pi * (t % 24) / 24).reshape(n_days, 24) \
        + rng.normal(0, 20, (n_days, 24))
    return days, Y, T


def srcs_for(days, T, seed=5):
    perm = R.permute_days(days, seed)
    return {"chosen": R.temp_sources(T, perm, 11, 3), "mean": R.temp_sources(T + 1.0, perm, 11, 0)}


PARAMS = {**LGBM_PARAMS, "n_estimators": 40}


def task(days, Y, srcs, ms="2005-02-01"):
    return R.zone_month_task((1, pd.Timestamp(ms), Y, srcs, days, [pd.Timestamp("2005-02-21")], PARAMS,
                              pd.Timestamp("2005-02-01"), pd.Timestamp("2005-02-28")))


# ------------------------------------------------------------------------------------------------ (a) timing
def test_values_after_day_d_minus_1_do_not_change_h_or_h_tlag_but_temperature_of_d_changes_h_t():
    days, Y, T = toy()
    srcs = srcs_for(days, T)
    base = task(days, Y, srcs)
    D = int(days.get_loc(pd.Timestamp("2005-02-14")))
    k = int(np.flatnonzero(base["days"] == D)[0])
    # load and every temperature series changed from the first hour of D on
    Y2 = Y.copy(); Y2[D:] = Y2[D:] * 1.5 + 300
    s2 = {r: {n: a.copy() for n, a in s.items()} for r, s in srcs.items()}
    for s in s2.values():
        for a in s.values():
            a[D:] += 12.0
    alt = task(days, Y2, s2)
    for m in ("lgbm:H", "lgbm:H+Tlag", "lgbm:H+Tlag@mean", R.SNAIVE):
        assert np.array_equal(base["fc"][m][k], alt["fc"][m][k]), m
    # only the temperature of day D changed (observed series): H+T moves, H and H+Tlag do not
    s3 = {r: {n: a.copy() for n, a in s.items()} for r, s in srcs.items()}
    s3["chosen"]["obs"][D] += 15.0
    t3 = task(days, Y, s3)
    assert not np.array_equal(base["fc"]["lgbm:H+T"][k], t3["fc"]["lgbm:H+T"][k])
    assert np.array_equal(base["fc"]["lgbm:H"][k], t3["fc"]["lgbm:H"][k])
    assert np.array_equal(base["fc"]["lgbm:H+Tlag"][k], t3["fc"]["lgbm:H+Tlag"][k])
    assert all(p["ok"] for p in base["probe"].values())


def test_features_read_load_only_before_d():
    days, Y, T = toy(n_days=40)
    cal = R.calendar_cols(days, [])
    d = 20
    a = R.features(Y, cal, np.array([d]), T, T, T)
    Y2 = Y.copy(); Y2[d:] = -1
    b = R.features(Y2, cal, np.array([d]), T, T, T)
    assert np.array_equal(a, b)
    assert a.shape == (24, len(R.BASE_COLS) + len(R.TLAG_COLS) + len(R.TDAY_COLS))
    assert np.array_equal(a[:, 4], Y[d - 1]) and np.array_equal(a[:, 6], Y[d - 7])     # L1, L7 same hour
    assert a[0, len(R.BASE_COLS) + len(R.TLAG_COLS) + 1] == T[d - 1, 23]                 # hour 1: the hour before = D-1 h24
    assert a[5, len(R.BASE_COLS) + len(R.TLAG_COLS) + 3] == T[d, 2]                      # hour 6: three hours before = h3
    with pytest.raises(SystemExit):
        R.features(Y, cal, np.array([3]))


def test_simulated_temperature_has_the_stated_sizes_and_day_d_minus_1_hours_are_observed():
    days, Y, T = toy(n_days=1500)
    for sd in R.SIM_SDS:
        e = R.noisy(T, sd, 1, 2) - T
        assert abs(e.std() - sd) < 0.05 * sd
        assert abs(e.mean(axis=1).std() - np.sqrt(sd ** 2 / 2 + sd ** 2 / 2 / 24)) < 0.1 * sd   # day-level part present
    src = R.temp_sources(T, R.permute_days(days, 1), 3, 4)
    cal = R.calendar_cols(days, [])
    X = R.variant_features("H+Tsim4", Y, cal, np.array([30]), src)
    nb = len(R.BASE_COLS) + len(R.TLAG_COLS)
    assert np.array_equal(X[:, len(R.BASE_COLS)], T[29])               # Tlag observed
    assert np.array_equal(X[:, nb], src["sim4"][30])                    # T of D noisy
    assert X[0, nb + 1] == T[29, 23]                                    # hour before hour 1 = observed D-1


# ------------------------------------------------------------------------------------------------ (b) permutation
def test_permuted_control_keeps_each_months_days_and_each_days_profile():
    days, Y, T = toy(n_days=400)
    p = R.permute_days(days, 7)
    Tp = R.temp_sources(T, p, 1, 1)["perm"]
    month = np.asarray(days.year * 100 + days.month)
    assert (month[p] == month).all() and np.array_equal(np.sort(p), np.arange(len(days)))
    for d in range(len(days)):
        assert np.array_equal(Tp[d], T[p[d]])                           # a whole 24-hour profile moved
    for m in np.unique(month):
        i = month == m
        assert np.array_equal(np.sort(Tp[i], axis=0), np.sort(T[i], axis=0))
    assert (p != np.arange(len(days))).mean() > 0.9
    assert R.check_perm(days, p)["ok"]


# ------------------------------------------------------------------------------------------------ (c) seeds
def test_same_seed_same_output():
    days, Y, T = toy()
    a, b = task(days, Y, srcs_for(days, T, 5)), task(days, Y, srcs_for(days, T, 5))
    for m in a["fc"]:
        assert np.array_equal(a["fc"][m], b["fc"][m]), m
    c = task(days, Y, srcs_for(days, T, 6))
    assert not np.array_equal(a["fc"]["lgbm:H+T~perm"], c["fc"]["lgbm:H+T~perm"])
    assert np.array_equal(R.noisy(T, 4, 1, 2), R.noisy(T, 4, 1, 2)) and not np.array_equal(R.noisy(T, 4, 1, 2), R.noisy(T, 4, 2, 2))
    A = np.random.default_rng(0).gamma(2, 1, (3, 50))
    B = A * 1.1
    assert R.block_bootstrap_pct(A, B, 300, 0) == R.block_bootstrap_pct(A, B, 300, 0)
    est, lo, hi = R.block_bootstrap_pct(A, A, 200, 0)
    assert est == 0 and abs(lo) < 1e-12 and abs(hi) < 1e-12
    est, lo, hi = R.block_bootstrap_pct(B, A, 200, 0)
    assert abs(est - 0.1) < 1e-12 and abs(lo - 0.1) < 1e-9


# ------------------------------------------------------------------------------------------------ (d), (e) capacity
def cost_frame(n_pool=60, extra=1, y_last=None, later=None):
    """One zone, one method, f = 100 everywhere; pool day d has y = 100 (1 + d / 100) in every hour."""
    n = n_pool + extra
    days = pd.date_range("2005-01-01", periods=n, freq="D")
    Y = np.array([[100 * (1 + d / 100)] * 24 for d in range(n)], float)
    Y[n_pool] = y_last if y_last is not None else np.r_[np.full(12, 150.0), np.full(12, 140.0)]
    if later is not None:
        Y[n_pool + 1:] = later
    fc = pd.DataFrame({"zone": 1, "method": "m", "d": np.repeat(np.arange(n), 24), "hour": np.tile(np.arange(1, 25), n),
                       "yhat": 100.0, "y": Y.ravel()})
    fc["ds"] = days[fc.d.to_numpy()]
    fc["valid"] = LT_valid(fc.y.to_numpy())
    return fc, days[n_pool]


def LT_valid(y):
    return R.valid_target(y)


def test_capacity_cost_by_hand():
    fc, D = cost_frame()
    C, chk = R.capacity_cost(fc, D, D)
    got = C.set_index("ratio").cost.to_dict()
    # pool: 60 days x 6 hours of e = d / 100. Ratio 3, tau 0.75: position 269.25 -> 0.44 + 0.25 x 0.01 = 0.4425,
    # C = 144.25; hours 1-12 y = 150: 3 x 5.75; hours 13-24 y = 140: 1 x 4.25 -> 12 x 17.25 + 12 x 4.25 = 258.
    assert got[3.0] == pytest.approx(258.0)
    # ratio 1, tau 0.5: position 179.5 -> 0.295, C = 129.5: 12 x 20.5 + 12 x 10.5 = 372
    assert got[1.0] == pytest.approx(372.0)
    # ratio 10, tau 10/11: position 326.36 -> 0.54 (both neighbours), C = 154: 12 x 4 + 12 x 14 = 216
    assert got[10.0] == pytest.approx(216.0)
    cov = C.set_index("ratio").coverage.to_dict()
    assert cov[3.0] == 0.5 and cov[1.0] == 0.0 and cov[10.0] == 1.0
    assert chk["capacity_never_negative"] and chk["pool_uses_only_earlier_days"] and chk["min_errors_in_a_quantile_pool"] == 360


def test_capacity_pool_uses_only_days_before_d():
    fc, D = cost_frame(extra=3)
    base = R.capacity_cost(fc, D, D)[0]
    fc2, _ = cost_frame(extra=3, later=1e6)                            # days after D wildly different
    assert np.array_equal(base.cost.to_numpy(), R.capacity_cost(fc2, D, D)[0].cost.to_numpy())
    fc3 = fc.copy()                                                      # day D's own load changes only its cost
    i = fc3.ds == D
    fc3.loc[i, "y"] = 144.25
    c3 = R.capacity_cost(fc3, D, D)[0].set_index("ratio").cost
    assert c3[3.0] == pytest.approx(0.0)                                 # C from the earlier pool alone = 144.25
    fc4 = fc.copy()                                                      # an earlier day does change the quantile
    fc4.loc[fc4.d == 0, "y"] = 1000.0                                   # rank shift moves every quantile
    assert not np.array_equal(base.cost.to_numpy(), R.capacity_cost(fc4, D, D)[0].cost.to_numpy())
    fc5, D5 = cost_frame(n_pool=59)
    with pytest.raises(SystemExit, match="fewer than 60"):
        R.capacity_cost(fc5, D5, D5)


# ------------------------------------------------------------------------------------------------ data and configs
def test_holiday_reader(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text(',2004,2005\nNew Year\'s Day,"Thursday, January 1","Friday, December 31, 2004"\n'
                 'Labor Day,"Monday, September 6",\n')
    assert LT.parse_holidays(p) == [pd.Timestamp("2004-01-01"), pd.Timestamp("2004-09-06"), pd.Timestamp("2004-12-31")]


def test_hong_design_columns():
    days, Y, T = toy(n_days=30)
    X = R.hong_design(T, days, np.arange(10, 12))
    assert X.shape == (48, 2 + 12 + 168 + 3 * (1 + 12 + 24))
    f = R.fit_predict_hong(Y, T, days, np.arange(0, 25), np.array([26, 27]))
    assert f.shape == (2, 24) and np.isfinite(f).all()


@pytest.mark.parametrize("name,n,first,last", [("rq1_load_temp", 911, "2006-01-01", "2008-06-29"),
                                               ("rq1_load_temp_small", 90, "2006-01-01", "2006-03-31")])
def test_configs_give_one_origin_per_scored_day(name, n, first, last):
    cfg = json.loads((CONFIGS / f"{name}.json").read_text())
    res = harness.resolve_config(cfg)
    o = harness.place_origins(res, CALENDARS["daily"], pd.Timestamp("2008-06-29"))
    want = pd.date_range(pd.Timestamp(first) - pd.Timedelta(days=1), pd.Timestamp(last) - pd.Timedelta(days=1))
    assert list(o) == list(want) and len(o) == n
    assert res["params"]["score_start"] == first and res["params"]["score_end"] == last and res["seed"] == 0
    assert set(res["params"]["zones"]) <= set(LT.ZONES) and 2 not in LT.ZONES and 7 not in LT.ZONES
    if name.endswith("small"):
        assert res["params"]["zones"] == [1, 9, 18]
