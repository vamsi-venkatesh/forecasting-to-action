"""D11 Part B (iowa_leading): timing cut, leads >= h, placebo availability, one-SE rule, determinism. Synthetic data."""
import numpy as np
import pandas as pd

from forecast_worker.experiments import iowa_leading as L


def _vint(seed=0, delay_days=15, neg=False):
    rng = np.random.default_rng(seed)
    per = pd.date_range("2010-01-01", "2026-09-01", freq="MS")
    rows = []
    for ind in ("A", "B"):
        x = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(per))))
        if neg and ind == "B":
            x = x - 100.0
        avail = (per + pd.offsets.MonthEnd(0) + pd.Timedelta(days=delay_days)).tz_localize("UTC")
        rows.append(pd.DataFrame({"indicator_id": ind, "period": per, "value": x, "available_at": avail}))
    return pd.concat(rows, ignore_index=True)


def test_no_row_after_the_cut_is_read():
    v = _vint()
    kd = L.kinds(v)
    t = pd.Timestamp("2020-06-01")
    a, seen = L.indicator_slots(v, t, ["A", "B"], kd)
    assert seen <= L.cut(t)
    poisoned = v.copy()
    late = poisoned.available_at > L.cut(t)
    poisoned.loc[late, "value"] = 1e9
    # a revision published after the cut, for an old period, must not be read either
    rev = v[(v.period == pd.Timestamp("2020-01-01"))].assign(value=1e9, available_at=L.cut(t) + pd.Timedelta(seconds=1))
    poisoned = pd.concat([poisoned, rev], ignore_index=True)
    b, _ = L.indicator_slots(poisoned, t, ["A", "B"], kd)
    assert np.array_equal(a, b, equal_nan=True)
    # with a 15-day delay period t is not published at its cut (month end + 10 days): slot 0 carries period t - 1
    assert a[0, 0] == a[0, 1]


def test_lead_at_least_h():
    ids = ["A", "B"]
    for h in L.HORIZONS:
        cols = L.columns(h, ids)
        leads = [int(c.rsplit("lead", 1)[1]) for c in cols if "|lead" in c]
        assert min(leads) == h and max(leads) == 12
        slots = np.arange(30 * 2 * 12, dtype=float).reshape(30, 2, 12)
        z = np.linspace(0.0, 1.0, 30)
        X = L.design(np.array([25]), h, z, slots)
        assert X.shape[1] == len(cols)
        # indicator block = slots j = 0..12-h of origin 25, i.e. periods t .. t-(12-h) = leads h..12 of target t+h
        assert np.array_equal(X[0, 23:], slots[25][:, : 13 - h].reshape(-1))


def test_placebo_keeps_availability_dates():
    v = _vint(neg=True)
    p = L.placebo_set(v, 3)
    from forecast_worker.experiments import rq1_data as RD
    a = RD.first_release(v)[["indicator_id", "period", "available_at"]].sort_values(["indicator_id", "period"]).reset_index(drop=True)
    b = p[["indicator_id", "period", "available_at"]].sort_values(["indicator_id", "period"]).reset_index(drop=True)
    assert a.equals(b)
    assert not np.allclose(p.sort_values(["indicator_id", "period"]).value.to_numpy(), v.sort_values(["indicator_id", "period"]).value.to_numpy())
    assert L.placebo_set(v, 3).equals(p)


def test_one_se_picks_the_larger_penalty():
    alphas = np.array([1.0, 0.5, 0.25, 0.1, 0.05])
    mean = np.array([2.0, 1.15, 1.08, 1.0, 1.02])
    se = np.full(5, 0.1)
    assert L.one_se(alphas, mean, se) == 2          # 1.08 <= 1.0 + 0.1, the largest such alpha is 0.25
    assert alphas[L.one_se(alphas, mean, se)] > alphas[int(np.argmin(mean))]


def test_deterministic_rerun():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(70, 40))
    y = X[:, 0] * 0.8 + rng.normal(0, 0.5, 70)
    p1, c1, a1, _ = L.lasso_fit(X, y)
    p2, c2, a2, _ = L.lasso_fit(X, y)
    assert a1 == a2 and np.array_equal(c1, c2)
    assert c1[0] != 0
    assert np.array_equal(p1(X[:3]), p2(X[:3]))


def test_indicator_sets_of_d11_1():
    from forecast_worker.experiments import iowa_sources as IS
    assert L.SETS["main"] == ("F2", "F3", "F4", "F5", "F6") and L.SETS["f7"] == L.SETS["main"] + ("F7",)
    rows = [{"indicator_id": f["id"], "period": pd.Timestamp("2020-01-01"), "value": 1.0,
             "available_at": pd.Timestamp("2020-02-01", tz="UTC")} for f in IS.FACTORS]
    v = pd.DataFrame(rows)
    gid = {f["id"]: f["group"] for f in IS.FACTORS}
    main = L.select_set(v, "main")
    assert set(main.indicator_id.map(gid)) == set(L.SETS["main"]) and len(main) == 16
    assert len(L.select_set(v, "f7")) == 22
    assert L.resolved({}, "main") != L.resolved({}, "f7")
