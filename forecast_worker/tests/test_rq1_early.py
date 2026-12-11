"""P10 (PROTOCOL.md section 15): timing, control construction and determinism of experiments/rq1_early.py.
Synthetic data only."""
import math

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import rq1_data as RD
from forecast_worker.experiments import rq1_early as R

P = {"k": [0, 1], "train_start": "2006-01-01", "history_start": "2005-01-01", "placebo_seeds": [1, 2], "shifts_months": [7]}
SPEC = {"target_source": "synthetic", "target": "Y", "signal": "S", "weekly": False, "issue_day": 8}


def _utc(x):
    return pd.Timestamp(x, tz="UTC")


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2003-01-01", "2015-12-01", freq="MS")
    s = np.exp(np.cumsum(rng.normal(0, 0.02, len(months))) + 4)
    season = 1 + 0.1 * np.sin(2 * np.pi * months.month / 12)
    y = 1000 * season * s ** 0.8 * np.exp(rng.normal(0, 0.01, len(months)))
    trows, srows = [], []
    for p, yv, sv in zip(months, y, s):
        first = p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=14)         # target: mid next month, revised a month later
        trows += [{"indicator_id": "Y", "period": p, "value": yv * 0.99, "available_at": _utc(first)},
                  {"indicator_id": "Y", "period": p, "value": yv, "available_at": _utc(first + pd.Timedelta(days=30))}]
        srows.append({"indicator_id": "S", "period": p, "value": sv, "available_at": _utc(p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=3))})
    return pd.DataFrame(trows), pd.DataFrame(srows)


def _run(tv, sg, months, k=None):
    p = dict(P, k=k or P["k"])
    return pd.DataFrame(R.forecasts_for_pair("X", SPEC, p, tv, sg, [pd.Timestamp(m) for m in months], {}))


def _pick(df, model, k):
    return float(df[(df.model == model) & (df.k == k)].forecast.iloc[0])


def test_issue_dates():
    assert R.issue_date("2014-01-01", 0, 8) == _utc("2014-02-08")
    assert R.issue_date("2014-01-01", 1, 8) == _utc("2014-01-08")
    assert R.issue_date("2014-01-01", 3, 15) == _utc("2013-11-15")


def test_value_published_after_issue_date_does_not_change_forecast():
    tv, sg = synthetic()
    T, k = "2014-01-01", 0
    I = R.issue_date(T, k, 8)
    base = _run(tv, sg, [T], [k])
    # (a) the signal for month T and an earlier month revised one second after the issue date
    late_sig = pd.concat([sg, pd.DataFrame([
        {"indicator_id": "S", "period": pd.Timestamp(T), "value": 999.0, "available_at": I + pd.Timedelta(seconds=1)},
        {"indicator_id": "S", "period": pd.Timestamp("2013-06-01"), "value": 1.0, "available_at": I + pd.Timedelta(days=40)}])], ignore_index=True)
    # (b) a target vintage revising L and T-12 published after the issue date
    late_t = pd.concat([tv, pd.DataFrame([
        {"indicator_id": "Y", "period": pd.Timestamp("2013-12-01"), "value": 5.0, "available_at": I + pd.Timedelta(days=1)},
        {"indicator_id": "Y", "period": pd.Timestamp("2013-01-01"), "value": 5.0, "available_at": I + pd.Timedelta(days=1)}])], ignore_index=True)
    after = _run(tv, late_sig, [T], [k])
    after_t = _run(late_t, sg, [T], [k])
    for m in ("M0", "M1", "snaive", "ets"):
        assert _pick(after, m, k) == pytest.approx(_pick(base, m, k), rel=0, abs=0)
        assert _pick(after_t, m, k) == pytest.approx(_pick(base, m, k), rel=0, abs=0)
    # the same change published ON the issue date is used: the test is not vacuous
    early_sig = pd.concat([sg[sg.period != pd.Timestamp(T)], pd.DataFrame([
        {"indicator_id": "S", "period": pd.Timestamp(T), "value": 999.0, "available_at": I}])], ignore_index=True)
    assert _pick(_run(tv, early_sig, [T], [k]), "M1", k) != _pick(base, "M1", k)


def test_training_rows_use_their_own_issue_date():
    """A signal value for training month t published after I(t, k) (but before the forecast's issue date) is not used
    for that training row: the k = 1 feature row for 2013-06 must not see month 2013-06 itself."""
    tv, sg = synthetic()
    cal = R.release_calendar(tv, False)
    tab = R.feature_table(sg, [pd.Timestamp("2013-06-01")], 1, 8, cal, False)
    row = tab.loc[pd.Timestamp("2013-06-01")]
    assert row["s_period"] == "2013-05-01"                     # issue 2013-06-08: June not yet available
    assert pd.Timestamp(row["s_available"]) <= R.issue_date("2013-06-01", 1, 8)
    tab0 = R.feature_table(sg, [pd.Timestamp("2013-06-01")], 0, 8, cal, False)
    assert tab0.loc[pd.Timestamp("2013-06-01"), "s_period"] == "2013-06-01"


def test_weekly_month_mean_only_when_month_complete():
    weeks = pd.date_range("2012-01-02", "2014-03-31", freq="7D")
    vals = np.linspace(2.0, 4.0, len(weeks))
    s = pd.DataFrame({"value": vals, "available_at": [_utc(w + pd.Timedelta(days=2)) for w in weeks]}, index=weeks)
    wk = R._month_weeks(pd.DatetimeIndex(weeks))
    jan = wk[pd.Timestamp("2014-01-01")]
    full = R.signal_features(s, "2014-01-01", "2013-12-01", True, wk)
    assert full["s_period"] == "2014-01-01"
    m = s.loc[jan, "value"].mean()
    assert full["f1"] == pytest.approx(math.log(m) - math.log(s.loc[wk[pd.Timestamp("2013-12-01")], "value"].mean()))
    part = R.signal_features(s[s.index <= jan[1]], "2014-01-01", "2013-12-01", True, wk)
    assert part["s_period"] == str(jan[1].date())                # latest week, not a partial-month mean


def test_shifted_copy_construction():
    _, sg = synthetic()
    sh = R.shifted_vintages(sg, 7, False)
    fin, fr = RD.latest(sg).set_index("period"), RD.first_release(sg).set_index("period")
    for p in [pd.Timestamp("2010-05-01"), pd.Timestamp("2014-11-01")]:
        r = sh[sh.period == p].iloc[0]
        assert r.value == fin.at[p - pd.DateOffset(months=7), "value"]
        assert r.available_at == fr.at[p, "available_at"]
    assert sh.period.min() == pd.Timestamp("2003-08-01")         # no source value before the first month + 7
    weeks = pd.date_range("2012-01-02", "2014-03-31", freq="7D")
    wv = pd.DataFrame({"indicator_id": "W", "period": weeks, "value": np.arange(len(weeks), dtype=float) + 1,
                       "available_at": [_utc(w + pd.Timedelta(days=2)) for w in weeks]})
    shw = R.shifted_vintages(wv, 13, True).set_index("period")
    w = pd.Timestamp("2014-03-03")
    src = weeks[weeks <= w - pd.DateOffset(months=13)].max()
    assert shw.at[w, "value"] == wv.set_index("period").at[src, "value"]


def test_placebo_construction():
    _, sg = synthetic()
    a, b, c = (R.control_vintages(sg, f"placebo{s}", False) for s in (1, 1, 2))
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a.value, c.value)
    fr = RD.first_release(sg).set_index("period")["available_at"]
    assert (a.set_index("period")["available_at"] == fr.reindex(a.period).to_numpy()).all()   # real release dates
    d = np.diff(np.log(a.sort_values("period").value.to_numpy()))
    real = np.diff(np.log(RD.latest(sg).sort_values("period").value.to_numpy()))
    assert 0.5 < d.std() / real.std() < 2.0                        # step s.d. of the real signal


def test_same_seed_same_output():
    tv, sg = synthetic()
    x = _run(tv, sg, ["2014-01-01", "2014-06-01"])
    y = _run(tv, sg, ["2014-01-01", "2014-06-01"])
    pd.testing.assert_frame_equal(x, y)
    assert set(x.model) >= {"M0", "M1", "snaive", "ets", "ceiling", "placebo1", "placebo2", "shift7"}
