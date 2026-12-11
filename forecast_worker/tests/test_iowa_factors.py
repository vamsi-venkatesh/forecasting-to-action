"""Addition D9 (PROTOCOL_IOWA_OPS.md): factor timing, calendar values, placebo determinism, and the H = recorded path
property of the global model's added-column extension."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import iowa_factors as F


# ------------------------------------------------------------------------------------------------ timing rule
def _vint():
    """Two monthly series with a revision and a late row; available_at in UTC."""
    rows = []
    for ind, base in (("A", 100.0), ("B", -2.0)):
        for k, p in enumerate(pd.date_range("2022-01-01", "2024-06-01", freq="MS")):
            av = p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10)
            rows.append({"indicator_id": ind, "period": p, "value": base + k, "available_at": av.tz_localize("UTC")})
    return pd.DataFrame(rows)


def test_no_monthly_row_after_the_sunday_of_the_origin_week_is_read():
    v = _vint()
    weeks = pd.date_range("2023-01-02", "2024-03-25", freq="7D")
    base, seen = F.monthly_features(v, weeks, "x:")
    cuts = pd.DatetimeIndex([F.cut_of(d) for d in weeks])
    assert (seen <= cuts).all()
    # a poison row published one second after the cut of one target week: that row must not change
    d = pd.Timestamp("2023-06-12")
    poison = pd.DataFrame([{"indicator_id": "A", "period": pd.Timestamp("2023-05-01"), "value": 1e9,
                            "available_at": F.cut_of(d) + pd.Timedelta(seconds=1)}])
    got, seen2 = F.monthly_features(pd.concat([v, poison], ignore_index=True), weeks, "x:")
    pd.testing.assert_frame_equal(got.loc[:d - pd.Timedelta(days=1)], base.loc[:d - pd.Timedelta(days=1)])
    pd.testing.assert_series_equal(got.loc[d], base.loc[d])
    assert (seen2 <= cuts).all()
    assert got.loc[d + pd.Timedelta(weeks=1), "x:A|level"] == 1e9          # read one week later, as published
    # the cut is the end of the Sunday of the origin week: Monday 00:00 UTC of the target week
    assert F.cut_of(pd.Timestamp("2024-11-04")) == pd.Timestamp("2024-11-04", tz="UTC")


def test_weather_of_a_week_enters_only_after_the_week_has_ended():
    daily = pd.DataFrame({"date": pd.date_range("2024-01-01", "2024-02-25"), "tmax": np.arange(56.0), "tmin": 0.0, "prcp": 0.1, "snow": 0.0})
    w = F.weather_weekly(daily)
    assert (w.available_at == (w.period + pd.Timedelta(days=7)).dt.tz_localize("UTC")).all()
    t = F.weather_features(w, pd.date_range("2024-01-01", "2024-03-04", freq="7D"))
    # row d holds the week d - 1 (available at d 00:00), never week d itself
    assert np.isnan(t.loc["2024-01-01", "w2:tmax_mean"])
    assert t.loc["2024-01-08", "w2:tmax_mean"] == pytest.approx(np.mean(np.arange(7.0)))
    assert t.loc["2024-01-15", "w2:tmax_mean"] == pytest.approx(np.mean(np.arange(7.0, 14.0)))


def test_exog_future_rows_calendar_for_the_target_week_factors_as_of_the_origin():
    from forecast_worker.scale.globalml import Exog
    weeks = pd.date_range("2024-01-01", periods=10, freq="7D")
    tab = pd.DataFrame({"cal": np.arange(10.0), "fac": 100 + np.arange(10.0)}, index=weeks)
    e = Exog(tab, known=["cal"])
    X = e.future(np.array([0, 1]), weeks[3].to_datetime64(), pd.Timedelta(weeks=1), 3)
    assert list(X.ds[:3]) == list(weeks[4:7])
    assert list(X.cal[:3]) == [4.0, 5.0, 6.0]                 # known in advance: the target week's own row
    assert list(X.fac[:3]) == [104.0, 104.0, 104.0]           # as of the origin: row origin + 1 for every target week
    assert len(X) == 6
    r = e.rows(weeks[:2].to_numpy())
    assert list(r.fac) == [100.0, 101.0]


# ------------------------------------------------------------------------------------------------ calendar values
def _row(c, week):
    return c.loc[pd.Timestamp(week)]


def test_calendar_values_on_known_dates():
    c = F.calendar_weekly(pd.date_range("2024-10-28", "2025-05-05", freq="7D"))
    # Thanksgiving 2024-11-28 (Thursday): week of 2024-11-25; announced one and two weeks before
    assert _row(c, "2024-11-25")["w1:thanksgiving|h0"] == 1
    assert _row(c, "2024-11-18")["w1:thanksgiving|h1"] == 1 and _row(c, "2024-11-11")["w1:thanksgiving|h2"] == 1
    assert _row(c, "2024-11-25")["w1:workdays"] == 4
    # Christmas 2024 (Wednesday 25 December): week of 2024-12-23, 4 working days
    assert _row(c, "2024-12-23")["w1:christmas|h0"] == 1 and _row(c, "2024-12-23")["w1:workdays"] == 4
    assert _row(c, "2024-12-16")["w1:christmas|h1"] == 1
    # New Year's Eve 2024 and New Year's Day 2025 in the week of 2024-12-30
    assert _row(c, "2024-12-30")["w1:new_years_eve|h0"] == 1 and _row(c, "2024-12-30")["w1:federal_other|h0"] == 1
    # Easter 2025-04-20 (Sunday): the week of 2025-04-14
    assert F.easter(2025) == pd.Timestamp("2025-04-20") and F.easter(2024) == pd.Timestamp("2024-03-31")
    assert _row(c, "2025-04-14")["w1:easter|h0"] == 1 and _row(c, "2025-04-21")["w1:easter|h0"] == 0
    # Super Bowl 2025-02-09 (Sunday): the week of 2025-02-03
    assert F.super_bowl(2025) == pd.Timestamp("2025-02-09") and F.super_bowl(2021) == pd.Timestamp("2021-02-07")
    assert F.super_bowl(2024) == pd.Timestamp("2024-02-11") and F.super_bowl(2026) == pd.Timestamp("2026-02-08")
    assert _row(c, "2025-02-03")["w1:super_bowl|h0"] == 1
    assert _row(c, "2025-03-17")["w1:st_patricks|h0"] == 1 and _row(c, "2024-10-28")["w1:halloween|h0"] == 1
    assert _row(c, "2025-01-20")["w1:federal_other|h0"] == 1 and _row(c, "2025-01-20")["w1:workdays"] == 4   # MLK day
    assert _row(c, "2024-11-04")["w1:week_of_month"] == 1 and _row(c, "2024-12-30")["w1:week_of_month"] == 5
    # Independence Day 2026 is a Saturday: observed Friday 2026-07-03
    c2 = F.calendar_weekly(pd.date_range("2026-06-29", periods=2, freq="7D"))
    assert _row(c2, "2026-06-29")["w1:workdays"] == 4


def test_w1_control_moves_events_by_26_weeks_and_keeps_working_days():
    weeks = pd.date_range("2023-01-02", "2025-12-29", freq="7D")
    a, b = F.calendar_weekly(weeks), F.calendar_weekly(weeks, shift_events=26)
    ev = [c for c in a.columns if "|h" in c]
    pd.testing.assert_frame_equal(b[ev].iloc[26:].reset_index(drop=True), a[ev].iloc[:-26].reset_index(drop=True))
    assert (a["w1:workdays"] == b["w1:workdays"]).all() and (a["w1:week_of_month"] == b["w1:week_of_month"]).all()


# ------------------------------------------------------------------------------------------------ placebos
def test_placebos_are_deterministic_by_seed_and_keep_availability():
    v = _vint()
    p1, p1b, p2 = F.monthly_placebo(v, 1), F.monthly_placebo(v, 1), F.monthly_placebo(v, 2)
    pd.testing.assert_frame_equal(p1, p1b)
    assert not np.allclose(p1.value, p2.value)
    first = v.sort_values("available_at").drop_duplicates(["indicator_id", "period"])
    m = p1.merge(first, on=["indicator_id", "period"], suffixes=("", "_real"))
    assert (m.available_at == m.available_at_real).all()
    daily = pd.DataFrame({"date": pd.date_range("2020-01-06", periods=400), "tmax": np.sin(np.arange(400.0)), "tmin": 0.0,
                          "prcp": 0.2, "snow": 0.0})
    w = F.weather_weekly(daily)
    a, b, c = F.weather_placebo(w, 3), F.weather_placebo(w, 3), F.weather_placebo(w, 4)
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(a.value, c.value)
    assert (a.available_at.to_numpy() == w.sort_values(["indicator_id", "period"]).available_at.to_numpy()).all()


def test_shifted_control_holds_only_older_rows():
    t = pd.DataFrame({"x": np.arange(60.0)}, index=pd.date_range("2024-01-01", periods=60, freq="7D"))
    s = F.shifted(t, 52)
    assert s.x.iloc[52] == 0.0 and np.isnan(s.x.iloc[51])


def test_variants_are_the_24_of_d9():
    v = F.variants()
    assert len(v) == 24 and v[0] == ("H", [])
    names = [n for n, _ in v]
    assert {"H+W1", "H+W1+W2", "H+W1+W3", "H+W1+W4", "H+W1~shift26"} <= set(names)
    assert sum(n.startswith("H+W1+W3~placebo") for n in names) == 5 and "H+W1+W4~shift52" in names


def test_selection_origins_every_fourth_week_before_4_november_2024():
    weeks = pd.date_range("2012-01-02", "2026-10-19", freq="7D")
    o = F.selection_origins(weeks)
    assert len(o) == 13 and str(weeks[o[0]].date()) == "2023-11-06" and all(b - a == 4 for a, b in zip(o, o[1:]))
    assert weeks[o[-1]] + pd.Timedelta(weeks=2) < pd.Timestamp("2024-11-04")
    assert sum(len(s) for _, s in F.selection_blocks(weeks)) == 13


# ------------------------------------------------------------------------------------------------ H = the recorded path
def _panel(d, n=8, weeks=170, seed=5):
    from forecast_worker.tests.test_scale_path import _write
    return _write(d, n=n, weeks=weeks, seed=seed)


def _hashes(out):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.name != "scale_timing.json"}


def test_h_is_the_default_path_and_added_columns_reach_only_the_global_model(tmp_path):
    from forecast_worker import scale
    from forecast_worker.tests.test_scale_path import ANSWERS, NOW
    params = {"frequency": "weekly", "answers": ANSWERS}
    data = _panel(tmp_path / "in")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    scale.evaluate(data, a, params, now=NOW)
    scale.evaluate(data, b, params, now=NOW)                 # H: the same code path, no added column, same bytes
    assert _hashes(a) == _hashes(b)
    weeks = pd.date_range("2022-01-03", "2026-12-28", freq="7D")
    tab = pd.DataFrame({"ds": weeks, "fac": np.random.default_rng(0).normal(size=len(weeks)).astype(np.float32)})
    p = tmp_path / "exog.parquet"
    tab.to_parquet(p, index=False)
    c = tmp_path / "c"
    c.mkdir()
    scale.evaluate(data, c, {**params, "scale_lgbm_exog": {"path": str(p), "sha256": F._sha(p), "known": []}}, now=NOW)
    fa = pd.read_csv(a / "evaluation_forecasts.csv")
    fc = pd.read_csv(c / "evaluation_forecasts.csv")
    key = ["unique_id", "origin", "horizon", "model", "split"]
    m = fa.merge(fc, on=key, suffixes=("_a", "_c"))
    stat = m[~m.model.isin(["lgbm_global", "r3_fast", "r3_slow"])]
    assert len(stat) and np.allclose(stat.yhat_a, stat.yhat_c, equal_nan=True)      # statistical members untouched
    lg = m[m.model == "lgbm_global"]
    assert len(lg) and not np.allclose(lg.yhat_a, lg.yhat_c)                         # the added column is used
    with pytest.raises(SystemExit):
        scale.evaluate(data, tmp_path / "d", {**params, "scale_lgbm_exog": {"path": str(p), "sha256": "0" * 64, "known": []}}, now=NOW)


def test_live_driver_is_a_fourth_method_and_leaves_the_three_unchanged():
    from forecast_worker.experiments import iowa_ops as O
    rng = np.random.default_rng(6)
    n, Tall, T = 8, 200, 7
    Y = rng.poisson(10, (n, Tall)).astype(float)
    D = Y * 15.0
    F = np.full((n, Tall, 3), 10.0)
    Fd = np.full((n, Tall, 3), 11.0)
    st = {"system": 0.95, "spreadsheet": 2.0, "fixed": 3.0}
    res, _ = O.live_compare(Y, D, F, np.full(n, 6.0), Tall - T, T, st, n_boot=200)
    rd, cd = O.live_compare_driver(Y, D, F, Fd, np.full(n, 6.0), Tall - T, T, st, 0.9, n_boot=200)
    assert rd.method.tolist() == ["driver", "system", "spreadsheet", "fixed"]
    a = res.set_index("method").loc[["system", "spreadsheet", "fixed"]]
    b = rd.set_index("method").loc[["system", "spreadsheet", "fixed"]]
    pd.testing.assert_frame_equal(a, b)
    assert len(cd) == 3 and (cd.a == "driver=0.9").all()
