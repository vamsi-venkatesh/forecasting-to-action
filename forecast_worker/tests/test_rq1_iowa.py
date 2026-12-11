"""Iowa C2 (rq1_iowa) tests on small synthetic data: calendar features of the target month, as-of filtering of a
delayed factor, the F7 common-rows rule, the shifted and holiday-shifted controls, placebos of signed series, the
category level of decision E1. Fast; no real data, no network."""
import math
import socket

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import rq1, rq1_data as RD, rq1_iowa as RI


def vint(ind, start, n, value, delay_days):
    rows = []
    for k in range(n):
        p = pd.Timestamp(start) + pd.DateOffset(months=k)
        rows.append({"indicator_id": ind, "period": p, "value": value(k),
                     "available_at": (p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=delay_days)).strftime("%Y-%m-%dT00:00:00Z")})
    return RD._canonical(rows)


def test_calendar_columns_are_those_of_the_target_month_and_of_the_origin_month():
    cal, sh = RI.calendar_frames("2018-01-01", "2021-12-01")
    fr = pd.DataFrame({"t": [pd.Timestamp("2019-10-01")], "L": [pd.Timestamp("2019-12-01")]})
    out = RI.add_calendar(fr, cal).iloc[0]
    assert out["calL:christmas"] == 1 and out["calL:month_of_year"] == 12 and out["calL:thanksgiving"] == 0
    assert out["calT:christmas"] == 0 and out["calT:month_of_year"] == 10 and out["calT:holidays"] == 1   # Columbus Day
    assert out["calL:weekdays"] == 22                                                                   # Dec 2019
    nov = RI.add_calendar(pd.DataFrame({"t": [pd.Timestamp("2020-03-01")], "L": [pd.Timestamp("2021-11-01")]}), cal).iloc[0]
    assert nov["calL:thanksgiving"] == 1 and nov["calT:lockdown"] == 1 and nov["calL:lockdown"] == 0
    # holiday-shifted control: holiday columns 6 months later, the rest unchanged
    s = RI.add_calendar(fr, sh).iloc[0]
    assert s["calL:christmas"] == 0 and s["calL:independence_day"] == 0
    june = RI.add_calendar(pd.DataFrame({"t": [pd.Timestamp("2019-06-01")], "L": [pd.Timestamp("2019-06-01")]}), sh).iloc[0]
    assert june["calL:christmas"] == 1 and june["calL:month_of_year"] == 6 and june["calL:weekdays"] == 20


def test_a_factor_month_is_used_only_once_published_by_the_cutoff():
    # gap 1: C(t) = t + 2 months. A 45-day delay means month t (published ~t+2 months + 14 d) is not usable at C(t).
    v = vint("RSDBSN", "2015-01-01", 60, lambda k: math.exp(0.01 * k), 45)
    t = pd.Timestamp("2018-06-01")
    f = RI.group_features(v, "F4", [t], 1).iloc[0]
    latest = RD.as_of(v, rq1.cutoff(t, 1)).period.max()
    assert latest == pd.Timestamp("2018-05-01")                                       # May published Jul 15 < Aug 1
    assert f["F4:RSDBSN|age"] == 1.0
    late = v.copy()
    late.loc[late.period >= "2018-06-01", "value"] = 1e9                              # unpublished months carry junk
    assert RI.group_features(late, "F4", [t], 1).iloc[0].drop("t").equals(f.drop("t"))
    # 10-day delay (weather rule): month t+1 is known by C(t)? No: t+1 ends at the cutoff, +10 days is after it.
    w = vint("noaa.ia.tmean_f", "2015-01-01", 60, lambda k: -5.0 + k, 10)
    g = RI.group_features(w, "F6", [t], 1).iloc[0]
    assert g["F6:noaa.ia.tmean_f|age"] == 0.0                                          # month t itself is the latest
    assert g["F6:noaa.ia.tmean_f|d1"] == pytest.approx(1.0) and g["F6:noaa.ia.tmean_f|d12"] == pytest.approx(12.0)


def _variants_and_ext(ts):
    ext = {}
    for g in list(RI.GROUPS) + ["F7"]:
        start = pd.Timestamp("2018-01-01") if g == "F7" else ts[0]
        for name in [g, f"{g}~shift12"] + [f"{g}~placebo{k}" for k in range(10)]:
            ext[name] = pd.DataFrame({"t": ts, f"{name}:x": [1.0 if t >= start else math.nan for t in ts]})
    cal, sh = RI.calendar_frames("2012-01-01", "2026-10-01")
    return RI.variants(ext, cal, sh), ext


def test_f7_and_all_live_on_the_f7_rows_and_do_not_shrink_the_main_rows():
    ts = list(pd.date_range("2014-01-01", "2024-09-01", freq="MS"))
    vl, ext = _variants_and_ext(ts)
    sets = RI.row_sets(vl, ext, ts)
    assert min(sets["main"]) == pd.Timestamp("2014-01-01") and len(sets["main"]) == len(ts)
    assert min(sets["f7"]) == pd.Timestamp("2018-01-01")
    by = {n: rs for rs, n, _, _ in vl}
    assert by["F1+all"] == "f7" and by["F1+F7"] == "f7" and by["H@F7"] == "f7" and by["F1@F7"] == "f7"
    assert by["H"] == "main" and by["F1"] == "main" and all(by[f"F1+{g}"] == "main" for g in RI.GROUPS)
    assert sum(1 for n in by if "~placebo" in n) == 60 and sum(1 for n in by if n.endswith("~shift12")) == 6
    tabs = {n: t for _, n, t, _ in vl}
    assert tabs["F1+all"] == ["F2", "F3", "F4", "F5", "F6", "F7"] and tabs["H"] == [] and tabs["F1"] == []


def test_the_shifted_copy_is_year_old_information_never_a_future_value():
    v = vint("UNRATE", "2010-01-01", 120, lambda k: 5.0 + 0.01 * k * k, 7)
    s = RI.shifted(v, 12)
    t = pd.Timestamp("2018-06-01")
    real_ago = RI.group_features(v, "F3", [t - pd.DateOffset(months=12)], 1).iloc[0]
    sh = RI.group_features(s, "F3", [t], 1).iloc[0]
    for c in ("d1", "d3", "d12", "age"):
        assert sh[f"F3:UNRATE|{c}"] == pytest.approx(real_ago[f"F3:UNRATE|{c}"])
    # every shifted value was published at least 12 months before the shifted row says
    m = s.merge(v, left_on=["indicator_id", "value"], right_on=["indicator_id", "value"], suffixes=("_s", ""))
    assert ((m.available_at_s - m.available_at) >= pd.Timedelta(days=365)).all()


def test_placebos_of_signed_series_are_finite_and_keep_the_publication_dates():
    v = vint("noaa.ia.tmean_f", "2012-01-01", 100, lambda k: 50 + 30 * math.sin(k / 12 * 2 * math.pi), 10)
    tone = vint("us_layoffs:tone", "2017-01-01", 60, lambda k: -2.0 + 0.1 * math.sin(k), 1)
    p = RI.placebo(pd.concat([v, tone], ignore_index=True), 7)
    assert np.isfinite(p.value).all() and (p.value < 0).any()
    assert p.groupby("indicator_id").size().to_dict() == {"noaa.ia.tmean_f": 100, "us_layoffs:tone": 60}
    real = pd.concat([v, tone]).set_index(["indicator_id", "period"]).available_at
    assert (p.set_index(["indicator_id", "period"]).available_at == real.loc[p.set_index(["indicator_id", "period"]).index]).all()
    assert not p.equals(RI.placebo(pd.concat([v, tone], ignore_index=True), 8))


def test_category_level_keeps_eligible_categories_from_their_first_positive_month_and_one_remainder_per_group():
    ds = pd.date_range("2012-01-01", "2025-10-01", freq="MS")
    new = np.where(ds >= "2016-08-01", 10.0, 0.0)
    old = np.where(ds < "2016-09-01", 5.0, 0.0)
    cat = pd.concat([pd.DataFrame({"category": "NEW VODKA", "ds": ds, "y": new}),
                     pd.DataFrame({"category": "OLD VODKA", "ds": ds, "y": old}),
                     pd.DataFrame({"category": "OLD GIN", "ds": ds, "y": old})], ignore_index=True)
    out = RI.category_level(cat, {"NEW VODKA": "vodka", "OLD VODKA": "vodka", "OLD GIN": "gin"})
    assert set(out.series) == {"category/NEW VODKA", "category/REMAINDER vodka", "category/REMAINDER gin"}
    nv = out[out.series == "category/NEW VODKA"]
    assert nv.ds.min() == pd.Timestamp("2016-08-01") and nv.eligible.all()
    assert not out[out.series.str.contains("REMAINDER")].eligible.any()


def test_a_run_refuses_the_network():
    with RI._NoNetwork():
        with pytest.raises(SystemExit):
            socket.create_connection(("127.0.0.1", 9), timeout=0.1)
