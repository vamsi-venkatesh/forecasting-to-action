"""D12 point 2 (PROTOCOL_IOWA_OPS.md): the monthly leading-indicator test of the outside-factors step, report only.

A planted leading indicator is found; without monthly tables the block says so; a series with too few months is "no
data"; the time limit marks series not reached; no indicator row later than the forecast's cut is read; the D11
experiment and the product use the same functions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecast_worker.scale import leading as LG
from forecast_worker.scale import leading_test as LT


def _frame(weeks=420, seed=3, lead=3, strength=3.0):
    """Two items in two groups; weekly demand follows exp(strength x the indicator's log level `lead` months before the
    month). Returns (weekly frame, monthly indicator table). Seed 3 and strength 3 found the indicator on the "all"
    series while writing this test (seed 2 strength 3 and seed 3 strength 1 as well; seed 2 strength 1 did not)."""
    rng = np.random.default_rng(seed)
    wk = pd.date_range("2018-01-01", periods=weeks, freq="7D")
    months = pd.date_range("2016-01-01", wk[-1] + pd.offsets.MonthBegin(1), freq="MS")
    lx = np.cumsum(rng.normal(0, 0.05, len(months)))
    lvl = pd.Series(lx, index=months).shift(lead).bfill()
    rows = []
    for item in ("a", "b"):
        m = pd.Series(pd.DatetimeIndex(wk).to_period("M").to_timestamp(), index=wk)
        mu = 100 * np.exp(strength * lvl.reindex(m.values).to_numpy()) * (1 + 0.1 * np.sin(2 * np.pi * wk.month / 12))
        y = mu + rng.normal(0, 1, len(wk))
        rows.append(pd.DataFrame({"unique_id": item, "ds": wk, "y": y, "available_at": (wk + pd.Timedelta(days=7)).tz_localize("UTC")}))
    tab = pd.DataFrame({"indicator_id": "x", "period": months, "value": 100 * np.exp(lx),
                        "available_at": (months + pd.offsets.MonthEnd(0) + pd.Timedelta(days=5)).tz_localize("UTC")})
    return pd.concat(rows, ignore_index=True), tab


def test_a_planted_leading_indicator_is_found():
    f, tab = _frame()
    rec = LT.run(f, {"a": "A", "b": "B"}, [{"id": "IND", "table": tab}], 600)
    assert rec["status"] == "done" and rec["changes_forecast"] is False
    by = {s["series"]: s for s in rec["series"]}
    assert set(by) == {"all", "group:A", "group:B"}
    s = by["all"]
    assert s["verdict"] == LT.FOUND, s
    assert s["error_with"] < s["error_without"] and all(s["error_with"] < v for v in s["placebos"].values())
    assert "IND:x" in s["indicators_kept"] and [r["horizon"] for r in s["by_horizon"]] == [1, 3, 6]
    assert all(x["verdict"] in LT.VERDICTS for x in rec["series"])


def test_without_monthly_tables_or_months_or_time():
    f, tab = _frame(weeks=200)
    assert LT.run(f, None, [], 600)["status"] == "no monthly table"
    r = LT.run(f, None, [{"id": "IND", "table": tab}], 600)
    assert r["series"][0]["verdict"] == LT.NO_DATA and "60" in r["series"][0]["problem"]
    f, tab = _frame()
    r = LT.run(f, {"a": "A", "b": "B"}, [{"id": "IND", "table": tab}], 0.0)
    assert {s["verdict"] for s in r["series"]} == {LT.TIME_LIMIT} and r["status"] == "time limit reached"


def test_no_indicator_row_after_the_cut_is_read():
    _, tab = _frame()
    kd = LG.kinds(tab)
    t = pd.Timestamp("2022-06-01")
    cut = pd.Timestamp("2022-07-10", tz="UTC")
    a, seen = LG.indicator_slots(tab, t, ["x"], kd, cut)
    assert seen <= cut
    late = tab.copy()
    late.loc[late.available_at > cut, "value"] = 1e9
    b, _ = LG.indicator_slots(late, t, ["x"], kd, cut)
    assert np.array_equal(a, b, equal_nan=True)


def test_the_experiment_uses_the_product_functions():
    from forecast_worker.experiments import iowa_leading as IL
    assert IL.lasso_fit is LG.lasso_fit and IL.one_se is LG.one_se and IL.columns is LG.columns
    z = np.linspace(0, 1, 40)
    sl = np.arange(40 * 2 * 12, dtype=float).reshape(40, 2, 12)
    assert np.array_equal(IL.design(np.array([30]), 3, z, sl), LG.design(np.array([30]), 3, z, sl, 1))


def test_a_series_with_zero_months_is_tested_without_error():
    """Found in the Iowa product run (2026-11-19): a group with months of zero sales has no year-on-year change there;
    those months are left out of the rows instead of passing NaN to the regression."""
    f, tab = _frame()
    f.loc[(f.unique_id == "b") & (f.ds >= "2023-03-01") & (f.ds < "2023-05-01"), "y"] = 0.0
    r = LT.run(f, {"a": "A", "b": "B"}, [{"id": "IND", "table": tab}], 600)
    by = {s["series"]: s for s in r["series"]}
    assert by["group:B"]["verdict"] in LT.VERDICTS and by["all"]["verdict"] in LT.VERDICTS
