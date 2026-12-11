"""D6 (PROTOCOL_IOWA_OPS.md): the forecast jump of the Iowa cycle of 2025-12-08, inactive items and the plausibility check.

1. Cause, reproduced on a small fixture: the global LightGBM divided every series by the mean of its last 52 weeks.
   An item that sold 2 units in that window got a scale of 2/52, so its older weeks became training targets in the
   thousands; when one of those sales left the window the scale halved, the targets doubled, and the retrained model's
   forecast for every item with zero recent sales moved by a factor far above any change in the data. With the
   product's scale ("stable": never below the mean of all known values) the tiny item's scale does not move and the
   dead items' forecast stays within a factor of 2. The fixture's numbers come from one fixed seed (LightGBM is
   deterministic for a fixed thread count); the assertion on the scales holds for any seed.
2. The default ("season") is unchanged and is not written into the settings, so default runs keep their hashes.
3. Inactive items (D6.2) and the plausibility check (D6.3) as worker functions, the issue file and the value report.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from forecast_worker import guards as G
from forecast_worker import value as V
from forecast_worker.calendar import of
from forecast_worker.scale import pipeline as P
from forecast_worker.scale.globalml import GlobalLGBM
from forecast_worker.scale.panel import from_frame

from .test_value import _forecasts, _history, _issued

CAL = of({"frequency": "weekly"})
NEVER = np.iinfo(np.int64).max


def _fixture(seed=8, normal=30, periods=260):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2019-01-07", periods=periods, freq="W-MON")
    T, rows = len(weeks), []

    def add(uid, y):
        rows.extend((uid, d, float(v)) for d, v in zip(weeks, y))
    wk = weeks.isocalendar().week.to_numpy()
    for i in range(normal):
        add(f"n{i}", rng.poisson(rng.uniform(20, 200) * (1 + 0.5 * (wk >= 50)), T))
    for i in range(5):                                   # stopped selling 70 weeks before the end
        y = rng.poisson(rng.uniform(500, 2000), T).astype(float)
        y[T - 70:] = 0
        add(f"dead{i}", y)
    y = np.zeros(T)                                      # "tiny": bursts after quiet weeks long ago, then 1 unit that
    y[: T - 140][np.arange(T - 140) % 10 == 0] = 300     # leaves the 52-week window between the two origins and 1 unit
    y[T - 53] = 1                                        # that stays in it
    y[T - 11] = 1
    add("tiny", y)
    df = pd.DataFrame(rows, columns=["unique_id", "ds", "y"])
    df["available_at"] = (df.ds + pd.Timedelta(days=7)).dt.tz_localize("UTC")
    return df, weeks


def _dead_two_week(df, o, scale):
    p = from_frame(df[df.ds <= o])
    g = GlobalLGBM(p, CAL, 0, 2, 1, {"objective": "tweedie"}, scale)
    res, _, _ = g.roll([o], {0}, {})
    ids = np.array(p.ids)[res["row"]]
    _, _, sc, _ = g._frame(o.to_datetime64(), NEVER, None, full=False)
    return float(res["yhat"][np.char.startswith(ids.astype(str), "dead")].sum() / 5), float(sc[p.ids.index("tiny")])


def test_the_jump_is_reproduced_with_the_season_scale_and_gone_with_the_stable_scale():
    df, weeks = _fixture()
    o1, o2 = weeks[-2], weeks[-1]
    f1, s1 = _dead_two_week(df, o1, "season")
    f2, s2 = _dead_two_week(df, o2, "season")
    assert s1 == pytest.approx(2 / 52) and s2 == pytest.approx(1 / 52)          # one sale left the window
    jump = max(f2 / f1, f1 / f2)
    assert jump > 10, (f1, f2)                                                    # measured: 25.6
    g1, t1 = _dead_two_week(df, o1, "stable")
    g2, t2 = _dead_two_week(df, o2, "stable")
    assert t2 == pytest.approx(t1, rel=0.01) and t1 > 10                          # the scale does not move
    assert max(g2 / g1, g1 / g2) < 2, (g1, g2)                                    # measured: 1.39


def test_the_default_scale_is_unchanged_and_not_written_into_the_settings():
    s = P.settings({}, CAL)
    assert "lgbm_scale" not in s
    assert P.settings({"scale_lgbm_scale": "season"}, CAL) == s
    assert P.settings({"scale_lgbm_scale": "stable"}, CAL)["lgbm_scale"] == "stable"
    with pytest.raises(SystemExit, match="scale_lgbm_scale"):
        P.settings({"scale_lgbm_scale": "other"}, CAL)
    p = from_frame(_fixture(normal=2, periods=120)[0])
    with pytest.raises(SystemExit, match="scale_lgbm_scale"):
        GlobalLGBM(p, CAL, 0, 2, 1, {"objective": "tweedie"}, "other")


# ---------------------------------------------------------------------------------------------------- D6.2 / D6.3
def _y():
    weeks = pd.date_range("2024-01-01", periods=80, freq="7D")
    Y = np.zeros((4, 80))
    Y[0] = 10                     # a: active
    Y[1, :40] = 50                # b: stopped after week 39
    Y[2] = 5
    Y[2, 28] = 7                  # c: 52 weeks before the targets of origin 79: weeks 28 and 29
    Y[3, :40] = 50
    Y[3, 70] = 2                  # d: stopped, then one sale at week 70
    return Y, ["a", "b", "c", "d"], weeks


def _fc(weeks, o, values):
    return pd.DataFrame([{"item": it, "origin": weeks[o], "horizon": k + 1, "yhat": v, "lo_80": 0.5 * v, "hi_80": 2 * v}
                         for it, vs in values.items() for k, v in enumerate(vs)])


def test_settings_defaults_and_refusals():
    assert G.settings(None) is None and G.settings(False) is None
    assert G.settings({}) == G.settings(True) == {"inactive_weeks": 26, "plausibility_factor": 3.0}
    assert G.settings({"inactive_weeks": 13, "plausibility_factor": 5}) == {"inactive_weeks": 13, "plausibility_factor": 5.0}
    for bad in ({"inactive_weeks": 0}, {"inactive_weeks": 2.5}, {"plausibility_factor": 0.5}, {"other": 1}, "26"):
        with pytest.raises(SystemExit):
            G.settings(bad)


def test_inactive_items_get_zero_and_a_sale_reactivates():
    Y, items, weeks = _y()
    out, info = G.apply(_fc(weeks, 79, {"a": [11, 12], "b": [30, 30], "d": [40, 40]}), Y, items, weeks, G.settings({}), ("lo_80", "hi_80"))
    b, d = out[out.item == "b"], out[out.item == "d"]
    assert (b.yhat == 0).all() and (b.guard == "inactive").all() and b.lo_80.isna().all() and (b.model_forecast == 30).all()
    assert set(b.last_sale_week) == {str(weeks[39].date())}
    assert (d.guard == "").all() and (d.yhat == 40).all()                       # the sale at week 70 reactivated it
    assert info["item_origins_inactive"] == 1 and info["inactive_rows_model_forecast_above_0"] == 2
    # 26 is a setting: with 8 weeks the sale at week 70 is too old at origin 79
    out8, _ = G.apply(_fc(weeks, 79, {"d": [40, 40]}), Y, items, weeks, G.settings({"inactive_weeks": 8}))
    assert (out8.guard == "inactive").all() and (out8.yhat == 0).all()
    # never read the future: at origin 39 item b is still active
    early, _ = G.apply(_fc(weeks, 39, {"b": [30, 30]}), Y, items, weeks, G.settings({}))
    assert (early.guard == "").all()


def test_plausibility_check_flags_and_uses_the_seasonal_naive_value():
    Y, items, weeks = _y()
    fc = _fc(weeks, 79, {"a": [29, 31], "c": [5, 100]})
    out, info = G.apply(fc, Y, items, weeks, G.settings({}), ("lo_80", "hi_80"))
    a, c = out[out.item == "a"], out[out.item == "c"]
    assert (a.guard == "").all() and list(a.yhat) == [29, 31]                   # 29 < 3 x 10; 60 < 3 x 20
    assert (c.guard == "plausibility").all() and list(c.yhat) == [7, 5] and c.hi_80.isna().all()
    assert list(c.model_forecast) == [5, 100]
    assert info["flagged"] == [{"item": "c", "origin": str(weeks[79].date()), "horizons": 2, "model_forecast": 105.0, "largest_recorded": 12.0}]
    single, _ = G.apply(_fc(weeks, 79, {"a": [31, 0]}), Y, items, weeks, G.settings({}))   # k = 1 alone: 31 > 30
    assert (single.guard == "plausibility").all()
    wide, _ = G.apply(fc, Y, items, weeks, G.settings({"plausibility_factor": 10}))          # the factor is a setting
    assert (wide.guard == "").all()
    again, info2 = G.apply(out, Y, items, weeks, G.settings({}), ("lo_80", "hi_80"))         # idempotent
    assert again.yhat.equals(out.yhat) and again.guard.equals(out.guard) and info2["rows_flagged"] == 2


def _with_stopped_item(weeks=170, stop=140):
    raw = _history(weeks=weeks)
    raw.loc[(raw["item"] == "I5") & (raw.week >= raw.week.unique()[stop]), ["quantity", "revenue"]] = 0
    return V.History(raw)


def test_value_report_without_guards_is_unchanged_and_with_guards_lists_inactive_items():
    h = _with_stopped_item()
    fc = _forecasts(h, 60)
    fc.loc[fc["item"] == "I5", "yhat"] = 50.0                                    # the model keeps forecasting the stopped item
    iss = _issued(h)
    iss.loc[iss["item"] == "I5", "yhat"] = 50.0
    a = {"cost_markup": 1.5, "window_weeks": 26}
    base = V.report(h, fc, iss, a, unit="bottles")
    again = V.report(h, fc, iss, a, unit="bottles", guards=None)
    assert json.dumps(base, sort_keys=True) == json.dumps(again, sort_keys=True) and "guards" not in base
    doc = V.report(h, fc, iss, a, unit="bottles", guards=G.settings({}))
    g = doc["guards"]
    assert g["last_week"]["inactive_items"] == 1
    assert doc["proposals_info"]["inactive_items"] == 1
    assert doc["proposals_info"]["inactive"] == [{"item": "I5", "last_sale_week": str(h.weeks[139].date()), "model_forecast": 100.0}]
    assert "I5" not in {p["item"] for p in doc["proposals"]}
    # eligible at the window's start (week 144: sales up to week 139); inactive from origin 165 (26 weeks after 139);
    # the evaluation forecasts end at origin 168 (169 is the issued forecast): 4 item-decisions
    assert g["evaluation"]["inactive_item_decisions"] == 4 and g["evaluation"]["inactive_item_decisions_model_forecast_above_0"] == 4
    assert all("inactive_items" in r and "flagged_forecasts" in r for r in doc["cycle_log"])
    # the spreadsheet and the fixed rule do not read the system's forecast: identical rows
    for m in ("spreadsheet", "fixed", "oracle"):
        assert doc["results"][m] == base["results"][m]
    # the system orders nothing for the inactive item: its lost units cannot fall, its stock can only fall
    assert doc["results"]["system"]["avg_stock_units"] <= base["results"]["system"]["avg_stock_units"]


def test_value_report_flags_an_implausible_issued_forecast_and_says_so():
    h = V.History(_history())
    fc = _forecasts(h, 60)
    iss = _issued(h)
    iss.loc[iss["item"] == "I2", "yhat"] = 100000.0
    doc = V.report(h, fc, iss, {"cost_markup": 1.5, "window_weeks": 26}, unit="bottles", guards=G.settings({}))
    p = next(r for r in doc["proposals"] if r["item"] == "I2")
    assert p["guard"] == "plausibility" and p["model_forecast"] == 200000.0
    assert p["reason"].startswith("Plausibility check: the model's forecast 200,000 bottles was above 3 x")
    assert p["forecast"] < 200                                                    # the seasonal-naive value of two weeks
    assert doc["proposals_info"]["flagged_forecasts"] == 1 and doc["guards"]["last_week"]["flagged_forecasts"] == 1


def test_issue_file_is_guarded_and_lists_the_inactive_items(tmp_path):
    data, out = tmp_path / "in", tmp_path / "out"
    data.mkdir(); out.mkdir()
    weeks = pd.date_range("2024-01-01", periods=60, freq="7D")
    rows = [{"series_id": s, "week_start": str(w.date()), "quantity": q, "available_at": str((w + pd.Timedelta(days=7)).date()) + "T00:00:00Z"}
            for s, ys in {"A": [10.0] * 60, "B": [40.0] * 20 + [0.0] * 40}.items() for w, q in zip(weeks, ys)]
    rows = [r for r in rows if not (r["series_id"] == "B" and r["quantity"] == 0)]            # B: no rows after week 19
    pd.DataFrame(rows).to_csv(data / "sales_x.csv", index=False)
    o = str(weeks[-1].date())
    pd.DataFrame([{"unique_id": s, "origin": o, "period": str((weeks[-1] + pd.Timedelta(weeks=k)).date()), "horizon": k, "model": "m",
                   "forecast": f, "lo": f / 2, "hi": f * 2, "method": "pooled", "validation_scope": "pooled leaf"}
                  for s, f in (("A", 11.0), ("B", 35.0)) for k in (1, 2)]).to_csv(out / "issued_forecast.csv", index=False)
    params = {"frequency": "weekly", "answers": {"quantity_columns": {"quantity": "units"}, "missing_weeks": "zero"},
              "issued_at": "2030-01-01T00:00:00Z"}
    res = G.issue_file(data, out, params, G.settings({}), {"outputs": ["issued_forecast.csv"], "summary": {"rows": 4}})
    f = pd.read_csv(out / "issued_forecast.csv", dtype={"unique_id": str})
    b = f[f.unique_id == "B"]
    assert (b.forecast == 0).all() and (b.guard == "inactive").all() and b.lo.isna().all() and (b.validation_scope == "not validated").all()
    assert (f[f.unique_id == "A"].forecast == 11).all()
    doc = json.loads((out / "issue_guards.json").read_text())
    assert doc["inactive_items"] == 1 and doc["inactive"][0] == {"item": "B", "last_sale_week": str(weeks[19].date()), "model_forecast_total": 70.0}
    assert res["outputs"] == ["issued_forecast.csv", "issue_guards.json"] and res["summary"]["inactive_items"] == 1
