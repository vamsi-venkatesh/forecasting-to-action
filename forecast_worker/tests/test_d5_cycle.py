"""D5.4 (PROTOCOL_IOWA_OPS.md): the weekly cycle's worker steps.

`cycle` reads the newly uploaded week and refuses when there is none; the value job in cycle mode reads the first file
and the weeks uploaded after it, runs its window on to the new week on the issued forecasts (each made at its own
origin), and reports that week's checks and the proposals for the week after it. Without the cycle settings the value
job is unchanged (forecast_worker/tests/test_value.py)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from forecast_worker import cycle as CY
from forecast_worker import value as V
from forecast_worker import value_job as J

from .test_value import _forecasts, _history

ANSWERS = {"columns": {"date": "week", "date_order": "iso", "series": ["item"], "lag_days": 0},
           "quantity_columns": {"quantity": "target"}, "frequency": "weekly"}


def _files(tmp_path, weeks=170, new=3):
    raw = _history(weeks=weeks + new)
    raw["week"] = raw.week.dt.strftime("%Y-%m-%d")
    weeks_all = sorted(raw.week.unique())
    data = tmp_path / "in"
    data.mkdir()
    raw[raw.week.isin(weeks_all[:weeks])].to_csv(data / "base.csv", index=False)
    for w in weeks_all[weeks:]:
        raw[raw.week == w].to_csv(data / f"week_{w}.csv", index=False)
    return raw, data, weeks_all


def test_the_read_step_finds_the_new_week_and_refuses_without_one(tmp_path):
    raw, data, wk = _files(tmp_path, new=1)
    out = tmp_path / "out"
    out.mkdir()
    res = CY.run(data, out, {"answers": ANSWERS, "new_files": [f"week_{wk[-1]}.csv"]})
    doc = json.loads((out / "cycle_read.json").read_text())
    assert doc["cycle_week"] == wk[-1] and doc["previous_last_week"] == wk[-2] and doc["rows_read"] == 6
    assert doc["items_with_a_row_in_the_cycle_week"] == 6 and doc["weeks_skipped_between"] == 0
    assert res["summary"]["cycle_week"] == wk[-1]
    with pytest.raises(SystemExit, match="no new week"):
        CY.run(data, out, {"answers": ANSWERS, "new_files": []})
    raw[raw.week == wk[5]].to_csv(data / "late.csv", index=False)          # an old week sent again
    (data / f"week_{wk[-1]}.csv").unlink()
    with pytest.raises(SystemExit, match="no new week"):
        CY.run(data, out, {"answers": ANSWERS, "new_files": ["late.csv"]})


def _issue_file(h: V.History, o: int, path, rng):
    rows = []
    for i, item in enumerate(h.items):
        base = h.Y[i, max(o - 7, 0): o + 1].mean()
        for k in (1, 2):
            f = base * (1 + 0.1 * rng.standard_normal())
            rows.append({"unique_id": item, "origin": str(h.weeks[o].date()), "period": str((h.weeks[o] + pd.Timedelta(weeks=k)).date()),
                         "horizon": k, "forecast": f, "lo": 0.8 * f, "hi": 1.2 * f})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_the_value_job_in_cycle_mode_runs_to_the_new_week(tmp_path):
    raw, data, wk = _files(tmp_path, weeks=170, new=3)
    h_all = V.History(_history(weeks=173))
    fc = _forecasts(h_all, 60)
    fc = fc[fc.origin <= h_all.weeks[168]].rename(columns={"item": "unique_id"})     # backtest origins up to week 168
    fc["split"], fc["model"], fc["demand_class"] = "tail", "ets", "smooth"
    fc.to_csv(data / "evaluation_forecasts.csv", index=False)
    (data / "evaluation_report.json").write_text(json.dumps({"selection": {"selected_by_segment": {"smooth": "ets"}}}))
    rng = np.random.default_rng(1)
    _issue_file(h_all, 169, data / "cycle_issued_0000_fj_a.csv", rng)     # issued at 169 (before the cycles)
    _issue_file(h_all, 170, data / "cycle_issued_0001_fj_b.csv", rng)     # cycle 1
    _issue_file(h_all, 171, data / "cycle_issued_0002_fj_c.csv", rng)     # cycle 2
    _issue_file(h_all, 172, data / "issued_forecast.csv", rng)            # this cycle (week 172)
    params = {"answers": ANSWERS, "assumptions": {"cost_markup": 1.5, "window_weeks": 26}, "unit": "bottles",
              "eval_start": str(wk[140]), "cycle_week": wk[172]}
    out = tmp_path / "out"
    out.mkdir()
    J.run(data, out, params)
    doc = json.loads((out / "value_report.json").read_text())
    assert doc["windows"]["evaluation"]["from"] == wk[140] and doc["windows"]["evaluation"]["to"] == wk[172]
    assert doc["cycle_log"][-1]["cycle_week"] == wk[172] and doc["cycle"]["week"] == wk[172]
    assert doc["cycle"]["checks"]["items_reforecast"] == 6 and doc["proposals_info"]["order_week"] == str((pd.Timestamp(wk[172]) + pd.Timedelta(days=7)).date())
    assert doc["input"]["file"] == ["base.csv", f"week_{wk[170]}.csv", f"week_{wk[171]}.csv", f"week_{wk[172]}.csv"]
    # the proposals are the cycle week's order: the position before the window's own decision of that week (counting
    # that simulated order as well gave 0 proposals in the first product run of the cycle)
    pi, last = doc["proposals_info"], doc["cycle_log"][-1]
    assert pi["proposals"] > 0 and pi["proposals"] == last["proposals"]
    assert abs(pi["units"] - last["proposal_units"]) < 1e-6
    # every week after the backtest is decided on a forecast made at that week's end
    assert [r["items_reforecast"] for r in doc["cycle_log"][-4:]] == [6, 6, 6, 6]
    # a cycle week without its own forecast is refused, not filled in
    (data / "issued_forecast.csv").unlink()
    with pytest.raises(SystemExit, match="no forecast to decide on"):
        J.run(data, tmp_path / "out", params)


def test_several_data_files_must_have_the_same_columns(tmp_path):
    raw, data, wk = _files(tmp_path, new=1)
    f = pd.read_csv(data / f"week_{wk[-1]}.csv")
    f.rename(columns={"quantity": "qty"}).to_csv(data / f"week_{wk[-1]}.csv", index=False)
    with pytest.raises(SystemExit, match="same columns"):
        J.load_history(J._data_files(data), ANSWERS, None)
