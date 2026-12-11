"""Addition D10 (PROTOCOL_IOWA_OPS.md): the outside-factors step of the scale path's weekly evaluation.

Record contents and verdict words, the time limit, the off switch, bit-equality with no group passed, a planted
calendar effect that passes and is used (and reaches the issue), and the product copies of the D9 helpers."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_worker import scale
from forecast_worker.scale import factors as X

ANSWERS = {"quantity_columns": {"qty": "units"}, "missing_weeks": "missing"}
NOW = pd.Timestamp("2026-11-14", tz="UTC")


def _hashes(out: Path, skip=("scale_timing.json", "outside_factors.json")) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name not in skip}


def _write(d: Path, n=10, weeks=200, seed=3, end="2026-02-09", effect=0.0) -> Path:
    """n weekly series (seasonal Poisson) ending in the week of `end`, published on the Monday after the week. effect:
    demand multiplied by 1 + effect x the number of Thanksgiving, Easter, Super Bowl and other federal holiday dates in
    the week or the week after (events whose week of the year moves from year to year, so the week number alone cannot
    carry them), with a small Gaussian noise (s.d. 1) instead of the Poisson draw. With effect 2 the calendar passed on
    seeds 1 to 4 (scanned while writing this test); the test uses seed 3."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    weeks_ix = pd.date_range(end=pd.Timestamp(end), periods=weeks, freq="7D")
    cal = X.calendar_weekly(weeks_ix)
    ev = cal[[f"w1:{e}|h{k}" for e in ("thanksgiving", "easter", "super_bowl", "federal_other") for k in (0, 1)]].sum(axis=1).to_numpy()
    with (d / "sales_weekly.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series_id", "week_start", "qty", "available_at"])
        for i in range(n):
            mean = (30 + 5 * (i % 10) + 6 * np.sin(2 * np.pi * np.arange(weeks) / 52 + i)) * np.maximum(1 + effect * ev, 0.2)
            y = rng.poisson(mean).astype(float) if not effect else np.round(mean + rng.normal(0.0, 1.0, weeks))
            for k, ws in enumerate(weeks_ix):
                av = ws + pd.Timedelta(days=7)
                w.writerow([f"S{i}", ws.date().isoformat(), y[k], av.strftime("%Y-%m-%dT%H:%M:%SZ")])
    return d


def _params(**f):
    p = {"frequency": "weekly", "answers": ANSWERS, "horizon": 2, "gap": 0, "holdout": 16, "scale_lgbm_scale": "stable"}
    if f:
        p["factors"] = {"on": True, "time_limit_minutes": 30, "country": "US", **f}
    return p


def _eval(data, out, params):
    out.mkdir(parents=True, exist_ok=True)
    return scale.evaluate(data, out, params, now=NOW)


def _folder(root: Path, gid="W9", freq="monthly", projects="all", rows=True) -> Path:
    d = root / gid
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"id": gid, "name": "test series", "frequency": freq, "source": "synthetic test data",
                                             "licence": "test", "projects": projects, "deviation": freq == "weekly"}))
    rng = np.random.default_rng(1)
    if freq == "monthly":
        per = pd.date_range("2021-01-01", "2026-01-01", freq="MS")
        av = per + pd.offsets.MonthEnd(0) + pd.Timedelta(days=12)
    else:
        per = pd.date_range("2021-01-04", "2026-02-02", freq="7D")
        av = per + pd.Timedelta(days=7)
    t = pd.DataFrame({"indicator_id": "x", "period": per.strftime("%Y-%m-%d"), "value": 100 + np.cumsum(rng.normal(size=len(per))),
                      "available_at": av.strftime("%Y-%m-%dT%H:%M:%SZ")})
    (t if rows else t.iloc[0:0]).to_csv(d / "table.csv", index=False)
    return root


# ------------------------------------------------------------------------------------------------ the record
@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    """No planted effect: the evaluation without the step, with the step (calendar and one monthly table), and with the
    step switched off."""
    root = tmp_path_factory.mktemp("plain")
    data = _write(root / "in")
    folder = _folder(root / "factors")
    off = root / "off"
    _eval(data, off, _params())
    on = root / "on"
    res = _eval(data, on, _params(folder=str(folder), project_id="fp_x"))
    sw = root / "switched_off"
    p = _params()
    p["factors"] = {"on": False}
    _eval(data, sw, p)
    return {"data": data, "off": off, "on": on, "res": res, "switched_off": sw, "folder": folder}


def test_record_lists_every_group_with_the_fixed_verdict_words(plain):
    rec = json.loads((plain["on"] / "outside_factors.json").read_text())
    assert rec["schema"] == X.SCHEMA and rec["status"] == "done"
    assert [g["id"] for g in rec["groups"]] == ["W1", "P", "W9"]           # D12: the price group, "no data" without revenue
    assert all(g["verdict"] in X.VERDICTS for g in rec["groups"])
    assert plain["res"]["summary"]["outside_factors"]["verdicts"] == {g["id"]: g["verdict"] for g in rec["groups"]}
    p = rec["groups"].pop(1)
    assert p["verdict"] == X.NO_DATA and not p["tested"] and p["problem"]
    assert rec["origins"] and len(rec["origins"]) <= X.MAX_ORIGINS and rec["horizons"] == [1, 2]
    w1, w9 = rec["groups"]
    assert w1["tested"] and w1["variant"] == "H+W1" and w1["baseline"] == "H" and list(w1["controls"]) == ["H+W1~shift26"]
    # D12.1: every table against the forecast in force (H+W1 only when the calendar passed)
    bf = "H+W1" if w1["verdict"] == X.USED else "H"
    assert rec["base_in_force"] == bf
    assert w9["tested"] and w9["baseline"] == bf and set(w9["controls"]) == {f"{bf}+W9~shift52", f"{bf}+W9~placebo1", f"{bf}+W9~placebo2"}
    for g in (w1, w9):
        assert isinstance(g["error_with"], float) and isinstance(g["error_without"], float)
        assert g["origins"] == len(rec["origins"]) and g["points"] == rec["points"] > 0
        assert [r["horizon"] for r in g["by_horizon"]] == [1, 2]
        assert g["verdict"] == (X.USED if g["condition_a"] and g["condition_b"] else X.NOT_USED)
    assert rec["sentences"] == X.SENTENCES and "little power" in rec["sentences"]["power"] and "causal" in rec["sentences"]["causal"]
    assert rec["seconds"]["total"] > 0 and set(rec["seconds"]["variants"]) == set(rec["variants_run"])
    assert "outside_factors.json" in plain["res"]["outputs"]


def test_with_no_group_used_every_output_equals_the_run_without_the_step(plain):
    rec = json.loads((plain["on"] / "outside_factors.json").read_text())
    assert rec["used"] == [] and rec["issued_forecast"].startswith("history forecast: no group passed")
    a, b = _hashes(plain["off"]), _hashes(plain["on"])
    assert a == b and "issued_forecast.csv" in a                # bit for bit, issued forecast included
    assert not (plain["on"] / "outside_factors_table.parquet").exists()


def test_switched_off_the_step_leaves_no_trace(plain):
    assert not (plain["switched_off"] / "outside_factors.json").exists()
    assert _hashes(plain["switched_off"], ("scale_timing.json",)) == _hashes(plain["off"], ("scale_timing.json",))


def test_a_table_for_another_project_is_not_listed_and_an_empty_one_is_no_data(tmp_path):
    f = _folder(tmp_path / "f", "OTHER", projects=["fp_other"])
    _folder(f, "EMPTY", rows=False)
    found, _ = X.read_folder(f, "fp_x")
    assert [e["id"] for e in found] == ["EMPTY"] and found[0]["table"] is None and found[0]["problem"]
    assert X.read_folder(None, "fp_x") == ([], [])


def test_time_limit_marks_the_groups_not_reached(tmp_path):
    data = _write(tmp_path / "in", n=6, weeks=170)
    folder = _folder(tmp_path / "factors")
    out = tmp_path / "out"
    _eval(data, out, _params(folder=str(folder), time_limit_minutes=0.0001))
    rec = json.loads((out / "outside_factors.json").read_text())
    assert rec["status"] == "time limit reached" and rec["stopped"]
    assert {g["id"]: g["verdict"] for g in rec["groups"]} == {"W1": X.TIME_LIMIT, "P": X.NO_DATA, "W9": X.TIME_LIMIT}
    assert rec["used"] == [] and all(not g["tested"] for g in rec["groups"])


def test_settings_refuse_unknown_country_and_bad_limit():
    with pytest.raises(SystemExit):
        X.settings({"factors": {"on": True, "country": "DE"}})
    with pytest.raises(SystemExit):
        X.settings({"factors": {"on": True, "time_limit_minutes": 0}})
    assert X.settings({"factors": {"on": False}}) is None and X.settings({}) is None
    assert X.settings({"factors": {"on": True}})["time_limit_minutes"] == X.DEFAULT_TIME_LIMIT_MINUTES


# ------------------------------------------------------------------------------------------------ a planted effect
def test_a_planted_calendar_effect_passes_is_used_and_reaches_the_issue(tmp_path):
    data = _write(tmp_path / "in", n=40, weeks=220, effect=2.0)
    out = tmp_path / "out"
    res = _eval(data, out, _params(folder=None))
    rec = json.loads((out / "outside_factors.json").read_text())
    w1 = rec["groups"][0]
    assert w1["verdict"] == X.USED, w1
    assert w1["error_with"] < w1["error_without"] and w1["error_with"] < w1["controls"]["H+W1~shift26"]
    assert rec["used"] == ["W1"] and "outside_factors_table.parquet" in res["outputs"]
    frozen = json.loads((out / "selection_frozen.json").read_text())
    ex = frozen["settings"]["lgbm_exog"]
    assert ex["sha256"] == X._sha(out / "outside_factors_table.parquet") and ex["known"]
    # the issue job reads the table from its own inputs (same name), as the engine stages it
    iss_in, iss_out = tmp_path / "iss_in", tmp_path / "iss_out"
    iss_in.mkdir(); iss_out.mkdir()
    for name in ("sales_weekly.csv",):
        shutil.copy(data / name, iss_in / name)
    for name in ("scale_issue_calibration.json", "outside_factors_table.parquet"):
        shutil.copy(out / name, iss_in / name)
    (out / "outside_factors_table.parquet").rename(tmp_path / "moved.parquet")     # the evaluation's folder is gone
    scale.issue(iss_in, iss_out, {"frequency": "weekly", "answers": ANSWERS, "horizon": 2, "gap": 0})
    a = pd.read_csv(iss_out / "issued_forecast.csv")
    b = pd.read_csv(out / "issued_forecast.csv")
    assert len(a) == len(b) and np.allclose(a.forecast, b.forecast, equal_nan=True)


# ------------------------------------------------------------------------------------------------ product copies of D9 helpers
def test_calendar_and_statistics_equal_the_experiment_versions():
    from forecast_worker.experiments import iowa_sources as IS, significance as SG
    for y in range(2010, 2029):
        assert X.federal_holidays(y) == IS.federal_holidays(y)
    rng = np.random.default_rng(4)
    d = rng.normal(size=12)
    a, b = X.dm_hln(d, 1), SG.dm_hln(d, 1)
    assert a["p"] == b["p"] and a["stat"] == b["stat"]
    D = rng.normal(size=(9, 5))
    ca, cb = X.block_bootstrap_ci(D, 2, 500, 7), SG.block_bootstrap_ci(D, 2, 500, 7)
    assert (ca["lo"], ca["hi"], ca["mean"]) == (cb["lo"], cb["hi"], cb["mean"])
    p = np.array([0.01, 0.04, np.nan, 0.03])
    assert np.allclose(X.holm(p), SG.holm(p)[1], equal_nan=True)


def test_monthly_placebo_equals_the_monthly_study_rule():
    from forecast_worker.experiments.rq1_iowa import placebo
    rows = []
    for ind, base in (("A", 100.0), ("B", -2.0), ("noaa.t", 5.0)):
        for k, p in enumerate(pd.date_range("2020-01-01", "2024-06-01", freq="MS")):
            for rev in (0, 1):
                av = p + pd.offsets.MonthEnd(0) + pd.Timedelta(days=10 + 30 * rev)
                rows.append({"indicator_id": ind, "period": p, "value": base + k + 0.1 * rev + np.sin(k), "available_at": av.tz_localize("UTC")})
    v = pd.DataFrame(rows)
    for s in (1, 2):
        pd.testing.assert_frame_equal(X.monthly_placebo(v, s).reset_index(drop=True), placebo(v, s).reset_index(drop=True))


def test_folder_tables_give_the_d9_features():
    from forecast_worker.experiments import iowa_factors as F
    daily = pd.DataFrame({"date": pd.date_range("2020-01-06", periods=700), "tmax": np.sin(np.arange(700.0) / 9), "tmin": 0.0,
                          "prcp": 0.2, "snow": 0.0})
    w = F.weather_weekly(daily)[["indicator_id", "period", "value", "available_at"]]
    weeks = pd.date_range("2020-03-02", "2022-01-03", freq="7D")
    e = {"id": "W2", "meta": {"frequency": "weekly", "deviation": True}, "table": w}
    g = X.group_tables(e, weeks, pd.Timestamp("2030-01-01", tz="UTC"))
    pd.testing.assert_frame_equal(g["real"], F.weather_features(F.with_deviation(w), weeks))
    pd.testing.assert_frame_equal(g["placebo1"], F.weather_features(F.with_deviation(F.weather_placebo(w, 1)), weeks))
    pd.testing.assert_frame_equal(g["shift52"], F.shifted(g["real"], 52))


def test_test_origins_are_at_most_eight_held_out_origins():
    from forecast_worker.calendar import WEEKLY
    last = pd.Timestamp("2025-10-27")
    o = X.test_origins(WEEKLY, last, 2, 0, 120)
    cut_end = last - pd.Timedelta(weeks=120)
    assert len(o) == 8 and o[0] == cut_end and o[-1] == last - pd.Timedelta(weeks=2)
    assert all((b - a).days % 14 == 0 for a, b in zip(o, o[1:]))


def test_a_group_is_compared_with_the_forecast_in_force_d12_1():
    """D12.1: the calendar fails, so price is compared with H; a group that beats H+W1 but not H is "tested, not used"
    (under the D10/D12 baseline the same numbers gave "used": the fault D12.1 corrects)."""
    rng = np.random.default_rng(0)
    rows = []
    for o in range(8):
        for i in range(30):
            for hz in (1, 2):
                e = rng.normal(0, 0.01)
                rows.append({"origin": pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=4 * o), "series": f"S{i}", "horizon": hz,
                             "H": 1.00 + e, "H+W1": 1.20 + e, "H+W1~shift26": 1.10 + e,
                             "H+P": 1.10 + e, "H+P~perm1": 1.30 + e, "H+P~perm2": 1.30 + e,
                             "H+W1+P": 1.10 + e, "H+W1+P~perm1": 1.30 + e, "H+W1+P~perm2": 1.30 + e})
    loss = pd.DataFrame(rows)
    w1 = X.group_test(loss, "H+W1", "H", ["H+W1~shift26"], [1, 2], 4)
    assert w1["verdict"] == X.NOT_USED
    t = X.tests_of([{"id": "W9"}], True, calendar_used=False)
    assert t["W1"] == ("H+W1", "H", ["H+W1~shift26"])
    assert t["P"] == ("H+P", "H", ["H+P~perm1", "H+P~perm2"]) and t["W9"][1] == "H" and t["W9"][0] == "H+W9"
    p = X.group_test(loss, *t["P"], [1, 2], 4)
    assert p["verdict"] == X.NOT_USED and p["error_with"] > p["error_without"]
    old = X.group_test(loss, "H+W1+P", "H+W1", ["H+W1+P~perm1", "H+W1+P~perm2"], [1, 2], 4)
    assert old["verdict"] == X.USED                                    # the old baseline would have passed it
    assert X.tests_of([{"id": "W9"}], True, calendar_used=True)["P"][1] == "H+W1"
    names = [v for v, _, _ in X._variants([{"id": "W9"}], True, calendar_used=False)]
    assert names[:3] == ["H+P", "H+P~perm1", "H+P~perm2"] and "H+W9~shift52" in names and not any(n.startswith("H+W1") for n in names)


def test_with_the_calendar_not_used_the_tables_ran_on_h(plain):
    rec = json.loads((plain["on"] / "outside_factors.json").read_text())
    if rec["groups"][0]["verdict"] != X.USED:
        assert rec["base_in_force"] == "H"
        assert "H+W9" in rec["variants_run"] and not any(v.startswith("H+W1+") for v in rec["variants_run"])
