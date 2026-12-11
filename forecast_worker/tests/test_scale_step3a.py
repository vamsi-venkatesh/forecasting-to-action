"""Scale path step 3a: demand classes, intermittent candidates, global LightGBM, scale-rule-2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_worker import scale
from forecast_worker.calendar import WEEKLY
from forecast_worker.scale import classify as CL
from forecast_worker.scale import pipeline as P
from forecast_worker.scale import rule2 as R2
from forecast_worker.scale.globalml import GlobalLGBM, objective
from forecast_worker.scale.panel import from_frame
from forecast_worker.scale.roll import Roller

from .test_scale_path import ANSWERS, NOW

END = pd.Timestamp("2026-09-28")
PARAMS2 = {"frequency": "weekly", "answers": ANSWERS, "scale_rule": "scale-rule-2"}   # rule 2 by parameter (not the default since 3b)


def _mix_frame(n: int = 24, weeks: int = 150, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        t = np.arange(weeks)
        if i % 2 == 0:
            y = rng.poisson(20 * (1 + 0.3 * np.sin(2 * np.pi * t / 52)))
        else:
            y = rng.poisson(rng.uniform(0.1, 0.6), weeks)
        ds = pd.date_range(END - pd.Timedelta(weeks=weeks - 1), periods=weeks, freq="W-MON")
        rows.append(pd.DataFrame({"series_id": f"S{i:03d}", "week_start": ds, "qty": y.astype(float)}))
    df = pd.concat(rows, ignore_index=True)
    df["available_at"] = (df.week_start + pd.Timedelta(days=9)).dt.strftime("%Y-%m-%dT00:00:00Z")
    df["week_start"] = df.week_start.dt.strftime("%Y-%m-%d")
    return df


def _write(d: Path, df: pd.DataFrame | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (df if df is not None else _mix_frame()).to_csv(d / "sales_weekly.csv", index=False)
    return d


def _hashes(out: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name != "scale_timing.json"}


@pytest.fixture(scope="module")
def run2(tmp_path_factory):
    base = tmp_path_factory.mktemp("r2")
    data = _write(base / "in")
    out = base / "out"; out.mkdir()
    res = scale.evaluate(data, out, PARAMS2, now=NOW)
    return data, out, res


# ---------------------------------------------------------------- classification
def test_classification_of_hand_built_series():
    assert CL.of_values(np.array([10, 11, 9, 10, 12, 10, 9, 11.0]))[2] == "smooth"
    assert CL.of_values(np.array([1, 40, 2, 60, 1, 50, 3, 45.0]))[2] == "erratic"
    assert CL.of_values(np.array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1.0]))[2] == "intermittent"
    assert CL.of_values(np.array([0, 0, 30, 0, 0, 1, 0, 0, 50, 0, 0, 2.0]))[2] == "lumpy"
    assert CL.of_values(np.zeros(10))[2] == "no_demand"
    adi, cv2, _ = CL.of_values(np.array([0, 2, 0, 2.0]))
    assert adi == 2.0 and cv2 == 0.0
    # exactly on the cut-offs: >= goes to the slow / variable side
    assert CL.of_values(np.r_[np.ones(33), np.zeros(11)])[2] == "intermittent"      # ADI 44/33 = 1.333 >= 1.32


def _panel(df):
    f = pd.DataFrame({"unique_id": df.series_id, "ds": pd.to_datetime(df.week_start), "y": df.qty,
                      "available_at": pd.to_datetime(df.available_at, utc=True)})
    return from_frame(f, now=NOW)


def test_classes_use_no_value_after_the_first_origin():
    df = _mix_frame()
    o = pd.Timestamp(END - pd.Timedelta(weeks=40))
    cut = pd.Timestamp(o + pd.Timedelta(weeks=2), tz="UTC").value
    a = CL.classify(_panel(df), o, cut)
    later = df.copy()
    m = pd.to_datetime(later.week_start) > o
    later.loc[m, "qty"] = np.where(later.loc[m, "qty"] > 0, 0.0, 99.0)       # flip every later value
    b = CL.classify(_panel(later), o, cut)
    pd.testing.assert_frame_equal(a, b)


def test_classes_recorded_and_summarised(run2):
    data, out, res = run2
    cl = pd.read_csv(out / "demand_classes.csv")
    assert len(cl) == 24 and set(cl.demand_class) <= set(CL.CLASSES)
    rep = json.loads((out / "evaluation_report.json").read_text())
    assert rep["demand_classes"]["series"] == 24 and abs(sum(rep["demand_classes"]["share"].values()) - 1) < 1e-9
    frozen = json.loads((out / "selection_frozen.json").read_text())
    assert frozen["rule"]["id"] == "scale-rule-2" and frozen["demand_classes_sha256"]


# ---------------------------------------------------------------- intermittent candidates
def test_intermittent_forecasts_are_non_negative_and_only_for_slow_classes():
    df = _mix_frame()
    p = _panel(df)
    o = pd.Timestamp(END - pd.Timedelta(weeks=30))
    cl = CL.classify(p, o, pd.Timestamp(o + pd.Timedelta(weeks=2), tz="UTC").value)
    p.segment = cl.demand_class.to_numpy(object)
    ro = Roller(p, range(len(p.ids)), WEEKLY, 1, 4, {"ets_search": "restricted", "context": None})
    origins = [o + pd.Timedelta(weeks=k) for k in range(3)]
    slow = set(CL.SLOW)
    out, sk = ro.roll(["croston_sba", "tsb", "adida", "imapa", "moving_average_13"], origins, {0}, {},
                      {m: slow for m in ("croston_sba", "tsb", "adida", "imapa", "moving_average_13")})
    assert len(out["yhat"]) and (out["yhat"] >= 0).all()
    assert set(p.segment[out["row"].astype(int)]) <= slow


def test_ranges_and_issue_are_non_negative_for_non_negative_series(run2):
    data, out, res = run2
    iss = pd.read_csv(out / "issued_forecast.csv")
    for c in ("lo", "lo_50", "lo_90"):
        assert (iss[c].dropna() >= 0).all()
    fc = pd.read_csv(out / "evaluation_forecasts.csv")
    assert (fc.lo_80.dropna() >= 0).all() and (fc.lo_90.dropna() >= 0).all()
    rep = json.loads((out / "evaluation_report.json").read_text())
    for seg, x in rep["holdout"]["by_class"].items():                 # coverage reported per class, every candidate
        for m, v in x["comparable"].items():
            assert "coverage_80" in v and "coverage_90" in v and "rmsse" in v and "bias_rel" in v


# ---------------------------------------------------------------- the rule
def test_rule2_does_not_pick_the_zero_forecast_that_mase_picks():
    rng = np.random.default_rng(0)
    n, sids = 52, [f"S{i}" for i in range(20)]
    y = (rng.random((20, n)) < 0.3).astype(float)                    # sells one unit in ~30 % of weeks
    hist = (rng.random((20, 104)) < 0.3).astype(float)
    sc = pd.DataFrame({"mase_scale": np.abs(np.diff(hist, axis=1)).mean(1), "rmsse_scale": (np.diff(hist, axis=1) ** 2).mean(1)}, index=sids)
    rate = np.repeat(hist.mean(1, keepdims=True), n, axis=1)
    frame = lambda f: pd.DataFrame({"unique_id": np.repeat(sids, n), "y": y.ravel(), "yhat": f.ravel()})
    zero, mean = P.metrics(frame(np.zeros_like(y)), sc), P.metrics(frame(rate), sc)
    assert zero["mase"] < mean["mase"] * 0.95 and zero["rmsse"] > mean["rmsse"]
    # rule 1 (MASE, margin 5 %): the zero forecast beats the rate baseline and is selected
    assert P.select({"naive": mean, "ets": zero}, WEEKLY)["selected"] == "ets"
    # rule 2 (RMSSE, margin 5 %) on the same numbers: the rate baseline stays
    d = R2.select_segment({"moving_average_13": mean, "tsb": zero}, "intermittent", WEEKLY)
    assert d["selected"] == "moving_average_13" and d["baseline"] == "moving_average_13"
    # and smooth segments use seasonal naive as their baseline
    assert R2.select_segment({"seasonal_naive_52": mean, "ets": {**mean, "rmsse": mean["rmsse"] * 0.9}}, "smooth", WEEKLY)["selected"] == "ets"


def test_selection_is_per_segment_and_frozen_before_the_tail(run2):
    data, out, res = run2
    frozen = json.loads((out / "selection_frozen.json").read_text())
    assert set(frozen["selected_by_segment"]) == set(frozen["segments"])
    for seg, v in frozen["segments"].items():
        assert v["baseline"] in {R2.baseline_of(seg, WEEKLY), "naive"}
        if seg in ("smooth", "erratic"):
            assert not {"croston_sba", "tsb", "adida", "imapa", "moving_average_13"} & set(v["candidates"])
    iss = pd.read_csv(out / "issued_forecast.csv")
    assert (iss.model == iss.demand_class.map(frozen["selected_by_segment"])).all()
    assert frozen["rule1_shadow"]["rule"] == "scale-rule-1"


def test_rule2_bytes_do_not_depend_on_workers_and_standalone_issue_reproduces(run2, tmp_path):
    data, out, res = run2
    o2 = tmp_path / "w3"; o2.mkdir()
    scale.evaluate(data, o2, {**PARAMS2, "workers": 3}, now=NOW)        # 3 pool workers; LightGBM always 1 thread
    assert _hashes(o2) == _hashes(out)
    d2 = tmp_path / "issue_in"; d2.mkdir()
    (d2 / "sales_weekly.csv").write_bytes((data / "sales_weekly.csv").read_bytes())
    (d2 / "scale_issue_calibration.json").write_bytes((out / "scale_issue_calibration.json").read_bytes())
    o3 = tmp_path / "issue_out"; o3.mkdir()
    scale.issue(d2, o3, {**PARAMS2, "issued_at": NOW.isoformat()})
    assert (o3 / "issued_forecast.csv").read_bytes() == (out / "issued_forecast.csv").read_bytes()


def test_rule3_is_the_default_and_rule2_needs_the_parameter(tmp_path):
    data = _write(tmp_path / "in")
    out = tmp_path / "out"; out.mkdir()
    plain = {k: v for k, v in PARAMS2.items() if k != "scale_rule"}
    assert P.rule_of(plain) == "scale-rule-3" == P.DEFAULT_RULE          # SCALE_PATH §8.3 decision D (step 3b)
    assert P.rule_of(PARAMS2) == "scale-rule-2" and P.rule_of({**plain, "scale_rule": "scale-rule-1"}) == "scale-rule-1"
    res = scale.evaluate(data, out, plain, now=NOW)
    assert res["summary"]["rule"] == "scale-rule-3" and isinstance(res["summary"]["selected"], dict)
    assert json.loads((out / "selection_frozen.json").read_text())["accuracy_tier"] == "standard"     # no CES by default
    with pytest.raises(SystemExit):
        scale.evaluate(data, out, {**PARAMS2, "scale_rule": "scale-rule-9"}, now=NOW)


# ---------------------------------------------------------------- global LightGBM
def test_lightgbm_features_use_no_value_after_the_cutoff_and_threads_do_not_change_it():
    df = _mix_frame(n=16, weeks=120)
    o = pd.Timestamp(END - pd.Timedelta(weeks=20))
    cut = pd.Timestamp(o + pd.Timedelta(weeks=2), tz="UTC").value
    p = _panel(df)
    obj = objective(p, o, cut)
    assert obj["objective"] == "tweedie"
    a, _, _ = GlobalLGBM(p, WEEKLY, 1, 4, 1, obj).roll([o], {0}, {})
    b, _, _ = GlobalLGBM(p, WEEKLY, 1, 4, 4, obj).roll([o], {0}, {})
    assert np.array_equal(a["yhat"], b["yhat"]) and len(a["yhat"]) == 16 * 4     # bitwise, 1 vs 4 threads
    later = df.copy(); m = pd.to_datetime(later.week_start) > o
    later.loc[m, "qty"] = 500.0
    c, _, _ = GlobalLGBM(_panel(later), WEEKLY, 1, 4, 1, obj).roll([o], {0}, {})
    assert np.array_equal(a["yhat"], c["yhat"])
    assert (a["yhat"] >= 0).all()                                         # Tweedie: log link


def test_objective_rule_is_regression_for_non_count_data():
    df = _mix_frame(n=4, weeks=60)
    df["qty"] = df.qty + 0.5
    p = _panel(df)
    assert objective(p, END, pd.Timestamp(END, tz="UTC").value)["objective"] == "regression"


# ---------------------------------------------------------------- M5 loader cut
def test_m5_loader_never_reads_the_reserved_block(tmp_path, monkeypatch):
    from forecast_worker.experiments.datasets import data_dir
    if not (data_dir() / "m5/extracted/sales_train_evaluation.csv").exists():
        pytest.skip("M5 data not on this machine")
    from tools import scale_bench as B
    seen = []
    real = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda path, *a, **k: seen.append(str(path)) or real(path, *a, **k))
    out = B.m5_weekly(tmp_path / "m5", n_items=3)
    assert not any("test" in Path(s).name for s in seen)
    monkeypatch.setattr(pd, "read_csv", real)
    df = pd.read_csv(out / "sales_weekly.csv", parse_dates=["week_start"])
    assert (df.week_start + pd.Timedelta(days=6)).max() <= B.M5_LAST_DEV_DAY == pd.Timestamp("2016-05-22")
    assert df.series_id.nunique() == 30 and json.loads((out / "m5_cut.json").read_text())["last_day_read"] == "2016-05-22"
