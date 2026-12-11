"""Scale path (forecast_worker/scale): determinism, no future information, origin budget, point-only fits, ranges from
out-of-sample errors only, engine routing, and a hand-checkable seasonal-naive case. The default path's bytes are pinned
separately (test_scale_default_unchanged.py)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_worker import run as worker_run
from forecast_worker import scale
from forecast_worker.calendar import WEEKLY
from forecast_worker.scale import panel as P
from forecast_worker.scale.roll import Roller, chunks, frame

ANSWERS = {"quantity_columns": {"qty": "units"}, "missing_weeks": "missing"}
PARAMS = {"frequency": "weekly", "answers": ANSWERS, "scale_rule": "scale-rule-1"}   # steps 1-2 pinned: rule 1 by parameter (the default is rule 3 since step 3b decision D)
END = pd.Timestamp("2026-09-28")
NOW = pd.Timestamp("2026-11-14", tz="UTC")


def _write(d: Path, n=6, weeks=170, seed=3, overrides=None, delays=None) -> Path:
    """n weekly series (seasonal Poisson), published 9 days after the week starts; overrides {(sid, week_index): y},
    delays {(sid, week_index): days after the week starts}."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = END - pd.Timedelta(weeks=weeks - 1)
    with (d / "sales_weekly.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["series_id", "week_start", "qty", "available_at"])
        for i in range(n):
            sid = f"S{i}"
            mean = 20 + 10 * i + 8 * np.sin(2 * np.pi * np.arange(weeks) / 52 + i)
            y = rng.poisson(mean).astype(float)
            for k in range(weeks):
                ws = start + pd.Timedelta(weeks=k)
                v = (overrides or {}).get((sid, k), y[k])
                av = ws + pd.Timedelta(days=(delays or {}).get((sid, k), 9))
                w.writerow([sid, ws.date().isoformat(), v, av.strftime("%Y-%m-%dT%H:%M:%SZ")])
    return d


def _eval(data: Path, out: Path, **extra) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    return scale.evaluate(data, out, {**PARAMS, **extra}, now=NOW)


def _hashes(out: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.name != "scale_timing.json"}


@pytest.fixture(scope="module")
def run_a(tmp_path_factory):
    base = tmp_path_factory.mktemp("scale")
    data = _write(base / "in")
    res = _eval(data, base / "out")
    return data, base / "out", res


def test_same_input_gives_the_same_bytes(run_a, tmp_path):
    data, out, _ = run_a
    _eval(data, tmp_path / "again")
    assert _hashes(out) == _hashes(tmp_path / "again")
    assert len(_hashes(out)) == 7                         # every output except the timing block is pinned


def test_origin_budget_refit_schedule_and_rule_id(run_a):
    _, out, res = run_a
    rep = json.loads((out / "evaluation_report.json").read_text())
    frozen = json.loads((out / "selection_frozen.json").read_text())
    s = scale.DEFAULTS["weekly"]
    assert len(rep["population"]["backtest_origins"]) == s["origins"] == 8
    assert frozen["refit_at"] == [0] and s["refit"] == 8  # weekly default: one fit per backtest, rolled forward
    # 6 series x 4 fitted candidates x 1 fit; the tail only rolls forward; the issue re-estimates the selected parts
    assert rep["fits"]["backtest"] == 6 * 4 and rep["fits"]["tail"] == 0
    assert frozen["rule"]["id"] == "scale-rule-1" and frozen["rule"]["id"] != "2" and "NOT the frozen product rule v2" in frozen["rule"]["derived_from"]
    assert "combo" not in frozen["cv_comparable"] and "ces" not in frozen["cv_comparable"] and "ets_theta" in frozen["cv_comparable"]
    assert res["summary"]["rule"] == "scale-rule-1"
    timing = json.loads((out / "scale_timing.json").read_text())["seconds"]
    assert {"load", "backtest", "calibration", "selection", "issue", "total"} <= set(timing)
    assert set(timing["backtest"]) == {"naive", "seasonal_naive_52", "ets", "theta"}


def test_refit_every_k_is_honoured(tmp_path):
    data = _write(tmp_path / "in", n=2)
    _eval(data, tmp_path / "out", scale_refit=3)
    rep = json.loads((tmp_path / "out" / "evaluation_report.json").read_text())
    frozen = json.loads((tmp_path / "out" / "selection_frozen.json").read_text())
    assert frozen["refit_at"] == [0, 3, 6] and rep["fits"]["backtest"] == 2 * 4 * 3 and rep["fits"]["tail"] == 0


def test_ranges_only_from_out_of_sample_errors_with_n_reported(run_a):
    _, out, _ = run_a
    pr = pd.read_csv(out / "prequential_ranges.csv", parse_dates=["origin", "ds"])
    fc = pd.read_csv(out / "evaluation_forecasts.csv", parse_dates=["origin", "ds"])
    sel = json.loads((out / "selection_frozen.json").read_text())["decision"]["selected"]
    assert len(pr) and (pr.ds > pr.origin).all()          # every scored point is a forecast of a later period
    # each scored origin had at least minimum_series_scores earlier errors of that series and horizon, all from
    # forecasts this run made out of sample (backtest or tail rows of the selected model), published by its cutoff
    own = fc[fc.model == sel]
    for (sid, hz), g in pr.groupby(["unique_id", "horizon"]):
        past = own[(own.unique_id == sid) & (own.horizon == hz)]
        for o in g.origin:
            prior = past[(past.origin < o) & (past.ds + pd.Timedelta(days=9) <= o + pd.Timedelta(weeks=2))]
            assert len(prior) >= 10
    unc = json.loads((out / "uncertainty_report.json").read_text())
    assert unc["record"] == "prequential" and all("n" in x and "status" in x for x in unc["by_horizon"])
    assert unc["status"] in ("passed held-out coverage", "not validated on every horizon")
    issued = pd.read_csv(out / "issued_forecast.csv")
    assert set(issued.validation_scope) <= {"pooled leaf", "not validated"}
    ok = issued.dropna(subset=["lo"])
    assert ((ok.lo_90 <= ok.lo) & (ok.lo <= ok.lo_50) & (ok.hi_50 <= ok.hi) & (ok.hi <= ok.hi_90)).all()


def test_changing_later_actuals_changes_no_earlier_forecast_or_range(run_a, tmp_path):
    data, out, _ = run_a
    weeks, k = 170, 163                                  # poison every value from week index 163 on
    poison = {(f"S{i}", j): 1e7 for i in range(6) for j in range(k, weeks)}
    out2 = tmp_path / "poison"
    _eval(_write(tmp_path / "in2", overrides=poison), out2)
    boundary = END - pd.Timedelta(weeks=weeks - 1 - k)   # first poisoned week
    a = pd.read_csv(out / "evaluation_forecasts.csv", parse_dates=["origin", "ds"])
    b = pd.read_csv(out2 / "evaluation_forecasts.csv", parse_dates=["origin", "ds"])
    keys = ["split", "model", "unique_id", "origin", "horizon"]
    m = a.merge(b, on=keys, suffixes=("_a", "_b"))
    early = m[m.origin < boundary]
    assert len(early) > 100
    np.testing.assert_allclose(early.yhat_a, early.yhat_b)
    # ranges at an origin whose issue cutoff precedes the first poisoned publication are unchanged too
    pa = pd.read_csv(out / "prequential_ranges.csv", parse_dates=["origin"]); pb = pd.read_csv(out2 / "prequential_ranges.csv", parse_dates=["origin"])
    pm = pa.merge(pb, on=["unique_id", "origin", "horizon"], suffixes=("_a", "_b"))
    safe = pm[pm.origin + pd.Timedelta(weeks=2) < boundary + pd.Timedelta(days=9)]
    assert len(safe)
    np.testing.assert_allclose(safe.lo_80_a, safe.lo_80_b); np.testing.assert_allclose(safe.hi_80_a, safe.hi_80_b)


def test_a_late_published_row_is_never_read_before_it_is_published(tmp_path):
    """Leak check (b) of test_leak_checks.py on the scale path: a historical value published late is masked and
    forward-filled at every origin before its publication, exactly as if the row were absent."""
    k, sid = 150, "S1"
    late = _write(tmp_path / "late", overrides={(sid, k): 1e6}, delays={(sid, k): 7 * 40})
    gone = _write(tmp_path / "gone", overrides={(sid, k): 1e6})
    # 'gone' variant: the row is removed from the file (missing period -> forward-filled at load, never published)
    rows = [r for r in csv.reader((gone / "sales_weekly.csv").open())]
    target = (END - pd.Timedelta(weeks=170 - 1 - k)).date().isoformat()
    with (gone / "sales_weekly.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows([r for r in rows if not (r[0] == sid and r[1] == target)])
    pa, pb = P.load(late, ANSWERS, WEEKLY, NOW), P.load(gone, ANSWERS, WEEKLY, NOW)
    origins = [pd.Timestamp(target) + pd.Timedelta(weeks=w) for w in range(0, 12)]
    ra, rb = Roller(pa, range(len(pa.ids)), WEEKLY, 1, 4, {"context": None}), Roller(pb, range(len(pb.ids)), WEEKLY, 1, 4, {"context": None})
    fa = frame([ra.roll(["naive", "ets"], origins, {0, 4, 8}, {})[0]], pa, origins)
    fb = frame([rb.roll(["naive", "ets"], origins, {0, 4, 8}, {})[0]], pb, origins)
    pd.testing.assert_frame_equal(fa, fb)
    assert fa.yhat.max() < 1e5                              # the spike never entered any history


def test_point_only_no_level_is_ever_passed(tmp_path, monkeypatch):
    from statsforecast import models as M
    calls = []
    for cls in (M.AutoETS, M.AutoTheta, M.Naive, M.SeasonalNaive):
        for meth in ("forward", "forecast", "predict", "fit"):
            real = getattr(cls, meth)

            def spy(self, *a, _real=real, _name=f"{cls.__name__}.{meth}", **kw):
                calls.append((_name, kw.get("level")))
                return _real(self, *a, **kw)
            monkeypatch.setattr(cls, meth, spy)
    _eval(_write(tmp_path / "in", n=3), tmp_path / "out")
    assert calls and all(level is None for _, level in calls)
    # our code calls fit and forward only; Naive/SeasonalNaive.forward delegate to their own forecast (level=None)
    names = {n for n, _ in calls}
    assert {"AutoETS.fit", "AutoETS.forward", "AutoTheta.fit", "AutoTheta.forward"} <= names
    assert {n for n in names if not n.endswith((".fit", ".forward"))} <= {"Naive.forecast", "SeasonalNaive.forecast"}


def test_hand_checkable_seasonal_naive_and_naive():
    weeks = 160
    ds = pd.date_range(END - pd.Timedelta(weeks=weeks - 1), periods=weeks, freq="W-MON")
    y = np.array([10.0 + (k % 52) for k in range(weeks)])
    df = pd.DataFrame({"unique_id": "A", "ds": ds, "y": y, "available_at": (ds + pd.Timedelta(days=9)).tz_localize("UTC")})
    p = P.from_frame(df)
    origins = [ds[120], ds[130]]
    ro = Roller(p, range(1), WEEKLY, 1, 4, {"context": None})
    f = frame([ro.roll(["naive", "seasonal_naive_52"], origins, {0}, {})[0]], p, origins)
    pos = {d: i for i, d in enumerate(ds)}
    for r in f.itertuples():
        t = pos[pd.Timestamp(r.ds)]
        assert pd.Timestamp(r.ds) == pd.Timestamp(r.origin) + pd.Timedelta(weeks=1 + r.horizon)   # gap 1 skipped
        if r.model == "naive":
            assert r.yhat == y[pos[pd.Timestamp(r.origin)]]
        else:
            assert r.yhat == y[t - 52]


def test_combination_is_the_mean_of_its_parts(run_a):
    _, out, _ = run_a
    fc = pd.read_csv(out / "evaluation_forecasts.csv")
    cv = fc[fc.split == "cv"].pivot_table(index=["unique_id", "origin", "horizon"], columns="model", values="yhat")
    np.testing.assert_allclose(cv["ets_theta"], (cv["ets"] + cv["theta"]) / 2, rtol=1e-9, atol=1e-6)


def test_chunking_does_not_change_results(run_a, tmp_path):
    data, out, _ = run_a
    _eval(data, tmp_path / "c2", scale_chunk_size=2)
    a, b = _hashes(out), _hashes(tmp_path / "c2")
    assert a == b                    # step 2: chunk size is execution and is recorded only in scale_timing.json
    assert json.loads((tmp_path / "c2" / "scale_timing.json").read_text())["execution"]["chunk_size"] == 2
    assert [list(c) for c in chunks(5, 2)] == [[0, 1], [2, 3], [4]]


def test_engine_flag_routes_only_on_scale(tmp_path, monkeypatch):
    seen = []
    import forecast_worker.evaluate as E
    monkeypatch.setattr(E, "evaluate", lambda data, out, params: seen.append(("default", params.get("engine"))) or {"outputs": [], "summary": {}})
    monkeypatch.setattr(scale, "evaluate", lambda data, out, params: seen.append(("scale", params.get("engine"))) or {"outputs": [], "summary": {}})
    data = _write(tmp_path / "in", n=1)
    job = lambda **p: {"kind": "evaluate", "inputs": {"sales_weekly.csv": str(data / "sales_weekly.csv")}, "params": {**PARAMS, **p}}
    worker_run.run_evaluate(job(), tmp_path)
    worker_run.run_evaluate(job(engine="scale"), tmp_path)
    worker_run.run_evaluate(job(engine="default"), tmp_path)
    assert seen == [("default", None), ("scale", "scale"), ("default", "default")]


def test_scale_issue_reproduces_the_evaluation_issue_and_refuses_a_changed_contract(run_a, tmp_path):
    data, out, _ = run_a
    job = {"kind": "issue", "inputs": {"sales_weekly.csv": str(data / "sales_weekly.csv"),
                                       "scale_issue_calibration.json": str(out / "scale_issue_calibration.json")},
           "params": {**PARAMS, "engine": "scale", "issued_at": NOW.isoformat()}}
    o = tmp_path / "issue"; o.mkdir()
    res = worker_run.run_issue(job, o)
    assert res["summary"]["engine"] == "scale"
    pd.testing.assert_frame_equal(pd.read_csv(o / "issued_forecast.csv"), pd.read_csv(out / "issued_forecast.csv"))
    bad = json.loads((out / "scale_issue_calibration.json").read_text()); bad["model"] = "naive"
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    job["inputs"]["scale_issue_calibration.json"] = str(tmp_path / "bad.json")
    with pytest.raises(SystemExit):
        worker_run.run_issue(job, o)
