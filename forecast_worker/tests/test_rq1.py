"""P2 (RQ1) tests: publication-delay leak tests on hand-built vintages, the refusing ALFRED loader, controls, and an
end-to-end deterministic run on synthetic data."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from forecast_worker.experiments import harness, rq1, rq1_data as RD

UTC = "UTC"


def vint(rows):
    return RD._canonical([{"indicator_id": i, "period": p, "value": v, "available_at": a} for i, p, v, a in rows])


def monthly(ind, start, n, value=lambda k: 100.0 + k, lag_days=10):
    """One vintage per month: month p published lag_days after p ends, never revised."""
    out = []
    for k in range(n):
        p = pd.Timestamp(start) + pd.DateOffset(months=k)
        out.append((ind, p, value(k), (p + pd.offsets.MonthBegin(1) + pd.Timedelta(days=lag_days)).strftime("%Y-%m-%dT00:00:00Z")))
    return out


# ------------------------------------------------------------------------------------------- leak tests
def test_a_value_published_after_the_cutoff_is_never_used():
    # cutoff C(t) for t=2020-06 (gap 1) is 2020-08-01. July is published 2020-08-10 -> not usable; June is the latest.
    v = vint(monthly("X", "2018-01-01", 31, value=lambda k: math.exp(0.01 * k)))
    late = v.copy()
    late.loc[late.period == "2020-07-01", "value"] = 1e9            # the unpublished month carries an absurd value
    for vv in (v, late):
        f = rq1.ext_features(vv, [pd.Timestamp("2020-06-01")], 1, "realtime").iloc[0]
        assert f["X|age"] == 0.0                                    # latest usable month is June = t
        assert f["X|d1"] == pytest.approx(0.01) and f["X|d12"] == pytest.approx(0.12)
    assert RD.as_of(late, rq1.cutoff(pd.Timestamp("2020-06-01"), 1)).period.max() == pd.Timestamp("2020-06-01")


def test_a_later_revision_of_an_earlier_month_is_never_used():
    rows = monthly("X", "2018-01-01", 30, value=lambda k: math.exp(0.01 * k))
    t = pd.Timestamp("2020-06-01")
    before = rq1.ext_features(vint(rows), [t], 1, "realtime").iloc[0]
    # May 2020 revised to 1000x, published 2020-08-05: after C(t) = 2020-08-01
    revised = vint(rows + [("X", "2020-05-01", 1000.0, "2020-08-05T00:00:00Z")])
    after = rq1.ext_features(revised, [t], 1, "realtime").iloc[0]
    assert before.drop("t").equals(after.drop("t"))
    # the same revision published before the cutoff IS used (the test can fail)
    early = vint(rows + [("X", "2020-05-01", 1000.0, "2020-07-20T00:00:00Z")])
    assert rq1.ext_features(early, [t], 1, "realtime").iloc[0]["X|d1"] != pytest.approx(before["X|d1"])
    # and the oracle uses the final value whenever it was published
    assert RD.latest(revised).set_index("period").loc["2020-05-01", "value"] == 1000.0


def test_shifting_every_availability_date_forward_removes_the_feature():
    rows = monthly("X", "2018-01-01", 30, value=lambda k: math.exp(0.01 * k))
    t = pd.Timestamp("2020-06-01")
    v = vint(rows)
    assert rq1.ext_features(v, [t], 1, "realtime").iloc[0].drop("t").notna().all()
    shifted = v.assign(available_at=v.available_at + pd.DateOffset(years=5))
    f = rq1.ext_features(shifted, [t], 1, "realtime").iloc[0]
    assert f.drop("t").isna().all()
    # a 2-month shift moves the latest usable month back by 2 (age grows), never forward
    two = v.assign(available_at=v.available_at + pd.DateOffset(months=2))
    assert rq1.ext_features(two, [t], 1, "realtime").iloc[0]["X|age"] == 2.0


def test_target_lags_use_the_target_as_published_at_each_cutoff():
    rows = monthly("S", "2017-01-01", 42, value=lambda k: 100.0 + k)
    t = pd.Timestamp("2020-06-01")
    rev = vint(rows + [("S", "2020-05-01", 500.0, "2020-09-01T00:00:00Z")])     # after C(t) = 2020-08-01
    f = rq1.lag_features(rev, [t], 1, ["S"]).iloc[0]
    assert f["y_t"] == 141.0 and f["lag1"] == pytest.approx(math.log(140.0 / 141.0))


def test_text_month_is_usable_only_from_the_second_day_of_the_next_month():
    raw_vol = json.dumps({"timeline": [{"data": [{"date": f"2019{m:02d}15T000000Z", "value": 10 + m, "norm": 1000} for m in range(1, 13)]
                                                + [{"date": f"2020{m:02d}15T000000Z", "value": 20 + m, "norm": 1000} for m in range(1, 7)]}]}).encode()
    raw_tone = json.dumps({"timeline": [{"data": [{"date": f"2019{m:02d}15T000000Z", "value": -1.0} for m in range(1, 13)]
                                                 + [{"date": f"2020{m:02d}15T000000Z", "value": -2.0} for m in range(1, 7)]}]}).encode()
    v = RD._canonical(RD.gdelt_rows("th", raw_vol, raw_tone, pd.Timestamp("2020-07-01").date()))
    assert v[v.period == "2020-06-01"].available_at.iloc[0] == pd.Timestamp("2020-07-02", tz=UTC)
    # t=2020-05, gap 0: C = 2020-06-01, May is published 2020-06-02 -> April is the latest usable month
    f = rq1.text_features(v, [pd.Timestamp("2020-05-01")], 0).iloc[0]
    expect = math.log(24 / 1000 * 1e6) - np.mean([math.log((10 + m) / 1000 * 1e6) for m in range(4, 13)] +
                                                 [math.log((20 + m) / 1000 * 1e6) for m in range(1, 4)])
    assert f["txt:th|vol"] == pytest.approx(expect)


# ---------------------------------------------------------------------------------------- ALFRED loader
def page(obs, count, rt="1776-07-04", output_type=1):
    return json.dumps({"realtime_start": rt, "output_type": output_type, "units": "lin", "count": count,
                       "observations": obs}).encode()


def ob(d, start, v="1.0"):
    return {"date": d, "realtime_start": start, "realtime_end": "9999-12-31", "value": v}


def test_alfred_pages_are_joined_and_incomplete_clipped_or_dateless_responses_refused():
    p1, p2 = page([ob("2020-01-01", "2020-02-14")], 2), page([ob("2020-01-01", "2020-03-14", "2.0")], 2)
    rows = RD.alfred_pages_rows("S", [p1, p2])
    assert [r["available_at"] for r in rows] == ["2020-02-16T00:00:00Z", "2020-03-16T00:00:00Z"]
    with pytest.raises(SystemExit, match="incomplete paging"):
        RD.alfred_pages_rows("S", [p1])                                       # 1 of 2 rows: never truncated silently
    with pytest.raises(SystemExit, match="clipped"):
        RD.alfred_pages_rows("S", [page([ob("2020-01-01", "2020-02-14")], 1, rt="2000-01-01")])
    with pytest.raises(SystemExit, match="no assumed lag"):
        RD.alfred_pages_rows("S", [page([ob("2020-01-01", "1776-07-04")], 1)])
    with pytest.raises(SystemExit, match="count changed"):
        RD.alfred_pages_rows("S", [p1, page([ob("2020-01-01", "2020-03-14")], 3)])


# --------------------------------------------------------------------------------------------- controls
@pytest.mark.parametrize("how", ["placebo", "shuffled"])
def test_controls_keep_the_publication_pattern_and_have_no_revisions(how):
    rows = monthly("X", "2015-01-01", 60, value=lambda k: math.exp(0.02 * math.sin(k) + 0.005 * k))
    rows += [("X", "2016-03-01", 150.0, "2018-01-01T00:00:00Z")]             # one revision of the real series
    v = vint(rows)
    c = rq1.placebo_vintages(v, 7, how)
    assert len(c) == 60 and not c.duplicated(["indicator_id", "period"]).any()
    fr = RD.first_release(v).set_index("period")["available_at"]
    assert (c.set_index("period")["available_at"] == fr).all()
    d_real = np.diff(np.log(RD.latest(v).sort_values("period").value.to_numpy()))
    d_c = np.diff(np.log(c.sort_values("period").value.to_numpy()))
    if how == "shuffled":
        assert sorted(np.round(d_c, 10)) == sorted(np.round(d_real, 10))
    else:
        assert 0.5 < d_c.std() / d_real.std() < 2.0
    assert rq1.placebo_vintages(v, 7, how).equals(c)                           # seeded


def test_seasonal_analogue_is_the_horizon_month_a_year_or_two_before():
    f = pd.DataFrame({f"lag{k}": [float(k)] for k in range(1, 37)})
    assert rq1.with_seasonal(f, 1, 1)[["sa1", "sa2"]].iloc[0].tolist() == [10.0, 22.0]     # L=t+2: t-10, t-22
    assert rq1.with_seasonal(f, 1, 12)[["sa1", "sa2"]].iloc[0].tolist() == [11.0, 23.0]    # L=t+13: t-11, t-23
    assert rq1.with_seasonal(f, 2, 12)[["sa1", "sa2"]].iloc[0].tolist() == [10.0, 22.0]


# ------------------------------------------------------------------------------------------ end to end
def _synthetic_indicator(shift_after=None):
    rows = monthly("IND", "2008-01-01", 144, value=lambda k: 100 * math.exp(0.003 * k + 0.05 * math.sin(2 * math.pi * k / 12 + 1)), lag_days=5)
    v = vint(rows)
    if shift_after is not None:                       # every row published after `shift_after` is multiplied by 10
        late = v.available_at > pd.Timestamp(shift_after, tz=UTC)
        v.loc[late, "value"] = v.loc[late, "value"] * 10.0
    return v


def _config(tmp_path, name="rq1_synth"):
    cfg = {"name": name, "kind": "rq1_indicators", "dataset": {"id": "synthetic_monthly"}, "frequency": "monthly",
           "horizons": [1, 3], "origins": {"count": 2, "spacing": 3}, "gap": 0, "models": ["lgbm_lags"], "seed": 5,
           "hierarchy": False,
           "params": {"indicators": {"name": "synthetic", "ids": ["IND"]}, "train_start": "2012-01-01", "placebo_draws": 2,
                      "shuffled_draws": 1, "inner_months": 6, "workers": 1, "n_boot": 200,
                      "param_sets": {"small": {"n_estimators": 20, "num_leaves": 4}, "tiny": {"n_estimators": 10, "num_leaves": 3}}}}
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(cfg))
    return p


def test_end_to_end_is_deterministic_verified_and_blind_to_rows_published_after_the_last_cutoff(tmp_path, monkeypatch):
    from forecast_worker.experiments import rq1_sources
    monkeypatch.setattr(rq1_sources, "load", lambda spec: (_synthetic_indicator(), {}))
    cfg = _config(tmp_path)
    a = harness.run(cfg, tmp_path / "a")
    b = harness.run(cfg, tmp_path / "b")
    assert harness.verify(a) == [] and harness.verify(b) == []
    for name in ("forecasts.parquet", "metrics.csv", "comparisons.csv", "results.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    man = json.loads((a / "manifest.json").read_text())
    last_cutoff = pd.Timestamp(man["origins"][-1]) + pd.DateOffset(months=1)          # gap 0: C(O) = O + 1 month
    # rows published after the last cutoff are garbage: real-time forecasts must not change; the oracle may
    monkeypatch.setattr(rq1_sources, "load", lambda spec: (_synthetic_indicator(shift_after=last_cutoff), {}))
    c = harness.run(cfg, tmp_path / "c")
    fa, fc = pd.read_parquet(a / "forecasts.parquet"), pd.read_parquet(c / "forecasts.parquet")
    # (the garbage can push the linear oracle to overflow, which removes points like-for-like: compare common points)
    k = ["series", "origin", "horizon", "method"]
    m = fa.merge(fc, on=k, suffixes=("_a", "_c"))
    rt = m[m.method.str.contains(":history|:realtime")]
    assert len(rt) >= 48 and np.array_equal(rt.yhat_a.to_numpy(), rt.yhat_c.to_numpy())
    orc = m[m.method == "lgbm:oracle"]
    assert not np.allclose(orc.yhat_a.to_numpy(), orc.yhat_c.to_numpy())
    comps = pd.read_csv(a / "comparisons.csv")
    conf = comps[comps.family.str.startswith("confirmatory")]
    assert set(conf.a) == {"lgbm:realtime"} and set(conf.b) == {"lgbm:history"} and len(conf) == 2


def test_a_final_run_scores_reserved_targets_and_its_features_still_end_before_the_reserved_block(tmp_path, monkeypatch):
    # P6: run_rq1 dropped the reserved months from the target table unconditionally, so a --final run had no value to
    # score any reserved target against. A final run must score them; a development run must stay unchanged.
    from forecast_worker.experiments import rq1_sources
    monkeypatch.setattr(rq1_sources, "load", lambda spec: (_synthetic_indicator(), {}))
    monkeypatch.setenv("THESIS_FINAL_LEDGER", str(tmp_path / "ledger.jsonl"))
    cfg = json.loads(_config(tmp_path).read_text())
    cfg.update({"horizons": [1, 12], "origins": {"count": 1, "spacing": 3}})     # one origin, 2018-12: before the block
    p = tmp_path / "final.json"
    p.write_text(json.dumps(cfg))
    out = harness.run(p, tmp_path / "final", final=True)
    assert harness.verify(out) == []
    man = json.loads((out / "manifest.json").read_text())
    assert man["origins"] == ["2018-12-01"] and man["reserved"]["opened"] is True
    fc = pd.read_parquet(out / "forecasts.parquet")
    assert set(fc.ds) == {"2019-01-01", "2019-12-01"}                             # synthetic reserved block: 2019
    assert fc.y.notna().all() and set(fc.horizon) == {1, 12} and fc.series.nunique() == 4
    res = json.loads((out / "results.json").read_text())
    assert pd.Timestamp(res["pseudo_origins_used"][1]) <= pd.Timestamp("2018-12-01")
    # an origin inside the reserved block is refused (features use only rows before the block)
    cfg["horizons"] = [1, 3]
    p.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="must precede"):
        harness.run(p, tmp_path / "final2", final=True)
    # a development run never sees the reserved block
    dev = harness.run(_config(tmp_path, "dev"), tmp_path / "dev")
    assert pd.to_datetime(pd.read_parquet(dev / "forecasts.parquet").ds).max() < pd.Timestamp("2019-01-01")


def test_a_theme_with_only_one_part_downloaded_gives_only_that_part_and_no_nan_column():
    raw_vol = json.dumps({"timeline": [{"data": [{"date": f"2019{m:02d}15T000000Z", "value": m, "norm": 1000} for m in range(1, 13)]
                                                + [{"date": f"2020{m:02d}15T000000Z", "value": 5, "norm": 1000} for m in range(1, 7)]}]}).encode()
    v = RD._canonical(RD.gdelt_rows("th", raw_vol, None, pd.Timestamp("2020-07-01").date()))
    assert set(v.indicator_id) == {"th:vol"}
    f = rq1.text_features(v, [pd.Timestamp("2020-06-01")], 1)
    assert list(f.columns) == ["t", "txt:th|vol"] and f["txt:th|vol"].notna().all()


def test_a_text_run_whose_text_features_are_never_defined_is_refused(tmp_path, monkeypatch):
    from forecast_worker.experiments import rq1_sources
    zero = RD._canonical([{"indicator_id": "th:vol", "period": r[1], "value": 0.0, "available_at": r[3]}
                          for r in monthly("th", "2008-01-01", 144)])          # no matching article in any month
    monkeypatch.setattr(rq1_sources, "load", lambda spec: (zero, {}) if spec["name"] == "text" else (_synthetic_indicator(), {}))
    cfg = json.loads(_config(tmp_path).read_text())
    cfg.update({"kind": "rq1_text"})
    cfg["params"].update({"text": {"name": "text", "themes": ["th"]}, "text_shuffled_draws": 1})
    p = tmp_path / "text.json"
    p.write_text(json.dumps(cfg))
    with pytest.raises(SystemExit, match="txt:th\\|vol"):
        harness.run(p, tmp_path / "t")
