"""P5c: interval policy v8 (locally scaled conformal at nested 50/80/90 levels, a statistically sound holdout
qualification), while frozen v7 and v6 contracts replay exactly as before (hashes pinned from the P5b head 1906e17)."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from forecast_worker import calibration as C       # noqa: E402
from forecast_worker.calendar import MONTHLY        # noqa: E402
from forecast_worker.tests.test_p5a_calibration import _cal   # noqa: E402

V7_SHA = "a27b9e9188e472aac608d327c729a836c299f1470e81637d3c8bdab65cc760f3"      # computed with the 1906e17 code
V7_AUDIT_SHA = "914d4873551b3d638e4a1ace709c81a150463f36e736e7de803198e4b67a8080"
V6_SHA = "d16f480570e8ba2884ae24c39dcb1d10e4fa12642b1ca62ba3250004a6064f31"


def _ho():
    return pd.DataFrame({"unique_id": ["calm", "nat", "tiny"], "horizon": 1, "yhat": 50.0, "lo": [np.nan, 40.0, np.nan],
                         "hi": [np.nan, 61.0, np.nan], "ds": pd.Timestamp("2031-01-01"), "y": 50.0,
                         "origin": pd.Timestamp("2030-12-01")})


def test_frozen_v7_and_v6_contracts_replay_exactly_and_v8_is_the_default(tmp_path):
    cal = _cal({"calm": 1.0, "wild": 20.0, "mid": 5.0, "nat": 5.0, "tiny": 5.0}, native={"nat"}, short={"tiny"})
    v7 = C.fit(cal, tmp_path, "ets", "monthly", 1, 0, "2030-01-01", sorted(cal.unique_id.unique()), policy=7)
    assert v7["sha256"] == V7_SHA and v7["policy"]["version"] == 7
    rep = C.audit(v7, _ho())
    assert hashlib.sha256(json.dumps(rep, sort_keys=True).encode()).hexdigest() == V7_AUDIT_SHA
    out = C.apply_leaf(_ho(), v7)
    assert list(out.columns) == ["unique_id", "horizon", "yhat", "lo", "hi", "ds", "y", "origin", "range_method"]
    assert out[["lo", "hi"]].round(6).values.tolist() == [[49.218092, 50.781908], [40.0, 61.0], [46.878128, 53.329775]]
    v6 = C.fit(_cal({"s1": 1.0, "s2": 2.0, "s3": 3.0}), tmp_path, "ets", "monthly", 1, 0, "2030-01-01", ["s1", "s2", "s3"], policy=6)
    assert v6["sha256"] == V6_SHA
    assert C.DEFAULT_POLICY["version"] == 9 and C.POLICY_V8["version"] == 8 and C.POLICY["version"] == 6 and C.POLICY_V7["version"] == 7
    v8 = C.fit(cal, tmp_path, "ets", "monthly", 1, 0, "2030-01-01", sorted(cal.unique_id.unique()))
    assert v8["policy"]["version"] == 8                                   # fit()'s own default stays 8; evaluate passes 9


def _panel(n_months=60, series=("a", "b", "c"), sd=(1.0, 5.0, 20.0), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s, v in zip(series, sd):
        for i in range(n_months):
            ds = pd.Timestamp("2015-01-01") + pd.DateOffset(months=i)
            rows.append({"unique_id": s, "ds": ds, "y": 100 + 10 * math.sin(i / 12 * 2 * math.pi) + rng.normal(0, v),
                         "available_at": pd.Timestamp(ds + pd.DateOffset(months=2), tz="UTC")})
    return pd.DataFrame(rows)


def test_local_scale_uses_only_known_rows_and_is_undefined_for_short_history():
    p = _panel()
    o = pd.Timestamp("2018-12-01")
    s = C.local_scale(p, o, MONTHLY, 1)
    assert set(s.index) == {"a", "b", "c"} and s["a"] < s["b"] < s["c"]
    # a value published after the cutoff cannot move sigma
    q = p.copy(); late = (q.unique_id == "a") & (q.ds == o)
    q.loc[late, "available_at"] = pd.Timestamp("2030-01-01", tz="UTC"); q.loc[late, "y"] = 1e6
    assert C.local_scale(q, o, MONTHLY, 1)["a"] == pytest.approx(C.local_scale(p[~late], o, MONTHLY, 1)["a"])
    assert C.local_scale(q, o, MONTHLY, 1)["a"] < 100
    short = p[p.ds < pd.Timestamp("2015-12-01")]
    assert C.local_scale(short, pd.Timestamp("2015-11-01"), MONTHLY, 1).empty


def _cal_v8(n_origins=36, seed=2):
    p = _panel(n_months=120, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_origins):
        o = pd.Timestamp("2018-01-01") + pd.DateOffset(months=k)
        for s, g in p.groupby("unique_id"):
            for h in (1, 2):
                ds = o + pd.DateOffset(months=h)
                y = float(g.loc[g.ds == ds, "y"].iloc[0])
                rows.append({"unique_id": s, "origin": o, "horizon": h, "ds": ds, "y": y, "yhat": y + rng.normal(0, 1)})
    cal = pd.DataFrame(rows)
    return p, C.attach_sigma(cal, p, MONTHLY, 0)


def test_v8_default_is_recency_weighted_nested_and_monotone(tmp_path):
    p, cal = _cal_v8()
    fz = C.fit(cal, tmp_path, "ets", "monthly", 2, 0, "2025-01-01", ["a", "b", "c"])
    assert fz["policy"]["construction"] == "recency_series" and not C.needs_sigma(8)
    leaf = [e for e in fz["radii"] if e["kind"] == "leaf"]
    assert {e["method"] for e in leaf} == {"recency_conformal"}
    for e in leaf:
        r = e["radius_levels"]; assert r["50"] <= r["80"] <= r["90"] and r["80"] == e["radius"]
    fc = pd.DataFrame({"unique_id": ["a", "b", "c"], "horizon": 1, "yhat": 100.0, "origin": pd.Timestamp("2024-06-01"),
                       "ds": pd.Timestamp("2024-07-01")})
    out = C.apply_leaf(fc, fz)
    assert ((out.lo_90 <= out.lo) & (out.lo <= out.lo_50) & (out.hi_50 <= out.hi) & (out.hi <= out.hi_90)).all()
    # the newest calibration origins weigh more: a recent burst of large errors widens the range more than an old one
    late, early = cal.copy(), cal.copy()
    late.loc[late.origin >= late.origin.max() - pd.DateOffset(months=5), "yhat"] += 15
    early.loc[early.origin <= early.origin.min() + pd.DateOffset(months=5), "yhat"] += 15
    rl = {e["node"]: e["radius"] for e in C.fit(late, tmp_path, "ets", "monthly", 2, 0, "2025-01-01", ["a", "b", "c"])["radii"] if e["horizon"] == 1 and e["kind"] == "leaf"}
    re_ = {e["node"]: e["radius"] for e in C.fit(early, tmp_path, "ets", "monthly", 2, 0, "2025-01-01", ["a", "b", "c"])["radii"] if e["horizon"] == 1 and e["kind"] == "leaf"}
    assert all(rl[s] > re_[s] for s in "abc")


def test_v8_scaled_construction_nested_levels_are_monotone_and_name_the_method(tmp_path, monkeypatch):
    monkeypatch.setitem(C.POLICY_V8, "construction", "scaled_pooled")
    p, cal = _cal_v8()
    fz = C.fit(cal, tmp_path, "ets", "monthly", 2, 0, "2025-01-01", ["a", "b", "c"])
    leaf = [e for e in fz["radii"] if e["kind"] == "leaf"]
    assert {e["method"] for e in leaf} == {"scaled_conformal"}
    for e in leaf:
        q = e["q_levels"]; assert q["50"] <= q["80"] <= q["90"]
    assert fz["design_effect"]["deff"] >= 1.0
    fc = pd.DataFrame({"unique_id": ["a", "b", "c", "a"], "horizon": [1, 1, 1, 2], "yhat": 100.0,
                       "origin": pd.Timestamp("2024-06-01"), "ds": pd.Timestamp("2024-07-01")})
    fc = C.attach_sigma(fc, p, MONTHLY, 0)
    fc.loc[3, "sigma"] = np.nan                                   # sigma undefined: the v7 radius, labelled
    out = C.apply_leaf(fc, fz)
    assert ((out.lo_90 <= out.lo) & (out.lo <= out.lo_50) & (out.lo_50 < out.yhat) & (out.yhat < out.hi_50)
            & (out.hi_50 <= out.hi) & (out.hi <= out.hi_90)).all()
    assert list(out.range_method) == ["scaled_conformal"] * 3 + ["split_conformal_scale_fallback"]
    assert (out.hi - out.lo).iloc[2] > (out.hi - out.lo).iloc[0]        # a more volatile series gets a wider range


def test_exact_binomial_and_holm():
    from scipy.stats import binomtest
    for k, n in ((40, 48), (46, 48), (30, 48), (12, 24), (0, 5)):
        assert C.binom_two_sided(k, n, 0.8) == pytest.approx(binomtest(k, n, 0.8).pvalue, rel=1e-6)
    assert C.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # a perfectly calibrated 80 % range on 48 points: per-horizon acceptance at alpha/12 (Holm's strictest step)
    from scipy.stats import binom
    acc = sum(binom.pmf(k, 48, .8) for k in range(49) if C.binom_two_sided(k, 48, .8) > 0.05 / 12)
    assert acc > 0.995
    assert C.design_effect([np.ones(10), np.zeros(10)])["icc"] == 1.0
    assert C.design_effect([np.r_[np.ones(5), np.zeros(5)]] * 4)["icc"] == 0.0


def _holdout(fz, p, cover, n_origins=2, seed=5):
    """holdout rows whose truth falls inside the issued 80 % range with probability `cover`."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_origins):
        o = pd.Timestamp("2026-01-01") + pd.DateOffset(months=12 * k)
        for s in ("a", "b", "c"):
            for h in (1, 2):
                for rep in range(10):
                    rows.append({"unique_id": s, "origin": o, "horizon": h, "ds": o + pd.DateOffset(months=h, days=rep), "yhat": 100.0})
    ho = C.attach_sigma(pd.DataFrame(rows), p, MONTHLY, 0)
    b = C.apply_leaf(ho, fz)
    inside = rng.random(len(b)) < cover
    b["y"] = np.where(inside, b.yhat + (b.hi - b.yhat) * 0.5, b.hi + 1.0)
    return b[["unique_id", "origin", "horizon", "ds", "yhat", "y", "sigma"]]


def test_v8_qualifies_a_calibrated_range_and_flags_an_over_covering_one_and_issues_pooled_leaf(tmp_path, monkeypatch):
    monkeypatch.setitem(C.POLICY_V8, "construction", "scaled_pooled")
    p, cal = _cal_v8()
    fz = C.fit(cal, tmp_path, "ets", "monthly", 2, 0, "2025-01-01", ["a", "b", "c"])
    fz["design_effect"] = {**fz["design_effect"], "deff": 1.0}       # isolate the test from the fixture's correlation
    good = C.audit(fz, _holdout(fz, p, 0.8))
    assert good["status"] == "passed held-out coverage", good["by_horizon"]
    assert all("p_holm" in x and "n_eff" in x for x in good["by_horizon"]) and good["series_flags"] == []
    assert {x["level"] for x in good["by_level"]} == {50, 80, 90}
    wide = C.audit(fz, _holdout(fz, p, 1.0))
    assert wide["status"] == "not validated on every horizon"
    assert {x.get("direction") for x in wide["by_horizon"]} == {"over-covers"}
    fc = pd.DataFrame({"unique_id": ["a", "b", "c"] * 2, "horizon": [1, 1, 1, 2, 2, 2], "yhat": 100.0,
                       "origin": pd.Timestamp("2024-06-01"), "ds": [pd.Timestamp("2024-07-01")] * 3 + [pd.Timestamp("2024-08-01")] * 3})
    fc = C.apply_leaf(C.attach_sigma(fc, p, MONTHLY, 0), fz)
    ranges = C.issue_ranges(fc, fz, good, tmp_path)
    assert set(ranges[ranges.node.isin(["a", "b", "c"])].validation_scope) == {"pooled leaf"}
    assert set(ranges[ranges.node == "Total"].validation_scope) == {"not validated"}     # aggregates need their own evidence
    assert {"lo_50", "hi_50", "lo_90", "hi_90", "method"} <= set(ranges.columns)
    flagged = {**good, "series_flags": ["b"]}
    r2 = C.issue_ranges(fc, fz, flagged, tmp_path).set_index("node")
    assert set(r2.loc["b", "validation_scope"]) == {"not validated"} and set(r2.loc["a", "validation_scope"]) == {"pooled leaf"}


def test_thesis_v8_candidates_are_nested_and_never_use_a_future_residual():
    from forecast_worker.experiments.conformal_v8 import METHODS, calibrate_v8
    rng = np.random.default_rng(4)
    rows = []
    for k in range(30):
        o = pd.Timestamp("2018-01-01") + pd.DateOffset(months=k)
        for s in ("a", "b", "c"):
            ds = o + pd.DateOffset(months=1)
            rows.append({"model": "ets", "series": s, "origin": o, "horizon": 1, "ds": ds, "y": 100 + rng.normal(0, 3),
                         "yhat": 100.0, "target_available_at": pd.Timestamp(ds + pd.DateOffset(months=1), tz="UTC"), "sigma": 3.0})
    f = pd.DataFrame(rows)
    cut = lambda o: pd.Timestamp(pd.Timestamp(o) + pd.DateOffset(months=2), tz="UTC")
    res, info = calibrate_v8(f, cut)
    assert set(res.method) == set(METHODS)
    ok = res.dropna()
    assert ((ok.lo_90 <= ok.lo_80) & (ok.lo_80 <= ok.lo_50) & (ok.hi_50 <= ok.hi_80) & (ok.hi_80 <= ok.hi_90)).all()
    # poisoning the LAST origin's actuals cannot change any range issued at or before it
    g = f.copy(); g.loc[g.origin == g.origin.max(), "y"] = 1e6
    res2, _ = calibrate_v8(g, cut)
    pd.testing.assert_frame_equal(res.sort_values(list(res.columns[:5])).reset_index(drop=True),
                                  res2.sort_values(list(res2.columns[:5])).reset_index(drop=True))
