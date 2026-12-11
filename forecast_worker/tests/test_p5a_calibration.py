"""P5a item D: interval policy v7 (native, else per-series split conformal, pooled only as a labelled fallback for
short series), the method named per series; aggregates use their own joint errors, never summed child endpoints;
frozen v6 contracts still replay."""
from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from forecast_worker import calibration as C       # noqa: E402


def _cal(series_scale: dict, n_origins=20, native=(), short=(), seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for sid, sd in series_scale.items():
        k = 4 if sid in short else n_origins
        for o in range(k):
            yhat = 100.0
            y = yhat + rng.normal(0, sd)
            r = {"unique_id": sid, "origin": pd.Timestamp("2020-01-01") + pd.DateOffset(months=o), "horizon": 1,
                 "ds": pd.Timestamp("2020-02-01") + pd.DateOffset(months=o), "y": y, "yhat": yhat, "lo": np.nan, "hi": np.nan}
            if sid in native:
                r["lo"], r["hi"] = yhat - 3 * sd, yhat + 3 * sd
            rows.append(r)
    return pd.DataFrame(rows)


def test_v7_names_a_method_per_series_and_splits_by_volatility(tmp_path):
    cal = _cal({"calm": 1.0, "wild": 20.0, "mid": 5.0, "nat": 5.0, "tiny": 5.0}, native={"nat"}, short={"tiny"})
    fz = C.fit(cal, tmp_path, "ets", "monthly", 1, 0, "2030-01-01", sorted(cal.unique_id.unique()), policy=7)
    m = {e["node"]: e for e in fz["radii"] if e["kind"] == "leaf"}
    assert fz["policy"]["version"] == 7
    assert (m["calm"]["method"], m["wild"]["method"], m["nat"]["method"]) == ("split_conformal", "split_conformal", "native")
    assert m["tiny"]["method"] == "pooled_log_fallback" and "own scores" in m["tiny"]["fallback"]
    assert m["wild"]["radius"] > 5 * m["calm"]["radius"]          # each series its own width (pooled used one)
    ho = pd.DataFrame({"unique_id": ["calm", "nat", "tiny"], "horizon": 1, "yhat": 50.0, "lo": [np.nan, 40.0, np.nan],
                       "hi": [np.nan, 61.0, np.nan], "ds": pd.Timestamp("2031-01-01"), "y": 50.0,
                       "origin": pd.Timestamp("2030-12-01")})
    out = C.apply_leaf(ho, fz).set_index("unique_id")
    assert (out.loc["nat", "lo"], out.loc["nat", "hi"]) == (40.0, 61.0)                 # native passed through
    assert out.loc["calm", "hi"] - 50.0 == pytest.approx(m["calm"]["radius"])
    assert list(out.range_method) == ["split_conformal", "native", "pooled_log_fallback"]
    rep = C.audit(fz, ho)
    assert rep["series_methods"]["nat"] == {"1": "native"} and rep["fallback_series"] == ["tiny"]
    assert {x["method"] for x in rep["by_method"]} == {"split_conformal", "native", "pooled_log_fallback"}


def test_an_aggregate_range_is_its_own_joint_quantile_never_the_sum_of_child_endpoints(tmp_path):
    rng = np.random.default_rng(3)
    rows = []
    for o in range(30):                     # two children with opposite errors: the joint error is small
        e = rng.normal(0, 10)
        for sid, sign in (("a", 1), ("b", -1)):
            rows.append({"unique_id": sid, "origin": pd.Timestamp("2020-01-01") + pd.DateOffset(months=o), "horizon": 1,
                         "ds": pd.Timestamp("2020-02-01") + pd.DateOffset(months=o), "y": 100 + sign * e + rng.normal(0, .5),
                         "yhat": 100.0, "lo": np.nan, "hi": np.nan})
    fz = C.fit(pd.DataFrame(rows), tmp_path, "ets", "monthly", 1, 0, "2030-01-01", ["a", "b"], policy=7)
    fc = pd.DataFrame({"unique_id": ["a", "b"], "ds": pd.Timestamp("2031-01-01"), "horizon": 1, "yhat": [100.0, 100.0],
                       "lo": np.nan, "hi": np.nan})
    fc = C.apply_leaf(fc, fz)
    rep = {"nodes": [], "by_horizon": []}
    ranges = C.issue_ranges(fc, fz, rep, tmp_path).set_index("node")
    agg = [n for n in ranges.index if n not in ("a", "b")]
    assert agg, ranges
    summed = (fc.hi - fc.lo).sum()
    width = ranges.loc[agg[0], "hi"] - ranges.loc[agg[0], "lo"]
    assert width < summed / 3                                     # far narrower than the endpoint sum
    assert ranges.loc[agg[0], "method"].startswith("aggregate_joint") and ranges.loc["a", "method"] == "split_conformal"


def test_a_frozen_v6_contract_still_replays_and_policy_v6_can_be_chosen(tmp_path):
    cal = _cal({"s1": 1.0, "s2": 2.0, "s3": 3.0})
    v6 = C.fit(cal, tmp_path, "ets", "monthly", 1, 0, "2030-01-01", ["s1", "s2", "s3"], policy=6)
    assert v6["policy"]["version"] == 6 and {e["form"] for e in v6["radii"]} == {"log"}
    ho = pd.DataFrame({"unique_id": ["s1"], "horizon": 1, "yhat": 100.0, "ds": pd.Timestamp("2031-01-01"), "y": 100.0})
    out = C.apply_leaf(ho, v6)
    assert out.lo.iloc[0] < 100 < out.hi.iloc[0] and "range_method" not in out
    assert C.POLICY["version"] == 6 and C.POLICY_V7["version"] == 7     # the v6 record the thesis reuses is unchanged (P5c: the default is v8)
