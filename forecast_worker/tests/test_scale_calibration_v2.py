"""Scale calibration v2 (docs/forecast/SCALE_PATH.md §9): pooled scaled signed split-conformal ranges; v1 unchanged."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from forecast_worker import calibration as C
from forecast_worker import scale
from forecast_worker.scale import fastcal as FC

from .test_scale_path import NOW
from .test_scale_step3a import _hashes, _mix_frame, _write
from .test_scale_step3b import PARAMS3, _with_zero_series

# sha256 of every rule-3 result file on this module's panel, computed by running commit 7604787 (before v2 existed):
# v1 must reproduce them byte for byte, by name and by default.
RULE3_BEFORE_V2 = {
    "demand_classes.csv": "588e676930c951548472d3903f409129912a33d3b5238de7a774a71c356b9af5",
    "evaluation_forecasts.csv": "764aaa5a414469ecdd354f87b1295f130e06d5c9f10082c78a7155f6d05a5022",
    "evaluation_report.json": "42d61006a18b5e28caaf89905b830eaf9e1d4b44236f6495142246d888c99a9f",
    "issued_forecast.csv": "13280f3de3829fad5b77b72185c7c75fdb875db4a2c5819b5ba357412457f436",
    "prequential_ranges.csv": "7c5f6a24d090b638ca375cf6bfdcdd3d49645354659353fa2b13b11f3cdd1c39",
    "scale_issue_calibration.json": "5416fdffabc1e0ce43d0094250d5854e3fe4f238e1e290d589481600a085ddc5",
    "selection_frozen.json": "28c03a38a261fbfa81ebdadf1443d5cfa21c0a358a6f99328a01db2b9da37498",
    "uncertainty_report.json": "a98a242bc7e77b69f782901af46c2d612f20a07724e3e7a75e3a8c5c9bbf059f"}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("cal2")
    data = _write(base / "in", _with_zero_series(_mix_frame()))
    out = {}
    for k, extra in (("v1", {"scale_calibration": "v1"}), ("v2", {"scale_calibration": "v2"})):
        o = base / k; o.mkdir()
        scale.evaluate(data, o, {**PARAMS3, **extra}, now=NOW)
        out[k] = o
    return data, out


# ---------------------------------------------------------------- arithmetic
def test_rank_is_the_exact_conformal_ceiling():
    assert [FC._rank(19, L) for L in (50, 80, 90)] == [15, 18, 19]          # ceil(20 * .75), ceil(20 * .9), ceil(20 * .95)
    assert FC._rank(99, 80) == 90 and FC._rank(100, 90) == 96               # ceil(100 * .9) = 90, ceil(101 * .95) = 96
    z = np.arange(1.0, 20.0)                                                # 1..19
    q = FC._pooled(z)
    assert q[90] == (-1.0, 19.0) and q[80] == (-2.0, 18.0) and q[50] == (-5.0, 15.0)   # d_lo = k-th smallest of -z
    assert FC._pooled(np.arange(18.0)) is None                              # N < 19: no 95 % rank
    assert FC._pooled(np.r_[np.arange(19.0), np.nan]) is not None           # non-finite scores are not counted


def _rows(n_series=30, n_origins=16, seed=3):
    rng = np.random.default_rng(seed)
    o0 = pd.Timestamp("2026-01-05")
    rec = []
    for i in range(n_series):
        for j in range(n_origins):
            for h in (1, 2):
                ds = o0 + pd.Timedelta(weeks=j + h)
                y = float(rng.poisson(5 + i))
                rec.append({"unique_id": f"S{i:02d}", "origin": o0 + pd.Timedelta(weeks=j), "horizon": h, "ds": ds, "y": y,
                            "yhat": y + rng.normal(0, 2), "available_at": (ds + pd.Timedelta(days=8)).tz_localize("UTC")})
    return pd.DataFrame(rec)


def test_v2_ranges_exactly_the_rows_v1_ranges_and_falls_back_to_v1_where_sigma_is_unusable():
    rows = _rows()
    cutoff = lambda o: pd.Timestamp(pd.Timestamp(o) + pd.Timedelta(weeks=2), tz="UTC")
    sigma = pd.Series({f"S{i:02d}": 1.0 + i / 10 for i in range(30)}); sigma["S00"] = np.nan; sigma["S01"] = 0.0
    group = pd.Series({f"S{i:02d}": "smooth" if i < 20 else "erratic" for i in range(30)})
    a = FC.prequential_v9(rows, cutoff, C.POLICY_V9, "weekly")
    b = FC.prequential_v2(rows, cutoff, sigma, group, C.POLICY_V9, "weekly")
    keys = ["unique_id", "origin", "horizon"]
    assert len(a) > 100 and a[keys].equals(b[keys]) and np.array_equal(a.yhat, b.yhat)
    fb = b.unique_id.isin(["S00", "S01"])                                    # sigma NaN / 0: the v1 radius
    assert np.array_equal(a.loc[fb, "lo_80"], b.loc[fb, "lo_80"]) and np.array_equal(a.loc[fb, "hi_90"], b.loc[fb, "hi_90"])
    assert not np.allclose(a.loc[~fb, "hi_80"], b.loc[~fb, "hi_80"])
    for L1, L2 in ((50, 80), (80, 90)):                                       # nested
        assert (b[f"lo_{L2}"] <= b[f"lo_{L1}"] + 1e-12).all() and (b[f"hi_{L2}"] >= b[f"hi_{L1}"] - 1e-12).all()


def test_v2_bound_is_the_hand_computed_pooled_rank():
    rows = _rows(n_series=25)
    cutoff = lambda o: pd.Timestamp(pd.Timestamp(o) + pd.Timedelta(weeks=2), tz="UTC")
    sigma = pd.Series({f"S{i:02d}": 2.0 for i in range(25)}); group = pd.Series({f"S{i:02d}": "g" for i in range(25)})
    b = FC.prequential_v2(rows, cutoff, sigma, group, C.POLICY_V9, "weekly")
    o = b.origin.max(); r = b[(b.origin == o) & (b.horizon == 1)].iloc[0]
    past = rows[(rows.horizon == 1) & (rows.origin < o) & (rows.available_at <= cutoff(o))]
    keep = sorted(past.origin.unique())[-36:]
    z = ((past.y - past.yhat) / 2.0)[past.origin.isin(keep)].to_numpy()
    k = math.ceil((len(z) + 1) * 0.9)
    assert math.isclose(r.hi_80, r.yhat + 2.0 * np.sort(z)[k - 1], rel_tol=0, abs_tol=1e-12)
    assert math.isclose(r.lo_80, r.yhat - 2.0 * np.sort(-z)[k - 1], rel_tol=0, abs_tol=1e-12)


# ---------------------------------------------------------------- pipeline
def test_v1_is_byte_identical_by_name_and_by_default(runs, tmp_path):
    data, out = runs
    assert _hashes(out["v1"]) == RULE3_BEFORE_V2
    o = tmp_path / "plain"; o.mkdir()                                                # no scale_calibration key: the default
    scale.evaluate(data, o, PARAMS3, now=NOW)
    d = FC.calibration_of(PARAMS3)
    if d in out:
        assert _hashes(o) == _hashes(out[d])
    else:                                                                             # SCALE_PATH §10.4: default v3
        n = tmp_path / "named"; n.mkdir()
        scale.evaluate(data, n, {**PARAMS3, "scale_calibration": d}, now=NOW)
        assert _hashes(o) == _hashes(n) and _hashes(o) != _hashes(out["v1"])


def test_v2_same_points_two_sided_bounds_and_50_percent_columns(runs):
    data, out = runs
    a = pd.read_csv(out["v1"] / "evaluation_forecasts.csv"); b = pd.read_csv(out["v2"] / "evaluation_forecasts.csv")
    assert "lo_50" not in a and {"lo_50", "hi_50"} <= set(b)
    assert np.array_equal(a.yhat.to_numpy(), b.yhat.to_numpy())                       # same point forecasts
    t = b[(b.split == "tail") & b.lo_80.notna()]
    assert len(t) and (t.lo_90 <= t.lo_80 + 1e-9).all() and (t.lo_80 <= t.lo_50 + 1e-9).all() and (t.hi_50 <= t.hi_80 + 1e-9).all()
    assert (t.lo_80 >= 0).all()                                                        # every series here is non-negative
    con = json.loads((out["v2"] / "scale_issue_calibration.json").read_text())
    assert con["calibration"]["id"] == FC.V2["id"] and con["issue_calibration"]["calibration"] == FC.V2["id"]
    assert any(x.get("method") == "pooled_scaled_conformal" for x in con["issue_calibration"]["radii"])
    iss = pd.read_csv(out["v2"] / "issued_forecast.csv")
    ok = iss.lo.notna()
    assert ok.any() and (iss.lo[ok] <= iss.forecast[ok] + 1e-9).all() and (iss.hi[ok] >= iss.forecast[ok] - 1e-9).all() and (iss.lo[ok] >= 0).all()
    assert json.loads((out["v1"] / "scale_issue_calibration.json").read_text()).get("calibration") is None


def test_v2_bytes_do_not_depend_on_workers_and_standalone_issue_reproduces(runs, tmp_path):
    data, out = runs
    o = tmp_path / "w3"; o.mkdir()
    scale.evaluate(data, o, {**PARAMS3, "scale_calibration": "v2", "workers": 3}, now=NOW)
    assert _hashes(o) == _hashes(out["v2"])
    d2 = tmp_path / "issue_in"; d2.mkdir()
    (d2 / "sales_weekly.csv").write_bytes((data / "sales_weekly.csv").read_bytes())
    (d2 / "scale_issue_calibration.json").write_bytes((out["v2"] / "scale_issue_calibration.json").read_bytes())
    o3 = tmp_path / "issue_out"; o3.mkdir()
    scale.issue(d2, o3, {**PARAMS3, "scale_calibration": "v2", "issued_at": NOW.isoformat()})
    assert (o3 / "issued_forecast.csv").read_bytes() == (out["v2"] / "issued_forecast.csv").read_bytes()


def test_calibration_parameter_is_validated(runs, tmp_path):
    data, _ = runs
    o = tmp_path / "x"; o.mkdir()
    with pytest.raises(SystemExit):
        scale.evaluate(data, o, {**PARAMS3, "scale_calibration": "v9"}, now=NOW)
    with pytest.raises(SystemExit):                                                   # rule 1 has no demand classes
        scale.evaluate(data, o, {**PARAMS3, "scale_rule": "scale-rule-1", "scale_calibration": "v2"}, now=NOW)
