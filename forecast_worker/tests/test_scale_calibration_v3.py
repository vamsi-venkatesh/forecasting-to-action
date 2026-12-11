"""Scale calibration v3 (docs/forecast/SCALE_PATH.md §10): v2, except that intermittent and lumpy series get a lower bound
of 0 at every level and v2's upper bound. v1 and v2 unchanged (pinned); every calibration gives the same bytes for any
block size of the blocked flow (§8.6), any worker count, and as the former in-memory flow."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from forecast_worker import calibration as C
from forecast_worker import scale
from forecast_worker.scale import fastcal as FC

from .test_scale_calibration_v2 import RULE3_BEFORE_V2, _rows
from .test_scale_path import NOW
from .test_scale_step3a import _hashes, _mix_frame, _write
from .test_scale_step3b import PARAMS3, _with_zero_series

# sha256 of every rule-3 v2 result file on test_scale_calibration_v2's panel, computed by running HEAD f34f305 (before v3
# and before v2 ran in the blocked flow, i.e. v2 through the former in-memory flow): v2 must reproduce them byte for byte.
RULE3_V2_AT_F34F305 = {
    "demand_classes.csv": "588e676930c951548472d3903f409129912a33d3b5238de7a774a71c356b9af5",
    "evaluation_forecasts.csv": "04f2d3a1d6fc4ddf87a4331f8626f73626daafaee920e522a774e90dc1833d18",
    "evaluation_report.json": "431bfc8c534e9f19ebf43df18776b036a5355f5adcfc19fb1d52d038fc6c1801",
    "issued_forecast.csv": "e711a473dea5107bd2e41b201c7e29f463273978a027bd80fbbab515ba7da88a",
    "prequential_ranges.csv": "f1c4a14ee43375e193e121dac73061c9328440390f6a5c374872124906af01fa",
    "scale_issue_calibration.json": "5f1e66a2cdd2da8b12f6c94baaa0a64088d8159b2ac59321b57010bbb067ebff",
    "selection_frozen.json": "219c7f6fd3a7e8f6abf3bc2fa36662ca88a26498b3a5098f61d6e3eec74d133c",
    "uncertainty_report.json": "9dfe1e17ef9c8d5f813528b38eb3242c4f056090cd340934df738ce8cd311cc1"}

SLOW = set(FC.ZERO_LOWER_V3)
SMALL = {"scale_chunk_size": 3, "scale_block_series": 7}            # several blocks of 3 chunks of 3 series


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    base = tmp_path_factory.mktemp("cal3")
    data = _write(base / "in", _with_zero_series(_mix_frame()))
    out = {}
    for k in ("v1", "v2", "v3"):
        o = base / k; o.mkdir()
        scale.evaluate(data, o, {**PARAMS3, "scale_calibration": k}, now=NOW)
        out[k] = o
    return data, out


def _run(data, o, **extra):
    o.mkdir()
    scale.evaluate(data, o, {**PARAMS3, **extra}, now=NOW)
    return _hashes(o)


# ---------------------------------------------------------------- arithmetic
def test_v3_prequential_is_v2_with_lower_zero_for_the_slow_groups_only():
    rows = _rows()
    cutoff = lambda o: pd.Timestamp(pd.Timestamp(o) + pd.Timedelta(weeks=2), tz="UTC")
    sigma = pd.Series({f"S{i:02d}": 1.0 + i / 10 for i in range(30)}); sigma["S00"] = np.nan        # S00: v1 fallback
    group = pd.Series({f"S{i:02d}": ("intermittent" if i < 10 else "lumpy" if i < 15 else "smooth" if i < 25 else "erratic")
                       for i in range(30)})
    a = FC.prequential_v2(rows, cutoff, sigma, group, C.POLICY_V9, "weekly")
    b = FC.prequential_v2(rows, cutoff, sigma, group, C.POLICY_V9, "weekly", zero_lower=FC.ZERO_LOWER_V3)
    keys = ["unique_id", "origin", "horizon", "ds", "y", "yhat"]
    assert len(a) > 100 and a[keys].equals(b[keys])
    slow = b.unique_id.map(group).isin(SLOW).to_numpy()
    assert slow.any() and (~slow).any() and b.unique_id[slow].eq("S00").any()                     # a fallback row is slow
    for L in C.LEVELS_V8:
        assert (b.loc[slow, f"lo_{L}"] == 0.0).all()                                              # exactly 0, every level
        assert np.array_equal(a[f"hi_{L}"].to_numpy(), b[f"hi_{L}"].to_numpy())                   # upper = v2's, every row
        assert np.array_equal(a.loc[~slow, f"lo_{L}"].to_numpy(), b.loc[~slow, f"lo_{L}"].to_numpy())   # others = v2 bit for bit
        assert (a.loc[slow, f"lo_{L}"] != 0.0).any()                                              # v2 differs there


def test_v3_issue_entries_flag_the_slow_groups_and_keep_v2_values():
    rows = _rows()
    sigma = pd.Series({f"S{i:02d}": 1.0 + i / 10 for i in range(30)}); sigma["S00"] = np.nan
    group = pd.Series({f"S{i:02d}": "lumpy" if i < 12 else "smooth" for i in range(30)})
    frozen = {"policy": C.POLICY_V9, "frequency": "weekly", "radii": [], "series": set(group.index), "sha256": "x"}
    cut = rows.available_at.max()
    a = FC.issue_calibration_v2(rows, frozen, cut, sigma, group)
    b = FC.issue_calibration_v2(rows, frozen, cut, sigma, group, FC.ZERO_LOWER_V3, FC.V3["id"])
    assert a["calibration"] == FC.V2["id"] and b["calibration"] == FC.V3["id"]
    assert len(a["radii"]) == len(b["radii"]) > 0
    for x, y in zip(a["radii"], b["radii"]):
        assert {k: v for k, v in y.items() if k != "lower_zero"} == x
        assert y.get("lower_zero", False) == (group[y["node"]] in SLOW)
    assert any(y.get("lower_zero") and y["method"] == "recency_conformal" for y in b["radii"])          # fallback slow entry


# ---------------------------------------------------------------- pipeline
def test_v1_and_v2_are_byte_identical_to_before(runs):
    _, out = runs
    assert _hashes(out["v1"]) == RULE3_BEFORE_V2
    assert _hashes(out["v2"]) == RULE3_V2_AT_F34F305


def test_v3_files_lower_zero_for_slow_classes_upper_and_others_equal_v2(runs):
    _, out = runs
    a = pd.read_csv(out["v2"] / "evaluation_forecasts.csv", dtype=str); b = pd.read_csv(out["v3"] / "evaluation_forecasts.csv", dtype=str)
    assert list(a.columns) == list(b.columns) and len(a) == len(b) and a.drop(columns=[f"lo_{L}" for L in C.LEVELS_V8]).equals(
        b.drop(columns=[f"lo_{L}" for L in C.LEVELS_V8]))                                         # every upper bound and yhat
    slow = b.demand_class.isin(SLOW).to_numpy()
    ranged = b.lo_80.notna().to_numpy()
    assert (slow & ranged).any() and (~slow & ranged).any()
    for L in C.LEVELS_V8:
        assert (b.loc[slow & ranged, f"lo_{L}"].astype(float) == 0.0).all()
        assert a.loc[~slow, f"lo_{L}"].equals(b.loc[~slow, f"lo_{L}"])                            # same text, bit for bit
    ia = pd.read_csv(out["v2"] / "issued_forecast.csv", dtype=str); ib = pd.read_csv(out["v3"] / "issued_forecast.csv", dtype=str)
    lows = ["lo_50", "lo", "lo_90"]
    rec = ["calibration_sha256", "record_coverage_pct", "record_n", "validation_scope"]   # the prequential record differs (lower 0)
    assert ia.drop(columns=lows + rec).equals(ib.drop(columns=lows + rec))                    # forecasts and every upper bound
    s, ok = ib.demand_class.isin(SLOW).to_numpy(), ib.lo.notna().to_numpy()
    assert (s & ok).any() and all((ib.loc[s & ok, c].astype(float) == 0.0).all() for c in lows)
    assert all(ia.loc[~s, c].equals(ib.loc[~s, c]) for c in lows)
    con = json.loads((out["v3"] / "scale_issue_calibration.json").read_text())
    assert con["calibration"]["id"] == FC.V3["id"] and con["issue_calibration"]["calibration"] == FC.V3["id"]
    assert json.loads((out["v3"] / "selection_frozen.json").read_text())["calibration"] == FC.V3["id"]
    pr = pd.read_csv(out["v3"] / "prequential_ranges.csv")
    seg = pd.read_csv(out["v3"] / "demand_classes.csv").set_index("unique_id").demand_class
    assert (pr.loc[pr.unique_id.map(seg).isin(SLOW), "lo_80"] == 0.0).all()


def test_v3_deterministic_and_worker_count_identical(runs, tmp_path):
    data, out = runs
    h = _hashes(out["v3"])
    assert _run(data, tmp_path / "again", scale_calibration="v3") == h
    assert _run(data, tmp_path / "w2", scale_calibration="v3", workers=2) == h


@pytest.mark.parametrize("calib", ["v1", "v2", "v3"])
def test_block_size_independence(runs, tmp_path, calib):
    """Several blocks (pooled quantiles still over ALL blocks) = one block = the former in-memory flow, 1 and 2 workers."""
    data, out = runs
    h = _hashes(out[calib])
    blk = _run(data, tmp_path / "blk", scale_calibration=calib, **SMALL)
    ex = json.loads((tmp_path / "blk" / "scale_timing.json").read_text())["execution"]
    assert ex["blocks"] > 2
    assert blk == h
    assert _run(data, tmp_path / "blk2", scale_calibration=calib, workers=2, scale_lgbm_first=True, **SMALL) == h
    assert _run(data, tmp_path / "mem", scale_calibration=calib, scale_blocks=False) == h


def test_v3_validated_and_refused_by_rule_1(runs, tmp_path):
    data, _ = runs
    o = tmp_path / "x"; o.mkdir()
    with pytest.raises(SystemExit):
        scale.evaluate(data, o, {**PARAMS3, "scale_rule": "scale-rule-1", "scale_calibration": "v3"}, now=NOW)
