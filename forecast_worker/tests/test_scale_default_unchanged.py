"""The scale path must leave the default product path byte-identical.

Fast checks (always): importing and running the scale package changes none of the default path's frozen constants.
Slow check (opt-in, FORECAST_SLOW_GERMAN=1, about 5 minutes): the product evaluate on the recorded German example
(docs/forecast/sandbox/de-manufacturing-v9-2026-11-13, same params as the recorded v9 run), through the worker entry point
with no engine flag, reproduces the recorded sha256 of the three outputs that carry no timing. evaluation_report.json and
lgbm_settings.json embed the LightGBM tuning seconds, so they differ between any two runs; their before/after equality
with timing fields removed is recorded in docs/forecast/scale-bench/default_path_unchanged.json.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DE = ROOT / "docs/forecast/sandbox/de-manufacturing-v9-2026-11-13"
PINNED = {"evaluation_forecasts.csv": "98f6205c45be04e09360877fe46e957e3f7ffb7200ee7421864b2cd4de9ca7db",
          "selection_frozen.json": "c5ba0bcccaff968b11a09abc28d593e3f843fba1983de9a293ea340c24fb31bb",
          "uncertainty_report.json": "cc48038e6c42da3d79b4b7372df6c9cacf4bd8f99b6b50ecf41c161f4907c5b3"}


def test_pins_match_the_recorded_manifest():
    files = {f["name"]: f["sha256"] for f in json.loads((DE / "manifest.json").read_text())["files"]}
    assert all(files[k] == v for k, v in PINNED.items())


def test_scale_package_does_not_touch_default_constants(tmp_path):
    from forecast_worker import calibration, evaluate
    before = copy.deepcopy((evaluate.RULE, evaluate.LGBM_PARAMS, evaluate.INTERVAL_METHOD, calibration.DEFAULT_POLICY, calibration.POLICY_V9))
    import forecast_worker.scale as scale                                   # noqa: F401
    from forecast_worker.tests.test_scale_path import _eval, _write
    _eval(_write(tmp_path / "in", n=2), tmp_path / "out")
    assert (evaluate.RULE, evaluate.LGBM_PARAMS, evaluate.INTERVAL_METHOD, calibration.DEFAULT_POLICY, calibration.POLICY_V9) == before
    assert evaluate.RULE["version"] == 2 and calibration.DEFAULT_POLICY["version"] == 9


@pytest.mark.skipif(os.environ.get("FORECAST_SLOW_GERMAN") != "1", reason="slow (about 5 min): set FORECAST_SLOW_GERMAN=1")
def test_default_evaluate_on_the_german_example_is_byte_identical(tmp_path):
    from forecast_worker.run import run_evaluate
    upload = next(f for f in json.loads((DE / "manifest.json").read_text())["files"] if f["name"] == "sales_monthly.csv")
    job = {"kind": "evaluate", "inputs": {"sales_monthly.csv": str(DE / "files" / upload["sha256"])},
           "params": {"frequency": "monthly", "answers": {"quantity_columns": {"quantity": "net_units"}, "missing_weeks": "missing"}}}
    run_evaluate(job, tmp_path)
    got = {k: hashlib.sha256((tmp_path / k).read_bytes()).hexdigest() for k in PINNED}
    assert got == PINNED
