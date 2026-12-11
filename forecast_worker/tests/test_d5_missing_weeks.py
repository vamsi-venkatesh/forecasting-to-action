"""D5.1 (PROTOCOL_IOWA_OPS.md): weeks without a row on the scale path.

With the mapping answer "missing weeks = zero" a week without a row is an observed zero, known at the same delay as the
series' recorded weeks, and every series runs to the file's last week, so a series without a row in the last week is
still forecast. Without that answer nothing changes: the pinned sha256 below were computed with the code before D5.1
(commit ace085a) on the same files, for the "missing" answer on a file with gaps and for the "zero" answer on a file
with explicit zero rows (the case's own runs wrote those)."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_worker import scale
from forecast_worker.calendar import WEEKLY
from forecast_worker.scale import panel as P

END = pd.Timestamp("2026-09-28")
NOW = pd.Timestamp("2026-11-14", tz="UTC")
WEEKS = 130
DROP = {("S1", 60), ("S1", 61), ("S2", 100), ("S3", WEEKS - 1), ("S3", WEEKS - 2), ("S3", WEEKS - 3)}


def write(d: Path, gaps: bool, n: int = 4, seed: int = 5) -> Path:
    """n weekly series published 9 days after the week starts; gaps=True drops the rows of DROP (S3 ends 3 weeks early),
    gaps=False writes them as explicit zero rows instead."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = END - pd.Timedelta(weeks=WEEKS - 1)
    with (d / "sales_weekly.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series_id", "week_start", "qty", "available_at"])
        for i in range(n):
            sid = f"S{i}"
            y = rng.poisson(20 + 10 * i + 8 * np.sin(2 * np.pi * np.arange(WEEKS) / 52 + i)).astype(float)
            for k in range(WEEKS):
                ws = start + pd.Timedelta(weeks=k)
                v = y[k]
                if (sid, k) in DROP:
                    if gaps:
                        continue
                    v = 0.0
                w.writerow([sid, ws.date().isoformat(), v, (ws + pd.Timedelta(days=9)).strftime("%Y-%m-%dT%H:%M:%SZ")])
    return d


def params(policy: str) -> dict:
    return {"frequency": "weekly", "answers": {"quantity_columns": {"qty": "units"}, "missing_weeks": policy},
            "scale_rule": "scale-rule-1", "holdout": 8, "origins": 4}


def hashes(out: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.name != "scale_timing.json"}


def evaluate(data: Path, out: Path, policy: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    scale.evaluate(data, out, params(policy), now=NOW)
    return hashes(out)


# computed with commit ace085a (before D5.1) by this file's evaluate(); see the module docstring
PIN_MISSING_WITH_GAPS = {
    "evaluation_forecasts.csv": "f44a9fe1bae12433dd28fa286628c9a532f1176a610f69391d5415a46cb46a36",
    "evaluation_report.json": "d1aea0f674986436a4b005a47a0786bbf2cf75d543db1c0cf1886ad5484f867a",
    "issued_forecast.csv": "dd5da84266687daee69e0c8e8b838b573aadfe910af26cd1f03598705de92451",
    "prequential_ranges.csv": "accbf4526ce2aaaa1119cdc2fa5f3855f8008c77a6527d32b0992fd76f0d9600",
    "scale_issue_calibration.json": "074cb119e3c4250e15a689893e0e2f2ec4aafbb97df1a01c08b55545d0a2b657",
    "selection_frozen.json": "f0135d545aea527664d81ffaa0b3a158306807e835cd5fc2e6cf04b3a9464328",
    "uncertainty_report.json": "bf5bfa6016819fbf1502d317d19df6060b3b8a8ad59d1e09a30ada6bd3da0d41",
}
PIN_ZERO_EXPLICIT = {
    "evaluation_forecasts.csv": "d43f147ec7f14bad6c5b8b6b775576475e7981b017ca004c21a201b0560f111e",
    "evaluation_report.json": "2c7cd147ec98425b1eb82194f5c287df4471e70fcf0f46aabca056872cf4bb62",
    "issued_forecast.csv": "0687c2dc2001fc39d091abca35dac73928781cb0424eeaef57ee0edf52ce613d",
    "prequential_ranges.csv": "2fef85f83e0a149e2c391cf34e26eca9fcfcaa8f0dd7a4c90c3a1082fdb17c98",
    "scale_issue_calibration.json": "8993b027fe3eeaa1ddea23c9857f2fd1903c7ce7cf80d572212da22626983dbd",
    "selection_frozen.json": "6e1494e405c9e25f6e2bc2db24723b94e889b76e40eada01dc6e460b736a0fde",
    "uncertainty_report.json": "d688cfab109c175b9aad726bb1950c2e1fe219ddeee1b424151cb68af0367a6a",
}


def test_missing_answer_output_is_identical_to_before(tmp_path):
    got = evaluate(write(tmp_path / "in", gaps=True), tmp_path / "out", "missing")
    assert got == PIN_MISSING_WITH_GAPS


def test_zero_answer_with_explicit_zero_rows_is_identical_to_before(tmp_path):
    got = evaluate(write(tmp_path / "in", gaps=False), tmp_path / "out", "zero")
    assert got == PIN_ZERO_EXPLICIT


def test_missing_answer_panel_keeps_gaps_unpublished_and_series_end(tmp_path):
    p = P.load(write(tmp_path / "in", gaps=True), params("missing")["answers"], WEEKLY, NOW)
    f = p.frame()
    s3 = f[f.unique_id == "S3"]
    assert s3.ds.max() == END - pd.Timedelta(weeks=3)             # the series still ends at its last row
    s1 = f[f.unique_id == "S1"].reset_index(drop=True)
    assert s1.imputed.sum() == 2 and s1.available_at.isna().sum() == 2
    assert "zero_filled_periods" not in p.info


def test_zero_answer_fills_observed_zeros_known_at_the_series_delay(tmp_path):
    p = P.load(write(tmp_path / "in", gaps=True), params("zero")["answers"], WEEKLY, NOW)
    f = p.frame()
    assert p.info["zero_filled_periods"] == len(DROP)
    assert f.groupby("unique_id").ds.max().eq(END).all()           # every series runs to the file's last week
    assert f.available_at.notna().all() and not f.imputed.any()
    filled = f[(f.unique_id == "S3") & (f.ds > END - pd.Timedelta(weeks=3))]
    assert len(filled) == 3 and (filled.y == 0).all()
    assert ((filled.available_at.dt.tz_localize(None) - filled.ds) == pd.Timedelta(days=9)).all()
    # the same panel as a file with explicit zero rows
    q = P.load(write(tmp_path / "in2", gaps=False), params("zero")["answers"], WEEKLY, NOW).frame()
    pd.testing.assert_frame_equal(f, q)


def test_zero_answer_forecasts_a_series_without_a_row_in_the_last_week(tmp_path):
    data = write(tmp_path / "in", gaps=True)
    out = tmp_path / "out"
    out.mkdir()
    scale.evaluate(data, out, params("zero"), now=NOW)
    fc = pd.read_csv(out / "evaluation_forecasts.csv", dtype={"unique_id": str})
    last = fc[pd.to_datetime(fc.origin) == fc.origin.map(pd.Timestamp).max()] if "origin" in fc else fc
    assert "S3" in set(last.unique_id)
    # and the result equals the evaluation of the file with explicit zero rows
    out2 = tmp_path / "out2"
    out2.mkdir()
    scale.evaluate(write(tmp_path / "in2", gaps=False), out2, params("zero"), now=NOW)
    assert hashes(out)["evaluation_forecasts.csv"] == hashes(out2)["evaluation_forecasts.csv"]
