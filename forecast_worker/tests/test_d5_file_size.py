"""D5.3 (PROTOCOL_IOWA_OPS.md), worker side.

1. The product's evaluation stores only the rows its screens and later jobs read ("used"): every line it writes is a
   line of the full file ("all", the default, unchanged), the models kept are each class's selected model, the seasonal
   baseline and the moving average, every other output is byte-equal, and the report says what was left out.
2. The column suggestion, the standard copy and the profile read a file in parts; their results equal the former
   whole-file reading (pinned below: sha256 of the JSON results and the written copy, computed with commit a5c2d0c, before
   D5.3, by this file's `_mapping_and_profile`).
3. The series hand-over check gives the same pairs as the former pairwise scan."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from forecast_worker import scale
from forecast_worker.scale import rule2 as R2

from .test_scale_path import ANSWERS, NOW
from .test_scale_step3a import _mix_frame, _write
from .test_scale_step3b import _with_zero_series

RULE3 = {"frequency": "weekly", "answers": ANSWERS, "scale_rule": "scale-rule-3"}


@pytest.fixture(scope="module")
def mix(tmp_path_factory):
    base = tmp_path_factory.mktemp("d5size")
    return base, _write(base / "in", _with_zero_series(_mix_frame(n=30)))


def _run(base, data, name, **extra):
    out = base / name
    out.mkdir()
    scale.evaluate(data, out, {**RULE3, **extra}, now=NOW)
    return out


def _h(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.parametrize("blocks", [True, False])
def test_used_rows_are_a_subset_of_the_full_file_and_nothing_else_changes(mix, blocks):
    base, data = mix
    full = _run(base, data, f"all-{blocks}", scale_blocks=blocks)
    used = _run(base, data, f"used-{blocks}", scale_blocks=blocks, scale_forecast_rows="used")
    same = [p.name for p in full.iterdir() if p.name not in ("evaluation_forecasts.csv", "evaluation_report.json", "scale_timing.json")]
    assert same and all(_h(full / n) == _h(used / n) for n in same)
    a = (full / "evaluation_forecasts.csv").read_text().splitlines()
    u = (used / "evaluation_forecasts.csv").read_text().splitlines()
    assert u[0] == a[0] and set(u) <= set(a) and len(u) < len(a)
    # the order is kept: the used file is the full file with the other models' lines removed
    rep = json.loads((used / "evaluation_report.json").read_text())
    sel = set(rep["selection"]["selected_by_segment"].values())
    keep = set(rep["forecast_file"]["models"])
    assert sel <= keep and rep["forecast_file"]["rows"] == "used"
    col = a[0].split(",").index("model")
    assert [x for x in a[1:] if x.split(",")[col] in keep] == u[1:]
    assert {x.split(",")[col] for x in u[1:]} <= keep
    # the report is the full run's report plus the note, nothing else
    rep_all = json.loads((full / "evaluation_report.json").read_text())
    assert "forecast_file" not in rep_all
    rep.pop("forecast_file")
    assert rep == rep_all


def test_the_option_is_checked():
    with pytest.raises(SystemExit):
        R2.forecast_file_models({"scale_forecast_rows": "some"}, {}, None, set())
    assert R2.forecast_file_models({}, {"a": "x"}, None, {"x", "y"}) == (None, {"x", "y"}, None)


# ---- reading in parts

def _odd_file(d: Path, n_items: int = 60, weeks: int = 40, seed: int = 3) -> Path:
    """An unfamiliar export (item, week as d/m/Y, bottles, dollars, category, a few unreadable rows, gaps)."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = date(2025, 1, 6)
    with (d / "export.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "week", "bottles", "dollars", "category"])
        for i in range(n_items):
            first = int(rng.integers(0, 10))
            for k in range(first, weeks - int(rng.integers(0, 4))):
                if rng.random() < 0.08:
                    continue
                wk = start + timedelta(weeks=k)
                q = int(rng.poisson(5 + i % 7))
                bad = rng.random() < 0.003
                w.writerow([f"I{i:03d}", "x" if bad else wk.strftime("%d/%m/%Y"), q, round(q * 9.5, 2), f"C{i % 4}"])
    return d


def _mapping_and_profile(d: Path) -> dict:
    from forecast_worker.mapping import canonicalize, propose
    from forecast_worker.profile import profile
    prop = propose(d)
    answers = {"columns": {"date": "week", "date_order": "dmy", "series": ["item"], "available_at": None, "lag_days": 0},
               "quantity_columns": {"bottles": "units"}, "frequency": "weekly", "missing_weeks": "zero"}
    canon = canonicalize(d, answers)
    prof = profile(d)
    copy = sorted(d.glob("sales_*.csv"))
    dump = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()
    return {"propose": dump(prop), "canonicalize": dump(canon), "profile": dump(prof), "copy": [_h(p) for p in copy]}


# computed with commit a5c2d0c (before D5.3) by _mapping_and_profile on _odd_file(tmp)
PIN = {"propose": "0d67fa5857479133c8b7e6bb2aed564b215342cda8ead374a9136da8cd5a3577",
       "canonicalize": "6d7551aede7c3802e8e49be67767e0f491ab086e2294d6320d542d842357ff66",
       "profile": "edbd88537a40295a3ce799e57b40a4d2a48e17a2e3de7ca425a1ff332e597a71",
       "copy": ["49a7890cd799425641247ad009d874f9a86434b8bfe6b4b53fec65f547be0d13"]}


def test_reading_in_parts_gives_the_former_results(tmp_path):
    assert _mapping_and_profile(_odd_file(tmp_path / "d")) == PIN


def test_handovers_equal_the_pairwise_scan(tmp_path):
    """Series that stop when another starts: the indexed lookup finds the pairs of the former O(n^2) scan, in its order."""
    from forecast_worker.profile import profile
    d = tmp_path / "h"
    d.mkdir()
    start = date(2025, 1, 6)
    spans = [(0, 20), (21, 39), (0, 39), (5, 12), (13, 30), (13, 25), (31, 39), (0, 9), (10, 39), (26, 39)]
    with (d / "sales_x.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series_id", "week_start", "available_at", "quantity"])
        for i, (a, b) in enumerate(spans):
            for k in range(a, b + 1):
                wk = start + timedelta(weeks=k)
                w.writerow([f"S{i}", wk.isoformat(), f"{wk + timedelta(days=7)}T00:00:00+00:00", 3])
    res = profile(d)
    series = res["series"]
    last_all = max(date.fromisoformat(x["last_week"]) for x in series)
    step = lambda s: date.fromisoformat(s) + timedelta(days=7)
    expected = [{"ended": a["series_id"], "last": a["last_week"], "started": b["series_id"], "first": b["first_week"]}
                for a in series for b in series
                if a is not b and date.fromisoformat(a["last_week"]) < last_all and date.fromisoformat(b["first_week"]) == step(a["last_week"])]
    got = next(q for q in res["questions"] if q["id"] == "Q-series-continuity")["evidence"]["pairs"]
    assert got == expected and len(got) == 6
