"""Scale path, blocks of series (SCALE_PATH §8.6): the blocked flow writes the same bytes as one block and as the former
in-memory flow, for 1 and 2 workers, several blocks, LightGBM first or alongside the workers; the sliced loader and the
fitted-state trimming change no value."""
from __future__ import annotations

import json

import numpy as np
import pytest

from forecast_worker import scale
from forecast_worker.calendar import WEEKLY
from forecast_worker.scale import blocks as B
from forecast_worker.scale import panel as PN
from forecast_worker.scale.roll import Roller

from .test_scale_path import ANSWERS, NOW
from .test_scale_step3a import _hashes, _mix_frame, _write
from .test_scale_step3b import _with_zero_series

RULE3 = {"frequency": "weekly", "answers": ANSWERS, "scale_rule": "scale-rule-3"}


@pytest.fixture(scope="module")
def mix(tmp_path_factory):
    base = tmp_path_factory.mktemp("blocks")
    return base, _write(base / "in", _with_zero_series(_mix_frame(n=40)))


def _run(base, data, name, **extra):
    out = base / name; out.mkdir()
    res = scale.evaluate(data, out, {**RULE3, **extra}, now=NOW)
    return out, res


def test_blocks_give_the_same_bytes_as_one_block_and_as_the_in_memory_flow(mix):
    base, data = mix
    one, _ = _run(base, data, "one")                                                   # default: a single block
    ref, _ = _run(base, data, "mem", scale_blocks=False)                                # former in-memory flow
    small = {"scale_chunk_size": 3, "scale_block_series": 7}                            # 3 chunks of 3 series per block
    w1, _ = _run(base, data, "w1b", **small)
    w2, _ = _run(base, data, "w2b", workers=2, scale_lgbm_first=True, **small)          # LightGBM before the workers
    lo, _ = _run(base, data, "w2lgbm", workers=2, **small)                              # default here: alongside them
    ex1 = json.loads((one / "scale_timing.json").read_text())["execution"]
    exb = json.loads((w2 / "scale_timing.json").read_text())["execution"]
    assert ex1["blocks"] == 1 and exb["blocks"] == 5 and exb["workers"] == 2
    h = _hashes(one)
    assert set(h) >= {"evaluation_forecasts.csv", "prequential_ranges.csv", "scale_issue_calibration.json", "issued_forecast.csv",
                      "evaluation_report.json", "selection_frozen.json", "uncertainty_report.json", "demand_classes.csv"}
    assert _hashes(ref) == h and _hashes(w1) == h and _hashes(w2) == h and _hashes(lo) == h
    assert "lgbm_first" in json.loads((w2 / "scale_timing.json").read_text())["seconds"]
    assert "lgbm_first" not in json.loads((lo / "scale_timing.json").read_text())["seconds"]


def test_blocks_rule2_same_bytes(mix, tmp_path):
    base, data = mix
    a, _ = _run(tmp_path, data, "a", scale_rule="scale-rule-2", scale_blocks=False)
    b, _ = _run(tmp_path, data, "b", scale_rule="scale-rule-2", scale_chunk_size=4, scale_block_series=10)
    assert _hashes(a) == _hashes(b)


def test_blocks_of_chunks():
    assert B.blocks_of(10, 3, {"scale_block_series": 7}) == [[0, 1, 2], [3]]
    assert B.blocks_of(10, 1000, {}) == [[0]]


def test_sliced_load_reads_the_same_panel(mix, monkeypatch):
    _, data = mix
    a = PN.load(data, ANSWERS, WEEKLY, NOW)
    monkeypatch.setattr(PN, "READ_ROWS", 997)                                           # many slices
    b = PN.load(data, ANSWERS, WEEKLY, NOW)
    assert a.ids == b.ids and a.info == b.info and a.now == b.now
    for k in ("indptr", "ds", "y", "avail", "imputed", "stockout"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k


def test_trimmed_fitted_state_forecasts_the_same(mix, monkeypatch):
    """The in-sample arrays dropped from the kept fits (roll.slim) are not read by forward: same forecasts as full fits."""
    import pandas as pd
    from forecast_worker.scale import roll as RO
    _, data = mix
    p = PN.load(data, ANSWERS, WEEKLY, NOW)
    o = [pd.Timestamp(p.last() - WEEKLY.periods(k)) for k in (20, 12, 5)]
    models = ["ets", "naive", "seasonal_naive_52", "theta"]
    ro = Roller(p, range(0, 8), WEEKLY, 1, 4, {"ets_search": "restricted"})
    got = ro.roll(models, o, {0}, {})[0]
    kept = [fit.model_ for _, fit in ro.fitted.values()]
    assert kept and all("residuals" not in md and "fitted" not in md for md in kept)
    monkeypatch.setattr(RO, "slim", lambda f: f)
    full = Roller(p, range(0, 8), WEEKLY, 1, 4, {"ets_search": "restricted"}).roll(models, o, {0}, {})[0]
    assert set(got) == set(full) and all(np.array_equal(got[k], full[k]) for k in got)
