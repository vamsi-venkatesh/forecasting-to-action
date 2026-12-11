"""Scale path step 2 (parallel): outputs byte-identical for any worker count and equal to step 1's pinned bytes, one pool
per run, thread caps enforced inside the workers, and the batched range scorer equal to calibration.py's."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_worker import calibration as C
from forecast_worker import scale
from forecast_worker.scale import fastcal as FC
from forecast_worker.scale.pool import MAX_WORKERS, THREAD_VARS, SeriesPool

from .test_scale_path import NOW, _eval, _hashes, _write

# sha256 of every result file of step 1 (commit dee3840) on _write()'s default panel, computed by running that commit's
# code. evaluation_report.json is pinned with the two execution keys step 1 wrote into it removed (top-level
# single_core and settings.chunk_size): from step 2 the report holds results only, execution goes to scale_timing.json.
STEP1 = {"evaluation_forecasts.csv": "bb51ab296b4c5267f6e4702137a43a9e7481227cbe1b5f52b83c0890b36fab6b",
         "evaluation_report.json": "24f1989fd5857aa2748a76fd79ffcfc18387bccab23588838145f5f589172f58",
         "issued_forecast.csv": "d281d34a63989d56062c8495549c9342d3f2090e401239e020959ebebac1e18a",
         "prequential_ranges.csv": "18dae5cb544f557dddf3fcf260b3736bf3943d2aaf39b3d4f833c52b4e6a2fef",
         "scale_issue_calibration.json": "0144e135c6e77c47aef0553565aee1737b254fd17c014e3b4a77f2ede0c3db6f",
         "selection_frozen.json": "24b7b72cb3233ffc91fe6a34f7d1277989a8907ac1308d7f216e6afd863efe8e",
         "uncertainty_report.json": "d606382c00a9fe74dbe535d48b580f9561563749606b62419fdece3aaed09dcb"}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("par") / "in")


def _timing(out: Path) -> dict:
    return json.loads((out / "scale_timing.json").read_text())


def test_workers_1_reproduces_step_1_pinned_bytes(data, tmp_path):
    _eval(data, tmp_path / "w1")
    assert _hashes(tmp_path / "w1") == STEP1
    assert _timing(tmp_path / "w1")["execution"]["workers"] == 1


def test_any_worker_count_gives_the_same_bytes_and_one_pool_per_run(data, tmp_path):
    before = SeriesPool.starts
    _eval(data, tmp_path / "w3", workers=3, scale_chunk_size=2)          # 3 chunks over 3 worker processes
    assert SeriesPool.starts == before + 1                               # backtest, tail and issue share one pool
    _eval(data, tmp_path / "w2", workers=2, scale_chunk_size=1)          # 6 chunks, 3 per worker
    assert SeriesPool.starts == before + 2
    assert _hashes(tmp_path / "w3") == _hashes(tmp_path / "w2") == STEP1
    ex = _timing(tmp_path / "w2")["execution"]
    assert ex["workers"] == 2 and ex["chunks"] == 6 and len(ex["worker_peak_rss_mb"]) == 2 and ex["parent_peak_rss_mb"] > 0


def test_thread_caps_hold_inside_every_worker(data, tmp_path):
    _eval(data, tmp_path / "w2", workers=2, scale_chunk_size=3)
    for w in _timing(tmp_path / "w2")["execution"]["worker_threads"]:
        assert w["env"] == {k: "1" for k in THREAD_VARS}
        assert w["threadpools"] is not None and all(p["threads"] == 1 for p in w["threadpools"])
        assert w.get("numba_threads", 1) == 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fork is the Linux default; macOS uses spawn")
def test_fork_gives_the_same_bytes(data, tmp_path):
    _eval(data, tmp_path / "fk", workers=2, scale_chunk_size=2, scale_start_method="fork")
    assert _hashes(tmp_path / "fk") == STEP1


def test_issue_refit_false_runs_in_the_pool_as_in_process(data, tmp_path):
    _eval(data, tmp_path / "a", scale_issue_refit=False)
    _eval(data, tmp_path / "b", scale_issue_refit=False, workers=2, scale_chunk_size=2)
    assert _hashes(tmp_path / "a") == _hashes(tmp_path / "b")
    assert _hashes(tmp_path / "a")["issued_forecast.csv"] != STEP1["issued_forecast.csv"]   # reuse is NOT the same fit


def test_worker_count_is_bounded(data, tmp_path):
    with pytest.raises(SystemExit):
        _eval(data, tmp_path / "x", workers=MAX_WORKERS + 1)


def test_row_sums_of_a_matrix_equal_one_dimensional_sums_bitwise():
    """The batched scorer relies on numpy reducing each row of a C-contiguous matrix exactly as the 1-D array."""
    rng = np.random.default_rng(7)
    for n in range(1, 90):
        M = 0.5 ** (rng.integers(0, 40, size=(50, n)) / 12)
        assert (M.sum(axis=1) == np.array([r.sum() for r in M])).all()
        assert (np.cumsum(M, axis=1) == np.array([np.cumsum(r) for r in M])).all()


def _random_rows(seed: int, n_series=40, n_origins=26, h=4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    o0 = pd.Timestamp("2026-01-05")
    recs = []
    for s in range(n_series):
        first = int(rng.integers(0, 12))                    # series with 0 .. 26 origins: every bucket length occurs
        for j in range(first, n_origins):
            for k in range(1, h + 1):
                o = o0 + pd.Timedelta(weeks=j); ds = o + pd.Timedelta(weeks=1 + k)
                y = float(rng.poisson(20)); yhat = y + float(rng.normal(0, 4)) if rng.random() > .02 else y   # ties too
                recs.append({"unique_id": f"S{s:03d}", "origin": o, "horizon": k, "ds": ds, "y": y, "yhat": round(yhat, 1),
                             "available_at": (ds + pd.Timedelta(days=9)).tz_localize("UTC")})
    return pd.DataFrame(recs).sample(frac=1.0, random_state=seed).reset_index(drop=True)     # arbitrary row order


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_batched_scorer_equals_calibration_py(seed):
    rows = _random_rows(seed)
    cutoff_of = lambda o: pd.Timestamp(pd.Timestamp(o) + pd.Timedelta(weeks=2), tz="UTC")
    a = C.prequential_v9(rows, cutoff_of, C.POLICY_V9, "weekly")
    b = FC.prequential_v9(rows, cutoff_of, C.POLICY_V9, "weekly")
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    frozen = {"policy": C.POLICY_V9, "frequency": "weekly", "radii": [], "series": set(rows.unique_id) - {"S000"}, "sha256": "x"}
    cut = rows.available_at.max() - pd.Timedelta(weeks=3)
    ia, ib = C.issue_calibration_v9(rows, frozen, cut), FC.issue_calibration_v9(rows, frozen, cut)
    assert ia == ib and ia["sha256"] == ib["sha256"] and len(ia["radii"]) > 50


def test_default_chunking_gives_each_worker_several_chunks_and_the_same_bytes(data, tmp_path):
    _eval(data, tmp_path / "auto", workers=2)                          # 6 series, 2 workers x 4 chunks -> chunk size 1
    ex = _timing(tmp_path / "auto")["execution"]
    assert ex["workers"] == 2 and ex["chunks"] == 6 and ex["chunk_size"] == 1
    assert _hashes(tmp_path / "auto") == STEP1
    assert scale.pipeline.chunk_size_for(10_000, {"workers": 6, "chunk_size": None}, {}) == 417
    assert scale.pipeline.chunk_size_for(10_000, {"workers": 1, "chunk_size": None}, {}) == 1000


def test_standalone_scale_issue_in_the_pool_reproduces_the_evaluation(data, tmp_path):
    from forecast_worker import run as worker_run
    from .test_scale_path import PARAMS
    _eval(data, tmp_path / "ev")
    job = {"kind": "issue", "inputs": {"sales_weekly.csv": str(data / "sales_weekly.csv"),
                                       "scale_issue_calibration.json": str(tmp_path / "ev" / "scale_issue_calibration.json")},
           "params": {**PARAMS, "engine": "scale", "issued_at": NOW.isoformat(), "workers": 3}}
    o = tmp_path / "iss"; o.mkdir()
    worker_run.run_issue(job, o)
    assert (o / "issued_forecast.csv").read_bytes() == (tmp_path / "ev" / "issued_forecast.csv").read_bytes()


def test_scale_bench_writes_results_only_where_out_says(tmp_path, monkeypatch):
    """Step-1 defect: `all --out X` overwrote docs/forecast/scale-bench/results.*; now results go only to --out."""
    import tools.scale_bench as B
    docs = {p: p.read_bytes() for p in B.OUT.glob("results.*")}
    monkeypatch.setattr(B, "gen", lambda n, out: out)
    monkeypatch.setattr(B, "hardware", lambda: {"cpu": "x", "cores": 1, "memory_gb": 1, "commit": "0" * 40, "worker_code_dirty": False})
    monkeypatch.setattr(B, "spawn", lambda path, data, out, extra, timeout: {"path": path, "status": "finished", "wall_seconds": 2.0 / extra["workers"],
                                                                                "hashes": {"a": "1"}, "timing": None})
    monkeypatch.setattr(sys, "argv", ["scale_bench", "all", "--work", str(tmp_path / "w"), "--sizes", "10", "--workers", "1,2",
                                      "--out", str(tmp_path / "res")])
    assert B.main() == 0
    res = json.loads((tmp_path / "res" / "results.json").read_text())
    assert [(r["workers"], r["speedup"], r["efficiency"]) for r in res["runs"]] == [(1, 1.0, 1.0), (2, 2.0, 1.0)]
    assert res["identity"][0]["identical"] is True and "| step 2 | scale | 2 |" in (tmp_path / "res" / "results.md").read_text()
    assert {p: p.read_bytes() for p in B.OUT.glob("results.*")} == docs
