"""Thesis experiment harness: determinism, manifest verification, the reserved-period refusal and --final record.
Runs on the deterministic synthetic dataset only (no download, no real reserved period is touched)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from forecast_worker.experiments import datasets as D
from forecast_worker.experiments import harness as H
from forecast_worker.experiments import metrics as M
from forecast_worker.experiments.__main__ import main

CONFIG = Path(__file__).resolve().parents[1] / "experiments/configs/synthetic_test.json"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("THESIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("THESIS_FINAL_LEDGER", str(tmp_path / "ledger.jsonl"))


def _cfg(tmp_path: Path, **change) -> Path:
    cfg = json.loads(CONFIG.read_text())
    cfg.update(change)
    p = tmp_path / f"cfg-{len(list(tmp_path.glob('cfg-*')))}.json"
    p.write_text(json.dumps(cfg))
    return p


def test_same_config_twice_gives_byte_identical_metrics_and_forecasts(tmp_path):
    a = H.run(CONFIG, tmp_path / "a")
    b = H.run(CONFIG, tmp_path / "b")
    for name in ("metrics.csv", "forecasts.parquet", "resolved_config.json", "skipped.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    ma, mb = (json.loads((x / "manifest.json").read_text()) for x in (a, b))
    assert ma["outputs"] == mb["outputs"] and ma["config_sha256"] == mb["config_sha256"]


def test_outputs_have_the_contracted_shape(tmp_path):
    out = H.run(CONFIG, tmp_path / "o")
    fc = pd.read_parquet(out / "forecasts.parquet")
    assert list(fc.columns) == ["dataset", "level", "series", "origin", "horizon", "ds", "model", "y", "yhat", "q10", "q90"]
    assert set(fc["horizon"]) == {1, 3, 6} and set(fc["model"]) == {"naive", "seasonal_naive_12", "ets"}
    assert pd.to_datetime(fc["ds"]).max() < pd.Timestamp(D.DATASETS["synthetic_monthly"].reserved_start)
    m = pd.read_csv(out / "metrics.csv")
    assert set(m["level"]) == {"total", "group", "series"}          # metrics by hierarchy level
    assert set(m["horizon"].astype(str)) == {"1", "3", "6", "all"}
    snaive = m[m.model == "seasonal_naive_12"]
    assert (snaive["skill_mase_vs_snaive"] == 0).all()
    man = json.loads((out / "manifest.json").read_text())
    for k in ("inputs", "outputs", "environment", "git", "wall_seconds", "peak_rss_mb", "reserved"):
        assert k in man
    assert man["reserved"]["opened"] is False and man["environment"]["statsforecast"]


def test_mase_scale_is_refitted_on_each_origins_own_training_window(tmp_path):
    out = H.run(CONFIG, tmp_path / "o")
    fc = pd.read_parquet(out / "forecasts.parquet")
    panel, _ = D.load_synthetic(Path("."), {"seed": 7})
    pts = fc[(fc.level == "series") & (fc.model == "naive") & (fc.horizon == 1)]
    ase, per_origin = [], {}
    for r in pts.itertuples():
        sid = r.series.split("/", 1)[1]
        s = M.seasonal_scale(panel[(panel.unique_id == sid) & (panel.ds <= pd.Timestamp(r.origin))]["y"], 12)
        per_origin.setdefault(sid, set()).add(s)
        ase.append(abs(r.y - r.yhat) / s)
    assert all(len(v) == 3 for v in per_origin.values())            # a different scale at each of the 3 origins
    m = pd.read_csv(out / "metrics.csv", dtype={"horizon": str})
    got = m[(m.level == "series") & (m.model == "naive") & (m.horizon == "1")]["mase"].iloc[0]
    assert got == pytest.approx(sum(ase) / len(ase), rel=1e-9)


def test_verify_passes_then_catches_a_changed_output(tmp_path, capsys):
    out = H.run(CONFIG, tmp_path / "o")
    assert H.verify(out) == []
    assert main(["verify", str(out)]) == 0
    with (out / "metrics.csv").open("a") as fh:
        fh.write("tampered\n")
    assert H.verify(out) == ["output changed: metrics.csv"]
    assert main(["verify", str(out)]) == 1


def test_a_forecast_into_the_reserved_period_is_refused_and_nothing_is_written(tmp_path):
    cfg = _cfg(tmp_path, origins={"count": 2, "spacing": 1, "last": "2018-08-01"})   # targets reach 2019-02
    with pytest.raises(SystemExit, match="RESERVED"):
        H.run(cfg, tmp_path / "refused")
    assert not (tmp_path / "refused").exists()
    assert not (tmp_path / "ledger.jsonl").exists()


def test_the_reserved_period_cannot_be_moved_by_a_config(tmp_path):
    with pytest.raises(SystemExit, match="cannot be set"):
        H.run(_cfg(tmp_path, reserved={"periods": 1}), tmp_path / "x")


def test_final_writes_a_dated_hashed_record_before_forecasting_the_reserved_block(tmp_path):
    cfg = _cfg(tmp_path, origins={"count": 1, "spacing": 1, "last": "2018-12-01"})
    out = H.run(cfg, tmp_path / "final", final=True)
    rec = json.loads((out / "final_evaluation_opened.json").read_text())
    assert rec["event"] == "final evaluation opened" and rec["dataset"] == "synthetic_monthly" and rec["opened_utc"]
    body = {k: v for k, v in rec.items() if k != "sha256"}
    import hashlib
    assert hashlib.sha256(H._canon(body).encode()).hexdigest() == rec["sha256"]
    ledger = (tmp_path / "ledger.jsonl").read_text().splitlines()
    assert len(ledger) == 1 and json.loads(ledger[0])["sha256"] == rec["sha256"]
    fc = pd.read_parquet(out / "forecasts.parquet")
    assert pd.to_datetime(fc["ds"]).min() >= pd.Timestamp("2019-01-01")
    man = json.loads((out / "manifest.json").read_text())
    assert man["reserved"]["opened"] is True and "final_evaluation_opened.json" in man["outputs"]


def test_a_gap_below_the_measured_data_lag_is_refused(tmp_path, monkeypatch):
    real = D.load_synthetic

    def late(root, subset):
        p, i = real(root, subset)
        return p.assign(available_at=p["available_at"] + pd.offsets.MonthBegin(2)), i
    monkeypatch.setitem(D.DATASETS, "synthetic_monthly",
                        D.Dataset(**{**D.DATASETS["synthetic_monthly"].__dict__, "loader": late}))
    with pytest.raises(SystemExit, match="shorter than the data's own lag"):
        H.run(CONFIG, tmp_path / "g")


def test_m4_panel_joins_train_and_test_on_a_common_grid(tmp_path):
    (tmp_path / "tr.csv").write_text('"V1","V2","V3","V4"\n"M1","1","2","3"\n"M2","5","6",""\n')
    (tmp_path / "te.csv").write_text('"V1","V2","V3"\n"M1","4","5"\n"M2","7","8"\n')
    p = D.m4_panel(tmp_path / "tr.csv", tmp_path / "te.csv", ["M1", "M2"])
    m1 = p[p.unique_id == "M1"]
    assert m1["y"].tolist() == [1, 2, 3, 4, 5] and m1["ds"].max() == D.M4_END
    assert p[p.unique_id == "M2"]["y"].tolist() == [5, 6, 7, 8]
    assert (p["available_at"] == (p["ds"] + pd.offsets.MonthBegin()).dt.tz_localize("UTC")).all()


def test_a_changed_input_file_is_refused(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a\n")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        D.checked(f, "0" * 64)
