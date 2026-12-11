"""D12 point 1 (PROTOCOL_IOWA_OPS.md): the price group of the outside-factors step, built from the customer's own file.

A planted effect (demand reacts to each item's price three weeks later) passes, is used, changes the issued forecast,
and an issue rebuilds the price rows from its own data; the input is read from the raw file before the mapping step;
nothing after the origin week enters a price column; the control permutes inside the file's group."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecast_worker import scale
from forecast_worker.scale import factors as X
from forecast_worker.scale import price as PR

NOW = pd.Timestamp("2026-11-14", tz="UTC")
RAW_ANS = {"columns": {"date": "week", "series": ["item"], "date_order": "iso", "lag_days": 0},
           "quantity_columns": {"units": "target"}, "frequency": "weekly"}
ANSWERS = {"quantity_columns": {"qty": "units"}, "missing_weeks": "missing"}


def _write(d: Path, n=40, weeks=220, seed=1, end="2026-02-09", revenue=True) -> Path:
    """n items; each item's price jumps at random weeks (probability 0.06, log s.d. 0.35) and demand follows the price
    of three weeks earlier with elasticity -4 (a planted, delayed effect; passed on seeds 1 to 3 while writing this
    test). sales_weekly.csv is the standard copy; raw.csv the customer's file with revenue and a category."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    wk = pd.date_range(end=pd.Timestamp(end), periods=weeks, freq="7D")
    with (d / "sales_weekly.csv").open("w", newline="") as fs, (d / "raw.csv").open("w", newline="") as fr:
        ws, wr = csv.writer(fs), csv.writer(fr)
        ws.writerow(["series_id", "week_start", "qty", "available_at"])
        wr.writerow(["item", "week", "units"] + (["dollars", "category"] if revenue else ["category"]))
        for i in range(n):
            p0 = p = 10.0 + i
            P = []
            for _ in range(weeks):
                if rng.random() < 0.06:
                    p = p0 * float(np.exp(rng.normal(0, 0.35)))
                P.append(p)
            P = np.array(P)
            lagged = np.r_[np.full(3, P[0]), P[:-3]]
            y = np.maximum(np.round(40 * (lagged / p0) ** -4.0 + rng.normal(0, 1, weeks)), 0)
            for k, w in enumerate(wk):
                ws.writerow([f"S{i}", w.date().isoformat(), y[k], (w + pd.Timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")])
                wr.writerow([f"S{i}", w.date().isoformat(), y[k]] + ([round(y[k] * P[k], 2)] if revenue else []) + ["A" if i % 2 else "B"])
    return d


def _params(**f):
    p = {"frequency": "weekly", "answers": ANSWERS, "horizon": 2, "gap": 0, "holdout": 16, "scale_lgbm_scale": "stable"}
    if f is not None:
        p["factors"] = {"on": True, "time_limit_minutes": 30, "country": "US", **f}
    return p


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    root = tmp_path_factory.mktemp("price")
    data = _write(root / "in")
    info = PR.write_input(data, RAW_ANS, None)
    on, off = root / "on", root / "off"
    on.mkdir(); off.mkdir()
    res = scale.evaluate(data, on, _params(), now=NOW)
    p = _params(); p.pop("factors")
    scale.evaluate(data, off, p, now=NOW)
    return {"root": root, "data": data, "info": info, "on": on, "off": off, "res": res}


def test_the_input_is_read_from_the_raw_file_with_suggested_columns(planted):
    assert planted["info"]["revenue"] == "dollars" and planted["info"]["group"] == "category"
    assert planted["info"]["source"] == "suggested by column name" and planted["info"]["items"] == 40
    f = PR.read_input(planted["data"])
    assert set(f.columns) == {"item", "week", "quantity", "revenue", "group"} and set(f.group) == {"A", "B"}


def test_a_planted_price_effect_passes_is_used_and_changes_the_forecast(planted):
    rec = json.loads((planted["on"] / "outside_factors.json").read_text())
    g = next(x for x in rec["groups"] if x["id"] == "P")
    bf = rec["base_in_force"]                                          # D12.1: the forecast in force
    assert bf == ("H+W1" if rec["groups"][0]["verdict"] == X.USED else "H")
    assert g["verdict"] == X.USED and g["variant"] == f"{bf}+P" and g["baseline"] == bf
    assert set(g["controls"]) == {f"{bf}+P~perm1", f"{bf}+P~perm2"}
    assert g["error_with"] < g["error_without"] and all(g["error_with"] < v for v in g["controls"].values())
    assert "P" in rec["used"] and "dollars" in g["source"]
    t = pd.read_parquet(planted["on"] / "outside_factors_table.parquet")
    assert "unique_id" in t.columns and set(PR.P_COLS) <= set(t.columns)
    ex = json.loads((planted["on"] / "selection_frozen.json").read_text())["settings"]["lgbm_exog"]
    assert ex["price"]["value_columns"] == {"revenue": "dollars", "category": "category"}
    a = pd.read_csv(planted["on"] / "issued_forecast.csv")
    b = pd.read_csv(planted["off"] / "issued_forecast.csv")
    assert len(a) == len(b) and not np.allclose(a.forecast, b.forecast)


def test_an_issue_rebuilds_the_price_rows_from_its_own_data(planted, tmp_path):
    on, data = planted["on"], planted["data"]
    iss_in, iss_out = tmp_path / "iss_in", tmp_path / "iss_out"
    iss_in.mkdir(); iss_out.mkdir()
    shutil.copy(data / "sales_weekly.csv", iss_in / "sales_weekly.csv")
    shutil.copy(data / "raw.csv", iss_in / "raw.csv")
    for name in ("scale_issue_calibration.json", "outside_factors_table.parquet"):
        shutil.copy(on / name, iss_in / name)
    PR.write_input(iss_in, RAW_ANS, {"revenue": "dollars", "category": "category"})
    scale.issue(iss_in, iss_out, {"frequency": "weekly", "answers": ANSWERS, "horizon": 2, "gap": 0})
    rebuilt = pd.read_parquet(iss_in / "outside_factors_table_issue.parquet")
    stored = pd.read_parquet(on / "outside_factors_table.parquet")
    cols = PR.P_COLS
    m = rebuilt.merge(stored, on=["unique_id", "ds"], suffixes=("", "_s"))
    assert len(m) == len(stored) and np.allclose(m[cols].to_numpy(), m[[c + "_s" for c in cols]].to_numpy(), equal_nan=True)
    a = pd.read_csv(iss_out / "issued_forecast.csv")
    b = pd.read_csv(on / "issued_forecast.csv")
    assert len(a) == len(b) and np.allclose(a.forecast, b.forecast, equal_nan=True)


def test_without_a_revenue_column_the_price_group_is_no_data_and_nothing_is_written(tmp_path):
    d = _write(tmp_path / "in", n=4, weeks=120, revenue=False)
    assert PR.write_input(d, RAW_ANS, None) is None and not (d / PR.INPUT).exists()


def test_no_price_value_after_the_origin_week_enters_a_column(tmp_path):
    d = _write(tmp_path / "in", n=6, weeks=120)
    PR.write_input(d, RAW_ANS, None)
    f = PR.read_input(d)
    ids = sorted(f.item.unique())
    weeks = pd.date_range(f.week.min(), f.week.max(), freq="7D")
    t = PR.table(f, ids, weeks)
    cut = weeks[80]
    g = f.copy()
    g.loc[g.week >= cut, ["quantity", "revenue"]] = [999.0, 999.0 * 77.0]
    u = PR.table(g, ids, weeks)
    keep = t.ds <= cut                                    # row d uses weeks up to d - 1
    assert np.allclose(t.loc[keep, PR.P_COLS].to_numpy(), u.loc[keep, PR.P_COLS].to_numpy(), equal_nan=True)


def test_the_control_permutes_inside_the_group_and_is_fixed_by_its_seed():
    grp = np.array(list("AABBBC"), dtype=object)
    for s in X.PRICE_SEEDS:
        p = PR.permutation(grp, s)
        assert (grp[p] == grp).all() and np.array_equal(p, PR.permutation(grp, s))


def test_the_mapping_step_and_the_panel_do_not_read_the_price_input(tmp_path):
    """The input is written before the mapping step, in the same staging folder: the mapping (every .csv) and the panel
    (sales_*.csv) must not take it for data (found in the Iowa product run, 2026-11-19)."""
    from forecast_worker.mapping import canonicalize, data_files
    d = _write(tmp_path / "in", n=3, weeks=60)
    (d / "sales_weekly.csv").unlink()
    PR.write_input(d, RAW_ANS, None)
    assert (d / PR.INPUT).exists() and d / PR.INPUT not in data_files(d)
    canonicalize(d, dict(RAW_ANS))
    assert (d / PR.INPUT).exists() and PR.read_input(d) is not None
