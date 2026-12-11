"""Applies the pre-stated item-12 selection rule (docs/forecast/RANGE_CALIBRATION_2026-11-13.md section 8) to the
two calibration_v9 development runs and prints the report tables. Reads only results.json / metrics.csv.

    python -m forecast_worker.experiments.select_v9 <german run dir> <m4 run dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from .conformal_v9 import SELECTABLE

BAND = (0.77, 0.83)


def select(runs: dict[str, Path]) -> dict:
    inp = {k: {r["method"]: r for r in json.loads((p / "results.json").read_text())["selection_inputs"]} for k, p in runs.items()}
    rows = []
    for m in SELECTABLE:
        cov = {k: inp[k][m]["coverage_80"] for k in runs}
        rel = sum(inp[k][m]["is_s_80_rel_v8_issued"] for k in runs) / len(runs)
        relw = sum(inp[k][m]["width_s_80_rel_v8_issued"] for k in runs) / len(runs)
        rows.append({"method": m, **{f"cov80_{k}": v for k, v in cov.items()}, "eligible": all(BAND[0] <= v <= BAND[1] for v in cov.values()),
                     "mean_rel_is_s_80": round(rel, 6), "mean_rel_width_s_80": round(relw, 6)})
    elig = [r for r in rows if r["eligible"]]
    win = min(elig, key=lambda r: (round(r["mean_rel_is_s_80"], 3), r["mean_rel_width_s_80"])) if elig else None
    return {"band": BAND, "rows": rows, "winner": win["method"] if win else None,
            "ships_v9": bool(win and win["method"] != "v8_issued")}


def tables(runs: dict[str, Path], model: str = "ets") -> pd.DataFrame:
    out = []
    for k, p in runs.items():
        m = pd.read_csv(p / "metrics.csv")
        m = m[(m.model == model) & (m.horizon == "all")]
        out.append(m.assign(set=k)[["set", "regime_rule", "regime", "method", "n", "coverage_50", "coverage_80", "coverage_90", "width_s_80", "is_s_80"]])
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    runs = {"german": Path(sys.argv[1]), "m4": Path(sys.argv[2])}
    print(json.dumps(select(runs), indent=1))
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(tables(runs).round(3).to_string(index=False))
