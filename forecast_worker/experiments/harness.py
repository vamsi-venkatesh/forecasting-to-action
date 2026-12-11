"""One experiment = one config file -> one output directory with a hashed manifest.

Config (JSON; YAML too when PyYAML is installed):
  name          str
  dataset       {"id": str, "subset": {...}}            subset defaults to the dataset's documented one
  frequency     must equal the dataset's frequency      (monthly | daily | weekly)
  horizons      [int]                                    e.g. [1, 3, 6, 12]; scored targets = origin + gap + h
  origins       {"count": int, "spacing": int}           rolling origins, `spacing` periods apart; the LAST origin
                                                         is placed so its longest horizon ends on the last
                                                         development period. Optional "last": "YYYY-MM-DD" overrides.
  gap           int                                      periods between origin and horizon 1 (data lag); a gap
                                                         below the lag measured from available_at is refused
  models        [str]                                    names understood by evaluate._forecast_at
                                                         ("seasonal_naive" -> seasonal_naive_<season>)
  metrics       [str]                                    subset of METRICS (all are computed; this selects columns)
  seed          int                                      recorded; sampling seeds live in the subset
  hierarchy     bool (default true)                      aggregate to every level the dataset defines

Outputs: resolved_config.json, forecasts.parquet, metrics.csv, skipped.json, manifest.json, manifest.sha256
(+ final_evaluation_opened.json with --final). Models are the product's own wrappers (evaluate._forecast_at,
StatsForecast/MLForecast); availability is the product's training_at rule.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from ..baseline import check_gap, training_at
from ..calendar import CALENDARS
from ..evaluate import _forecast_at
from . import datasets as D
from . import metrics as M

METRICS = ["mae", "mase", "rmsse", "scaled_bias", "skill_mase_vs_snaive", "coverage_80"]
PACKAGES = ["numpy", "pandas", "pyarrow", "statsforecast", "mlforecast", "lightgbm", "scikit-learn", "scipy", "PyYAML",
            "chronos-forecasting", "torch"]
OUTPUTS = ["resolved_config.json", "forecasts.parquet", "metrics.csv", "skipped.json"]


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def load_config(path: Path) -> dict:
    text = Path(path).read_text()
    if Path(path).suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise SystemExit("YAML configs need PyYAML; use JSON") from None
        return yaml.safe_load(text)
    return json.loads(text)


def resolve_config(cfg: dict) -> dict:
    spec = D.resolve(cfg["dataset"]["id"])
    cal = CALENDARS[spec.frequency]
    if cfg.get("frequency", spec.frequency) != spec.frequency:
        raise SystemExit(f"config frequency {cfg.get('frequency')!r} differs from dataset {spec.id} ({spec.frequency})")
    models = [cal.seasonal_model if m == "seasonal_naive" else m for m in cfg.get("models", ["naive", "seasonal_naive"])]
    unknown = sorted(set(cfg.get("metrics", METRICS)) - set(METRICS))
    if unknown:
        raise SystemExit(f"unknown metrics {unknown}; known: {METRICS}")
    horizons = sorted({int(h) for h in cfg["horizons"]})
    if not horizons or horizons[0] < 1:
        raise SystemExit("horizons must be positive integers")
    if "reserved" in cfg:
        raise SystemExit("the reserved period is fixed by the dataset definition and cannot be set in a config")
    return {"name": cfg["name"], "dataset": {"id": spec.id, "subset": cfg["dataset"].get("subset", spec.default_subset)},
            "frequency": spec.frequency, "horizons": horizons,
            "origins": {"count": int(cfg["origins"]["count"]), "spacing": int(cfg["origins"].get("spacing", 1)),
                        **({"last": cfg["origins"]["last"]} if cfg["origins"].get("last") else {})},
            "gap": int(cfg.get("gap", 0)), "models": models, "metrics": cfg.get("metrics", METRICS),
            "seed": int(cfg.get("seed", 0)), "hierarchy": bool(cfg.get("hierarchy", True)),
            "reserved": {"periods": spec.reserved_periods, "start": spec.reserved_start},
            # P1 experiment kinds; absent for the P0 accuracy kind so P0 config hashes (and run dirs) are unchanged
            **({"kind": cfg["kind"], "params": cfg.get("params", {})} if cfg.get("kind", "accuracy") != "accuracy" else {})}


def aggregate(panel: pd.DataFrame, spec: D.Dataset) -> pd.DataFrame:
    """Every hierarchy node as its own series (unique_id = level/key...); a node's period is published once ALL its
    members' rows are (max available_at). Without levels: one level named after the bottom."""
    if not spec.levels:
        return panel.assign(level=spec.bottom)[["level", "unique_id", "ds", "y", "available_at"]]
    parts = []
    for name, cols in spec.levels:
        keys = list(cols) + ["ds"]
        g = panel.groupby(keys, observed=True, sort=True).agg(y=("y", "sum"), available_at=("available_at", "max")).reset_index()
        label = g[list(cols)].astype(str).agg("/".join, axis=1) if cols else pd.Series("total", index=g.index)
        parts.append(pd.DataFrame({"level": name, "unique_id": name + "/" + label, "ds": g["ds"], "y": g["y"],
                                   "available_at": g["available_at"]}))
    return pd.concat(parts, ignore_index=True)


def place_origins(cfg: dict, cal, dev_end: pd.Timestamp) -> list[pd.Timestamp]:
    h, gap, n, k = max(cfg["horizons"]), cfg["gap"], cfg["origins"]["count"], cfg["origins"]["spacing"]
    last = pd.Timestamp(cfg["origins"]["last"]) if cfg["origins"].get("last") else dev_end - cal.periods(gap + h)
    return [last - cal.periods(k * i) for i in range(n)][::-1]


def _scales(train: pd.DataFrame, season: int) -> pd.DataFrame:
    rows = [(sid, M.seasonal_scale(g, season), M.squared_scale(g, 1)) for sid, g in train.groupby("unique_id", sort=True)["y"]]
    return pd.DataFrame(rows, columns=["unique_id", "s_m", "s2_1"])


def metric_table(points: pd.DataFrame, snaive: str) -> tuple[pd.DataFrame, dict]:
    """Like-for-like: only (series, origin, horizon) points every model forecast and whose scales are defined."""
    key = ["level", "unique_id", "origin", "horizon"]
    defined = points[np.isfinite(points["s_m"]) & np.isfinite(points["s2_1"])]
    n_models = points["model"].nunique()
    counts = defined.groupby(key).model.nunique()
    common = counts[counts == n_models].index
    pop = defined.set_index(key).loc[lambda x: x.index.isin(common)].reset_index()
    excluded = {"points_total": int(len(points)), "points_undefined_scale": int(len(points) - len(defined)),
                "points_like_for_like": int(len(pop)), "models": int(n_models)}
    pop = pop.assign(ae=(pop.y - pop.yhat).abs(), ase=(pop.y - pop.yhat).abs() / pop.s_m,
                     sb=(pop.yhat - pop.y) / pop.s_m, sse=(pop.y - pop.yhat) ** 2 / pop.s2_1,
                     hit=(pop.y >= pop.q10) & (pop.y <= pop.q90), ranged=pop.q10.notna() & pop.q90.notna())
    ref = pop[pop.model == snaive].set_index(key)["ase"] if snaive in set(pop.model) else None
    rows = []
    for (level, model), g in pop.groupby(["level", "model"], sort=True):
        for hz, part in [(str(h), p) for h, p in g.groupby("horizon", sort=True)] + [("all", g)]:
            rmsse = part.groupby("unique_id").sse.mean().pow(0.5).mean()
            skill = math.nan
            if ref is not None:
                skill = M.skill_score(float(part.ase.mean()), float(ref.loc[part.set_index(key).index].mean()))
            r = part[part.ranged]
            rows.append({"level": level, "model": model, "horizon": hz, "n": len(part), "series": part.unique_id.nunique(),
                         "mae": part.ae.mean(), "mase": part.ase.mean(), "rmsse": rmsse, "scaled_bias": part.sb.mean(),
                         "skill_mase_vs_snaive": skill, "coverage_80": r.hit.mean() if len(r) else math.nan})
    return pd.DataFrame(rows), excluded


def _git() -> dict:
    def g(*a):
        return subprocess.run(["git", *a], cwd=D.REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"), "dirty_forecast_worker": bool(g("status", "--porcelain", "--", "forecast_worker"))}


def _versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024, 1)   # macOS bytes, Linux KiB


def ledger_path() -> Path:
    return Path(os.environ.get("THESIS_FINAL_LEDGER", D.data_dir() / "FINAL_EVALUATION_OPENINGS.jsonl"))


def _open_final(out: Path, resolved: dict) -> dict:
    rec = {"event": "final evaluation opened", "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "dataset": resolved["dataset"]["id"], "reserved": resolved["reserved"],
           "config_sha256": hashlib.sha256(_canon(resolved).encode()).hexdigest(), "git": _git(), "output_dir": str(out)}
    rec["sha256"] = hashlib.sha256(_canon(rec).encode()).hexdigest()
    (out / "final_evaluation_opened.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    ledger = ledger_path()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as fh:
        fh.write(_canon(rec) + "\n")
    return rec


def run(config_path: Path, out: Path | None = None, final: bool = False) -> Path:
    t0, started = time.perf_counter(), datetime.now(timezone.utc).isoformat(timespec="seconds")
    resolved = resolve_config(load_config(config_path))
    cfg_sha = hashlib.sha256(_canon(resolved).encode()).hexdigest()
    spec, cal = D.resolve(resolved["dataset"]["id"]), CALENDARS[resolved["frequency"]]
    out = Path(out) if out else D.data_dir() / "runs" / f"{resolved['name']}-{cfg_sha[:12]}"
    reserved_start = pd.Timestamp(spec.reserved_start)
    dev_end = reserved_start - cal.step
    # refuse BEFORE loading data or writing anything: targets must not reach the reserved block
    if not final:
        probe = place_origins(resolved, cal, dev_end)
        last_target = probe[-1] + cal.periods(resolved["gap"] + max(resolved["horizons"]))
        if last_target >= reserved_start:
            raise SystemExit(f"refused: target {last_target.date()} falls in the RESERVED final period of {spec.id} "
                             f"(from {reserved_start.date()}). Only an explicit --final run may forecast it.")
    out.mkdir(parents=True, exist_ok=True)
    final_record = _open_final(out, resolved) if final else None
    panel, inputs = spec.loader(D.data_dir(), resolved["dataset"]["subset"])
    data_end = panel["ds"].max()
    expect = data_end - cal.periods(spec.reserved_periods - 1)
    if expect != reserved_start:
        raise SystemExit(f"{spec.id}: the reserved rule gives {expect.date()} but the definition says {reserved_start.date()}")
    nodes = aggregate(panel, spec) if resolved["hierarchy"] else panel.assign(level=spec.bottom)[["level", "unique_id", "ds", "y", "available_at"]]
    if not final:
        nodes = nodes[nodes["ds"] < reserved_start]               # the reserved block is never even loaded into a fit
    end = data_end if final else dev_end
    origins = place_origins(resolved, cal, end)
    if origins[-1] + cal.periods(resolved["gap"] + max(resolved["horizons"])) > end:
        raise SystemExit("refused: the last origin's targets run past the end of the data")
    gap_info = check_gap(nodes, resolved["gap"], cal, before=origins[0])
    level_of = nodes.drop_duplicates("unique_id").set_index("unique_id")["level"]
    if resolved.get("kind"):
        from . import rq2
        names, population, extra = rq2.run_kind(resolved, spec, cal, panel, nodes, origins, out)
        inputs = {**inputs, **((extra or {}).pop("_inputs", None) or {})}     # external files a kind read (P2), re-hashed by verify
        _write_manifest(out, resolved, cfg_sha, config_path, spec, nodes, level_of, reserved_start, dev_end, final,
                        final_record, origins, gap_info, population, inputs, names, started, t0, extra)
        return out
    actual = nodes[["unique_id", "ds", "y"]]
    parts, skipped = [], []
    for origin in origins:
        fc, sk = _forecast_at(nodes, origin, max(resolved["horizons"]), resolved["gap"], set(resolved["models"]), cal, "point")
        skipped += sk
        sc = _scales(training_at(nodes, origin, resolved["gap"], cal), cal.season)
        fc = fc[fc["horizon"].isin(resolved["horizons"])].merge(actual, on=["unique_id", "ds"], how="left").merge(sc, on="unique_id", how="left")
        parts.append(fc)
    fc = pd.concat(parts, ignore_index=True)
    fc["level"] = fc["unique_id"].map(level_of)
    long = pd.DataFrame({"dataset": spec.id, "level": fc["level"], "series": fc["unique_id"],
                         "origin": pd.to_datetime(fc["origin"]).dt.strftime("%Y-%m-%d"), "horizon": fc["horizon"].astype("int64"),
                         "ds": pd.to_datetime(fc["ds"]).dt.strftime("%Y-%m-%d"), "model": fc["model"],
                         "y": fc["y"].astype(float), "yhat": fc["yhat"].astype(float),
                         "q10": pd.to_numeric(fc["lo"], errors="coerce").astype(float),
                         "q90": pd.to_numeric(fc["hi"], errors="coerce").astype(float)})
    long = long.sort_values(["level", "series", "model", "origin", "horizon"], ignore_index=True)
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.Table.from_pandas(long, preserve_index=False), out / "forecasts.parquet", compression="zstd")
    pts = fc.rename(columns={"lo": "q10", "hi": "q90"}).assign(origin=lambda x: pd.to_datetime(x.origin).dt.strftime("%Y-%m-%d"))
    table, population = metric_table(pts, cal.seasonal_model)
    cols = ["level", "model", "horizon", "n", "series"] + [m for m in METRICS if m in resolved["metrics"]]
    table[cols].to_csv(out / "metrics.csv", index=False, float_format="%.10g", lineterminator="\n")
    (out / "resolved_config.json").write_text(json.dumps(resolved, indent=1, sort_keys=True) + "\n")
    (out / "skipped.json").write_text(json.dumps(sorted(skipped, key=_canon), indent=1, sort_keys=True) + "\n")
    names = OUTPUTS + (["final_evaluation_opened.json"] if final else [])
    _write_manifest(out, resolved, cfg_sha, config_path, spec, nodes, level_of, reserved_start, dev_end, final,
                    final_record, origins, gap_info, population, inputs, names, started, t0, None)
    return out


def _write_manifest(out, resolved, cfg_sha, config_path, spec, nodes, level_of, reserved_start, dev_end, final,
                    final_record, origins, gap_info, population, inputs, names, started, t0, extra) -> None:
    if final and "final_evaluation_opened.json" not in names:
        names = list(names) + ["final_evaluation_opened.json"]
    manifest = {"experiment": resolved["name"], "config_sha256": cfg_sha, "config_source": str(Path(config_path).resolve()),
                "dataset": {"id": spec.id, "source_url": spec.source_url, "licence": spec.licence, "note": spec.note,
                            "subset": resolved["dataset"]["subset"], "series_nodes": int(nodes["unique_id"].nunique()),
                            "levels": sorted(level_of.unique().tolist())},
                "reserved": {"start": str(reserved_start.date()), "periods": spec.reserved_periods,
                             "development_end": str(dev_end.date()), "opened": bool(final),
                             "final_record_sha256": final_record["sha256"] if final_record else None},
                "origins": [str(o.date()) for o in origins], "gap": gap_info, "population": population,
                "inputs": dict(sorted(inputs.items())),
                "outputs": {n: D.sha256(out / n) for n in names},
                "environment": _versions(), "git": _git(), "started_utc": started,
                "wall_seconds": round(time.perf_counter() - t0, 2), "peak_rss_mb": _peak_rss_mb()}
    if extra:
        manifest["run"] = extra
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    (out / "manifest.json").write_text(text)
    (out / "manifest.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "  manifest.json\n")


def verify(out: Path) -> list[str]:
    """Re-hash the manifest, every output and every input; returns the problems (empty = verified)."""
    out = Path(out)
    problems = []
    text = (out / "manifest.json").read_bytes()
    want = (out / "manifest.sha256").read_text().split()[0]
    if hashlib.sha256(text).hexdigest() != want:
        problems.append("manifest.json does not match manifest.sha256")
    manifest = json.loads(text)
    for name, digest in manifest["outputs"].items():
        p = out / name
        if not p.is_file():
            problems.append(f"output missing: {name}")
        elif D.sha256(p) != digest:
            problems.append(f"output changed: {name}")
    for path, digest in manifest["inputs"].items():
        p = Path(path)
        if not p.is_file():
            problems.append(f"input missing: {path}")
        elif D.sha256(p) != digest:
            problems.append(f"input changed: {path}")
    return problems
