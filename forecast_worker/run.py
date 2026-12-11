"""The forecasting worker's single entry point, run as a subprocess by the engine's job runner.

    python -m forecast_worker.run JOB.json OUT_DIR

JOB.json: {"kind": "profile"|"baseline", "inputs": {"<file name>": "<local path>"}, "params": {...}}
Writes its outputs into OUT_DIR and prints one JSON line: {"outputs": [...file names...], "summary": {...},
"questions": [...]} . It reads only the files it is given and writes only OUT_DIR; it never touches the engine's
database. Nothing here calls a model: every number is computed.
"""
from __future__ import annotations

import json
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

WORKER_VERSION = "forecast-worker-1"


def _stage(inputs: dict[str, str]) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="fw-in-"))
    for name, path in inputs.items():
        safe = Path(name).name                       # a file name, never a path from the job
        shutil.copyfile(path, tmp / safe)
    return tmp


COLUMNS_QUESTION = ("This file does not use the standard column names. Confirm what each column means: the date, the "
                    "columns that identify one series (or none: one series), the quantity to forecast, and when each row "
                    "becomes known. The profile SUGGESTS a mapping; nothing is read further until a person confirms it.")


def _mapped(job: dict, data: Path) -> dict:
    """Unfamiliar files become the standard copy the pipeline reads, from the person's confirmed mapping."""
    from .mapping import canonicalize
    params = job.setdefault("params", {})
    answers = dict(params.get("answers") or {})
    if params.get("unit") and answers.get("columns"):
        answers["quantity_columns"] = {column: params["unit"] if meaning == "target" else meaning
                                        for column, meaning in (answers.get("quantity_columns") or {}).items()}
    params["answers"] = answers
    return canonicalize(data, answers)


def run_profile(job: dict, out: Path) -> dict:
    from .mapping import needs_mapping, propose
    from .profile import profile
    data = _stage(job["inputs"])
    answers = (job.get("params") or {}).get("answers") or {}
    if needs_mapping(data) and not answers.get("columns"):
        prop = propose(data)
        (out / "profile.json").write_text(json.dumps({"stage": "mapping", **prop}, indent=1) + "\n")
        q = {"id": "Q-columns", "blocks": ["prepare", "train"], "question": COLUMNS_QUESTION, "evidence": prop}
        return {"outputs": ["profile.json"], "questions": [q],
                "summary": {"stage": "mapping", "files": [f["file"] for f in prop["files"]], "rows": sum(f["rows"] for f in prop["files"]),
                            "questions": ["Q-columns"], "series": None, "duplicate_keys": 0, "unparsed_rows": 0}}
    mapping = _mapped(job, data)
    result = profile(data)
    if mapping.get("mapped"):
        result["mapping"] = mapping
        # target, frequency and missing periods were confirmed with the column mapping: not asked twice
        answered = {"Q-mapping"} | ({"Q-missing-weeks"} if answers.get("missing_weeks") in ("missing", "zero") else set())
        result["questions"] = [q for q in result["questions"] if q["id"] not in answered]
    (out / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    return {"outputs": ["profile.json"], "questions": result["questions"],
            "summary": {"series": result["series_count"], "inputs_sha256": result["inputs_sha256"],
                        **({"mapped_rows_unread": sum(f["unread_dates"] + f["unread_quantities"] + f["unread_arrival_times"]
                                                      for f in result["mapping"]["files"])} if result.get("mapping") else {}),
                        "questions": [q["id"] for q in result["questions"]],
                        "duplicate_keys": len(result["duplicate_keys"]), "unparsed_rows": result["unparsed_rows"]}}


def run_baseline(job: dict, out: Path) -> dict:
    from .baseline import baseline
    data = _stage(job["inputs"])
    _mapped(job, data)
    return baseline(data, out, job.get("params") or {})


def _scale(job: dict) -> bool:
    """The scale path (forecast_worker/scale, docs/forecast/SCALE_PATH.md) runs only on an explicit engine = "scale";
    anything else leaves the default path exactly as it was."""
    return (job.get("params") or {}).get("engine") == "scale"


def _price_input(job: dict, data: Path, value_columns: dict | None) -> None:
    """D12: before the mapping step replaces the raw files, the item-week revenue and quantity for the price group of the
    outside-factors step (scale/price.py). Nothing is written when the file has no revenue column."""
    from .scale.price import write_input
    write_input(data, (job.get("params") or {}).get("answers") or {}, value_columns)


def run_evaluate(job: dict, out: Path) -> dict:
    from .evaluate import evaluate
    data = _stage(job["inputs"])
    _combine_indicators(data)
    f = (job.get("params") or {}).get("factors") or {}
    if _scale(job) and f.get("on"):
        _price_input(job, data, f.get("value_columns"))
    _mapped(job, data)
    if _scale(job):
        from .scale import evaluate as scale_evaluate
        return scale_evaluate(data, out, job.get("params") or {})
    return evaluate(data, out, job.get("params") or {})


def run_issue(job: dict, out: Path) -> dict:
    from .operate import issue
    data = _stage(job["inputs"])
    _combine_indicators(data)
    if _scale(job) and (data / "scale_issue_calibration.json").exists():
        e = (json.loads((data / "scale_issue_calibration.json").read_text()).get("settings") or {}).get("lgbm_exog") or {}
        if e.get("price"):              # D12: the approved evaluation used the price group
            _price_input(job, data, e["price"].get("value_columns"))
    _mapped(job, data)
    if _scale(job):
        from .scale import issue as scale_issue
        from . import guards
        params = job.get("params") or {}
        result = scale_issue(data, out, params)
        g = guards.settings(params.get("guards"))       # D6.2 / D6.3: only when the product asks (case runs never do)
        return guards.issue_file(data, out, params, g, result) if g else result
    return issue(data, out, job.get("params") or {})


def run_plan_job(job: dict, out: Path) -> dict:
    from .operate import run_plan
    return run_plan(_stage(job["inputs"]), out, job.get("params") or {})


def run_context(job: dict, out: Path) -> dict:
    from .context.job import run
    return run(_stage(job["inputs"]), out, job.get("params") or {})


def run_scenario_job(job: dict, out: Path) -> dict:
    from .operate import run_scenario
    return run_scenario(_stage(job["inputs"]), out, job.get("params") or {})


def run_signals(job: dict, out: Path) -> dict:
    from .signals import run
    return run(_stage(job["inputs"]), out, job.get("params") or {})


def run_ingest(job: dict, out: Path) -> dict:
    from .ingest import run
    from .mapping import standardize_batches
    data = _stage(job["inputs"])
    answers = (job.get("params") or {}).get("answers") or {}
    if answers.get("columns"):                  # a sheet with its own column names: the confirmed mapping applies to every read
        standardize_batches(data, answers)
    return run(data, out, job.get("params") or {})


def _combine_indicators(data: Path):
    vintages=sorted(data.glob('indicator_vintage_*.csv'))
    if vintages:
        import pandas as pd
        frames=[pd.read_csv(p) for p in vintages]
        if (data/'indicators.csv').exists():frames.append(pd.read_csv(data/'indicators.csv'))
        pd.concat(frames,ignore_index=True).drop_duplicates().to_csv(data/'indicators.csv',index=False)
        for p in vintages:p.unlink()


def run_indicators(job: dict, out: Path) -> dict:
    from .indicators import run
    return run(out, job.get("params") or {})


def run_business(job: dict, out: Path) -> dict:
    from .business import run
    data = _stage(job["inputs"])
    try:
        vintages = sorted(data.glob("indicator_vintage_*.csv"))
        if vintages:
            import pandas as pd
            frames = [pd.read_csv(p) for p in vintages]
            if (data / "indicators.csv").exists():
                frames.append(pd.read_csv(data / "indicators.csv"))
            pd.concat(frames, ignore_index=True).drop_duplicates().to_csv(data / "indicators.csv", index=False)
            (data / "indicator_vintages_manifest.json").write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in vintages}))
            for p in vintages:
                p.unlink()
        news = sorted(data.glob("news_vintage_*.csv"))
        if news:
            import pandas as pd
            pd.concat([pd.read_csv(p) for p in news]).sort_values("available_at").drop_duplicates("news_id").to_csv(data / "news.csv", index=False)
            for p in news:
                p.unlink()
        _mapped(job, data)
        return run(data, out, job.get("params") or {})
    finally:
        shutil.rmtree(data, ignore_errors=True)


def run_value(job: dict, out: Path) -> dict:
    from .value_job import run
    data = _stage(job["inputs"])
    try:
        return run(data, out, job.get("params") or {})
    finally:
        shutil.rmtree(data, ignore_errors=True)


def run_cycle(job: dict, out: Path) -> dict:
    """D5.4: the weekly cycle's first step, read the new week (forecast_worker/cycle.py)."""
    from .cycle import run
    data = _stage(job["inputs"])
    try:
        return run(data, out, job.get("params") or {})
    finally:
        shutil.rmtree(data, ignore_errors=True)


def run_news_review(job,out):
    import csv
    from datetime import datetime
    from urllib.parse import urlsplit
    cutoff=datetime.fromisoformat(job['params']['cutoff']);sources={}
    for name,path in job['inputs'].items():
        if name!='news.csv':continue
        with Path(path).open() as f:
            for row in csv.DictReader(f):
                url=urlsplit(row.get('url',''))
                if url.scheme not in ('http','https') or not url.hostname or url.username or url.password:continue
                if datetime.fromisoformat(row['available_at'])<=cutoff and datetime.fromisoformat(row['published_at'])<=cutoff:
                    sources[row['news_id']]={k:row[k][:1000] for k in ['news_id','title','url','published_at','available_at','source']}
    doc={'cutoff':cutoff.isoformat(),'sources':sorted(sources.values(),key=lambda r:r['published_at'],reverse=True)[:15]}
    (out/'news_review_inputs.json').write_text(json.dumps(doc,indent=2)+'\n')
    return {'outputs':['news_review_inputs.json'],'summary':{'references':len(doc['sources'])}}


KINDS = {"news_review":run_news_review,"news": lambda job, out: __import__("forecast_worker.news", fromlist=["run"]).run(out, job.get("params") or {}), "spec_draft": lambda job, out: {"outputs": [], "summary": {}}, "indicators": run_indicators, "business": run_business, "signals": run_signals, "ingest": run_ingest, "scenario": run_scenario_job, "context": run_context, "profile": run_profile, "baseline": run_baseline, "evaluate": run_evaluate, "issue": run_issue, "plan": run_plan_job, "value": run_value, "cycle": run_cycle}


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    kind = job.get("kind")
    if kind not in KINDS:
        print(json.dumps({"error": f"unknown job kind {kind!r}"}))
        return 2
    result = KINDS[kind](job, out)
    result.setdefault("summary", {})["worker_version"] = WORKER_VERSION
    import os
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss      # KB on Linux, bytes on macOS
    result["summary"]["peak_rss_mb"] = round(rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024, 1)
    if os.environ.get("FORECAST_CORRELATION_ID"):
        result["summary"]["correlation_id"] = os.environ["FORECAST_CORRELATION_ID"][:64]
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
