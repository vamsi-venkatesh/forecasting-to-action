"""The `cycle` job's first step (D5.4, PROTOCOL_IOWA_OPS.md): read the newly uploaded week.

Inputs (staged by the engine): the project's data files; params `new_files` names the files uploaded since the last
cycle (or since the approved model, for the first cycle), `answers` the confirmed column mapping. The job reads the new
files, finds the weeks in them that are after the last week of the other files, and writes `cycle_read.json`: the cycle
week (the newest new week), the earlier last week, the rows read and the items with a row in the cycle week.

It refuses (exit with a reason, never retried) when the new files hold no week after the earlier data. The engine then
issues the forecast and builds the proposals in their own jobs (control_plane/forecast/cycle.py); this step writes
nothing anywhere else.
"""
from __future__ import annotations

import json
from pathlib import Path

from .value_job import _data_files, load_history


def run(data: Path, out: Path, params: dict) -> dict:
    files = _data_files(data)
    new_names = set(params.get("new_files") or [])
    new = [p for p in files if p.name in new_names]
    old = [p for p in files if p.name not in new_names]
    if not new:
        raise SystemExit("no new week: upload the new week's file first")
    if not old:
        raise SystemExit("no earlier data: a cycle adds a week to data the approved model was evaluated on")
    answers = params.get("answers") or {}
    h_old, _ = load_history(old, answers, None)
    h_new, info_new = load_history(new, answers, None)
    before = h_old.weeks[-1]
    weeks_new = [w for w, has in zip(h_new.weeks, h_new.R.any(axis=0)) if has]
    after = [w for w in weeks_new if w > before]
    if not after:
        raise SystemExit(f"no new week: the new file's weeks ({', '.join(str(w.date()) for w in weeks_new[:5])}) are not after "
                         f"the last week already read ({before.date()})")
    week = max(after)
    col = h_new.weeks.get_loc(week)
    rows_week = int(h_new.R[:, col].sum())
    skipped = (week - before).days // 7 - 1          # weeks between the earlier data and the cycle week with no file
    doc = {"cycle_week": str(week.date()), "previous_last_week": str(before.date()),
           "new_weeks": [str(w.date()) for w in after], "weeks_in_new_files_not_after": [str(w.date()) for w in weeks_new if w <= before],
           "files": sorted(p.name for p in new), "rows_read": int(info_new["rows"]), "rows_unread": int(info_new["rows_unread"]),
           "items_with_a_row_in_the_cycle_week": rows_week, "weeks_skipped_between": int(skipped),
           "items_known_before": len(h_old.items),
           "new_items": len(set(h_new.items) - set(h_old.items))}
    (out / "cycle_read.json").write_text(json.dumps(doc, indent=1) + "\n")
    return {"outputs": ["cycle_read.json"],
            "summary": {k: doc[k] for k in ("cycle_week", "previous_last_week", "rows_read", "items_with_a_row_in_the_cycle_week",
                                            "weeks_skipped_between")}}
