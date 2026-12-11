"""What a running step is doing now, for the live run view. The runner sets FORECAST_PROGRESS_FILE; without it (tests,
command line) every call is a no-op. Written atomically so a reader never sees half a file."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def report(phase: str, done: int | None = None, total: int | None = None, note: str = "") -> None:
    path = os.environ.get("FORECAST_PROGRESS_FILE")
    if not path:
        return
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"phase": phase, "done": done, "total": total, "note": note[:160], "at": round(time.time(), 1)}))
    os.replace(tmp, p)
