"""Scale path (step 1 of docs/forecast/SCALE_RESEARCH_2026-11-14.md §5.3): a separate, faster evaluate + issue for many
series, selected only by an explicit params["engine"] == "scale". The default product path (forecast_worker.evaluate,
operate) and the thesis harness (forecast_worker.experiments) are not imported for fitting and not changed; the only
shared code is the Calendar, the range scorer in calibration.py (called unchanged) and the frozen rule's logic, copied
here under a new rule id. What differs from the default path is written down in docs/forecast/SCALE_PATH.md.
"""
from __future__ import annotations

from .pipeline import DEFAULTS, RULE, evaluate, issue  # noqa: F401
