"""Demand classification of the scale path (step 3a, SCALE_RESEARCH §3.5 / §5.1 change 4).

Syntetos, Boylan & Croston (2005, IJF 21(3), doi:10.1016/j.ijforecast.2004.10.001): per series
  ADI = periods in the history / periods with non-zero demand   (average inter-demand interval)
  CV2 = (std / mean)^2 of the non-zero demand sizes (population std, ddof = 0)
  smooth ADI < 1.32 and CV2 < 0.49 | erratic ADI < 1.32, CV2 >= 0.49 | intermittent ADI >= 1.32, CV2 < 0.49 |
  lumpy ADI >= 1.32, CV2 >= 0.49. A history without any non-zero period is `no_demand` (ADI and CV2 undefined).

Computed ONLY from the history a model would see at the FIRST backtest origin (roll.history: rows up to the origin,
values not published by that origin's issue cutoff masked and forward-filled), so no later value can move a series
into another class. The class is fixed for the whole run (backtest, tail, holdout, issue).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import Panel
from .roll import history

ADI_CUT, CV2_CUT = 1.32, 0.49
CLASSES = ("smooth", "erratic", "intermittent", "lumpy", "no_demand")
SLOW = ("intermittent", "lumpy", "no_demand")          # default classes the intermittent candidates are fitted for


def of_values(y: np.ndarray) -> tuple[float | None, float | None, str]:
    y = np.asarray(y, dtype=float)
    nz = y[y != 0]
    if len(y) == 0 or len(nz) == 0:
        return None, None, "no_demand"
    adi = len(y) / len(nz)
    m = float(np.mean(nz))
    cv2 = float((np.std(nz) / m) ** 2) if m != 0 else 0.0
    cls = ("smooth" if cv2 < CV2_CUT else "erratic") if adi < ADI_CUT else ("intermittent" if cv2 < CV2_CUT else "lumpy")
    return float(adi), cv2, cls


def classify(panel: Panel, origin: pd.Timestamp, cutoff: int) -> pd.DataFrame:
    """One row per series (panel order): history length, demand periods, ADI, CV2, class, non-negative, zero share,
    all from the history at `origin` published by min(cutoff, panel.now)."""
    o64 = pd.Timestamp(origin).to_datetime64()
    cut = min(int(cutoff), int(panel.now))
    rows = []
    for r, sid in enumerate(panel.ids):
        sl = panel.series(r)
        ds, y, av = panel.ds[sl], panel.y[sl], panel.avail[sl]
        t = int(np.searchsorted(ds, o64, side="right")) - 1
        h = history(y, av, t, cut) if t >= 0 else np.array([])
        adi, cv2, cls = of_values(h)
        rows.append((sid, len(h), int((h != 0).sum()), adi, cv2, cls, bool(len(h) and (h >= 0).all()),
                     float((h == 0).mean()) if len(h) else None))
    return pd.DataFrame(rows, columns=["unique_id", "periods", "demand_periods", "adi", "cv2", "demand_class",
                                       "nonnegative", "zero_share"])


def summary(cl: pd.DataFrame) -> dict:
    n = len(cl)
    c = cl.demand_class.value_counts()
    return {"series": n, "cut_offs": {"adi": ADI_CUT, "cv2": CV2_CUT},
            "count": {k: int(c.get(k, 0)) for k in CLASSES},
            "share": {k: round(float(c.get(k, 0)) / n, 4) if n else None for k in CLASSES}}
