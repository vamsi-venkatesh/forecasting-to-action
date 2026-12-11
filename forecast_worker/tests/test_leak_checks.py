"""The two leak checks named in the thesis proposal, kept as permanent tests.

(a) "Interpolating the whole series before making time splits can use later observations to fill an earlier gap."
    Code path: baseline._load (gap filling at load time) -> baseline.training_at (what a model sees at an origin).
    Introduced in d12a44c (`interpolate(limit_direction="both")`), fixed in 065c6cb (forward fill at load, and
    training_at re-masks every row not published by the issue cutoff and forward-fills only from known past).
(b) "Forecast issuance can retain a historical row that was unavailable, even when newer rows have arrived."
    Code path: operate.issue -> evaluate._forecast_at(available_by=issued_at) -> baseline.training_at.
    Before 065c6cb, issue() cut each series at its last KNOWN week but kept every earlier row, published or not, and
    _forecast_at trained on `panel[ds <= origin]`. Fixed in 065c6cb by passing available_by=issued_at.

Each check states the invariant (a removed or delayed record must not change what the model sees), runs it on the
current code, and runs the same check on the old defective behaviour to prove the check would catch it.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_worker import evaluate, operate
from forecast_worker.baseline import _load, training_at
from forecast_worker.calendar import WEEKLY

ANSWERS = {"quantity_columns": {"qty": "units"}, "missing_weeks": "missing"}
START = pd.Timestamp("2026-01-05")                 # a Monday


def _write(d: Path, values: dict[int, float], delays: dict[int, int] | None = None) -> Path:
    """One weekly series; `values` maps week index -> quantity (absent index = no row); a row is published 2 days
    after its week ends, or `delays[i]` days after when given."""
    d.mkdir(parents=True, exist_ok=True)
    with (d / "sales_weekly.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["series_id", "week_start", "qty", "available_at"])
        for i, v in sorted(values.items()):
            ws = START + pd.Timedelta(weeks=i)
            avail = ws + pd.Timedelta(days=7 + (delays or {}).get(i, 2))
            w.writerow(["S1", ws.date().isoformat(), v, avail.strftime("%Y-%m-%dT%H:%M:%SZ")])
    return d


def _old_load_interpolate(data: Path) -> pd.DataFrame:
    """The defective d12a44c behaviour, reproduced: linear interpolation over the WHOLE series, both directions."""
    panel, _ = _load(data, ANSWERS, WEEKLY)
    raw = pd.read_csv(data / "sales_weekly.csv", parse_dates=["week_start"])
    full = panel.set_index("ds")["y"].copy()
    full[:] = np.nan
    full.loc[raw["week_start"]] = raw["qty"].to_numpy()
    return panel.assign(y=full.interpolate(limit_direction="both").to_numpy())


# --------------------------------------------------------------------------------------------------- (a)
def _gap_series(later: float) -> dict[int, float]:
    vals = {i: 10.0 for i in range(20)}
    del vals[10]                                    # week 10 is missing (no row at all)
    for i in range(11, 20):
        vals[i] = later                             # every observation AFTER the gap
    return vals


def _seen_at(panel: pd.DataFrame, origin) -> pd.Series:
    return training_at(panel, origin, 1, WEEKLY).set_index("ds")["y"]


def test_a_gap_filled_at_load_never_uses_later_observations(tmp_path):
    lo, hi = _load(_write(tmp_path / "lo", _gap_series(10.0)), ANSWERS, WEEKLY)[0], \
        _load(_write(tmp_path / "hi", _gap_series(10_000.0)), ANSWERS, WEEKLY)[0]
    gap_week = START + pd.Timedelta(weeks=10)
    assert bool(lo.set_index("ds").loc[gap_week, "imputed"])
    # the filled value depends only on the past: changing every later value leaves it at the last known value
    assert lo.set_index("ds").loc[gap_week, "y"] == hi.set_index("ds").loc[gap_week, "y"] == 10.0
    # and what a model sees at every origin up to the gap week is identical
    for k in range(8, 11):
        origin = START + pd.Timedelta(weeks=k)
        pd.testing.assert_series_equal(_seen_at(lo, origin), _seen_at(hi, origin))


def test_a_the_check_catches_the_old_whole_series_interpolation(tmp_path):
    lo = _old_load_interpolate(_write(tmp_path / "lo", _gap_series(10.0)))
    hi = _old_load_interpolate(_write(tmp_path / "hi", _gap_series(10_000.0)))
    gap_week = START + pd.Timedelta(weeks=10)
    # old behaviour: the gap is filled half-way towards the LATER value -> leak
    assert hi.set_index("ds").loc[gap_week, "y"] == (10.0 + 10_000.0) / 2
    assert lo.set_index("ds").loc[gap_week, "y"] != hi.set_index("ds").loc[gap_week, "y"]


def test_a_leading_gap_is_not_back_filled_from_the_future(tmp_path):
    # the first observed week is week 3: nothing before it may be invented from it
    panel, _ = _load(_write(tmp_path / "d", {i: float(i) for i in range(3, 20)}), ANSWERS, WEEKLY)
    assert panel["ds"].min() == START + pd.Timedelta(weeks=3)


# --------------------------------------------------------------------------------------------------- (b)
ISSUED_AT = (START + pd.Timedelta(weeks=20) + pd.Timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%S+00:00")
DELAYED_WEEK = 15
SPIKE = 1_000_000.0


def _issue_case(d: Path, *, delayed: bool, absent: bool = False) -> Path:
    vals = {i: 100.0 + (i % 4) for i in range(20)}
    delays = {}
    if absent:
        del vals[DELAYED_WEEK]
    elif delayed:
        vals[DELAYED_WEEK] = SPIKE                  # a historical row whose publication is late
        delays[DELAYED_WEEK] = 60                   # published ~2 months later, after ISSUED_AT
    return _write(d, vals, delays)


def _capture_training(monkeypatch) -> list[pd.DataFrame]:
    seen: list[pd.DataFrame] = []
    real = evaluate.training_at

    def spy(*a, **k):
        out = real(*a, **k)
        seen.append(out.copy())
        return out
    monkeypatch.setattr(evaluate, "training_at", spy)
    return seen


def test_b_issue_never_trains_on_a_historical_row_that_was_not_yet_published(tmp_path, monkeypatch):
    seen = _capture_training(monkeypatch)
    params = {"model": "ets", "answers": ANSWERS, "issued_at": ISSUED_AT}
    out = tmp_path / "o1"
    out.mkdir()
    operate.issue(_issue_case(tmp_path / "late", delayed=True), out, params)
    assert seen and SPIKE not in set(seen[-1]["y"])                 # newer rows arrived; the late one did not enter
    week = START + pd.Timedelta(weeks=DELAYED_WEEK)
    assert seen[-1].set_index("ds").loc[week, "y"] == seen[-1].set_index("ds").loc[week - pd.Timedelta(weeks=1), "y"]
    # the issued forecast equals the one issued when that record does not exist at all
    out2 = tmp_path / "o2"
    out2.mkdir()
    operate.issue(_issue_case(tmp_path / "gone", delayed=False, absent=True), out2, params)
    a = pd.read_csv(out / "issued_forecast.csv")
    b = pd.read_csv(out2 / "issued_forecast.csv")
    pd.testing.assert_frame_equal(a, b)


def test_b_the_check_catches_the_old_issue_path(tmp_path, monkeypatch):
    """The pre-065c6cb issue path trained on panel[ds <= origin] with no availability cutoff."""
    seen = _capture_training(monkeypatch)
    panel, _ = _load(_issue_case(tmp_path / "late", delayed=True), ANSWERS, WEEKLY)
    known = panel[panel["available_at"].notna() & (panel["available_at"] <= pd.Timestamp(ISSUED_AT))]
    last_known = known.groupby("unique_id")["ds"].max()
    panel = panel[panel["ds"] <= panel["unique_id"].map(last_known)]   # newer rows have arrived ...
    origin = last_known.max()
    # old: no available_by, and the old training rule was the plain date cut
    old_train = panel[panel["ds"] <= origin]
    assert SPIKE in set(old_train["y"])                                # ... and the late row is retained: leak
    # current rule on the same frame removes it
    evaluate._forecast_at(panel, origin, 4, 0, {"naive"}, WEEKLY, "point", available_by=ISSUED_AT)
    assert SPIKE not in set(seen[-1]["y"])
